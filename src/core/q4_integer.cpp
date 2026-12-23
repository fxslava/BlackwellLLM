#include "q4_integer.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <intrin.h>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef BLACKWELL_QSA_RESEARCH
#include "kernels/q4_wide.h"
#include <cstdio>
#endif

// Arithmetic design credited to Magnitude, Apache-2.0,
// https://github.com/magnitudedev/magnitude/tree/7f984480c106209c931dda3147b29d2a6db31754
// inference/engine/executor/src/experts/{site,compute}.rs,
// inference/seismic/native-cpu/src/quant.rs and
// inference/engine/kernels/kernels/cpu/lib/projection/projection.rs.
// Independent C++ implementation. Adaptations include fixed Blackwell record
// layout, FP32 reciprocal multiplication with RN-even codes (not Magnitude's
// exact quotient and ties away), bias correction and one local phase barrier.
namespace blackwell::qwen4::cpu {
namespace {

using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
double us(Time a, Time b) {
    return std::chrono::duration<double, std::micro>(b-a).count();
}

enum class Mode { avx2, avx512, vnni, packed
#ifdef BLACKWELL_Q4_FP64_PROBE
    , reference
#endif
};
Mode choose(std::string_view mode) {
#ifdef BLACKWELL_Q4_FP64_PROBE
    if (mode == "reference") return Mode::reference;
#endif
    int cpu[4];
    __cpuid(cpu, 0);
    if (cpu[0] < 7) throw std::runtime_error("Need AVX2");
    __cpuid(cpu, 1);
    constexpr int mask = (1<<12) | (1<<27) | (1<<28);
    if ((cpu[2] & mask) != mask) throw std::runtime_error("Need AVX/FMA and OSXSAVE");
    const auto state = _xgetbv(0);
    __cpuidex(cpu, 7, 0);
    if ((state & 6) != 6 || !(cpu[1] & (1<<5))) throw std::runtime_error("Need AVX2");
    constexpr int wide = (1<<16) | (1<<17) | (1<<30);
    const bool zmm = (state & 0xe6) == 0xe6 && (cpu[1] & wide) == wide;
    const bool vnni = zmm && (cpu[2] & (1<<11));
    if (mode == "auto") return vnni ? Mode::vnni : zmm ? Mode::avx512 : Mode::avx2;
    if (mode == "avx2") return Mode::avx2;
    if (mode == "avx512" && zmm) return Mode::avx512;
    if (mode == "vnni" && vnni) return Mode::vnni;
    if (mode == "packed" && vnni) return Mode::packed;
    throw std::invalid_argument("Unknown or unsupported integer expert mode");
}

constexpr size_t hidden = 2048, features = 512, elements = hidden*features;
constexpr size_t packed_bytes = elements/2, scale_bytes = elements/16;
constexpr size_t pairs_offset = 3*(packed_bytes + scale_bytes);
constexpr size_t raw_bytes = pairs_offset + 24;
constexpr uint8_t lut[16] = {12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0};

// Each activation group shares a symmetric step. Split even/odd codes match
// adjacent packed nibbles. Remove the +12 weight bias for each 16-way dot.
#pragma warning(push)
#pragma warning(disable:4324)
template<size_t N> struct alignas(64) Q8 {
    int8_t even[N/2], odd[N/2];
    int32_t bias[N/16];
    float scale[N/16];

    // Consume a group aligned to 32. The nonlinear product and its
    // requantization stay on the same core.
    void group(size_t k, const float* x) noexcept {
        __m256 v[4];
        auto peak = _mm256_setzero_ps();
        auto valid = _mm256_set1_epi32(-1);
        for (size_t j=0; j<4; ++j) {
            v[j] = _mm256_loadu_ps(x + j*8);
            auto a = _mm256_andnot_ps(_mm256_set1_ps(-0.f),v[j]);
            peak = _mm256_max_ps(peak,a);
            valid = _mm256_and_si256(valid,_mm256_castps_si256(_mm256_cmp_ps(
                a,_mm256_set1_ps(std::numeric_limits<float>::max()),_CMP_LE_OQ)));
        }
        auto p = _mm_max_ps(_mm256_castps256_ps128(peak),_mm256_extractf128_ps(peak,1));
        p = _mm_max_ps(p,_mm_movehl_ps(p,p));
        p = _mm_max_ss(p,_mm_shuffle_ps(p,p,0x55));
        float a = _mm_cvtss_f32(p);
        if (_mm256_movemask_epi8(valid) != -1) a = std::numeric_limits<float>::quiet_NaN();
        const float step = a == 0 ? 0.f : std::max(a/127.f,std::numeric_limits<float>::min());
        const auto inverse = _mm256_set1_ps(step == 0 ? 0.f : 1.f/step);
        __m256i z[4];
        for (size_t j=0; j<4; ++j)
            z[j] = _mm256_cvtps_epi32(_mm256_mul_ps(v[j], inverse));
        auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(z[0],z[1]),_mm256_packs_epi32(z[2],z[3]));
        bytes = _mm256_permutevar8x32_epi32(bytes,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        const auto split = _mm_setr_epi8(0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15);
        const auto folded = _mm256_permute4x64_epi64(
            _mm256_shuffle_epi8(bytes,_mm256_broadcastsi128_si256(split)),0xd8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(even+k/2),_mm256_castsi256_si128(folded));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(odd+k/2),_mm256_extracti128_si256(folded,1));
        auto sums = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(12),bytes),
                                     _mm256_set1_epi16(1));
        sums = _mm256_hadd_epi32(sums,sums);
        sums = _mm256_hadd_epi32(sums,sums);
        bias[k/16] = _mm256_extract_epi32(sums,0);
        bias[k/16+1] = _mm256_extract_epi32(sums,4);
        scale[k/16] = scale[k/16+1] = .5f*step;
    }
};

float e4m3(uint8_t v) {
    if (!v || v>126) return std::numeric_limits<float>::quiet_NaN();
    return v < 8 ? float(v)/512.f : float((8u + (v&7)) << (v>>3))/1024.f;
}

// The packed variant expands weights once, preserving exactly the same
// per-group reduction and scale order. Its larger footprint is measured.
struct Packed {
    uint8_t lo[3*packed_bytes], hi[3*packed_bytes];
    float d[3*scale_bytes];
    explicit Packed(const uint8_t* src) {
        for (size_t i=0; i<3*packed_bytes; ++i) {
            lo[i] = lut[src[i]&15];
            hi[i] = lut[src[i]>>4];
        }
        for (size_t i=0; i<3*scale_bytes; ++i) d[i] = e4m3(src[3*packed_bytes+i]);
    }
};

struct Row {
    const uint8_t* raw;
    const Packed* decoded;
    float global[3];
    Q8<features> product;
};

template<Mode M, size_t N>
__forceinline float dot(const Row& row, const Q8<N>& x, size_t projection, size_t r) {
    const size_t start = projection*packed_bytes + r*N/2;
    const auto* src = row.raw + start;
    const auto* scales = row.raw + 3*packed_bytes + start/8;
    const auto codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lut));
    if constexpr (M == Mode::avx2) {
        auto acc = _mm256_setzero_ps();
        const auto table = _mm256_broadcastsi128_si256(codes);
        for (size_t i=0; i<N/16; i+=8) {
            auto partial = [&](size_t j) {
                auto w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src+j*8));
                auto l = _mm256_shuffle_epi8(table,_mm256_and_si256(w,_mm256_set1_epi8(15)));
                auto h = _mm256_shuffle_epi8(table,_mm256_and_si256(_mm256_srli_epi16(w,4),_mm256_set1_epi8(15)));
                auto u = _mm256_maddubs_epi16(l,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.even+j*8)));
                auto v = _mm256_maddubs_epi16(h,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.odd+j*8)));
                return _mm256_madd_epi16(_mm256_add_epi16(u,v),_mm256_set1_epi16(1));
            };
            auto dots = _mm256_permute4x64_epi64(_mm256_hadd_epi32(partial(i),partial(i+4)),0xd8);
            dots = _mm256_sub_epi32(dots,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.bias+i)));
            auto b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(scales+i)));
            auto d = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(b,_mm256_set1_epi32(960)),20));
            auto sub = _mm256_mul_ps(_mm256_cvtepi32_ps(b),_mm256_set1_ps(1.f/512));
            d = _mm256_blendv_ps(d,sub,_mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8),b)));
            d = _mm256_blendv_ps(d,_mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()),
                _mm256_castsi256_ps(_mm256_or_si256(
                    _mm256_cmpgt_epi32(b,_mm256_set1_epi32(126)),
                    _mm256_cmpeq_epi32(b,_mm256_setzero_si256()))));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots),_mm256_mul_ps(d,_mm256_loadu_ps(x.scale+i)),acc);
        }
        auto sum = _mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1));
        sum = _mm_add_ps(sum,_mm_movehl_ps(sum,sum));
        return row.global[projection]*_mm_cvtss_f32(_mm_add_ss(sum,_mm_shuffle_ps(sum,sum,0x55)));
    } else {
        const auto table = _mm512_broadcast_i32x4(codes);
        const auto ev = _mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
        auto acc = _mm512_setzero_ps();
        for (size_t i=0; i<N/16; i+=16) {
            auto partial = [&](size_t j) {
                __m512i l,h;
                if constexpr (M == Mode::packed) {
                    l = _mm512_loadu_si512(row.decoded->lo+start+j*8);
                    h = _mm512_loadu_si512(row.decoded->hi+start+j*8);
                } else {
                    auto w = _mm512_loadu_si512(src+j*8);
                    l = _mm512_shuffle_epi8(table,_mm512_and_si512(w,_mm512_set1_epi8(15)));
                    h = _mm512_shuffle_epi8(table,_mm512_and_si512(_mm512_srli_epi16(w,4),_mm512_set1_epi8(15)));
                }
                auto even = _mm512_loadu_si512(x.even+j*8);
                auto odd = _mm512_loadu_si512(x.odd+j*8);
                if constexpr (M == Mode::avx512) {
                    // abs(pair) <= 2*24*127, abs(sum of two pairs) <= 12192.
                    auto both = _mm512_add_epi16(_mm512_maddubs_epi16(l,even),_mm512_maddubs_epi16(h,odd));
                    return _mm512_madd_epi16(both,_mm512_set1_epi16(1));
                } else {
                    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(),l,even),h,odd);
                }
            };
            auto a = partial(i), b = partial(i+8);
            auto dots = _mm512_add_epi32(_mm512_permutex2var_epi32(a,ev,b),
                _mm512_permutex2var_epi32(a,_mm512_add_epi32(ev,_mm512_set1_epi32(1)),b));
            dots = _mm512_sub_epi32(dots,_mm512_loadu_si512(x.bias+i));
            __m512 d;
            if constexpr (M == Mode::packed) {
                d = _mm512_loadu_ps(row.decoded->d+start/8+i);
            } else {
                auto code = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(scales+i)));
                d = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(code,_mm512_set1_epi32(960)),20));
                auto subnormalMask = _mm512_cmplt_epi32_mask(code,_mm512_set1_epi32(8));
                if (subnormalMask) d = _mm512_mask_mul_ps(d,subnormalMask,_mm512_cvtepi32_ps(code),_mm512_set1_ps(1.f/512));
                d = _mm512_mask_mov_ps(d,_mm512_cmpgt_epu32_mask(
                    _mm512_sub_epi32(code,_mm512_set1_epi32(1)),_mm512_set1_epi32(125)),
                                       _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN()));
            }
            acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dots),_mm512_mul_ps(d,_mm512_loadu_ps(x.scale+i)),acc);
        }
        return row.global[projection]*_mm512_reduce_add_ps(acc);
    }
}
} // namespace

struct IntegerTeam::Impl {
    static_assert(std::atomic<size_t>::is_always_lock_free);
    struct alignas(64) Lane {
        Time begin,end;
        bool valid;
    };
    Mode mode;
    const size_t count;
    const bool spin;
    std::vector<std::thread> threads;
    std::vector<Lane> lanes;
    std::unordered_map<const uint8_t*,std::unique_ptr<Packed>> packed;
    std::array<Row,8> rows;
    Q8<hidden> x;
    float* output{};
    size_t n{};
    bool pending{};
    Time start,published;
    Timing sample{};
#ifdef BLACKWELL_QSA_RESEARCH
    char label[48]{};
#endif
    alignas(64) std::atomic<size_t> generation{};
    alignas(64) std::atomic<size_t> phase{};
    alignas(64) std::atomic<size_t> left{};

    Impl(size_t workers,bool affinity,bool busy,const char* arithmetic)
        : mode(choose(arithmetic)),count(std::max(size_t(1),workers)),spin(busy),lanes(count) {
        std::vector<DWORD_PTR> masks;
        if (affinity && workers) {
            DWORD bytes{};
            DWORD_PTR allowed{},system{};
            if (!GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system) ||
                GetLogicalProcessorInformation(nullptr,&bytes) || GetLastError()!=ERROR_INSUFFICIENT_BUFFER)
                throw std::runtime_error("Cannot query worker topology");
            std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> cores(bytes/sizeof(cores[0]));
            if (!GetLogicalProcessorInformation(cores.data(),&bytes)) throw std::runtime_error("Cannot list CPU cores");
            for (const auto& core: cores) {
                auto available = core.ProcessorMask & allowed;
                if (core.Relationship==RelationProcessorCore && available)
                    masks.push_back(available & (DWORD_PTR{0}-available));
            }
            if (masks.size()<workers) throw std::runtime_error("Need distinct physical cores");
        }
        threads.reserve(workers);
        try {
            for (size_t id=0; id<workers; ++id) {
                threads.emplace_back([this,id] {
                    size_t seen{};
                    for (;;) {
                        if (spin) {
                            while (generation.load(std::memory_order_acquire)==seen) _mm_pause();
                        } else generation.wait(seen,std::memory_order_acquire);
                        seen=generation.load(std::memory_order_acquire);
                        if (seen==SIZE_MAX) return;
                        work(id);
                    }
                });
                if (affinity && !SetThreadAffinityMask(threads.back().native_handle(),masks[id]))
                    throw std::runtime_error("Integer affinity rejected");
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    void drain() const noexcept {
        while (auto remaining=left.load(std::memory_order_acquire)) {
            if (spin) _mm_pause();
            else left.wait(remaining,std::memory_order_relaxed);
        }
    }
    void stop() noexcept {
        drain();
        generation.store(SIZE_MAX,std::memory_order_release);
        generation.notify_all();
        for (auto& t: threads) t.join();
    }
    ~Impl() { stop(); }

#ifdef BLACKWELL_Q4_FP64_PROBE
    // Validation binary only. Replace just the chosen CPU ranks. All other
    // ranks and the rest of the decoder retain the native arithmetic.
    double input64[hidden], product64[8][features];
    static double project64(const Row& row,size_t p,size_t j,const double* input,size_t width) noexcept {
        const auto* w=row.raw+p*packed_bytes+j*width/2;
        const auto* scales=row.raw+3*packed_bytes+p*scale_bytes+j*width/16;
        double result=0;
        for(size_t k=0;k<width;k+=16) {
            double block=0;
            for(size_t i=k;i<k+16;i+=2) {
                unsigned x=w[i/2];
                block+=(int(lut[x&15])-12)*input[i]+(int(lut[x>>4])-12)*input[i+1];
            }
            result+=block*e4m3(scales[k/16]);
        }
        return result*(.5*row.global[p]);
    }
    bool reference(size_t id) noexcept {
        for(size_t j=n*features*id/count;j<n*features*(id+1)/count;++j) {
            size_t r=j/features,k=j%features;
            double g=project64(rows[r],1,k,input64,hidden);
            product64[r][k]=g/(1+std::exp(-g))*project64(rows[r],2,k,input64,hidden);
        }
        if(count>1 && phase.fetch_sub(1,std::memory_order_acq_rel)!=1)
            while(phase.load(std::memory_order_acquire)) _mm_pause();
        bool valid=true;
        for(size_t j=n*hidden*id/count;j<n*hidden*(id+1)/count;++j) {
            const auto r=j/hidden;
            output[j]=float(project64(rows[r],0,j%hidden,product64[r],features));
            valid &= std::isfinite(output[j]);
        }
        return valid;
    }
#endif
    template<Mode M>
    __declspec(noinline) bool compute(size_t id) noexcept {
        constexpr size_t groups = features/32;
        // Split contiguous bands of the whole batch. A worker owning a
        // 32-neuron tile computes its two projections, nonlinear product
        // and activation codes, so down only needs a single barrier.
        for (size_t j=n*groups*id/count; j<n*groups*(id+1)/count; ++j) {
            auto& row=rows[j/groups];
            const size_t first=(j%groups)*32;
            float y[32];
            for (size_t k=0; k<32; ++k) {
                const float g=dot<M>(row,x,1,first+k);
                const float u=dot<M>(row,x,2,first+k);
                y[k]=(g/(1.f+std::exp(-g)))*u;
            }
            row.product.group(first,y);
        }
        if (count>1 && phase.fetch_sub(1,std::memory_order_acq_rel)!=1)
            while (phase.load(std::memory_order_acquire)!=0) _mm_pause();
        bool valid=true;
        const size_t first=n*hidden*id/count, last=n*hidden*(id+1)/count;
        for (size_t j=first; j<last; ++j) {
            const auto& row=rows[j/hidden];
            const float y=dot<M>(row,row.product,0,j%hidden);
            output[j]=y;
            valid &= std::isfinite(y);
        }
        return valid;
    }
    void work(size_t id) noexcept {
        auto& lane=lanes[id];
        lane.begin=Clock::now();
        {
#ifdef BLACKWELL_QSA_RESEARCH
            QSA_RANGE(label);
#endif
            switch (mode) {
#ifdef BLACKWELL_Q4_FP64_PROBE
                case Mode::reference: lane.valid=reference(id); break;
#endif
                case Mode::avx2: lane.valid=compute<Mode::avx2>(id); break;
                case Mode::avx512: lane.valid=compute<Mode::avx512>(id); break;
                case Mode::vnni: lane.valid=compute<Mode::vnni>(id); break;
                case Mode::packed: lane.valid=compute<Mode::packed>(id); break;
            }
        }
        lane.end=Clock::now();
        if (left.fetch_sub(1,std::memory_order_acq_rel)==1 && !spin) left.notify_all();
    }
};
#pragma warning(pop)

IntegerTeam::IntegerTeam(size_t workers,bool affinity,bool spin,const char* mode) {
    if (!mode || workers>64) throw std::invalid_argument("Invalid integer team configuration");
    impl_=std::make_unique<Impl>(workers,affinity,spin,mode);
}
IntegerTeam::~IntegerTeam()=default;

void IntegerTeam::prepack(const uint8_t* src) {
    if (impl_->mode!=Mode::packed || impl_->pending || !src)
        throw std::logic_error("Invalid prepack request");
    if (!impl_->packed.contains(src)) impl_->packed.emplace(src,std::make_unique<Packed>(src));
}

void IntegerTeam::dispatch(std::span<const uint8_t* const> records,const float* input,float* output,int layer) {
    auto& p=*impl_;
    if (p.pending) throw std::logic_error("Previous integer job outstanding");
    p.start=Clock::now();
    if (!input || !output || !records.data() || records.empty() || records.size()>8 ||
        layer<0 || layer>=40 || uintptr_t(input)%alignof(float) || uintptr_t(output)%alignof(float))
        throw std::invalid_argument("Invalid integer batch");
    const auto overlaps=[&](const void* src,size_t bytes) {
        return uintptr_t(src)<uintptr_t(output)+records.size()*hidden*sizeof(float) &&
               uintptr_t(output)<uintptr_t(src)+bytes;
    };
    if (overlaps(input,hidden*sizeof(float))) throw std::invalid_argument("Aliased integer activation");
    for (size_t i=0; i<records.size(); ++i) {
        auto& row=p.rows[i];
        row.raw=records[i];
        if (!row.raw || overlaps(row.raw,raw_bytes)) throw std::invalid_argument("Invalid integer weight source");
        if (p.mode==Mode::packed) row.decoded=p.packed.at(row.raw).get();
        for (size_t j=0; j<3; ++j) {
            // The input scale is not used by Q8, but the record must
            // still be a valid NVFP4 source for the exact path.
            float activation;
            std::memcpy(&activation,row.raw+pairs_offset+8*j,sizeof(float));
            if (!(activation>=512.f*std::numeric_limits<float>::min() &&
                  std::isfinite(activation*448.f*6.f)))
                throw std::invalid_argument("Invalid activation scale");
            std::memcpy(&row.global[j],row.raw+pairs_offset+8*j+4,sizeof(float));
            if (!(row.global[j]>0.f && std::isfinite(row.global[j])))
                throw std::invalid_argument("Invalid weight scale");
        }
    }
    p.n=records.size();
    p.output=output;
#ifdef BLACKWELL_QSA_RESEARCH
    std::snprintf(p.label,sizeof(p.label),"wave16.expert.%d",layer);
#endif
    auto quant=Clock::now();
#ifdef BLACKWELL_Q4_FP64_PROBE
    if(p.mode==Mode::reference) std::copy_n(input,hidden,p.input64);
    else
#endif
    for (size_t k=0; k<hidden; k+=32) p.x.group(k,input+k);
    p.published=Clock::now();
    p.sample.quant_us=us(quant,p.published);
    p.pending=true;
    p.phase.store(p.count,std::memory_order_relaxed);
    p.left.store(p.count,std::memory_order_relaxed);
    if (p.threads.empty()) p.work(0);
    else {
        p.generation.fetch_add(1,std::memory_order_release);
        if (!p.spin) p.generation.notify_all();
    }
}
bool IntegerTeam::ready() const noexcept {
    return impl_->left.load(std::memory_order_acquire)==0;
}
double IntegerTeam::wait() {
    auto& p=*impl_;
    if (!p.pending) throw std::logic_error("No integer job");
    p.drain();
    p.pending=false;
    auto first=p.lanes[0].begin, last=p.lanes[0].end;
    for (const auto& lane: p.lanes) {
        if (!lane.valid) throw std::invalid_argument("Nonfinite integer expert result");
        first=std::min(first,lane.begin);
        last=std::max(last,lane.end);
    }
    auto finish=Clock::now();
    p.sample.dispatch_us=us(p.start,first)-p.sample.quant_us;
    p.sample.execute_us=us(first,last);
    p.sample.completion_us=us(last,finish);
    p.sample.total_us=us(p.start,finish);
    return p.sample.execute_us;
}
IntegerTeam::Timing IntegerTeam::timing() const noexcept { return impl_->sample; }

} // namespace blackwell::qwen4::cpu

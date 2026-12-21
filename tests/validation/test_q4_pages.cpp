#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "kernels/kv_int8.cuh"
#include "kernels/bf16_linear.cuh"
#include "kernels/full_attention.cuh"
#include "kernels/q4_wide.h"
#include "kernels/q4_indexer.cuh"
#include "kernels/q4_paged_attention.cuh"
#include <cstring>
#include <future>
#include "core/q4_state.h"
#include <limits>

namespace {
using namespace blackwell::kv;
using namespace blackwell::qwen4;
using BF = __nv_bfloat16;
using Q4CudaPages = test_utils::CudaStreamTest;

TEST_F(Q4CudaPages, FusedAttentionProjectionsMatchSeparateGEMVsAndGateSplit) {
    constexpr int width = 2048, rows = 8192 + 512 + 512 + 640;
    CudaVector<float> x(width), reference(rows), actual(rows), qg(8192);
    CudaVector<BF> weights(rows*width);
    x.upload(test_utils::random_uniform(width, 319));
    std::vector<BF> host(rows*width);
    unsigned seed = 907;
    for (auto& value : host) {
        seed = 1664525u * seed + 1013904223u;
        value = BF((int(seed >> 16) - 32768) / 65536.f);
    }
    weights.upload(host);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(nullptr));
    auto* w = weights.d_ptr;
    auto* ref = reference.d_ptr;
    launch_bf16_gemv_batched(w,x,qg,8192,width,1,stream,true);
    launch_qg_split_batched(qg,ref,ref+4096,16,256,1,stream);
    launch_bf16_gemv_batched(w+8192*width,x,ref+8192,512,width,1,stream,true);
    launch_bf16_gemv_batched(w+8704*width,x,ref+8704,512,width,1,stream,true);
    launch_bf16_gemv_batched(w+9216*width,x,ref+9216,640,width,1,stream,true);
    ASSERT_EQ(cudaSuccess, cudaGetLastError());
    auto* dst = actual.d_ptr;
    ASSERT_EQ(cudaSuccess, cudaMemsetAsync(dst,0xff,rows*sizeof(float),stream));
    ASSERT_EQ(cudaSuccess, decode_projections(x,w,w+8192*width,w+8704*width,w+9216*width,
        dst,dst+4096,dst+8192,dst+8704,dst+9216,stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(stream));
    std::vector<float> a, b;
    reference.download(a);
    actual.download(b);
    EXPECT_EQ(0, std::memcmp(a.data(),b.data(),rows*sizeof(float)));
}

Int8Row reference_pack(const BF* src) {
    Int8Row row{};
    for (int h = 0; h < 4; ++h) {
        float peak = 0.f;
        for (int i = h*256; i < (h+1)*256; ++i)
            peak = (std::max)(peak, std::abs(float(src[i])));
        float scale = peak ? peak / 127.f : 1.f;
        row.scales[h] = scale;
        for (int i = h*256; i < (h+1)*256; ++i) {
            const int code = int(std::nearbyint(float(src[i]) / scale));
            row.codes[i] = static_cast<signed char>(std::clamp(code, -127, 127));
        }
    }
    return row;
}

TEST_F(Q4CudaPages, PackMatchesScalarAndRejectsBadPublication) {
    CudaVector<BF> original(2048);
    CudaVector<Int8Row> packed(2);
    CudaVector<int> invalid(1);
    EXPECT_EQ(launch_pack_int8(nullptr, packed, 2, invalid, stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_pack_int8(original, packed, 0, invalid, stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_pack_int8(original, reinterpret_cast<Int8Row*>(original.d_ptr), 2,
                               invalid, stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_pack_int8(original, reinterpret_cast<Int8Row*>(original.d_ptr+1), 2,
                               invalid, stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_pack_int8(original, packed, 2, reinterpret_cast<int*>(packed.d_ptr),
                               stream), cudaErrorInvalidValue);

    std::vector<BF> input(2048, BF(0.f));
    std::vector<int> status;
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity()}) {
        input.back() = BF(bad);
        original.upload(input);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(launch_pack_int8(original, packed, 2, invalid, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        invalid.download(status);
        EXPECT_EQ(status[0], 1);
    }

    // Zero vector, signed ties at scale 1, smallest and largest BF16,
    // asymmetric non-power-of-two scales for the second token.
    const float ties[] = {127.f,-127.f,.5f,-.5f,1.5f,-1.5f,2.5f,-2.5f};
    for (int i = 0; i < 8; ++i) input[256+i] = BF(ties[i]);
    input[512] = BF(std::ldexp(1.f, -133));
    input[768] = BF(std::ldexp(255.f, 120));
    for (int i = 1024; i < 2048; ++i) input[i] = BF(float(i%101-50) / (i/256+1));
    original.upload(input);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    ASSERT_EQ(launch_pack_int8(original, packed, 2, invalid, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    invalid.download(status);
    ASSERT_EQ(status[0], 0);
    std::vector<Int8Row> got;
    packed.download(got);
    for (int t = 0; t < 2; ++t) {
        const auto expected = reference_pack(input.data()+1024*t);
        EXPECT_EQ(std::memcmp(&got[t], &expected, sizeof(Int8Row)), 0) << t;
        for (int h = 0; h < 4; ++h) {
            const float scale = got[t].scales[h];
            if (!std::isnormal(scale)) continue;
            float peak = 0;
            const auto* src = input.data()+1024*t;
            for (int j = h*256; j < (h+1)*256; ++j)
                peak = (std::max)(peak,std::abs(float(src[j])));
            const double tolerance = .5*scale + 2.0*(std::nextafter(peak,INFINITY)-peak);
            for (int j = h*256; j < (h+1)*256; ++j) {
                const float reconstructed = float(got[t].codes[j])*scale;
                ASSERT_LE(std::abs(double(reconstructed)-float(src[j])),tolerance) << t << "/" << j;
            }
        }
    }
    std::vector<BF> after;
    original.download(after);
    EXPECT_EQ(std::memcmp(after.data(), input.data(), input.size()*sizeof(BF)), 0);
}

// Physical pages are reversed. The contiguous native reference sees only
// the independently reconstructed values at the same logical positions.
void replay_pages(cudaStream_t stream, int tokens, int packed_mask) {
    constexpr int n = 4;
    const size_t width = size_t(tokens)*4096;
    const size_t selection = size_t(tokens)*2051;
    CudaVector<float> k(n*512), v(n*512), q(width), gate(width), result(width), control(width);
    CudaVector<int> ids(selection), invalid(1);
    CudaVector<BF> original(n*1024);
    CudaVector<Int8Row> encoded(n);
    CudaVector<PageView> table(2);
    auto keys = test_utils::random_uniform(n*512, 47);
    auto values = test_utils::random_uniform(n*512, 55);
    std::vector<BF> exact(n*1024);
    std::vector<int> selected(selection, -1);
    for (int i = 0; i < tokens; ++i) {
        // Unsorted selection, future position for the first prompt row,
        // duplicate, and an unselected position between pages.
        selected[i*2051] = 3;
        selected[i*2051+1] = 0;
        selected[i*2051+2] = 0;
        selected[i*2051+2050] = 2;
    }
    for (int t = 0; t < n; ++t) {
        BF* row = exact.data() + (t^2)*1024;
        for (int j = 0; j < 512; ++j) {
            row[j] = BF(keys[t*512+j]);
            row[j+512] = BF(values[t*512+j]);
        }
    }
    k.upload(keys);
    v.upload(values);
    q.upload(test_utils::random_uniform(width, 31));
    gate.upload(test_utils::random_uniform(width, 17));
    ids.upload(selected);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    EXPECT_EQ(launch_append_bf16({k,512}, {k,512}, {original,1024}, stream), cudaErrorInvalidValue);
    for (int t = 0; t < n; ++t)
        ASSERT_EQ(launch_append_bf16({k.d_ptr+t*512,512}, {v.d_ptr+t*512,512},
            {original.d_ptr+(t^2)*1024,1024}, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<BF> bytes;
    original.download(bytes);
    ASSERT_EQ(std::memcmp(bytes.data(), exact.data(), exact.size()*sizeof(BF)), 0);
    if (packed_mask) {
        ASSERT_EQ(launch_pack_int8(original, encoded, n, invalid, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    }
    auto reconstruct = [&] {
        for (int t = 0; t < n; ++t) {
            const auto* row = exact.data() + (t^2)*1024;
            const auto packed = reference_pack(row);
            for (int j = 0; j < 1024; ++j) {
                const float x = packed_mask & (1 << (t/2))
                    ? float(BF(float(packed.codes[j])*packed.scales[j/256])) : float(row[j]);
                (j < 512 ? keys : values)[t*512+j%512] = x;
            }
        }
    };
    reconstruct();
    k.upload(keys);
    v.upload(values);
    std::vector<PageView> pages;
    for (int i = 0; i < 2; ++i) {
        const int base = 2*(1-i);
        pages.push_back(packed_mask & (1 << i)
            ? PageView{encoded.d_ptr+base, 2, Format::int8}
            : PageView{original.d_ptr+base*1024, 2, Format::bf16});
    }
    table.upload(pages);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    PagedAttention op{n-tokens,tokens,n,2,{table,2},{q,width},{ids,selection},
        {gate,width},{result,width},tokens == 1 ? Phase::decode : Phase::prefill,{invalid,1}};
    SelectedAttention ref{op.start,tokens,n,op.q,{k,n*512},{v,n*512},op.ids,{control,width}};
    ASSERT_EQ(launch_selected_attention(ref,stream,op.gate), cudaSuccess);
    ASSERT_EQ(launch_paged_attention(op, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    std::vector<int> status;
    invalid.download(status);
    ASSERT_EQ(status[0], 0);
    std::vector<float> actual, expected;
    result.download(actual);
    control.download(expected);
    ASSERT_EQ(std::memcmp(actual.data(),expected.data(),width*sizeof(float)), 0);
    // Keep the random native replay above. Independently test the gated
    // equation with asymmetric, exactly representable inputs. One nonzero
    // query channel eliminates warp-order ambiguity. A peak of 127 sets
    // scale 1, so quantization changes both logits and weighted values.
    constexpr float key0[] = {-13.25f,99.f,2.25f,17.25f};
    constexpr float val0[] = {1.25f,99.f,4.25f,-2.75f};
    for (int t = 0; t < n; ++t) {
        BF* row = exact.data() + (t^2)*1024;
        for (int j = 0; j < 512; ++j) {
            const int head = j/256;
            row[j] = BF(j%256 == 255 ? 127.f : key0[t] + 2*head);
            row[j+512] = BF(j%256 == 255 ? 127.f : val0[t] + 2*head + j%2);
        }
    }
    reconstruct();
    std::vector<float> query(width,0.f), gates(width);
    for (int i = 0; i < tokens*16; ++i) {
        query[i*256] = i%16 < 8 ? 1.0234375f : -.75390625f;
        std::fill_n(gates.begin()+i*256,256,i%16 < 8 ? .75f : -.5f);
    }
    original.upload(exact);
    q.upload(query);
    gate.upload(gates);
    ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
    if (packed_mask) {
        ASSERT_EQ(launch_pack_int8(original,encoded,n,invalid,stream),cudaSuccess);
    }
    ASSERT_EQ(launch_paged_attention(op,stream),cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
    invalid.download(status);
    ASSERT_EQ(status[0],0);
    result.download(actual);

#ifdef BLACKWELL_QSA_RESEARCH
    // All connected readers must reproduce every BF16 boundary on these
    // reversed pages. The FP64 oracle below checks the common output.
    if (!packed_mask) {
        CudaVector<float> scratch(size_t(tokens)*8720/sizeof(float));
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        for (auto reader : {::physical,::pointed,::intra}) {
            ASSERT_EQ(cudaMemsetAsync(result.d_ptr,0xff,width*sizeof(float),stream),cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(scratch.d_ptr,0xff,scratch.num_elements*sizeof(float),stream),cudaSuccess);
            reader(op,scratch.d_ptr,stream);
            ASSERT_EQ(cudaGetLastError(),cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
            invalid.download(status);
            ASSERT_EQ(status[0],0);
            std::vector<float> connected;
            result.download(connected);
            ASSERT_EQ(std::memcmp(connected.data(),actual.data(),width*sizeof(float)),0);
        }
    }
#endif

    // Independent causal gather and a single FP64 denominator over both
    // pages. Round only at the native BF16 boundaries.
    auto round_bf = [](double x) { return double(float(BF(float(x)))); };
    constexpr int positions[] = {0,2,3};
    for (int r = 0; r < tokens; ++r) {
        const int count = op.start+r == 2 ? 2 : 3;
        for (int h = 0; h < 16; ++h) {
            SCOPED_TRACE(r*16+h);
            const int base = (r*16+h)*256;
            double weights[3]{};
            for (int i = 0; i < count; ++i) {
                const int offset = positions[i]*512 + h/8*256;
                double dot = 0;
                for (int j = 0; j < 256; ++j)
                    dot += double(query[base+j])*keys[offset+j];
                weights[i] = round_bf(dot)/16.;
            }
            const double maximum = *std::max_element(weights,weights+count);
            double sum = 0;
            for (int i = 0; i < count; ++i) {
                weights[i] = std::exp(weights[i]-maximum);
                sum += weights[i];
            }
            for (int i = 0; i < count; ++i) weights[i] = round_bf(weights[i]/sum);
            double error2 = 0, norm2 = 0, peak = 0, maximum_error = 0;
            for (int j = 0; j < 256; ++j) {
                double acc = 0;
                for (int i = 0; i < count; ++i)
                    acc += weights[i]*values[positions[i]*512+h/8*256+j];
                const double sigmoid = round_bf(1./(1.+std::exp(-double(gates[base+j]))));
                const double want = round_bf(round_bf(acc)*sigmoid);
                ASSERT_TRUE(std::isfinite(actual[base+j]));
                const double error = std::abs(actual[base+j]-want);
                error2 += error*error;
                norm2 += want*want;
                peak = (std::max)(peak,std::abs(want));
                maximum_error = (std::max)(maximum_error,error);
            }
            ASSERT_GT(norm2,0.);
            EXPECT_LT(std::sqrt(error2/norm2),1e-5);
            EXPECT_LT(maximum_error,2e-5*peak+1e-6);
        }
    }

    if (packed_mask) {
        for (auto page : std::vector<PageView>{{encoded.d_ptr,1,Format::int8},
                {reinterpret_cast<char*>(encoded.d_ptr)+2,2,Format::int8},
                {original.d_ptr,2,Format::reconstructed}, {original.d_ptr,2,static_cast<Format>(99)}}) {
            table.upload({page,pages[1]});
            ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
            ASSERT_EQ(cudaMemsetAsync(invalid,0,sizeof(int),stream),cudaSuccess);
            ASSERT_EQ(launch_paged_attention(op,stream),cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
            invalid.download(status);
            EXPECT_EQ(status[0],1);
        }
        return;
    }

    auto bad = op;
    bad.output = {q,width};
    EXPECT_EQ(launch_paged_attention(bad,stream), cudaErrorInvalidValue);
    bad = op;
    bad.pages.count = 1;
    EXPECT_EQ(launch_paged_attention(bad,stream), cudaErrorInvalidValue);
    if (tokens > 1) {
        bad = op;
        bad.phase = Phase::decode;
        EXPECT_EQ(launch_paged_attention(bad,stream), cudaErrorInvalidValue);
    }
    // A one-row prefill must reject lossy inputs as well.
    op.phase = Phase::prefill;
    for (auto page : std::vector<PageView>{{nullptr,2,Format::bf16},
        {reinterpret_cast<char*>(original.d_ptr)+1,2,Format::bf16},
        {original.d_ptr,1,Format::bf16}, {original.d_ptr,3,Format::bf16},
        {original.d_ptr,2,static_cast<Format>(99)}, {encoded.d_ptr,2,Format::int8}, {original.d_ptr,2,Format::reconstructed}}) {
        table.upload({page,pages[1]});
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(cudaMemsetAsync(invalid,0,sizeof(int),stream), cudaSuccess);
        ASSERT_EQ(launch_paged_attention(op, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        table.upload(pages);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(launch_paged_attention(op, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        invalid.download(status);
        EXPECT_EQ(status[0], 1) << "invalid page must set sticky tile status";
    }
}

TEST_F(Q4CudaPages, OriginalBf16PromptAndDecodeMatchNative) {
    replay_pages(stream, 2, 0);
    replay_pages(stream, 1, 0);
}

TEST_F(Q4CudaPages, MixedDecodeMatchesReconstructedNative) {
    for (int mask : {1,2,3}) {
        SCOPED_TRACE(mask);
        replay_pages(stream, 1, mask);
    }
}

TEST(Q4CpuPages, GeometryAndAdmissionAreCheckedBeforeAllocation) {
    Geometry g{2,6,2,2048,1040,3,true};
    const auto limit = PageStore::estimate(g);
    EXPECT_THROW((void)PageStore(g, Budget{limit.device-1,limit.pinned,limit.host}), std::length_error);
    EXPECT_THROW((void)PageStore(g, Budget{limit.device,limit.pinned-1,limit.host}), std::length_error);
    EXPECT_THROW((void)PageStore(g, Budget{limit.device,limit.pinned,limit.host-1}), std::length_error);
    g.layers = SIZE_MAX;
    EXPECT_THROW(PageStore::estimate(g), std::overflow_error);
    g.page_rows = 0;
    EXPECT_THROW(PageStore::estimate(g), std::invalid_argument);

    // Public operators and normal decoder admission keep the original limit.
    EXPECT_THROW(DecoderState::bytes(4097,true),std::invalid_argument);
    EXPECT_THROW(QsaCache::estimate(4097,KvMode::gpu),std::invalid_argument);
#ifdef BLACKWELL_QSA_RESEARCH
    const auto reject = [](int capacity, KvMode mode, QsaPath path) {
        EXPECT_THROW((void)DecoderState(capacity,mode,path),std::invalid_argument);
        EXPECT_THROW((void)QsaCache(capacity,mode,path),std::invalid_argument);
    };
    reject(4,KvMode::gpu,static_cast<QsaPath>(-1));
    reject(4097,KvMode::gpu,QsaPath::normal);
    for (const auto path : {QsaPath::physical,QsaPath::pointer,QsaPath::intra_heads}) {
        for (const auto mode : {KvMode::legacy,KvMode::ram,KvMode::gpu_int8,KvMode::ram_int8})
            if (mode!=KvMode::ram || path==QsaPath::physical) reject(4,mode,path);
        reject(1048577,KvMode::gpu,path);
        reject(3,KvMode::gpu,path);
    }
    EXPECT_THROW(DecoderState::bytes(4,false,true),std::invalid_argument);
    // Ten BF16 layers and one spare page per layer. One device descriptor
    // table, 64 immutable upload slots per layer, and a status word per tier.
    constexpr size_t descriptors = 4096*sizeof(PageView);
    const auto long_cap = QsaCache::estimate(65536,KvMode::gpu,true);
    EXPECT_EQ(long_cap.device,10ull*4097*16*2048+descriptors+sizeof(int));
    EXPECT_EQ(long_cap.pinned,descriptors*10*64+sizeof(int));
    EXPECT_EQ(DecoderState::bytes(65536,true,true)-DecoderState::bytes(4096,true),
              10ull*((65536-4096)/4)*128*sizeof(float));
#endif
    // A ragged second page requires its own descriptor and payload slot.
    for (auto mode : {KvMode::gpu,KvMode::ram,KvMode::gpu_int8,KvMode::ram_int8}) {
        const auto cap = QsaCache::estimate(17,mode);
        for (auto axis : {&Budget::device,&Budget::pinned,&Budget::host}) {
            auto short_limit = cap;
            ASSERT_GT(short_limit.*axis,0u);
            --(short_limit.*axis);
            EXPECT_THROW((void)QsaCache(17,mode,short_limit),std::length_error);
        }
    }
}

TEST_F(Q4CudaPages, StagedHistoryTracksLayerAndTileAndConsumerFailure) {
    for (auto mode : {KvMode::gpu,KvMode::ram,KvMode::gpu_int8,KvMode::ram_int8}) {
        const auto cap = QsaCache::estimate(17,mode);
        QsaCache cache(17,mode,cap);
        EXPECT_THROW(cache.seal(),std::logic_error);
    }
    PageStore store({2,3,1,16,0,2,true}, {}, stream);
    auto append = [&](size_t row) {
        store.begin(row,1);
        for (size_t layer=0; layer<2; ++layer)
            ASSERT_EQ(cudaMemsetAsync(store.append(layer,row),int(layer+1),16,stream),cudaSuccess);
    };
    ASSERT_NO_FATAL_FAILURE(append(0));
    store.seal();
    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
    store.commit();
    for (size_t attempt=0; attempt<2; ++attempt) {
        ASSERT_NO_FATAL_FAILURE(append(1));
        PageView table[2]{};
        for (size_t layer : {0u,0u,1u,0u}) {
            store.describe(layer,2,false,table);
            std::array<unsigned char,16> copy{};
            ASSERT_EQ(cudaMemcpyAsync(copy.data(),table[0].data,copy.size(),
                                      cudaMemcpyDeviceToHost,stream),cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
            EXPECT_TRUE(std::all_of(copy.begin(),copy.end(),[&](auto b){ return b==layer+1; }));
        }
        EXPECT_EQ(store.stats().h2d,48u*(attempt+1));
        store.seal();
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        if (!attempt) {
            const int invalid = 1;
            EXPECT_THROW(store.commit(&invalid),std::runtime_error);
            EXPECT_EQ(store.position(),1u);
            ASSERT_TRUE(store.cancel());
        } else {
            store.commit();
        }
    }
    EXPECT_EQ(store.position(),2u);
}

TEST_F(Q4CudaPages, ReaderCowRollbackPublicationAndOriginalContinuation) {
    auto pack = [](const void* input, void* output, int rows, int* status, cudaStream_t s) {
        return launch_pack_int8(static_cast<const BF*>(input), static_cast<Int8Row*>(output),
                                rows, status, s);
    };
    for (bool ram : {false,true}) {
        SCOPED_TRACE(ram);
        Geometry g{1,4,2,2048,1040,2,ram};
        PageStore store(g, PageStore::estimate(g), stream);
        const auto empty = store.stats();
        EXPECT_THROW(store.begin(0,3), std::logic_error);
        store.begin(0,1);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,0),0x3f,2048,stream), cudaSuccess);
        store.seal(pack);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        store.commit();
        EXPECT_THROW((void)store.lease(0,0,true), std::logic_error);
        auto old = store.lease(0,0);
        ASSERT_EQ(old.rows(), 1u);
        auto reader = std::async(std::launch::async, [&]{ return store.lease(0,0); });
        store.begin(1,2);
        auto other = reader.get();
        EXPECT_EQ(other.version(), old.version());
        EXPECT_EQ(other.data(), old.data());
        EXPECT_EQ(store.stats().cow, 2048u);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,1),0,2048,stream), cudaSuccess);
        EXPECT_THROW(store.seal(pack), std::logic_error);
        ASSERT_TRUE(store.cancel());
        EXPECT_EQ(store.position(), 1u);

        // A nonfinite suffix poisons the full page. Publication must be
        // atomic even when copies to pinned memory already completed.
        store.begin(1,1);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,1),0xff,2048,stream), cudaSuccess);
        store.seal(pack);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_THROW(store.commit(), std::runtime_error);
        ASSERT_TRUE(store.cancel());
        EXPECT_EQ(store.position(), 1u);
        EXPECT_EQ(store.lease(0,0).version(), old.version());
        EXPECT_THROW((void)store.lease(0,0,true), std::logic_error);

        store.begin(1,1);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,1),0x40,2048,stream), cudaSuccess);
        store.seal(pack);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        store.commit();
        auto full = store.lease(0,0);
        EXPECT_NE(full.version(),old.version());
        EXPECT_EQ(full.rows(),2u);
        EXPECT_EQ(full.pinned(),ram);
        auto packed = store.lease(0,0,true);
        EXPECT_FALSE(packed.pinned());
        EXPECT_NE(packed.data(), full.data());

        store.begin(2,1);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,2),0x41,2048,stream), cudaSuccess);
        PageView table[2]{};
        store.describe(0,3,true,table);
        EXPECT_EQ(table[0].format,Format::int8);
        EXPECT_EQ(table[0].data,packed.data());
        EXPECT_EQ(table[1].format,Format::bf16);
        EXPECT_EQ(table[1].rows,1);
        store.describe(0,3,false,table);
        EXPECT_EQ(table[0].format,Format::bf16);
        store.describe(0,3,false,table);
        EXPECT_EQ(store.stats().h2d,ram ? 4096u : 0u);
        store.describe(0,3,true,table);
        EXPECT_EQ(table[0].format,Format::int8);
        store.describe(0,3,false,table);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<unsigned char> data(4096);
        ASSERT_EQ(cudaMemcpy(data.data(),table[0].data,data.size(),cudaMemcpyDeviceToHost),cudaSuccess);
        EXPECT_TRUE(std::all_of(data.begin(),data.begin()+2048,[](auto x){return x == 0x3f;}));
        EXPECT_TRUE(std::all_of(data.begin()+2048,data.end(),[](auto x){return x == 0x40;}));
        EXPECT_EQ(store.stats().h2d,ram ? 8192u : 0u);
        EXPECT_EQ(store.stats().d2h,(ram ? 8192u : 0u) + 2*sizeof(int));
        store.reset();
        EXPECT_EQ(store.position(),0u);
        const auto kept = store.stats(); // retained original, COW version and packed lease
        EXPECT_EQ(kept.live_device,4096u + (ram ? 0u : 4096u) + 2080u);
        EXPECT_EQ(kept.live_pinned,ram ? 4096u : 0u);
        EXPECT_EQ(kept.live_device + kept.available_device,empty.available_device);
        EXPECT_EQ(kept.live_pinned + kept.available_pinned,empty.available_pinned);
        EXPECT_GE(kept.peak_device,kept.live_device);
        EXPECT_GE(kept.peak_pinned,kept.live_pinned);
        EXPECT_THROW((void)store.lease(0,0), std::logic_error);
        ASSERT_EQ(cudaMemcpy(data.data(),old.data(),2048,cudaMemcpyDeviceToHost),cudaSuccess);
        EXPECT_TRUE(std::all_of(data.begin(),data.begin()+2048,[](auto x){return x == 0x3f;}));
    }
}

TEST_F(Q4CudaPages, ExhaustedLeasedVersionsCanBeRetriedAfterRelease) {
    PageStore store({1,4,4,2048,0,1,false}, {}, stream);
    auto append = [&](size_t row) {
        store.begin(row,1);
        ASSERT_EQ(cudaMemsetAsync(store.append(0,row),0,2048,stream), cudaSuccess);
        store.seal();
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        store.commit();
    };
    append(0);
    {
        auto first = store.lease(0,0);
        append(1);
        auto second = store.lease(0,0);
        EXPECT_NE(first.version(),second.version());
        EXPECT_THROW(store.begin(2,1), std::runtime_error);
        EXPECT_TRUE(store.cancel());
        EXPECT_EQ(store.position(),2u);
    }
    append(2);
    EXPECT_EQ(store.position(),3u);
}

TEST_F(Q4CudaPages, DecoderRollbackRetryDecodeAndPromptContinuation) {
    CudaVector<float> k(512), v(512), q(4096), gate(4096), out(4096);
    CudaVector<int> ids(2051);
    // Select only the first token. The first value is exactly 0.25 in
    // original storage and rounds to zero with a unit INT8 scale.
    std::vector<int> selected(2051,-1);
    selected[0] = 0;
    ids.upload(selected);
    std::vector<float> value(512,127.f);
    value[0] = .25f;
    v.upload(value);
    std::vector<uint32_t> words(21);
    for (size_t i = 0; i < words.size(); ++i) words[i] = 100 + uint32_t(i);
    const std::span<const uint32_t> prompt(words);

    for (auto mode : {KvMode::gpu, KvMode::ram, KvMode::gpu_int8, KvMode::ram_int8}) {
        SCOPED_TRACE(int(mode));
        const bool lossy = mode == KvMode::gpu_int8 || mode == KvMode::ram_int8;
        DecoderState state(32, mode);
        ASSERT_NE(state.cache(), nullptr);
        EXPECT_THROW((void)state.k(3), std::logic_error);
        auto step = [&](size_t i, int pos) {
            EXPECT_EQ(size_t(pos), state.position()+i);
            // Track all mutable plane types with markers on the decoder's
            // stream. Odd-length tiles must restore the correct PLE phase.
            for (float* plane : {state.recurrent(0),state.conv(38),state.tail(39),state.ple()}) {
                float marker = -1;
                CUDA_CHECK_THROW(cudaMemcpy(&marker,plane,sizeof(float),cudaMemcpyDeviceToHost));
                EXPECT_EQ(marker, float(pos));
            }
            const float next = float(pos+1);
            for (float* plane : {state.recurrent(0),state.conv(38),state.tail(39),state.next_ple()})
                CUDA_CHECK_THROW(cudaMemcpy(plane,&next,sizeof(float),cudaMemcpyHostToDevice));
            for (size_t layer = 0; layer < 10; ++layer)
                state.cache()->attend(layer,pos,k,v,q,ids,gate,out);
        };
        auto check = [&](size_t end, float expected) {
            EXPECT_EQ(state.position(),end);
            const auto prior = state.previous().previous();
            ASSERT_EQ(prior.size(), (std::min)(size_t(2),end));
            for (size_t i = 0; i < prior.size(); ++i)
                EXPECT_EQ(prior[i],words[end-prior.size()+i]);
            float actual = -1;
            CUDA_CHECK_THROW(cudaMemcpy(&actual,out.d_ptr,sizeof(float),cudaMemcpyDeviceToHost));
            EXPECT_EQ(actual, expected);
        };
        state.run(prompt.first(15),step);
        check(15,.125f);
        struct Cancel {};
        auto interrupt = [&](size_t i, int pos) {
            step(i,pos);
            if (i == 1) throw Cancel{};
        };
        EXPECT_THROW(state.run(prompt.subspan(15,2),interrupt),Cancel);
        EXPECT_EQ(state.position(),15u);
        EXPECT_EQ(state.previous().previous().back(),words[14]);
        EXPECT_THROW(state.run(prompt.subspan(15,2),step,Phase::decode),std::invalid_argument);
        state.run(prompt.subspan(15,1),step);
        check(16,.125f);
        state.run(prompt.subspan(16,1),step,Phase::decode);
        check(17,lossy ? 0.f : .125f);
        state.run(prompt.subspan(17,1),step);
        check(18,.125f);
        state.run(prompt.subspan(18,3),step);
        check(21,.125f);
        state.reset();
        EXPECT_TRUE(state.previous().previous().empty());
        state.run(prompt,step);
        check(21,.125f);
    }
}

TEST_F(Q4CudaPages, IndexGraphReplaysPoolAndRankBoundariesExactly) {
    struct Graph {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        ~Graph() {
            if (exec) cudaGraphExecDestroy(exec);
            if (graph) cudaGraphDestroy(graph);
        }
    };
    for (int c : {4096,16544}) {
        const size_t groups = c/4;
        CudaVector<float> proj(640), queries(512), keys(groups*128), tail(384), scores(groups);
        constexpr int ring_rows = 3*16;
        CudaVector<BF> q_norm(128), k_norm(128), ring(1024*ring_rows);
        CudaVector<int> ids(2051), position(1);
        // Nonzero, nonuniform normalization weights exercise the RoPE and
        // score paths, including selection across multiple complete groups.
        std::vector<BF> norms;
        for (auto v : test_utils::random_uniform(128,321,.5f,1.5f)) norms.emplace_back(v);
        q_norm.upload(norms);
        std::reverse(norms.begin(),norms.end());
        k_norm.upload(norms);
        proj.upload(test_utils::random_uniform(640,123));
        const auto initial_keys = test_utils::random_uniform(groups*128,456);
        const auto initial_tail = test_utils::random_uniform(384,789);
        Indexer op{0,1,c,{proj,640},{q_norm,128},{k_norm,128},{queries,512},
                   {keys,groups*128},{tail,384},{scores,groups},{ids,2051}};
        Graph variants[4];
        for (int v=0; v<(c>4096 ? 4 : 2); ++v) {
            auto& g = variants[v];
            ASSERT_EQ(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),cudaSuccess);
            const auto code = decode_indexer(op,position,(v&1)!=0,v>=2,stream);
            const auto append = decode_append(queries,proj,ring,ring_rows,position,stream);
            ASSERT_EQ(cudaStreamEndCapture(stream,&g.graph),cudaSuccess);
            ASSERT_EQ(code,cudaSuccess);
            ASSERT_EQ(append,cudaSuccess);
            ASSERT_EQ(cudaGraphInstantiate(&g.exec,g.graph,0),cudaSuccess);
        }
        for (int p : {0,1,2,3,7,47,48,2047,2048,4095,4096,4099,8191,16384,16543,0}) {
            if (p>=c) continue;
            SCOPED_TRACE(::testing::Message() << "capacity " << c << " position " << p);
            std::vector<float> q[2], k[2], t[2];
            std::vector<BF> rows[2];
            std::vector<int> selected[2];
            for (int replay : {0,1}) {
                keys.upload(initial_keys);
                tail.upload(initial_tail);
                position.upload({p});
                test_utils::poison(ids);
                test_utils::poison(queries);
                test_utils::poison(scores);
                test_utils::poison(ring);
                ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
                if (replay) {
                    const int variant = 2*(p>=4096) + (p%4==3);
                    ASSERT_EQ(cudaGraphLaunch(variants[variant].exec,stream),cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
                } else {
                    op.start = p;
                    ASSERT_EQ(c<=4096 ? launch_indexer(op,nullptr,true) : connected_indexer(op,true),cudaSuccess);
                    const int row = ((p/16)%3)*16 + p%16;
                    ASSERT_EQ(launch_append_bf16({queries,512},{proj,512},
                        {ring.d_ptr+row*1024,1024},nullptr),cudaSuccess);
                    ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
                }
                ring.download(rows[replay]);
                queries.download(q[replay]);
                keys.download(k[replay]);
                tail.download(t[replay]);
                ids.download(selected[replay]);
            }
            ASSERT_EQ(std::memcmp(q[0].data(),q[1].data(),512*sizeof(float)),0);
            ASSERT_EQ(std::memcmp(k[0].data(),k[1].data(),groups*128*sizeof(float)),0);
            ASSERT_EQ(std::memcmp(t[0].data(),t[1].data(),384*sizeof(float)),0);
            ASSERT_EQ(std::memcmp(rows[0].data(),rows[1].data(),1024*ring_rows*sizeof(BF)),0);
            ASSERT_EQ(selected[0],selected[1]);
        }
    }
}

TEST_F(Q4CudaPages, OccupancyQueryChecksPhaseAndOutput) {
    int blocks = 0;
    EXPECT_EQ(paged_active_blocks(Phase::prefill,nullptr),cudaErrorInvalidValue);
    EXPECT_EQ(paged_active_blocks(static_cast<Phase>(99),&blocks),cudaErrorInvalidValue);
    for (auto phase : {Phase::prefill, Phase::decode}) {
        blocks = 0;
        ASSERT_EQ(paged_active_blocks(phase,&blocks),cudaSuccess);
        EXPECT_GT(blocks,0);
    }
}

} // namespace
#endif

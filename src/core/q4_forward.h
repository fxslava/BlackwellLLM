#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "q4_offload.h"
#include "q4_record.h"
#include "q4_state.h"
#include "kernels/q4_portable.cuh"
#include "kernels/bf16_linear.cuh"
#include "kernels/full_attention.cuh"
#include "kernels/moe_experts.cuh"
#include "kernels/q4_gemm.cuh"
#include "kernels/q4_indexer.cuh"
#include "kernels/q4_ple.cuh"
#include "kernels/ssm_kernels.cuh"
#include <algorithm>
#include <functional>
#include <type_traits>
#include <string>

namespace blackwell::qwen4 {

// All weights are immutable device views. Trace must consume its view on
// the legacy stream before returning. It may throw to abort the transaction.
using WeightLookup = std::function<MixView<const __nv_bfloat16>(const std::string&)>;
using Trace = std::function<void(int, const char*, const void*, size_t)>;

enum class Arithmetic { ordered, numpy, bf16 };

namespace decoder_detail {

inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

inline void require_success(const int* status) {
    int invalid;
    check(cudaMemcpy(&invalid, status, sizeof(int), cudaMemcpyDeviceToHost));
    if (invalid) throw std::runtime_error("Invalid Q4 activation, embedding or scale");
}

// Copy by value to reclaim temporary buffers after each branch. All reuse
// is ordered by the legacy stream or the explicit expert batch join.
struct Scratch {
    std::span<float> free;
    template<class T = float>
    T* take(size_t n) {
        static_assert(alignof(T) <= alignof(float) && sizeof(T) <= sizeof(float));
        const size_t words = (n * sizeof(T) + sizeof(float) - 1) / sizeof(float);
        if (words > free.size()) throw std::length_error("Q4 scratch exhausted");
        T* p = reinterpret_cast<T*>(free.data());
        free = free.subspan(words);
        return p;
    }
};

struct Step {
    static constexpr int H = 2048, D = 4*H, R = 256, I = 512, V = 248320;
    const WeightLookup& lookup;
    const Trace& trace;
    DecoderState& state;
    int position;
    bool numpy;
    bool native;
    std::stop_token stop;
    int layer = 0;
    std::string prefix = "model.language_model.";

    template<class T>
    void emit(const char* name, const T* ptr, size_t count) const {
        if (trace) trace(layer, name, ptr, count * sizeof(T));
    }

    using Weight = MixView<const __nv_bfloat16>;
    Weight weight(const std::string& key, size_t count) const {
        const auto w = lookup(key);
        if (!valid(w, count)) throw std::invalid_argument("Invalid Q4 weight " + key);
        return w;
    }

    void project(const std::string& key, const float* x, float* y, int n, int k = H, int rows = 1) const {
        const auto w = weight(key + ".weight", size_t(n)*k);
        if (numpy) portable::project(w.data,x,y,n,k);
        else launch_bf16_gemv_batched(w.data, x, y, n, k, rows, nullptr, native);
        check(cudaGetLastError());
    }

    void read(const std::string& name, const float* x, float* mixed, float* injection, Scratch tmp, int rows = 1) const {
        const size_t t = rows;
        const auto base = prefix + name + ".";
        HcRead op{rows, H, R, {x,t*D},
            weight(base+"hc_norm.weight", D), weight(base+"input_mix_weight_down.weight", R*D),
            weight(base+"input_mix_weight_up.weight", D*R),
            injection ? weight(base+"block_inject_weight.weight", 4*D) : Weight{},
            {tmp.take(t*D), t*D}, {tmp.take(t*R), t*R}, {tmp.take(t*D), t*D}, {mixed,t*H},
            {injection, injection ? t*4 : 0u}};
        if (numpy) {
            portable::read(op);
            check(cudaGetLastError());
        } else check(launch_hc_read(op, nullptr, native));
    }

    void join(const float* x, const float* block, const float* injection, float* y, int rows = 1) const {
        const size_t t = rows;
        if (numpy) {
            portable::join(x,block,injection,y);
            check(cudaGetLastError());
        } else check(launch_hc_join({x,t*D}, {block,t*H}, {injection,t*4}, {y,t*D}, rows, H, nullptr, native));
    }

    void ple(const uint8_t* rows, float scale, const float* x, float* y, Scratch tmp) const {
        const auto base = prefix + "ple.";
        auto* status = tmp.take<int>(1);
        Ple op{1, scale, {rows,H}, {x,D}, {state.ple(),9*D},
            weight(base+"key_proj.weight", D*H), weight(base+"value_proj.weight", H*H),
            weight(base+"norm_key.weight", D), weight(base+"norm_query.weight", D),
            weight(base+"norm_conv.weight", D), weight(base+"conv1d.weight", D*4),
            {tmp.take(H),H}, {tmp.take(D),D}, {tmp.take(H),H}, {tmp.take(D),D},
            {tmp.take(D),D}, {tmp.take(D),D}, {y,D}, {state.next_ple(),9*D}, {status,1}};
        if (numpy) {
            check(launch_ple_decode(op.rows, op.embedding, scale, op.invalid, nullptr));
            portable::ple(op);
            check(cudaGetLastError());
        } else check(launch_ple(op, nullptr, native));
        require_success(status);
        emit("ple", y, D);
    }

    void linear(const float* x, float* result, Scratch tmp) const {
        const auto base = prefix + "linear_attn.";
        const auto promote = [&](const char* name, int count) {
            float* dst = tmp.take(count);
            ssm::launch_bf16_to_f32(weight(base+name, count).data, dst, count);
            return dst;
        };
        auto* conv = promote("conv1d.weight", D*4);
        auto* dt = promote("dt_bias", 32);
        auto* log_a = promote("A_log", 32);
        auto* gamma = promote("norm.weight", 128);
        auto* raw = tmp.take(D);
        auto* qkv = tmp.take(D + 32);
        auto* z = tmp.take(4096);
        auto* a = tmp.take(32);
        auto* b = tmp.take(32);
        project(base+"in_proj_qkv", x, raw, D);
        project(base+"in_proj_z", x, z, 4096);
        project(base+"in_proj_a", x, a, 32);
        project(base+"in_proj_b", x, b, 32);
        if (numpy) {
            auto* values = tmp.take(4096);
            portable::linear(raw,a,b,z,conv,dt,log_a,gamma,state.conv(layer),
                             state.recurrent(layer),qkv,values);
            check(cudaGetLastError());
            project(base+"out_proj",values,result,H,4096);
            return;
        }
        if (native) ssm::launch_q4_gdn_inputs(raw, state.conv(layer), conv, qkv, b, nullptr);
        else ssm::launch_causal_conv1d_update(raw, state.conv(layer), conv, nullptr, qkv, D, 4, true);
        auto* q = tmp.take(4096);
        auto* k = tmp.take(4096);
        auto* v = tmp.take(4096);
        ssm::launch_ssm_split_norm_broadcast(qkv, q, k, v, 16, 32, 128);
        if (!native) ssm::launch_sigmoid_inplace(b, 32);
        auto* out = tmp.take(4096);
        auto* gated = tmp.take(4096);
        ssm::launch_selective_scan_update(q, k, v, nullptr, a, dt, log_a, b,
            state.recurrent(layer), out, 32, 128, 128, false);
        if (native) ssm::launch_q4_gdn_norm(out, z, gamma, gated, nullptr);
        else ssm::launch_sigmoid_rmsnorm_per_head(out, z, gamma, gated, 32, 128, 1.e-6f);
        check(cudaGetLastError());
        project(base+"out_proj", gated, result, H, 4096);
    }

    void full(const float* x, float* result, Scratch tmp) const {
        const auto base = prefix + "self_attn.";
        auto* qg = tmp.take(D);
        auto* q = tmp.take(4096);
        auto* gate = tmp.take(4096);
        // Paged storage only needs temporary FP32 projection outputs.
        auto* cache = state.cache();
        if (cache && !native) throw std::logic_error("Paged QSA requires BF16");
        auto* k = cache ? tmp.take(512) : state.k(layer) + position*512;
        auto* v = cache ? tmp.take(512) : state.v(layer) + position*512;
        project(base+"q_proj", x, qg, D);
        project(base+"k_proj", x, k, 512);
        project(base+"v_proj", x, v, 512);
        launch_qg_split(qg, q, gate, 16, 256);
        check(cudaGetLastError());
        const auto prepare = [&](const char* norm, float* data, int heads) {
            if (numpy) {
                portable::prepare(data,weight(base+norm,256).data,heads,position);
                check(cudaGetLastError());
                return;
            }
            const size_t count = size_t(heads)*256;
            if (native) {
                check(launch_native_qk({data,count}, weight(base+norm,256), heads, position, nullptr));
                return;
            }
            check(launch_norm({data,count}, {data,count}, weight(base+norm,256),
                heads, 256, 1.e-6f, true));
            check(launch_partial_rope({data,count}, position, 1, heads, 256, 64, 1.e7f));
        };
        prepare("q_norm.weight", q, 16);
        prepare("k_norm.weight", k, 2);
        const int c = state.capacity();
        const size_t groups = c/4;
        auto* iqk = tmp.take(640);
        auto* ids = tmp.take<int>(2051);
        project(base+"indexer.index_qk_proj", x, iqk, 640);
        check(launch_indexer({position, 1, c, {iqk,640},
            weight(base+"indexer.q_layernorm.weight",128), weight(base+"indexer.k_layernorm.weight",128),
            {tmp.take(512),512}, {state.keys(layer),groups*128}, {state.tail(layer),384},
            {tmp.take(groups),groups}, {ids,2051}}, nullptr, native));
        emit("index_ids", ids, 2051);
        auto* out = tmp.take(4096);
        if (cache) {
            cache->attend(layer/4,position,k,v,q,ids,gate,out);
        } else {
            SelectedAttention attention{position, 1, c, {q,4096}, {state.k(layer),size_t(c)*512},
                {state.v(layer),size_t(c)*512}, {ids,2051}, {out,4096}};
            if (numpy) portable::attend(attention,gate);
            else if (native) check(launch_selected_attention(attention, nullptr, {gate,4096}));
            else {
                check(launch_selected_attention(attention, nullptr));
                launch_gate_sigmoid_mul(out, gate, 4096);
            }
        }
        check(cudaGetLastError());
        project(base+"o_proj", out, result, H, 4096);
    }

    void expert(const uint8_t* record, const float* x, float* down, Scratch tmp,
                cudaStream_t stream, const float* factors, int* flags, int rows = 1,
                uint8_t* quant = nullptr, const uint8_t* replay = nullptr) const {
        const size_t t = rows;
        using Record = Nvfp4Record;
        float local[6];
        if (!factors) {
            check(cudaMemcpy(local, record + Record::pair_offset(0), sizeof(local), cudaMemcpyDeviceToHost));
            factors = local;
        }
        // Each operation overwrites one flag. Batch outputs remain provisional
        // until all 7 x 8 flags have been checked before the residual join.
        auto* status = flags ? flags : tmp.take<int>(1);
        auto complete = [&] {
            if (flags) ++status;
            else require_success(status);
        };
        auto* blocks = tmp.take(Record::scales);
        // Same E4M3FN bytes as PLE. Apply each projection's global multiplier in GEMM.
        check(launch_ple_decode({record + Record::block_offset(0),Record::scales},
            {blocks,Record::scales}, 1.f, {status,1}, stream));
        complete();
        auto* packed = tmp.take<uint8_t>(t*H/2);
        auto* scales = tmp.take<uint8_t>(t*H/16);
        auto* restored = tmp.take(t*H);
        const auto dot = [&](int p, const float* input, float* output, int n, int k) {
            // Capture packed bytes and local scales in gate, up, down order on the caller stream.
            const size_t offset = p == 0 ? 2048u : (p == 1 ? 0u : 1024u);
            const auto overrides = replay ? GemmView<const uint8_t>{replay+offset/8,t*k/16}
                                          : GemmView<const uint8_t>{};
            check(launch_nvfp4_activation({rows, k, factors[2*p], {input,t*k*sizeof(float)},
                {packed,t*k/2}, {scales,t*k/16}, {restored,t*k*sizeof(float)},
                {status,sizeof(int)},overrides}, stream, native));
            if (quant) {
                check(cudaMemcpyAsync(quant+offset,packed,t*k/2,cudaMemcpyDeviceToDevice,stream));
                check(cudaMemcpyAsync(quant+2304+offset/8,scales,t*k/16,cudaMemcpyDeviceToDevice,stream));
            }
            complete();
            constexpr size_t groups = Record::scales / 3;
            check(launch_e2m1_gemm({rows, n, k, native ? factors[2*p] : 1.f, factors[2*p+1], {restored,t*k*sizeof(float)},
                {record + Record::weight_offset(p), Record::packed/3},
                {blocks + p*groups, groups*sizeof(float)}, {output,t*n*sizeof(float)},
                {status,sizeof(int)}}, stream,!native && (numpy || p != 0),native));
            complete();
        };
        auto* gate = tmp.take(t*I);
        auto* up = tmp.take(t*I);
        auto* mid = tmp.take(t*I);
        dot(1, x, gate, I, H);
        dot(2, x, up, I, H);
        for (int i = 0; i < rows; ++i)
            portable::swiglu(gate+i*I,up+i*I,mid+i*I,true,stream,native);
        check(cudaGetLastError());
        dot(0, mid, down, H, I);
    }

    // A failed conversion can suppress downstream writes. Clear the full
    // provisional span, including the expert's temporary gate and up rows.
    static void clear_expert(float* down, Scratch region, size_t rows, cudaStream_t stream) {
        region.take(Nvfp4Record::scales);
        region.take<uint8_t>(rows*(H/2 + H/16));
        region.take(rows*(H + 3*I));
        check(cudaMemsetAsync(down,0,(region.free.data()-down)*sizeof(float),stream));
    }

    // Per layer, each bit denotes one validated routing row. Expert order
    // determines reduction order. M is the number of real users of a record.
    void grouped(const float* x, float* routed, float* scores, const int* ids,
                 ExclusiveExperts& experts, Scratch tmp, int rows) const {
        constexpr size_t batch = moe::ExpertCache::kBatch;
        if (!native || rows < 2 || rows > int(batch)) throw std::invalid_argument("Q4 group size");
        std::array<int,batch*8> selected{};
        std::array<float,batch*8> probabilities{};
        check(cudaMemcpy(selected.data(),ids,rows*8*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(probabilities.data(),scores,rows*8*sizeof(float),cudaMemcpyDeviceToHost));
        std::array<uint8_t,256> masks{};
        for (int i=0; i<rows; ++i) {
            experts.validate_route({selected.data()+8*i,8},{probabilities.data()+8*i,8});
            for (int j=0; j<8; ++j) {
                const int id = selected[i*8+j];
                if (id < 0 || id >= 256) throw std::invalid_argument("Q4 router ID");
                masks[id] |= static_cast<uint8_t>(1u << i);
            }
        }
        for (int i=0; i<rows; ++i) portable::round_scores(scores+8*i);
        check(cudaGetLastError());
        emit("scores",scores,rows*8);
        auto* ranks = tmp.take<int>(8);
        constexpr int ordinal[] = {0,1,2,3,4,5,6,7};
        check(cudaMemcpy(ranks,ordinal,sizeof(ordinal),cudaMemcpyHostToDevice));
        check(cudaMemsetAsync(routed,0,rows*H*sizeof(float)));
        auto* flags = tmp.take<int>(ExclusiveExperts::batch_flags);
        auto* input = tmp.take(rows*H);
        auto* down = tmp.take(rows*H);
        const auto compute = experts.stream();
        for (int id=0; id<256;) {
            std::array<int,batch> demand{};
            std::array<uint8_t,batch> members{};
            size_t count = 0;
            for (; id<256 && count<batch; ++id) {
                if (!masks[id]) continue;
                demand[count] = id;
                members[count++] = masks[id];
            }
            if (!count) break;
            check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
            experts.dispatch_group(layer,{demand.data(),count},{members.data(),count},
                [&](size_t j,const uint8_t* record) {
                    int m = 0;
                    for (int i=0; i<rows; ++i) if (members[j] & (1u<<i)) {
                        check(cudaMemcpyAsync(input+m*H,x+i*H,H*sizeof(float),cudaMemcpyDeviceToDevice,compute));
                        ++m;
                    }
                    // Invalid scales may suppress writes. Never consume a
                    // previous group's provisional data in the failed group.
                    clear_expert(down,tmp,m,compute);
                    expert(record,input,down,tmp,compute,experts.factors(layer,demand[j]),
                           flags+j*ExclusiveExperts::flags_per_expert,m);
                    int row = 0;
                    for (int i=0; i<rows; ++i) if (members[j] & (1u<<i)) {
                        const auto* first = selected.data()+8*i;
                        const auto rank = std::find(first,first+8,demand[j])-first;
                        portable::scatter_bf16(down+row*H,ranks+rank,scores+8*i,routed+i*H,compute);
                        ++row;
                    }
                    check(cudaGetLastError());
                },stop);
            experts.check_batch(flags);
        }
    }

    void ffn(const float* x, float* result, ExclusiveExperts& experts, Scratch tmp, int rows = 1) const {
        const auto base = prefix + "mlp.";
        auto* logits = tmp.take(rows*256);
        auto* ids = tmp.take<int>(rows*8);
        auto* scores = tmp.take(rows*8);
        // This diagnostic worktree exposes activation boundaries to Golden.
        // Keep the expert operand independent of the router operand.
        const float* router_input = x;
        if (native && trace && rows == 1) {
            float* snapshot = tmp.take(H);
            check(cudaMemcpyAsync(snapshot, x, H*sizeof(float), cudaMemcpyDeviceToDevice));
            emit("router_input", snapshot, H);
            router_input = snapshot;
        }
        project(base+"gate", router_input, logits, 256, H, rows);
        check(moe::launch_router_topk(logits, ids, scores, rows, 256, 8));
        if (numpy) {
            portable::scores(logits,ids,scores);
            check(cudaGetLastError());
        }
        emit("router", logits, rows*256);
        emit("ids", ids, rows*8);
        if (native && trace && rows == 1) emit("router_scores", scores, 8);
        const bool hybrid = experts.hybrid();
        struct Route {
            std::array<int,8> ids;
            std::array<float,8> scores;
        } route{};
        static_assert(std::is_trivially_copyable_v<Route> && sizeof(Route) == 16*sizeof(float));
        if (rows == 1) check(cudaMemcpy(&route, ids, sizeof(route), cudaMemcpyDeviceToHost));
        auto* gate = tmp.take(rows*I);
        auto* up = tmp.take(rows*I);
        auto* mid = tmp.take(rows*I);
        auto* shared = tmp.take(rows*H);
        auto* scalar = tmp.take(rows);
        const auto project_shared = [&] {
            project(base+"shared_expert.gate_proj", x, gate, I, H, rows);
            project(base+"shared_expert.up_proj", x, up, I, H, rows);
            if (numpy || native) {
                for (int i=0; i<rows; ++i)
                    portable::swiglu(gate+i*I,up+i*I,mid+i*I,false,nullptr,native);
            } else moe::expert_swiglu(gate, up, I, 1, I, mid);
            check(cudaGetLastError());
            project(base+"shared_expert.down_proj", mid, shared, H, I, rows);
            project(base+"shared_expert_gate", x, scalar, 1, H, rows);
        };
        auto* routed = tmp.take(rows*H);
        if (rows > 1) {
            project_shared();
            grouped(x,routed,scores,ids,experts,tmp,rows);
            check(cudaMemsetAsync(result,0,rows*H*sizeof(float)));
            for (int i=0; i<rows; ++i)
                portable::finish(routed+i*H,shared+i*H,scalar+i,result+i*H,true);
            check(cudaGetLastError());
            emit("routed",routed,rows*H);
            emit("shared",shared,rows*H);
            return;
        }
        if (native) {
            portable::round_scores(scores);
            check(cudaGetLastError());
        }
        emit("scores", scores, 8);
        if (!hybrid) project_shared();

        // Visit experts in ascending ID order. Keep the original route rank
        // for scatter_add so its score stays paired with the right expert.
        std::array<int,8> ranks{0,1,2,3,4,5,6,7};
        std::sort(ranks.begin(), ranks.end(), [&](int a, int b) { return route.ids[a] < route.ids[b]; });
        std::array<int,8> ordered;
        std::array<float,8> weights;
        for (size_t j = 0; j < ranks.size(); ++j) {
            ordered[j] = route.ids[ranks[j]];
            weights[j] = route.scores[ranks[j]];
        }
        auto* routes = tmp.take<int>(8);
        auto* down = tmp.take(hybrid ? ranks.size()*H : H);
        const auto compute = experts.stream();
        auto* flags = compute ? tmp.take<int>(ExclusiveExperts::batch_flags) : nullptr;
        const auto prepare = [&] {
            if (hybrid) project_shared();
            check(cudaMemcpy(routes, ranks.data(), sizeof(ranks), cudaMemcpyHostToDevice));
            check(cudaMemsetAsync(routed, 0, H*sizeof(float)));
            if (flags) {
                // Invalid scales/activations can suppress writes. Clear all
                // provisional rows, including flags for unused GPU ranks.
                clear_expert(down,tmp,1,nullptr);
            }
        };
        const auto add = [&](const float* row, size_t rank, cudaStream_t stream) {
            if (native) portable::scatter_bf16(row, routes + rank, scores, routed, stream);
            else moe::scatter_add(row, routes + rank, scores, 1, H, 8, routed, stream);
            check(cudaGetLastError());
        };
        if (hybrid) {
            const auto offsets = experts.hybrid_dispatch(layer, ordered, weights, x, down, flags,
                prepare, [&](int id, const uint8_t* record, float* row, int* status) {
                    expert(record, x, row, tmp, compute, experts.factors(layer,id), status);
                }, stop, native);
            // The GPU status join is complete. The batched CPU upload and
            // these ordered adds share the legacy stream with the residual.
            for (size_t j = 0; j < ranks.size(); ++j) {
                add(down + offsets[j]*H, j, nullptr);
            }
        } else {
            auto* quant = native && trace ? tmp.take<uint8_t>(8*2592) : nullptr;
            auto* replay = quant ? tmp.take<uint8_t>(8*288) : nullptr;
            prepare(); // clear_expert zeros provisional scratch, including replay.
            if (replay) {
                check(cudaMemsetAsync(replay,0,8*288));
                emit("replay",replay,8*288);
            }
            size_t j = 0;
            experts.dispatch(layer, ordered, weights, [&](int id, float, const uint8_t* record) {
                expert(record, x, down, tmp, compute, experts.factors(layer,id),
                       flags ? flags+ExclusiveExperts::flags_per_expert*j : nullptr,1,
                       quant ? quant+2592*ranks[j] : nullptr,replay ? replay+288*ranks[j] : nullptr);
                add(down, j++, compute);
            },stop);
            if (flags) experts.check_batch(flags);
            if (quant) emit("quant",quant,8*2592);
        }
        check(cudaMemsetAsync(result, 0, H*sizeof(float)));
        if (numpy || native) portable::finish(routed,shared,scalar,result,native);
        else moe::finish_ffn(routed, shared, scalar, 1, H, result);
        check(cudaGetLastError());
        emit("routed", routed, H);
        emit("shared", shared, H);
    }
};

} // namespace decoder_detail

// State and expert owners are transactional. The caller fences before
// publishing, so no additional stream synchronization is needed here.
inline const float* forward_tile(std::span<const uint32_t> tokens, int p, DecoderState& state,
        ExclusiveExperts& experts, const WeightLookup& lookup, const uint8_t* d_ple_rows, float ple_scale,
        std::span<float> d_scratch, const Trace& trace, const std::function<void()>& wait_ple,
        Arithmetic arithmetic, std::stop_token stop) {
    using decoder_detail::Step;
    using decoder_detail::check;
    constexpr int H = Step::H, D = Step::D;
    const bool numpy = arithmetic == Arithmetic::numpy;
    const auto t = tokens.size();
    if (!t || t > moe::ExpertCache::kBatch || p < 0 || p >= state.capacity() ||
        t > size_t(state.capacity()-p) || (numpy && (p >= 4 || experts.stream())) ||
        (t > 1 && (arithmetic != Arithmetic::bf16 || !state.cache() || experts.hybrid() || !experts.stream())) ||
        !lookup || !d_ple_rows || !std::isfinite(ple_scale) || ple_scale <= 0 ||
        d_scratch.size() < 524288 || !valid(MixView<float>{d_scratch.data(),d_scratch.size()}, d_scratch.size()) ||
        overlaps(MixView<float>{d_scratch.data(),d_scratch.size()}, MixView<const uint8_t>{d_ple_rows,t*H}))
        throw std::invalid_argument("Invalid Q4 forward inputs");
    decoder_detail::Scratch tmp{d_scratch};
    Step step{lookup, trace, state, p, numpy, arithmetic == Arithmetic::bf16, stop};
    const int rows = static_cast<int>(t);
    auto* x = tmp.take(t*D);
    auto* y = tmp.take(t*D);
    auto* mixed = tmp.take(t*H);
    auto* injection = tmp.take(t*4);
    auto* block = tmp.take(t*H);
    const auto embedding = step.weight(step.prefix+"embed_tokens.weight", Step::V*H);
    for (int i=0; i<rows; ++i) {
        if (tokens[i] >= Step::V) throw std::out_of_range("Q4 token");
        for (int s = 0; s < 4; ++s)
            ssm::launch_bf16_to_f32(embedding.data + tokens[i]*H, x + i*D + s*H, H);
    }
    check(cudaGetLastError());

    for (; step.layer < 40; ++step.layer) {
        if (stop.stop_requested()) throw OperationCancelled("Cancelled Q4 layer");
        step.prefix = "model.language_model.layers." + std::to_string(step.layer) + ".";
        step.emit("input", x, t*D);
        if (step.layer == 1) {
            if (wait_ple) wait_ple();
            for (int i=0; i<rows; ++i) {
                step.ple(d_ple_rows+i*H, ple_scale, x+i*D, y+i*D, tmp);
                if (rows > 1) state.advance_ple();
            }
            std::swap(x,y);
        }
        step.read("attn_hyper_connection", x, mixed, injection, tmp, rows);
        if (step.native && trace && rows == 1) step.emit("attn_mix", injection, 4);
        step.emit("attn_input", mixed, t*H);
        // Keep causal updates ordered within each layer, including the
        // indexer's four-row boundaries and the recurrent convolution.
        for (int i=0; i<rows; ++i) {
            step.position = p+i;
            if (step.layer % 4 == 3) step.full(mixed+i*H, block+i*H, tmp);
            else step.linear(mixed+i*H, block+i*H, tmp);
        }
        if (step.native && trace && rows == 1) {
            if (step.layer % 4 != 3) {
                step.emit("state", state.recurrent(step.layer), 32*128*128);
                step.emit("conv", state.conv(step.layer), 8192*3);
            } else if (!state.cache()) {
                step.emit("keys", state.k(step.layer) + p*512, 512);
                step.emit("values", state.v(step.layer) + p*512, 512);
            }
        }
        step.emit("attn", block, t*H);
        step.join(x,block,injection,y,rows);
        step.emit("attn_join", y, t*D);
        step.read("mlp_hyper_connection", y, mixed, injection, tmp,rows);
        if (step.native && trace && rows == 1) step.emit("mlp_mix", injection, 4);
        step.emit("mlp_input", mixed, t*H);
        step.ffn(mixed, block, experts, tmp,rows);
        if (step.native && trace && rows == 1) step.emit("block", block, H);
        step.join(y,block,injection,x,rows);
        step.emit("output", x, t*D);
    }
    step.prefix = "model.language_model.";
    step.read("hyper_connection_mixer", x, mixed, nullptr, tmp,rows);
    auto* logits = tmp.take(Step::V);
    for (int i=0; i<rows; ++i) {
        step.emit("hidden", mixed+i*H, H);
        step.project("lm_head", mixed+i*H, logits, Step::V);
        step.emit("logits", logits, Step::V);
    }
    return logits;
}

} // namespace blackwell::qwen4
#endif

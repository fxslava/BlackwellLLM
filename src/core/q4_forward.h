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

    void project(const std::string& key, const float* x, float* y, int n, int k = H) const {
        const auto w = weight(key + ".weight", size_t(n)*k);
        if (numpy) portable::project(w.data,x,y,n,k);
        else launch_bf16_gemv_batched(w.data, x, y, n, k, 1, nullptr, native);
        check(cudaGetLastError());
    }

    void read(const std::string& name, const float* x, float* mixed, float* injection, Scratch tmp) const {
        const auto base = prefix + name + ".";
        HcRead op{1, H, R, {x,D},
            weight(base+"hc_norm.weight", D), weight(base+"input_mix_weight_down.weight", R*D),
            weight(base+"input_mix_weight_up.weight", D*R),
            injection ? weight(base+"block_inject_weight.weight", 4*D) : Weight{},
            {tmp.take(D), D}, {tmp.take(R), R}, {tmp.take(D), D}, {mixed,H},
            {injection, injection ? 4u : 0u}};
        if (numpy) {
            portable::read(op);
            check(cudaGetLastError());
        } else check(launch_hc_read(op, nullptr, native));
    }

    void join(const float* x, const float* block, const float* injection, float* y) const {
        if (numpy) {
            portable::join(x,block,injection,y);
            check(cudaGetLastError());
        } else check(launch_hc_join({x,D}, {block,H}, {injection,4}, {y,D}, 1, H, nullptr, native));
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
                cudaStream_t stream, const float* factors, int* flags) const {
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
        auto* packed = tmp.take<uint8_t>(H/2);
        auto* scales = tmp.take<uint8_t>(H/16);
        auto* restored = tmp.take(H);
        const auto dot = [&](int p, const float* input, float* output, int n, int k) {
            check(launch_nvfp4_activation({1, k, factors[2*p], {input,k*sizeof(float)},
                {packed,size_t(k)/2}, {scales,size_t(k)/16}, {restored,k*sizeof(float)},
                {status,sizeof(int)}}, stream, native));
            complete();
            constexpr size_t groups = Record::scales / 3;
            check(launch_e2m1_gemm({1, n, k, native ? factors[2*p] : 1.f, factors[2*p+1], {restored,k*sizeof(float)},
                {record + Record::weight_offset(p), Record::packed/3},
                {blocks + p*groups, groups*sizeof(float)}, {output,n*sizeof(float)},
                {status,sizeof(int)}}, stream,!native && (numpy || p != 0),native));
            complete();
        };
        auto* gate = tmp.take(I);
        auto* up = tmp.take(I);
        auto* mid = tmp.take(I);
        dot(1, x, gate, I, H);
        dot(2, x, up, I, H);
        portable::swiglu(gate,up,mid,true,stream,native);
        check(cudaGetLastError());
        dot(0, mid, down, H, I);
    }

    void ffn(const float* x, float* result, ExclusiveExperts& experts, Scratch tmp) const {
        const auto base = prefix + "mlp.";
        auto* logits = tmp.take(256);
        auto* ids = tmp.take<int>(8);
        auto* scores = tmp.take(8);
        project(base+"gate", x, logits, 256);
        check(moe::launch_router_topk(logits, ids, scores, 1, 256, 8));
        if (numpy) {
            portable::scores(logits,ids,scores);
            check(cudaGetLastError());
        }
        emit("router", logits, 256);
        emit("ids", ids, 8);
        if (!native) emit("scores", scores, 8);
        const bool hybrid = experts.hybrid();
        struct Route {
            std::array<int,8> ids;
            std::array<float,8> scores;
        } route;
        static_assert(std::is_trivially_copyable_v<Route> && sizeof(Route) == 16*sizeof(float));
        if (hybrid) {
            // The two adjacent scratch slices form one router row.
            check(cudaMemcpy(&route, ids, sizeof(route), cudaMemcpyDeviceToHost));
        } else {
            check(cudaMemcpy(route.ids.data(), ids, sizeof(route.ids), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(route.scores.data(), scores, sizeof(route.scores), cudaMemcpyDeviceToHost));
        }

        // Validate the normalized FP32 dispatch probabilities, then use
        // the checkpoint's BF16 weights for the trace and accumulation.
        if (native) {
            portable::round_scores(scores);
            check(cudaGetLastError());
            emit("scores", scores, 8);
        }
        auto* gate = tmp.take(I);
        auto* up = tmp.take(I);
        auto* mid = tmp.take(I);
        auto* shared = tmp.take(H);
        auto* scalar = tmp.take(1);
        const auto project_shared = [&] {
            project(base+"shared_expert.gate_proj", x, gate, I);
            project(base+"shared_expert.up_proj", x, up, I);
            if (numpy || native) portable::swiglu(gate,up,mid,false,nullptr,native);
            else moe::expert_swiglu(gate, up, I, 1, I, mid);
            check(cudaGetLastError());
            project(base+"shared_expert.down_proj", mid, shared, H, I);
            project(base+"shared_expert_gate", x, scalar, 1);
        };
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
        auto* routed = tmp.take(H);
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
                Scratch region = tmp;
                region.take(Nvfp4Record::scales);
                region.take<uint8_t>(H/2 + H/16);
                region.take(H + 3*I);
                check(cudaMemsetAsync(down, 0, (region.free.data() - down)*sizeof(float)));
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
            prepare();
            size_t j = 0;
            experts.dispatch(layer, ordered, weights, [&](int id, float, const uint8_t* record) {
                expert(record, x, down, tmp, compute, experts.factors(layer,id),
                       flags ? flags+ExclusiveExperts::flags_per_expert*j : nullptr);
                add(down, j++, compute);
            },stop);
            if (flags) experts.check_batch(flags);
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

// Run one row in the caller's pending state. Weights, scratch, PLE rows
// and state are separate device allocations. wait_ple must order row DMA
// before layer 1. Caller owns commit, history swap and rollback. Returned
// logits remain in scratch until the next invocation.
inline const float* forward_one(int token, int p, DecoderState& state, ExclusiveExperts& experts,
        const WeightLookup& lookup, const uint8_t* d_ple_rows, float ple_scale,
        std::span<float> d_scratch, Trace trace, const std::function<void()>& wait_ple = {},
        Arithmetic arithmetic = Arithmetic::ordered,
        std::stop_token stop = {}) {
    using decoder_detail::Step;
    using decoder_detail::check;
    constexpr int H = Step::H, D = Step::D;
    const bool numpy = arithmetic == Arithmetic::numpy;
    if (token < 0 || token >= Step::V || p < 0 || p >= state.capacity() || (numpy && (p >= 4 || experts.stream())) ||
        !lookup || !d_ple_rows || !std::isfinite(ple_scale) || ple_scale <= 0 ||
        d_scratch.size() < 524288 || !valid(MixView<float>{d_scratch.data(),d_scratch.size()}, d_scratch.size()) ||
        overlaps(MixView<float>{d_scratch.data(),d_scratch.size()}, MixView<const uint8_t>{d_ple_rows,H}))
        throw std::invalid_argument("Invalid Q4 forward inputs");
    decoder_detail::Scratch tmp{d_scratch};
    Step step{lookup, trace, state, p, numpy, arithmetic == Arithmetic::bf16, stop};
    auto* x = tmp.take(D);
    auto* y = tmp.take(D);
    auto* mixed = tmp.take(H);
    auto* injection = tmp.take(4);
    auto* block = tmp.take(H);
    const auto embedding = step.weight(step.prefix+"embed_tokens.weight", Step::V*H);
    for (int s = 0; s < 4; ++s)
        ssm::launch_bf16_to_f32(embedding.data + token*H, x + s*H, H);
    check(cudaGetLastError());

    for (; step.layer < 40; ++step.layer) {
        step.prefix = "model.language_model.layers." + std::to_string(step.layer) + ".";
        step.emit("input", x, D);
        if (step.layer == 1) {
            if (wait_ple) wait_ple();
            step.ple(d_ple_rows, ple_scale, x, y, tmp);
            std::swap(x,y);
        }
        step.read("attn_hyper_connection", x, mixed, injection, tmp);
        step.emit("attn_input", mixed, H);
        if (step.layer % 4 == 3) step.full(mixed, block, tmp);
        else step.linear(mixed, block, tmp);
        step.emit("attn", block, H);
        step.join(x,block,injection,y);
        step.emit("attn_join", y, D);
        step.read("mlp_hyper_connection", y, mixed, injection, tmp);
        step.emit("mlp_input", mixed, H);
        step.ffn(mixed, block, experts, tmp);
        step.join(y,block,injection,x);
        step.emit("output", x, D);
    }
    step.prefix = "model.language_model.";
    step.read("hyper_connection_mixer", x, mixed, nullptr, tmp);
    step.emit("hidden", mixed, H);
    auto* logits = tmp.take(Step::V);
    step.project("lm_head", mixed, logits, Step::V);
    step.emit("logits", logits, Step::V);
    check(cudaStreamSynchronize(nullptr));
    return logits;
}

} // namespace blackwell::qwen4
#endif

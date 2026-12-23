#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "q4_offload.h"
#include "q4_graphs.h"
#include "q4_order.h"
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
#include <string_view>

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
    struct Name { std::string_view section, field; };
    static constexpr std::string_view root = "model.language_model.";
    std::string& key;
    size_t prefix_size = 0;
    NativeGraphs* graphs = nullptr;
    bool building() const { return graphs && graphs->building(); }

    // WeightLookup consumes its key immediately. Never retain a view into
    // this buffer across calls, including multiple lookups in one initializer.
    void prefix(std::string_view base) {
        key.assign(base);
        prefix_size = key.size();
    }

    template<class T>
    void emit(const char* name, const T* ptr, size_t count) const {
        if (trace) trace(layer, name, ptr, count * sizeof(T));
    }

    using Weight = MixView<const __nv_bfloat16>;
    Weight weight(Name name, size_t count, bool projection = false) const {
        key.resize(prefix_size);
        key.append(name.section).append(name.field);
        if (projection) key.append(".weight");
        const auto w = lookup(key);
        if (!valid(w, count)) throw std::invalid_argument("Invalid Q4 weight " + key);
        return w;
    }

    void project(Name name, const float* x, float* y, int n, int k = H, int rows = 1, cudaStream_t stream = nullptr) const {
        const auto w = weight(name, size_t(n)*k,true);
        if (numpy) portable::project(w.data,x,y,n,k);
        else launch_bf16_gemv_batched(w.data, x, y, n, k, rows, stream, native);
        check(cudaGetLastError());
    }

    void read(std::string_view name, const float* x, float* mixed, float* injection, Scratch tmp, int rows = 1, cudaStream_t stream = nullptr) const {
        const size_t t = rows;
        QSA_RANGE("QSA.hc_read");
        const auto base = name;
        HcRead op{rows, H, R, {x,t*D},
            weight({base,"hc_norm.weight"}, D), weight({base,"input_mix_weight_down.weight"}, R*D),
            weight({base,"input_mix_weight_up.weight"}, D*R),
            injection ? weight({base,"block_inject_weight.weight"}, 4*D) : Weight{},
            {tmp.take(t*D), t*D}, {tmp.take(t*R), t*R}, {tmp.take(t*D), t*D}, {mixed,t*H},
            {injection, injection ? t*4 : 0u}};
        if (numpy) {
            portable::read(op);
            check(cudaGetLastError());
        } else check(launch_hc_read(op, stream, native, graphs && graphs->fused(1)));
    }

    void join(const float* x, const float* block, const float* injection, float* y, int rows = 1, cudaStream_t stream = nullptr) const {
        QSA_RANGE("QSA.hc_join");
        const size_t t = rows;
        if (numpy) {
            portable::join(x,block,injection,y);
            check(cudaGetLastError());
        } else check(launch_hc_join({x,t*D}, {block,t*H}, {injection,t*4}, {y,t*D}, rows, H, stream, native));
    }

    void ple(const uint8_t* rows, float scale, const float* x, float* y, Scratch tmp, int count) const {
        constexpr std::string_view base = "ple.";
        auto* status = tmp.take<int>(1);
        const size_t h = size_t(count)*H, d = size_t(count)*D;
        Ple op{count, scale, {rows,h}, {x,d}, {state.ple(),9*D},
            weight({base,"key_proj.weight"}, D*H), weight({base,"value_proj.weight"}, H*H),
            weight({base,"norm_key.weight"}, D), weight({base,"norm_query.weight"}, D),
            weight({base,"norm_conv.weight"}, D), weight({base,"conv1d.weight"}, D*4),
            {tmp.take(h),h}, {tmp.take(d),d}, {tmp.take(h),h}, {tmp.take(d),d},
            {tmp.take(d),d}, {tmp.take(d),d}, {y,d}, {state.next_ple(),9*D}, {status,1}};
        if (numpy) {
            check(launch_ple_decode(op.rows, op.embedding, scale, op.invalid, nullptr));
            portable::ple(op);
            check(cudaGetLastError());
        } else check(launch_ple(op, nullptr, native));
        require_success(status);
        for (int i=0; i<count; ++i) emit("ple", y+i*D, D);
    }

    void linear(const float* x, float* result, Scratch tmp, int rows = 1, cudaStream_t stream = nullptr) const {
        QSA_RANGE("QSA.gdn");
        constexpr std::string_view base = "linear_attn.";
        if (graphs && graphs->fused(2)) {
            const ssm::Q4GdnWeights w{
                weight({base,"in_proj_qkv"},D*H,true).data,
                weight({base,"in_proj_z"},4096*H,true).data,
                weight({base,"in_proj_a"},32*H,true).data,
                weight({base,"in_proj_b"},32*H,true).data,
                weight({base,"conv1d.weight"},D*4).data,
                weight({base,"dt_bias"},32).data,
                weight({base,"A_log"},32).data,
                weight({base,"norm.weight"},128).data};
            auto* work = tmp.take(ssm::Q4GdnWeights::work_words);
            auto* gated = tmp.take(4096);
            check(ssm::launch_q4_gdn_decode(w,x,state.conv(layer),state.recurrent(layer),
                                            work,gated,stream));
            project({base,"out_proj"},gated,result,H,4096,1,stream);
            return;
        }
        const auto promote = [&](const char* name, int count) {
            float* dst = tmp.take(count);
            ssm::launch_bf16_to_f32(weight({base,name}, count).data, dst, count,stream);
            return dst;
        };
        auto* conv = promote("conv1d.weight", D*4);
        auto* dt = promote("dt_bias", 32);
        auto* log_a = promote("A_log", 32);
        auto* gamma = promote("norm.weight", 128);
        auto* raw = tmp.take(rows*D);
        auto* qkv = tmp.take(rows*D + 32);
        auto* z = tmp.take(rows*4096);
        auto* a = tmp.take(rows*32);
        auto* b = tmp.take(rows*32);
        project({base,"in_proj_qkv"}, x, raw, D,H,rows,stream);
        project({base,"in_proj_z"}, x, z, 4096,H,rows,stream);
        project({base,"in_proj_a"}, x, a, 32,H,rows,stream);
        project({base,"in_proj_b"}, x, b, 32,H,rows,stream);
        if (numpy) {
            auto* values = tmp.take(4096);
            portable::linear(raw,a,b,z,conv,dt,log_a,gamma,state.conv(layer),
                             state.recurrent(layer),qkv,values);
            check(cudaGetLastError());
            project({base,"out_proj"},values,result,H,4096);
            return;
        }
        if (native) ssm::launch_q4_gdn_inputs(raw, state.conv(layer), conv, qkv, b, stream, rows);
        else ssm::launch_causal_conv1d_update(raw, state.conv(layer), conv, nullptr, qkv, D, 4, true);
        auto* q = tmp.take(rows*4096);
        auto* k = tmp.take(rows*4096);
        auto* v = tmp.take(rows*4096);
        ssm::launch_ssm_split_norm_broadcast_batched(qkv, q, k, v, 16, 32, 128, rows,stream);
        if (!native) ssm::launch_sigmoid_inplace(b, 32);
        auto* out = tmp.take(rows*4096);
        auto* gated = tmp.take(rows*4096);
        ssm::launch_q4_columns(q,k,v,a,dt,log_a,b,state.recurrent(layer),out,rows,stream);
        if (native) ssm::launch_q4_gdn_norm(out, z, gamma, gated, stream,rows);
        else ssm::launch_sigmoid_rmsnorm_per_head(out, z, gamma, gated, 32, 128, 1.e-6f);
        check(cudaGetLastError());
        project({base,"out_proj"}, gated, result, H, 4096,rows,stream);
    }

#include "q4_attention.inl"
    void full(const float* x, float* result, Scratch tmp) const {
        if (graphs && graphs->attention()) return graph_full(x,result,tmp);
        QSA_RANGE("QSA.normal");
        constexpr std::string_view base = "self_attn.";
        auto* qg = tmp.take(D);
        auto* q = tmp.take(4096);
        auto* gate = tmp.take(4096);
        // Paged storage only needs temporary FP32 projection outputs.
        auto* cache = state.cache();
        if (cache) cache->prefetch(layer/4);
        if (cache && !native) throw std::logic_error("Paged QSA requires BF16");
        auto* k = cache ? tmp.take(512) : state.k(layer) + position*512;
        auto* v = cache ? tmp.take(512) : state.v(layer) + position*512;
        project({base,"q_proj"}, x, qg, D);
        project({base,"k_proj"}, x, k, 512);
        project({base,"v_proj"}, x, v, 512);
        launch_qg_split(qg, q, gate, 16, 256);
        check(cudaGetLastError());
        const auto prepare = [&](const char* norm, float* data, int heads) {
            if (numpy) {
                portable::prepare(data,weight({base,norm},256).data,heads,position);
                check(cudaGetLastError());
                return;
            }
            const size_t count = size_t(heads)*256;
            if (native) {
                check(launch_native_qk({data,count}, weight({base,norm},256), heads, position, nullptr));
                return;
            }
            check(launch_norm({data,count}, {data,count}, weight({base,norm},256),
                heads, 256, 1.e-6f, true));
            check(launch_partial_rope({data,count}, position, 1, heads, 256, 64, 1.e7f));
        };
        prepare("q_norm.weight", q, 16);
        prepare("k_norm.weight", k, 2);
        const int c = state.capacity();
        const size_t groups = c/4;
        auto* iqk = tmp.take(640);
        auto* ids = tmp.take<int>(2051);
        project({base,"indexer.index_qk_proj"}, x, iqk, 640);
        check(launch_indexer({position, 1, c, {iqk,640},
            weight({base,"indexer.q_layernorm.weight"},128), weight({base,"indexer.k_layernorm.weight"},128),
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
        project({base,"o_proj"}, out, result, H, 4096);
    }

    void expert(const uint8_t* record, const float* x, float* down, Scratch tmp,
                cudaStream_t stream, const float* factors, int* flags, int rows = 1,
                StatusInit init = StatusInit::reset) const {
        QSA_RANGE("QSA.expert_gpu");
        const size_t t = rows;
        using Record = Nvfp4Record;
        float local[6];
        if (!factors) {
            check(cudaMemcpy(local, record + Record::pair_offset(0), sizeof(local), cudaMemcpyDeviceToHost));
            factors = local;
        }
        // Group dispatch clears all slots once before the input fence.
        // Each operation has one flag. Batch outputs remain provisional
        // until all 7 x 8 flags have been checked before the residual join.
        auto* status = flags ? flags : tmp.take<int>(1);
        auto complete = [&] {
            if (flags) ++status;
            else require_success(status);
        };
        auto* blocks = tmp.take(Record::scales);
        // Same E4M3FN bytes as PLE. Apply each projection's global multiplier in GEMM.
        check(launch_ple_decode({record + Record::block_offset(0),Record::scales},
            {blocks,Record::scales}, 1.f, {status,1}, stream, false, init));
        complete();
        auto* packed = tmp.take<uint8_t>(t*H/2);
        auto* scales = tmp.take<uint8_t>(t*H/16);
        auto* restored = tmp.take(t*H);
        const auto dot = [&](int p, const float* input, float* output, int n, int k) {
            check(launch_nvfp4_activation({rows, k, factors[2*p], {input,t*k*sizeof(float)},
                {packed,t*k/2}, {scales,t*k/16}, {restored,t*k*sizeof(float)},
                {status,sizeof(int)}}, stream, native, init));
            complete();
            constexpr size_t groups = Record::scales / 3;
            check(launch_e2m1_gemm({rows, n, k, native ? factors[2*p] : 1.f, factors[2*p+1], {restored,t*k*sizeof(float)},
                {record + Record::weight_offset(p), Record::packed/3},
                {blocks + p*groups, groups*sizeof(float)}, {output,t*n*sizeof(float)},
                {status,sizeof(int)}}, stream,!native && (numpy || p != 0),native,rows>8,init));
            complete();
        };
        auto* gate = tmp.take(t*I);
        auto* up = tmp.take(t*I);
        auto* mid = tmp.take(t*I);
        dot(1, x, gate, I, H);
        dot(2, x, up, I, H);
        portable::swiglu(gate,up,mid,true,stream,native,rows);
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
        QSA_RANGE("QSA.expert_group");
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

#include "q4_wide_moe.inl"
    // One layout for eager dispatch, graph capture and the delayed residual.
    struct Mlp {
        float *logits;
        int *ids;
        float *scores, *gate, *up, *mid, *shared, *scalar, *routed;
        Mlp(Scratch& tmp, int rows)
            : logits(tmp.take(rows*256)), ids(tmp.take<int>(rows*8)), scores(tmp.take(rows*8)),
              gate(tmp.take(rows*I)), up(tmp.take(rows*I)), mid(tmp.take(rows*I)),
              shared(tmp.take(rows*H)), scalar(tmp.take(rows)), routed(tmp.take(rows*H)) {}
    };
    void shared_rows(const float* x, const Mlp& layout, int rows, cudaStream_t stream) const {
        constexpr std::string_view base = "mlp.";
        const auto& [logits,ids,scores,gate,up,mid,shared,scalar,routed] = layout;
        QSA_RANGE("QSA.shared_expert");
        if (graphs && graphs->fused(4) && rows == 1) {
            const auto g = weight({base,"shared_expert.gate_proj"},I*H,true);
            const auto u = weight({base,"shared_expert.up_proj"},I*H,true);
            const auto w = weight({base,"shared_expert_gate"},H,true);
            portable::shared_projection(g.data,u.data,w.data,x,mid,scalar,stream);
            check(cudaGetLastError());
            project({base,"shared_expert.down_proj"},mid,shared,H,I,1,stream);
            return;
        }
        project({base,"shared_expert.gate_proj"}, x, gate, I, H, rows,stream);
        project({base,"shared_expert.up_proj"}, x, up, I, H, rows,stream);
        if (numpy || native) {
            portable::swiglu(gate,up,mid,false,stream,native,rows);
        } else moe::expert_swiglu(gate, up, I, 1, I, mid);
        check(cudaGetLastError());
        project({base,"shared_expert.down_proj"}, mid, shared, H, I, rows,stream);
        project({base,"shared_expert_gate"}, x, scalar, 1, H, rows,stream);
    }
    static BankGroup decode_bank(const float* x, Scratch tmp, int* invalid) {
        BankGroup bank{};
        bank.count = 8;
        bank.input = x;
        bank.invalid = invalid;
        if (uintptr_t(tmp.free.data()) % alignof(float2)) tmp.take(1);
        bank.restored = tmp.take(16*H);
        bank.gate_up = tmp.take(16*I);
        bank.down = tmp.take(8*H);
        bank.scales = tmp.take(8*Nvfp4Record::scales);
        return bank;
    }

    void router(const float* x, Scratch tmp, int rows, cudaStream_t stream, ExclusiveExperts& experts) const {
        QSA_RANGE("QSA.router");
        Mlp m(tmp,rows);
        if (rows==1 && graphs && graphs->fused(512)) {
            if (auto* wave=experts.wave16()) {
                if ((wave->team && (!wave->last_only || layer==39)) || !wave->gate.empty())
                    check(cudaMemcpyAsync(wave->input,x,Wave16::row,cudaMemcpyDeviceToHost,stream));
                if (wave->routing) {
                    if (wave->audit.is_open() && !wave->gate.empty()) {
                        project({"mlp.","gate"},x,m.logits,256,H,1,stream);
                        check(cudaMemcpyAsync(wave->reference,m.logits,256*sizeof(float),cudaMemcpyDeviceToHost,stream));
                    }
                    if (wave->gate.empty()) {
                        project({"mlp.","gate"},x,m.logits,256,H,1,stream);
                        check(cudaMemcpyAsync(wave->logits,m.logits,256*sizeof(float),cudaMemcpyDeviceToHost,stream));
                    }
                    return;
                }
            }
            // Capture immutable future weights once. The existing route
            // visibility event publishes these 256 mapped scores as well.
            const int h = experts.gate_horizon();
            if (!h) experts.capture_features(x,stream);
            else if (layer+h<40) {
                const auto gate = lookup(std::string(root)+"layers."+std::to_string(layer+h)+".mlp.gate.weight");
                if (!valid(gate,256*H)) throw std::invalid_argument("Invalid forecast gate");
                auto* out = reinterpret_cast<float*>(experts.route_mirror()+16);
                launch_bf16_gemv_batched(gate.data,x,out,256,H,1,stream,true);
                check(cudaGetLastError());
            }
        }
        project({"mlp.","gate"},x,m.logits,256,H,rows,stream);
        score_route(x,tmp,m,rows,stream,experts);
    }

    void score_route(const float* x,Scratch tmp,const Mlp& m,int rows,cudaStream_t stream,
                     ExclusiveExperts& experts) const {
        if (graphs && graphs->mirror())
            check(moe::launch_mapped_top8(m.logits,m.ids,m.scores,
                graphs->continuous() ? graphs->continuous()->mirror(layer) : graphs->mirror(),stream));
        else check(moe::launch_router_topk(m.logits,m.ids,m.scores,rows,256,8,stream));
        if (graphs && graphs->fused(512) && !graphs->continuous()) {
            // Mirror the small-row arena layout in ffn. This status is
            // device-private until the input fence, independent of the
            // previous layer's mapped status awaiting host validation.
            auto* order=tmp.take<int>(8);
            tmp.take(H);
            auto* error = tmp.take<int>(ExclusiveExperts::batch_flags);
            auto view=experts.residency(layer);
            if (residual_scatter(experts.scatter())) view.order=order;
            check(lookup_residency(view,decode_bank(x,tmp,error),m.ids,layer,stream));
        }
        if (graphs && graphs->fused(64)) {
            // The mapped mirror already contains unrounded probabilities.
            // Extend this capture through the shared branch. Its visibility
            // event now covers both producers. The reader fence is unchanged.
            portable::round_scores(m.scores,1,stream);
            check(cudaGetLastError());
            shared_rows(x,m,1,stream);
        }
    }

    void ffn(const float* x, float* result, ExclusiveExperts& experts, Scratch tmp, int rows = 1, bool group = true) const {
        // HC capture already includes the router when both switches are on.
        if (graphs && graphs->shared()) {
            if (!graphs->hc()) graphs->run(Region::router,layer,[&](cudaStream_t stream) {
                router(x,tmp,rows,stream,experts);
            });
        } else if (!building()) router(x,tmp,rows,nullptr,experts);
        const Mlp layout(tmp,rows);
        const auto& [logits,ids,scores,gate,up,mid,shared,scalar,routed] = layout;
        if (numpy) {
            portable::scores(logits,ids,scores);
            check(cudaGetLastError());
        }
        emit("router", logits, rows*256);
        emit("ids", ids, rows*8);
        const bool hybrid = experts.hybrid();
        ExclusiveExperts::Route route{};
        const auto project_shared = [&](cudaStream_t stream = nullptr) {
            shared_rows(x,layout,rows,stream);
        };
        if (rows > 1) {
            project_shared();
            if (rows>8) wide_group(x,routed,scores,ids,experts,tmp,rows,group);
            else grouped(x,routed,scores,ids,experts,tmp,rows);
            check(cudaMemsetAsync(result,0,rows*H*sizeof(float)));
            portable::finish(routed,shared,scalar,result,true,rows);
            check(cudaGetLastError());
            emit("routed",routed,rows*H);
            emit("shared",shared,rows*H);
            return;
        }
        // The CPU validates scores before DMA and terminal publication.
        // Device rounding and shared projections do not feed cache selection.
        const bool early = !hybrid && experts.early_demand();
        const bool gpu_hits = graphs && graphs->fused(512);
        const bool ahead = graphs && graphs->fused(256);
        const auto residents = [&](cudaStream_t stream) {
            auto view=experts.residency(layer);
            if (auto* run=graphs->continuous()) {
                // Lookup reads six embedded factors from each record. Keep it
                // behind the DMA wait, even though its slot map is immutable.
                auto scratch=tmp;
                run->bind(layer,view);
                view.order=scratch.take<int>(8);
                scratch.take(H);
                auto* error=scratch.take<int>(ExclusiveExperts::batch_flags);
                check(lookup_residency(view,decode_bank(x,scratch,error),ids,layer,stream));
            }
            check(run_delivery(view,stream));
            if ((layer<39 || graphs->continuous()) && experts.scatter()==ScatterPlacement::early) {
                // Top-8 and its permutation are available in device scratch.
                // All-hit groups can provisionally finish in this graph.
                // Mapped status still belongs to the previous group here.
                auto scratch=tmp;
                const auto* order=scratch.take<int>(8);
                scratch.take(H);
                auto* error=scratch.take<int>(ExclusiveExperts::batch_flags);
                const auto bank=decode_bank(x,scratch,error);
                if (auto* run=graphs->continuous()) {
                    // Every rank is ready before the lookup in this mode.
                    // Publish per-layer status with the fused BF16 result.
                    portable::decode_residual(bank.down,order,scores,routed,error,run->status(layer),
                                              shared,scalar,result,true,stream);
                } else portable::decode_residual(bank.down,order,scores,routed,nullptr,nullptr,
                                                shared,scalar,result,true,stream,&view.group->count,true);
                check(cudaGetLastError());
            }
        };
        auto* wave=gpu_hits ? experts.wave16() : nullptr;
        const bool host_route=wave && wave->routing;
        const auto publish_route=[&] {
            if (!host_route) return;
            graphs->run(Region::router,layer,[&](cudaStream_t stream) {
                if (!wave->gate.empty())
                    check(cudaMemcpyAsync(logits,wave->logits,256*sizeof(float),cudaMemcpyHostToDevice,stream));
                // Keep CUDA expf, warp sums and normalization bit exact.
                score_route(x,tmp,layout,1,stream,experts);
                portable::round_scores(scores,1,stream);
                check(cudaGetLastError());
                residents(stream);
            });
        };
        const auto prepare_scores = [&] {
            if (graphs && graphs->fused(64)) return;
            if (graphs && graphs->shared()) {
                graphs->run(Region::shared,layer,[&](cudaStream_t stream) {
                    if (!host_route) portable::round_scores(scores,1,stream);
                    check(cudaGetLastError());
                    project_shared(stream);
                    if (!host_route && gpu_hits && ahead) residents(stream);
                });
                return;
            }
            if (native) {
                portable::round_scores(scores);
                check(cudaGetLastError());
            }
            emit("scores", scores, 8);
            if (!hybrid) project_shared();
        };
        if (building()) {
            if (graphs->shared()) prepare_scores();
            publish_route();
            if (gpu_hits && !ahead) graphs->run(Region::residents,layer,residents);
            return;
        }
        bool prepared = false;
        {
            QSA_RANGE("QSA.route_d2h");
            experts.read_route(route,ids,[&] {
                if (trace) return; // observation preserves the original callback order
                QSA_RANGE("QSA.prepare_shared");
                if (gpu_hits && !ahead) graphs->run(Region::residents,layer,residents);
                else {
                    prepare_scores();
                    prepared = true;
                }
            },graphs && graphs->mirror(),gpu_hits || ahead);
        }
        experts.finish_pending(stop);
        if (host_route) {
            // Previous residency read is inside its post-route graph. The
            // visibility fence above is our first safe table reuse point.
            experts.project_layer(layer);
            wave->select(layer);
            route.ids=wave->ranked;
        } else if (wave) wave->audit_route(&route,sizeof(route));
        if (!early) prepare_scores();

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
        if (experts.group_decode()) {
            if (!native || !early) throw std::logic_error("Invalid Q4 grouped arithmetic or schedule");
            // Single row, eight distinct records, one stable expert-ID order.
            // Every provisional buffer is fully written by the group. The
            // sticky status alone needs a clear before the input fence.
            const auto* early_error = gpu_hits ? flags : nullptr;
            const auto* packet = gpu_hits ? experts.check_projection(layer,ordered) : nullptr;
            const auto mapped = experts.mapped_status();
            if (mapped) {
                QSA_RANGE("QSA.mapped_status");
                experts.reset_mapped_status();
                flags = mapped;
            }
            auto bank = decode_bank(x,tmp,flags);
            experts.dispatch_decode(layer,ordered,weights,flags,[&](bool split) {
                if (!prepared) prepare_scores();
                publish_route();
                if (!mapped && !split) check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
            },[&](std::span<const uint8_t* const> records, unsigned hits, bool first) {
                if (gpu_hits && first) return; // already issued on producer FIFO
                QSA_RANGE("QSA.expert_gpu");
                // The completed router D2H proves x and all earlier scratch
                // users are done. The first phase never reads rounded scores
                // or shared data. Keep one sticky word through both phases.
                if (!mapped && first) check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int),compute));
                BankGroup phase = bank;
                const unsigned cpu_mask=wave ? wave->mask : 0;
                const unsigned mask = first ? hits : (0xffu ^ (hits|cpu_mask));
                for (int j=0; j<8; ++j) {
                    if (!(mask & (1u<<j))) continue;
                    auto& entry = phase.experts[j];
                    entry.record = records[j];
                    entry.end = j+1;
                    std::copy_n(experts.factors(layer,ordered[j]),6,entry.factors);
                }
                if (graphs && graphs->experts()) {
                    QSA_RANGE(first ? "QSA.decode_resident" : hits && hits!=255 ? "QSA.decode_missing" : "QSA.decode_group");
                    auto* native_graphs = experts.native_experts();
                    if (!native_graphs) throw std::logic_error("Missing native expert graphs");
                    if (cpu_mask) {
                        if (mask) check(native_graphs->replay(phase,mask,false,nullptr,nullptr,nullptr,compute,early_error));
                        wave->deliver(bank.down);
                        check(native_graphs->replay(phase,0,true,ranks.data(),scores,routed,compute,early_error));
                    } else {
                        const auto fifo = packet && experts.scatter()!=ScatterPlacement::expert ?
                            cudaStreamLegacy : compute;
                        check(native_graphs->replay(phase,mask,!first,ranks.data(),scores,routed,
                                                    fifo,early_error,layer==39));
                    }
                } else if (!hits) {
                    QSA_RANGE("QSA.decode_group");
                    check(launch_decode_group(phase,ranks.data(),scores,routed,compute,experts.decode_graph()));
                } else if (first) {
                    QSA_RANGE("QSA.decode_resident");
                    check(launch_decode_subset(phase,mask,compute));
                } else {
                    {
                        QSA_RANGE("QSA.decode_missing");
                        check(launch_decode_subset(phase,mask,compute));
                    }
                    QSA_RANGE("QSA.decode_scatter");
                    check(launch_decode_scatter(bank.down,ranks.data(),scores,routed,compute));
                }
            },stop,packet);
            if (packet && graphs->order!=NativeGraphs::Order::original) {
                OrderedCopies sink(experts,*graphs);
                experts.forecast(layer,route,ordered,packet->hits,&sink);
            } else if (packet) experts.forecast(layer,route,ordered,packet->hits,graphs->dma());
        } else if (hybrid) {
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
            // The contiguous clear from down through scratch includes all
            // 8 x 7 status words before fence_inputs. Each rank owns its
            // distinct status slice through check_batch, including on failure.
            const auto init = flags && experts.precleared() ? StatusInit::precleared : StatusInit::reset;
            size_t j = 0;
            const auto issue = [&](int id, float, const uint8_t* record) {
                expert(record, x, down, tmp, compute, experts.factors(layer,id),
                       flags ? flags+ExclusiveExperts::flags_per_expert*j : nullptr,1,init);
                add(down, j++, compute);
            };
            if (early) {
                const auto setup = [&] { prepare_scores(); prepare(); };
                experts.dispatch(layer,ordered,weights,issue,stop,std::cref(setup));
            } else {
                prepare();
                experts.dispatch(layer,ordered,weights,issue,stop);
            }
            if (flags) experts.check_batch(flags);
        }
        if (graphs && graphs->hc()) return; // consumed by the next residual graph
        // The grouped native merge assigns all H outputs without reading
        // result. The ordered residual and all other callers retain the clear.
        if (!experts.skip_merge_clear() || !native)
            check(cudaMemsetAsync(result, 0, H*sizeof(float)));
        if (trace) experts.finish_pending(stop);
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
        ExclusiveExperts& experts, const WeightLookup& lookup, std::string& weight_key, const uint8_t* d_ple_rows, float ple_scale,
        std::span<float> d_scratch, const Trace& trace, const std::function<void()>& wait_ple,
        Arithmetic arithmetic, std::stop_token stop, bool group = true, bool native_small = false, decoder_detail::NativeGraphs* graphs = nullptr) {
    using decoder_detail::Step;
    using decoder_detail::check;
    constexpr int H = Step::H, D = Step::D;
    const bool numpy = arithmetic == Arithmetic::numpy;
    const auto t = tokens.size();
    size_t max_rows = moe::ExpertCache::kBatch;
    if (wide_prefill_path(state.path())) max_rows = 1024;
    if (!t || t > max_rows || p < 0 || p >= state.capacity() ||
        t > size_t(state.capacity()-p) || (numpy && (p >= 4 || experts.stream())) ||
        (t > 1 && (arithmetic != Arithmetic::bf16 || !state.cache() || experts.hybrid() || !experts.stream())) ||
        !lookup || !d_ple_rows || !std::isfinite(ple_scale) || ple_scale <= 0 ||
        d_scratch.size() < 524288 || !valid(MixView<float>{d_scratch.data(),d_scratch.size()}, d_scratch.size()) ||
        overlaps(MixView<float>{d_scratch.data(),d_scratch.size()}, MixView<const uint8_t>{d_ple_rows,t*H}))
        throw std::invalid_argument("Invalid Q4 forward inputs");
    decoder_detail::Scratch tmp{d_scratch};
    Step step{lookup, trace, state, p, numpy, arithmetic == Arithmetic::bf16, stop, 0, weight_key};
    step.graphs = graphs;
    using decoder_detail::Region;
    if (graphs && (t!=1 || !step.native || trace)) throw std::logic_error("Invalid graph tile");
    const bool hc = graphs && graphs->hc();
    const bool building = step.building();
    auto* continuous=graphs ? graphs->continuous() : nullptr;
    step.prefix(Step::root);
    const int rows = static_cast<int>(t);
    auto* x = tmp.take(t*D);
    auto* y = tmp.take(t*D);
    auto* mixed = tmp.take(t*H);
    auto* injection = tmp.take(t*4);
    auto* block = tmp.take(t*H);
    // The compute-to-producer wait already issued by the expert cache
    // dominates this residual, including when fused into the next layer.
    const auto residual = [&](cudaStream_t stream) {
        if (continuous) {
            step.join(y,block,injection,x,1,stream);
            return;
        }
        auto layout = tmp;
        Step::Mlp m(layout,1);
        // The lookup CTA published the permutation alongside the preceding
        // layer's packet. Down, scores and order remain live until this node,
        // before any next-layer scratch users. Even all-hit rows must publish
        // the early error before read_route's visibility event. The head
        // follows the synchronous layer-39 status check and eager scatter.
        const auto mode=experts.scatter();
        const bool deferred=step.layer<40 && residual_scatter(mode);
        if (deferred) {
            const auto* order=layout.take<int>(8);
            layout.take(H);
            auto* error=layout.take<int>(ExclusiveExperts::batch_flags);
            const auto bank=Step::decode_bank(mixed,layout,error);
            // The producer graph has not run the next residency lookup yet.
            // In early mode only misses still need the fused merge here.
            const int* count=mode==ScatterPlacement::early ? &experts.residency().group->count : nullptr;
            portable::decode_residual(bank.down,order,m.scores,m.routed,error,experts.mapped_status(),
                                      m.shared,m.scalar,block,mode!=ScatterPlacement::graph,stream,count);
            check(cudaGetLastError());
        }
        if (!deferred || mode==ScatterPlacement::graph) {
            portable::finish(m.routed,m.shared,m.scalar,block,true,1,stream);
            check(cudaGetLastError());
        }
        step.join(y,block,injection,x,1,stream);
    };
    if (!building) {
        QSA_RANGE("QSA.embedding");
        const auto embedding = step.weight({{},"embed_tokens.weight"}, Step::V*H);
        for (int i=0; i<rows; ++i) {
            if (tokens[i] >= Step::V) throw std::out_of_range("Q4 token");
            for (int s = 0; s < 4; ++s)
                ssm::launch_bf16_to_f32(embedding.data + tokens[i]*H, x + i*D + s*H, H);
        }
        check(cudaGetLastError());
    }

    if (continuous && !building)
        continuous->begin(state.cache() && state.cache()->continuous_prefix(p),p);
    for (; step.layer < 40; ++step.layer) {
        QSA_RANGE("QSA.layer");
        if (stop.stop_requested()) throw OperationCancelled("Cancelled Q4 layer");
        step.prefix(Step::root);
        weight_key.append("layers.").append(std::to_string(step.layer)).push_back('.');
        step.prefix_size = weight_key.size();
        if (rows>8) experts.prepare_layer(step.layer,stop);
        step.emit("input", x, t*D);
        if (step.layer == 1) {
            QSA_RANGE("QSA.ple");
            if (hc) graphs->run(Region::before_ple,0,residual);
            if (!building && wait_ple) wait_ple();
            // launch_ple already handles the nine-row causal history. Keep
            // one status read per slice and advance its history exactly once.
            // The extra wide workspace covers 64 * (2H + 4D) float words.
            const int slice = rows >= 64 ? 64 : 1;
            for (int i=0; !building && i<rows; i+=slice) {
                step.ple(d_ple_rows+i*H, ple_scale, x+i*D, y+i*D, tmp, (std::min)(slice,rows-i));
                if (rows > 1) state.advance_ple();
            }
            std::swap(x,y);
        }
        if (continuous && !building && continuous->run(experts,step.layer,graphs->plane())) continue;
        const bool full = step.layer%4 == 3;
        const auto after_attention = [&](cudaStream_t stream) {
            step.emit("attn", block, t*H);
            step.join(x,block,injection,y,rows,stream);
            step.emit("attn_join", y, t*D);
            step.read("mlp_hyper_connection.", y, mixed, injection, tmp,rows,stream);
            step.emit("mlp_input", mixed, t*H);
            if (hc && graphs->shared()) step.router(mixed,tmp,1,stream,experts);
        };
        const auto front = [&](cudaStream_t stream) {
            if (hc && step.layer>1) residual(stream);
            step.read("attn_hyper_connection.", x, mixed, injection, tmp, rows,stream);
            step.emit("attn_input", mixed, t*H);
            if (!full) {
                const int width = rows>8 ? 64 : 1;
                for (int i=0; i<rows; i+=width)
                    step.linear(mixed+i*H,block+i*H,tmp,(std::min)(width,rows-i),stream);
#ifdef BLACKWELL_QSA_RESEARCH
                if (trace) step.emit("gdn_state",state.recurrent(step.layer),32*128*128+3*8192);
#endif
                after_attention(stream);
            }
        };
        if (!building && graphs && !continuous && graphs->fused(512) && !graphs->projected(step.layer) &&
            !(experts.wave16() && experts.wave16()->routing))
            experts.project_layer(step.layer);
        if (hc) graphs->run(Region::front,step.layer,front);
        else if (!building) front(nullptr);
        if (full) {
            if (!building || graphs->attention()) {
                const bool connected = state.path()!=QsaPath::normal && !native_small;
                const int width = connected ? 64 : 1;
                for (int i=0; i<rows; i+=width) {
                    step.position = p+i;
                    if (connected) step.connected_full(mixed+i*H,block+i*H,tmp,(std::min)(64,rows-i));
                    else step.full(mixed+i*H,block+i*H,tmp);
                }
            }
            if (hc) graphs->run(Region::after_attention,step.layer,after_attention);
            else if (!building) after_attention(nullptr);
        }
        {
            QSA_RANGE("QSA.moe");
            if (continuous && !building) {
                // A cold or sparse KV layer retained the regular front,
                // descriptor service and after_attention producer.
                continuous->split_release(step.layer);
                graphs->run(Region::shared,step.layer,[](cudaStream_t){});
            } else step.ffn(mixed, block, experts, tmp,rows,group);
        }
        if (!hc && !building) step.join(y,block,injection,x,rows);
        step.emit("output", x, t*D);
    }
    step.prefix(Step::root);
    if (hc) {
        if (continuous && !building) continuous->join();
        graphs->run(Region::head,39,[&](cudaStream_t stream) {
            residual(stream);
            step.read("hyper_connection_mixer.",x,mixed,nullptr,tmp,1,stream);
            step.prefix({});
            step.project({{},"lm_head"},mixed,tmp.free.data(),Step::V,H,1,stream);
        });
        return tmp.free.data();
    }
    if (building) return nullptr;
    step.read("hyper_connection_mixer.", x, mixed, nullptr, tmp,rows);
    step.prefix({});
    auto* logits = tmp.take(Step::V);
    for (int i=rows>8 && !trace ? rows-1 : 0; i<rows; ++i) {
        step.emit("hidden", mixed+i*H, H);
        {
            QSA_RANGE("QSA.logits");
            step.project({{},"lm_head"}, mixed+i*H, logits, Step::V);
        }
        step.emit("logits", logits, Step::V);
    }
    return logits;
}

} // namespace blackwell::qwen4
#endif

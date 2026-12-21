#include "moe_router.cuh"
#include <math_constants.h>
#include <cstdint>

namespace blackwell::moe {
namespace {

constexpr unsigned kMask = 0xffffffffu;
constexpr int kWarp = 32;

__device__ float warp_max(float x) {
    #pragma unroll
    for (int delta = kWarp / 2; delta; delta /= 2)
        x = fmaxf(x, __shfl_xor_sync(kMask, x, delta));
    return x;
}

// One warp owns a token. Each lane keeps a strided subset of logits in
// registers, so each pass for the next best expert needs no global reread.
template<int Items, bool Mirror = false>
__global__ void router_topk(const float* __restrict__ logits,
                            int* __restrict__ ids, float* __restrict__ scores,
                            int experts, int k, int* mirror = nullptr) {
    const int lane = threadIdx.x;
    logits += size_t(blockIdx.x) * experts;
    ids += size_t(blockIdx.x) * k;
    scores += size_t(blockIdx.x) * k;

    float values[Items];
    float peak = -CUDART_INF_F;
    bool valid = true;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int e = i * kWarp + lane;
        const float x = e < experts ? logits[e] : -CUDART_INF_F;
        valid &= e >= experts || isfinite(x);
        values[i] = x;
        peak = fmaxf(peak, x);
    }
    if (!__all_sync(kMask, valid)) {
        for (int r = lane; r < k; r += kWarp) {
            ids[r] = -1;
            scores[r] = 0.0f;
            if constexpr (Mirror) {
                mirror[r] = -1;
                mirror[k+r] = __float_as_int(0.f);
            }
        }
        return;
    }

    peak = warp_max(peak);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        sum += expf(values[i] - peak);
    #pragma unroll
    for (int delta = kWarp / 2; delta; delta /= 2)
        sum += __shfl_xor_sync(kMask, sum, delta);

    float selected = 0.0f;
    for (int r = 0; r < k; ++r) {
        // Rank before exponentiation to retain the order of underflowed tails.
        float best = -CUDART_INF_F;
        int id = experts;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            if (values[i] > best) {
                best = values[i];
                id = i * kWarp + lane;
            }
        }
        const float winner = warp_max(best);
        const int expert = __reduce_min_sync(kMask, best == winner ? id : experts);
        const float probability = expf(winner - peak) / sum;
        selected += probability;
        if (lane == r % kWarp) {
            ids[r] = expert;
            scores[r] = probability;
        }
        #pragma unroll
        for (int i = 0; i < Items; ++i)
            if (i * kWarp + lane == expert)
                values[i] = -CUDART_INF_F;
    }

    // Each lane reads only the ranks it just wrote.
    for (int r = lane; r < k; r += kWarp) {
        scores[r] /= selected;
        if constexpr (Mirror) {
            mirror[r] = ids[r];
            mirror[k+r] = __float_as_int(scores[r]);
        }
    }
}

} // namespace

cudaError_t launch_mapped_top8(const float* logits, int* ids, float* scores,
                                int* mirror, cudaStream_t stream) noexcept {
    if (!logits || !ids || !scores || !mirror) return cudaErrorInvalidValue;
    router_topk<8,true><<<1,kWarp,0,stream>>>(logits,ids,scores,256,8,mirror);
    return cudaGetLastError();
}

cudaError_t launch_router_topk(const float* logits, int* expert_ids, float* scores,
                               int num_tokens, int num_experts, int top_k,
                               cudaStream_t stream) noexcept {
    if (!logits || !expert_ids || !scores || num_tokens <= 0 ||
        top_k <= 0 || top_k > num_experts || num_experts > kMaxRouterExperts)
        return cudaErrorInvalidValue;

    // Three restricted buffers. Reject overlapping or wrapped half-open
    // ranges before enqueue, including a partial overlap in a later row.
    const uintptr_t start[] = {reinterpret_cast<uintptr_t>(logits),
                               reinterpret_cast<uintptr_t>(expert_ids),
                               reinterpret_cast<uintptr_t>(scores)};
    static_assert(sizeof(uintptr_t) == 8 && sizeof(float) == sizeof(int));
    const size_t row = size_t(num_tokens) * sizeof(float);
    const size_t bytes[] = {row * num_experts, row * top_k, row * top_k};
    for (int i = 0; i < 3; ++i) {
        if (start[i] % alignof(float) || bytes[i] > UINTPTR_MAX - start[i])
            return cudaErrorInvalidValue;
        for (int j = 0; j < i; ++j)
            if (start[i] < start[j] + bytes[j] && start[j] < start[i] + bytes[i])
                return cudaErrorInvalidValue;
    }

    if (num_experts <= 8 * kWarp)
        router_topk<8><<<num_tokens, kWarp, 0, stream>>>(
            logits, expert_ids, scores, num_experts, top_k);
    else
        router_topk<kMaxRouterExperts / kWarp><<<num_tokens, kWarp, 0, stream>>>(
            logits, expert_ids, scores, num_experts, top_k);
    return cudaGetLastError();
}

} // namespace blackwell::moe

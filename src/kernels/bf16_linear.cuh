#pragma once
#include <cstddef>
#include <cuda_runtime_api.h>

void launch_bf16_gemv_kernel(const void* d_W_bf16,
                             const float* d_X,
                             float* d_Y,
                             size_t M,
                             size_t K);

// Same warp-reduction GEMV with FP16 weights (AWQ/GPTQ checkpoints store
// lm_head.weight in half); accumulation stays in FP32.
void launch_fp16_gemv_kernel(const void* d_W_fp16,
                             const float* d_X,
                             float* d_Y,
                             size_t M,
                             size_t K);

// Token-batched sibling of launch_bf16_gemv_kernel: the SAME warp-per-row kernel
// with a token axis on grid.y, so one launch covers num_tokens rows of X.
//   d_X: [num_tokens, K]   d_Y: [num_tokens, M]   (both token-major)
// num_tokens == 1 is launch_bf16_gemv_kernel exactly (same grid.x, grid.y == 1).
//
// NOT launch_bf16_gemm_batched (batched_bf16_gemm.cuh): that one is a TF32
// Tensor-Core path, and TF32 truncates the activation. This keeps FP32 lanes and
// the identical per-row reduction order, so row (t, m) is BITWISE equal to a
// separate launch_bf16_gemv_kernel on row t. That matters for the Gated DeltaNet
// in-projections, whose outputs feed a recurrence the golden dumps pin.
void launch_bf16_gemv_batched(const void* d_W_bf16,
                              const float* d_X,
                              float* d_Y,
                              size_t M,
                              size_t K,
                              size_t num_tokens);

// Caller-stream variant with identical layouts and reduction order.
void launch_bf16_gemv_batched(const void* weights, const float* x, float* y,
                              size_t M, size_t K, size_t num_tokens, cudaStream_t stream);

#ifdef BLACKWELL_Q4_DRAFTS
// Reduce 248320 Q4 logits. The disjoint two-word packet receives the lowest
// winning ID and a nonfinite flag, both as raw 32-bit unsigned integers.
[[nodiscard]] cudaError_t launch_q4_checked_greedy(const float* logits, float* packet);

// Same FP32 reduction, optionally round the final output to the BF16 grid.
void launch_bf16_gemv_batched(const void* weights, const float* x, float* y,
                              size_t M, size_t K, size_t num_tokens, cudaStream_t stream, bool native);
#endif

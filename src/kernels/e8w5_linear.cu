#include "e8w5_linear.cuh"
#include "e8w5_dequant.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

constexpr int kThreadsPerBlock = 256;              // 8 warps
constexpr int kWarpsPerBlock = kThreadsPerBlock / 32;

// ============================================================================
// E8W5 GEMV -- one warp per output row, x staged in shared memory.
//
// The shape is bf16_linear.cu's (warp per row, lanes stride K, FP32 accumulate, shuffle
// reduction) because the format forces it: an E8 block is 8 coordinates of ONE output row,
// so there is nothing to coalesce along out_features the way awq_linear.cu does.
//
// What is NOT obvious, and cost this kernel 24x before it was measured: a lane must own a
// WHOLE block, because u_7's low bit is recovered from the parity of the other seven. So a
// lane reads >= 8 consecutive activations, and consecutive lanes are then >= 32 B apart in x.
// Loading plane L as uint4 makes that worse, not better -- 4 blocks per lane means each lane
// wants 128 B of x, so every x load instruction touches 32 DISTINCT cache lines instead of
// one. The 128-bit weight load buys nothing here either, since 32 lanes x 4 B is already a
// full 128 B transaction per instruction.
//
// So: one block per lane, and x goes through shared memory, cooperatively loaded coalesced
// and padded to 9 floats per 8-float group. 9 is coprime with the 32 banks, so lane l
// reading xs[9*l + i] hits a different bank for every l -- conflict-free for all i. Padding
// to 8 would put every lane in the SAME bank (32-way conflict), which is the trap here.
// ============================================================================

constexpr int kTileBlocks = 128;                       // E8 blocks of x staged per tile
constexpr int kTileK = kTileBlocks * E8W5_DIM;         // 1024 activations
constexpr int kXStride = E8W5_DIM + 1;                 // 9: coprime with 32 banks

template<int Bits>
__global__ void __launch_bounds__(kThreadsPerBlock)
e8w5_gemv_kernel(const void* __restrict__ plane_lo,
                 const uint32_t* __restrict__ plane_hi,
                 const __half* __restrict__ scales,
                 const __half* __restrict__ codebook,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int out_features,
                 int in_features,
                 int accumulate)
{
    __shared__ __half cb[2 << Bits];
    __shared__ float xs[kTileBlocks * kXStride];

    for (unsigned i = threadIdx.x; i < (2u << Bits); i += kThreadsPerBlock)
        cb[i] = codebook[i];

    const int row = static_cast<int>(blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const bool live = (row < out_features);

    const int n_blocks = in_features / E8W5_DIM;
    const int n_groups = in_features / E8W5_GROUP;
    const size_t row_block = static_cast<size_t>(row) * n_blocks;
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;

    float dot = 0.0f;
    for (int k0 = 0; k0 < in_features; k0 += kTileK) {
        const int tile_k = min(kTileK, in_features - k0);
        const int tile_blocks = tile_k / E8W5_DIM;

        // Cooperative, coalesced load of this tile of x into the padded shared layout.
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < tile_k; i += kThreadsPerBlock)
            xs[(i >> 3) * kXStride + (i & 7)] = x[k0 + i];
        __syncthreads();

        if (!live) continue;

        // Two independent accumulators: e8w5_block_dot8 is an 8-deep dependent FMA chain
        // fed by data-dependent shared loads, so a single accumulator leaves the warp
        // latency-bound rather than bandwidth-bound. Unrolling by two halves that chain.
        const int base_block = k0 / E8W5_DIM;
        float dot0 = 0.0f, dot1 = 0.0f;
        int b = lane;
        for (; b + 32 < tile_blocks; b += 64) {
            const int g0 = base_block + b;
            const int g1 = g0 + 32;
            const uint32_t l0 = e8_load_lo<Bits>(plane_lo, row_block + g0);
            const uint32_t l1 = e8_load_lo<Bits>(plane_lo, row_block + g1);
            const uint32_t w0 = e8_load_hi<Bits>(plane_hi, row_block + g0);
            const uint32_t w1 = e8_load_hi<Bits>(plane_hi, row_block + g1);
            const float s0 = __half2float(sc_row[g0 >> 4]);
            const float s1 = __half2float(sc_row[g1 >> 4]);
            dot0 = fmaf(s0, e8_block_dot8<Bits>(l0, w0, cb,
                                            xs + b * kXStride), dot0);
            dot1 = fmaf(s1, e8_block_dot8<Bits>(l1, w1, cb,
                                            xs + (b + 32) * kXStride), dot1);
        }
        for (; b < tile_blocks; b += 32) {
            const int gb = base_block + b;
            const uint32_t lo4 = e8_load_lo<Bits>(plane_lo, row_block + gb);                // 32 lanes x 4 B = one line
            const uint32_t hi8 = e8_load_hi<Bits>(plane_hi, row_block + gb);
            const float s = __half2float(sc_row[gb >> 4]);  // 16 blocks per group
            dot0 = fmaf(s, e8_block_dot8<Bits>(lo4, hi8, cb, xs + b * kXStride), dot0);
        }
        dot += dot0 + dot1;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);

    if (live && lane == 0) {
        if (accumulate) y[row] += dot;
        else y[row] = dot;
    }
}

// Reference-shaped full dequantization. One warp per row, same access pattern as the GEMV
// so a mismatch between the two would show up as a layout bug rather than hiding.
template<int Bits>
__global__ void __launch_bounds__(kThreadsPerBlock)
e8w5_dequantize_kernel(const void* __restrict__ plane_lo,
                       const uint32_t* __restrict__ plane_hi,
                       const __half* __restrict__ scales,
                       const __half* __restrict__ codebook,
                       float* __restrict__ w_out,
                       int out_features,
                       int in_features)
{
    __shared__ __half cb[2 << Bits];
    for (unsigned i = threadIdx.x; i < (2u << Bits); i += kThreadsPerBlock)
        cb[i] = codebook[i];
    __syncthreads();

    const int row = static_cast<int>(blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (row >= out_features) return;

    const int n_blocks = in_features / 8;
    const size_t row_block = static_cast<size_t>(row) * n_blocks;
    for (int b = lane; b < n_blocks; b += 32) {
        float w[8];
        e8_decode_block_f32<Bits>(e8_load_lo<Bits>(plane_lo, row_block + b),
            e8_load_hi<Bits>(plane_hi, row_block + b), cb, w);
        const float scale = __half2float(scales[static_cast<size_t>(row) * (in_features / 128) + b / 16]);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            w_out[static_cast<size_t>(row) * in_features + b * 8 + i] = scale * w[i];
    }
}

void check_shape(size_t out_features, size_t in_features, const char* who)
{
    if (in_features % E8W5_GROUP != 0)
        throw std::invalid_argument(
            std::string(who) + ": in_features must be a multiple of " +
            std::to_string(E8W5_GROUP) + " (E8W5 scale-group alignment), got " +
            std::to_string(in_features));
    if (out_features == 0 || in_features == 0)
        throw std::invalid_argument(std::string(who) + ": zero-sized projection");
}

int grid_rows(size_t out_features)
{
    return static_cast<int>((out_features + kWarpsPerBlock - 1) / kWarpsPerBlock);
}

template<int Bits>
void launch_width(const void* lo, const void* hi, const void* sc, const void* cb,
                  const float* x, float* y, size_t m, size_t k, int operation)
{
    if (operation == 2)
        e8w5_dequantize_kernel<Bits><<<grid_rows(m), kThreadsPerBlock>>>(
            lo, static_cast<const uint32_t*>(hi), static_cast<const __half*>(sc),
            static_cast<const __half*>(cb), y, static_cast<int>(m), static_cast<int>(k));
    else
        e8w5_gemv_kernel<Bits><<<grid_rows(m), kThreadsPerBlock>>>(
            lo, static_cast<const uint32_t*>(hi), static_cast<const __half*>(sc),
            static_cast<const __half*>(cb), x, y, static_cast<int>(m), static_cast<int>(k), operation);
}

void dispatch_width(const void* lo, const void* hi, const void* sc, const void* cb,
                    const float* x, float* y, size_t m, size_t k, int bits, int operation)
{
    check_shape(m, k, "E8 launch");
    switch (bits) {
    case 2: launch_width<2>(lo, hi, sc, cb, x, y, m, k, operation); break;
    case 3: launch_width<3>(lo, hi, sc, cb, x, y, m, k, operation); break;
    case 4: launch_width<4>(lo, hi, sc, cb, x, y, m, k, operation); break;
    case 5: launch_width<5>(lo, hi, sc, cb, x, y, m, k, operation); break;
    default: throw std::invalid_argument("E8 coordinate bits must be 2, 3, 4 or 5");
    }
}
} // namespace

void launch_e8w5_gemv_kernel(const void* lo, const void* hi, const void* sc, const void* cb,
    const float* x, float* y, size_t m, size_t k, int bits)
{
    dispatch_width(lo, hi, sc, cb, x, y, m, k, bits, 0);
}

void launch_e8w5_gemv_residual_kernel(const void* lo, const void* hi, const void* sc, const void* cb,
    const float* x, float* y, size_t m, size_t k, int bits)
{
    dispatch_width(lo, hi, sc, cb, x, y, m, k, bits, 1);
}

void launch_e8w5_dequantize(const void* lo, const void* hi, const void* sc, const void* cb,
    float* y, size_t m, size_t k, int bits)
{
    dispatch_width(lo, hi, sc, cb, nullptr, y, m, k, bits, 2);
}

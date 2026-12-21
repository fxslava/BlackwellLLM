#include "ssm_kernels.cuh"
#include <cuda_bf16.h>

namespace blackwell { namespace ssm {

// ----------------------------------------------------------------------------
// numerically-stable softplus and silu (device).
// ----------------------------------------------------------------------------
__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float softplus_stable(float x) {
    // log1p(exp(x)) with the large-x linear branch to avoid exp() overflow.
    return x > 20.0f ? x : log1pf(__expf(x));
}
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + __expf(-x));   // x * sigmoid(x)
}

// ============================================================================
// 1. Causal depthwise conv1d — one thread per channel.
// ============================================================================
__device__ __forceinline__ float gdn_weight(float x) { return x; }
__device__ __forceinline__ float gdn_weight(__nv_bfloat16 x) { return __bfloat162float(x); }

template<bool Native, class Weight>
__global__ void causal_conv1d_update_kernel(const float* __restrict__ x_new,
                                            float* __restrict__ conv_state,
                                            const Weight* __restrict__ weight,
                                            const float* __restrict__ bias,
                                            float* __restrict__ out,
                                            int conv_dim, int K, bool apply_silu) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const Weight* __restrict__ wc = weight + (size_t)c * K;
    float* __restrict__ sc       = conv_state + (size_t)c * (K - 1);
    const float xc = x_new[c];

    // y = bias + Σ w[j]*win[j], win = [sc[0..K-2], xc]
    float acc = bias ? bias[c] : 0.0f;
    #pragma unroll
    for (int j = 0; j < K - 1; ++j) acc += gdn_weight(wc[j]) * sc[j];
    acc += gdn_weight(wc[K - 1]) * xc;

    // Shift the ring buffer left and append the new input.
    #pragma unroll
    for (int j = 0; j < K - 2; ++j) sc[j] = sc[j + 1];
    if (K >= 2) sc[K - 2] = xc;

    // Native conv1d and its subsequent activation each return BF16.
    if constexpr (Native) acc = round_bf16(acc);
    const float y = apply_silu ? silu(acc) : acc;
    out[c] = Native ? round_bf16(y) : y;
}

// ============================================================================
// 1b. Causal depthwise conv1d over a WHOLE CHUNK — one thread per channel.
//     Same arithmetic as causal_conv1d_update_kernel above, applied to N tokens
//     in one launch. Thread c owns channel c exclusively: it owns the ring row
//     conv_state[c, 0..K-2] and every out[t, c], so no cross-thread ordering is
//     needed and the ring is rewritten once at the end instead of N times.
//
//     The extended input sequence for channel c is
//         x_ext(j) = j < 0 ? conv_state[c, K-1+j] : x[j, c]
//     so out(t) = bias + Σ_{j<K} w[c,j] · x_ext(t-(K-1)+j), summed in the SAME
//     j order the single-step kernel uses — which is why this is bitwise equal
//     to the per-token sweep, not merely equal to tolerance.
//
//     x_ext is re-read from global rather than carried in a register window: it
//     costs K reads per output instead of 1, but consecutive t hit the same rows
//     in L1 and it leaves `kernel_width` unbounded (a fixed window array would
//     cap it). Lanes of a warp read consecutive c, so every access is coalesced.
//
//     ALIASING: out must NOT alias x. x[t] is an input to outputs t..t+K-1, so
//     writing out[t] over it destroys the window the next K-1 outputs need. x is
//     read-only here; the ring is the only buffer this kernel mutates in place.
// ============================================================================
template<bool Native>
__global__ void causal_conv1d_chunk_kernel(const float* __restrict__ x,
                                           float* __restrict__ conv_state,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* out,
                                           int conv_dim, int K, int N, bool apply_silu) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    const float* __restrict__ wc = weight + (size_t)c * K;
    float* __restrict__ sc       = conv_state + (size_t)c * (K - 1);
    const float b0 = bias ? bias[c] : 0.0f;

    // x_ext(j): the pre-chunk history lives in the ring, the chunk itself in x.
    auto x_ext = [&](int j) -> float {
        return (j < 0) ? sc[K - 1 + j] : x[(size_t)j * conv_dim + c];
    };

    for (int t = 0; t < N; ++t) {
        float acc = b0;
        for (int j = 0; j < K; ++j) acc += wc[j] * x_ext(t - (K - 1) + j);
        if constexpr (Native) acc = round_bf16(acc);
        const float y = apply_silu ? silu(acc) : acc;
        out[(size_t)t * conv_dim + c] = Native ? round_bf16(y) : y;
    }

    // The ring carries the last K-1 inputs of the extended sequence. Writes run
    // j ascending at index j while reading index N+j > j (N >= 1), so a write
    // never clobbers a value a later j still needs — this is what makes the
    // N < K-1 case (ring still partly pre-chunk history) correct.
    for (int j = 0; j < K - 1; ++j) sc[j] = x_ext(N - (K - 1) + j);
}

// ============================================================================
// 2. GatedDeltaNet recurrent update.
//    grid.x = head, blockDim.x = value_head_dim (one thread per output channel d).
//    Thread d owns column S[:, d]. Two passes over the Dk contraction:
//      pass 1 computes Sk[d] = Σ_i S[i,d]·k[i]   (value currently keyed by k)
//      pass 2 writes  S[i,d] := a·S[i,d] + β·(v[d] - Sk[d])·k[i]   (delta rule)
//             and accumulates out[d] = Σ_i S_new[i,d]·q[i].
//    S[i,d] is element Sh[i*Dv + d]; threads in a block read the same i with
//    consecutive d, so every state access is coalesced.
// ============================================================================
template<class Weight>
__global__ void selective_scan_update_kernel(const float* __restrict__ q,
                                             const float* __restrict__ k,
                                             const float* __restrict__ v,
                                             const float* __restrict__ z,
                                             const float* __restrict__ dt_raw,
                                             const Weight* __restrict__ dt_bias,
                                             const Weight* __restrict__ A_log,
                                             const float* __restrict__ beta,
                                             float* __restrict__ state,
                                             float* __restrict__ out,
                                             int Dk, int Dv, bool gate_silu) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;          // output channel in [0, Dv)
    if (d >= Dv) return;

    const float dt = softplus_stable(dt_raw[h] + gdn_weight(dt_bias[h]));
    const float a  = __expf(dt * (-__expf(gdn_weight(A_log[h]))));   // gate / decay in (0,1)
    const float b  = beta[h];                            // write strength

    const float* __restrict__ qh = q + (size_t)h * Dk;
    const float* __restrict__ kh = k + (size_t)h * Dk;
    const float vd = v[(size_t)h * Dv + d];
    float* __restrict__ Sh = state + (size_t)h * Dk * Dv;   // [Dk, Dv]

    // pass 1: kv_mem = (decayed state)·k  (HF applies the gate BEFORE the delta).
    float Sk = 0.0f;
    for (int i = 0; i < Dk; ++i) Sk += (a * Sh[(size_t)i * Dv + d]) * kh[i];

    // delta-rule correction for this output channel (scalar in d).
    const float corr = b * (vd - Sk);

    // pass 2: S := a·S + corr·k ; read out with q.
    float acc = 0.0f;
    for (int i = 0; i < Dk; ++i) {
        const float s = a * Sh[(size_t)i * Dv + d] + corr * kh[i];
        Sh[(size_t)i * Dv + d] = s;
        acc += qh[i] * s;
    }

    if (z) {
        float g = z[(size_t)h * Dv + d];
        acc *= gate_silu ? silu(g) : g;
    }
    out[(size_t)h * Dv + d] = acc;
}

// ----------------------------------------------------------------------------
// Launchers
// ----------------------------------------------------------------------------
void launch_causal_conv1d_update(const float* d_x_new, float* d_conv_state,
                                 const float* d_weight, const float* d_bias,
                                 float* d_out, int conv_dim, int kernel_width,
                                 bool apply_silu, cudaStream_t stream) {
    const int threads = 256;
    const int blocks  = (conv_dim + threads - 1) / threads;
    causal_conv1d_update_kernel<false><<<blocks, threads, 0, stream>>>(
        d_x_new, d_conv_state, d_weight, d_bias, d_out,
        conv_dim, kernel_width, apply_silu);
}

void launch_causal_conv1d_chunk(const float* d_x, float* d_conv_state,
                                const float* d_weight, const float* d_bias,
                                float* d_out, int conv_dim, int kernel_width,
                                int num_tokens, bool apply_silu, cudaStream_t stream) {
    if (num_tokens <= 0 || conv_dim <= 0) return;
    const int threads = 256;
    const int blocks  = (conv_dim + threads - 1) / threads;
    causal_conv1d_chunk_kernel<false><<<blocks, threads, 0, stream>>>(
        d_x, d_conv_state, d_weight, d_bias, d_out,
        conv_dim, kernel_width, num_tokens, apply_silu);
}

void launch_selective_scan_update(const float* d_q, const float* d_k,
                                  const float* d_v, const float* d_z,
                                  const float* d_dt_raw, const float* d_dt_bias,
                                  const float* d_A_log, const float* d_beta,
                                  float* d_state, float* d_out,
                                  int num_heads, int key_head_dim, int value_head_dim,
                                  bool gate_silu, cudaStream_t stream) {
    // One block per head; one thread per output (value) channel.
    dim3 grid(num_heads);
    dim3 block(value_head_dim);
    selective_scan_update_kernel<<<grid, block, 0, stream>>>(
        d_q, d_k, d_v, d_z, d_dt_raw, d_dt_bias, d_A_log, d_beta,
        d_state, d_out, key_head_dim, value_head_dim, gate_silu);
}

// ============================================================================
// 2b. CHUNKED delta rule — parallel prefill over a chunk of tokens.
//     One block per head; the O(C·Dk·Dv) intra-chunk work is spread across the
//     block, chunks (of up to CHUNK tokens) are processed sequentially so the
//     recurrent state S carries forward. This is the direct production port of
//     the verified sandbox (tests/standalone/test_gated_delta_chunk.cu); the math
//     is byte-for-byte that reference, generalized to runtime dims, a token-major
//     layout, and a partial final chunk (cur_C < CHUNK). See the header contract.
// ============================================================================
namespace { constexpr int kDeltaChunk = 64; }   // C: intra-chunk token tile

// token-major index helpers (runtime dims passed in).
__device__ __forceinline__ size_t gd_idxKD(int t, int h, int i, int H, int Dk) {
    return ((size_t)t * H + h) * Dk + i;              // q,k : [T,H,Dk]
}
__device__ __forceinline__ size_t gd_idxVD(int t, int h, int d, int H, int Dv) {
    return ((size_t)t * H + h) * Dv + d;              // v,o : [T,H,Dv]
}
__device__ __forceinline__ size_t gd_idxS(int i, int d, int Dv) {
    return (size_t)i * Dv + d;                        // S(i,d) within a head block
}

// NUMERICALLY STABLE chunked delta rule. The naive form absorbs the cumulative
// decay by dividing v_t / b_t (b_t = Π_{j<=t} a_j); with real GatedDeltaNet decays
// b_t underflows to 0 and v/b_t blows up to inf/NaN (the per-token recurrence
// never divides). We instead carry the cumulative LOG-decay ℓ_t = Σ_{j<=t} log a_j
// (≤ 0) and use ONLY bounded factors: exp(ℓ_t) ∈ (0,1] and the pair ratios
// exp(ℓ_t − ℓ_s) ∈ (0,1] for t ≥ s. Rescaling the corrected writes to ũ_t = b_t u_t
// gives the same outputs and state with every intermediate bounded:
//     Ã[t,s] = β_t exp(ℓ_t−ℓ_s)(k_t·k_s)          (s<t; unit diagonal)
//     ũ_t    = β_t v_t − β_t exp(ℓ_t)(k_t·S_0),   solve (I+Ã)Ũ = RHS
//     o_t    = exp(ℓ_t)(q_t·S_0) + Σ_{s<=t} exp(ℓ_t−ℓ_s)(q_t·k_s) ũ_s
//     S_C    = exp(ℓ_{C-1}) S_0 + Σ_s exp(ℓ_{C-1}−ℓ_s) k_s ũ_s^T
// At C=1 this collapses to the single-token recurrence (β(v−a·k·S_0) etc.). The
// `logdecay` input already IS ℓ per token (= dt·(−exp(A_log)), summed here) so no
// log(exp()) round-trip. See the header contract for layouts.
__global__ void gated_delta_chunked_prefill_kernel(const float* __restrict__ k,
                                                   const float* __restrict__ q,
                                                   const float* __restrict__ v,
                                                   const float* __restrict__ logdecay,
                                                   const float* __restrict__ beta,
                                                   const float* h_prev,   // may alias h_out
                                                   float* __restrict__ o_out,
                                                   float* h_out,          // may alias h_prev
                                                   float* __restrict__ u_scratch,
                                                   int H, int L, int Dk, int Dv) {
    const int h  = blockIdx.x;
    const int tx = threadIdx.x;
    const int NT = blockDim.x;
    const int C  = kDeltaChunk;

    __shared__ float s_ld[kDeltaChunk];       // per-token log-decay ℓ (then cumsum)
    __shared__ float s_beta[kDeltaChunk];
    __shared__ float s_b[kDeltaChunk];        // exp(ℓ_t)
    __shared__ float s_dC[kDeltaChunk];       // exp(ℓ_{cur−1} − ℓ_s), the chunk-end decay
    __shared__ float s_M[kDeltaChunk * kDeltaChunk];   // (I + Ã), unit lower-tri
    __shared__ float s_QK[kDeltaChunk * kDeltaChunk];  // exp(ℓ_t−ℓ_s)(q_t·k_s), lower-tri

    // Every one of these tiles exists because the quantity is a function of
    // (t, s) ALONE, while the stages that consume it are indexed by (t, s, d) or
    // (i, d, s) over the Dv=128 value channels. Recomputing them there -- which
    // is what this kernel did until 2026-10 -- repeats each q_t·k_s dot, and its
    // 2*Dk global loads, 128 times. The outputs stage alone dropped from ~35.1M
    // to ~1.8M MAC per head per chunk, and the state carry from 1.05M __expf
    // calls to 64. Profiles: docs/PERF_QWEN35_HYBRID.md (candidate P3).
    // Shared cost is 33 KB/block, free here: the launch is one block per value
    // head (32 of them), so a block never shares an SM regardless.

    // Persistent per-head state lives in h_out (seeded from h_prev, carried, and
    // finally IS the chunk-C state). Seed once (h_prev==h_out => self-copy).
    for (int e = tx; e < Dk * Dv; e += NT)
        h_out[(size_t)h * Dk * Dv + e] = h_prev[(size_t)h * Dk * Dv + e];
    __syncthreads();
    float* __restrict__ S = h_out + (size_t)h * Dk * Dv;
    float* __restrict__ U = u_scratch + (size_t)h * C * Dv;

    for (int base = 0; base < L; base += C) {
        const int cur = min(C, L - base);          // partial final chunk allowed

        // -- per-token log-decay + write strength, then inclusive cumulative sum of
        //    the log-decays into s_ld (== ℓ_t; exp(ℓ_t) is the bounded decay b_t).
        for (int t = tx; t < cur; t += NT) {
            s_ld[t]   = logdecay[(size_t)(base + t) * H + h];
            s_beta[t] = beta    [(size_t)(base + t) * H + h];
        }
        __syncthreads();
        if (tx == 0) {
            float acc = 0.f;
            for (int t = 0; t < cur; ++t) { acc += s_ld[t]; s_ld[t] = acc; }
        }
        __syncthreads();

        // -- the per-token decays, hoisted out of the (t,d) and (i,d,s) loops below.
        for (int t = tx; t < cur; t += NT) {
            s_b[t]  = __expf(s_ld[t]);
            s_dC[t] = __expf(s_ld[cur - 1] - s_ld[t]);   // ℓ is a cumsum of ≤0, so ≤ 1
        }

        // -- the two Gram tiles, built together so each k_s row is read once for
        //    both: Ã[t,s] = β_t exp(ℓ_t−ℓ_s)(k_t·k_s) (unit lower-triangular, the
        //    forward-substitution system) and QK[t,s] = exp(ℓ_t−ℓ_s)(q_t·k_s)
        //    (the outputs stage's cross term, decay already folded in).
        for (int p = tx; p < cur * cur; p += NT) {
            const int t = p / cur, s = p % cur;
            if (s > t) {
                s_M[t * C + s]  = 0.f;
                s_QK[t * C + s] = 0.f;
                continue;
            }
            float kk = 0.f, qk = 0.f;
            for (int i = 0; i < Dk; ++i) {
                const float ks = k[gd_idxKD(base + s, h, i, H, Dk)];
                kk += k[gd_idxKD(base + t, h, i, H, Dk)] * ks;
                qk += q[gd_idxKD(base + t, h, i, H, Dk)] * ks;
            }
            const float decay = __expf(s_ld[t] - s_ld[s]);
            s_QK[t * C + s] = decay * qk;
            s_M [t * C + s] = (s == t) ? 1.0f : s_beta[t] * decay * kk;
        }
        __syncthreads();

        // -- RHS (rescaled): ũ_t = β_t v_t − β_t exp(ℓ_t)(k_t·S_0)   (no division)
        for (int p = tx; p < cur * Dv; p += NT) {
            const int t = p / Dv, d = p % Dv;
            float kS = 0.f;
            for (int i = 0; i < Dk; ++i)
                kS += k[gd_idxKD(base + t, h, i, H, Dk)] * S[gd_idxS(i, d, Dv)];
            const float vt = v[gd_idxVD(base + t, h, d, H, Dv)];
            U[(size_t)t * Dv + d] = s_beta[t] * (vt - s_b[t] * kS);
        }
        __syncthreads();

        // -- forward substitution: ũ_t -= Σ_{s<t} Ã[t,s] ũ_s  (sequential in t)
        for (int t = 1; t < cur; ++t) {
            for (int d = tx; d < Dv; d += NT) {
                float acc = 0.f;
                for (int s = 0; s < t; ++s) acc += s_M[t * C + s] * U[(size_t)s * Dv + d];
                U[(size_t)t * Dv + d] -= acc;
            }
            __syncthreads();
        }

        // -- outputs: o_t = exp(ℓ_t)(q_t·S_0) + Σ_{s<=t} exp(ℓ_t−ℓ_s)(q_t·k_s) ũ_s
        for (int p = tx; p < cur * Dv; p += NT) {
            const int t = p / Dv, d = p % Dv;
            float qS = 0.f;
            for (int i = 0; i < Dk; ++i)
                qS += q[gd_idxKD(base + t, h, i, H, Dk)] * S[gd_idxS(i, d, Dv)];
            float cross = 0.f;
            for (int s = 0; s <= t; ++s)
                cross += s_QK[t * C + s] * U[(size_t)s * Dv + d];
            o_out[gd_idxVD(base + t, h, d, H, Dv)] = s_b[t] * qS + cross;
        }
        __syncthreads();                           // outputs consumed S_0 before overwrite

        // -- state carry: S_C = exp(ℓ_{cur-1}) S_0 + Σ_s exp(ℓ_{cur-1}−ℓ_s) k_s ũ_s^T
        const float bC = s_b[cur - 1];
        for (int p = tx; p < Dk * Dv; p += NT) {
            const int i = p / Dv, d = p % Dv;
            float ku = 0.f;
            for (int s = 0; s < cur; ++s)
                ku += s_dC[s] * k[gd_idxKD(base + s, h, i, H, Dk)]
                          * U[(size_t)s * Dv + d];
            S[gd_idxS(i, d, Dv)] = bC * S[gd_idxS(i, d, Dv)] + ku;
        }
        __syncthreads();                           // S_C visible as S_0 for next chunk
    }
}

// Per-head LOG-decay ℓ = dt·(−exp(A_log)) with dt = softplus(a_raw + dt_bias). This
// is exactly log(a) of selective_scan_update's decay a, but kept in log space so
// the chunk kernel's cumulative sum never underflows (feeds `logdecay`).
// Elementwise over n = num_tokens*H entries of a token-major [T, H] a_raw, so one
// launch covers a whole chunk; dt_bias/A_log are per-head and re-indexed by i % H.
__global__ void gated_delta_logdecay_kernel(const float* __restrict__ a_raw,
                                           const float* __restrict__ dt_bias,
                                           const float* __restrict__ A_log,
                                           float* __restrict__ logdecay_out, int H, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i % H;
    const float dt = softplus_stable(a_raw[i] + dt_bias[h]);
    logdecay_out[i] = dt * (-__expf(A_log[h]));
}

void launch_gated_delta_chunked_prefill(const float* d_k, const float* d_q, const float* d_v,
                                        const float* d_logdecay, const float* d_beta,
                                        const float* d_h_prev, float* d_o_out, float* d_h_out,
                                        float* d_u_scratch, int num_heads, int num_tokens,
                                        int key_head_dim, int value_head_dim,
                                        cudaStream_t stream) {
    // One block per head; 256 threads spread the intra-chunk work. Shared memory
    // (s_ld/s_beta/s_M) is statically sized to the CHUNK tile.
    if (num_tokens <= 0) return;
    gated_delta_chunked_prefill_kernel<<<num_heads, 256, 0, stream>>>(
        d_k, d_q, d_v, d_logdecay, d_beta, d_h_prev, d_o_out, d_h_out, d_u_scratch,
        num_heads, num_tokens, key_head_dim, value_head_dim);
}

void launch_gated_delta_logdecay(const float* d_a_raw, const float* d_dt_bias,
                                 const float* d_A_log, float* d_logdecay_out,
                                 int num_heads, int num_tokens, cudaStream_t stream) {
    if (num_heads <= 0 || num_tokens <= 0) return;
    const int n = num_tokens * num_heads;
    const int threads = 256, blocks = (n + threads - 1) / threads;
    gated_delta_logdecay_kernel<<<blocks, threads, 0, stream>>>(
        d_a_raw, d_dt_bias, d_A_log, d_logdecay_out, num_heads, n);
}

// ============================================================================
// 3. GatedDeltaNet assembly helpers
// ============================================================================
__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ in,
                                    float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

template<bool Native>
__global__ void sigmoid_inplace_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float y = 1.0f / (1.0f + __expf(-x[i]));
    x[i] = Native ? round_bf16(y) : y;
}

// One block per (value head, token); blockDim.x = head_dim. L2-normalizes the
// (broadcast) query/key head over head_dim and copies the value head through.
// grid.y is the token axis: grid.y == 1 (every offset 0) is the decode step, and
// a block's work never depends on the token, so the batched launch below is
// bitwise equal to the per-token sweep it replaces.
__global__ void split_norm_broadcast_kernel(const float* __restrict__ qkv,
                                            float* __restrict__ q_out,
                                            float* __restrict__ k_out,
                                            float* __restrict__ v_out,
                                            int num_key_heads, int num_value_heads,
                                            int hd) {
    const int h = blockIdx.x;           // value head [0, num_value_heads)
    const int t = threadIdx.x;          // channel [0, hd)
    if (h >= num_value_heads || t >= hd) return;

    // Token-major strides: qkv rows are conv_dim wide, outputs num_value_heads*hd.
    const size_t tok = blockIdx.y;
    qkv   += tok * (size_t)(2 * num_key_heads + num_value_heads) * hd;
    q_out += tok * (size_t)num_value_heads * hd;
    k_out += tok * (size_t)num_value_heads * hd;
    v_out += tok * (size_t)num_value_heads * hd;

    const int ratio = num_value_heads / num_key_heads;   // GQA group size
    const int kh    = h / ratio;                          // source key/query head
    const int q_off = 0;
    const int k_off = num_key_heads * hd;
    const int v_off = 2 * num_key_heads * hd;

    const float qv = qkv[q_off + kh * hd + t];
    const float kv = qkv[k_off + kh * hd + t];

    // L2 norm over the head's hd channels (block reduction; eps matches HF l2norm).
    __shared__ float red[1024];
    // --- q --- (HF additionally scales the query by 1/sqrt(head_dim))
    red[t] = qv * qv; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    const float q_inv = rsqrtf(red[0] + 1e-6f); __syncthreads();
    // --- k ---
    red[t] = kv * kv; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    const float k_inv = rsqrtf(red[0] + 1e-6f);

    q_out[h * hd + t] = qv * q_inv * rsqrtf((float)hd);   // l2norm(q) * 1/sqrt(Dk)
    k_out[h * hd + t] = kv * k_inv;
    v_out[h * hd + t] = qkv[v_off + h * hd + t];
}

// Normalize, scale by gamma, then apply the model-specific output gate.
template<bool Sigmoid, bool Native = false, class Weight = float>
__global__ void gated_rmsnorm_per_head_kernel(const float* __restrict__ x,
                                              const float* __restrict__ z,
                                              const Weight* __restrict__ gamma,
                                              float* __restrict__ out,
                                              int dv, float eps) {
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    if (t >= dv) return;
    // Qwen3.5 RMSNormGated: normalize FIRST, scale by gamma, THEN apply the gate.
    const float xv = Native ? round_bf16(x[h * dv + t]) : x[h * dv + t];
    __shared__ float red[1024];
    red[t] = xv * xv; __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) { if (t < s) red[t] += red[t + s]; __syncthreads(); }
    const float inv = rsqrtf(red[0] / dv + eps);
    // GDN rounds the normalized value *before* gamma, unlike attention
    // RMSNorm. Its output gate uses FP32 sigmoid, then a final BF16 cast.
    const float scale = gdn_weight(gamma[t]);
    const float normed = Native ? round_bf16(round_bf16(xv * inv) * scale) : xv * inv * scale;
    const float gate = z[h * dv + t];
    const float y = normed * (Sigmoid ? 1.f / (1.f + __expf(-gate)) : silu(gate));
    out[h * dv + t] = Native ? round_bf16(y) : y;
}

void launch_bf16_to_f32(const void* d_in_bf16, float* d_out, int n, cudaStream_t stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    bf16_to_f32_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_in_bf16), d_out, n);
}
void launch_sigmoid_inplace(float* d_x, int n, cudaStream_t stream) {
    const int threads = 256, blocks = (n + threads - 1) / threads;
    sigmoid_inplace_kernel<false><<<blocks, threads, 0, stream>>>(d_x, n);
}
void launch_ssm_split_norm_broadcast(const float* d_qkv, float* d_q_out, float* d_k_out,
                                     float* d_v_out, int num_key_heads, int num_value_heads,
                                     int head_dim, cudaStream_t stream) {
    split_norm_broadcast_kernel<<<num_value_heads, head_dim, 0, stream>>>(
        d_qkv, d_q_out, d_k_out, d_v_out, num_key_heads, num_value_heads, head_dim);
}
void launch_ssm_split_norm_broadcast_batched(const float* d_qkv, float* d_q_out, float* d_k_out,
                                             float* d_v_out, int num_key_heads,
                                             int num_value_heads, int head_dim,
                                             int num_tokens, cudaStream_t stream) {
    if (num_tokens <= 0 || num_value_heads <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_value_heads), static_cast<unsigned>(num_tokens));
    split_norm_broadcast_kernel<<<grid, head_dim, 0, stream>>>(
        d_qkv, d_q_out, d_k_out, d_v_out, num_key_heads, num_value_heads, head_dim);
}
void launch_gated_rmsnorm_per_head(const float* d_x, const float* d_z, const float* d_gamma,
                                   float* d_out, int num_heads, int dv, float eps,
                                   cudaStream_t stream) {
    gated_rmsnorm_per_head_kernel<false><<<num_heads, dv, 0, stream>>>(d_x, d_z, d_gamma, d_out, dv, eps);
}

void launch_sigmoid_rmsnorm_per_head(const float* d_x, const float* d_z, const float* d_gamma,
                                   float* d_out, int num_heads, int dv, float eps,
                                   cudaStream_t stream) {
    gated_rmsnorm_per_head_kernel<true><<<num_heads, dv, 0, stream>>>(d_x, d_z, d_gamma, d_out, dv, eps);
}

#ifdef BLACKWELL_Q4_DRAFTS
// One row per warp as in half_gemv_warp_kernel. Block boundaries
// coincide with matrix boundaries, including the two 32-row projections.
// Fold sigmoid_inplace_kernel<true> after the original BF16 beta round.
__global__ void gdn_project(Q4GdnWeights w, const float* __restrict__ x,
                            float* __restrict__ work) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const auto* weights = row < 8192 ? w.qkv + row * 2048 :
                          row < 12288 ? w.z + (row - 8192) * 2048 :
                          row < 12320 ? w.a + (row - 12288) * 2048 :
                                        w.b + (row - 12320) * 2048;
    float dot = 0.f;
    #pragma unroll 8
    for (int i = lane; i < 2048; i += 32)
        dot += __bfloat162float(weights[i]) * x[i];
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    if (!lane) {
        const float y = round_bf16(dot);
        work[row] = row < 12320 ? y : round_bf16(1.f / (1.f + __expf(-y)));
    }
}

cudaError_t launch_q4_gdn_decode(Q4GdnWeights w, const float* x,
        float* history, float* state, float* work, float* gated, cudaStream_t stream) {
    auto* z = work + 8192;
    auto* a = z + 4096;
    auto* beta = a + 32;
    auto* qkv = beta + 32;
    auto* q = qkv + 8192;
    auto* k = q + 4096;
    auto* v = k + 4096;
    auto* out = v + 4096;
    gdn_project<<<12352 / 8, 256, 0, stream>>>(w, x, work);
    if (auto e = cudaGetLastError()) return e;
    causal_conv1d_update_kernel<true><<<32, 256, 0, stream>>>(
        work, history, w.conv, nullptr, qkv, 8192, 4, true);
    if (auto e = cudaGetLastError()) return e;
    split_norm_broadcast_kernel<<<32, 128, 0, stream>>>(qkv, q, k, v, 16, 32, 128);
    if (auto e = cudaGetLastError()) return e;
    selective_scan_update_kernel<<<32, 128, 0, stream>>>(
        q, k, v, nullptr, a, w.bias, w.log_a, beta, state, out, 128, 128, false);
    if (auto e = cudaGetLastError()) return e;
    gated_rmsnorm_per_head_kernel<true, true><<<32, 128, 0, stream>>>(
        out, z, w.gamma, gated, 128, 1.e-6f);
    return cudaGetLastError();
}

// One warp owns 32 independent value columns across all rows. Keep
// the ordered FP32 contractions and SM120 release FMA boundaries of
// selective_scan_update_kernel, including the rounded correction term.
// Reusing the rounded decay product from the first pass changes state.
__global__ void ordered_columns(const float* __restrict__ q, const float* __restrict__ k,
                                const float* __restrict__ v, const float* __restrict__ dt,
                                const float* __restrict__ bias, const float* __restrict__ log_a,
                                const float* __restrict__ beta, float* __restrict__ state,
                                float* __restrict__ out, int rows) {
    const int h = blockIdx.x;
    const int d = blockIdx.y * 32 + threadIdx.x;
    state += h * 128 * 128 + d;
    float column[128];
    #pragma unroll
    for (int i = 0; i < 128; ++i) column[i] = state[i * 128];
    for (int row = 0; row < rows; ++row) {
        const int head = row * 32 + h;
        const int base = head * 128;
        const float a = __expf(softplus_stable(dt[head] + bias[h]) * (-__expf(log_a[h])));
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; ++i)
            dot = __fmaf_rn(__fmul_rn(a, column[i]), k[base + i], dot);
        const float corr = beta[head] * (v[base + d] - dot);
        float acc = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            column[i] = __fmaf_rn(a, column[i], __fmul_rn(corr, k[base + i]));
            acc = __fmaf_rn(q[base + i], column[i], acc);
        }
        out[base + d] = acc;
    }
    #pragma unroll
    for (int i = 0; i < 128; ++i) state[i * 128] = column[i];
}

void launch_q4_columns(const float* q, const float* k, const float* v,
                       const float* dt, const float* bias, const float* log_a,
                       const float* beta, float* state, float* out, int rows, cudaStream_t stream) {
    if (rows > 1)
        ordered_columns<<<dim3(32, 4), 32, 0, stream>>>(q, k, v, dt, bias, log_a, beta, state, out, rows);
    else if (rows == 1)
        launch_selective_scan_update(q, k, v, nullptr, dt, bias, log_a, beta, state, out, 32, 128, 128, false, stream);
}

void launch_q4_gdn_inputs(const float* raw, float* history, const float* conv,
                          float* qkv, float* beta, cudaStream_t stream, int rows) {
    if (rows>1) {
        causal_conv1d_chunk_kernel<true><<<32,256,0,stream>>>(
            raw,history,conv,nullptr,qkv,8192,4,rows,true);
        sigmoid_inplace_kernel<true><<<rows,32,0,stream>>>(beta,32*rows);
        return;
    }
    causal_conv1d_update_kernel<true><<<32, 256, 0, stream>>>(
        raw, history, conv, nullptr, qkv, 8192, 4, true);
    sigmoid_inplace_kernel<true><<<1, 32, 0, stream>>>(beta, 32);
}

void launch_q4_gdn_norm(const float* x, const float* z, const float* gamma,
                        float* out, cudaStream_t stream, int rows) {
    gated_rmsnorm_per_head_kernel<true, true><<<32*rows, 128, 0, stream>>>(x, z, gamma, out, 128, 1.e-6f);
}
#endif

}} // namespace blackwell::ssm

#include "bf16_linear.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Распаковка половинных типов весов в FP32 для шаблонного GEMV
__device__ __forceinline__ float gemv_to_fp32(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float gemv_to_fp32(__half v)        { return __half2float(v); }

// ============================================================================
// ЭТАЛОННОЕ ЯДРО GEMV ДЛЯ ПОЛОВИННЫХ ТИПОВ (Warp-Level Reduction) - МАКСИМАЛЬНАЯ ТОЧНОСТЬ
// ============================================================================
template <typename WT, bool Round = false>
__global__ void half_gemv_warp_kernel(const WT* __restrict__ W_half,
                                      const float* __restrict__ X,
                                      float* __restrict__ Y,
                                      size_t M,
                                      size_t K)
{
    // Каждый варп (32 потока) отвечает за одну строку матрицы
    size_t row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane   = threadIdx.x % 32;

    if (row >= M) return;

    // grid.y — ось токенов (grid.y == 1 у однострочных пусков, смещения тогда 0).
    // Веса общие, так что добавление токена НЕ меняет порядок редукции варпа:
    // строка (t, row) побитово равна отдельному пуску на строке t.
    X += (size_t)blockIdx.y * K;
    Y += (size_t)blockIdx.y * M;

    const WT* cur_W_row = W_half + row * K;

    // Нативное накопление во float32 (использует аппаратные FMA инструкции CUDA)
    float dot = 0.0f;

    for (size_t col = lane; col < K; col += 32) {
        // Декодируем вес из BF16/FP16 во Float32
        float w_val = gemv_to_fp32(cur_W_row[col]);

        // Вектор X поступает из нормализации в полной точности Float32
        float x_val = X[col];

        // Математика идет без потерь в 32 битах
        dot += w_val * x_val;
    }

    // Быстрая каскадная редукция суммы внутри варпа
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    }

    // Нулевой поток варпа записывает финальный ответ
    if (lane == 0) {
        // 🎯 ИСПРАВЛЕНО: Пишем чистый FP32 без искусственного урезания до BF16!
        // Теперь Softmax механизма внимания получит идеальные, неискаженные данные.
        if constexpr (Round) Y[row] = __bfloat162float(__float2bfloat16_rn(dot));
        else Y[row] = dot;
    }
}

// ============================================================================
// ФУНКЦИЯ ЗАПУСКА
// ============================================================================
void launch_bf16_gemv_kernel(const void* d_W_bf16,
                             const float* d_X,
                             float* d_Y,
                             size_t M,
                             size_t K)
{
    int threads = 256;
    // Общее количество потоков рассчитывается так, чтобы выделить 32 потока на строку
    size_t total_threads = M * 32;
    size_t blocks = (total_threads + threads - 1) / threads;

    half_gemv_warp_kernel<__nv_bfloat16><<<blocks, threads>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_W_bf16),
        d_X, d_Y, M, K
    );
}

// Батч по токенам: та же сетка по строкам, плюс grid.y == num_tokens. Контракт
// (включая побитовое равенство с однострочным пуском) — в bf16_linear.cuh.
void launch_bf16_gemv_batched(const void* d_W_bf16,
                              const float* d_X,
                              float* d_Y,
                              size_t M,
                              size_t K,
                              size_t num_tokens)
{
    launch_bf16_gemv_batched(d_W_bf16, d_X, d_Y, M, K, num_tokens, nullptr);
}

void launch_bf16_gemv_batched(const void* d_W_bf16, const float* d_X, float* d_Y,
                              size_t M, size_t K, size_t num_tokens, cudaStream_t stream)
{
    if (M == 0 || num_tokens == 0) return;
    int threads = 256;
    size_t total_threads = M * 32;
    size_t blocks = (total_threads + threads - 1) / threads;

    dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(num_tokens));
    half_gemv_warp_kernel<__nv_bfloat16><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_W_bf16),
        d_X, d_Y, M, K
    );
}

#ifdef BLACKWELL_Q4_DRAFTS
// Preserve IEEE order even for subnormals under FTZ. Collapse signed zero
// and rank any nonfinite input above all finite values for fail-closed output.
__global__ void q4_checked_greedy(const float* __restrict__ logits,
                                  float* __restrict__ packet) {
    __shared__ unsigned keys[32], ids[32];
    const unsigned tid = threadIdx.x;
    unsigned best = 0, id = ~0u;
    #pragma unroll 4
    for (unsigned i = tid; i < 248320; i += 1024) {
        const unsigned bits = __float_as_uint(logits[i]);
        const unsigned mag = bits & 0x7fffffffu;
        const unsigned key = mag >= 0x7f800000u ? ~0u :
            (bits >> 31 ? 0x80000000u - mag : 0x80000000u + mag);
        if (key > best) {
            best = key;
            id = i;
        }
    }
    const unsigned peak = __reduce_max_sync(~0u,best);
    const unsigned winner = __reduce_min_sync(~0u,best == peak ? id : ~0u);
    if ((tid % 32) == 0) {
        keys[tid/32] = peak;
        ids[tid/32] = winner;
    }
    __syncthreads();
    if (tid < 32) {
        const unsigned top = __reduce_max_sync(~0u,keys[tid]);
        const unsigned first = __reduce_min_sync(~0u,keys[tid] == top ? ids[tid] : ~0u);
        if (!tid) {
            packet[0] = __uint_as_float(first);
            packet[1] = __uint_as_float(top == ~0u);
        }
    }
}

cudaError_t launch_q4_checked_greedy(const float* logits, float* packet) {
    if (!logits || !packet) return cudaErrorInvalidValue;
    q4_checked_greedy<<<1,1024>>>(logits,packet);
    return cudaGetLastError();
}

// Keep one ordered FP32 dot per lane and the original shuffle tree.
// Larger complete panels amortize loads across eight rows and columns.
// The 4 x 2 fallback also handles incomplete token and column tiles.
template<int R, int C>
__global__ void native_panel(const __nv_bfloat16* w, const float* x,
                             float* y, int m, int k, int tokens) {
    const int first = blockIdx.y * R;
    const int col = (blockIdx.x * (blockDim.x/32) + threadIdx.x/32) * C;
    const int lane = threadIdx.x%32;
    if (col >= m) return;
    float sum[R][C]{};
    for (int j=lane; j<k; j+=32) {
        float b[C];
        #pragma unroll
        for (int c=0;c<C;++c) b[c] = __bfloat162float(w[(col+c)*k+j]);
        #pragma unroll
        for (int i=0;i<R;++i) {
            const int row = R == 8 ? first+i : min(first+i,tokens-1);
            const float a = x[row*k+j];
            #pragma unroll
            for (int c=0;c<C;++c) sum[i][c] += b[c]*a;
        }
    }
    #pragma unroll
    for (int d=16; d; d/=2) {
        #pragma unroll
        for (int i=0;i<R;++i) {
            #pragma unroll
            for (int c=0;c<C;++c) sum[i][c] += __shfl_down_sync(0xffffffffu,sum[i][c],d);
        }
    }
    if (!lane) {
        #pragma unroll
        for (int i=0;i<R;++i) if (R == 8 || first+i < tokens) {
            #pragma unroll
            for (int c=0;c<C;++c)
                y[(first+i)*m+col+c] = __bfloat162float(__float2bfloat16_rn(sum[i][c]));
        }
    }
}

void launch_bf16_gemv_batched(const void* w, const float* x, float* y, size_t m, size_t k,
                              size_t tokens, cudaStream_t stream, bool native)
{
    if (!native) {
        launch_bf16_gemv_batched(w, x, y, m, k, tokens, stream);
        return;
    }
    if (!m || !tokens) return;
    if (tokens>=32 && tokens<=1024 && m>=256 && m<=8192 && !(m%2) && k<=8192) {
        auto weights = static_cast<const __nv_bfloat16*>(w);
        if (tokens >= 64 && !(tokens%8) && m >= 2048 && !(m%32) && (k == 2048 || k == 4096))
            native_panel<8,8><<<dim3(m/32,tokens/8),128,0,stream>>>(weights,x,y,int(m),int(k),int(tokens));
        else
            native_panel<4,2><<<dim3((m+15)/16,(tokens+3)/4),256,0,stream>>>(weights,x,y,int(m),int(k),int(tokens));
        return;
    }
    dim3 grid(static_cast<unsigned>((m + 7) / 8), static_cast<unsigned>(tokens));
    half_gemv_warp_kernel<__nv_bfloat16,true><<<grid,256,0,stream>>>(
        static_cast<const __nv_bfloat16*>(w), x, y, m, k);
}
#endif

// FP16 вариант: lm_head/embed у AWQ-чекпойнтов хранятся в half
void launch_fp16_gemv_kernel(const void* d_W_fp16,
                             const float* d_X,
                             float* d_Y,
                             size_t M,
                             size_t K)
{
    int threads = 256;
    size_t total_threads = M * 32;
    size_t blocks = (total_threads + threads - 1) / threads;

    half_gemv_warp_kernel<__half><<<blocks, threads>>>(
        reinterpret_cast<const __half*>(d_W_fp16),
        d_X, d_Y, M, K
    );
}
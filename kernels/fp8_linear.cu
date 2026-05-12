#include "fp8_linear.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cmath>

#define GEMV_BLOCK_SIZE 128
#define QUANT_BLOCK_SIZE 1024

// 🎯 Отключено по умолчанию для идеального совпадения с Weight-Only семантикой Hugging Face
#define FORCE_ACTIVATION_QUANTIZATION false

// ============================================================================
// ЗОЛОТАЯ РЕАЛИЗАЦИЯ РАСЧЁТА СКЕЙЛА PYTORCH
// ============================================================================
__global__ void quantize_per_token_kernel(const float* __restrict__ X, float* __restrict__ token_scale, size_t K) {
    __shared__ float s_max_vals[32];

    float thread_max = 0.0f;
    for (size_t i = threadIdx.x; i < K; i += blockDim.x) {
        thread_max = fmaxf(thread_max, fabsf(X[i]));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        thread_max = fmaxf(thread_max, __shfl_down_sync(0xFFFFFFFF, thread_max, offset));
    }

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    if (lane_id == 0) {
        s_max_vals[warp_id] = thread_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_max = (lane_id < (blockDim.x >> 5)) ? s_max_vals[lane_id] : 0.0f;
        
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_max = fmaxf(block_max, __shfl_down_sync(0xFFFFFFFF, block_max, offset));
        }

        if (threadIdx.x == 0) {
            float max_val = fmaxf(block_max, 1e-12f);
            float scale = max_val / 448.0f;
            
            token_scale[0] = scale;        
            token_scale[1] = 1.0f / scale; 
        }
    }
}

void launch_quantize_per_token_kernel(const float* d_X, float* d_token_scale, size_t K) {
    quantize_per_token_kernel<<<1, QUANT_BLOCK_SIZE>>>(d_X, d_token_scale, K);
}

// ============================================================================
// ВНУТРЕННИЕ ФУНКЦИИ РЕДУКЦИИ И ДЕКВАНТИЗАЦИИ
// ============================================================================
__inline__ __device__ float gemv_warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFF, val, offset));
    }
    return val;
}

__inline__ __device__ float gemv_block_reduce_max(float val, float* shared_warp_maxes) {
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    val = gemv_warp_reduce_max(val);

    if (lane_id == 0) shared_warp_maxes[warp_id] = val;
    __syncthreads();

    float warp_val = (threadIdx.x < (GEMV_BLOCK_SIZE / 32)) ? shared_warp_maxes[lane_id] : 0.0f;
    if (warp_id == 0) warp_val = gemv_warp_reduce_max(warp_val);
    return warp_val;
}

__inline__ __device__ float gemv_warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

__inline__ __device__ float gemv_block_reduce_sum(float val, float* shared_warp_sums) {
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    val = gemv_warp_reduce_sum(val);

    if (lane_id == 0) shared_warp_sums[warp_id] = val;
    __syncthreads();

    float warp_val = (threadIdx.x < (GEMV_BLOCK_SIZE / 32)) ? shared_warp_sums[lane_id] : 0.0f;
    if (warp_id == 0) warp_val = gemv_warp_reduce_sum(warp_val);
    return warp_val;
}

__inline__ __device__ float device_unpack_fp8_e4m3(uint8_t byte_val) {
    if ((byte_val & 0x7F) == 0) return 0.0f;
    int sign = (byte_val & 0x80) ? -1 : 1;
    int exp  = (byte_val & 0x78) >> 3;
    int mant = byte_val & 0x07;

    if (exp == 0) return sign * ldexpf(static_cast<float>(mant) / 8.0f, -6);
    return sign * ldexpf(1.0f + static_cast<float>(mant) / 8.0f, exp - 7);
}

// 🎯 Золотое RNE-квантование (используется только если включено)
__inline__ __device__ float golden_rne_quantize_e4m3(float x, float scale) {
    float scaled = x / scale;
    if (fabsf(scaled) < 1e-4f) return 0.0f;

    scaled = fminf(fmaxf(scaled, -448.0f), 448.0f);
    
    uint32_t bits = __float_as_uint(scaled);
    uint32_t sign = bits & 0x80000000;
    uint32_t abs_bits = bits & 0x7FFFFFFF;
    
    uint32_t round_bit = (abs_bits >> 19) & 1;
    uint32_t sticky_bits = abs_bits & 0x0007FFFF;
    uint32_t lsb = (abs_bits >> 20) & 1;
    
    uint32_t quantized_bits = abs_bits >> 20;
    
    if (round_bit) {
        if (sticky_bits || lsb) {
            quantized_bits++;
        }
    }
    
    uint32_t res_bits = sign | (quantized_bits << 20);
    return __uint_as_float(res_bits) * scale; 
}

// 🎯 Эмуляция натувной логики HF: деквантизация элемента веса в строгий Bfloat16 перед умножением
__inline__ __device__ float get_hf_bf16_weight(uint8_t byte_val, float w_scale) {
    float raw_w = device_unpack_fp8_e4m3(byte_val);
    return __bfloat162float(__float2bfloat16(raw_w * w_scale));
}

// ============================================================================
// ЗОЛОТЫЕ ЯДРА УМНОЖЕНИЯ (С поэлементным применением скейла)
// ============================================================================
__global__ void fp8_gemv_kernel(const uint8_t* __restrict__ W_fp8,
                                const float* __restrict__ X,
                                const __nv_bfloat16* __restrict__ weight_scales,
                                const __nv_bfloat16* __restrict__ input_scale,
                                const float* __restrict__ token_scale,
                                float* __restrict__ Y,
                                size_t K,
                                int scale_stride) 
{
    size_t row_idx = blockIdx.x;
    const uint8_t* cur_W_row = W_fp8 + row_idx * K;
    __shared__ float shared_warp_acc[GEMV_BLOCK_SIZE / 32];

    // 🎯 Загружаем скейл весов для текущей строки один раз в быстрый регистр
    float w_scale = __bfloat162float(weight_scales[row_idx * scale_stride]);

    bool apply_quant = (input_scale != nullptr) || FORCE_ACTIVATION_QUANTIZATION;
    float d_scale = (input_scale != nullptr) ? __bfloat162float(*input_scale) : token_scale[0];

    float thread_acc = 0.0f;
    size_t num_vec_elems = K / 16;
    const uint4* W_vec = reinterpret_cast<const uint4*>(cur_W_row);

    for (size_t step = threadIdx.x; step < num_vec_elems; step += blockDim.x) {
        uint4 w_chunk = W_vec[step];
        const float* x_base = X + step * 16;

        float x[16];
        if (apply_quant) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                x[i] = golden_rne_quantize_e4m3(x_base[i], d_scale);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = x_base[i];
        }

        // Умножаем на строго округленные до Bfloat16 веса
        thread_acc += get_hf_bf16_weight( w_chunk.x        & 0xFF, w_scale) * x[0];
        thread_acc += get_hf_bf16_weight((w_chunk.x >>  8) & 0xFF, w_scale) * x[1];
        thread_acc += get_hf_bf16_weight((w_chunk.x >> 16) & 0xFF, w_scale) * x[2];
        thread_acc += get_hf_bf16_weight((w_chunk.x >> 24) & 0xFF, w_scale) * x[3];

        thread_acc += get_hf_bf16_weight( w_chunk.y        & 0xFF, w_scale) * x[4];
        thread_acc += get_hf_bf16_weight((w_chunk.y >>  8) & 0xFF, w_scale) * x[5];
        thread_acc += get_hf_bf16_weight((w_chunk.y >> 16) & 0xFF, w_scale) * x[6];
        thread_acc += get_hf_bf16_weight((w_chunk.y >> 24) & 0xFF, w_scale) * x[7];

        thread_acc += get_hf_bf16_weight( w_chunk.z        & 0xFF, w_scale) * x[8];
        thread_acc += get_hf_bf16_weight((w_chunk.z >>  8) & 0xFF, w_scale) * x[9];
        thread_acc += get_hf_bf16_weight((w_chunk.z >> 16) & 0xFF, w_scale) * x[10];
        thread_acc += get_hf_bf16_weight((w_chunk.z >> 24) & 0xFF, w_scale) * x[11];

        thread_acc += get_hf_bf16_weight( w_chunk.w        & 0xFF, w_scale) * x[12];
        thread_acc += get_hf_bf16_weight((w_chunk.w >>  8) & 0xFF, w_scale) * x[13];
        thread_acc += get_hf_bf16_weight((w_chunk.w >> 16) & 0xFF, w_scale) * x[14];
        thread_acc += get_hf_bf16_weight((w_chunk.w >> 24) & 0xFF, w_scale) * x[15];
    }

    float row_sum = gemv_block_reduce_sum(thread_acc, shared_warp_acc);

    if (threadIdx.x == 0) {
        // Поскольку w_scale уже учтен внутри цикла, просто защелкиваем финал
        Y[row_idx] = __bfloat162float(__float2bfloat16(row_sum));
    }
}

void launch_fp8_gemv_kernel(const void* d_W_fp8,
                            const float* d_X,
                            const void* d_weight_scales,
                            const void* d_input_scale,
                            const float* d_token_scale,
                            float* d_Y,
                            size_t M,
                            size_t K,
                            int scale_stride) {
    dim3 blocks(M);
    dim3 threads(GEMV_BLOCK_SIZE);
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(d_W_fp8);
    const __nv_bfloat16* ws_ptr = reinterpret_cast<const __nv_bfloat16*>(d_weight_scales);
    const __nv_bfloat16* is_ptr = reinterpret_cast<const __nv_bfloat16*>(d_input_scale);
    fp8_gemv_kernel<<<blocks, threads>>>(w_ptr, d_X, ws_ptr, is_ptr, d_token_scale, d_Y, K, scale_stride);
}

__global__ void fp8_gemv_residual_warp_kernel(const uint8_t* __restrict__ W_fp8,
                                              const float* __restrict__ X,
                                              const __nv_bfloat16* __restrict__ weight_scales,
                                              const __nv_bfloat16* __restrict__ input_scale,
                                              const float* __restrict__ token_scale,
                                              float* __restrict__ Y_accum,
                                              size_t M,
                                              size_t K,
                                              int scale_stride)
{
    size_t row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane   = threadIdx.x % 32;
    if (row >= M) return;

    // 🎯 Загружаем скейл весов в регистр каждого потока варпа
    float w_scale = __bfloat162float(weight_scales[row * scale_stride]);

    bool apply_quant = (input_scale != nullptr) || FORCE_ACTIVATION_QUANTIZATION;
    float d_scale = (input_scale != nullptr) ? __bfloat162float(*input_scale) : token_scale[0];

    const uint8_t* cur_W_row = W_fp8 + row * K;
    float dot = 0.0f;

    for (size_t col = lane; col < K; col += 32) {
        float w_val = get_hf_bf16_weight(cur_W_row[col], w_scale);
        float x_val = apply_quant ? golden_rne_quantize_e4m3(X[col], d_scale) : X[col];
        dot += w_val * x_val;
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        dot += __shfl_down_sync(0xffffffff, dot, offset);
    }

    if (lane == 0) {
        float res_delta = __bfloat162float(__float2bfloat16(dot));
        float new_acc = Y_accum[row] + res_delta;
        Y_accum[row] = __bfloat162float(__float2bfloat16(new_acc));
    }
}

void launch_fp8_gemv_residual_kernel(const void* d_W_fp8,
                                     const float* d_X,
                                     const void* d_weight_scales,
                                     const void* d_input_scale,
                                     const float* d_token_scale,
                                     float* d_Y_accum,
                                     size_t M,
                                     size_t K,
                                     int scale_stride)
{
    int threads = 256;
    size_t total_threads = M * 32;
    size_t blocks = (total_threads + threads - 1) / threads;
    const uint8_t* w_ptr = reinterpret_cast<const uint8_t*>(d_W_fp8);
    const __nv_bfloat16* ws_ptr = reinterpret_cast<const __nv_bfloat16*>(d_weight_scales);
    const __nv_bfloat16* is_ptr = reinterpret_cast<const __nv_bfloat16*>(d_input_scale);
    fp8_gemv_residual_warp_kernel<<<blocks, threads>>>(w_ptr, d_X, ws_ptr, is_ptr, d_token_scale, d_Y_accum, M, K, scale_stride);
}
#include "q4_portable.cuh"
#include "q4_activation.h"
#include <math_constants.h>
#include <cmath>
#include <stdexcept>

namespace blackwell::qwen4::portable {
namespace {
constexpr int H = 2048, D = 4*H;

// Match separate FP32 ufunc operations even in a fast-math build. Coefficients
// for exp and sin/cos from NumPy _core/src/umath/{npy_simd_data.h,
// loops_trigonometric.dispatch.cpp}. See NUMPY-LICENSE.txt.
using activation::exponential;
__device__ float sig(float x) { return __fdiv_rn(1.f, 1.f + exponential(-x)); }

// NumPy contiguous pairwise sum. 128-element leaves have eight running
// totals. The tree above them adds neighboring halves, never contracting
// a product with its accumulation. Here widths are 128, 256 or 2048.
__device__ float sum_products(const float* x, const float* y, int width) {
    float leaf[16];
    const int count = width/128;
    for (int j = 0; j < count; ++j) {
        float s[8]{};
        for (int i = 0; i < 128; ++i) {
            const int k = j*128+i;
            s[i%8] += y ? __fmul_rn(x[k], y[k]) : x[k];
        }
        leaf[j] = ((s[0]+s[1])+(s[2]+s[3])) + ((s[4]+s[5])+(s[6]+s[7]));
    }
    for (int step = 1; step < count; step *= 2)
        for (int j = 0; j < count; j += 2*step) leaf[j] += leaf[j+step];
    return leaf[0];
}

template<int lanes, bool fused, class T>
__device__ float narrow(const float* x, const T* w, int k) {
    float s[lanes]{};
    for (int i = 0; i < k; ++i) {
        auto& r = s[i%lanes];
        if constexpr (fused) r = __fmaf_rn(x[i], float(w[i]), r);
        else r += __fmul_rn(x[i], float(w[i]));
    }
    if constexpr (lanes == 8) {
        for (int j = 0; j < 4; ++j) s[j] += s[j+4];
        return (s[0]+s[1])+(s[2]+s[3]);
    } else {
        for (int h = lanes; h > 2; h /= 2)
            for (int j = 0; j < h/2; ++j) s[j] = s[2*j]+s[2*j+1];
        return s[0]+s[1];
    }
}

// One token remains independently executable. Partition K as in the pinned
// four-row OpenBLAS SkylakeX SGEMM, including the balanced final two panels.
__global__ void dense(const Bf* w, const float* x, float* y, int n, int k) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    w += j*k;
    if (n == 1) { y[j] = narrow<8,true>(x,w,k); return; }
    if (n <= 32) { y[j] = narrow<16,true>(x,w,k); return; }
    float total = 0;
    while (k) {
        const int panel = k >= 896 ? 448 : k > 448 ? k/2 : k;
        float dot = 0;
        for (int i = 0; i < panel; ++i) dot = __fmaf_rn(x[i], float(w[i]), dot);
        total += dot;
        k -= panel;
        x += panel;
        w += panel;
    }
    y[j] = total;
}

__global__ void norm(const float* x, float* y, const Bf* w, int width, bool grouped) {
    int row = blockIdx.x;
    x += row*width;
    y += row*width;
    if (grouped) w += row*width;
    __shared__ float denom;
    if (!threadIdx.x)
        denom = __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_products(x,x,width), float(width)), 1.e-6f));
    __syncthreads();
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        y[i] = __fdiv_rn(x[i],denom) * (1.f+float(w[i]));
}

__global__ void activate(float* data, bool inject) {
    int j = threadIdx.x;
    float v = data[j]*0.25f;
    data[j] = (inject ? 2.f : v)*sig(v);
}

__global__ void collapse(const float* z, const float* high, float* y) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    float s = 0;
    for (int j = i; j < D; j += H) s += __fmul_rn(z[j],sig(high[j]));
    y[i] = s*0.25f;
}

__global__ void residual(const float* x, const float* block, const float* inj, float* y) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    y[i] = x[i] + __fmul_rn(inj[i/H],block[i%H]);
}

__global__ void ple_gate(Ple op) {
    const int base = blockIdx.x*H;
    __shared__ float gate;
    if (!threadIdx.x) {
        float d = __fdiv_rn(sum_products(op.key.data+base, op.query.data+base,H), __fsqrt_rn(float(H)));
        gate = sig(d == 0 ? 0 : copysignf(__fsqrt_rn(fmaxf(fabsf(d),1.e-6f)),d));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        op.gated.data[base+j] = gate*op.value.data[j];
}

__global__ void ple_conv(Ple op) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    for (int i = 0; i < 8; ++i) op.next_history.data[i*D+j] = op.history.data[(i+1)*D+j];
    op.next_history.data[8*D+j] = op.normalized.data[j];
    float s = 0;
    for (int i = 0; i < 4; ++i) {
        float v = i == 3 ? op.normalized.data[j] : op.history.data[3*i*D+j];
        s += __fmul_rn(v,float(op.conv.data[4*j+i]));
    }
    op.y.data[j] = op.x.data[j] + (op.gated.data[j] + __fmul_rn(s,sig(s)));
}
} // namespace

void project(const Bf* w, const float* x, float* y, int n, int k) {
    dense<<<(n+127)/128,128>>>(w,x,y,n,k);
}
void read(HcRead op) {
    norm<<<4,256>>>(op.x.data,op.z.data,op.norm.data,H,true);
    project(op.down.data,op.z.data,op.low.data,256,D);
    activate<<<1,256>>>(op.low.data,false);
    project(op.up.data,op.low.data,op.high.data,D,256);
    collapse<<<H/256,256>>>(op.z.data,op.high.data,op.mixed.data);
    if (op.inject.data) {
        project(op.inject.data,op.z.data,op.injection.data,4,D);
        activate<<<1,4>>>(op.injection.data,true);
    }
}
void join(const float* x, const float* block, const float* injection, float* y) {
    residual<<<D/256,256>>>(x,block,injection,y);
}
void ple(Ple op) {
    project(op.key_proj.data,op.embedding.data,op.key.data,D,H);
    project(op.value_proj.data,op.embedding.data,op.value.data,H,H);
    norm<<<4,256>>>(op.key.data,op.key.data,op.norm_key.data,H,true);
    norm<<<4,256>>>(op.x.data,op.query.data,op.norm_query.data,H,true);
    ple_gate<<<4,256>>>(op);
    norm<<<4,256>>>(op.gated.data,op.normalized.data,op.norm_conv.data,H,true);
    ple_conv<<<D/256,256>>>(op);
}

namespace {
__global__ void convolution(const float* raw, const float* taps, float* hist, float* y) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0;
    for (int i = 0; i < 4; ++i)
        s += __fmul_rn(taps[j*4+i],i == 3 ? raw[j] : hist[j*3+i]);
    hist[j*3] = hist[j*3+1];
    hist[j*3+1] = hist[j*3+2];
    hist[j*3+2] = raw[j];
    y[j] = s * sig(s);
}

// One value head per block. The contraction over keys uses separate product
// and sum rounding, as does each step in the state update.
__global__ void recurrence(const float* qkv, const float* b, const float* z,
                           const float* log_a, const float* gamma, const float* softplus,
                           float* state, float* output) {
    int h = blockIdx.x, j = threadIdx.x;
    const auto* q = qkv + (h/2)*128;
    const auto* k = q + H;
    int pos = h*128+j;
    __shared__ float query[128], key[128], out[128], qden, kden, denom;
    if (!j) {
        qden = __fsqrt_rn(sum_products(q,q,128) + 1.e-6f);
        kden = __fsqrt_rn(sum_products(k,k,128) + 1.e-6f);
    }
    __syncthreads();
    query[j] = __fdiv_rn(__fdiv_rn(q[j],qden), __fsqrt_rn(128.f));
    key[j] = __fdiv_rn(k[j],kden);
    __syncthreads();
    float rate = exponential(-exponential(log_a[h]) * softplus[h]);
    float* column = state + h*128*128+j;
    float memory = 0;
    for (int i = 0; i < 128; ++i) {
        column[128*i] = __fmul_rn(rate,column[128*i]);
        memory += __fmul_rn(key[i],column[128*i]);
    }
    float update = __fmul_rn(qkv[2*H+pos]-memory,sig(b[h]));
    float value = 0;
    for (int i = 0; i < 128; ++i) {
        column[128*i] += __fmul_rn(key[i],update);
        value += __fmul_rn(query[i],column[128*i]);
    }
    out[j] = value;
    __syncthreads();
    if (!j) denom = __fsqrt_rn(__fadd_rn(sum_products(out,out,128)/128.f,1.e-6f));
    __syncthreads();
    output[pos] = (__fdiv_rn(value,denom)*gamma[j]) * sig(z[pos]);
}

__global__ void rotate(float* data, int position) {
    int j = threadIdx.x;
    float frequency = __fdiv_rn(1.f,float(pow(1.e7,double(j)/32.)));
    float a = frequency*position;
    float n = rintf(a*0x1.45f306p-1f);
    float t = __fmaf_rn(n,-0x1.921fb0p0f,a);
    t = __fmaf_rn(n,-0x1.5110b4p-22f,t);
    t = __fmaf_rn(n,-0x1.846988p-48f,t);
    float u = __fmul_rn(t,t);
    float c = __fmaf_rn(u,0x1.98e616p-16f,-0x1.6c06dcp-10f);
    c = __fmaf_rn(u,c,0x1.55553cp-5f);
    c = __fmaf_rn(u,__fmaf_rn(u,c,-.5f),1.f);
    float s = __fmaf_rn(u,0x1.7d3bbcp-19f,-0x1.a06bbap-13f);
    s = __fmaf_rn(u,s,0x1.11119ap-7f);
    s = __fmaf_rn(u,s,-0x1.555556p-3f);
    s = __fmaf_rn(__fmul_rn(s,u),t,t);
    if (int(n)&1) { float old = s; s = c; c = -old; }
    if (int(n)&2) { c = -c; s = -s; }
    float* x = data + blockIdx.x*256+j;
    float lo = x[0], hi = x[32];
    x[0] = __fmul_rn(lo,c) - __fmul_rn(hi,s);
    x[32] = __fmul_rn(hi,c) + __fmul_rn(lo,s);
}

// The portable verification tile is at most four tokens. Consume the real
// selection in physical order, including the first group publication.
__global__ void selected(SelectedAttention op, const float* gate) {
    int h = blockIdx.x, j = threadIdx.x;
    __shared__ float weights[4];
    if (!j) {
        bool visible[4]{};
        for (int i = 0; i < 2051; ++i) {
            int id = op.ids.data[i];
            if (id >= 0 && id <= op.start) visible[id] = true;
        }
        float peak = -CUDART_INF_F;
        const float* q = op.q.data + h*256;
        for (int i = 0; i <= op.start; ++i) {
            const float* k = op.k.data + i*512+(h/8)*256;
            float dot = op.start == 3 ? narrow<8,true>(q,k,256) :
                        (op.start == 2 && i == 2) ? narrow<8,false>(q,k,256) :
                        narrow<4,false>(q,k,256);
            weights[i] = visible[i] ? dot/16.f : -CUDART_INF_F;
            peak = fmaxf(peak,weights[i]);
        }
        float total = 0;
        for (int i = 0; i <= op.start; ++i) {
            weights[i] = exponential(weights[i]-peak);
            total += weights[i];
        }
        for (int i = 0; i <= op.start; ++i) weights[i] = __fdiv_rn(weights[i],total);
    }
    __syncthreads();
    float v = 0;
    for (int i = 0; i <= op.start; ++i)
        v = __fmaf_rn(weights[i],op.v.data[i*512+(h/8)*256+j],v);
    op.output.data[h*256+j] = v * sig(gate[h*256+j]);
}

// The first block computes the independent expert gate. Each remaining
// warp shares one input load across two GEMVs. Keep the 32-stride FMA
// chains, shuffle tree and projection rounding of half_gemv_warp_kernel.
__global__ void shared_swiglu(const Bf* gate, const Bf* up, const Bf* scalar_weight,
                              const float* x, float* mid, float* scalar) {
    const int lane = threadIdx.x % 32;
    const int row = (int(blockIdx.x)-1)*4 + threadIdx.x/32;
    const bool single = blockIdx.x == 0;
    if (single && threadIdx.x >= 32) return;
    if (single) gate = scalar_weight;
    else {
        gate += row*H;
        up += row*H;
    }
    float g = 0.f, u = 0.f;
    #pragma unroll 8
    for (int j=lane; j<H; j+=32) {
        const float input = x[j];
        g += __bfloat162float(gate[j]) * input;
        if (!single) u += __bfloat162float(up[j]) * input;
    }
    #pragma unroll
    for (int d=16; d; d/=2) {
        g += __shfl_down_sync(~0u,g,d);
        if (!single) u += __shfl_down_sync(~0u,u,d);
    }
    if (!lane) {
        g = activation::bf16(g);
        if (single) *scalar = g;
        else mid[row] = activation::native_swiglu(g,activation::bf16(u));
    }
}

__global__ void product(const float* gate, const float* up, float* y, bool expert, bool native) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    float g = gate[j];
    // Expert quantization uses division, shared activation uses reciprocal.
    if (native) y[j] = activation::native_swiglu(g, up[j]);
    else y[j] = expert ? activation::swiglu(g, up[j]) : (g*sig(g))*up[j];
}

__global__ void probabilities(const float* logits, const int* ids, float* weights) {
    float peak = logits[0], e[256];
    for (int i = 1; i < 256; ++i) peak = fmaxf(peak,logits[i]);
    for (int i = 0; i < 256; ++i) e[i] = exponential(logits[i]-peak);
    float denominator = sum_products(e,nullptr,256);
    for (int i = 0; i < 8; ++i) {
        if (unsigned(ids[i]) >= 256) return; // dispatch rejects the whole row
        weights[i] = __fdiv_rn(e[ids[i]],denominator);
    }
    float selected = ((weights[0]+weights[1])+(weights[2]+weights[3])) +
                     ((weights[4]+weights[5])+(weights[6]+weights[7]));
    for (int i = 0; i < 8; ++i) weights[i] = __fdiv_rn(weights[i],selected);
}
__global__ void cast_scores(float* scores) {
    scores += 8*blockIdx.x;
    scores[threadIdx.x] = activation::bf16(scores[threadIdx.x]);
}

// Upstream index_add_ visits experts in ascending ID order. Round each
// weighted row and each addition independently before the next expert.
__global__ void scatter(const float* row, const int* rank, const float* scores, float* routed) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    routed[i] = activation::bf16(routed[i] + activation::bf16(row[i] * scores[*rank]));
}

// Each permutation entry encodes token * 8 + original route rank.
// Within one expert each token occurs at most once.
template<bool Scatter>
__global__ void permute(const float* src, float* dst, const float* scores, const int* ranks) {
    const int slot = ranks[blockIdx.y];
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = (slot/8)*H + col;
    const int packed = blockIdx.y*H + col;
    if constexpr (Scatter)
        dst[token] = activation::bf16(dst[token] + activation::bf16(src[packed] * scores[slot]));
    else dst[packed] = src[token];
}

template<bool Fused, bool Early>
__global__ void decode_scatter(const float* down, const int* order, const float* scores,
                               float* routed, const int* early_error, int* invalid,
                               float* shared, const float* scalar, float* result, const int* resident_count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if constexpr (!Early) {
        if (!i && *early_error) atomicExch(invalid,1);
    }
    if ((resident_count && *resident_count==8)!=Early) return;
    float sum=0.f;
    // Match decode_scatter in q4_bank.inl, including every BF16 boundary.
    #pragma unroll
    for (int j=0;j<8;++j)
        sum=activation::bf16(sum + activation::bf16(down[j*H+i] * scores[order[j]]));
    if constexpr (Fused) {
        shared[i]=activation::bf16(shared[i] * activation::bf16(sig(*scalar)));
        result[i]=activation::bf16(sum + shared[i]);
    } else routed[i]=sum;
}

__global__ void merge(const float* routed, float* shared, const float* scalar, float* y, bool native) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    scalar += i/H;
    if (native) {
        shared[i] = activation::bf16(shared[i] * activation::bf16(sig(*scalar)));
        y[i] = activation::bf16(routed[i] + shared[i]);
        return;
    }
    shared[i] = __fmul_rn(shared[i],sig(*scalar));
    y[i] = routed[i]+shared[i];
}
} // namespace

void linear(const float* raw, const float* a, const float* b, const float* z,
            const float* conv, const float* dt, const float* log_a, const float* gamma,
            float* history, float* state, float* qkv, float* output) {
    // NumPy logaddexp(0,x) uses scalar host libm, unlike its SIMD exp ufunc.
    // Reuse the 32-word QKV scratch tail as temporary storage for the 32 softplus values.
    float logits[32], bias[32];
    auto copy = [](void* to, const void* from, cudaMemcpyKind direction) {
        auto err = cudaMemcpy(to,from,32*sizeof(float),direction);
        if (err) throw std::runtime_error(cudaGetErrorString(err));
    };
    copy(logits,a,cudaMemcpyDeviceToHost);
    copy(bias,dt,cudaMemcpyDeviceToHost);
    for (int i = 0; i < 32; ++i) {
        float x = logits[i]+bias[i];
        logits[i] = fmaxf(x,0.f) + log1pf(expf(-fabsf(x)));
    }
    convolution<<<D/256,256>>>(raw,conv,history,qkv);
    copy(qkv+D,logits,cudaMemcpyHostToDevice);
    recurrence<<<32,128>>>(qkv,b,z,log_a,gamma,qkv+D,state,output);
}
void prepare(float* x, const Bf* w, int heads, int position) {
    norm<<<heads,256>>>(x,x,w,256,false);
    rotate<<<heads,32>>>(x,position);
}
void attend(SelectedAttention op, const float* gate) {
    if (op.tokens != 1 || op.start < 0 || op.start >= 4 || op.start >= op.capacity)
        throw std::invalid_argument("Portable Q4 attention context");
    selected<<<16,256>>>(op,gate);
}
void shared_projection(const Bf* gate, const Bf* up, const Bf* scalar_weight,
                       const float* x, float* mid, float* scalar, cudaStream_t stream) {
    shared_swiglu<<<1+512/4,128,0,stream>>>(gate,up,scalar_weight,x,mid,scalar);
}
void swiglu(const float* gate, const float* up, float* mid, bool expert, cudaStream_t stream, bool native, int rows) {
    product<<<2*rows,256,0,stream>>>(gate,up,mid,expert,native);
}
void gather_rows(const float* x, float* packed, const int* ranks, int rows, cudaStream_t stream) {
    permute<false><<<dim3(H/256,rows),256,0,stream>>>(x,packed,nullptr,ranks);
}
void scatter_rows(const float* down, float* routed, const float* scores, const int* ranks, int rows, cudaStream_t stream) {
    permute<true><<<dim3(H/256,rows),256,0,stream>>>(down,routed,scores,ranks);
}
void round_scores(float* scores, int rows, cudaStream_t stream) {
    cast_scores<<<rows,8,0,stream>>>(scores);
}
void scatter_bf16(const float* row, const int* rank, const float* scores, float* routed, cudaStream_t stream) {
    scatter<<<H/256,256,0,stream>>>(row,rank,scores,routed);
}
void scores(const float* logits, const int* ids, float* weights) {
    probabilities<<<1,1>>>(logits,ids,weights);
}
void decode_residual(const float* down, const int* order, const float* scores, float* routed,
                     const int* early_error, int* invalid, float* shared, const float* scalar,
                     float* result, bool fused, cudaStream_t stream, const int* resident_count, bool early) {
    if (early)
        decode_scatter<true,true><<<H/256,256,0,stream>>>(down,order,scores,routed,nullptr,nullptr,
                                                          shared,scalar,result,resident_count);
    else if (fused)
        decode_scatter<true,false><<<H/256,256,0,stream>>>(down,order,scores,routed,early_error,invalid,
                                                           shared,scalar,result,resident_count);
    else
        decode_scatter<false,false><<<H/256,256,0,stream>>>(down,order,scores,routed,early_error,invalid,
                                                            shared,scalar,result,nullptr);
}
void finish(const float* routed, float* shared, const float* scalar, float* result, bool native, int rows, cudaStream_t stream) {
    merge<<<rows*H/256,256,0,stream>>>(routed,shared,scalar,result,native);
}
} // namespace blackwell::qwen4::portable

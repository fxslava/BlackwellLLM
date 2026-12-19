// Standalone arithmetic model. Inputs are ordinary, already decoded host
// float arrays. No model-specific operators, checkpoint code or engine links.
#include <cuda_runtime.h>
#include <cmath>

namespace {
enum Operation { Dot, PairDot, Sigmoid, Silu, Exp, Rsqrt, Divide, Softplus, Fma, Sin, Cos, Power, Frequency, Sqrt };

// Each output has one private serial evaluator. Specify the rounding points
// explicitly: adjacent pairs share an accumulator only for packed-weight dots.
template<int group>
__global__ void products(const float* x, const float* w, float* out, int length, int rows, int width) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= length) return;
    const auto* a = x + (j / rows) * width;
    const auto* b = w + (j % rows) * width;
    float partial[32]{};
    for (int i = 0; i < width; ++i) {
        const int bucket = (i / group) % 32;
        partial[bucket] = __fmaf_rn(a[i], b[i], partial[bucket]);
    }
    for (int n = 16; n; n /= 2)
        for (int i = 0; i < n; ++i)
            partial[i] = __fadd_rn(partial[i], partial[i+n]);
    out[j] = partial[0];
}

__global__ void pointwise(int op, const float* a, const float* b, const float* c,
                          float* out, int length) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length) return;
    const float x = a[i];
    switch (op) {
        case Sigmoid:  out[i] = 1.f / (1.f + expf(-x)); break;
        case Silu:     out[i] = x / (1.f + expf(-x)); break;
        case Exp:      out[i] = expf(x); break;
        case Rsqrt:    out[i] = rsqrtf(x); break;
        case Divide:   out[i] = x / b[i]; break;
        case Softplus: out[i] = x > 20.f ? x : log1pf(expf(x)); break;
        case Fma:      out[i] = __fmaf_rn(x, b[i], c[i]); break;
        case Sin:
        case Cos: {
            float s, cosine;
            sincosf(x, &s, &cosine);
            out[i] = op == Sin ? s : cosine;
            break;
        }
        case Power:     out[i] = powf(x, b[i]); break;
        case Frequency: out[i] = __fdividef(1.f, powf(b[i], __fdividef(x, c[i]))); break;
        case Sqrt:      out[i] = sqrtf(x); break;
    }
}
} // namespace

// At most 64 MiB per array. A caller supplies three input addresses (unused
// arguments null) and a distinct output. Return null or a CUDA error string.
extern "C" __declspec(dllexport) const char* evaluate(int op, int m, int n, int k,
        const float* x, const float* y, const float* z, float* result) {
    if (op < Dot || op > Sqrt || m <= 0 || n <= 0 || k <= 0 || !x || !result)
        return "Invalid arithmetic operation";
    const bool dot = op == Dot || op == PairDot;
    const size_t count = size_t(m) * n;
    const size_t nx = dot ? size_t(m) * k : count;
    const size_t nz = op == Fma || op == Frequency ? count : 0;
    const size_t ny = dot ? size_t(n) * k : (op == Divide || op == Power || nz ? count : 0);
    constexpr size_t limit = 1u << 24;
    if (count > limit || nx > limit || ny > limit || (ny && !y) || (nz && !z))
        return "Invalid arithmetic extent";

    float* buffer = nullptr;
    auto err = cudaMalloc(&buffer, (nx+ny+nz+count)*sizeof(float));
    if (err != cudaSuccess) return cudaGetErrorString(err);
    auto* b = buffer + nx;
    auto* c = b + ny;
    auto* out = c + nz;
    err = cudaMemcpy(buffer, x, nx*sizeof(float), cudaMemcpyHostToDevice);
    if (!err && ny) err = cudaMemcpy(b, y, ny*sizeof(float), cudaMemcpyHostToDevice);
    if (!err && nz) err = cudaMemcpy(c, z, nz*sizeof(float), cudaMemcpyHostToDevice);
    if (!err) {
        const int length = int(count);
        const int blocks = (length + 127) / 128;
        if (op == Dot) products<1><<<blocks,128>>>(buffer,b,out,length,n,k);
        else if (op == PairDot) products<2><<<blocks,128>>>(buffer,b,out,length,n,k);
        else pointwise<<<blocks,128>>>(op,buffer,b,c,out,length);
        err = cudaGetLastError();
    }
    if (!err) err = cudaMemcpy(result, out, count*sizeof(float), cudaMemcpyDeviceToHost);
    auto released = cudaFree(buffer);
    if (!err) err = released;
    return err ? cudaGetErrorString(err) : nullptr;
}

// Standalone SM120 synthetic benchmark. Compile with the same options as the release kernels.
#include "kernels/ssm_kernels.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace blackwell::ssm;
#define GPU(x) do { const auto err = (x); if (err != cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n", #x, cudaGetErrorString(err)); std::exit(2); } } while(false)


__global__ void shared_columns(const float* __restrict__ q, const float* __restrict__ k,
                                const float* __restrict__ v, const float* __restrict__ dt,
                                const float* __restrict__ bias, const float* __restrict__ log_a,
                                const float* __restrict__ beta, float* __restrict__ state,
                                float* __restrict__ out, int rows) {
    const int h = blockIdx.x;
    const int d = blockIdx.y * 32 + threadIdx.x;
    state += h * 128 * 128 + d;
    __shared__ float sm[128][32];
    auto column = [&](int i) -> float& {
        return sm[i][threadIdx.x];
    };
    #pragma unroll
    for (int i = 0; i < 128; ++i) column(i) = state[i * 128];
    for (int row = 0; row < rows; ++row) {
        const int head = row * 32 + h;
        const int base = head * 128;
        const float a = __expf(softplus_stable(dt[head] + bias[h]) * (-__expf(log_a[h])));
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; ++i)
            dot = __fmaf_rn(__fmul_rn(a, column(i)), k[base + i], dot);
        const float corr = beta[head] * (v[base + d] - dot);
        float acc = 0.f;
        #pragma unroll
        for (int i = 0; i < 128; ++i) {
            column(i) = __fmaf_rn(a, column(i), __fmul_rn(corr, k[base + i]));
            acc = __fmaf_rn(q[base + i], column(i), acc);
        }
        out[base + d] = acc;
    }
    #pragma unroll
    for (int i = 0; i < 128; ++i) state[i * 128] = column(i);
}

int main() {
    constexpr int n = 4096, elements = n*128, rows = 132;
    std::mt19937 rng(31);
    auto alloc = [&](int count, float scale = 1.f, bool strength = false) {
        float* p;
        GPU(cudaMalloc(&p, count*sizeof(float)));
        std::vector<float> data(count);
        for (auto& f : data) f = strength ? std::uniform_real_distribution<float>(0.f,1.f)(rng)
                                          : std::normal_distribution<float>(0.f,scale)(rng);
        GPU(cudaMemcpy(p,data.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        return p;
    };
    auto q = alloc(n*rows,.015f), k = alloc(n*rows,.08f), v = alloc(n*rows);
    auto dt = alloc(32*rows,4.f), bias = alloc(32), log_a = alloc(32), beta = alloc(32*rows,1.f,true);
    auto initial = alloc(elements), state = alloc(elements), shadow = alloc(elements);
    auto out = alloc(n*rows), ref = alloc(n*rows);
    auto ld = alloc(32*64), scratch = alloc(32*64*128);
    auto run = [&](int mode, int first, int count) {
        int i = first*n, j = first*32;
        if (mode == 0) {
            for (int t = first; t < first + count; ++t)
                launch_selective_scan_update(q+t*n,k+t*n,v+t*n,nullptr,dt+t*32,bias,log_a,beta+t*32,
                                             state,ref+t*n,32,128,128,false);
        }
        else if (mode == 1) launch_q4_columns(
            q+i,k+i,v+i,dt+j,bias,log_a,beta+j,shadow,out+i,count);
        else if (mode == 2) shared_columns<<<dim3(32,4),32>>>(
            q+i,k+i,v+i,dt+j,bias,log_a,beta+j,shadow,out+i,count);
        else {
            launch_gated_delta_logdecay(dt+j,bias,log_a,ld,32,count,nullptr);
            launch_gated_delta_chunked_prefill(k+i,q+i,v+i,ld,beta+j,shadow,out+i,shadow,
                                                scratch,32,count,128,128,nullptr);
        }
        GPU(cudaGetLastError());
    };
    auto diff = [](float* a, float* b, int count) {
        std::vector<float> x(count), y(count);
        GPU(cudaMemcpy(x.data(),a,count*sizeof(float),cudaMemcpyDeviceToHost));
        GPU(cudaMemcpy(y.data(),b,count*sizeof(float),cudaMemcpyDeviceToHost));
        int errors = 0;
        for (int i=0;i<count;++i) errors += std::memcmp(&x[i],&y[i],sizeof(float)) != 0;
        return errors;
    };
    int errors = 0;
    for (int mode : {1,2,3}) {
        for (auto dst : {state,shadow}) GPU(cudaMemcpy(dst,initial,elements*4,cudaMemcpyDeviceToDevice));
        int first = 0;
        for (int count : {1,64,3,63,1}) {
            run(0, first, count);
            run(mode, first, count);
            int outputs = diff(out+n*first,ref+n*first,n*count), states = diff(state,shadow,elements);
            std::printf("mode %d first %d rows %d output_diff %d state_diff %d\n",mode,first,count,outputs,states);
            if (mode != 3) errors += outputs + states;
            first += count;
        }
    }
    cudaEvent_t a,b;
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
    for (int count : {2,8,32,64}) {
        std::vector<float> us[4];
        for (int i=0;i<20;++i) for (int j=0;j<4;++j) {
            const int mode = (i+j)%4;
            GPU(cudaEventRecord(a));
            for (int rep=0;rep<12;++rep) run(mode,0,count);
            GPU(cudaEventRecord(b));
            GPU(cudaEventSynchronize(b));
            float ms;
            GPU(cudaEventElapsedTime(&ms,a,b));
            if (i>=3) us[mode].push_back(ms*1000.f/12);
        }
        for (int j=0;j<4;++j) {
            std::sort(us[j].begin(),us[j].end());
            std::printf("rows %d mode %d p25/50/75_us %.3f %.3f %.3f\n",count,j,us[j][4],us[j][8],us[j][12]);
        }
    }
    GPU(cudaEventDestroy(a)); GPU(cudaEventDestroy(b));
    for (auto ptr : {q,k,v,dt,bias,log_a,beta,initial,state,shadow,out,ref,ld,scratch}) GPU(cudaFree(ptr));
    return errors != 0;
}

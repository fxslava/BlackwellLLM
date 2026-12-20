// Isolated BF16 inputs, no activation downcast. This benchmark alone links cuBLAS.
#include "kernels/bf16_linear.cu"
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK(x) do { if ((x) != 0) { std::fprintf(stderr,"%s failed\n", #x); std::exit(2); } } while(false)

int main() {
    cublasHandle_t handle;
    CHECK(cublasCreate(&handle));
    std::mt19937 rng(31);
    std::normal_distribution<float> dist;
    cudaEvent_t a,b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    int errors = 0;
    for (int m : {8192,4096,2048}) {
        const int k = m==2048 ? 4096 : 2048;
        constexpr int t = 64;
        __nv_bfloat16 *w,*xb,*yb;
        float *x,*y;
        CHECK(cudaMalloc(&w,m*k*2));
        CHECK(cudaMalloc(&x,t*k*4));
        CHECK(cudaMalloc(&xb,t*k*2));
        CHECK(cudaMalloc(&y,t*m*4));
        CHECK(cudaMalloc(&yb,t*m*2));
        std::vector<__nv_bfloat16> data(m*k), tmp(t*m);
        for (auto& f:data) f=dist(rng);
        CHECK(cudaMemcpy(w,data.data(),m*k*2,cudaMemcpyHostToDevice));
        std::vector<float> act(t*k),ref(t*m),out(t*m);
        for (int i=0;i<t*k;++i) act[i]=float(data[i]=dist(rng));
        CHECK(cudaMemcpy(x,act.data(),t*k*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(xb,data.data(),t*k*2,cudaMemcpyHostToDevice));
        auto run = [&](int mode) {
            const float alpha=1.f, beta=0.f;
            switch (mode) {
                case 0: native_panel<4,2><<<dim3(m/16,t/4),256>>>(w,x,y,m,k,t); break;
                case 1: native_panel<8,4><<<dim3(m/16,t/8),128>>>(w,x,y,m,k,t); break;
                case 2: native_panel<4,4><<<dim3(m/16,t/4),128>>>(w,x,y,m,k,t); break;
                case 3: launch_bf16_gemv_batched(w,x,y,m,k,t,nullptr,true); break;
                case 4: native_panel<4,8><<<dim3(m/32,t/4),128>>>(w,x,y,m,k,t); break;
                case 5: CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,m,t,k,&alpha,
                    w,CUDA_R_16BF,k,xb,CUDA_R_16BF,k,&beta,yb,CUDA_R_16BF,m,
                    CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP)); break;
            }
            CHECK(cudaGetLastError());
        };
        for (int mode=0;mode<6;++mode) {
            run(mode);
            if (mode==5) {
                CHECK(cudaMemcpy(tmp.data(),yb,t*m*2,cudaMemcpyDeviceToHost));
                std::copy(tmp.begin(),tmp.end(),out.begin());
            } else CHECK(cudaMemcpy(out.data(),y,t*m*4,cudaMemcpyDeviceToHost));
            if (mode==0) ref=out;
            int diff=0;
            float peak=0.f;
            for (int i=0;i<t*m;++i) {
                diff += std::memcmp(&ref[i],&out[i],sizeof(float))!=0;
                peak = std::max(peak,std::abs(ref[i]-out[i]));
            }
            if (mode!=5) errors += diff;
            std::printf("m %d mode %d diff %d max_abs %g\n",m,mode,diff,peak);
        }
        std::vector<float> us[6];
        for (int i=0;i<20;++i) for (int j=0;j<6;++j) {
            const int mode=(i+j)%6;
            CHECK(cudaEventRecord(a));
            for (int rep=0;rep<12;++rep) run(mode);
            CHECK(cudaEventRecord(b));
            CHECK(cudaEventSynchronize(b));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,a,b));
            if (i>=3) us[mode].push_back(ms*1000.f/12);
        }
        for (int j=0;j<6;++j) {
            std::sort(us[j].begin(),us[j].end());
            std::printf("m %d mode %d p25/50/75_us %.3f %.3f %.3f TFLOPs %.3f\n",m,j,
                us[j][4],us[j][8],us[j][12],2.*t*k*m/us[j][8]/1e6);
        }
        CHECK(cudaFree(w)); CHECK(cudaFree(x)); CHECK(cudaFree(xb));
        CHECK(cudaFree(y)); CHECK(cudaFree(yb));
    }
    CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
    CHECK(cublasDestroy(handle));
    return errors != 0;
}

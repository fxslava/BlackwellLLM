// Standalone synthetic projection experiment. Never link to the engine.
// Include the native implementation to time its private device kernel.
#include "../src/kernels/q4_gemm.cu"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include <stdexcept>

using namespace blackwell::qwen4;
using BF = __nv_bfloat16;

void check(cudaError_t s) {
    if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void check(cublasStatus_t s) {
    if(s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error");
}
template<typename T> T* device(size_t n) {
    T* p;
    check(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

// Ordered register reuse competitor for the native ModelOpt projection.
// One warp accumulates Rows x Cols outputs with the existing FMA and tree order.
// Fixture requires aligned x, K in {512,2048}, N divisible by 32.
template<int Rows,int Cols,int K>
__global__ void tile(E2m1Gemm op) {
    if (*op.invalid_scale.data) return;
    const int lane = threadIdx.x % 32;
    const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * Cols;
    const int first = blockIdx.y * Rows;
    float acc[Rows][Cols]{};
    #pragma unroll 2
    for (int j=lane; j<K/2; j+=32) {
        float2 w[Cols];
        #pragma unroll
        for (int c=0;c<Cols;++c) {
            __nv_fp4x2_e2m1 pair;
            pair.__x = op.weights.data[(col+c)*(K/2)+j];
            auto v = static_cast<float2>(pair);
            float scale = op.block_scales.data[(col+c)*(K/16)+j/8];
            w[c] = make_float2(v.x*scale,v.y*scale);
        }
        #pragma unroll
        for (int r=0;r<Rows;++r) {
            const float2 x = reinterpret_cast<const float2*>(op.x.data)[min(first+r,op.m-1)*(K/2)+j];
            #pragma unroll
            for (int c=0;c<Cols;++c) {
                acc[r][c] = fmaf(x.x,w[c].x,acc[r][c]);
                acc[r][c] = fmaf(x.y,w[c].y,acc[r][c]);
            }
        }
    }
    #pragma unroll
    for (int d=16; d; d/=2)
        #pragma unroll
        for (int r=0;r<Rows;++r)
            #pragma unroll
            for (int c=0;c<Cols;++c) acc[r][c]+=__shfl_down_sync(~0u,acc[r][c],d);
    #pragma unroll
    for (int r=0;r<Rows;++r)
        #pragma unroll
        for (int c=0;c<Cols;++c)
            if (!lane && first+r<op.m) {
                float alpha=__fmul_rn(op.input_scale,op.global_scale);
                op.y.data[(first+r)*op.n+col+c]=activation::bf16(__fmul_rn(acc[r][c],alpha));
            }
}

template<int R,int C>
void run(E2m1Gemm op) {
    const dim3 grid(op.n/(4*C),(op.m+R-1)/R);
    if(op.k==2048) tile<R,C,2048><<<grid,128>>>(op);
    else tile<R,C,512><<<grid,128>>>(op);
}

__global__ void decode(E2m1Gemm op, BF* W, BF* X) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<op.m*op.k) X[i]=BF(op.x.data[i]);
    if(i<op.n*op.k/2){
        __nv_fp4x2_e2m1 pair;
        pair.__x=op.weights.data[i];
        float2 w=static_cast<float2>(pair);
        float s=op.block_scales.data[i/8];
        W[2*i]=BF(w.x*s);
        W[2*i+1]=BF(w.y*s);
    }
}
__global__ void finish(E2m1Gemm op) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<op.m*op.n)
        op.y.data[i]=activation::bf16(op.y.data[i]);
}

// cuBLASLt scale layout groups 128 rows and four neighboring scales.
// Test the arithmetic ceiling with both operands already packed.
struct BlockScaled {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t a{},b{},c{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t choice{};
    static constexpr size_t capacity=32u<<20;
    uint8_t* workspace=device<uint8_t>(capacity);
    int available=0;

    BlockScaled(int m,int n,int k,uint8_t* sw,uint8_t* sx){
        check(cublasLtCreate(&handle));
        check(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t trans=CUBLAS_OP_T;
        auto mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&sw,sizeof(sw)));
        check(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&sx,sizeof(sx)));
        check(cublasLtMatrixLayoutCreate(&a,CUDA_R_4F_E2M1,k,n,k));
        check(cublasLtMatrixLayoutCreate(&b,CUDA_R_4F_E2M1,k,m,k));
        check(cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,n,m,n));
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &capacity,sizeof(capacity)));
        check(cublasLtMatmulAlgoGetHeuristic(handle,desc,a,b,c,c,pref,1,&choice,&available));
    }
    void operator()(uint8_t* weights,uint8_t* input,BF* out,float alpha){
        float beta=0;
        check(cublasLtMatmul(handle,desc,&alpha,weights,a,input,b,&beta,out,c,out,c,
                             &choice.algo,workspace,capacity,nullptr));
    }
    ~BlockScaled(){
        cublasLtMatmulPreferenceDestroy(pref);
        for(auto matrix:{a,b,c}) cublasLtMatrixLayoutDestroy(matrix);
        cublasLtMatmulDescDestroy(desc);
        cublasLtDestroy(handle);
        cudaFree(workspace);
    }
};

__global__ void expand(E2m1Gemm op,BF* result){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<op.m*op.n) op.y.data[i]=float(result[i]);
}

void upload_scales(uint8_t* dst,std::vector<float> const& src,int k){
    const int stride=k/16;
    std::vector<uint8_t> bytes(src.size());
    for(int i=0;i<src.size();++i){
        int r=i/stride, c=i%stride;
        bytes[(r/128)*128*stride+(c/4)*512+(r%32)*16+((r/32)%4)*4+c%4]=__nv_fp8_e4m3(src[i]).__x;
    }
    check(cudaMemcpy(dst,bytes.data(),bytes.size(),cudaMemcpyHostToDevice));
}

int main(int argc,char** argv){
    const bool profile=argc>1;
    constexpr int size=2048*512;
    auto w=device<uint8_t>(size/2);
    auto s=device<float>(size/16);
    auto x=device<float>(size);
    auto y=device<float>(size);
    auto invalid=device<int>(1);
    check(cudaMemset(invalid,0,4));
    auto W=device<BF>(size);
    auto X=device<BF>(size);
    std::mt19937 rng(193);
    std::vector<uint8_t> weights(size/2);
    std::vector<float> scales(size/16),input(size);
    for(auto& c:weights) c=uint8_t(rng());
    // E2M1 * positive E4M3FN local scale. No additional quantization.
    auto scale=[&](){
        __nv_fp8_e4m3 v;
        v.__x=1+rng()%126;
        return float(v);
    };
    for(auto& a:scales) a=scale();
    auto packed=device<uint8_t>(size/2);
    auto sw=device<uint8_t>(size/16);
    auto sx=device<uint8_t>(size/16);
    auto result=device<BF>(size);
    std::vector<float> local(size/16);
    std::vector<uint8_t> bytes(size/2);
    float factor=1;
    for(int i=0;i<size;++i){
        if(i%16==0) factor=local[i/16]=scale();
        __nv_fp4_e2m1 v;
        v.__x=rng()%16;
        input[i]=float(v)*factor;
        bytes[i/2]|=v.__x<<(4*(i%2));
    }
    check(cudaMemcpy(packed,bytes.data(),size/2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(w,weights.data(),size/2,cudaMemcpyHostToDevice));
    check(cudaMemcpy(s,scales.data(),size/4,cudaMemcpyHostToDevice));
    check(cudaMemcpy(x,input.data(),size*4,cudaMemcpyHostToDevice));
    cublasHandle_t h;
    check(cublasCreate(&h));
    cudaEvent_t a,b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    int failures=0;
    for(int m:{37,4,9,16,32,64,127,256}) for(int k:{2048,512}) {
        if(profile && (m!=37 || k!=2048)) continue;
        int n=size/k;
        size_t count=m*n;
        E2m1Gemm op{m,n,k,.0013f,.0027f,{x,m*k*4ull},{w,size/2},{s,size/4},{y,count*4},{invalid,4}};
        gemm_native<<<(count+7)/8,256>>>(op);
        std::vector<float> gold(count),out(count);
        check(cudaMemcpy(gold.data(),y,count*4,cudaMemcpyDeviceToHost));
        auto bench=[&](const char* name,auto kernel,bool exact=true){
            check(cudaMemset(y,255,count*4));
            kernel();
            check(cudaMemcpy(out.data(),y,count*4,cudaMemcpyDeviceToHost));
            int changes=0;
            double err=0,norm=0;
            for(int i=0;i<count;++i){
                if(memcmp(&out[i],&gold[i],4)) ++changes;
                double d=double(out[i])-gold[i];
                err+=d*d;
                norm+=double(gold[i])*gold[i];
            }
            if((exact && changes) || !std::isfinite(err)) ++failures;
            if(profile) return;
            std::vector<float> us;
            for(int j=0;j<7;++j) {
                check(cudaEventRecord(a));
                for(int rep=0;rep<24;++rep) kernel();
                check(cudaEventRecord(b));
                check(cudaEventSynchronize(b));
                float ms;
                check(cudaEventElapsedTime(&ms,a,b));
                us.push_back(ms*1000/24);
            }
            std::sort(us.begin(),us.end());
            printf("%d %d %s %.3f %d %.8g %.2f\n",m,k,name,us[3],changes,sqrt(err/norm),2.*m*size/us[3]/1e6);
        };
        bench("baseline",[&]{
            if(m>8) gemm_native4<<<dim3(n/8,(m+3)/4),256>>>(op);
            else gemm_native<<<(count+7)/8,256>>>(op);
        });
        bench("4x1",[&]{run<4,1>(op);});
        bench("8x1",[&]{run<8,1>(op);});
        bench("4x2",[&]{run<4,2>(op);});
        bench("4x4",[&]{run<4,4>(op);});
        bench("8x2",[&]{run<8,2>(op);});
        bench("8x4",[&]{run<8,4>(op);});
        float alpha=op.input_scale*op.global_scale,beta=0;
        auto mma=[&]{
            check(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,W,CUDA_R_16BF,k,
                X,CUDA_R_16BF,k,&beta,y,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            finish<<<(count+255)/256,256>>>(op);
        };
        bench("bf16_all",[&]{decode<<<size/512,256>>>(op,W,X);mma();},false);
        bench("bf16_hot",mma,false);
        upload_scales(sw,scales,k);
        upload_scales(sx,local,k);
        BlockScaled fp4(m,n,k,sw,sx);
        if(fp4.available){
            bench("fp4_hot",[&]{
                fp4(w,packed,result,alpha);
                expand<<<(count+255)/256,256>>>(op,result);
            },false);
        } else printf("%d %d fp4_unavailable\n",m,k);
    }
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    check(cublasDestroy(h));
    for(void* ptr:std::vector<void*>{w,s,x,y,invalid,W,X,packed,sw,sx,result}) check(cudaFree(ptr));
    check(cudaDeviceReset());
    return failures!=0;
}

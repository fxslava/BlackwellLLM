// Included in q4_gemm.cu to share ModelOpt rounding and scale handling.
namespace {
constexpr int H = BankGroup::hidden, I = BankGroup::inner;
constexpr int scales_per = BankGroup::scale_count;
constexpr int tile_rows = 8;

__global__ void bank_scales(BankGroup g) {
    const int e = blockIdx.y, i = blockIdx.x*256 + threadIdx.x;
    __nv_fp8_e4m3 v;
    v.__x = g.experts[e].record[3*H*I/2+i];
    // Downstream kernels always write every row, even on invalid input.
    // The layer join discards all provisional results on any failure.
    if (!v.__x || v.__x >= 127) {
        atomicExch(g.invalid,1);
        v.__x = 0;
    }
    g.scales[e*scales_per+i] = float(v);
}

template<bool Down>
__global__ void bank_quantize(BankGroup g, int rows) {
    constexpr int K = Down ? I : H;
    const int row = blockIdx.y, plane = blockIdx.z;
    int e = 0;
    while (row >= g.experts[e].end) ++e;
    const float global = g.experts[e].factors[Down ? 0 : 2+2*plane];
    const int j = (blockIdx.x*256+threadIdx.x)*2;
    float x,y;
    if constexpr (Down) {
        const int offset = row*I+j;
        x = activation::native_swiglu(g.gate_up[offset],g.gate_up[rows*I+offset]);
        y = activation::native_swiglu(g.gate_up[offset+1],g.gate_up[rows*I+offset+1]);
    } else {
        const int offset = (g.ranks[row]/8)*H+j;
        x = g.input[offset];
        y = g.input[offset+1];
    }
    unsigned peak = max(__float_as_uint(x)&0x7fffffffu,__float_as_uint(y)&0x7fffffffu);
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    for (int d=4; d; d/=2) peak = max(peak,__shfl_xor_sync(mask,peak,d,8));
    float2 result{};
    if (peak >= 0x7f800000u) {
        if (j%16==0) atomicExch(g.invalid,1);
    } else {
        const __nv_fp8_e4m3 local(local_scale(__uint_as_float(peak),global));
        const float inv = __frcp_rn(float(local)*global);
        const __nv_fp4x2_e2m1 codes(make_float2(product(x,inv),product(y,inv)));
        const auto v = static_cast<float2>(codes);
        result = make_float2(product(v.x,float(local)),product(v.y,float(local)));
    }
    reinterpret_cast<float2*>(g.restored)[((plane*rows+row)*K+j)/2] = result;
}

// y enumerates real expert tiles, with padding only at each expert tail.
// A warp shares each pair of input values across two columns. The reduction
// order and BF16 boundary match gemm_native4, including sub-eight tails.
template<bool Down>
__global__ void bank_project(BankGroup g, int rows) {
    constexpr int K = Down ? I : H, N = Down ? H : I;
    const int lane = threadIdx.x%32, col = 2*(blockIdx.x*4+threadIdx.x/32);
    int tile = blockIdx.y, e = 0, begin = 0;
    while (true) {
        const int count = (g.experts[e].end-begin+tile_rows-1)/tile_rows;
        if (tile<count) break;
        tile -= count;
        begin = g.experts[e++].end;
    }
    const int first = begin + tile*tile_rows, end = g.experts[e].end;
    const int plane = blockIdx.z, p = Down ? 0 : 1+plane;
    const auto* weights = g.experts[e].record + p*(H*I/2);
    const auto* scales = g.scales + e*scales_per + p*(H*I/16);
    const auto* in = reinterpret_cast<const float2*>(g.restored) + plane*rows*(K/2);
    float acc[tile_rows][2]{};
    #pragma unroll 2
    for (int j=lane; j<K/2; j+=32) {
        float2 w[2];
        #pragma unroll
        for (int c=0;c<2;++c) {
            __nv_fp4x2_e2m1 pair;
            pair.__x = weights[(col+c)*(K/2)+j];
            auto v = static_cast<float2>(pair);
            float scale = scales[(col+c)*(K/16)+j/8];
            w[c] = make_float2(v.x*scale,v.y*scale);
        }
        #pragma unroll
        for (int r=0;r<tile_rows;++r) {
            const float2 x = in[min(first+r,end-1)*(K/2)+j];
            #pragma unroll
            for (int c=0;c<2;++c) {
                acc[r][c] = fmaf(x.x,w[c].x,acc[r][c]);
                acc[r][c] = fmaf(x.y,w[c].y,acc[r][c]);
            }
        }
    }
    #pragma unroll
    for (int d=16;d;d/=2)
        #pragma unroll
        for (int r=0;r<tile_rows;++r)
            #pragma unroll
            for (int c=0;c<2;++c) acc[r][c]+=__shfl_down_sync(~0u,acc[r][c],d);
    auto* out = Down ? g.down : g.gate_up + plane*rows*N;
    const float alpha = __fmul_rn(g.experts[e].factors[2*p],g.experts[e].factors[2*p+1]);
    if (!lane)
        for (int r=0;r<tile_rows && first+r<end;++r)
            for (int c=0;c<2;++c)
                out[(first+r)*N+col+c] = activation::bf16(__fmul_rn(acc[r][c],alpha));
}
} // namespace

cudaError_t launch_bank_group(BankGroup g, cudaStream_t stream) noexcept {
    if (g.count<1 || g.count>BankGroup::capacity || !g.ranks || !g.input || !g.restored ||
        uintptr_t(g.restored)%alignof(float2) || !g.scales || !g.gate_up || !g.down || !g.invalid)
        return cudaErrorInvalidValue;
    int rows = 0, tiles = 0;
    for (int i=0;i<g.count;++i) {
        const auto& e = g.experts[i];
        if (!e.record || e.end<=rows || e.end>1024) return cudaErrorInvalidValue;
        tiles += (e.end-rows+tile_rows-1)/tile_rows;
        rows = e.end;
        for (int p=0;p<6;p+=2) {
            const float a = e.factors[p], b = e.factors[p+1];
            if (a<512*FLT_MIN || !std::isfinite((a*448.f)*6.f) || !(a*b>0) || !std::isfinite(a*b))
                return cudaErrorInvalidValue;
        }
    }
    bank_scales<<<dim3(scales_per/256,g.count),256,0,stream>>>(g);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<false><<<dim3(H/512,rows,2),256,0,stream>>>(g,rows);
    if (auto err=cudaGetLastError()) return err;
    bank_project<false><<<dim3(I/8,tiles,2),128,0,stream>>>(g,rows);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<true><<<dim3(I/512,rows),256,0,stream>>>(g,rows);
    if (auto err=cudaGetLastError()) return err;
    bank_project<true><<<dim3(H/8,tiles),128,0,stream>>>(g,rows);
    return cudaGetLastError();
}

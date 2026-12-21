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

template<bool Down, bool Decode = false>
__global__ void bank_quantize(BankGroup g, int rows) {
    constexpr int K = Down ? I : H;
    const int row = blockIdx.y, plane = blockIdx.z;
    int e = row;
    if constexpr (!Decode) {
        e = 0;
        while (row >= g.experts[e].end) ++e;
    }
    const float global = g.experts[e].factors[Down ? 0 : 2+2*plane];
    const int j = (blockIdx.x*256+threadIdx.x)*2;
    float x,y;
    if constexpr (Down) {
        const int offset = row*I+j;
        x = activation::native_swiglu(g.gate_up[offset],g.gate_up[rows*I+offset]);
        y = activation::native_swiglu(g.gate_up[offset+1],g.gate_up[rows*I+offset+1]);
    } else {
        const int offset = Decode ? j : (g.ranks[row]/8)*H+j;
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
template<bool Down, bool Decode = false, bool Split = false>
__global__ void bank_project(BankGroup g, int rows) {
    constexpr int K = Down ? I : H, N = Down ? H : I;
    const int lane = threadIdx.x%32, col = 2*(blockIdx.x*4+threadIdx.x/32);
    // A decode tile contains one real row for one expert. No padded
    // accumulators or ragged tile search are needed in that specialization.
    constexpr int height = Decode ? 1 : tile_rows;
    int e = blockIdx.y, first = e, end = e+1;
    if constexpr (!Decode) {
        int tile = blockIdx.y, begin = 0;
        e = 0;
        while (true) {
            const int count = (g.experts[e].end-begin+tile_rows-1)/tile_rows;
            if (tile<count) break;
            tile -= count;
            begin = g.experts[e++].end;
        }
        first = begin + tile*tile_rows;
        end = g.experts[e].end;
    }
    const int plane = blockIdx.z, p = Down ? 0 : 1+plane;
    const auto* weights = g.experts[e].record + p*(H*I/2);
    const auto* scales = g.scales + e*scales_per + p*(H*I/16);
    const auto* in = reinterpret_cast<const float2*>(g.restored) + plane*rows*(K/2);
    float acc[height][2]{};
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
        for (int r=0;r<height;++r) {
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
        for (int r=0;r<height;++r)
            #pragma unroll
            for (int c=0;c<2;++c) acc[r][c]+=__shfl_down_sync(~0u,acc[r][c],d);
    auto* out = Down ? g.down : g.gate_up + plane*rows*N;
    const float alpha = __fmul_rn(g.experts[e].factors[2*p],g.experts[e].factors[2*p+1]);
    if (!lane)
        for (int r=0;r<height && first+r<end;++r) {
            static_assert(!Split || (Decode && Down));
            // The compact phase reuses quantization and gate/up scratch.
            // Preserve each down row across phases in canonical expert order.
            const int dst = Split ? g.experts[e].end-1 : first+r;
            for (int c=0;c<2;++c)
                out[dst*N+col+c] = activation::bf16(__fmul_rn(acc[r][c],alpha));
        }
}

struct DecodeRanks { int rank[BankGroup::capacity]; };

__global__ void decode_scatter(const float* down, DecodeRanks order, const float* scores, float* routed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    // Match the eight ordered scatter_bf16 calls, including both independent
    // BF16 boundaries per expert. The provisional accumulator lives in a register.
    #pragma unroll
    for (int j=0; j<BankGroup::capacity; ++j)
        sum = activation::bf16(sum + activation::bf16(down[j*H+i] * scores[order.rank[j]]));
    routed[i] = sum;
}

bool valid_factors(const BankGroup::Entry& e) {
    for (int p=0;p<6;p+=2) {
        const float a = e.factors[p], b = e.factors[p+1];
        if (a<512*FLT_MIN || !std::isfinite((a*448.f)*6.f) || !(a*b>0) || !std::isfinite(a*b))
            return false;
    }
    return true;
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
        if (!valid_factors(e)) return cudaErrorInvalidValue;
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

namespace {
// The explicit graph has the same six kernels, grid sizes and sequence as
// direct execution. Construction uses inert arguments, never launched.
// CUDA copies kernel arguments by value at each Add or SetParams call.
cudaError_t decode_nodes(cudaGraph_t graph, cudaGraphExec_t exec, cudaGraphNode_t* nodes,
                         BankGroup& g, DecodeRanks& order, const float* scores, float* routed) {
    int n = BankGroup::capacity;
    const float* down = g.down;
    void* scales[] = {&g};
    void* bank[] = {&g,&n};
    void* scatter[] = {&down,&order,&scores,&routed};
    auto bind = [&](int i, void* kernel, dim3 grid, unsigned threads, void** args) {
        cudaKernelNodeParams p{};
        p.func = kernel;
        p.gridDim = grid;
        p.blockDim = dim3(threads);
        p.kernelParams = args;
        if (exec) return cudaGraphExecKernelNodeSetParams(exec,nodes[i],&p);
        return cudaGraphAddKernelNode(nodes+i,graph,i ? nodes+i-1 : nullptr,i ? 1 : 0,&p);
    };
    if (auto err=bind(0,reinterpret_cast<void*>(bank_scales),
                      dim3(scales_per/256,n),256,scales)) return err;
    if (auto err=bind(1,reinterpret_cast<void*>(bank_quantize<false,true>),
                      dim3(H/512,n,2),256,bank)) return err;
    if (auto err=bind(2,reinterpret_cast<void*>(bank_project<false,true>),
                      dim3(I/8,n,2),128,bank)) return err;
    if (auto err=bind(3,reinterpret_cast<void*>(bank_quantize<true,true>),
                      dim3(I/512,n),256,bank)) return err;
    if (auto err=bind(4,reinterpret_cast<void*>(bank_project<true,true>),
                      dim3(H/8,n),128,bank)) return err;
    return bind(5,reinterpret_cast<void*>(decode_scatter),dim3(H/256),256,scatter);
}
} // namespace

DecodeGraph::~DecodeGraph() {
    if (exec_) cudaGraphExecDestroy(exec_);
    if (graph_) cudaGraphDestroy(graph_);
}

cudaError_t DecodeGraph::initialize(cudaStream_t stream) noexcept {
    if (graph_ || !stream) return cudaErrorInvalidValue;
    if (auto err=cudaGraphCreate(&graph_,0)) return err;
    BankGroup placeholder{};
    DecodeRanks ranks{};
    if (auto err=decode_nodes(graph_,nullptr,nodes_,placeholder,ranks,nullptr,nullptr)) return err;
    if (auto err=cudaGraphInstantiate(&exec_,graph_,0)) return err;
    if (auto err=cudaGraphUpload(exec_,stream)) return err;
    if (auto err=cudaStreamSynchronize(stream)) return err;
    ready_ = true;
    return cudaSuccess;
}

cudaError_t launch_decode_group(BankGroup g, const int* host_ranks, const float* device_scores,
                                float* routed, cudaStream_t stream, DecodeGraph* graph) noexcept {
    constexpr int n = BankGroup::capacity;
    static_assert(n == 8);
    if (g.count != n || !host_ranks || !device_scores || !routed || !g.input || !g.restored ||
        uintptr_t(g.restored)%alignof(float2) || !g.scales || !g.gate_up || !g.down || !g.invalid)
        return cudaErrorInvalidValue;
    DecodeRanks order{};
    unsigned seen = 0;
    for (int i=0;i<n;++i) {
        const auto& e = g.experts[i];
        const int rank = host_ranks[i];
        if (!e.record || e.end != i+1 || !valid_factors(e) ||
            unsigned(rank) >= unsigned(n) || (seen & (1u<<rank))) return cudaErrorInvalidValue;
        seen |= 1u<<rank;
        order.rank[i] = rank;
    }
    if (graph) {
        if (!graph->ready_ || !stream) return cudaErrorInvalidValue;
        // A failed patch cannot enqueue a partially updated graph. A retry
        // rewrites all six nodes before launching on the fenced stream.
        if (auto err=decode_nodes(graph->graph_,graph->exec_,graph->nodes_,g,order,device_scores,routed))
            return err;
        return cudaGraphLaunch(graph->exec_,stream);
    }
    bank_scales<<<dim3(scales_per/256,n),256,0,stream>>>(g);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<false,true><<<dim3(H/512,n,2),256,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_project<false,true><<<dim3(I/8,n,2),128,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<true,true><<<dim3(I/512,n),256,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_project<true,true><<<dim3(H/8,n),128,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    decode_scatter<<<H/256,256,0,stream>>>(g.down,order,device_scores,routed);
    return cudaGetLastError();
}

cudaError_t launch_decode_subset(BankGroup g, unsigned mask, cudaStream_t stream) noexcept {
    constexpr int capacity = BankGroup::capacity;
    static_assert(capacity == 8);
    if (!mask || mask >= (1u<<capacity)-1 || g.count != capacity || !g.input || !g.restored ||
        uintptr_t(g.restored)%alignof(float2) || !g.scales || !g.gate_up || !g.down || !g.invalid)
        return cudaErrorInvalidValue;
    int n = 0;
    for (int i=0;i<capacity;++i) {
        if (!(mask & (1u<<i))) continue;
        const auto& e = g.experts[i];
        if (!e.record || e.end != i+1 || !valid_factors(e)) return cudaErrorInvalidValue;
        g.experts[n++] = e;
    }
    g.count = n;
    bank_scales<<<dim3(scales_per/256,n),256,0,stream>>>(g);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<false,true><<<dim3(H/512,n,2),256,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_project<false,true><<<dim3(I/8,n,2),128,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_quantize<true,true><<<dim3(I/512,n),256,0,stream>>>(g,n);
    if (auto err=cudaGetLastError()) return err;
    bank_project<true,true,true><<<dim3(H/8,n),128,0,stream>>>(g,n);
    return cudaGetLastError();
}

cudaError_t launch_decode_scatter(const float* down, const int* host_ranks, const float* device_scores,
                                  float* routed, cudaStream_t stream) noexcept {
    constexpr int n = BankGroup::capacity;
    if (!down || !host_ranks || !device_scores || !routed) return cudaErrorInvalidValue;
    DecodeRanks order{};
    unsigned seen = 0;
    for (int i=0;i<n;++i) {
        const int rank = host_ranks[i];
        if (unsigned(rank)>=unsigned(n) || (seen & (1u<<rank))) return cudaErrorInvalidValue;
        seen |= 1u<<rank;
        order.rank[i] = rank;
    }
    decode_scatter<<<H/256,256,0,stream>>>(down,order,device_scores,routed);
    return cudaGetLastError();
}

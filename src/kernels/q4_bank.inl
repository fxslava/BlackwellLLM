// Included in q4_gemm.cu to share ModelOpt rounding and scale handling.
namespace {
constexpr int H = BankGroup::hidden, I = BankGroup::inner;
constexpr int scales_per = BankGroup::scale_count;
constexpr int tile_rows = 8;

__device__ __forceinline__ void expand_scales(const BankGroup& g) {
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

__global__ void bank_scales(BankGroup g) {
    expand_scales(g);
}

template<bool Down, bool Decode>
__device__ __forceinline__ void quantize_rows(const BankGroup& g, int rows) {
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

template<bool Down, bool Decode = false>
__global__ void bank_quantize(BankGroup g, int rows) {
    quantize_rows<Down,Decode>(g,rows);
}

// y enumerates real expert tiles, with padding only at each expert tail.
// A warp shares each pair of input values across two columns. The reduction
// order and BF16 boundary match gemm_native4, including sub-eight tails.
template<bool Down, bool Decode, bool Split, bool Inline = false>
__device__ __forceinline__ void project_rows(const BankGroup& g, int rows) {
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
            const int index = (col+c)*(K/16)+j/8;
            float scale;
            if constexpr (Inline) {
                static_assert(Decode);
                // Each octet uses one scale. Preserve expand_scales' sticky
                // failure and provisional zero, including the last octet.
                __nv_fp8_e4m3 code;
                code.__x = g.experts[e].record[3*H*I/2+p*(H*I/16)+index];
                if (!code.__x || code.__x >= 127) {
                    if (lane%8 == 0) atomicExch(g.invalid,1);
                    code.__x = 0;
                }
                scale = float(code);
            } else scale = scales[index];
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

template<bool Down, bool Decode = false, bool Split = false>
__global__ void bank_project(BankGroup g, int rows) {
    project_rows<Down,Decode,Split>(g,rows);
}

struct DecodeRanks { int rank[BankGroup::capacity]; };

__device__ __forceinline__ void scatter_rows(const float* down, const DecodeRanks& order,
                                            const float* scores, float* routed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    // Match the eight ordered scatter_bf16 calls, including both independent
    // BF16 boundaries per expert. The provisional accumulator lives in a register.
    #pragma unroll
    for (int j=0; j<BankGroup::capacity; ++j)
        sum = activation::bf16(sum + activation::bf16(down[j*H+i] * scores[order.rank[j]]));
    routed[i] = sum;
}

__global__ void decode_scatter(const float* down, DecodeRanks order, const float* scores, float* routed) {
    scatter_rows(down,order,scores,routed);
}

// Single CTA. A new token reseeds the optional device directory from
// all projected tags. Subsequent layers apply only the preceding eight
// reservations. Distinct slots and all-hit reservation exclude conflicts.
template<bool Deliver>
__global__ void residency_lookup(ResidencyView v, const __grid_constant__ BankGroup g,
                                 const int* ids, int layer) {
    const int lane = threadIdx.x;
    if (v.directory) {
        if (!layer) {
            for (int i=lane; i<40*256; i+=blockDim.x) v.directory[i] = v.projected[i];
        } else if (lane<8) {
            const int* delta = v.projected+3*lane;
            if (delta[0]>=0 && delta[0]!=delta[1]) v.directory[delta[0]] = -1;
            v.directory[delta[1]] = delta[2];
        }
        __syncthreads();
    }
    if (lane>=8) return;
    const int id = ids[lane];
    int row = 0;
    for (int j=0; j<8; ++j) row += ids[j]<id || (ids[j]==id && j<lane);
    const int* table = v.directory ? v.directory+256*layer : v.projected;
    const int slot = unsigned(id)<256 ? table[id] : -1;
    const bool hit = unsigned(slot)<unsigned(v.capacity);
    const unsigned mask = __ballot_sync(255,hit);
    // Convert rank order to ascending ID order for the ordered scatter.
    const unsigned sorted = __reduce_or_sync(255,hit ? 1u<<row : 0u);
    const unsigned prior = __popc(sorted & ((1u<<row)-1));
    constexpr size_t stride=1769504;
    const int misses=8-__popc(mask);
    bool mapped=false;
    const uint8_t* src=nullptr;
    if constexpr (Deliver) {
        const auto path=delivery_path(v.delivery,misses);
        mapped=path==Delivery::direct;
        if (!lane) v.stage->count=path==Delivery::sm ? misses : 0;
        // Invalid IDs are rejected at the existing host validation fence.
        // Never allow them to escape the mapped layer, even speculatively.
        if (!hit) {
            src=v.mapped_layer+size_t(unsigned(id)<256 ? id : 0)*stride;
            if (path==Delivery::sm) {
                const auto i=row-prior;
                const int target=v.projected[256+i];
                v.stage->src[i]=src;
                v.stage->dst[i]=const_cast<uint8_t*>(v.base)+size_t(target)*stride;
            }
        }
    }
    if (v.order) v.order[row] = lane;
    v.packet->slots[row] = hit ? slot : -1;
    if (!hit) v.packet->missing[row-prior] = row;
    if (!lane) {
        v.packet->hits = sorted;
        v.packet->count = 8-__popc(mask);
        *g.invalid = 0;
        auto& dst = *v.group;
        dst.count = mapped ? 8 : __popc(sorted);
        dst.invalid = g.invalid;
        dst.input = g.input;
        dst.down = g.down;
        dst.restored = g.restored;
        dst.gate_up = g.gate_up;
        dst.scales = g.scales;
    }
    if (hit || mapped) {
        auto& entry = v.group->experts[mapped ? row : prior];
        entry.end = row+1;
        entry.record = hit ? v.base + size_t(slot)*stride : src;
        const auto* factors = reinterpret_cast<const float*>(entry.record+3*H*I/2+scales_per);
        for (int j=0; j<6; ++j) entry.factors[j] = factors[j];
    }
}

// Independent adaptation of Magnitude's routed_stage_host.cu strategy.
// One row per selected record. The compact table is produced by GPU lookup.
// Keep multiple aligned transactions in flight before retiring to VRAM.
template<int Depth, bool Streaming, bool Measure=false>
__global__ void sm_stage_host(const DeliveryStage* stage, unsigned long long* stamp) {
    constexpr int n=1769504/sizeof(uint4);
    if (blockIdx.y>=stage->count) return;
    const auto* src=reinterpret_cast<const uint4*>(stage->src[blockIdx.y]);
    auto* dst=reinterpret_cast<uint4*>(stage->dst[blockIdx.y]);
    const int stride=gridDim.x*blockDim.x;
    if constexpr (Measure) {
        if (!blockIdx.x && !blockIdx.y && !threadIdx.x) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
            *stamp=now;
        }
    }
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=Depth*stride) {
        uint4 row[Depth];
        #pragma unroll
        for (int j=0;j<Depth;++j) {
            const int k=i+j*stride;
            if (k<n) row[j]=Streaming ? __ldcs(src+k) : src[k];
        }
        #pragma unroll
        for (int j=0;j<Depth;++j) {
            const int k=i+j*stride;
            if (k<n) dst[k]=row[j];
        }
    }
}

// Reuse the production bank arithmetic, with explicit symbols for profiling.
// For adaptive launches these may also cover an all-VRAM resident phase.
__global__ void mapped_expert_scales(const BankGroup* g) {
    if (blockIdx.y<g->count) expand_scales(*g);
}
template<bool Down>
__global__ void mapped_expert_project(const BankGroup* g) {
    if (blockIdx.y<g->count) project_rows<Down,true,Down>(*g,g->count);
}

__global__ void early_scales(const BankGroup* g) {
    if (blockIdx.y<g->count) expand_scales(*g);
}
template<bool Down>
__global__ void early_quantize(const BankGroup* g) {
    if (blockIdx.y<g->count) quantize_rows<Down,true>(*g,g->count);
}
template<bool Down>
__global__ void early_project(const BankGroup* g) {
    if (blockIdx.y<g->count) project_rows<Down,true,Down>(*g,g->count);
}

namespace bound {
struct Binding {
    BankGroup group;
    DecodeRanks order;
    const float* scores;
    float* routed;
};
static_assert(sizeof(Binding) <= NativeExpertGraphs::device_bytes);

// The first physical kernel already needs this phase's fresh slot pointers.
// Publish its by-value arguments once for every subsequent node, avoiding
// another submission, pinned row or copy-engine dependency. Stream FIFO
// orders this publication, all readers and the next phase's overwrite.
template<bool Inline>
__global__ void bank_scales(const __grid_constant__ Binding binding, Binding* dst, const int* early_error) {
    if (!blockIdx.x && !blockIdx.y && !threadIdx.x && early_error && *early_error)
        atomicExch(binding.group.invalid,1);
    if constexpr (!Inline) expand_scales(binding.group);
    if (!blockIdx.x && !blockIdx.y) {
        const auto* src = reinterpret_cast<const unsigned char*>(&binding);
        auto* out = reinterpret_cast<unsigned char*>(dst);
        for (unsigned i=threadIdx.x; i<sizeof(Binding); i+=blockDim.x)
            out[i] = src[i];
    }
}

template<bool Down>
__global__ void bank_quantize(const Binding* b, int rows) {
    quantize_rows<Down,true>(b->group,rows);
}

template<bool Down, bool Inline>
__global__ void bank_project(const Binding* b, int rows) {
    project_rows<Down,true,Down,Inline>(b->group,rows);
}

__global__ void decode_scatter(const float* down, DecodeRanks order, const float* scores,
                               float* routed, const int* error, int* invalid) {
    if (!blockIdx.x && !threadIdx.x && *error) atomicExch(invalid,1);
    scatter_rows(down,order,scores,routed);
}

__global__ void decode_scatter(const Binding* b) {
    scatter_rows(b->group.down,b->order,b->scores,b->routed);
}
} // namespace bound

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

cudaError_t lookup_residency(ResidencyView view, BankGroup group, const int* ids,
                             int layer, cudaStream_t stream) noexcept {
    if (view.delivery!=Delivery::dma) {
        if (!view.mapped_layer || !view.stage || view.directory) return cudaErrorInvalidValue;
        residency_lookup<true><<<1,256,0,stream>>>(view,group,ids,layer);
    } else residency_lookup<false><<<1,256,0,stream>>>(view,group,ids,layer);
    return cudaGetLastError();
}
cudaError_t run_delivery(ResidencyView view, cudaStream_t stream) noexcept {
    const auto* g=view.group;
    if (view.delivery==Delivery::sm || view.delivery==Delivery::adaptive)
        sm_stage_host<4,false><<<dim3(64,8),256,0,stream>>>(view.stage,nullptr);
    if (view.delivery==Delivery::sm || view.delivery==Delivery::dma) return run_residents(g,stream);
    mapped_expert_scales<<<dim3(scales_per/256,8),256,0,stream>>>(g);
    early_quantize<false><<<dim3(H/512,8,2),256,0,stream>>>(g);
    mapped_expert_project<false><<<dim3(I/8,8,2),128,0,stream>>>(g);
    early_quantize<true><<<dim3(I/512,8),256,0,stream>>>(g);
    mapped_expert_project<true><<<dim3(H/8,8),128,0,stream>>>(g);
    return cudaGetLastError();
}
cudaError_t run_residents(const BankGroup* g, cudaStream_t stream) noexcept {
    early_scales<<<dim3(scales_per/256,8),256,0,stream>>>(g);
    early_quantize<false><<<dim3(H/512,8,2),256,0,stream>>>(g);
    early_project<false><<<dim3(I/8,8,2),128,0,stream>>>(g);
    early_quantize<true><<<dim3(I/512,8),256,0,stream>>>(g);
    early_project<true><<<dim3(H/8,8),128,0,stream>>>(g);
    return cudaGetLastError();
}

NativeExpertGraphs::~NativeExpertGraphs() {
    if (stream_) cudaStreamSynchronize(stream_);
    for (auto exec : resident_) if (exec) cudaGraphExecDestroy(exec);
    for (auto exec : terminal_) if (exec) cudaGraphExecDestroy(exec);
    if (device_) cudaFree(device_);
}

cudaError_t NativeExpertGraphs::initialize(cudaStream_t stream, bool inline_scales,
                                            ScatterPlacement mode) noexcept {
    if (stream_ || !stream) return cudaErrorInvalidValue;
    stream_ = stream;
    inline_scales_ = inline_scales;
    residual_ = residual_scatter(mode);
    if (auto err=cudaMalloc(&device_,device_bytes)) return err;
    auto* binding = static_cast<bound::Binding*>(device_);
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double,std::milli>;
    Ms capture{}, instantiate{};
    for (int rows=1;rows<=n;++rows) {
        for (int terminal=0;terminal<=1;++terminal) {
            if (!terminal && rows==n) continue;
            auto& exec = terminal ? terminal_[rows-1] : resident_[rows-1];
            const auto start = Clock::now();
            if (auto err=cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)) return err;
            bound::bank_quantize<false><<<dim3(H/512,rows,2),256,0,stream>>>(binding,rows);
            if (inline_scales_) bound::bank_project<false,true><<<dim3(I/8,rows,2),128,0,stream>>>(binding,rows);
            else bound::bank_project<false,false><<<dim3(I/8,rows,2),128,0,stream>>>(binding,rows);
            bound::bank_quantize<true><<<dim3(I/512,rows),256,0,stream>>>(binding,rows);
            if (inline_scales_) bound::bank_project<true,true><<<dim3(H/8,rows),128,0,stream>>>(binding,rows);
            else bound::bank_project<true,false><<<dim3(H/8,rows),128,0,stream>>>(binding,rows);
            if (terminal && !residual_) bound::decode_scatter<<<H/256,256,0,stream>>>(binding);
            cudaGraph_t graph = nullptr;
            auto err = cudaGetLastError();
            const auto end = cudaStreamEndCapture(stream,&graph);
            const auto captured = Clock::now();
            capture += captured-start;
            if (!err) err = end;
            size_t nodes = 0;
            if (!err) err = cudaGraphGetNodes(graph,nullptr,&nodes);
            if (!err && nodes!=size_t(4+(terminal && !residual_))) err = cudaErrorInvalidValue;
            if (!err) err = cudaGraphInstantiate(&exec,graph,0);
            if (graph) {
                const auto cleanup = cudaGraphDestroy(graph);
                if (!err) err = cleanup;
            }
            if (err) return err;
            instantiate += Clock::now()-captured;
        }
    }
    const auto upload = Clock::now();
    for (auto exec : resident_) if (auto err=cudaGraphUpload(exec,stream)) return err;
    for (auto exec : terminal_) if (auto err=cudaGraphUpload(exec,stream)) return err;
    if (auto err=cudaStreamSynchronize(stream)) return err;
    ready_ = true;
    // Capture must use a private stream. Bind all subsequent launches and
    // descriptor reuse to exactly one FIFO, including destructor drain.
    if (mode!=ScatterPlacement::expert) stream_=cudaStreamLegacy;
    std::fprintf(stderr,"[expert-graphs] graphs=%d nodes=%d descriptor_bytes=%zu "
                 "capture_ms=%.3f instantiate_ms=%.3f upload_ms=%.3f updates=0\n",
                 2*n-1,4*(2*n-1)+(residual_ ? 0 : n),device_bytes,capture.count(),instantiate.count(),
                 Ms(Clock::now()-upload).count());
    return cudaSuccess;
}

cudaError_t NativeExpertGraphs::replay(BankGroup group, unsigned mask, bool terminal,
                                       const int* host_ranks, const float* scores, float* routed,
                                       cudaStream_t stream, const int* early_error, bool final_layer) noexcept {
    if (residual_ && (!terminal || !early_error)) return cudaErrorInvalidValue;
    constexpr unsigned full = (1u<<n)-1;
    if (!ready_ || stream!=stream_ || (!mask && (!terminal || !early_error)) || mask>full || (!terminal && mask==full) ||
        group.count!=n || !group.input || !group.restored || uintptr_t(group.restored)%alignof(float2) ||
        !group.scales || !group.gate_up || !group.down || !group.invalid ||
        (terminal && (!host_ranks || !scores || !routed))) return cudaErrorInvalidValue;
    bound::Binding binding{group,{},scores,routed};
    int rows = 0;
    unsigned seen = 0;
    for (int j=0;j<n;++j) {
        if (terminal) {
            const unsigned rank = host_ranks[j];
            if (rank>=unsigned(n) || (seen & (1u<<rank))) return cudaErrorInvalidValue;
            seen |= 1u<<rank;
            binding.order.rank[j] = int(rank);
        }
        if (!(mask & (1u<<j))) continue;
        const auto& entry = group.experts[j];
        if (!entry.record || entry.end!=j+1 || !valid_factors(entry)) return cudaErrorInvalidValue;
        binding.group.experts[rows++] = entry;
    }
    if (!rows) {
        if (residual_ && !final_layer) return cudaSuccess;
        bound::decode_scatter<<<H/256,256,0,stream>>>(group.down,binding.order,scores,routed,
                                                     early_error,group.invalid);
        return cudaGetLastError();
    }
    binding.group.count = rows;
    const auto exec = terminal ? terminal_[rows-1] : resident_[rows-1];
    auto* dst = static_cast<bound::Binding*>(device_);
    if (inline_scales_) bound::bank_scales<true><<<dim3(1,rows),256,0,stream>>>(binding,dst,early_error);
    else bound::bank_scales<false><<<dim3(scales_per/256,rows),256,0,stream>>>(binding,dst,early_error);
    if (auto err=cudaGetLastError()) return err;
    if (auto err=cudaGraphLaunch(exec,stream)) return err;
    // Layer 39 validates synchronously before the head. Finish here so
    // slot publication never relies on an unlaunched graph.
    if (residual_ && final_layer) {
        bound::decode_scatter<<<H/256,256,0,stream>>>(group.down,binding.order,scores,routed,
                                                     early_error,group.invalid);
        return cudaGetLastError();
    }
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

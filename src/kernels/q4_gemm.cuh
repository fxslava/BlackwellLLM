#pragma once
#include "q4_status.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace blackwell::qwen4 {

// All device views are contiguous, naturally aligned, disjoint and exact size.
template<class T>
struct GemmView {
    T* data;
    size_t bytes;
};

// ModelOpt FP32 dynamic blocks. One global input_scale per projection.
// Require normal block multipliers and finite reconstruction at every code
// (512*FLT_MIN <= input_scale, finite (input_scale*448)*6).
struct Nvfp4Activation {
    int m, k;                              // positive, k divisible by 16
    float input_scale;
    GemmView<const float> x;              // [m,k]
    GemmView<uint8_t> packed;             // [m,k/2], low nibble first
    GemmView<uint8_t> scales;             // [m,k/16], E4M3FN
    GemmView<float> restored;             // [m,k], local-only when native
    GemmView<int> invalid;                // [1], overwritten on each launch
};

// Caller owns views through stream completion. Success means queued.
// Nonfinite X sets invalid=1. Discard all outputs unless invalid=0.
// Native restores codes with local scales only. Pass the original input_scale
// to the corresponding GEMM in this mode, otherwise pass 1.
[[nodiscard]] cudaError_t launch_nvfp4_activation(Nvfp4Activation op, cudaStream_t stream,
                                                  bool native = false, StatusInit init = StatusInit::reset) noexcept;

struct E2m1Gemm {
    int m, n, k;                           // positive, k divisible by 16
    float input_scale, global_scale;       // positive finite multipliers
    GemmView<const float> x;               // [m,k]
    GemmView<const uint8_t> weights;       // [n,k/2], even k in low nibble
    GemmView<const float> block_scales;    // [n,k/16], positive finite
    GemmView<float> y;                     // [m,n], FP32 dot products
    GemmView<int> invalid_scale;           // [1], overwritten on each launch
};

// Caller keeps views live and inputs immutable through stream completion.
// Success means enqueued. Check invalid_scale after completion BEFORE using Y.
// 1 = invalid block scale anywhere, Y unchanged. 0 = Y written.
// fp64 widens only the dot accumulator for gate/up and the portable NumPy contract.
// Native uses local scales in the FP32 dot, applies both tensor scales once
// and rounds to BF16. It is mutually exclusive with the fp64 diagnostic.
[[nodiscard]] cudaError_t launch_e2m1_gemm(E2m1Gemm op, cudaStream_t stream, bool fp64 = false,
                                          bool native = false, bool reuse = false, StatusInit init = StatusInit::reset) noexcept;

// Internal native streamed-bank launch. One descriptor per distinct expert,
// consecutive rows in stable expert order. Outputs are provisional until the
// caller checks the sticky flag after joining the compute stream.
struct BankGroup {
    static constexpr int hidden = 2048, inner = 512, capacity = 8;
    static constexpr int scale_count = 3*hidden*inner/16;
    struct Entry {
        const uint8_t* record;
        float factors[6];
        int end;
    } experts[capacity];
    int count;
    const int* ranks;
    const float* input;
    float* restored; // [2,rows,hidden], reused for down input
    float* scales;   // [count,scale_count]
    float* gate_up;  // [2,rows,inner]
    float* down;     // [rows,hidden]
    int* invalid;    // precleared once, only transitions from zero to one
};
[[nodiscard]] cudaError_t launch_bank_group(BankGroup group, cudaStream_t stream) noexcept;

// Single-token GPU decode. All eight distinct records are leased through
// completion in ascending expert order, with end=i+1. Ranks are a host
// permutation captured by value. group.ranks is unused. Input and routed
// each have hidden floats. Workspace has rows=count=8 as above. Scores are
// eight validated, BF16-rounded floats in original rank order on device.
// Preclear invalid once and discard every result unless the joined flag is zero.
class DecodeGraph;
[[nodiscard]] cudaError_t launch_decode_group(BankGroup group, const int* host_ranks,
                                               const float* device_scores, float* routed,
                                               cudaStream_t stream, DecodeGraph* graph = nullptr) noexcept;

// One graph per single-owner grouped decoder. Initialize before the first
// turn and keep the object alive until the expert stream has drained.
// Only launch_decode_group can enqueue it, after validating every input.
class DecodeGraph {
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
    cudaGraphNode_t nodes_[6]{};
    bool ready_ = false;
    friend cudaError_t launch_decode_group(BankGroup, const int*, const float*, float*,
                                           cudaStream_t, DecodeGraph*) noexcept;
public:
    DecodeGraph() = default;
    DecodeGraph(const DecodeGraph&) = delete;
    DecodeGraph& operator=(const DecodeGraph&) = delete;
    ~DecodeGraph();
    [[nodiscard]] cudaError_t initialize(cudaStream_t stream) noexcept;
};

// Read exactly once by the lookup CTA after Top-8. Host may reuse the
// input and inspect the output only after the router visibility event.
struct ResidencyPacket {
    int slots[8]; // ascending expert ID order, -1 for a miss
    unsigned hits, count;
    int missing[8]; // compact indices into slots
};
// Captured once per layer. Lookup publishes the compact pairs in device
// memory before the producer FIFO may read mapped weights.
enum class Delivery : int { dma, sm, direct, adaptive, promote };
__host__ __device__ inline Delivery delivery_path(Delivery mode, int misses) {
    if (!misses) return Delivery::dma;
    if (mode == Delivery::adaptive)
        return misses==1 ? Delivery::direct : misses<=3 ? Delivery::sm : Delivery::dma;
    return mode==Delivery::promote ? Delivery::direct : mode;
}
struct DeliveryStage {
    const uint8_t* src[8];
    uint8_t* dst[8];
    int count;
};
struct ResidencyView {
    const int* projected;
    int* directory; // optional GPU-maintained inverse map
    ResidencyPacket* packet;
    const uint8_t* base;
    int capacity;
    BankGroup* group;
    Delivery delivery = Delivery::dma;
    const uint8_t* mapped_layer = nullptr;
    DeliveryStage* stage = nullptr;
    int* order = nullptr; // optional device permutation, ascending expert ID
};
cudaError_t lookup_residency(ResidencyView view, BankGroup group, const int* ids,
                             int layer, cudaStream_t stream) noexcept;
cudaError_t run_delivery(ResidencyView view, cudaStream_t stream) noexcept;
cudaError_t run_residents(const BankGroup* group, cudaStream_t stream) noexcept;

// One private device binding per compute stream. Each resident launch must
// be followed by its complementary terminal launch, or drained and discarded
// on cancellation. A full terminal launch needs no resident phase. The caller
// retains the stream and all records and scratch until the stream drains.
enum class ScatterPlacement { expert, s7, trim, graph, fused, early };
inline bool residual_scatter(ScatterPlacement mode) {
    return mode==ScatterPlacement::graph || mode==ScatterPlacement::fused || mode==ScatterPlacement::early;
}
class NativeExpertGraphs {
    static constexpr int n = BankGroup::capacity;
    cudaGraphExec_t resident_[n-1]{}, terminal_[n]{};
    cudaStream_t stream_ = nullptr;
    void* device_ = nullptr;
    bool ready_ = false;
    bool inline_scales_ = false;
    bool residual_ = false;
public:
    static constexpr size_t device_bytes = 448;
    NativeExpertGraphs() = default;
    NativeExpertGraphs(const NativeExpertGraphs&) = delete;
    NativeExpertGraphs& operator=(const NativeExpertGraphs&) = delete;
    ~NativeExpertGraphs();
    [[nodiscard]] cudaError_t initialize(cudaStream_t stream, bool inline_scales = false,
                                         ScatterPlacement mode = ScatterPlacement::expert) noexcept;
    // With early_error the producer must already have written every
    // unmasked row before the stream input fence. Zero mask then means
    // terminal scatter alone. Residual modes defer scatter and the all-hit
    // provisional error to the next graph, except on the final layer.
    [[nodiscard]] cudaError_t replay(BankGroup group, unsigned mask, bool terminal,
                                     const int* host_ranks, const float* device_scores,
                                     float* routed, cudaStream_t stream,
                                     const int* early_error = nullptr, bool final_layer = false) noexcept;
};

// Single-token mixed-residency decode. Enqueue two complementary nonempty
// subsets on the same stream with one precleared sticky word, then one
// scatter. Only descriptors selected by mask are needed by this launch.
// Every selected down row retains its original index in the eight-row buffer.
[[nodiscard]] cudaError_t launch_decode_subset(BankGroup group, unsigned mask,
                                               cudaStream_t stream) noexcept;
[[nodiscard]] cudaError_t launch_decode_scatter(const float* down, const int* host_ranks,
                                                const float* device_scores, float* routed,
                                                cudaStream_t stream) noexcept;

} // namespace blackwell::qwen4

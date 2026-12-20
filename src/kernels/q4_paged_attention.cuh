#pragma once
#include "kv_view.cuh"
#include "q4_mix.cuh"

namespace blackwell::qwen4 {

// One sequence of T prompt queries (1..64) or one explicit decode query.
// Device descriptors in logical order cover [0,start+T). Their payloads are
// disjoint from writable spans. The caller leases all spans through completion.
struct PagedAttention {
    int start, tokens, capacity, page_rows;
    MixView<const kv::PageView> pages;
    MixView<const float> q;     // prepared [T,16,256]
    MixView<const int> ids;     // indexer output [T,2051]
    MixView<const float> gate;  // [T,16,256]
    MixView<float> output;      // gated [T,16,256]
    kv::Phase phase;
    MixView<int> invalid;       // one device word, caller clears once per tile
    // Internal BF16 path. Only selected page pointers are mandatory.
    bool sparse = false;
};

// One-query overflow path. Missing pages have their selected rows packed
// by ascending physical rank, with no change to position residues or scores.
void spill_pointed(PagedAttention op, float* scratch, const __nv_bfloat16* rows);

// Append to an unpublished row in [K0,K1,V0,V1] order.
[[nodiscard]] cudaError_t launch_append_bf16(MixView<const float> k,
    MixView<const float> v, MixView<__nv_bfloat16> row, cudaStream_t stream) noexcept;

// Success indicates enqueue only. Discard the tile on device error or if
// invalid is set at the consumer fence. No host synchronization here.
[[nodiscard]] cudaError_t launch_paged_attention(PagedAttention op,
    cudaStream_t stream) noexcept;

// Predicted resident thread blocks per SM, for explicit Golden measurements.
[[nodiscard]] cudaError_t paged_active_blocks(kv::Phase phase, int* blocks) noexcept;

} // namespace blackwell::qwen4

#include "kv_cache/continuous_kv_manager.h"
#include "kernels/rope.cuh"
#include "kernels/attention.cuh"
#include "kernels/full_attention.cuh"   // interleaved partial RoPE + launch_kv_append
#include "rope_config.h"   // rope_scaling_from(ModelConfig)
#include <stdexcept>

namespace blackwell {

// The validator clamps the tier-2 knob against its own copy of the kernel's split
// ceiling; this is the one TU that sees both headers, so it is where they are held
// to agree. If this fires, change BOTH constants.
static_assert(KernelLimits::kAttentionSplitKMax == attn::kSplitKMaxSplits,
              "KernelLimits::kAttentionSplitKMax must mirror attn::kSplitKMaxSplits");

void ContinuousKVManager::prepare_decode_step(SeqId seq, int /*pos*/) {
    // The legacy path is single-sequence; per-token staging is folded into
    // attention_decode (it is per-layer). Guard against branch misuse.
    if (seq != 0)
        throw std::runtime_error(
            "ContinuousKVManager: single-sequence only (seq id must be 0; branching needs the paged manager)");
}

void ContinuousKVManager::prepare_prefill_step(SeqId seq, int /*start_pos*/, int /*num_tokens*/) {
    if (seq != 0)
        throw std::runtime_error("ContinuousKVManager: single-sequence only (seq id must be 0)");
}

void ContinuousKVManager::attention_decode(int layer_idx, int pos,
                                           float* d_Q, float* d_K, float* d_V, float* d_O) {
    // EXACT legacy step_attention_math sequence (no behavior change):
    //   stage KV prefix -> fused RoPE+append -> decode attention -> spill column.
    m_arena.prepare_layer_kv(layer_idx, pos);

    float* d_layer_k_cache = m_arena.get_layer_k_cache(layer_idx);
    float* d_layer_v_cache = m_arena.get_layer_v_cache(layer_idx);

    reads.original(d_layer_k_cache, 0, layer_idx, decoder(0).step(), pos, 1, pos + 1,
                   static_cast<size_t>(layer_idx) < m_arena.num_gpu_layers()
                       ? kv::Residency::Vram : kv::Residency::Ram);

    if (m_config.rope_pairing == RopePairing::Interleaved) {
        // GLM-4: the rotation pairs adjacent channels and covers only
        // [0, rotary_dim), which the fused rope+append kernel cannot express, so
        // rotate in place and append separately. launch_kv_append writes the very
        // same float[kv_heads][max_seq_len][head_dim] slot the fused kernel would.
        launch_rope_interleaved_partial_inplace(
            d_Q, d_K, pos,
            m_config.num_attention_heads, m_config.num_key_value_heads,
            m_config.head_dim, m_config.rotary_dim,
            m_config.rope_theta, rope_scaling_from(m_config));
        launch_kv_append(d_K, d_V, d_layer_k_cache, d_layer_v_cache, pos,
                         static_cast<int>(m_config.num_key_value_heads),
                         static_cast<int>(m_config.head_dim),
                         static_cast<int>(m_arena.get_max_seq_len()));
    } else {
        launch_fused_rope_kv_kernel(
            d_Q, d_K, d_V, d_layer_k_cache, d_layer_v_cache, pos,
            m_config.num_attention_heads, m_config.num_key_value_heads, m_config.head_dim,
            m_arena.get_max_seq_len(), m_config.rope_theta, rope_scaling_from(m_config));
    }

    // Split-K decode attention. The context length decides the split factor
    // (short contexts resolve to 1 and the launcher falls straight through to the
    // single-block kernel), the plan's ceiling caps it, and a null scratchpad --
    // a head_dim the kernel cannot serve -- disables it outright. The launcher
    // handles all three degenerate cases, so there is one call site, not a branch.
    const int splits = attn::select_split_k(pos + 1, m_split_k_max);
    launch_attention_decoding_split_k(
        d_Q, d_layer_k_cache, d_layer_v_cache, d_O,
        m_arena.get_attention_split_k_scratch(), splits, pos,
        m_config.num_attention_heads, m_config.num_key_value_heads, m_config.head_dim,
        m_arena.get_max_seq_len());

    m_arena.commit_layer_kv(layer_idx, pos);
}

void ContinuousKVManager::attention_prefill(int, int, int, float*, float*, float*, float*) {
    throw std::runtime_error(
        "ContinuousKVManager: chunked prefill is not implemented (the legacy path is decode-only)");
}

void ContinuousKVManager::fork(SeqId, SeqId) {
    throw std::runtime_error(
        "ContinuousKVManager::fork: Copy-on-Write is unsupported by the FP32 contiguous cache; "
        "construct the engine with the paged KV manager for branching");
}

void ContinuousKVManager::rewind(SeqId, int target_pos) {
    // Single-sequence KV rewind: the resident FP32 slabs are position-addressed
    // and overwritten in place, so rolling back is purely a bookkeeping step --
    // reconcile the arena's offload high-water marks (host mirror + staging slots)
    // with target_pos so no speculative column above it leaks across the rewind.
    // (CoW branch-rewind still needs the paged manager; this is the linear rewind.)
    decoder(0).truncate(target_pos);
    m_arena.truncate_kv(target_pos);
}

} // namespace blackwell

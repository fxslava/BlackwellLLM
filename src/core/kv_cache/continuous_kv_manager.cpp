#include "kv_cache/continuous_kv_manager.h"
#include "kernels/rope.cuh"
#include "kernels/attention.cuh"
#include "rope_config.h"   // rope_scaling_from(ModelConfig)
#include <stdexcept>
#include <string>

namespace blackwell {

// Validate a slot id + its local position and return the slot's zone base.
// Slot 0 keeps the ORIGINAL contract exactly (base 0, bounded only by the slab),
// so nothing about the legacy single-sequence path changes; the extra rules
// below apply only once a caller actually asks for a second zone.
int ContinuousKVManager::resolve_zone_base(SeqId seq, int pos, const char* op) const {
    if (seq == 0) return 0;

    if (seq < 0 || seq >= kMaxSlots)
        throw std::runtime_error(
            std::string("ContinuousKVManager::") + op + ": seq id " + std::to_string(seq) +
            " is out of the hardcoded dual-slot range [0, " + std::to_string(kMaxSlots) +
            ") -- this is the ping-pong MVP cache, not a general multi-sequence "
            "cache; use the paged manager for arbitrary sequences");

    // The offload control plane keeps ONE host mirror per layer, indexed by a
    // single sequence's position. A second zone would alias it and silently
    // corrupt both, so refuse rather than stage garbage.
    if (m_arena.num_gpu_layers() < m_config.num_layers)
        throw std::runtime_error(
            std::string("ContinuousKVManager::") + op + ": slot " + std::to_string(seq) +
            " requires ALL layers resident (" + std::to_string(m_arena.num_gpu_layers()) +
            " of " + std::to_string(m_config.num_layers) + " are) -- KV offloading "
            "tracks a single sequence's host mirror; run the dual-slot path fully "
            "resident or stay on slot 0");

    const int stride = slot_stride();
    if (pos < 0 || pos >= stride)
        throw std::runtime_error(
            std::string("ContinuousKVManager::") + op + ": local pos " +
            std::to_string(pos) + " overruns slot " + std::to_string(seq) +
            "'s zone of " + std::to_string(stride) + " tokens (it would write into "
            "the neighbouring slot) -- size the engine's max_context_length to " +
            std::to_string(kMaxSlots) + " x the per-slot budget");

    return zone_base(seq);
}

void ContinuousKVManager::prepare_decode_step(SeqId seq, int pos) {
    // Latch this token's zone for the per-layer attention_decode sweep that
    // follows (same latch-then-sweep contract as the paged manager's block
    // table). Per-token KV staging stays folded into attention_decode.
    m_active_base = resolve_zone_base(seq, pos, "prepare_decode_step");
}

void ContinuousKVManager::prepare_prefill_step(SeqId seq, int start_pos, int /*num_tokens*/) {
    // Chunked prefill itself is unimplemented here (attention_prefill throws);
    // this still validates the slot so a misrouted call fails at the control
    // plane with the actionable message rather than inside the kernel.
    m_active_base = resolve_zone_base(seq, start_pos, "prepare_prefill_step");
}

void ContinuousKVManager::attention_decode(int layer_idx, int pos,
                                           float* d_Q, float* d_K, float* d_V, float* d_O) {
    // EXACT legacy step_attention_math sequence (no behavior change for slot 0,
    // where m_active_base is 0):
    //   stage KV prefix -> fused RoPE+append -> decode attention -> spill column.
    //
    // The arena calls below take the LOCAL pos: they are the offload control
    // plane, which the second slot requires to be inert (all layers resident --
    // enforced in resolve_zone_base), so on the dual-slot path they are no-ops.
    // On the legacy single-slot path local == global and they behave as before.
    m_arena.prepare_layer_kv(layer_idx, pos);

    float* d_layer_k_cache = m_arena.get_layer_k_cache(layer_idx);
    float* d_layer_v_cache = m_arena.get_layer_v_cache(layer_idx);

    launch_fused_rope_kv_kernel(
        d_Q, d_K, d_V, d_layer_k_cache, d_layer_v_cache, pos,
        m_config.num_attention_heads, m_config.num_key_value_heads, m_config.head_dim,
        m_arena.get_max_seq_len(), m_config.rope_theta, rope_scaling_from(m_config),
        m_active_base);

    launch_attention_decoding_kernel(
        d_Q, d_layer_k_cache, d_layer_v_cache, d_O, pos,
        m_config.num_attention_heads, m_config.num_key_value_heads, m_config.head_dim,
        m_arena.get_max_seq_len(), m_active_base);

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

void ContinuousKVManager::rewind(SeqId seq, int target_pos) {
    // Linear KV rewind: the resident FP32 slabs are position-addressed and
    // overwritten in place, so rolling back is purely a bookkeeping step --
    // reconcile the arena's offload high-water marks (host mirror + staging slots)
    // with target_pos so no speculative column above it leaks across the rewind.
    // (CoW branch-rewind still needs the paged manager; this is the linear rewind.)
    //
    // Only slot 0 touches that bookkeeping. The arena keeps ONE host mirror
    // indexed by a single sequence's position, and a second-slot target_pos means
    // something else entirely in that space -- clamping the mirror to it would
    // discard slot 0's spilled columns. The second slot is all-resident by
    // construction (resolve_zone_base), so it has no mirror to reconcile and the
    // pointer rewind its caller already did is the whole operation.
    if (seq == 0) m_arena.truncate_kv(target_pos);
}

} // namespace blackwell

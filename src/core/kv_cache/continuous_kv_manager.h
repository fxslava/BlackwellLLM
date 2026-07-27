#pragma once
#include "ikv_cache_manager.h"
#include "memory_pool.h"        // VRAMArena
#include "blackwell/config.h"   // ModelConfig

namespace blackwell {

// Legacy adapter: wraps the FP32 contiguous KV cache + VRAMArena layer
// offloading. attention_decode reproduces the original step_attention_math
// kernel sequence byte-for-byte, so routing BlackwellEngine through
// IKVCacheManager is a no-behavior-change refactor and stays the FP32 parity
// reference. CoW branching (fork) and chunked prefill are unsupported on the
// contiguous cache and throw std::runtime_error; rewind() IS supported as a
// single-sequence linear rollback (delegates to VRAMArena::truncate_kv to
// reconcile the offload high-water marks with the rewound position).
//
// HARDCODED DUAL-ZONE LAYOUT (ping-pong MVP, deliberately NOT a general
// multi-sequence cache). The one physical slab per layer is statically split
// into kMaxSlots equal zones of slot_stride() token columns:
//
//     column 0 .............. slot_stride ................ max_seq_len
//     |<------- slot 0 ------>|<-------- slot 1 --------->|
//
// A sequence's LOCAL position `pos` addresses column (seq * slot_stride + pos),
// so the two slots are mutually unaddressable — that physical separation IS the
// attention mask, and no masking kernel exists or is needed. seq 0 always has
// base 0, which is why every existing single-sequence consumer is bit-identical
// and unaffected by this split.
//
// TWO MVP CONSTRAINTS on the second slot (both enforced in prepare_decode_step):
//   * ALL LAYERS RESIDENT. The arena's offload control plane (prepare_layer_kv /
//     commit_layer_kv / truncate_kv) tracks ONE host mirror indexed by a single
//     sequence's position; a second zone would alias it. Resident layers make
//     those calls no-ops, so the split is safe exactly there.
//   * pos < slot_stride(). The caller owns its zone budget; overrunning it would
//     silently write into the neighbouring slot.
class ContinuousKVManager : public IKVCacheManager {
public:
    // The dual-slot MVP is hardcoded to exactly two zones (CLAUDE.md: no generic
    // scheduler). Raising this is not a config knob — it changes every zone base.
    static constexpr int kMaxSlots = 2;

    ContinuousKVManager(VRAMArena& arena, const ModelConfig& config)
        : m_arena(arena), m_config(config) {}

    void prepare_decode_step(SeqId seq, int pos) override;
    void prepare_prefill_step(SeqId seq, int start_pos, int num_tokens) override;

    void attention_decode(int layer_idx, int pos,
                          float* d_Q, float* d_K, float* d_V, float* d_O) override;
    void attention_prefill(int layer_idx, int start_pos, int num_tokens,
                           float* d_Q, float* d_K, float* d_V, float* d_O) override;

    void* get_layer_k_ptr(int layer_idx) override { return m_arena.get_layer_k_cache(layer_idx); }
    void* get_layer_v_ptr(int layer_idx) override { return m_arena.get_layer_v_cache(layer_idx); }

    void fork(SeqId parent, SeqId child) override;
    void rewind(SeqId seq, int target_pos) override;

    const char* name() const override { return "continuous"; }
    bool supports_branching() const override { return false; }

    // Token columns one slot owns. Slot s occupies [s * slot_stride(),
    // (s+1) * slot_stride()). Sizing the engine's max_seq_len to
    // kMaxSlots * per_slot_budget is what makes the zones the intended width.
    int slot_stride() const {
        return static_cast<int>(m_arena.get_max_seq_len()) / kMaxSlots;
    }

    // First physical column of slot `seq`. Always 0 for seq 0 — the invariant
    // that keeps every single-sequence consumer byte-identical.
    int zone_base(SeqId seq) const { return static_cast<int>(seq) * slot_stride(); }

private:
    // Validate `seq` as a slot id and return its zone base, or throw with an
    // actionable message. Shared by the decode and prefill control-plane entries.
    int resolve_zone_base(SeqId seq, int pos, const char* op) const;

    VRAMArena&         m_arena;
    const ModelConfig& m_config;

    // Zone base latched by prepare_decode_step for the layer sweep that follows
    // (the same latch-then-sweep contract the paged manager uses for its block
    // table). Reset to 0 so an un-latched attention_decode behaves as slot 0.
    int m_active_base = 0;
};

} // namespace blackwell

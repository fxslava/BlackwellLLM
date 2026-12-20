#include "engine_prefill_coordinator.h"
#include "engine_impl.h"
#include "kv_cache/paged_kv_manager.h"
#include "kernels/sampling.cuh"

#include <algorithm>

namespace blackwell {

namespace {

// Unwind helper for the BIND state: guarantees the engine-id mapping dies on
// any exit path (the mapping is pure host bookkeeping; the sequence itself is
// owned by PrefixCacheManager / the AOT warmer).
class ScopedBinding {
public:
    ScopedBinding(PagedKVManager& kv, paging::SeqId internal)
        : m_kv(kv), m_engine_seq(kv.bind_external(internal)) {}
    ~ScopedBinding() {
        if (m_armed) m_kv.unbind_external(m_engine_seq);
    }
    ScopedBinding(const ScopedBinding&) = delete;
    ScopedBinding& operator=(const ScopedBinding&) = delete;

    SeqId id() const noexcept { return m_engine_seq; }
    // Session survives the scope (prefill_prompt success path).
    SeqId keep() noexcept { m_armed = false; return m_engine_seq; }

private:
    PagedKVManager& m_kv;
    SeqId           m_engine_seq;
    bool            m_armed = true;
};

int delta_blocks(int total_tokens, int cached_tokens) {
    const int total_pages  = (total_tokens + paging::PAGE_SIZE - 1) / paging::PAGE_SIZE;
    const int cached_pages = cached_tokens / paging::PAGE_SIZE;  // page-aligned by contract
    return total_pages - cached_pages;
}

} // namespace

EnginePrefillCoordinator::EnginePrefillCoordinator(BlackwellEngine::Impl& impl,
                                                   PagedKVManager& kv,
                                                   paging::PrefixCacheManager& pc)
    : m_impl(impl), m_kv(kv), m_pc(pc) {
    // The engine only constructs a coordinator on the paged + dense path, but
    // assert the invariants here too so a future composition-root change fails
    // at startup, not as silently-wrong prefix hits.
    if (impl.m_runtime.kv_mode != BlackwellEngine::KVCacheMode::Paged)
        throw std::logic_error(
            "EnginePrefillCoordinator requires KVCacheMode::Paged (the prefix cache "
            "indexes paged KV pool pages)");
    if (impl.m_caps.requires_ssm_subsystem || impl.m_config.attn_output_gate)
        throw std::logic_error(
            "EnginePrefillCoordinator requires a dense uniform full-attention model: "
            "recurrent SSM state / the dedicated full-attention cache live outside "
            "the paged pools, so a cached prefix would skip state the model needs");
}

EnginePrefillCoordinator::~EnginePrefillCoordinator() {
    // Abandoned sessions (caller never called finish()): drop the pins/locks so
    // the tree pages become demotable/evictable again instead of leaking as
    // permanently VRAM-locked.
    for (auto& [engine_seq, internal] : m_sessions) {
        try {
            m_kv.unbind_external(engine_seq);
            m_pc.release(internal);
        } catch (...) {
            // Teardown path: the pools are being destroyed right after us.
        }
    }
}

// ---------------------------------------------------------------------------
// COMPUTE — the delta forward pass. Orchestration per token (all launches on
// the compute stream, in order):
//   1. run_token -> step_embedding: token id -> d_X_accum (FP16 AWQ table).
//   2. prepare_decode_step: reserve the block-table append slot for `pos`
//      (allocates the physical page when the position crosses into a fresh
//      block — the delta's page allocation happens HERE, page by page, after
//      BUDGET guaranteed the allocator can satisfy every one of them).
//   3. per layer: RMSNorm -> AWQ int4 GEMV q/k/v projections (+fused bias) ->
//      attention_decode (RoPE(Q,K), scatter K/V into the reserved page slot,
//      paged-flash attention over the block table) -> o_proj accumulate ->
//      MLP RMSNorm -> AWQ gate/up GEMV -> fused SwiGLU -> down_proj accumulate.
//   4. last token only: final RMSNorm + lm_head GEMV -> d_logits.
// The KV tensors are written straight into the pool pages the block table
// names — commit() later just wraps those pages in VPids. Zero copies.
// ---------------------------------------------------------------------------
EngineStatus EnginePrefillCoordinator::run_delta(SeqId engine_seq, const TokenId* tokens,
                                                 int n, int start_pos,
                                                 bool want_logits) noexcept {
    try {
        // Batched path: process the delta in tiles of up to m_token_capacity tokens
        // per forward pass (batched projections + causal paged-flash
        // prefill attention), instead of sweeping run_token one position at a time.
        // TokenId -> int for the engine's token id buffer. want_logits applies to
        // the LAST token of the whole delta, i.e. the last token of the final tile.
        const size_t cap = m_impl.m_token_capacity;
        if (cap > 1) {
            std::vector<int> ids;   // the engine takes int token ids
            for (int pos = start_pos; pos < n; ) {
                const int chunk = std::min(n - pos, static_cast<int>(cap));
                ids.assign(tokens + pos, tokens + pos + chunk);
                const bool last_tile = (pos + chunk == n);
                const EngineStatus st = m_impl.run_chunk(
                    ids.data(), pos, chunk, engine_seq, want_logits && last_tile, last_tile);
                if (st != EngineStatus::Success) {
                    std::cerr << "[blackwell_core] run_delta: chunk [" << pos << ", "
                              << (pos + chunk) << ") failed: " << to_string(st) << "\n";
                    return st;
                }
                pos += chunk;
            }
            return EngineStatus::Success;
        }

        // Fallback (degenerate token capacity == 1): the original per-token sweep.
        for (int pos = start_pos; pos < n; ++pos) {
            const bool last = (pos + 1 == n);
            const EngineStatus st = m_impl.run_token(
                static_cast<int>(tokens[pos]), pos, engine_seq, want_logits && last,
                last ? kv::Step::FinalPrefill : kv::Step::Prefill);
            if (st != EngineStatus::Success) {
                // Graceful halt: the sweep stops at the failed token; the caller
                // unwinds/rolls back the sequence and reports the status.
                std::cerr << "[blackwell_core] run_delta: token at pos " << pos
                          << " failed: " << to_string(st) << "\n";
                return st;
            }
        }
        return EngineStatus::Success;
    } catch (const std::exception& e) {
        // Stray throw from an unmigrated subsystem (paged manager, arena):
        // convert here so this method's noexcept status contract holds.
        std::cerr << "[blackwell_core] run_delta: " << e.what() << "\n";
        return EngineStatus::StateMismatch;
    } catch (...) {
        return EngineStatus::CudaRuntimeError;
    }
}

EnginePrefillCoordinator::Result
EnginePrefillCoordinator::prefill_prompt(const TokenId* tokens, int n,
                                         cudaStream_t compute_stream) {
    if (tokens == nullptr || n <= 0)
        throw std::invalid_argument("EnginePrefillCoordinator::prefill_prompt: empty prompt");
    if (static_cast<size_t>(n) > m_impl.m_runtime.max_seq_len)
        throw std::invalid_argument(
            "EnginePrefillCoordinator::prefill_prompt: prompt of " + std::to_string(n) +
            " tokens exceeds max_seq_len " + std::to_string(m_impl.m_runtime.max_seq_len));

    // [ACQUIRE] Longest radix prefix restored to VRAM + pinned; sequence seeded
    // with those pages. Graceful by contract: VRAM pressure shrinks
    // cached_tokens instead of failing (we just prefill more).
    const paging::PrefixCacheManager::Acquired a =
        m_pc.acquire(tokens, n, compute_stream);

    try {
        // [BUDGET] The whole delta's pages must be obtainable BEFORE the sweep
        // writes anything: demote cold tree pages, then LRU-evict branches.
        // (acquire() pinned and locked OUR prefix, so it cannot be a victim.)
        const int needed = delta_blocks(n, a.cached_tokens);
        if (!m_pc.ensure_free_pages(needed))
            throw std::runtime_error(
                "EnginePrefillCoordinator: KV OOM — prompt needs " +
                std::to_string(needed) + " free pages beyond the cached prefix, and "
                "the tree is already drained (raise max_seq_len headroom / "
                "paged_branch_factor, or release live sequences)");

        // [BIND] + [COMPUTE] + [COMMIT]. COMPUTE is status-tier: a failed sweep
        // exits the binding scope (unbind), releases the acquire, and returns
        // the status in a faulted Result -- no throw for the live callers.
        EngineStatus compute_st;
        {
            ScopedBinding binding(m_kv, a.seq);
            compute_st = run_delta(binding.id(), tokens, n, a.cached_tokens,
                                   /*want_logits=*/true);
            if (compute_st == EngineStatus::Success) {
                // Publish the completed full pages (partial tail stays private).
                // After this the prompt is a zero-prefill hit for every branch.
                m_pc.commit(a.seq, tokens, n);

                Result r;
                r.engine_seq      = binding.keep();
                r.total_tokens    = n;
                r.cached_tokens   = a.cached_tokens;
                r.computed_tokens = n - a.cached_tokens;
                m_sessions.emplace(r.engine_seq, a.seq);
                return r;
            }
        }   // ~ScopedBinding: engine id unbound (keep() was not called)
        m_pc.release(a.seq);   // unpin + unlock + destroy the aborted sequence
        Result r;
        r.total_tokens = n;
        r.status       = compute_st;
        return r;
    } catch (...) {
        // Session-admin failure (BUDGET/COMMIT): unwind ACQUIRE -- unpin +
        // unlock + destroy. Pages an aborted sweep already filled die with the
        // sequence's references; the tree holds only pre-existing state.
        m_pc.release(a.seq);
        throw;
    }
}

int EnginePrefillCoordinator::sample_last_logits(float temperature, float top_p) {
    return sample_top_p(m_impl.d_logits, m_impl.m_config.vocab_size, temperature, top_p);
}

void EnginePrefillCoordinator::finish(SeqId engine_seq) {
    auto it = m_sessions.find(engine_seq);
    if (it == m_sessions.end())
        throw std::invalid_argument(
            "EnginePrefillCoordinator::finish: unknown session id " +
            std::to_string(engine_seq));
    m_kv.unbind_external(engine_seq);
    m_pc.release(it->second);
    m_sessions.erase(it);
}

// ---------------------------------------------------------------------------
// Continuous Speculative Tracking (micro-rewinds).
// ---------------------------------------------------------------------------
EnginePrefillCoordinator::EngineSequence
EnginePrefillCoordinator::begin_sequence(const std::vector<TokenId>& tokens,
                                         cudaStream_t compute_stream) {
    const Result r =
        prefill_prompt(tokens.data(), static_cast<int>(tokens.size()), compute_stream);
    EngineSequence s;
    s.status = r.status;
    if (r.status != EngineStatus::Success) return s;   // faulted handle, engine_seq -1
    s.engine_seq = r.engine_seq;
    s.tokens     = tokens;
    return s;
}

EnginePrefillCoordinator::UpdateStats
EnginePrefillCoordinator::update_sequence(EngineSequence& seq,
                                          const std::vector<TokenId>& new_tokens) {
    if (!seq.valid() || !m_sessions.count(seq.engine_seq))
        throw std::invalid_argument(
            "EnginePrefillCoordinator::update_sequence: dead or foreign handle");
    if (new_tokens.empty())
        throw std::invalid_argument(
            "EnginePrefillCoordinator::update_sequence: empty tokenization "
            "(finish() the session instead)");
    if (new_tokens.size() > m_impl.m_runtime.max_seq_len)
        throw std::invalid_argument(
            "EnginePrefillCoordinator::update_sequence: " +
            std::to_string(new_tokens.size()) + " tokens exceeds max_seq_len " +
            std::to_string(m_impl.m_runtime.max_seq_len));

    const int old_n = static_cast<int>(seq.tokens.size());
    const int new_n = static_cast<int>(new_tokens.size());

    // (a)+(b) Divergence point: longest common prefix of the mirror and the
    // fresh tokenization. Capped at new_n - 1 so the final token always
    // re-runs — d_logits must describe new_tokens when we return, even on a
    // pure retokenization-collapse where nothing structurally "new" follows.
    int lcp = 0;
    const int scan = std::min(old_n, new_n);
    while (lcp < scan && seq.tokens[lcp] == new_tokens[lcp]) ++lcp;
    const int keep = std::min(lcp, new_n - 1);

    // (c) Roll the KV cache back to the divergence point. Pages private to
    // this sequence (the typical just-typed tail) return to the allocator
    // HERE, before the budget below counts free pages. Tree-/fork-shared
    // pages only lose this sequence's reference; the shared boundary page is
    // CoW'd by the first diverging append, so cached copies stay immutable.
    UpdateStats st;
    st.freed_pages = m_kv.truncate_sequence(seq.engine_seq, keep);

    // Budget the suffix before writing anything: pages for the new blocks,
    // plus one slack page for the boundary CoW when we truncated mid-page.
    const int have_blocks = (keep + paging::PAGE_SIZE - 1) / paging::PAGE_SIZE;
    const int want_blocks = (new_n + paging::PAGE_SIZE - 1) / paging::PAGE_SIZE;
    const int needed = (want_blocks - have_blocks) + (keep % paging::PAGE_SIZE ? 1 : 0);
    if (needed > 0 && !m_pc.ensure_free_pages(needed)) {
        // The KV cache is already truncated to `keep`; shrink the mirror to
        // match before throwing so the session stays coherent (tokens[0..keep)
        // is a common prefix of old and new, so resize keeps the right ids).
        seq.tokens.resize(keep);
        throw std::runtime_error(
            "EnginePrefillCoordinator::update_sequence: KV OOM — suffix needs " +
            std::to_string(needed) + " free pages and the tree is drained");
    }

    // (d) Delta compute for the new suffix; logits for new_tokens.back().
    // Status tier: on failure roll back to the common prefix and shrink the
    // mirror to match -- the KV cache and the handle agree again, the session
    // remains usable (self-heals on the next reconcile); the caller sees the
    // status in the stats AND on the handle.
    const EngineStatus dst = run_delta(seq.engine_seq, new_tokens.data(), new_n, keep,
                                       /*want_logits=*/true);
    if (dst != EngineStatus::Success) {
        m_kv.truncate_sequence(seq.engine_seq, keep);
        seq.tokens.assign(new_tokens.begin(), new_tokens.begin() + keep);
        seq.status = dst;
        st.status  = dst;
        st.reused_tokens    = keep;
        st.truncated_tokens = old_n - keep;
        return st;
    }

    seq.tokens           = new_tokens;
    seq.status           = EngineStatus::Success;
    st.reused_tokens     = keep;
    st.truncated_tokens  = old_n - keep;
    st.computed_tokens   = new_n - keep;
    return st;
}

void EnginePrefillCoordinator::commit_sequence(const EngineSequence& seq) {
    auto it = m_sessions.find(seq.engine_seq);
    if (!seq.valid() || it == m_sessions.end())
        throw std::invalid_argument(
            "EnginePrefillCoordinator::commit_sequence: dead or foreign handle");
    m_pc.commit(it->second, seq.tokens.data(), static_cast<int>(seq.tokens.size()));
}

void EnginePrefillCoordinator::finish(EngineSequence& seq) {
    finish(seq.engine_seq);
    seq.engine_seq = -1;
    seq.tokens.clear();
}

// ---------------------------------------------------------------------------
// IPrefillDriver facet (AOTCacheWarmer / warmup CLI).
// ---------------------------------------------------------------------------
std::vector<EnginePrefillCoordinator::TokenId>
EnginePrefillCoordinator::tokenize(const std::string& text, bool add_special) {
    if (!m_tokenize)
        throw std::logic_error(
            "EnginePrefillCoordinator::tokenize: no tokenizer bound — call "
            "set_tokenizer() with the embedder's tokenizer before compiling a "
            "WarmupSpec (prefill_prompt() takes token ids and does not need one)");
    return m_tokenize(text, add_special);
}

void EnginePrefillCoordinator::prefill(paging::SeqId seq, const TokenId* tokens,
                                       int num_tokens, int start_pos) {
    if (num_tokens <= start_pos) return;   // fully cached path segment
    if (static_cast<size_t>(num_tokens) > m_impl.m_runtime.max_seq_len)
        throw std::invalid_argument(
            "EnginePrefillCoordinator::prefill: path of " + std::to_string(num_tokens) +
            " tokens exceeds max_seq_len " + std::to_string(m_impl.m_runtime.max_seq_len));

    // The warmer acquired/budgets nothing beyond its own pins — make room for
    // the tail's pages the same way prefill_prompt does.
    const int needed = delta_blocks(num_tokens, start_pos);
    if (!m_pc.ensure_free_pages(needed))
        throw std::runtime_error(
            "EnginePrefillCoordinator::prefill: KV OOM while compiling a warmup "
            "branch (" + std::to_string(needed) + " pages needed)");

    // The warmer never samples: skip the lm_head GEMV for the whole tail.
    ScopedBinding binding(m_kv, seq);
    const EngineStatus st =
        run_delta(binding.id(), tokens, num_tokens, start_pos, /*want_logits=*/false);
    // The warmup facet is INIT-tier (offline .bkv compilation, not the live
    // decode loop), so a failed sweep may throw here -- the warmer's own
    // failure contract is exception-based.
    if (st != EngineStatus::Success)
        throw engine_error(st, "EnginePrefillCoordinator::prefill: warmup branch "
                               "sweep failed: " + std::string(to_string(st)));
}

} // namespace blackwell

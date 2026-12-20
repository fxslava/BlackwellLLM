#include "kv_cache/paged_kv_manager.h"
#include "kernels/rope.cuh"
#include "kernels/full_attention.cuh"   // interleaved partial RoPE (GLM-4)
#include "kernels/paged_flash_attention.cuh"
#include "rope_config.h"   // rope_scaling_from(ModelConfig)
#include <algorithm>
#include <stdexcept>
#include <string>

namespace blackwell {

PagedKVManager::PagedKVManager(const ModelConfig& config, size_t max_seq_len,
                               size_t num_gpu_layers, int branch_factor,
                               int min_total_pages)
    : m_config(config),
      m_num_q_heads(static_cast<int>(config.num_attention_heads)),
      m_num_kv_heads(static_cast<int>(config.num_key_value_heads)),
      m_head_dim(static_cast<int>(config.head_dim)),
      m_rotary_dim(static_cast<int>(config.rotary_dim ? config.rotary_dim : config.head_dim)),
      m_rope_interleaved(config.rope_pairing == RopePairing::Interleaved),
      m_rope_theta(config.rope_theta)
{
    const int max_blocks =
        static_cast<int>((max_seq_len + paging::PAGE_SIZE - 1) / paging::PAGE_SIZE);
    m_max_blocks = max_blocks;   // block-table row stride for batched decode
    // Headroom for concurrent fork branches (RuntimeConfig::paged_branch_factor).
    // Device-pool VRAM now scales with the RESIDENT layer count (offloaded layers
    // cost only host RAM + 2 staging slabs), so this factor inflates the host
    // mirror cheaply rather than VRAM.
    // min_total_pages (RuntimeConfig::kv_vram_cache_pages) floors the pool so
    // the prefix cache keeps VRAM residency headroom beyond the live sequences.
    const int total_pages = std::max(max_blocks * branch_factor, min_total_pages);

    // Resolve the GPU/CPU split: clamp SIZE_MAX / oversize to "all resident".
    const int gpu_layers =
        (num_gpu_layers == static_cast<size_t>(-1) || num_gpu_layers > config.num_layers)
            ? static_cast<int>(config.num_layers)
            : static_cast<int>(num_gpu_layers);

    m_seqmgr = std::make_shared<paging::SequenceManager>(
        static_cast<int>(config.num_layers), m_num_kv_heads, m_head_dim,
        total_pages, max_blocks, gpu_layers);

    // Engine sequence 0 always exists -- the default decode stream.
    const paging::SeqId s0 = m_seqmgr->create_sequence();
    m_id_map[0] = s0;
    m_residency[s0] = SeqResidency::Resident;
}

kv::Page PagedKVManager::pin_original(SeqId seq, int layer, int block) {
    if (m_config.attn_output_gate || layer < 0 || layer >= m_seqmgr->num_layers() ||
        block < 0 || block >= decoder(seq).exact_end() / paging::PAGE_SIZE)
        throw std::logic_error("only completed original paged KV blocks can be pinned");
    const auto id = internal_id(seq);
    const auto p = m_seqmgr->block_page(id, block);
    // Extra allocator reference forces CoW on a divergent append. All copies
    // of this lease share one ref, released on the decoder thread at retirement.
    struct Pin {
        std::shared_ptr<paging::SequenceManager> pool;
        paging::PageId page;
        cudaEvent_t ready{};
        Pin(std::shared_ptr<paging::SequenceManager> sm, paging::PageId p)
            : pool(std::move(sm)), page(p) {
            CUDA_CHECK_THROW(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
            pool->retain_page(page);
        }
        ~Pin() {
            cudaEventDestroy(ready);
            pool->release_page(page);
        }
    };
    auto pin = std::make_shared<Pin>(m_seqmgr, p);
    CUDA_CHECK_THROW(cudaEventRecord(pin->ready, nullptr));
    kv::Representation source{
        kv::Precision::OriginalFP32,
        m_seqmgr->layer_is_offloaded(layer) ? kv::Residency::Ram : kv::Residency::Vram,
        pin,
        m_seqmgr->original_k(layer, p), m_seqmgr->original_v(layer, p),
        2 * m_seqmgr->page_elems() * sizeof(paging::kv_t), 0,
        [pin] {
            auto status = cudaEventQuery(pin->ready);
            if (status == cudaErrorNotReady) return false;
            CUDA_CHECK_THROW(status);
            return true;
        }};
    return {{seq, layer, block, m_seqmgr->page_version(p)}, std::move(source)};
}

void PagedKVManager::ensure_resident(paging::SeqId internal) {
    auto it = m_residency.find(internal);
    if (it == m_residency.end())
        throw std::runtime_error("PagedKVManager: sequence has no residency record");
    if (it->second == SeqResidency::Swapped)
        // Offloading seam: swap this sequence's pages back from the host mirror
        // here. Until swap-in lands, refuse rather than read a stale block table
        // and fault the GPU.
        throw std::runtime_error(
            "PagedKVManager: sequence " + std::to_string(internal) +
            " is swapped to host; swap-in not yet implemented");
    // Resident: nothing to do (future: bump LRU recency for the eviction policy).
}

paging::SeqId PagedKVManager::internal_id(SeqId engine_seq) const {
    auto it = m_id_map.find(engine_seq);
    if (it == m_id_map.end())
        throw std::runtime_error("PagedKVManager: unknown sequence id " +
                                 std::to_string(engine_seq));
    return it->second;
}

void PagedKVManager::prepare_decode_step(SeqId seq, int pos) {
    const paging::SeqId internal = internal_id(seq);

    // Offloading-aware: a swapped/suspended sequence must be faulted in before
    // any device page is touched (today: throws if swapped; nothing swaps yet).
    ensure_resident(internal);

    // forward(token, pos) is POSITION-ADDRESSED, exactly like the continuous
    // cache: writing slot `pos` invalidates everything from `pos` on. Callers
    // legitimately drive us with pos <= length -- the adapter's incremental KV
    // reuse re-feeds the eos token, replays the last token on an identical
    // prompt, and resets to pos 0 on divergence. Reconcile by truncating the
    // sequence to `pos` (rewind drops/decrefs the now-stale tail pages) so the
    // reserve below lands exactly at `pos`. Only a forward gap is a real error.
    const int len = m_seqmgr->length(internal);
    if (pos > len)
        throw std::runtime_error(
            "PagedKVManager: decode pos " + std::to_string(pos) +
            " skips past sequence length " + std::to_string(len) + " (KV gap)");
    if (pos < len)
        m_seqmgr->rewind(internal, pos);

    // Resolve the physical slot (CoW the target page if it is fork-shared) and
    // stage the device block table; latch the context for the layer sweep.
    const paging::AppendSlot slot = m_seqmgr->reserve_append_slot(internal);
    m_append_page = slot.page;
    m_append_slot = slot.slot;
    m_seq_len     = m_seqmgr->length(internal);          // == pos + 1
    m_block_table = m_seqmgr->device_block_table(internal);
    m_engine_seq  = seq;
    m_active      = internal;
    m_batch_size  = 0;   // a single-token step supersedes any latched batch
}

void PagedKVManager::attention_decode(int layer_idx, int pos,
                                      float* d_Q, float* d_K, float* d_V, float* d_O) {
    if (m_active < 0)
        throw std::runtime_error(
            "PagedKVManager::attention_decode called without a preceding prepare_decode_step");

    if (m_append_page < 0 || pos != m_seq_len - 1)
        throw std::logic_error("decode range differs from reserved KV");
    reads.original(m_seqmgr->k_pool(), m_engine_seq, layer_idx, decoder(m_engine_seq).step(),
                   pos, 1, m_seq_len, m_seqmgr->layer_is_offloaded(layer_idx)
                       ? kv::Residency::Ram : kv::Residency::Vram);

    // RoPE in place on this layer's freshly projected Q and K. GLM-4 pairs
    // adjacent channels over a partial span and takes both buffers in one launch;
    // every other family is the full-head rotate_half pair of launches.
    if (m_rope_interleaved) {
        launch_rope_interleaved_partial_inplace(
            d_Q, d_K, pos,
            static_cast<size_t>(m_num_q_heads), static_cast<size_t>(m_num_kv_heads),
            static_cast<size_t>(m_head_dim), static_cast<size_t>(m_rotary_dim),
            m_rope_theta, rope_scaling_from(m_config));
    } else {
        launch_rope_inplace(d_Q, pos, m_num_q_heads,  m_head_dim, m_rope_theta, rope_scaling_from(m_config));
        launch_rope_inplace(d_K, pos, m_num_kv_heads, m_head_dim, m_rope_theta, rope_scaling_from(m_config));
    }

    // KV-offloaded layer: fault its live pages back from the pinned host mirror
    // into its device staging slab BEFORE the append/attention read it (no-op for
    // resident layers). Same stream as the kernels below => correctly ordered.
    m_seqmgr->stage_in_layer(layer_idx, m_active);

    paging::kv_t* k_pool = m_seqmgr->layer_k_pool(layer_idx);
    paging::kv_t* v_pool = m_seqmgr->layer_v_pool(layer_idx);

    // Scatter the rotated K / raw V for this token into the resolved page slot.
    launch_paged_kv_append(d_K, d_V, k_pool, v_pool,
                           m_append_page, m_append_slot, m_num_kv_heads, m_head_dim);

    // Exact attention over the sequence prefix via the block table.
    launch_paged_flash_attention_decode(d_Q, k_pool, v_pool, d_O, m_block_table,
                                        m_seq_len, m_num_q_heads, m_num_kv_heads, m_head_dim);

    // Spill the page just written back to the host mirror so it survives the
    // staging slab being reused by the next offloaded layer (no-op if resident).
    m_seqmgr->spill_out_page(layer_idx, m_append_page);
}

// Batched prefill: reserve a whole chunk of append slots at once,
// then RoPE + scatter-append + paged-flash-attention over all num_tokens query
// rows in one launch each. The single-token decode path (prepare_decode_step +
// attention_decode) is the num_tokens == 1 specialization; this is its widening
// for prompt prefill / speculative verification.
void PagedKVManager::prepare_prefill_step(SeqId seq, int start_pos, int num_tokens) {
    if (num_tokens <= 0)
        throw std::invalid_argument("PagedKVManager::prepare_prefill_step: num_tokens must be > 0");
    const paging::SeqId internal = internal_id(seq);
    ensure_resident(internal);

    // Position-addressed, exactly like prepare_decode_step: writing at start_pos
    // invalidates everything from start_pos on. start_pos <= length is legal
    // (re-prefill / divergent retokenization); reconcile by truncating the stale
    // tail so the reservations below land at start_pos. Only a forward gap errors.
    const int len = m_seqmgr->length(internal);
    if (start_pos > len)
        throw std::runtime_error(
            "PagedKVManager: prefill start_pos " + std::to_string(start_pos) +
            " skips past sequence length " + std::to_string(len) + " (KV gap)");
    if (start_pos < len)
        m_seqmgr->rewind(internal, start_pos);

    // Reserve one physical slot per token of the chunk (CoW-ing the boundary page
    // on the first reservation if it is fork-shared, allocating fresh pages after).
    for (int t = 0; t < num_tokens; ++t)
        m_seqmgr->reserve_append_slot(internal);

    m_seq_len     = m_seqmgr->length(internal);          // == start_pos + num_tokens
    m_block_table = m_seqmgr->device_block_table(internal);
    m_engine_seq  = seq;
    m_active      = internal;
    m_batch_size  = 0;   // a prefill step supersedes any latched batch
    // The per-token append slot latches are meaningless for a chunk; the batched
    // append resolves each token's slot through the block table itself.
    m_prefill_start = start_pos;
    m_append_page = -1;
    m_append_slot = -1;
}

void PagedKVManager::attention_prefill(int layer_idx, int start_pos, int num_tokens,
                                       float* d_Q, float* d_K, float* d_V, float* d_O) {
    if (m_active < 0)
        throw std::runtime_error(
            "PagedKVManager::attention_prefill called without a preceding prepare_prefill_step");

    if (m_append_page >= 0 || start_pos != m_prefill_start)
        throw std::logic_error("prefill range differs from reserved KV");
    const auto step = decoder(m_engine_seq).step();
    reads.original(m_seqmgr->k_pool(), m_engine_seq, layer_idx,
                   step == kv::Step::Decode ? kv::Step::Prefill : step,
                   start_pos, num_tokens, m_seq_len, m_seqmgr->layer_is_offloaded(layer_idx)
                       ? kv::Residency::Ram : kv::Residency::Vram);

    // Batched RoPE over all num_tokens rows: row t rotates for position start_pos+t.
    // Same pairing split as attention_decode -- prefill and decode MUST rotate
    // identically or the cached keys disagree with the queries that read them.
    if (m_rope_interleaved) {
        launch_rope_interleaved_partial_inplace_batched(
            d_Q, start_pos, static_cast<size_t>(num_tokens),
            static_cast<size_t>(m_num_q_heads),  static_cast<size_t>(m_head_dim),
            static_cast<size_t>(m_rotary_dim), m_rope_theta, rope_scaling_from(m_config));
        launch_rope_interleaved_partial_inplace_batched(
            d_K, start_pos, static_cast<size_t>(num_tokens),
            static_cast<size_t>(m_num_kv_heads), static_cast<size_t>(m_head_dim),
            static_cast<size_t>(m_rotary_dim), m_rope_theta, rope_scaling_from(m_config));
    } else {
        launch_rope_inplace_batched(d_Q, start_pos, num_tokens, m_num_q_heads,  m_head_dim, m_rope_theta, rope_scaling_from(m_config));
        launch_rope_inplace_batched(d_K, start_pos, num_tokens, m_num_kv_heads, m_head_dim, m_rope_theta, rope_scaling_from(m_config));
    }

    // Fault the layer's live pages in from the host mirror (no-op if resident).
    m_seqmgr->stage_in_layer(layer_idx, m_active);

    paging::kv_t* k_pool = m_seqmgr->layer_k_pool(layer_idx);
    paging::kv_t* v_pool = m_seqmgr->layer_v_pool(layer_idx);

    // Scatter all num_tokens rotated-K / raw-V rows into their page slots at once.
    launch_paged_kv_append_batched(d_K, d_V, k_pool, v_pool, m_block_table,
                                   start_pos, num_tokens, m_num_kv_heads, m_head_dim);

    // Exact causal attention: the num_tokens query rows occupy [start_pos, seq_len)
    // and each attends over its own prefix through the block table.
    launch_paged_flash_attention_prefill(d_Q, k_pool, v_pool, d_O, m_block_table,
                                         m_seq_len, num_tokens, m_num_q_heads,
                                         m_num_kv_heads, m_head_dim);

    // Spill every page the chunk touched back to the host mirror (no-op if resident).
    const int first_block = start_pos / paging::PAGE_SIZE;
    const int last_block  = (m_seq_len - 1) / paging::PAGE_SIZE;
    for (int b = first_block; b <= last_block; ++b)
        m_seqmgr->spill_out_page(layer_idx, m_seqmgr->block_page(m_active, b));
}

// ============================================================================
// TRUE-batch decode: resolve every sequence's append slot + stage the per-
// sequence device arrays (block tables, seq_lens, positions, page/slot), then
// run batched RoPE + append + paged-flash decode. The single-token decode path
// (prepare_decode_step + attention_decode) is the batch_size == 1 specialization
// over ONE sequence; this widens it across INDEPENDENT sequences, each with its
// own block table / length / position.
// ============================================================================
void PagedKVManager::prepare_decode_batch(const SeqId* seqs, const int* positions,
                                          int batch_size) {
    if (batch_size <= 0)
        throw std::invalid_argument("PagedKVManager::prepare_decode_batch: batch_size must be > 0");
    // KV offloading across a batch (staging each sequence's pages into a shared
    // slab per layer) is not implemented; batched decode requires all resident.
    if (m_seqmgr->num_gpu_layers() < static_cast<int>(m_config.num_layers))
        throw std::runtime_error(
            "PagedKVManager::prepare_decode_batch: batched decode requires all layers "
            "resident (KV offloading is single-sequence only)");
    // The multi-sequence RoPE kernel (launch_batched_rope, per-row positions) has
    // no interleaved partial variant, so a GLM-4 batch would rotate with the wrong
    // pairing and silently poison every cached key. Capability gating, not a TODO.
    if (m_rope_interleaved)
        throw std::runtime_error(
            "PagedKVManager::prepare_decode_batch: this model uses interleaved partial "
            "RoPE (GLM-4), for which the true-batch decode path has no rotation kernel; "
            "decode the sequences one at a time via forward_status");

    // A batch supersedes any latched single-token context; drop it so a stray
    // attention_decode cannot consume a block table this step is about to rebuild.
    m_active      = -1;
    m_block_table = nullptr;

    // (Re)size the host staging + device mirror arrays to fit this batch.
    m_batch_sequences.assign(seqs, seqs + batch_size);
    m_batch_internal.resize(batch_size);
    m_h_batch_seq_lens.resize(batch_size);
    m_h_batch_positions.resize(batch_size);
    m_h_batch_pages.resize(batch_size);
    m_h_batch_slots.resize(batch_size);
    m_h_batch_block_tables.assign((size_t)batch_size * m_max_blocks, 0);

    auto ensure = [](DeviceBuffer<int32_t>& buf, size_t n) {
        if (buf.count() < n) buf.allocate(n);
    };
    ensure(m_d_batch_seq_lens,     batch_size);
    ensure(m_d_batch_positions,    batch_size);
    ensure(m_d_batch_pages,        batch_size);
    ensure(m_d_batch_slots,        batch_size);
    ensure(m_d_batch_block_tables, (size_t)batch_size * m_max_blocks);

    for (int b = 0; b < batch_size; ++b) {
        const paging::SeqId internal = internal_id(seqs[b]);
        ensure_resident(internal);
        m_batch_internal[b] = internal;

        // Position-addressed, exactly like prepare_decode_step: re-decoding an
        // existing position reconciles by truncating the stale tail; only a
        // forward gap (pos beyond the end) is a real error.
        const int pos = positions[b];
        const int len = m_seqmgr->length(internal);
        if (pos > len)
            throw std::runtime_error(
                "PagedKVManager::prepare_decode_batch: decode pos " + std::to_string(pos) +
                " skips past sequence " + std::to_string(seqs[b]) + " length " +
                std::to_string(len) + " (KV gap)");
        if (pos < len)
            m_seqmgr->rewind(internal, pos);

        // Resolve this sequence's physical append slot (CoW-ing the boundary page
        // if it is fork-shared -- sibling ToT branches share pages until first
        // write, and each sibling gets its own copy here).
        const paging::AppendSlot slot = m_seqmgr->reserve_append_slot(internal);
        m_h_batch_pages[b]     = slot.page;
        m_h_batch_slots[b]     = slot.slot;
        m_h_batch_positions[b] = pos;
        m_h_batch_seq_lens[b]  = m_seqmgr->length(internal);   // == pos + 1

        // Flatten this sequence's block table into row b. The batched attention
        // kernel reads ceil(seq_len/PAGE_SIZE) entries of the row (<= num_blocks).
        const int nb = m_seqmgr->num_blocks(internal);
        int32_t* row = m_h_batch_block_tables.data() + (size_t)b * m_max_blocks;
        for (int i = 0; i < nb; ++i) row[i] = m_seqmgr->block_page(internal, i);
    }

    // Upload the staged arrays. Default stream: ordered AFTER any CoW page copies
    // reserve_append_slot enqueued above and BEFORE the layer-sweep kernels.
    CUDA_CHECK_THROW(cudaMemcpy(m_d_batch_seq_lens, m_h_batch_seq_lens.data(),
                                batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_THROW(cudaMemcpy(m_d_batch_positions, m_h_batch_positions.data(),
                                batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_THROW(cudaMemcpy(m_d_batch_pages, m_h_batch_pages.data(),
                                batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_THROW(cudaMemcpy(m_d_batch_slots, m_h_batch_slots.data(),
                                batch_size * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_THROW(cudaMemcpy(m_d_batch_block_tables, m_h_batch_block_tables.data(),
                                (size_t)batch_size * m_max_blocks * sizeof(int32_t),
                                cudaMemcpyHostToDevice));
    m_batch_size = batch_size;
}

void PagedKVManager::attention_decode_batch(int layer_idx, int batch_size,
                                            float* d_Q, float* d_K, float* d_V, float* d_O) {
    if (m_batch_size <= 0 || batch_size != m_batch_size)
        throw std::runtime_error(
            "PagedKVManager::attention_decode_batch called without a matching "
            "prepare_decode_batch");

    for (int b = 0; b < batch_size; ++b)
        reads.original(m_seqmgr->k_pool(), m_batch_sequences[b], layer_idx, kv::Step::Decode,
                       m_h_batch_positions[b], 1, m_h_batch_seq_lens[b], kv::Residency::Vram);

    // Batched RoPE in place: each query/key row rotates for its OWN position.
    launch_batched_rope(d_Q, m_d_batch_positions, batch_size, m_num_q_heads,  m_head_dim, m_rope_theta, rope_scaling_from(m_config));
    launch_batched_rope(d_K, m_d_batch_positions, batch_size, m_num_kv_heads, m_head_dim, m_rope_theta, rope_scaling_from(m_config));

    // All layers resident (enforced in prepare_decode_batch), so the pools are
    // the layer's own device slabs -- no stage-in / spill round-trip.
    paging::kv_t* k_pool = m_seqmgr->layer_k_pool(layer_idx);
    paging::kv_t* v_pool = m_seqmgr->layer_v_pool(layer_idx);

    // Scatter each sequence's rotated K / raw V into its resolved (page, slot).
    launch_paged_kv_append_batched_seqs(d_K, d_V, k_pool, v_pool,
                                        m_d_batch_pages, m_d_batch_slots, batch_size,
                                        m_num_kv_heads, m_head_dim);

    // Exact per-sequence causal attention over each block table (blockIdx.z=batch).
    launch_batched_paged_flash_attention_decode(
        d_Q, k_pool, v_pool, d_O, m_d_batch_block_tables, m_d_batch_seq_lens,
        batch_size, m_max_blocks, m_num_q_heads, m_num_kv_heads, m_head_dim);
}

void* PagedKVManager::get_layer_k_ptr(int layer_idx) {
    return static_cast<void*>(m_seqmgr->layer_k_pool(layer_idx));
}
void* PagedKVManager::get_layer_v_ptr(int layer_idx) {
    return static_cast<void*>(m_seqmgr->layer_v_pool(layer_idx));
}

SeqId PagedKVManager::bind_external(paging::SeqId internal) {
    const SeqId engine_seq = m_next_external--;
    states.emplace(engine_seq, kv::DecoderState(m_seqmgr->length(internal)));
    m_id_map.emplace(engine_seq, internal);
    m_residency[internal] = SeqResidency::Resident;
    return engine_seq;
}

void PagedKVManager::unbind_external(SeqId engine_seq) {
    auto it = m_id_map.find(engine_seq);
    if (it == m_id_map.end())
        throw std::runtime_error("PagedKVManager::unbind_external: unknown id " +
                                 std::to_string(engine_seq));
    // Invalidate the latched per-token context if it points at this sequence:
    // its block table upload must not be consumed by a later layer sweep.
    if (m_active == it->second) {
        m_active      = -1;
        m_block_table = nullptr;
    }
    states.erase(it->first);
    m_residency.erase(it->second);
    m_id_map.erase(it);
}

void PagedKVManager::fork(SeqId parent, SeqId child) {
    if (child < 0)
        throw std::runtime_error("PagedKVManager::fork: child sequence id " +
                                 std::to_string(child) +
                                 " is in the reserved external range (must be >= 0)");
    if (m_id_map.count(child))
        throw std::runtime_error("PagedKVManager::fork: child sequence id " +
                                 std::to_string(child) + " already exists");
    const paging::SeqId child_internal = m_seqmgr->fork(internal_id(parent));
    states.emplace(child, decoder(parent));
    m_id_map[child] = child_internal;
    m_residency[child_internal] = SeqResidency::Resident;
}

int PagedKVManager::truncate_sequence(SeqId seq, size_t keep_tokens) {
    const paging::SeqId internal = internal_id(seq);
    ensure_resident(internal);

    const int len = m_seqmgr->length(internal);
    if (keep_tokens > static_cast<size_t>(len))
        throw std::invalid_argument(
            "PagedKVManager::truncate_sequence: keep_tokens " +
            std::to_string(keep_tokens) + " exceeds sequence length " +
            std::to_string(len) + " (truncation never grows a sequence)");

    // The latched context (block table upload, seq_len, append slot) belongs
    // to a layer sweep over the PRE-truncation state; drop it so a stale
    // attention_decode cannot read pages this truncation is about to free.
    if (m_active == internal) {
        m_active      = -1;
        m_block_table = nullptr;
    }
    decoder(seq).truncate(static_cast<int>(keep_tokens));
    return m_seqmgr->truncate(internal, static_cast<int>(keep_tokens));
}

void PagedKVManager::rewind(SeqId seq, int target_pos) {
    const paging::SeqId internal = internal_id(seq);
    if (m_active == internal) {
        m_active      = -1;
        m_block_table = nullptr;
    }
    // rewind keeps its historical lenient contract (target >= length no-ops),
    // unlike truncate_sequence which rejects forward "truncation".
    decoder(seq).truncate(target_pos);
    m_seqmgr->truncate(internal, target_pos);
}

void PagedKVManager::release_sequence(SeqId seq) {
    // Only caller-assigned fork ids (>= 0) are released here. The reserved
    // negative range is the prefix-cache substrate's: its sequences are torn
    // down by PrefixCacheManager::release() (unpin + unlock + destroy), and
    // this adapter only ever unbind_external()s their mapping.
    if (seq < 0)
        throw std::runtime_error("PagedKVManager::release_sequence: id " +
                                 std::to_string(seq) +
                                 " is in the reserved external range (use "
                                 "unbind_external + PrefixCacheManager::release)");
    auto it = m_id_map.find(seq);
    if (it == m_id_map.end())
        throw std::runtime_error("PagedKVManager::release_sequence: unknown id " +
                                 std::to_string(seq));
    // Drop the latched per-token context if it names this sequence: its staged
    // block table must not be consumed by a later layer sweep after the pages
    // it references are handed back to the allocator (same guard as truncate /
    // unbind_external).
    if (m_active == it->second) {
        m_active      = -1;
        m_block_table = nullptr;
    }
    // destroy_sequence decrefs every page this block table held (last-reference
    // pages free; fork-/tree-shared pages just lose this ref) and erases the
    // internal sequence -- so the id is free for a future fork() into it.
    m_seqmgr->destroy_sequence(it->second);
    states.erase(it->first);
    m_residency.erase(it->second);
    m_id_map.erase(it);
}

} // namespace blackwell

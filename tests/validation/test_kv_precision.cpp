#include <gtest/gtest.h>
#include "common/cuda_test_utils.h"
#include "kv_cache/paged_kv_manager.h"
#include "paging/kv_branch_serializer.h"
#include <array>
#include <filesystem>
#include <chrono>

namespace {
using namespace blackwell::kv;
using blackwell::PagedKVManager;
using blackwell::paging::PAGE_SIZE;
using KvPrecision = test_utils::CudaTest;

TEST_F(KvPrecision, PublicationRequiresCompletionAndExactContinuation) {
    DecoderState d;
    d.begin(0, 16, Step::Prefill);
    EXPECT_EQ(d.exact_end(), 0);
    d.complete();
    EXPECT_EQ(d.published(), 0);
    EXPECT_THROW(d.begin(16, 1, Step::Decode), std::runtime_error);
    d.begin(16, 1, Step::FinalPrefill);
    d.complete();
    EXPECT_EQ(d.published(), 17);
    d.begin(17, 1, Step::Decode);
    d.complete();
    d.begin(18, 5, Step::FinalPrefill);
    EXPECT_THROW(d.begin(23, 1, Step::Decode), std::runtime_error);
    d.complete();
    EXPECT_EQ(d.published(), 23);
    EXPECT_THROW(d.begin(20, 1, Step::FinalPrefill, true), std::runtime_error);
    EXPECT_THROW(d.begin(24, 1, Step::FinalPrefill), std::runtime_error);
}

constexpr int D = 64;
ModelConfig model() {
    ModelConfig m{};
    m.num_layers = m.num_key_value_heads = m.num_attention_heads = 1;
    m.head_dim = m.rotary_dim = D;
    m.rope_theta = 10000;
    return m;
}

// The first value survives every page boundary. The last must have no effect
// on any preceding query. Check every row against an independent uniform mean
// and verify the actual FP32 backing bytes, including values off the BF16 grid.
TEST_F(KvPrecision, EveryCausalRowAcrossChunksAndResidencies) {
    constexpr int N = 67;
    const auto cfg = model();
    std::vector<float> reference;
    for (int gpu : {1, 0}) for (int width : {N, 1, 7, 16, 31, 64}) {
        SCOPED_TRACE(::testing::Message() << gpu << " resident, chunk " << width);
        PagedKVManager mgr(cfg, N, gpu);
        auto& state = mgr.decoder(0);
        std::vector<float> v(N * D, 0.f), zeros(N * D, 0.f), got;
        auto k = test_utils::random_normal(N * D, 44);
        v[0] = 67.00037f;
        v[(N - 1) * D] = -55.11111f;
        for (int t = 0; t < N; ++t) v[t * D + 1] = 1.00001f + t * 0.00001f;
        CudaVector<float> dq(N * D), dk(N * D), dv(N * D), out(N * D);
        dq.upload(zeros);
        dk.upload(k);
        dv.upload(v);
        int seen = 0;
        mgr.reads.observer = [&](const Read& r) {
            EXPECT_EQ(r.precision, Precision::OriginalFP32);
            EXPECT_EQ(r.backing, gpu ? Residency::Vram : Residency::Ram);
            EXPECT_EQ(r.first_query, seen);
            EXPECT_EQ(r.history_end, seen + r.query_count);
            EXPECT_NE(r.step, Step::Decode);
            seen = r.history_end;
        };
        for (int pos = 0; pos < N; pos += width) {
            const int n = std::min(N - pos, width);
            state.begin(pos, n, pos + n == N ? Step::FinalPrefill : Step::Prefill);
            const int off = pos * D;
            mgr.prepare_prefill_step(0, pos, n);
            mgr.attention_prefill(0, pos, n, dq + off, dk + off, dv + off, out + off);
            state.complete();
        }
        out.download(got);
        dk.download(k); // post-RoPE, the exact source of the append
        EXPECT_EQ(seen, N);
        EXPECT_EQ(mgr.reads.violations, 0u);
        EXPECT_EQ(state.published(), N);
        if (reference.empty()) reference = got;
        EXPECT_EQ(got, reference);
        for (int t = 0; t < N; ++t) {
            const float mean = (v[0] + (t == N - 1 ? v[t * D] : 0.f)) / (t + 1);
            EXPECT_EQ(got[t * D], __bfloat162float(__float2bfloat16(mean))) << t;
        }
        auto& sm = mgr.sequence_manager();
        for (int b = 0; b < sm.num_blocks(0); ++b) {
            std::vector<float> pk(PAGE_SIZE * D), pv(PAGE_SIZE * D);
            sm.read_page(0, sm.block_page(0, b), pk.data(), pv.data());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const int start = b * PAGE_SIZE * D;
            const size_t bytes = std::min(PAGE_SIZE * D, N * D - start) * sizeof(float);
            EXPECT_EQ(std::memcmp(pk.data(), k.data() + start, bytes), 0);
            EXPECT_EQ(std::memcmp(pv.data(), v.data() + start, bytes), 0);
        }
        EXPECT_THROW(mgr.pin_original(0, 0, N / PAGE_SIZE), std::logic_error);
    }
}

TEST_F(KvPrecision, FullPagePinForcesCopyOnWriteDuringCancellation) {
    const auto cfg = model();
    for (int gpu : {0, 1}) {
        PagedKVManager mgr(cfg, 48, gpu);
        auto& sm = mgr.sequence_manager();
        CudaVector<float> q(16 * D), k(16 * D), v(16 * D), o(16 * D);
        q.upload(std::vector<float>(16 * D, 0));
        k.upload(std::vector<float>(16 * D, 1));
        v.upload(std::vector<float>(16 * D, 3.14159f));
        auto& state = mgr.decoder(0);
        state.begin(0, 16, Step::Prefill);
        mgr.prepare_prefill_step(0, 0, 16);
        EXPECT_THROW(mgr.pin_original(0, 0, 0), std::logic_error);
        mgr.attention_prefill(0, 0, 16, q, k, v, o);
        state.complete();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto old = sm.block_page(0, 0);
        auto page = mgr.pin_original(0, 0, 0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        DeferredPages jobs(256);
        EXPECT_FALSE(jobs.try_schedule(page, 256, false));
        EXPECT_FALSE(jobs.try_schedule(page, 257, true));
        const auto* ticket = jobs.try_schedule(page, 256, true);
        ASSERT_NE(ticket, nullptr);
        jobs.cancel_all();
        EXPECT_TRUE(ticket->cancelled);
        EXPECT_EQ(jobs.reserved(), 256u);
        Read query{0, 0, Step::Prefill, 16, 1, 17};
        {
            auto reader = acquire(page, true, query, mgr.reads);
            page.original.reset();
            mgr.truncate_sequence(0, 4);
            state.begin(4, 12, Step::FinalPrefill);
            mgr.prepare_prefill_step(0, 4, 12);
            v.upload(std::vector<float>(16 * D, -1));
            mgr.attention_prefill(0, 4, 12, q, k, v, o);
            state.complete();
            EXPECT_NE(sm.block_page(0, 0), old);
            EXPECT_NE(mgr.pin_original(0, 0, 0).key.version, page.key.version);
            EXPECT_FALSE(jobs.retire(ticket, page));
            EXPECT_EQ(jobs.reserved(), 0u);
            EXPECT_EQ(sm.page_ref_count(old), 1);
            float last = 0;
            ASSERT_EQ(cudaMemcpy(&last, static_cast<const float*>(reader.values) + 15 * D,
                                 sizeof(float), cudaMemcpyDefault), cudaSuccess);
            EXPECT_EQ(last, 3.14159f);
        }
        EXPECT_EQ(sm.page_ref_count(old), 0);
    }
}

TEST_F(KvPrecision, SerializedPrefixesRequireOriginalDtype) {
    using namespace blackwell::paging;
    SequenceManager sm(2, 1, D, 3, 3, 1);
    KVBranchSerializer store(sm, 123);
    const auto path = std::filesystem::temp_directory_path() /
        ("kv_precision_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bkv");
    const auto p = sm.allocate_raw_page();
    const auto k = test_utils::random_normal(sm.page_elems(), 21);
    const auto v = test_utils::random_normal(sm.page_elems(), 22);
    for (int l = 0; l < 2; ++l) sm.write_page(l, p, k.data(), v.data());
    std::vector<TokenId> tokens(PAGE_SIZE, 5);
    store.dump(path.string(), tokens.data(), PAGE_SIZE, {p});
    const auto restored = store.load(path.string());
    ASSERT_EQ(restored.pages.size(), 1u);
    std::vector<float> a(k.size()), b(v.size());
    for (int l = 0; l < 2; ++l) {
        sm.read_page(l, restored.pages[0], a.data(), b.data());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(a, k);
        EXPECT_EQ(b, v);
    }
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        const uint32_t old_bf16 = 0;
        f.seekp(offsetof(BkvHeader, dtype));
        f.write(reinterpret_cast<const char*>(&old_bf16), sizeof(old_bf16));
        ASSERT_TRUE(f.good());
    }
    EXPECT_THROW(store.load(path.string()), std::runtime_error);
    std::filesystem::remove(path);
    sm.release_page(p);
    sm.release_page(restored.pages[0]);
}

Representation fake(Precision precision, Residency where) {
    auto owner = std::make_shared<std::array<float, 2>>();
    return {precision, where, owner, owner->data(), owner->data() + 1, sizeof(*owner),
            precision == Precision::Compressed ? 42u : 0u};
}

TEST_F(KvPrecision, SelectedBlocksStayOrderedAndPrefillRejectsLossySources) {
    ReadAudit audit;
    Read r{0, 0, Step::FinalPrefill, 96, 1, 97};
    DeferredPages jobs(128);
    std::vector<Page> pages;
    for (int i = 0; i < 6; ++i)
        pages.push_back({{0, 0, i, 1}, fake(Precision::OriginalFP32, Residency::Ram)});
    auto compressed = fake(Precision::Compressed, Residency::Vram);
    const auto* stale = jobs.try_schedule(pages[4], 64, true);
    Page replaced{{0, 0, 4, 2}, *pages[4].original};
    EXPECT_FALSE(jobs.retire(stale, replaced, compressed));
    const auto* ticket = jobs.try_schedule(pages[4], 64, true);
    ASSERT_TRUE(jobs.retire(ticket, pages[4], compressed));
    // Stand-in for a model indexer: noncontiguous, nonmonotone, includes block 0.
    const std::vector<int> selected{4, 0, 2};
    std::vector<int> visited;
    audit.observer = [&](const Read& read) { visited.push_back(read.block); };
    EXPECT_THROW(acquire_selected(pages, selected, PAGE_SIZE / 2, r, audit), std::runtime_error);
    const auto chosen = acquire_selected(pages, selected, PAGE_SIZE, r, audit);
    EXPECT_EQ(visited, selected);
    ASSERT_EQ(chosen.size(), selected.size());
    for (size_t j = 0; j < selected.size(); ++j)
        EXPECT_EQ(chosen[j].values, pages[selected[j]].original->values);
    r.step = Step::Decode;
    EXPECT_EQ(acquire(pages[4], true, r, audit).values, compressed.values);
    EXPECT_EQ(acquire(pages[4], false, r, audit).values, pages[4].original->values);
    EXPECT_EQ(acquire(pages[0], true, r, audit).precision, Precision::OriginalFP32);
    r.step = Step::Prefill;
    pages[3].original.reset();  // even an unselected block must remain available
    EXPECT_THROW(acquire_selected(pages, selected, PAGE_SIZE, r, audit), std::runtime_error);
    pages[4].original.reset();
    EXPECT_THROW(acquire(pages[4], true, r, audit), std::runtime_error);
    for (auto bad : {Precision::Reconstructed, Precision::Compressed}) {
        pages[4].original = fake(bad, Residency::Ram);
        EXPECT_THROW(acquire(pages[4], true, r, audit), std::logic_error);
    }
    EXPECT_EQ(audit.violations, 2u);
    r.step = Step::Decode;
    EXPECT_THROW(acquire(pages[4], false, r, audit), std::logic_error);
}
} // namespace

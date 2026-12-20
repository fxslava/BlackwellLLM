// Validation for the GPU<->CPU offloading substrate: the pinned host pool and
// the event-ordered double-buffer handshake used by VRAMArena's layer
// streaming. No model checkpoint is required; these tests exercise the memory
// routing protocol itself (pinned allocations, non-blocking transfer stream,
// retire/ready event ordering, strided KV column spills).
#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cstring>
#include <vector>

#include "memory_pool.h"
#include "common.h"

TEST(PinnedHostPool, ReserveAllocateAlignment) {
    PinnedHostPool pool(1 << 20);
    ASSERT_NE(pool.base(), nullptr);
    EXPECT_EQ(pool.capacity(), size_t(1) << 20);

    void* a = pool.allocate(3);   // deliberately unaligned size
    void* b = pool.allocate(64);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a) % 16, 0u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(b) % 16, 0u);
    // 3 bytes round up to a 16-byte bump
    EXPECT_EQ(static_cast<uint8_t*>(b) - static_cast<uint8_t*>(a), 16);

    // The memory must be genuinely page-locked: cudaHostGetDevicePointer-level
    // checks are platform-dependent, but cudaPointerGetAttributes must classify
    // it as host-registered.
    cudaPointerAttributes attr{};
    CUDA_CHECK(cudaPointerGetAttributes(&attr, a));
    EXPECT_EQ(attr.type, cudaMemoryTypeHost);
}

TEST(PinnedHostPool, ExhaustionAndDoubleReserveThrow) {
    PinnedHostPool pool(256);
    EXPECT_THROW(pool.allocate(512), std::bad_alloc);
    EXPECT_THROW(pool.reserve(128), std::logic_error);

    void* p = pool.allocate(256); // exact fit still succeeds
    EXPECT_NE(p, nullptr);
    EXPECT_THROW(pool.allocate(1), std::bad_alloc);
}

TEST(PinnedHostPool, AsyncRoundTripOnNonBlockingStream) {
    constexpr size_t kFloats = 1 << 16;
    PinnedHostPool pool(2 * kFloats * sizeof(float));
    auto* h_src = static_cast<float*>(pool.allocate(kFloats * sizeof(float)));
    auto* h_dst = static_cast<float*>(pool.allocate(kFloats * sizeof(float)));
    for (size_t i = 0; i < kFloats; ++i) h_src[i] = static_cast<float>(i % 977) * 0.5f;
    std::memset(h_dst, 0, kFloats * sizeof(float));

    CudaVector<float> d_buf(kFloats);

    cudaStream_t transfer = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaMemcpyAsync(d_buf.d_ptr, h_src, kFloats * sizeof(float),
                               cudaMemcpyHostToDevice, transfer));
    CUDA_CHECK(cudaMemcpyAsync(h_dst, d_buf.d_ptr, kFloats * sizeof(float),
                               cudaMemcpyDeviceToHost, transfer));
    CUDA_CHECK(cudaStreamSynchronize(transfer));
    CUDA_CHECK(cudaStreamDestroy(transfer));

    EXPECT_EQ(std::memcmp(h_src, h_dst, kFloats * sizeof(float)), 0);
}

// Replays VRAMArena's weight-slot protocol: transfer stream stages "layer" i+1
// into slot (i+1)%2 while the legacy stream consumes slot i%2, ordered solely
// by ev_retire / ev_ready. Any handshake bug shows up as a torn or stale layer
// pattern in the per-layer outputs.
TEST(AsyncOffload, PingPongDoubleBufferConsistency) {
    constexpr int    kLayers     = 8;
    constexpr size_t kLayerFloats = 1 << 15;
    constexpr size_t kLayerBytes  = kLayerFloats * sizeof(float);

    PinnedHostPool pool((kLayers + kLayers) * kLayerBytes);
    float* h_layers[kLayers];
    for (int l = 0; l < kLayers; ++l) {
        h_layers[l] = static_cast<float*>(pool.allocate(kLayerBytes));
        for (size_t i = 0; i < kLayerFloats; ++i)
            h_layers[l][i] = static_cast<float>(l * 1000) + static_cast<float>(i % 251);
    }
    float* h_out[kLayers];
    for (int l = 0; l < kLayers; ++l) {
        h_out[l] = static_cast<float*>(pool.allocate(kLayerBytes));
        std::memset(h_out[l], 0, kLayerBytes);
    }

    CudaVector<float> d_slot0(kLayerFloats), d_slot1(kLayerFloats);
    float* d_slots[2] = {d_slot0.d_ptr, d_slot1.d_ptr};
    CudaVector<float> d_consume(kLayerFloats); // stand-in for compute reading the slot

    cudaStream_t transfer = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    cudaEvent_t ev_ready[2], ev_retire[2];
    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_ready[s],  cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_retire[s], cudaEventDisableTiming));
    }

    auto stage = [&](int layer) {
        const int s = layer % 2;
        // Compute work consuming the slot's previous occupant is already
        // enqueued on stream 0; do not overwrite before it drains.
        CUDA_CHECK(cudaEventRecord(ev_retire[s], 0));
        CUDA_CHECK(cudaStreamWaitEvent(transfer, ev_retire[s], 0));
        CUDA_CHECK(cudaMemcpyAsync(d_slots[s], h_layers[layer], kLayerBytes,
                                   cudaMemcpyHostToDevice, transfer));
        CUDA_CHECK(cudaEventRecord(ev_ready[s], transfer));
    };

    stage(0); // cold start
    for (int l = 0; l < kLayers; ++l) {
        const int s = l % 2;
        if (l + 1 < kLayers) stage(l + 1); // prefetch next layer concurrently

        // "Compute" on the legacy stream: wait for staging, read the slot
        // through a device-side hop, push the result back to pinned host.
        CUDA_CHECK(cudaStreamWaitEvent(0, ev_ready[s], 0));
        CUDA_CHECK(cudaMemcpyAsync(d_consume.d_ptr, d_slots[s], kLayerBytes,
                                   cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(h_out[l], d_consume.d_ptr, kLayerBytes,
                                   cudaMemcpyDeviceToHost, 0));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    for (int l = 0; l < kLayers; ++l)
        ASSERT_EQ(std::memcmp(h_out[l], h_layers[l], kLayerBytes), 0)
            << "Slot handshake corrupted layer " << l;

    for (int s = 0; s < 2; ++s) {
        CUDA_CHECK(cudaEventDestroy(ev_ready[s]));
        CUDA_CHECK(cudaEventDestroy(ev_retire[s]));
    }
    CUDA_CHECK(cudaStreamDestroy(transfer));
}

// The KV spill path copies one token column out of the strided
// [kv_heads, max_seq_len, head_dim] layout with cudaMemcpy2DAsync; verify the
// strided geometry (the exact call VRAMArena::commit_layer_kv makes).
TEST(AsyncOffload, StridedKvColumnSpill) {
    constexpr size_t kHeads = 4, kMaxSeq = 64, kHeadDim = 32;
    constexpr size_t kTotal = kHeads * kMaxSeq * kHeadDim;
    constexpr int    kPos = 17;

    std::vector<float> h_init(kTotal);
    for (size_t i = 0; i < kTotal; ++i) h_init[i] = static_cast<float>(i);

    CudaVector<float> d_cache(kTotal);
    d_cache.upload(h_init);

    PinnedHostPool pool(kTotal * sizeof(float));
    auto* h_mirror = static_cast<float*>(pool.allocate(kTotal * sizeof(float)));
    std::memset(h_mirror, 0, kTotal * sizeof(float));

    cudaStream_t transfer = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));

    const size_t pitch = kMaxSeq * kHeadDim * sizeof(float);
    const size_t col   = static_cast<size_t>(kPos) * kHeadDim;
    CUDA_CHECK(cudaMemcpy2DAsync(h_mirror + col, pitch, d_cache.d_ptr + col, pitch,
                                 kHeadDim * sizeof(float), kHeads,
                                 cudaMemcpyDeviceToHost, transfer));
    CUDA_CHECK(cudaStreamSynchronize(transfer));
    CUDA_CHECK(cudaStreamDestroy(transfer));

    for (size_t h = 0; h < kHeads; ++h) {
        for (size_t t = 0; t < kMaxSeq; ++t) {
            for (size_t d = 0; d < kHeadDim; ++d) {
                const size_t idx = h * kMaxSeq * kHeadDim + t * kHeadDim + d;
                const float expected = (t == kPos) ? h_init[idx] : 0.0f;
                ASSERT_EQ(h_mirror[idx], expected)
                    << "head " << h << " token " << t << " dim " << d;
            }
        }
    }
}

#include "paging/paged_kv_cache.h"

namespace {
struct FailingPools {
    static inline int calls, fail_at, device, host;
    static void step() {
        if (++calls == fail_at) throw std::bad_alloc();
    }
    static void* allocate(size_t bytes, bool pinned) {
        step();
        auto* p = new unsigned char[bytes];
        ++(pinned ? host : device);
        return p;
    }
    static void zero(void*, size_t) { step(); }
    static void release(void* p, bool pinned) {
        --(pinned ? host : device);
        delete[] static_cast<unsigned char*>(p);
    }
};
struct TestPools : blackwell::paging::detail::PoolStorage<FailingPools> {
    explicit TestPools(bool spill) { initialize(64, 16, spill ? 64 : 0); }
};

TEST(Q4CpuPagedKV, ConstructorRollsBackAtEveryAllocationAndClear) {
    for (bool spill : {false, true}) {
        for (int site = 1; site <= (spill ? 7 : 5); ++site) {
            SCOPED_TRACE(site);
            FailingPools::calls = 0;
            FailingPools::fail_at = site;
            EXPECT_THROW((void)TestPools(spill), std::bad_alloc);
            EXPECT_EQ(FailingPools::device, 0);
            EXPECT_EQ(FailingPools::host, 0);
            FailingPools::fail_at = 0;
            {
                TestPools retry(spill);
                EXPECT_EQ(FailingPools::device, 3);
                EXPECT_EQ(FailingPools::host, spill ? 2 : 0);
            }
            EXPECT_EQ(FailingPools::device, 0);
            EXPECT_EQ(FailingPools::host, 0);
        }
    }
}
} // namespace

TEST(Q4CudaPagedKV, CapacityAndExhaustionLeaveSequenceRetryable) {
    using namespace blackwell::paging;
    SequenceManager pools(2, 1, 16, 2, 1, 1);
    const auto parent = pools.create_sequence();
    const auto page = pools.reserve_append_slot(parent).page;
    EXPECT_THROW(pools.create_sequence_with_pages({page,page}, 1), std::length_error);
    EXPECT_THROW(pools.create_sequence_with_pages({page}, PAGE_SIZE+1), std::length_error);
    EXPECT_THROW(pools.create_sequence_with_pages({-1}, 1), std::invalid_argument);
    EXPECT_EQ(pools.page_ref_count(page), 1);
    const auto child = pools.fork(parent);
    const auto held = pools.allocate_raw_page();
    EXPECT_THROW(pools.reserve_append_slot(child), std::runtime_error);
    EXPECT_EQ(pools.page_ref_count(page), 2);
    EXPECT_EQ(pools.length(child), 1);
    const auto fresh = pools.create_sequence();
    EXPECT_THROW(pools.reserve_append_slot(fresh), std::runtime_error);
    EXPECT_EQ(pools.num_blocks(fresh), 0);
    pools.release_page(held);
    EXPECT_EQ(pools.reserve_append_slot(child).page, held);
    for (int i = 2; i < PAGE_SIZE; ++i) pools.reserve_append_slot(child);
    pools.destroy_sequence(parent);
    EXPECT_THROW(pools.reserve_append_slot(child), std::length_error);
    EXPECT_EQ(pools.length(child), PAGE_SIZE);
    EXPECT_EQ(pools.free_pages(), 1);
    EXPECT_NE(pools.device_block_table(child), nullptr);
    ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
    pools.destroy_sequence(child);
    EXPECT_EQ(pools.free_pages(), 2);
}

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_generation.h"
#include "q4_state.h"

TEST(Q4CpuDecoder, GenerationReservesHistoryPromptAndAllNewTokens) {
    using blackwell::qwen4::Generation;
    EXPECT_EQ(Generation::limit, 1048576u);
    EXPECT_NO_THROW(Generation::admit(384, 0, 256, 128));
    EXPECT_NO_THROW(Generation::admit(4096, 127, 256, 1));
    EXPECT_NO_THROW(Generation::admit(4096, 127, 256, 3713));
    EXPECT_THROW(Generation::admit(4096, 127, 256, 3714), std::out_of_range);
    EXPECT_NO_THROW(Generation::admit(1048576, 65536, 1, 983039));
    EXPECT_THROW(Generation::admit(SIZE_MAX, 1048575, 1, 1), std::out_of_range);
    EXPECT_NO_THROW(Generation::admit(64, 31, 1, 32));
    EXPECT_THROW(Generation::admit(64, 32, 1, 32), std::out_of_range);
    EXPECT_THROW(Generation::admit(384, 384, 1, 1), std::out_of_range);
    EXPECT_THROW(Generation::admit(384, 0, 0, 1), std::invalid_argument);
    EXPECT_THROW(Generation::admit(384, 0, 1, 0), std::invalid_argument);
    EXPECT_THROW(Generation::admit(SIZE_MAX, SIZE_MAX, 1, 1), std::out_of_range);
    EXPECT_THROW(Generation::admit(384, 1, SIZE_MAX, 1), std::out_of_range);
    EXPECT_THROW(Generation::admit(384, 1, 1, SIZE_MAX), std::out_of_range);
}

TEST(Q4CpuDecoder, GenerationStopsOnlyOnEndOfTextOrMessage) {
    using blackwell::qwen4::Generation;
    EXPECT_EQ(Generation::vocab, 248320u);
    for (uint32_t id = 0; id < Generation::vocab; ++id)
        ASSERT_EQ(Generation::is_eos(id), id == 248044 || id == 248046) << id;
}

TEST(Q4CudaPagedKV, DecoderChunkRollbackAndReset) {
    using blackwell::qwen4::DecoderState;
    EXPECT_THROW(DecoderState::bytes(3), std::invalid_argument);
    EXPECT_THROW(DecoderState::bytes(4097), std::invalid_argument);
    DecoderState state(4);
    const uint32_t ids[] = {7, 8};
    auto planes = [&] {
        return std::array{state.recurrent(0), state.conv(38), state.tail(39), state.ple()};
    };
    auto check = [&](float expected) {
        for (auto ptr : planes()) {
            float value = -1;
            CUDA_CHECK_THROW(cudaMemcpy(&value, ptr, sizeof(float), cudaMemcpyDeviceToHost));
            EXPECT_EQ(value, expected);
        }
    };
    auto write = [&](float value) {
        auto dst = planes();
        dst.back() = state.next_ple();
        for (auto ptr : dst)
            CUDA_CHECK_THROW(cudaMemcpy(ptr, &value, sizeof(float), cudaMemcpyHostToDevice));
    };
    state.run({ids, 1}, [&](size_t, int p) { EXPECT_EQ(p, 0); check(0); write(1); });
    auto cancel = [&](size_t i, int) {
        check(i ? 2.f : 1.f);
        write(2);
        if (i) throw std::runtime_error("cancel");
    };
    EXPECT_THROW(state.run(ids, cancel), std::runtime_error);
    EXPECT_EQ(state.position(), 1u);
    ASSERT_EQ(state.previous().previous().size(), 1u);
    state.run(ids, [&](size_t i, int p) {
        EXPECT_EQ(p, int(i + 1));
        check(i ? 3.f : 1.f);
        write(3);
    });
    EXPECT_THROW(state.run(ids, cancel), std::out_of_range);
    state.run({ids, 1}, [&](size_t, int) { check(3); });
    state.reset();
    EXPECT_TRUE(state.previous().previous().empty());
    state.run({ids, 1}, [&](size_t, int) { check(0); });
}
#endif

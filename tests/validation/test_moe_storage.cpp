#include <gtest/gtest.h>
#include <limits>
#include <numeric>
#include "blackwell/config.h"
#include "common/cuda_test_utils.h"
#include "common/moe_fixture.h"
#include "moe_storage.h"
#include "safetensors.h"

namespace {

using blackwell::moe::ExpertCache;
using test_utils::MoeFixtureFile;

constexpr size_t kH = 16, kI = 8, kE = 3;
constexpr size_t kMatrix = kH * kI;

ModelConfig geometry() {
    ModelConfig cfg{};
    cfg.hidden_dim = kH;
    cfg.moe.intermediate_dim = kI;
    cfg.moe.num_experts = kE;
    cfg.num_layers = 2;
    cfg.weight_prefix = "model.language_model.";
    return cfg;
}

// Each expert has a unique, contiguous sequence across its gate, up and
// down matrices. The checkpoint stores gate/up and down in separate banks.
std::vector<uint16_t> expected(size_t layer, size_t expert) {
    std::vector<uint16_t> data(3 * kMatrix);
    std::iota(data.begin(), data.end(),
              static_cast<uint16_t>(1 + (layer * kE + expert) * data.size()));
    return data;
}

void write_banks(MoeFixtureFile& file, const std::string& dtype = "BF16", bool shorten = false) {
    const auto cfg = geometry();
    for (size_t layer = 0; layer < cfg.num_layers; ++layer) {
        const auto prefix = cfg.weight_prefix + "layers." + std::to_string(layer) + ".mlp.experts.";
        std::vector<uint16_t> gate, down;
        for (size_t expert = 0; expert < kE; ++expert) {
            const auto data = expected(layer, expert);
            gate.insert(gate.end(), data.begin(), data.begin() + 2 * kMatrix);
            down.insert(down.end(), data.begin() + 2 * kMatrix, data.end());
        }
        if (shorten) down.pop_back();
        file.add(prefix + "gate_up_proj", {kE, 2 * kI, kH}, gate, dtype);
        file.add(prefix + "down_proj", {kE, kH, kI}, down);
    }
    file.write();
}

TEST(MoeStorageCpu, ValidatesBankShapeAndBytesBeforeAllocation) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    SafetensorsLoader loader(fixture.path.string());
    auto cfg = geometry();
    EXPECT_NO_THROW(ExpertCache::validate(cfg, loader));
    EXPECT_THROW(ExpertCache(cfg, loader, 0), std::invalid_argument);
    EXPECT_THROW(ExpertCache(cfg, loader, 17), std::invalid_argument);
    std::swap(cfg.hidden_dim, cfg.moe.intermediate_dim);
    EXPECT_THROW(ExpertCache::validate(cfg, loader), std::runtime_error);
    cfg = geometry();
    ++cfg.num_layers;
    EXPECT_THROW(ExpertCache::validate(cfg, loader), std::runtime_error);
    cfg = geometry();
    write_banks(fixture, "F16");
    EXPECT_THROW(ExpertCache::validate(cfg, SafetensorsLoader(fixture.path.string())), std::runtime_error);
    write_banks(fixture, "BF16", true);
    EXPECT_THROW(ExpertCache::validate(cfg, SafetensorsLoader(fixture.path.string())), std::runtime_error);
}

TEST(MoeStorageCpu, BoundedReservationsAndOverflow) {
    auto cfg = geometry();
    cfg.hidden_dim = 2048;
    cfg.moe.intermediate_dim = 512;
    EXPECT_EQ(ExpertCache::bytes_per_expert(cfg), 6u * 1024 * 1024);
    EXPECT_EQ(ExpertCache::kDefaultSlots * ExpertCache::bytes_per_expert(cfg),
              ExpertCache::kBudgetBytes);
    cfg.hidden_dim = (std::numeric_limits<size_t>::max)();
    EXPECT_THROW(ExpertCache::bytes_per_expert(cfg), std::invalid_argument);
    cfg.hidden_dim = 0;
    EXPECT_THROW(ExpertCache::bytes_per_expert(cfg), std::invalid_argument);
}

using MoeStorage = test_utils::CudaTest;

TEST_F(MoeStorage, OneSlotReusedOnlyAfterLastConsumer) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    // Keep references solely in the cache after loader destruction.
    ExpertCache cache(geometry(), SafetensorsLoader(fixture.path.string()), 1);
    constexpr size_t count = 33;
    CudaVector<uint16_t> captured(count * 3 * kMatrix);
    std::vector<uint16_t> reference;
    for (size_t n = 0; n < count; ++n) {
        const auto layer = n % 2, expert = (n / 2) % kE;
        const auto view = cache.acquire(layer, static_cast<int>(expert));
        const auto dst = captured.d_ptr + n * 3 * kMatrix;
        ASSERT_EQ(cudaMemcpyAsync(dst, view.gate_up, 2 * kMatrix * sizeof(uint16_t),
                                  cudaMemcpyDeviceToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(dst + 2 * kMatrix, view.down, kMatrix * sizeof(uint16_t),
                                  cudaMemcpyDeviceToDevice), cudaSuccess);
        cache.release();
        const auto payload = expected(layer, expert);
        reference.insert(reference.end(), payload.begin(), payload.end());
    }
    std::vector<uint16_t> observed;
    captured.download(observed);
    EXPECT_EQ(observed, reference);
    EXPECT_EQ(cache.stats().hits, 0u);
    EXPECT_EQ(cache.stats().misses, count);
    EXPECT_EQ(cache.stats().evictions, count - 1);
    EXPECT_EQ(cache.stats().bytes_read, count * 3 * kMatrix * sizeof(uint16_t));
}

TEST_F(MoeStorage, LruAndCancellation) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    ExpertCache cache(geometry(), SafetensorsLoader(fixture.path.string()), 2);
    EXPECT_THROW((void)cache.acquire(0, -1), std::invalid_argument);
    EXPECT_THROW((void)cache.acquire(0, 3), std::invalid_argument);
    EXPECT_THROW((void)cache.acquire(2, 0), std::invalid_argument);
    EXPECT_THROW(cache.release(), std::logic_error);
    for (int id : {0, 1, 0, 2, 0, 1}) {
        (void)cache.acquire(0, id);
        cache.release();
    }
    EXPECT_EQ(cache.stats().hits, 2u);
    EXPECT_EQ(cache.stats().misses, 4u);
    EXPECT_EQ(cache.stats().evictions, 2u);
    (void)cache.acquire(0, 1);
    EXPECT_THROW((void)cache.acquire(0, 2), std::logic_error);
    cache.clear(); // cancel before release
    (void)cache.acquire(0, 1);
    cache.release();
    EXPECT_EQ(cache.stats().misses, 5u);
    EXPECT_EQ(cache.stats().evictions, 2u);
}

TEST_F(MoeStorage, FailedReadPreservesResidentExpert) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    ExpertCache cache(geometry(), SafetensorsLoader(fixture.path.string()), 1);
    EXPECT_EQ(cache.stats().bytes_read, 0u);
    (void)cache.acquire(0, 0);
    cache.release();
    // Truncate the last down matrix after validation. The gate/up read succeeds.
    std::filesystem::resize_file(fixture.path, std::filesystem::file_size(fixture.path) - 2);
    EXPECT_THROW((void)cache.acquire(1, 2), std::runtime_error);
    (void)cache.acquire(0, 0);
    cache.release();
    EXPECT_EQ(cache.stats().hits, 1u);
    EXPECT_EQ(cache.stats().evictions, 0u);
    write_banks(fixture);
    (void)cache.acquire(1, 2);
    cache.release();
    EXPECT_EQ(cache.stats().evictions, 1u);
}

} // namespace

#ifdef BLACKWELL_Q4_DRAFTS
#include "q4_offload.h"
#include "moe_policy.h"

namespace {
using blackwell::qwen4::ExclusiveExperts;
using Q4CudaOffload = test_utils::CudaTest;

ExpertCache::Preload synthetic_bank(size_t experts = 2) {
    return {4, experts, 64, 256, [](size_t key, std::span<uint8_t> dst) {
        std::iota(dst.begin(), dst.end(), static_cast<uint8_t>(key * 64));
    }};
}

using blackwell::moe::ExpertPolicy;
using blackwell::moe::MigrationQueue;
using Q4CudaMigration = test_utils::CudaStreamTest;

TEST(Q4CpuOffload, ProtectionAgeFrequencyAndSequence) {
    EXPECT_THROW(ExpertPolicy(4,3), std::invalid_argument);
    for (unsigned depth : {0u,1u,2u}) {
        ExpertPolicy policy(4,depth);
        EXPECT_TRUE(policy.prefer_victim(0,1)); // deterministic tie
        EXPECT_EQ(policy.begin_token(11),1u);
        policy.touch(0);
        policy.touch(0);
        policy.touch(1);
        EXPECT_EQ(policy.prefer_victim(1,0),depth != 0);
        EXPECT_EQ(policy.protected_now(0),depth != 0);
        EXPECT_EQ(policy.begin_token(11),2u);
        policy.touch(2);
        EXPECT_EQ(policy.protected_now(0),depth == 2);
        EXPECT_TRUE(policy.prefer_victim(0,2)); // age wins over frequency
        EXPECT_EQ(policy.begin_token(11),3u);
        EXPECT_FALSE(policy.protected_now(0));
        EXPECT_EQ(policy.begin_token(12),4u);
        EXPECT_FALSE(policy.protected_now(2));
        EXPECT_TRUE(policy.prefer_victim(0,1));
        policy.reset();
        EXPECT_EQ(policy.begin_token(12),5u);
    }
    ExpertPolicy ages(2,2,false);
    ages.begin_token(1);
    ages.touch(0);
    ages.touch(0);
    ages.touch(1);
    EXPECT_TRUE(ages.prefer_victim(0,1));
}

TEST(Q4CpuOffload, BoundedRequestsPromotionAndBackpressure) {
    using State = MigrationQueue::State;
    MigrationQueue queue;
    const auto first = queue.push({42,7,9,15,false});
    const auto discard = queue.push({41,7,9,0,false});
    EXPECT_EQ(queue.push({42,7,9,0}),first);
    for (size_t i = 1; i < 7; ++i) queue.push({i,7,9,i});
    const auto last = queue.push({42,8,10,7});
    EXPECT_EQ(queue.state(discard),State::Stale);
    EXPECT_THROW(queue.push({99,7,9,8}), std::length_error);
    EXPECT_EQ(queue.next(),first);
    EXPECT_EQ(queue.push({42,7,9,2}),first);
    EXPECT_EQ(queue.state(first),State::Active);
    queue.complete(first);
    EXPECT_EQ(queue.state(first),State::Complete);
    queue.cancel(last);
    EXPECT_EQ(queue.state(last),State::Cancelled);
    const auto pending = queue.next();
    queue.clear();
    EXPECT_EQ(queue.state(pending),State::Cancelled);
    EXPECT_EQ(queue.next(),0u);
    EXPECT_THROW(queue.complete(pending),std::logic_error);
}

TEST_F(Q4CudaMigration, OneSlotReuseAndSameBatchEviction) {
    for (size_t slots : {1u,2u}) {
        ExpertCache cache(synthetic_bank(4),slots,{2});
        EXPECT_EQ(cache.pinned_bytes(),16u*64);
        EXPECT_EQ(cache.device_bytes(),slots*64);
        const std::array<int,4> ids{1,0,2,3};
        const std::array<int,1> seed{0};
        const auto noop = [](size_t,const uint8_t*) {};
        EXPECT_THROW(cache.migrate(0,seed,stream,noop),std::logic_error);
        cache.begin_token(1);
        EXPECT_THROW(cache.migrate(0,seed,nullptr,noop),std::invalid_argument);
        const std::array<int,2> bad{1,1};
        EXPECT_THROW(cache.migrate(0,bad,stream,noop),std::invalid_argument);
        cache.migrate(0,seed,stream,noop);
        CudaVector<uint8_t> captured(256);
        cache.migrate(0,ids,stream,[&](size_t rank,const uint8_t* src) {
            EXPECT_THROW(cache.clear(),std::logic_error);
            EXPECT_THROW(cache.begin_token(2),std::logic_error);
            EXPECT_THROW(cache.migrate(0,seed,stream,noop),std::logic_error);
            EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+rank*64,src,64,
                                      cudaMemcpyDeviceToDevice,stream),cudaSuccess);
        });
        EXPECT_EQ(cache.stats().last_hit_mask,slots == 1 ? 0u : 2u);
        const std::array<size_t,8> victims = slots == 1
            ? std::array<size_t,8>{1,2,1,3} : std::array<size_t,8>{0,0,2,3};
        EXPECT_EQ(cache.stats().last_victim_plus_one,victims);
        EXPECT_EQ(cache.stats().soft_evictions,cache.stats().evictions);
        EXPECT_EQ(cache.stats().host_experts,4-slots);
        EXPECT_EQ(cache.stats().device_experts,slots);
        EXPECT_EQ(cache.stats().upload_bytes,64*cache.stats().misses);
        EXPECT_EQ(cache.stats().download_bytes,64*cache.stats().evictions);
        cache.clear(); // joins outstanding GPU leases
        std::vector<uint8_t> data;
        captured.download(data);
        for (size_t i = 0; i < data.size(); ++i)
            ASSERT_EQ(data[i],ids[i/64]*64 + i%64);
        EXPECT_EQ(cache.stats().host_experts,4u);
        EXPECT_EQ(cache.stats().bytes_read,256u);
    }
}

TEST_F(Q4CudaMigration, PhysicalLayerIdentityAndPersistentHits) {
    ExpertCache cache(synthetic_bank(),2,{2});
    const std::array<int,1> route{0};
    const auto noop = [](size_t,const uint8_t*) {};
    EXPECT_EQ(cache.begin_token(17),1u);
    for (size_t layer : {0u,1u}) cache.migrate(layer,route,stream,noop);
    EXPECT_EQ(cache.begin_token(17),2u);
    for (size_t layer : {0u,1u}) {
        EXPECT_TRUE(cache.on_device(layer,0));
        cache.migrate(layer,route,stream,noop);
    }
    EXPECT_EQ(cache.stats().hits,2u);
    EXPECT_EQ(cache.stats().misses,2u);
    EXPECT_EQ(cache.stats().evictions,0u);
    cache.clear();
    EXPECT_EQ(cache.begin_token(18),3u);
    EXPECT_FALSE(cache.on_device(0,0));
    EXPECT_FALSE(cache.on_device(1,0));
}

TEST_F(Q4CudaMigration, FailureAndCancellationRestoreEveryByte) {
    using Point = ExpertCache::FaultPoint;
    auto broken = synthetic_bank();
    broken.read = [](size_t,std::span<uint8_t>) { throw std::bad_alloc(); };
    EXPECT_THROW(ExpertCache(broken,1,{}),std::bad_alloc);
    for (const auto point : {Point::Saved,Point::Uploaded,Point::Consumed,Point::Commit}) {
        bool fail = false;
        ExpertCache cache(synthetic_bank(4),1,{2,64,[&](Point p,size_t rank) {
            if (fail && p == point && rank >= 1) throw std::runtime_error("injected");
        }});
        const std::array<int,1> seed{0};
        const std::array<int,4> route{1,0,2,3};
        const auto noop = [](size_t,const uint8_t*) {};
        cache.begin_token(1);
        cache.migrate(0,seed,stream,noop);
        fail = true;
        EXPECT_THROW(cache.migrate(0,route,stream,noop),std::runtime_error);
        EXPECT_EQ(cache.stats().host_experts,4u);
        EXPECT_EQ(cache.stats().device_experts,0u);
        fail = false;
        cache.begin_token(1);
        std::stop_source stop;
        EXPECT_THROW(cache.migrate(0,route,stream,[&](size_t,const uint8_t*) {
            stop.request_stop();
        },stop.get_token()),std::runtime_error);
        EXPECT_EQ(cache.stats().cancellations,2u);
        EXPECT_EQ(cache.stats().host_experts,4u);
        cache.begin_token(2);
        CudaVector<uint8_t> captured(256);
        cache.migrate(0,route,stream,[&](size_t rank,const uint8_t* src) {
            EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+64*route[rank],src,64,
                                      cudaMemcpyDeviceToDevice,stream),cudaSuccess);
        });
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<uint8_t> data;
        captured.download(data);
        for (size_t i = 0; i < data.size(); ++i) ASSERT_EQ(data[i],i);
        EXPECT_EQ(cache.stats().bytes_read,256u);
    }
}

TEST(Q4CpuOffload, RejectsInvalidGeometryBeforeAllocation) {
    EXPECT_THROW(ExclusiveExperts(synthetic_bank(0), 1), std::invalid_argument);
    EXPECT_THROW(ExclusiveExperts(synthetic_bank(3), 1), std::invalid_argument);
    EXPECT_THROW(ExclusiveExperts(synthetic_bank(), 0), std::invalid_argument);
    EXPECT_THROW(ExclusiveExperts(synthetic_bank(), size_t(-1)), std::invalid_argument);
    auto source = synthetic_bank();
    source.read = {};
    EXPECT_THROW(ExclusiveExperts(source, 1), std::invalid_argument);
}

TEST_F(Q4CudaOffload, PreloadPadsOnceAndNeverRereadsOnReset) {
    size_t calls = 0;
    ExpertCache::Preload source{3, 3, 24, 96, [&](size_t key, std::span<uint8_t> dst) {
        ++calls;
        std::fill(dst.begin(), dst.end(), uint8_t(key + 1));
    }};
    --source.host_budget;
    EXPECT_THROW(ExclusiveExperts(source, 1), std::invalid_argument);
    EXPECT_EQ(calls, 0u);
    ++source.host_budget;
    ExclusiveExperts cache(source, 1);
    EXPECT_EQ(cache.device_bytes(), 32u);
    EXPECT_EQ(cache.pinned_bytes(), 64u);
    EXPECT_EQ(cache.stats().bytes_read, 72u);
    for (int id : {0, 1, 2, 0, 1}) {
        auto ptr = cache.acquire(0, id);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % 16, 0u);
        uint8_t result[32];
        ASSERT_EQ(cudaMemcpy(result, ptr, 32, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int i = 0; i < 32; ++i) EXPECT_EQ(result[i], i < 24 ? id + 1 : 0);
        if (id == 2) cache.cancel();
        else cache.release();
    }
    cache.cancel();
    EXPECT_EQ(cache.stats().device_experts, 0u);
    EXPECT_EQ(cache.stats().host_experts, 3u);
    EXPECT_EQ(calls, 3u);
}

TEST_F(Q4CudaOffload, ExclusiveOneSlotCancellationAndRetry) {
    ExclusiveExperts cache(synthetic_bank(), 1);
    EXPECT_EQ(cache.pinned_bytes(), 128u);
    EXPECT_EQ(cache.device_bytes(), 64u);
    EXPECT_THROW(cache.release(), std::logic_error);
    EXPECT_THROW((void)cache.acquire(2, 0), std::invalid_argument);
    EXPECT_THROW((void)cache.acquire(0, -1), std::invalid_argument);

    constexpr size_t steps = 97;
    CudaVector<uint8_t> captured(steps * 64);
    for (size_t i = 0; i < steps; ++i) {
        const size_t key = i % 4;
        const auto* src = cache.acquire(key / 2, int(key % 2));
        EXPECT_THROW((void)cache.acquire(0, 1), std::logic_error);
        ASSERT_EQ(cudaMemcpyAsync(captured.d_ptr + i * 64, src, 64, cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        if (i % 3 == 0) cache.cancel();
        else cache.release();
        for (size_t j = 0; j < 4; ++j)
            EXPECT_EQ(cache.on_device(j / 2, int(j % 2)), i % 3 != 0 && j == key);
        EXPECT_EQ(cache.stats().host_experts + cache.stats().device_experts, 4u);
    }
    EXPECT_EQ(cache.stats().host_experts, 4u);
    EXPECT_EQ(cache.stats().writebacks, steps);
    EXPECT_EQ(cache.stats().evictions, 64u);
    EXPECT_EQ(cache.stats().bytes_read, 256u);
    std::vector<uint8_t> got;
    captured.download(got);
    for (size_t i = 0; i < got.size(); ++i)
        ASSERT_EQ(got[i], static_cast<uint8_t>(i));
}

TEST_F(Q4CudaOffload, RepeatedHitProtectsMostRecentlyUsedSlot) {
    ExclusiveExperts cache(synthetic_bank(), 2);
    EXPECT_EQ(cache.pinned_bytes(), 128u);
    EXPECT_EQ(cache.device_bytes(), 128u);
    for (int key : {0, 1, 0, 2}) {
        (void)cache.acquire(key / 2, key % 2);
        cache.release();
    }
    EXPECT_TRUE(cache.on_device(0, 0));
    EXPECT_FALSE(cache.on_device(0, 1));
    EXPECT_TRUE(cache.on_device(1, 0));

    // Queue a consumer on a hit, then make that slot the victim.
    CudaVector<uint8_t> captured(64);
    ASSERT_EQ(cudaMemcpyAsync(captured.d_ptr, cache.acquire(0, 0), 64, cudaMemcpyDeviceToDevice),
              cudaSuccess);
    cache.release();
    for (int id : {0, 1}) {
        (void)cache.acquire(1, id);
        cache.release();
    }
    EXPECT_FALSE(cache.on_device(0, 0));
    EXPECT_EQ(cache.stats().hits, 3u);
    EXPECT_EQ(cache.stats().evictions, 2u);
    std::vector<uint8_t> got;
    captured.download(got);
    for (size_t i = 0; i < got.size(); ++i) EXPECT_EQ(got[i], i);
}
} // namespace
#endif

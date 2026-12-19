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
#include "q4_cpu.h"

namespace {
using blackwell::qwen4::ExclusiveExperts;
using Q4CudaOffload = test_utils::CudaTest;
namespace cpu = blackwell::qwen4::cpu;

ExpertCache::Preload synthetic_bank(size_t experts = 2) {
    return {4, experts, 64, 256, [](size_t key, std::span<uint8_t> dst) {
        std::iota(dst.begin(), dst.end(), static_cast<uint8_t>(key * 64));
    }};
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

TEST_F(Q4CudaOffload, HostReadersPinOnlyTheirOwnRecord) {
    blackwell::moe::HostLease survivor;
    {
        auto source = synthetic_bank();
        source.raw_bytes = 55;
        ExclusiveExperts cache(source, 1);
        auto first = cache.lease_host(0, 0);
        auto second = cache.lease_host(0, 0);
        EXPECT_EQ(first.bytes().data(), second.bytes().data());
        ASSERT_EQ(first.bytes().size(), 55u);
        EXPECT_THROW((void)cache.acquire(0, 0), std::logic_error);
        (void)cache.acquire(0, 1);
        cache.release();
        EXPECT_THROW((void)cache.lease_host(0, 1), std::logic_error);
        EXPECT_EQ(cache.stats().host_leases, 2u);
        EXPECT_EQ(cache.stats().device_experts, 1u);
        first = {};
        EXPECT_THROW((void)cache.acquire(0, 0), std::logic_error);
        cache.cancel();
        EXPECT_EQ(second.bytes().back(), 54);
        second = {};
        (void)cache.acquire(0, 0);
        cache.release();
        EXPECT_TRUE(cache.on_device(0, 0));
        cache.cancel();
        survivor = cache.lease_host(0, 0);
    }
    ASSERT_EQ(survivor.bytes().size(), 55u);
    for (size_t i = 0; i < 55; ++i) EXPECT_EQ(survivor.bytes()[i], i);
}

TEST_F(Q4CudaOffload, WorkerTeamsDrainCancelFailAndRetry) {
    using Record = blackwell::qwen4::Nvfp4Record;
    ExpertCache::Preload source{2, 2, Record::raw, 2*Record::stride,
        [](size_t id, std::span<uint8_t> dst) {
            test_utils::fill_cpu_expert(dst, false);
            if (id == 1) dst[Record::pair_offset(0)-1] = 0; // invalid final up scale
        }};
    ExclusiveExperts cache(source, 1);
    EXPECT_THROW((void)cpu::Team(0), std::invalid_argument);
    std::array<float, 2048> input{6};
    cpu::Team team(3);
    ASSERT_TRUE(team.available());
    EXPECT_THROW((void)team.submit(cache.lease_host(0, 0), {}), std::invalid_argument);
    auto invalid = team.submit(cache.lease_host(0, 1), input);
    EXPECT_THROW((void)invalid.get(), std::invalid_argument);
    EXPECT_EQ(cache.host_completions(0, 1), 0u);
    EXPECT_TRUE(team.available());
    std::stop_source stop;
    stop.request_stop();
    auto cancelled = team.submit(cache.lease_host(0, 0), input, cpu::Isa::automatic, stop.get_token());
    EXPECT_THROW((void)cancelled.get(), std::runtime_error);
    EXPECT_EQ(cache.host_completions(0, 0), 0u);
    std::future<cpu::Result> pending;
    {
        cpu::Team other(1);
        pending = other.submit(cache.lease_host(0, 0), input);
        auto retry = team.submit(cache.lease_host(0, 0), input);
        input.fill(0); // both submissions own their input by now
        auto result = retry.get();
        EXPECT_EQ(result.down.front(), -2.109375f);
        EXPECT_TRUE(team.available());
        EXPECT_EQ(team.submit(cache.lease_host(0, 0), input).get().down.front(), 0);
    }
    // Both records can migrate immediately, even before retrieving pending.
    EXPECT_EQ(cache.stats().device_experts, 0u);
    for (int id : {0, 1}) {
        (void)cache.acquire(0, id);
        cache.release();
    }
    EXPECT_EQ(pending.get().down.front(), -2.109375f);
    EXPECT_EQ(cache.host_completions(0, 0), 3u);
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

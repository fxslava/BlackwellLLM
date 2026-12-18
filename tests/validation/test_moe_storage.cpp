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

TEST(MoeStorageCpu, ExclusiveBudgetIncludesAllLayers) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    const auto cfg = geometry();
    const auto budget = ExpertCache::host_bytes(cfg);
    EXPECT_EQ(budget, 2 * kE * 6 * kMatrix);
    SafetensorsLoader loader(fixture.path.string());
    EXPECT_THROW(ExpertCache(cfg, loader, 1, budget - 1), std::invalid_argument);
}

using MoeStorage = test_utils::CudaTest;

TEST_F(MoeStorage, ExclusiveOneSlotNoRereadAndColdReset) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    const auto cfg = geometry();
    const auto budget = ExpertCache::host_bytes(cfg);
    ExpertCache cache(cfg, SafetensorsLoader(fixture.path.string()), 1, budget);
    std::filesystem::resize_file(fixture.path, 0);
    EXPECT_EQ(cache.stats().host_experts, 2 * kE);
    constexpr size_t count = 97;
    CudaVector<uint16_t> captured(count * 3 * kMatrix);
    std::vector<uint16_t> reference;
    for (size_t n = 0; n < count; ++n) {
        const auto layer = n % 2, id = (n / 2) % kE;
        const auto view = cache.acquire(layer, static_cast<int>(id));
        ASSERT_EQ(view.scales, nullptr);
        EXPECT_EQ(cache.stats().host_experts, 2 * kE - 1);
        EXPECT_EQ(cache.stats().device_experts, 1u);
        ASSERT_EQ(cudaMemcpyAsync(captured.d_ptr + n * 3 * kMatrix, view.gate_up,
                                  6 * kMatrix, cudaMemcpyDeviceToDevice), cudaSuccess);
        if (n == 48) {
            EXPECT_THROW((void)cache.acquire(0, 0), std::logic_error);
            cache.clear();
            EXPECT_EQ(cache.stats().host_experts, 2 * kE);
            EXPECT_EQ(cache.stats().device_experts, 0u);
            EXPECT_THROW(cache.release(), std::logic_error);
        } else cache.release();
        const auto bytes = expected(layer, id);
        reference.insert(reference.end(), bytes.begin(), bytes.end());
    }
    std::vector<uint16_t> observed;
    captured.download(observed);
    EXPECT_EQ(observed, reference);
    EXPECT_EQ(cache.stats().evictions, count - 2);
    EXPECT_EQ(cache.stats().writebacks, count - 1);
    EXPECT_EQ(cache.stats().bytes_read, budget);
}

TEST_F(MoeStorage, ExclusiveTwoSlotLruAndReset) {
    MoeFixtureFile fixture;
    write_banks(fixture);
    const auto cfg = geometry();
    ExpertCache cache(cfg, SafetensorsLoader(fixture.path.string()), 2, ExpertCache::host_bytes(cfg));
    for (int id : {0, 1, 0, 2, 0, 1}) {
        const auto view = cache.acquire(0, id);
        std::vector<uint16_t> bytes(3 * kMatrix);
        ASSERT_EQ(cudaMemcpy(bytes.data(), view.gate_up, 6*kMatrix, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(bytes, expected(0, id));
        cache.release();
    }
    EXPECT_EQ(cache.stats().hits, 2u);
    EXPECT_EQ(cache.stats().writebacks, 2u);
    EXPECT_EQ(cache.stats().host_experts, 2*kE - 2);
    cache.clear();
    EXPECT_EQ(cache.stats().writebacks, 4u);
    EXPECT_EQ(cache.stats().host_experts, 2*kE);
}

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

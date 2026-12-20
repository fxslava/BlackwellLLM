// Converter -> safetensors -> arena (resident/offloaded) -> dispatch -> CUDA.
// Fixtures: python scripts/verify_e8_widths.py, then BLACKWELL_E8_FIXTURES=<absolute output>.
#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <vector>
#include "common/cuda_test_utils.h"
#include "blackwell/config.h"
#include "memory_pool.h"
#include "ops_dispatcher.h"
#include "safetensors.h"

class E8CheckpointIntegration : public test_utils::CudaTest,
    public ::testing::WithParamInterface<int> {};
INSTANTIATE_TEST_SUITE_P(CoordinateBits, E8CheckpointIntegration, ::testing::Values(2, 3, 4, 5));

TEST_P(E8CheckpointIntegration, ConverterBytesReachResidentAndOffloadedDispatch) {
    const char* root = std::getenv("BLACKWELL_E8_FIXTURES");
    if (!root) GTEST_SKIP() << "Generate fixtures with scripts/verify_e8_widths.py and set BLACKWELL_E8_FIXTURES";
    const auto dir = std::filesystem::path(root) / std::to_string(GetParam());
    const auto cfg = ConfigLoader::load_from_json((dir / "config.json").string());
    const auto path = (dir / "model.safetensors.index.json").string();
    SafetensorsLoader metadata(path);
    constexpr int M = 9, K = 1152, T = 17;
    for (const size_t gpu_layers : {size_t(0), size_t(1)}) {
        VRAMArena arena(path, metadata, cfg, 32, gpu_layers, {}, T);
        arena.ensure_layer_ready(0);
        const auto ptrs = arena.get_e8w5_pointers("model.layers.0.self_attn.q_proj");
        EXPECT_EQ(ptrs.plane_hi == nullptr, GetParam() != 5);
        EXPECT_THROW(arena.get_e8w5_pointers("missing"), std::runtime_error);
        std::vector<float> ref(M*K);
        ASSERT_EQ(cudaMemcpy(ref.data(), arena.get_weight_ptr("reference"), ref.size()*sizeof(float),
                             cudaMemcpyDeviceToHost), cudaSuccess);
        auto x = test_utils::random_normal(T*K, 4321);
        CudaVector<float> dx(T*K), dy(T*M);
        dx.upload(x);
        LinearDispatcher dispatcher(arena, cfg);
        // Above the batching threshold, E8 must still select the requested width.
        dispatcher.forward("model.layers.0.self_attn.q_proj", dx, dy, M, K, nullptr, T);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> got;
        dy.download(got);
        double err = 0, energy = 0;
        for (int t = 0; t < T; ++t) for (int row = 0; row < M; ++row) {
            double sum = 0;
            for (int k = 0; k < K; ++k) sum += double(ref[row*K+k]) * x[t*K+k];
            const double diff = got[t*M+row] - sum;
            err += diff * diff; energy += sum * sum;
        }
        EXPECT_LT(std::sqrt(err / std::max(energy, 1e-30)), 1e-6);
        const auto plain = got;
        dy.upload(std::vector<float>(T*M, 2.0f));
        dispatcher.forward("model.layers.0.self_attn.q_proj", dx, nullptr, M, K, dy, T);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        dy.download(got);
        for (size_t i = 0; i < got.size(); ++i) EXPECT_FLOAT_EQ(got[i], plain[i] + 2.0f);
    }
}

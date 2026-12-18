// Embedding-lookup kernels (FP32 and BF16 tables) vs the CPU reference.
// The vocab-sized 64-bit-offset stress variant lives in
// benchmarks/stress_core_ops.cpp.
#include <gtest/gtest.h>
#include <vector>
#include <cuda_bf16.h>

#include "common/cuda_test_utils.h"
#include "common/cpu_reference.h"
#include "kernels/embedding.cuh"

namespace {

class EmbeddingValidation : public test_utils::CudaTest {};

constexpr size_t kVocabSize = 32000;
constexpr size_t kHiddenDim = 4096;

// Token list deliberately covers both table boundaries.
const std::vector<int> kTokens = {12, 450, 0, 31999, 5, 88, 42, 10};

}  // namespace

TEST_F(EmbeddingValidation, Fp32TableLookup) {
    const size_t seq_len = kTokens.size();
    const std::vector<float> h_table =
        test_utils::random_uniform(kVocabSize * kHiddenDim, 111, -1.0f, 1.0f);

    std::vector<float> ref(seq_len * kHiddenDim, 0.0f);
    cpu_embedding_lookup(kTokens.data(), h_table.data(), ref.data(), seq_len, kHiddenDim);

    CudaVector<float> d_table(h_table.size()); d_table.upload(h_table);
    CudaVector<int>   d_tokens(seq_len);       d_tokens.upload(kTokens);
    CudaVector<float> d_output(ref.size());
    test_utils::poison(d_output);

    launch_embedding_kernel(d_tokens, d_table, d_output, seq_len, kHiddenDim);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu(ref.size());
    d_output.download(gpu);
    test_utils::expect_allclose(ref, gpu, 0.0f, "embedding row");
}

TEST_F(EmbeddingValidation, Bf16TableLookup) {
    const size_t seq_len = kTokens.size();
    const std::vector<float> h_values =
        test_utils::random_uniform(kVocabSize * kHiddenDim, 112, -1.0f, 1.0f);

    // The reference operates on the bf16-rounded values, so the only thing
    // under test is the kernel's unpack + copy.
    std::vector<__nv_bfloat16> h_bf16_table(h_values.size());
    std::vector<float> h_rounded_table(h_values.size());
    for (size_t i = 0; i < h_values.size(); ++i) {
        h_bf16_table[i] = __float2bfloat16(h_values[i]);
        h_rounded_table[i] = __bfloat162float(h_bf16_table[i]);
    }

    std::vector<float> ref(seq_len * kHiddenDim, 0.0f);
    cpu_embedding_lookup(kTokens.data(), h_rounded_table.data(), ref.data(),
                         seq_len, kHiddenDim);

    CudaVector<__nv_bfloat16> d_table(h_bf16_table.size()); d_table.upload(h_bf16_table);
    CudaVector<int>           d_tokens(seq_len);            d_tokens.upload(kTokens);
    CudaVector<float>         d_output(ref.size());
    test_utils::poison(d_output);

    launch_bf16_embedding_kernel(d_tokens, d_table, d_output, seq_len, kHiddenDim);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> gpu(ref.size());
    d_output.download(gpu);
    test_utils::expect_allclose(ref, gpu, 0.0f, "bf16 embedding row");
}

#ifdef BLACKWELL_Q4_DRAFTS
#include "common/moe_fixture.h"
#include "q4_ngram.h"

namespace {
using namespace blackwell::qwen4;

TEST(Q4CpuNgram, UnalignedRowsAndBoundedParts) {
    test_utils::MoeFixtureFile fixture, other;
    NgramReader reader;
    std::ofstream(fixture.path, std::ios::binary).write("_abcdefXYZ", 10);
    NgramPart parts[] = {{fixture.path, 1, 6, 3}, {fixture.path, 7, 3, 3}};
    EXPECT_EQ(reader.read(parts, 0, 0), (std::vector<uint8_t>{'a','b','c'}));
    EXPECT_EQ(reader.read(parts, 0, 1), (std::vector<uint8_t>{'d','e','f'}));
    EXPECT_EQ(reader.read(parts, 1, 0), (std::vector<uint8_t>{'X','Y','Z'}));
    parts[1] = {other.path, 0, 3, 3};
    EXPECT_THROW(reader.read(parts, 1, 0), std::runtime_error);
    std::ofstream(other.path, std::ios::binary).write("123", 3);
    EXPECT_EQ(reader.read(parts, 1, 0), (std::vector<uint8_t>{'1','2','3'}));
    EXPECT_EQ(reader.read(parts, 0, 0), (std::vector<uint8_t>{'a','b','c'}));
    EXPECT_THROW(reader.read(parts, 2, 0), std::out_of_range);
    for (uint64_t bad : std::array<uint64_t, 2>{2, UINT64_MAX})
        EXPECT_THROW(reader.read(parts, 0, bad), std::out_of_range);

    for (uint64_t bad : std::array<uint64_t, 3>{0, 4, UINT64_MAX}) {
        parts[0].row_bytes = bad;
        EXPECT_THROW(reader.read(parts, 0, 0), std::invalid_argument);
    }
    parts[0] = {fixture.path, UINT64_MAX, 6, 3};
    EXPECT_THROW(reader.read(parts, 0, 0), std::runtime_error);
    parts[0] = {fixture.path, 1, UINT64_MAX, 1};
    EXPECT_THROW(reader.read(parts, 0, 0), std::runtime_error);
    parts[0] = {fixture.path, 1, 6, 3};
    std::filesystem::resize_file(fixture.path, 6);
    EXPECT_THROW(reader.read(parts, 0, 0), std::runtime_error); // first row still fits
}

TEST(Q4CpuNgram, HistoryIsSequenceLocalAcrossPrefillAndRewind) {
    const uint32_t ids[] = {7, 0, 3, 5};
    const std::span<const uint32_t> input(ids);
    NgramHistory full;
    full.append(input);
    for (size_t split = 0; split <= input.size(); ++split) {
        NgramHistory chunked;
        chunked.append(input.first(split));
        chunked.append(input.subspan(split));
        ASSERT_EQ(chunked.previous().size(), 2u);
        EXPECT_EQ(chunked.previous()[0], 3u);
        EXPECT_EQ(chunked.previous()[1], 5u);
        chunked.rewind(input.first(1));
        ASSERT_EQ(chunked.previous().size(), 1u);
        EXPECT_EQ(chunked.previous()[0], 7u);
        chunked.append(input.subspan(1));
        ASSERT_EQ(chunked.previous().size(), 2u);
        EXPECT_EQ(chunked.previous()[0], full.previous()[0]);
        EXPECT_EQ(chunked.previous()[1], full.previous()[1]);
        chunked.reset();
        EXPECT_TRUE(chunked.previous().empty());
        EXPECT_EQ(full.previous().size(), 2u);
    }
}
} // namespace
#endif

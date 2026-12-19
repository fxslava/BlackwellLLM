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
#include <future>
#include "common/moe_fixture.h"
#include "q4_ngram.h"
#include "operation_cancelled.h"
#include "kernels/q4_ple.cuh"

namespace {
using namespace blackwell::qwen4;

TEST(Q4CpuNgram, HashOrderEosAndAtomicGather) {
    NgramHash table{{3,5,7}};
    for (int h = 0; h < 16; ++h) {
        table.sizes[h] = 17;
        table.offsets[h] = 17*h;
    }
    NgramHistory history;
    auto check = [&](uint32_t token, int bigram, int trigram) {
        auto rows = table.rows(token, history);
        for (int h = 0; h < 16; ++h)
            EXPECT_EQ(rows[h], 17*h + (h < 8 ? bigram : trigram));
        history.append({&token,1});
    };
    check(7, 0, 16);
    check(248319, 3, 1);
    check(248044, 4, 6);
    check(7, 0, 16);
    EXPECT_THROW(table.rows(248320, history), std::invalid_argument);
    table.multipliers[1] = INT64_MAX;
    EXPECT_THROW(table.rows(7, history), std::invalid_argument);
    table.multipliers[1] = 5;
    table.offsets[15]--;
    EXPECT_THROW(table.rows(7, history), std::invalid_argument);

    test_utils::MoeFixtureFile fixture;
    std::vector<char> bytes(4*128);
    for (int i = 0; i < 512; ++i) bytes[i] = char(i/128);
    std::ofstream(fixture.path, std::ios::binary).write(bytes.data(), bytes.size());
    NgramPart parts[] = {{fixture.path,0,256,128}, {fixture.path,256,256,128}};
    NgramReader reader;
    std::array<uint64_t,16> rows{};
    for (int i = 0; i < 16; ++i) rows[i] = i%4;
    std::vector<uint8_t> result(2048);
    reader.gather(parts, rows, result);
    for (int i = 0; i < 2048; ++i) ASSERT_EQ(result[i], rows[i/128]);
    const auto committed = result;
    rows.front() = 3;
    rows.back() = 4;
    EXPECT_THROW(reader.gather(parts, rows, result), std::out_of_range);
    EXPECT_EQ(result, committed);
}

TEST(Q4CpuNgram, ResidencyBudgetRetryAndConcurrentTiles) {
    test_utils::MoeFixtureFile fixture;
    std::vector<char> source(513);
    for (size_t i = 1; i < source.size(); ++i) source[i] = char((i-1)/128);
    std::ofstream(fixture.path, std::ios::binary).write(source.data(), source.size());
    NgramPart parts[] = {{fixture.path,1,256,128}, {fixture.path,257,256,128}};
    NgramReader reader;
    EXPECT_THROW(reader.configure(parts,NgramMode::Ram,511), std::invalid_argument);
    EXPECT_THROW(reader.configure(parts,NgramMode::Hybrid,128), std::invalid_argument);
    --parts[1].offset;
    EXPECT_THROW(reader.configure(parts,NgramMode::Ssd,0), std::invalid_argument);
    ++parts[1].offset;
    std::vector<std::array<uint64_t,16>> hashes(2);
    std::vector<uint8_t> expected(4096);
    for (size_t i=0; i<32; ++i) {
        const auto row = (i*3+i/16)%4;
        hashes[i/16][i%16] = row;
        std::fill_n(expected.data()+i*128,128,uint8_t(row));
    }
    std::stop_source cancelled;
    cancelled.request_stop();
    for (auto mode : {NgramMode::Ram,NgramMode::Hybrid,NgramMode::Ssd}) {
        const uint64_t budget = mode == NgramMode::Ram ? 512 : mode == NgramMode::Hybrid ? 136 : 0;
        EXPECT_THROW(reader.configure(parts,mode,budget,cancelled.get_token()),blackwell::OperationCancelled);
        reader.configure(parts,mode,budget);
        std::vector<uint8_t> result(4096,42), second(4096);
        EXPECT_THROW(reader.batch(hashes,result,cancelled.get_token()),blackwell::OperationCancelled);
        auto invalid = hashes;
        invalid.back().back() = UINT64_MAX;
        EXPECT_THROW(reader.batch(invalid,result),std::out_of_range);
        EXPECT_THROW(reader.batch(hashes,std::span(result).first(4095)),std::invalid_argument);
        EXPECT_EQ(result,std::vector<uint8_t>(4096,42));
        auto job = std::async(std::launch::async,[&] { reader.batch(hashes,second); });
        reader.batch(hashes,result);
        job.get();
        ASSERT_EQ(result,expected);
        ASSERT_EQ(second,expected);
        const auto stats = reader.stats();
        EXPECT_EQ(stats.resident_bytes,budget);
        EXPECT_EQ(stats.resident_bytes,NgramReader::resident_bytes(mode,512,budget));
        EXPECT_EQ(stats.slot_capacity,mode == NgramMode::Ram ? 4u : mode == NgramMode::Hybrid ? 1u : 0u);
        EXPECT_EQ(stats.duplicates,56u);
        EXPECT_EQ(stats.hits,mode == NgramMode::Ram ? 8u : 0u);
        EXPECT_EQ(stats.evictions,mode == NgramMode::Hybrid ? 7u : 0u);
        EXPECT_EQ(stats.source_bytes,mode == NgramMode::Ram ? 512u : 1024u);
    }
    EXPECT_EQ(NgramReader::resident_bytes(NgramMode::Hybrid,512,543),408u);
    reader.configure(parts,NgramMode::Hybrid,545);
    EXPECT_EQ(reader.stats().resident_bytes,544u);
    EXPECT_EQ(reader.stats().slot_capacity,4u);
    std::vector<uint8_t> result(4096);
    reader.batch(hashes,result);
    reader.batch(hashes,result);
    EXPECT_EQ(reader.stats().hits,4u);
    std::filesystem::resize_file(fixture.path,512);
    std::fill(result.begin(),result.end(),42);
    EXPECT_THROW(reader.batch(hashes,result),std::runtime_error);
    EXPECT_EQ(result,std::vector<uint8_t>(4096,42));
    std::ofstream(fixture.path,std::ios::binary).write(source.data(),source.size());
    reader.batch(hashes,result);
    EXPECT_EQ(result,expected);
}

using Q4CudaPle = test_utils::CudaStreamTest;
TEST_F(Q4CudaPle, E4m3ExtremesAndRetry) {
    std::vector<uint8_t> bytes(2048);
    bytes[0] = 0x01;
    bytes[128] = 0xb8;
    CudaVector<uint8_t> rows(2048);
    CudaVector<float> out(2048);
    CudaVector<int> flag(1);
    EXPECT_EQ(launch_ple_decode({rows,2047},{out,2048},2,{flag,1},stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_ple_decode({rows,2048},{out,2048},0,{flag,1},stream), cudaErrorInvalidValue);
    EXPECT_EQ(launch_ple_decode({rows,2048},{out,2048},1,
              {reinterpret_cast<int*>(out.d_ptr),1},stream), cudaErrorInvalidValue);
    for (int last : {0xff, 0x7e}) {
        bytes.back() = uint8_t(last);
        rows.upload(bytes);
        ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
        ASSERT_EQ(launch_ple_decode({rows,2048},{out,2048},.5f,{flag,1},stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        std::vector<int> status;
        flag.download(status);
        ASSERT_EQ(status[0], last == 0xff ? 1 : 0);
    }
    std::vector<float> got;
    out.download(got);
    EXPECT_EQ(got[0], 1.f / 1024);
    EXPECT_EQ(got[128], -.5f);
    EXPECT_EQ(got.back(), 224.f);
}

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

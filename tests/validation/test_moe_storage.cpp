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
#include "q4_schedule.h"
#include "q4_transport.h"
#include "kernels/moe_experts.cuh"
#include "moe_policy.h"
#include "operation_cancelled.h"

namespace {
using blackwell::qwen4::ExclusiveExperts;
namespace cpu = blackwell::qwen4::cpu;
using Q4CudaOffload = test_utils::CudaTest;

ExpertCache::Preload synthetic_bank(size_t experts = 2) {
    return {4, experts, 64, 256, [](size_t key, std::span<uint8_t> dst) {
        std::iota(dst.begin(), dst.end(), static_cast<uint8_t>(key * 64));
    }};
}

using blackwell::moe::ExpertPolicy;
using blackwell::moe::MigrationQueue;
using Q4CudaMigration = test_utils::CudaStreamTest;

namespace q4 = blackwell::qwen4;
using q4::HybridMode;

TEST(Q4CpuOffload, HybridAssignmentsMinimizeJoinAcrossEligibleMasks) {
    std::array<int,8> ids{1,2,7,9,65,123,192,255};
    q4::HybridConfig cfg{HybridMode::dynamic};
    for (unsigned hot = 0; hot < 256; ++hot) {
        for (size_t free : {0u,4u,8u}) {
            const auto plan = q4::schedule(cfg,ids,hot,free,4);
            EXPECT_EQ(plan.cpu_mask & hot,0u);
            EXPECT_EQ(size_t(std::popcount(plan.cpu_mask)),plan.cpu);
            EXPECT_LE(plan.score,plan.gpu_only_score);
            EXPECT_EQ(plan.score,3*plan.p50.join_us+plan.p95.join_us);
            // Equal-size RAM records have the same cost for each cardinality.
            // Iterate every eligible assignment and break ties by count then ID.
            uint64_t best = UINT64_MAX;
            unsigned mask = 0;
            for (unsigned candidate = 0; candidate < 256; ++candidate) {
                if (candidate & hot) continue;
                const auto n = size_t(std::popcount(candidate));
                const auto fixed = q4::schedule({HybridMode::fixed,n},ids,hot,free,4);
                ASSERT_EQ(fixed.cpu,n);
                if (fixed.score < best) {
                    best = fixed.score;
                    mask = candidate;
                }
            }
            EXPECT_EQ(plan.score,best);
            EXPECT_EQ(plan.cpu_mask,mask);
        }
    }
    EXPECT_EQ(q4::schedule({},ids,0,0,4).cpu,0u);
    EXPECT_EQ(q4::schedule({HybridMode::first,1},ids,0x55,0,4).cpu_mask,0xaau);
    EXPECT_EQ(q4::schedule(cfg,ids,0,0,0).cpu,0u);
    EXPECT_EQ(q4::schedule(cfg,ids,0,0,4,10000).cpu,0u);
    EXPECT_GT(q4::schedule(cfg,ids,0,0,4).cpu,0u);
    cfg.limit = 2;
    EXPECT_LE(q4::schedule(cfg,ids,0,0,1).cpu,2u);
    EXPECT_THROW(q4::schedule(cfg,ids,0,0,5),std::invalid_argument);
    EXPECT_THROW(q4::schedule(cfg,ids,256,0,4),std::invalid_argument);
    cfg.threads = 2;
    EXPECT_THROW(q4::schedule(cfg,ids,0,0,4),std::invalid_argument);
    cfg.threads = 1;
    ids[6] = 255;
    EXPECT_THROW(q4::schedule(cfg,ids,0,0,4),std::invalid_argument);
}

TEST_F(Q4CudaOffload, SharedActivationAndPartialBatchesFenceReuse) {
    q4::HybridTransport transfer;
    constexpr size_t width = 2048;
    CudaVector<float> x(width), y(8*width+2);
    x.upload(std::vector<float>(width,6));
    y.upload(std::vector<float>(8*width+2,-1));
    EXPECT_EQ(transfer.pinned_bytes(),9*width*sizeof(float));
    EXPECT_THROW(transfer.input(),std::logic_error);
    EXPECT_THROW(transfer.download(nullptr),std::invalid_argument);
    transfer.download(x.d_ptr);
    transfer.drain(); // discard a pending activation
    for (size_t count = 8; count; --count) {
        transfer.download(x.d_ptr);
        EXPECT_THROW(transfer.download(x.d_ptr),std::logic_error);
        EXPECT_THROW(transfer.upload(y.d_ptr,1),std::logic_error);
        const auto input = transfer.input();
        ASSERT_EQ(input.size(),width);
        ASSERT_EQ(input.back(),6);
        EXPECT_EQ(transfer.input().data(),input.data());
        std::fill_n(transfer.output().data(),count*width,float(count));
        EXPECT_THROW(transfer.upload(y.d_ptr,9),std::invalid_argument);
        transfer.upload(y.d_ptr+1,count);
        EXPECT_THROW(transfer.output(),std::logic_error);
    }
    transfer.drain();
    std::vector<float> rows;
    y.download(rows);
    EXPECT_EQ(rows.front(),-1);
    EXPECT_EQ(rows.back(),-1);
    for (size_t i = 0; i < width*8; ++i) ASSERT_EQ(rows[i+1],float(i/width+1));
}

TEST(Q4CpuOffload, HitBonusExpiresAndClears) {
    ExpertPolicy p(4,0);
    p.enable_hit_bonus();
    p.begin_token(1);
    p.touch_decode(0,false);
    p.touch_decode(0,true);
    p.touch_decode(1,false);
    EXPECT_TRUE(p.prefer_decode_victim(1,0));
    EXPECT_TRUE(p.prefer_victim(0,1));
    for (int i=0; i<1280; ++i) p.touch_decode(1,false);
    EXPECT_TRUE(p.prefer_decode_victim(0,1));
    p.touch_decode(0,true);
    EXPECT_TRUE(p.prefer_decode_victim(1,0));
    p.begin_token(2);
    EXPECT_TRUE(p.prefer_decode_victim(0,1));
    EXPECT_FALSE(p.prefer_decode_victim(1,0));
}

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

    ExpertPolicy grouped(3,2);
    for (int i=0; i<3; ++i) grouped.begin_token(1);
    grouped.touch(0,0,3);
    grouped.touch(1,0,1);
    grouped.touch(2,2,1);
    EXPECT_TRUE(grouped.prefer_victim(1,0)); // frequency wins over recency
    EXPECT_FALSE(grouped.protected_now(2));
    EXPECT_TRUE(grouped.protected_now(0));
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

TEST_F(Q4CudaMigration, EarlyDemandReservesHitsAndRestoresAfterInterruptedUploads) {
    using Point = ExpertCache::FaultPoint;
    ExpertCache::Preload source{16,16,64,16*64,
        [](size_t key,std::span<uint8_t> dst) {
            std::fill(dst.begin(),dst.end(),static_cast<uint8_t>(key));
        }};
    const std::array<int,8> seed{0,1,2,3,4,5,6,7}, mix{8,9,10,11,0,1,2,3};
    size_t submitted = 0, consumed = 0;
    bool fail = false;
    ExpertCache::MigrationConfig cfg{};
    cfg.replicate = cfg.early_demand = true;
    cfg.inject = [&](Point point,size_t) {
        if (point == Point::Uploaded) {
            EXPECT_EQ(consumed,0u);
            ++submitted;
            if (fail && submitted==2) throw std::runtime_error("interrupted upload");
        }
        if (point == Point::Consumed) ++consumed;
    };
    ExpertCache cache(source,8,cfg);
    const auto noop = [](size_t,const uint8_t*) {};
    cache.begin_token(1);
    cache.migrate(0,seed,stream,noop);
    EXPECT_EQ(submitted,8u);
    EXPECT_EQ(consumed,8u);

    CudaVector<uint8_t> captured(8*64);
    auto run = [&](size_t misses) {
        submitted = consumed = 0;
        cache.begin_token(1);
        bool prepared = false;
        cache.migrate(0,mix,stream,[&](size_t rank,const uint8_t* src) {
            EXPECT_TRUE(prepared);
            EXPECT_EQ(rank,consumed);
            EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+rank*64,src,64,
                                      cudaMemcpyDeviceToDevice,stream),cudaSuccess);
        },{},{},{},[&] {
            EXPECT_EQ(submitted,misses);
            EXPECT_EQ(consumed,0u);
            prepared = true;
        });
        EXPECT_EQ(consumed,8u);
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<uint8_t> data;
        captured.download(data);
        for (size_t i = 0; i < data.size(); ++i) ASSERT_EQ(data[i],mix[i/64]);
    };
    run(4); // 0..3 would be the first eviction candidates under LRU.
    EXPECT_EQ(cache.stats().last_hit_mask,0xf0u);
    run(0);
    submitted = consumed = 0;
    cache.begin_token(1);
    fail = true;
    EXPECT_THROW(cache.migrate(0,seed,stream,noop),std::runtime_error);
    EXPECT_EQ(consumed,0u);
    EXPECT_EQ(cache.free_slots(),8u);
    fail = false;
    run(8);

    cache.begin_token(1);
    std::stop_source stop;
    submitted = consumed = 0;
    EXPECT_THROW(cache.migrate(0,seed,stream,noop,stop.get_token(),{},{},
        [&] { stop.request_stop(); }),blackwell::OperationCancelled);
    EXPECT_EQ(consumed,0u);
    EXPECT_EQ(cache.free_slots(),8u);
    run(8);
    EXPECT_EQ(cache.stats().download_bytes,0u);
    EXPECT_EQ(cache.stats().writebacks,0u);
}

TEST_F(Q4CudaMigration, ReplicaRollbackAndOneSlotReuse) {
    ExpertCache::MigrationConfig cfg{1};
    cfg.replicate = true;
    ExpertCache cache(synthetic_bank(4),1,cfg);
    CudaVector<uint8_t> captured(256);
    const std::array<int,4> ids{3,1,2,0};
    for (bool cancel : {true,false}) {
        std::stop_source stop;
        cache.begin_token(1);
        auto run = [&] {
            cache.migrate(0,ids,stream,[&](size_t rank,const uint8_t* src) {
                EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+rank*64,src,64,
                                          cudaMemcpyDeviceToDevice,stream),cudaSuccess);
                if (cancel && rank == 1) stop.request_stop();
            },stop.get_token());
        };
        if (cancel) {
            EXPECT_THROW(run(),blackwell::OperationCancelled);
            EXPECT_EQ(cache.free_slots(),1u);
        } else {
            run();
            EXPECT_TRUE(cache.on_device(0,0));
            EXPECT_EQ(cache.stats().evictions,3u);
        }
    }
    cache.clear();
    EXPECT_EQ(cache.stats().host_experts,4u);
    EXPECT_EQ(cache.stats().download_bytes,0u);
    EXPECT_EQ(cache.stats().writebacks,0u);
    std::vector<uint8_t> data;
    captured.download(data);
    for (size_t i = 0; i < data.size(); ++i)
        ASSERT_EQ(data[i],ids[i/64]*64 + i%64);
}

#ifdef BLACKWELL_QSA_RESEARCH
TEST_F(Q4CudaMigration, ReplicaSerialStreamFirstDemandAndRetry) {
    constexpr size_t count = 2, layers = 3, slots = 2*count+1;
    ExpertCache::Preload source{layers*count,count,64,layers*count*64,
        [](size_t key, std::span<uint8_t> dst) {
            std::fill(dst.begin(),dst.end(),static_cast<uint8_t>(key));
        }};
    ExpertCache::MigrationConfig cfg{1};
    cfg.serial = cfg.replicate = true;
    EXPECT_THROW(ExpertCache(source,slots,cfg),std::invalid_argument);
    cfg.stream_layers = cfg.eager = true;
    EXPECT_THROW(ExpertCache(source,slots,cfg),std::invalid_argument);
    cfg.eager = false;
    ExpertCache cache(source,slots,cfg);
    const std::array<int,1> ids{1};
    cache.begin_token(1);
    cache.prepare_layer(0);
    cache.begin_token(2); // drains any prior worker
    EXPECT_EQ(cache.stats().stream_bytes,0u);

    cache.prepare_layer(0);
    std::stop_source stop;
    EXPECT_THROW(cache.migrate(0,ids,stream,[&](size_t,const uint8_t*) {
        stop.request_stop();
    },stop.get_token()),blackwell::OperationCancelled);
    EXPECT_EQ(cache.stats().stream_bytes,count*64); // no speculative next layer
    EXPECT_EQ(cache.stats().stream_useful_bytes,0u);

    cache.begin_token(3);
    CudaVector<uint8_t> captured(layers*64);
    const auto noop = [](size_t,const uint8_t*) {};
    for (size_t layer = 0; layer < layers; ++layer) {
        cache.prepare_layer(layer);
        cache.migrate(layer,ids,stream,[&](size_t,const uint8_t* src) {
            EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+layer*64,src,64,
                                      cudaMemcpyDeviceToDevice,stream),cudaSuccess);
        });
        cache.migrate(layer,ids,stream,noop); // same bank, no second upload
    }
    cache.begin_token(3);
    cache.migrate(0,ids,stream,noop); // decode still uses persistent demand
    EXPECT_TRUE(cache.on_device(0,1));
    EXPECT_EQ(cache.stats().transient_slots,2*count);
    EXPECT_EQ(cache.stats().stream_bytes,(layers+1)*count*64);
    EXPECT_EQ(cache.stats().stream_useful_bytes,layers*64);
    EXPECT_EQ(cache.stats().upload_bytes,((layers+1)*count+1)*64);
    EXPECT_EQ(cache.stats().download_bytes,0u);
    cache.clear();
    std::vector<uint8_t> data;
    captured.download(data);
    for (size_t i = 0; i < data.size(); ++i)
        ASSERT_EQ(data[i],(i/64)*count + 1);
}

#endif

TEST_F(Q4CudaMigration, ReplicaLayerStreamCancelRetryAndDecodeRetention) {
    constexpr size_t count = 19, layers = 5, slots = 2*count+1;
    ExpertCache::Preload source{layers*count,count,64,layers*count*64,
        [](size_t key, std::span<uint8_t> dst) {
            std::fill(dst.begin(),dst.end(),static_cast<uint8_t>(key));
        }};
    ExpertCache::MigrationConfig cfg{1};
    cfg.stream_layers = true;
    EXPECT_THROW(ExpertCache(source,slots,cfg),std::invalid_argument);
    cfg.replicate = true;
    EXPECT_THROW(ExpertCache(source,slots-1,cfg),std::invalid_argument);
    cfg.eager = true;
    ExpertCache cache(source,slots,cfg);
    EXPECT_EQ(cache.pinned_bytes(),16*64u);
    EXPECT_EQ(cache.device_bytes(),slots*64u);
    EXPECT_EQ(cache.stats().transient_slots,2*count);
    EXPECT_EQ(cache.free_slots(),1u);
    const std::array<int,3> ids{18,7,0};
    std::stop_source stop;
    cache.begin_token(1);
    cache.prepare_layer(0,stop.get_token());
    EXPECT_THROW(cache.migrate(0,ids,stream,[&](size_t,const uint8_t*) {
        stop.request_stop();
    },stop.get_token()),blackwell::OperationCancelled);
    const auto prior = cache.stats();
    const std::array<int,1> seed{1};
    const auto noop = [](size_t,const uint8_t*) {};
    cache.begin_token(2);
    cache.migrate(0,seed,stream,noop);
    CudaVector<uint8_t> captured(layers*ids.size()*64);
    cache.begin_token(2);
    for (size_t layer = 0; layer < layers; ++layer) {
        cache.prepare_layer(layer);
        cache.migrate(layer,ids,stream,[&](size_t rank,const uint8_t* src) {
            auto* dst = captured.d_ptr + (layer*ids.size()+rank)*64;
            EXPECT_EQ(cudaMemcpyAsync(dst,src,64,cudaMemcpyDeviceToDevice,stream),cudaSuccess);
        });
    }
    cache.begin_token(2); // decode without prepare_layer must use the persistent slot
    EXPECT_TRUE(cache.on_device(0,1));
    cache.migrate(0,seed,stream,noop);
    EXPECT_EQ(cache.stats().last_hit_mask,1u);
    EXPECT_EQ(cache.stats().stream_bytes-prior.stream_bytes,layers*count*64);
    EXPECT_EQ(cache.stats().stream_useful_bytes-prior.stream_useful_bytes,layers*ids.size()*64);
    EXPECT_EQ(cache.stats().upload_bytes-prior.upload_bytes,(layers*count+1)*64);
    cache.clear();
    EXPECT_EQ(cache.stats().host_experts,layers*count);
    EXPECT_EQ(cache.stats().download_bytes,0u);
    std::vector<uint8_t> data;
    captured.download(data);
    for (size_t i = 0; i < data.size(); ++i)
        ASSERT_EQ(data[i],(i/64/ids.size())*count + ids[(i/64)%ids.size()]);
}

TEST_F(Q4CudaMigration, ReclaimBothBanksAndResumePrefill) {
    constexpr size_t count = 3, layers = 4, slots = 2*count+1;
    ExpertCache::Preload source{layers*count,count,61,layers*count*64,
        [](size_t key,std::span<uint8_t> dst) {
            std::fill(dst.begin(),dst.end(),static_cast<uint8_t>(key+1));
        }};
    const std::array<int,3> ids{0,1,2};
    const std::array<int,1> seed{0};
    const std::array<uint8_t,3> masks{1,2,3};
    const auto noop = [](size_t,const uint8_t*) {};
    for (bool eager : {false,true}) {
        ExpertCache::MigrationConfig cfg{1};
        cfg.replicate = cfg.reclaim_banks = true;
        EXPECT_THROW(ExpertCache(source,slots,cfg),std::invalid_argument);
        cfg.stream_layers = true;
        cfg.eager = eager;
        bool fail = false;
        cfg.inject = [&](ExpertCache::FaultPoint point,size_t rank) {
            if (fail && point == ExpertCache::FaultPoint::Uploaded && rank == 1)
                throw std::runtime_error("injected partial tail upload");
        };
        ExpertCache cache(source,slots,cfg);
        EXPECT_EQ(cache.device_bytes(),slots*64);
        EXPECT_EQ(cache.free_slots(),1u);
        cache.begin_token(1);
        cache.migrate(3,seed,stream,noop); // keep one persistent entry
        EXPECT_EQ(cache.stats().transient_slots,0u);
        EXPECT_EQ(cache.free_slots(),2*count);
        cache.begin_token(1,2); // small grouped tail uses demand slots
        for (size_t layer=0; layer<2; ++layer)
            cache.migrate(layer,ids,stream,noop,{},masks);
        EXPECT_EQ(cache.free_slots(),0u);
        EXPECT_EQ(cache.stats().peak_device_experts,slots);
        CudaVector<uint8_t> captured(3*count*64);
        const auto capture = [&](size_t offset) {
            return [&,offset](size_t rank,const uint8_t* src) {
                EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+(offset+rank)*64,src,64,
                                          cudaMemcpyDeviceToDevice,stream),cudaSuccess);
            };
        };
        cache.begin_token(1);
        cache.migrate(1,ids,stream,capture(0));
        EXPECT_EQ(cache.stats().last_hit_mask,7u);
        // No host join between queued tail readers and the next bank writers.
        cache.begin_token(1);
        cache.prepare_layer(0);
        EXPECT_EQ(cache.stats().transient_slots,2*count);
        EXPECT_EQ(cache.stats().evictions,2*count);
        EXPECT_EQ(cache.stats().device_experts,1u);
        EXPECT_TRUE(cache.on_device(3,0));
        for (size_t layer=0; layer<2; ++layer)
            for (int id : ids) EXPECT_FALSE(cache.on_device(layer,id));
        cache.migrate(0,ids,stream,capture(count));
        cache.begin_token(1); // drains unused lookahead
        cache.migrate(3,seed,stream,noop);
        EXPECT_EQ(cache.stats().last_hit_mask,1u);
        cache.migrate(2,ids,stream,capture(2*count));
        EXPECT_EQ(cache.stats().last_hit_mask,0u);
        for (int id : ids) EXPECT_TRUE(cache.on_device(2,id));
        fail = true;
        EXPECT_THROW(cache.migrate(1,ids,stream,noop),std::runtime_error);
        EXPECT_EQ(cache.stats().device_experts,0u);
        EXPECT_EQ(cache.free_slots(),1u);
        fail = false;
        cache.begin_token(2);
        cache.prepare_layer(0);
        std::stop_source stop;
        EXPECT_THROW(cache.migrate(0,ids,stream,[&](size_t,const uint8_t*) {
            stop.request_stop();
        },stop.get_token()),blackwell::OperationCancelled);
        cache.begin_token(3);
        cache.migrate(1,ids,stream,noop);
        EXPECT_EQ(cache.stats().last_hit_mask,0u);
        for (int id : ids) EXPECT_TRUE(cache.on_device(1,id));
        cache.clear();
        EXPECT_EQ(cache.stats().transient_slots,2*count);
        EXPECT_EQ(cache.stats().download_bytes,0u);
        EXPECT_EQ(cache.device_bytes(),slots*64);
        std::vector<uint8_t> bytes;
        captured.download(bytes);
        const std::array<size_t,3> expected_layers{1,0,2};
        for (size_t i=0; i<bytes.size(); ++i) {
            const size_t key = expected_layers[i/64/count]*count + i/64%count;
            ASSERT_EQ(bytes[i],i%64 < 61 ? key+1 : 0);
        }
    }
}

TEST_F(Q4CudaMigration, ReplicaWideCountsRollbackRetryAndDestruction) {
    constexpr size_t experts = 17, layers = 3;
    ExpertCache::Preload source{layers*experts,experts,64,layers*experts*64,
        [](size_t key,std::span<uint8_t> dst) {
            std::fill(dst.begin(),dst.end(),static_cast<uint8_t>(key));
        }};
    const std::array<int,2> ids{16,0};
    const std::array<ExpertCache::RowUse,2> wide{{{1024,1023},{1,96}}};
    const auto noop = [](size_t,const uint8_t*) {};
    CudaVector<uint8_t> captured(128);
    for (bool eager : {false,true}) {
        for (bool streaming : {false,true}) {
            if (eager && !streaming) continue;
            bool fail = true;
            ExpertCache::MigrationConfig cfg{1};
            cfg.replicate = true;
            cfg.stream_layers = streaming;
            cfg.eager = eager;
            cfg.inject = [&](ExpertCache::FaultPoint point,size_t) {
                if (fail && point == ExpertCache::FaultPoint::Commit)
                    throw std::runtime_error("injected post-enqueue failure");
            };
            {
                ExpertCache cache(source,2*experts+1,cfg);
                EXPECT_THROW(cache.begin_token(1,1025),std::invalid_argument);
                EXPECT_EQ(cache.begin_token(1,1024),1024u);
                cache.prepare_layer(0);
                auto invalid = wide;
                invalid[0].last = 1022;
                EXPECT_THROW(cache.migrate(0,ids,stream,noop,{},{},invalid),std::invalid_argument);
                EXPECT_THROW(cache.migrate(0,ids,stream,noop,{},{},wide),std::runtime_error);
                EXPECT_EQ(cache.stats().grouped_savings,0u);
                fail = false;
                EXPECT_EQ(cache.begin_token(1,1024),2048u);
                cache.prepare_layer(0);
                cache.migrate(0,ids,stream,[&](size_t rank,const uint8_t* src) {
                    ASSERT_EQ(cudaMemcpyAsync(captured.d_ptr+rank*64,src,64,
                        cudaMemcpyDeviceToDevice,stream),cudaSuccess);
                },{},{},wide);
                EXPECT_EQ(cache.stats().grouped_savings,1023u);
                EXPECT_EQ(cache.stats().download_bytes,0u);
                // No clear or synchronization here. Destruction owns the
                // outstanding consumer event and any next-layer upload.
            }
            std::vector<uint8_t> bytes;
            captured.download(bytes);
            for (size_t i=0;i<bytes.size();++i) ASSERT_EQ(bytes[i],ids[i/64]);
        }
    }
}

TEST_F(Q4CudaMigration, ActiveReaderBlocksOnlyItsOwnMove) {
    ExpertCache cache(synthetic_bank(4),1,{2});
    cache.begin_token(1);
    auto hold = cache.lease_host(0,0);
    const std::array<int,2> conflict{2,0}, other{1,2};
    int calls = 0;
    const auto consume = [&](size_t,const uint8_t*) {
        ++calls;
        EXPECT_THROW((void)cache.lease_host(0,3),std::logic_error);
    };
    EXPECT_THROW(cache.migrate(0,conflict,stream,consume),std::logic_error);
    EXPECT_EQ(calls,0);
    cache.migrate(0,other,stream,consume);
    EXPECT_EQ(calls,2);
    EXPECT_EQ(hold.bytes().back(),63);
    hold = {};
    cache.migrate(0,conflict,stream,consume);
    EXPECT_TRUE(cache.on_device(0,0));
    EXPECT_THROW((void)cache.lease_host(0,0),std::logic_error);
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

TEST_F(Q4CudaMigration, GroupedDemandAccountsForEveryRowAndLastUse) {
    ExpertCache cache(synthetic_bank(4),2,{2});
    const std::array<int,2> ids{0,1};
    const std::array<uint8_t,2> masks{7,4};
    size_t calls = 0;
    const auto consume = [&](size_t,const uint8_t*) { ++calls; };
    EXPECT_EQ(cache.begin_token(1,3),3u);
    EXPECT_THROW(cache.migrate(0,ids,stream,consume),std::invalid_argument);
    for (uint8_t bad : std::array<uint8_t,2>{0,8}) {
        const std::array<uint8_t,2> invalid{1,bad};
        EXPECT_THROW(cache.migrate(0,ids,stream,consume,{},invalid),std::invalid_argument);
    }
    EXPECT_EQ(calls,0u);
    cache.migrate(0,ids,stream,consume,{},masks);
    EXPECT_EQ(calls,2u);
    EXPECT_EQ(cache.stats().misses,2u);
    EXPECT_EQ(cache.stats().peak_device_experts,2u);
    EXPECT_EQ(cache.stats().grouped_savings,2u);
    EXPECT_EQ(cache.begin_token(1),4u);
    const std::array<int,1> next{2};
    cache.migrate(0,next,stream,consume);
    EXPECT_TRUE(cache.on_device(0,0)); // same last row as #1, three demands
    EXPECT_FALSE(cache.on_device(0,1));
    EXPECT_EQ(cache.stats().soft_evictions,1u);

    cache.clear();
    EXPECT_EQ(cache.begin_token(1,3),7u);
    const std::array<uint8_t,2> earlier{4,1};
    cache.migrate(0,ids,stream,consume,{},earlier);
    cache.migrate(0,next,stream,consume,{},std::array<uint8_t,1>{4});
    EXPECT_TRUE(cache.on_device(0,0)); // #1 demanded only in row zero
    EXPECT_FALSE(cache.on_device(0,1));
    EXPECT_EQ(cache.stats().soft_evictions,1u);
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
        },stop.get_token()),blackwell::OperationCancelled);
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
    EXPECT_THROW((void)cancelled.get(), blackwell::OperationCancelled);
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

TEST_F(Q4CudaOffload, BoundedTeamBatchSharesInputAndDrainsBeforeRelease) {
    using Record = q4::Nvfp4Record;
    ExpertCache::Preload source{2, 2, Record::raw, 2*Record::stride,
        [](size_t id, std::span<uint8_t> dst) { test_utils::fill_cpu_expert(dst,id==0); }};
    ExclusiveExperts cache(source,1);
    std::array<float,2048> input{6};
    std::vector<float> rows(8*2048);
    std::array<blackwell::moe::HostLease,9> leases;
    for (int i=0; i<9; ++i) leases[i] = cache.lease_host(0,i%2);
    std::future<void> pending;
    cpu::BatchTiming times;
    {
        cpu::Team team(2);
        const auto batch = std::span(leases).first(8);
        EXPECT_THROW(team.submit_batch(batch,input,std::span(rows).first(1),cpu::Isa::automatic),
                     std::invalid_argument);
        EXPECT_THROW(team.submit_batch(batch,std::span(rows).first(2048),rows,cpu::Isa::automatic),
                     std::invalid_argument);
        rows.resize(9*2048);
        EXPECT_THROW(team.submit_batch(leases,input,rows,cpu::Isa::automatic),std::invalid_argument);
        rows.resize(8*2048);
        pending = team.submit_batch(batch,input,rows,cpu::Isa::automatic,{},&times);
        EXPECT_THROW(leases[0].bytes(),std::logic_error);
    }
    pending.get();
    EXPECT_LE(times.started,times.finished);
    for (size_t i=0; i<8; ++i) {
        EXPECT_EQ(rows[i*2048],i%2 ? -2.109375f : -5.0625f);
        EXPECT_EQ(rows[i*2048+2047],-rows[i*2048]);
    }
    EXPECT_EQ(cache.host_completions(0,0),4u);
    EXPECT_EQ(cache.host_completions(0,1),4u);
}

TEST_F(Q4CudaOffload, HybridOneSlotOrderedJoinAbortAndReuse) {
    using Record = q4::Nvfp4Record;
    ExpertCache::Preload source{8,8,Record::raw,8*Record::stride,
        [](size_t id, std::span<uint8_t> dst) { test_utils::fill_cpu_expert(dst,id%2==0); }};
    if (cpu::resolve(cpu::Isa::ordered) != cpu::Isa::ordered) {
        EXPECT_THROW(ExclusiveExperts(source,1,{2},{HybridMode::dynamic}),std::runtime_error);
        return;
    }
    constexpr size_t width = 2048;
    CudaVector<float> x(width), down(8*width), gpu(8*width), join(width), scores(8);
    CudaVector<int> flags(ExclusiveExperts::batch_flags), ranks(8);
    std::vector<float> input(width), gpu_rows(8*width);
    input[0] = 6;
    std::array<int,8> ids{0,1,2,3,4,5,6,7};
    std::array<float,8> weights{1,2,3,4,5,6,7,4};
    for (int j=0; j<8; ++j) {
        weights[j] /= 32;
        std::fill_n(gpu_rows.data()+width*j,width,float(10+j));
    }
    gpu.upload(gpu_rows);
    scores.upload(std::vector<float>(weights.rbegin(),weights.rend()));
    ranks.upload({7,6,5,4,3,2,1,0});
    enum class Fault { None, Before, Download, Worker, Compute, Status };
    for (auto mode : {HybridMode::fixed,HybridMode::dynamic,HybridMode::first}) {
        ExclusiveExperts cache(source,1,{2},{mode,4});
        auto run = [&](Fault fault) {
            std::stop_source stop;
            if (fault == Fault::Before) stop.request_stop();
            input[0] = fault == Fault::Worker ? std::numeric_limits<float>::infinity() : 6.f;
            x.upload(input);
            cache.begin_token(1);
            return cache.hybrid_dispatch(0,ids,weights,x.d_ptr,down.d_ptr,flags.d_ptr,[&] {
                if (fault == Fault::Download) stop.request_stop();
                EXPECT_EQ(cudaMemsetAsync(flags.d_ptr,0,ExclusiveExperts::batch_flags*sizeof(int)),cudaSuccess);
                EXPECT_EQ(cudaMemsetAsync(join.d_ptr,0,width*sizeof(float)),cudaSuccess);
            },[&](int id,const uint8_t*,float* out,int* status) {
                if (fault == Fault::Compute) stop.request_stop();
                EXPECT_EQ(cudaMemcpyAsync(out,gpu.d_ptr+id*width,width*sizeof(float),
                                          cudaMemcpyDeviceToDevice,cache.stream()),cudaSuccess);
                EXPECT_EQ(cudaMemsetAsync(status,fault == Fault::Status ? 1 : 0,
                         ExclusiveExperts::flags_per_expert*sizeof(int),cache.stream()),cudaSuccess);
            },stop.get_token());
        };
        if (mode == HybridMode::fixed) {
            ids[7] = 6;
            EXPECT_THROW(run(Fault::None),std::invalid_argument);
            ids[7] = 7;
            EXPECT_EQ(cache.stats().host_leases,0u);
            for (auto f : {Fault::Before,Fault::Download,Fault::Worker,Fault::Compute,Fault::Status}) {
                if (f == Fault::Worker) {
                    EXPECT_THROW(run(f),std::invalid_argument);
                } else if (f == Fault::Status) {
                    EXPECT_THROW(run(f),std::runtime_error);
                } else {
                    EXPECT_THROW(run(f),blackwell::OperationCancelled);
                }
                cache.cancel();
                EXPECT_EQ(cache.stats().host_experts,8u);
            }
        }
        for (int iter=0; iter<4; ++iter) {
            const auto prior = cache.worker_stats();
            const auto offsets = run(Fault::None);
            const auto plan = cache.last_row().plan;
            const auto stats = cache.worker_stats();
            const auto lanes = (std::min)(stats.teams,plan.cpu);
            EXPECT_EQ(stats.submitted-prior.submitted,lanes);
            EXPECT_EQ(stats.completed-prior.completed,lanes);
            EXPECT_EQ(stats.failed_rows,prior.failed_rows);
            EXPECT_GE(stats.peak_busy,lanes);
            EXPECT_LE(stats.peak_busy,stats.teams);
            if (mode == HybridMode::fixed) EXPECT_EQ(plan.cpu,4u);
            if (mode == HybridMode::first) EXPECT_EQ(plan.cpu,8u);
            EXPECT_EQ(cache.stats().host_experts+cache.stats().device_experts,8u);
            std::bitset<8> seen;
            float expected[2]{};
            for (size_t i=0; i<8; ++i) {
                ASSERT_LT(offsets[i],8u);
                EXPECT_FALSE(seen.test(offsets[i]));
                seen.set(offsets[i]);
                blackwell::moe::scatter_add(down.d_ptr+width*offsets[i],ranks.d_ptr+i,
                    scores.d_ptr,1,width,8,join.d_ptr,nullptr);
                const bool on_cpu = plan.cpu_mask & (1u<<i);
                if (on_cpu) EXPECT_FALSE(cache.on_device(0,int(i)));
                const float v = on_cpu ? (i%2 ? -2.109375f : -5.0625f) : float(10+i);
                expected[0] += weights[i]*v;
                expected[1] += weights[i]*(on_cpu ? -v : v);
            }
            std::vector<float> actual;
            join.download(actual);
            for (size_t j=0; j<width; ++j) ASSERT_EQ(actual[j],expected[j%2]);
        }
        cache.cancel();
        EXPECT_EQ(cache.stats().host_experts,8u);
        EXPECT_EQ(cache.stats().bytes_read,8*Record::raw);
    }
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

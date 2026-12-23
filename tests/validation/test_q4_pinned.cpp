#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/memory_pool.h"
#include "core/moe_dma.h"
#include "core/operation_cancelled.h"
#include "core/q4_tuning.h"
#include "core/q4_weights.h"

namespace {
using namespace blackwell;
using namespace blackwell::qwen4;
using moe::ExpertCache;
using Q4CudaPinned = test_utils::CudaStreamTest;

TEST_F(Q4CudaPinned, FragmentedRecordIncludesScalesAndPadding) {
    constexpr size_t bytes=Nvfp4Record::stride;
    PinnedHostPool host(2*bytes);
    auto* src=static_cast<uint8_t*>(host.base());
    auto* dst=src+bytes;
    CudaVector<uint8_t> slot(bytes);
    EXPECT_EQ(moe::detail::decode_chunk(nullptr),0u);
    EXPECT_THROW(moe::detail::decode_chunk("0"),std::invalid_argument);
    EXPECT_THROW(moe::detail::decode_chunk("192"),std::invalid_argument);
    EXPECT_THROW(moe::detail::decode_chunk("128x"),std::invalid_argument);
    struct Case { const char* setting; size_t pieces; };
    for (auto [setting,expected]:std::array<Case,6>{{
            {"",1},{"64",28},{"128",14},{"256",7},{"512",4},{"1024",2}}}) {
        for (size_t i=0;i<bytes;++i) src[i]=uint8_t(i*13+expected);
        const size_t chunk=moe::detail::decode_chunk(setting);
        size_t end=0,pieces=0;
        moe::detail::upload_pieces(bytes,chunk,[&](size_t offset,size_t n) {
            ASSERT_EQ(offset,end);
            ASSERT_GT(n,0u);
            ASSERT_LE(n,bytes-offset);
            if (chunk && offset+n<bytes) EXPECT_EQ(n,chunk);
            EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(slot.d_ptr+offset,src+offset,n,cudaMemcpyHostToDevice,stream));
            end+=n;
            ++pieces;
        });
        EXPECT_EQ(end,bytes);
        EXPECT_EQ(pieces,expected);
        ASSERT_EQ(cudaSuccess,cudaMemcpyAsync(dst,slot.d_ptr,bytes,cudaMemcpyDeviceToHost,stream));
        ASSERT_EQ(cudaSuccess,cudaStreamSynchronize(stream));
        ASSERT_TRUE(std::equal(src,src+bytes,dst));
    }
}

TEST(Q4CpuPinned, FullBankAndAuxiliaryAdmissionIsAtomic) {
    constexpr size_t MiB = 1ull<<20;
    Q4Plan p;
    p.schedule = Execution::gpu;
    p.batched_prefill = true;
    p.prefill_mode = PrefillMode::wide;
    p.chunk = p.prefill_width = 1024;
    p.residency = ExpertResidency::replicated;
    p.transfer = ExpertTransfer::late;
    p.kv = KvStorage::ram;
    p.kv_slots = 2048;
    p.kv_async = true;
    p.ram_budget = 44000*MiB;
    p.vram_budget = 9216*MiB;
    p.pinned_budget = 96*MiB;
    plan_chat_resources(p,12320,768,false);
    const auto staged = p;
    EXPECT_EQ(p.expert_pin,16*Nvfp4Record::stride);
    p.pinned_experts = true;
    EXPECT_THROW(plan_chat_resources(p,12320,768,false),std::invalid_argument);
    EXPECT_EQ(p.expert_pin,staged.expert_pin);
    EXPECT_EQ(p.pinned_bytes,staged.pinned_bytes);
    const auto required = TextWeights::bank + staged.kv_pin + staged.workspace_pin + staged.other_pin;
    p.pinned_budget = required-1;
    EXPECT_THROW(plan_chat_resources(p,12320,768,false),std::invalid_argument);
    p.pinned_budget = required;
    plan_chat_resources(p,12320,768,false);
    EXPECT_EQ(p.pinned_bytes,required);
    EXPECT_EQ(p.expert_pin,TextWeights::bank);
    EXPECT_EQ(p.vram_bytes,staged.vram_bytes);
    EXPECT_LE(p.ram_bytes,staged.ram_bytes);
    p.ram_budget = p.ram_bytes-1;
    EXPECT_THROW(plan_chat_resources(p,12320,768,false),std::runtime_error);
    p.ram_budget = 44000*MiB;
    p.residency = ExpertResidency::exclusive;
    EXPECT_THROW(plan_chat_resources(p,12320,768,false),std::invalid_argument);
}

constexpr size_t per_layer = 9, layers = 3, records = layers*per_layer;
constexpr size_t raw = 120, stride = ExpertCache::aligned_stride(raw);
constexpr size_t bank_bytes = records*stride;
constexpr std::array<int,3> route{8,3,0}; // includes the one-record tail of a layer upload

void check_pinned(const uint8_t* src) {
    cudaPointerAttributes a{};
    ASSERT_EQ(cudaSuccess,cudaPointerGetAttributes(&a,src));
    EXPECT_EQ(a.type,cudaMemoryTypeHost);
    EXPECT_EQ(a.hostPointer,src);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(src)%16,0u);
}

struct Bank {
    std::array<const uint8_t*,records> destinations{};
    size_t reads = 0;
    ExpertCache::Preload source(size_t fail = records) {
        return {records,per_layer,raw,bank_bytes,[this,fail](size_t key,std::span<uint8_t> dst) {
            ++reads;
            check_pinned(dst.data());
            if (key == fail) throw std::runtime_error("injected partial checkpoint read");
            EXPECT_EQ(dst.size(),raw);
            if (key%per_layer) EXPECT_EQ(destinations[key-1]+stride,dst.data());
            destinations[key] = dst.data();
            std::fill(dst.begin(),dst.end(),uint8_t(key+1));
        }};
    }
};

TEST_F(Q4CudaPinned, RejectBeforePreloadAndRecoverPartialConstruction) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget = bank_bytes;
    EXPECT_THROW(ExpertCache(bank.source(),1,cfg),std::invalid_argument);
    cfg.replicate = true;
    --cfg.direct_budget;
    EXPECT_THROW(ExpertCache(bank.source(),1,cfg),std::invalid_argument);
    EXPECT_EQ(bank.reads,0u);
    ++cfg.direct_budget;
    EXPECT_THROW(ExpertCache(bank.source(per_layer+1),1,cfg),std::runtime_error);
    ASSERT_EQ(bank.reads,per_layer+2);
    bank.reads = 0;
    moe::HostLease last;
    {
        ExpertCache cache(bank.source(),1,cfg);
        EXPECT_EQ(cache.pinned_bytes(),bank_bytes);
        EXPECT_EQ(cache.stats().verified_records,records);
        EXPECT_EQ(bank.reads,records);
        last = cache.lease_host(1,8);
        EXPECT_EQ(last.bytes().data(),bank.destinations[per_layer+8]);
    }
    // A surviving lease retains the page-locked layer even after teardown.
    check_pinned(last.bytes().data());
    EXPECT_EQ(last.bytes().back(),per_layer+9);
}

TEST_F(Q4CudaPinned, DirectEvictionFailedUploadCancellationAndRetry) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.replicate = true;
    cfg.direct_budget = bank_bytes;
    bool fail = true;
    cfg.inject = [&](ExpertCache::FaultPoint point,size_t rank) {
        if (fail && rank==1 && point==ExpertCache::FaultPoint::Uploaded)
            throw std::runtime_error("injected after direct enqueue");
    };
    CudaVector<uint8_t> result(route.size()*stride);
    ExpertCache cache(bank.source(),1,cfg);
    const auto copy = [&](size_t rank,const uint8_t* ptr) {
        EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(result.d_ptr+rank*stride,ptr,stride,
                                              cudaMemcpyDeviceToDevice,stream));
    };
    cache.begin_token(1);
    EXPECT_THROW(cache.migrate(1,route,stream,copy),std::runtime_error);
    EXPECT_EQ(cache.stats().direct_bytes,2*stride);
    EXPECT_EQ(cache.free_slots(),1u);
    fail = false;
    cache.begin_token(1);
    std::stop_source stop;
    EXPECT_THROW(cache.migrate(1,route,stream,[&](size_t rank,const uint8_t* ptr) {
        copy(rank,ptr);
        stop.request_stop();
    },stop.get_token()),OperationCancelled);
    EXPECT_EQ(cache.stats().cancellations,2u);
    EXPECT_EQ(cache.free_slots(),1u);
    cache.begin_token(2);
    cache.migrate(1,route,stream,copy);
    const auto uploaded = cache.stats().upload_bytes;
    EXPECT_EQ(uploaded,cache.stats().direct_bytes);
    EXPECT_EQ(cache.stats().evictions,2u);
    cache.begin_token(2);
    cache.migrate(1,std::array<int,1>{route.back()},stream,[](size_t,const uint8_t*) {});
    EXPECT_EQ(cache.stats().hits,1u);
    EXPECT_EQ(cache.stats().upload_bytes,uploaded);
    cache.clear();
    EXPECT_EQ(cache.stats().download_bytes,0u);
    EXPECT_EQ(cache.stats().writebacks,0u);
    EXPECT_EQ(cache.stats().staged_bytes,0u);
    EXPECT_EQ(bank.reads,records);
    for (int id : route) {
        const auto lease = cache.lease_host(1,id);
        EXPECT_EQ(lease.bytes().data(),bank.destinations[per_layer+size_t(id)]);
        check_pinned(lease.bytes().data());
    }
    std::vector<uint8_t> data;
    result.download(data);
    for (size_t i=0;i<data.size();++i)
        ASSERT_EQ(data[i],i%stride<raw ? int(per_layer)+route[i/stride]+1 : 0);
}

void group_failure(cudaStream_t stream, bool query) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget = bank_bytes;
    cfg.stream_layers = cfg.replicate = cfg.reclaim_banks = cfg.early_demand = cfg.group_decode = true;
    cfg.query_demand = query;
    using Point = ExpertCache::FaultPoint;
    auto fail_at = Point::Uploaded;
    bool fail = false;
    cfg.inject = [&](Point point,size_t rank) {
        if (fail && fail_at==point && rank==7) throw std::runtime_error("injected group failure");
    };
    constexpr size_t n = 8;
    ExpertCache cache(bank.source(),2*per_layer+n,cfg);
    CudaVector<uint8_t> data(n*stride);
    const std::array<int,n> ids{0,1,2,3,4,5,6,7};
    auto batch = [&](size_t layer) {
        cache.begin_token(1);
        cache.migrate(layer,ids,stream,{}, {},{},{},[] {},
            [&](std::span<const uint8_t* const> src) {
                for (size_t j=0;j<n;++j)
                    EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(data.d_ptr+j*stride,src[j],stride,
                                                         cudaMemcpyDeviceToDevice,stream));
            });
    };
    for (Point step : {Point::Uploaded,Point::Consumed,Point::Commit}) {
        cache.begin_token(1);
        cache.prepare_layer(0);
        cache.migrate(0,ids,stream,[](size_t,const uint8_t*) {});
        batch(0);
        fail_at = step;
        fail = true;
        EXPECT_THROW(batch(1),std::runtime_error);
        EXPECT_EQ(cache.free_slots(),n);
        for (size_t layer : {0u,1u}) for (int id : ids) EXPECT_FALSE(cache.on_device(layer,id));
        fail = false;
        batch(1);
        EXPECT_EQ(cache.stats().last_hit_mask,0u);
        batch(1);
        EXPECT_EQ(cache.stats().last_hit_mask,255u);
        std::vector<uint8_t> output;
        data.download(output);
        for (size_t i=0;i<output.size();++i)
            ASSERT_EQ(output[i],i%stride<raw ? per_layer+i/stride+1 : 0);
        cache.clear();
    }
    EXPECT_EQ(cache.stats().staged_bytes,0u);
    EXPECT_EQ(cache.stats().download_bytes,0u);
}

TEST_F(Q4CudaPinned, GroupFailureAfterEarlyUploadsClearsBothMaps) {
    group_failure(stream,false);
}

TEST_F(Q4CudaPinned, QueryPreservesUploadFencesAndRecovery) {
    Bank bank;
    ExpertCache::MigrationConfig invalid{};
    invalid.inline_scales = true;
    EXPECT_THROW(ExpertCache(bank.source(),8,invalid),std::invalid_argument);
    invalid.inline_scales = false;
    invalid.query_demand = true;
    EXPECT_THROW(ExpertCache(bank.source(),8,invalid),std::invalid_argument);
    group_failure(stream,true);
}

TEST_F(Q4CudaPinned, DeferredReplicaTagsStayPrivateThroughStatusAndAbort) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget=bank_bytes;
    cfg.replicate=cfg.early_demand=cfg.group_decode=cfg.defer_status=true;
    ExpertCache cache(bank.source(),8,cfg);
    const std::array<int,8> ids{0,1,2,3,4,5,6,7};
    std::array<int,56> status{};
    auto issue = [&](size_t layer) {
        cache.begin_token(1);
        cache.migrate(layer,ids,stream,{}, {},{},{},[] {},
            [](std::span<const uint8_t* const>){});
    };
    issue(0);
    EXPECT_TRUE(cache.pending_group());
    EXPECT_THROW((void)cache.free_slots(),std::logic_error);
    EXPECT_EQ(cache.stats().batches,0u);
    status.back()=1;
    EXPECT_THROW(cache.finish_group(status),std::runtime_error);
    EXPECT_EQ(cache.free_slots(),8u);
    status.back()=0;
    issue(0);
    cache.finish_group(status);
    EXPECT_EQ(cache.stats().last_hit_mask,0u);
    issue(0);
    cache.finish_group(status);
    EXPECT_EQ(cache.stats().last_hit_mask,255u);
    issue(1);
    std::stop_source cancel;
    cancel.request_stop();
    EXPECT_THROW(cache.finish_group(status,cancel.get_token()),OperationCancelled);
    EXPECT_EQ(cache.free_slots(),8u);
    issue(1);
    cache.clear();
    EXPECT_FALSE(cache.pending_group());
    issue(layers-1);
    EXPECT_FALSE(cache.pending_group());
    EXPECT_EQ(cache.stats().last_hit_mask,0u);
}

TEST_F(Q4CudaPinned, MixedDeferredErrorInvalidatesBothPhasesBeforeRetry) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget = bank_bytes;
    cfg.replicate = cfg.early_demand = cfg.group_decode = cfg.defer_status = true;
    cfg.split_decode = cfg.query_demand = true;
    ExpertCache cache(bank.source(),8,cfg);
    std::array<int,56> status{};
    unsigned seen = 0;
    auto issue = [&](std::array<int,8> ids) {
        cache.begin_token(1);
        cache.migrate(0,ids,stream,{}, {},{},{},[] {},
            [](std::span<const uint8_t* const>){},
            [&](std::span<const uint8_t* const>,unsigned hits) {
                EXPECT_EQ(seen,0u);
                seen = hits;
            });
    };
    issue({0,1,2,3,4,5,6,7});
    cache.finish_group(status);
    issue({1,2,3,4,5,6,7,8});
    EXPECT_EQ(seen,127u);
    EXPECT_TRUE(cache.pending_group());
    status.back() = 1;
    EXPECT_THROW(cache.finish_group(status),std::runtime_error);
    EXPECT_EQ(cache.free_slots(),8u);
    status.back() = 0;
    issue({1,2,3,4,5,6,7,8});
    cache.finish_group(status);
    EXPECT_EQ(cache.stats().last_hit_mask,0u);
}

TEST_F(Q4CudaPinned, SplitCancellationDrainsResidentReadersAndIncomingDma) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget = bank_bytes;
    cfg.stream_layers = cfg.replicate = cfg.reclaim_banks = cfg.early_demand = cfg.split_decode = true;
    EXPECT_THROW(ExpertCache(bank.source(),2*per_layer+8,cfg),std::invalid_argument);
    cfg.group_decode = true;
    cfg.query_demand = true;
    ExpertCache cache(bank.source(),2*per_layer+8,cfg);
    CudaVector<uint8_t> data(8*stride);
    constexpr std::array<int,4> seed{1,3,5,7};
    constexpr std::array<int,8> ids{0,1,2,3,4,5,6,7};
    auto warm = [&] {
        cache.begin_token(1);
        cache.migrate(0,seed,stream,[](size_t,const uint8_t*) {});
    };
    auto batch = [&](unsigned expected, bool interrupt) {
        cache.begin_token(1);
        bool prepared = false;
        unsigned processed = 0;
        std::stop_source stop;
        auto consume = [&](size_t j,const uint8_t* src) {
            EXPECT_NE(src,nullptr);
            EXPECT_EQ(processed & (1u<<j),0u);
            EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(data.d_ptr+j*stride,src,stride,
                                                  cudaMemcpyDeviceToDevice,stream));
            processed |= 1u<<j;
        };
        cache.migrate(0,ids,stream,{},stop.get_token(),{},{},
            [&] { prepared = true; },
            [&](std::span<const uint8_t* const> src) {
                EXPECT_TRUE(prepared);
                EXPECT_EQ(processed,expected);
                for (size_t j=0;j<8;++j)
                    if (!(processed & (1u<<j))) consume(j,src[j]);
            },
            [&](std::span<const uint8_t* const> src,unsigned hits) {
                EXPECT_FALSE(prepared);
                EXPECT_EQ(hits,expected);
                for (size_t j=0;j<8;++j) {
                    if (hits & (1u<<j)) consume(j,src[j]);
                    else EXPECT_EQ(src[j],nullptr);
                }
                if (interrupt) stop.request_stop();
            });
        EXPECT_EQ(processed,0xffu);
    };
    warm();
    EXPECT_THROW(batch(0xaa,true),OperationCancelled);
    for (int id : ids) EXPECT_FALSE(cache.on_device(0,id));
    warm();
    batch(0xaa,false);
    EXPECT_EQ(cache.stats().last_hit_mask,0xaau);
    batch(0,false); // All hits use the original single group.
    EXPECT_EQ(cache.stats().last_hit_mask,0xffu);
    std::vector<uint8_t> output;
    data.download(output);
    for (size_t i=0;i<output.size();++i)
        ASSERT_EQ(output[i],i%stride<raw ? i/stride+1 : 0);
    EXPECT_EQ(cache.stats().staged_bytes,0u);
    EXPECT_EQ(cache.stats().download_bytes,0u);
}

TEST_F(Q4CudaPinned, SpeculativeForecastDeduplicatesAndRecoversAfterDeferredFailure) {
    constexpr size_t width = 16, bytes = 40*256*width, capacity = 544;
    const ExpertCache::Preload source{40*256,256,width,bytes,[](size_t key,std::span<uint8_t> dst) {
        std::fill(dst.begin(),dst.end(),uint8_t(key%256));
        dst[0] = uint8_t(key/256);
    }};
    ExpertCache::MigrationConfig cfg{};
    cfg.direct_budget = bytes;
    cfg.stream_layers = cfg.replicate = cfg.reclaim_banks = cfg.early_demand = true;
    cfg.group_decode = cfg.defer_status = cfg.split_decode = cfg.query_demand = true;
    cfg.native_experts = cfg.mapped_status = true;
    cfg.routing = 512|2048|4096;
    constexpr std::array<int,8> ids{0,1,2,3,4,5,6,7};
    constexpr std::array<int,6> predictions{6,6,17,1,5,42};
    for (size_t dedicated : {0u,8u}) {
        ExpertCache cache(source,capacity,cfg);
        EXPECT_EQ(cache.device_bytes(),capacity*width);
        EXPECT_EQ(cache.pinned_bytes(),bytes);
        std::array<int,256> projected{};
        std::array<int,56> status{};
        CudaVector<uint8_t> data(ids.size()*width);
        auto demand = [&](size_t layer) {
            std::array<int,8> missing{};
            size_t count = 0;
            for (int id : ids) {
                EXPECT_EQ(projected[id],cache.projected_slot(layer,id));
                if (projected[id]<0) missing[count++] = id;
            }
            cache.migrate(layer,ids,stream,{}, {},{},{},[] {},
                [&](std::span<const uint8_t* const> src) {
                    for (int id : ids) {
                        auto* ptr = projected[id]<0 ? src[id] :
                            cache.projected_base()+size_t(projected[id])*width;
                        EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(data.d_ptr+id*width,ptr,width,
                                                            cudaMemcpyDeviceToDevice,stream));
                    }
                },[](std::span<const uint8_t* const>,unsigned){},
                std::span<const int>(missing).first(count));
        };
        auto issue = [&] {
            cache.begin_token(1);
            cache.project_layer(projected.data(),0,false);
            demand(0);
            const auto before = cache.stats().upload_bytes;
            auto ranking = cache.prefetch(0,1,predictions,4,dedicated,true);
            EXPECT_EQ(cache.stats().upload_bytes,before);
            EXPECT_EQ(ranking,(std::array<int,8>{6,17,1,5,-1,-1,-1,-1}));
            EXPECT_EQ(cache.prefetch(0,1,predictions,4,dedicated),ranking);
            EXPECT_EQ(cache.prefetch(0,1,std::span(predictions).first(5),4,dedicated)[0],-1);
            EXPECT_EQ(cache.stats().upload_bytes,before+4*width);
            cache.project_layer(projected.data(),1,false);
        };
        issue();
        status[0] = 1;
        EXPECT_THROW(cache.finish_group(status),std::runtime_error);
        EXPECT_EQ(cache.free_slots(),capacity-512);
        status[0] = 0;
        issue();
        cache.finish_group(status);
        const auto before = cache.stats().upload_bytes;
        demand(1);
        EXPECT_EQ(cache.stats().upload_bytes,before+5*width);
        EXPECT_EQ(cache.projected_hit_mask(),cache.stats().last_prefetch_mask);
        cache.finish_group(status);
        EXPECT_EQ(cache.stats().prefetch_ready+cache.stats().prefetch_late,3u);
        EXPECT_EQ(cache.stats().prefetch_uploads,8u);
        EXPECT_FALSE(cache.on_device(1,17));
        for (int id : ids) EXPECT_TRUE(cache.on_device(1,id));
        std::vector<uint8_t> output;
        data.download(output);
        for (size_t i=0; i<output.size(); ++i)
            EXPECT_EQ(output[i],i%width ? i/width : 1);
        cache.clear();
        EXPECT_EQ(cache.stats().device_experts,0u);
    }
}

TEST_F(Q4CudaPinned, DirectLayerTailAndOutstandingUploadAtTeardown) {
    Bank bank;
    ExpertCache::MigrationConfig cfg{};
    cfg.replicate = cfg.stream_layers = true;
    cfg.direct_budget = bank_bytes;
    CudaVector<uint8_t> result(route.size()*stride);
    {
        ExpertCache cache(bank.source(),2*per_layer+1,cfg);
        cache.begin_token(1);
        cache.prepare_layer(0);
        cache.migrate(0,route,stream,[&](size_t rank,const uint8_t* ptr) {
            EXPECT_EQ(cudaSuccess,cudaMemcpyAsync(result.d_ptr+rank*stride,ptr,stride,
                                                  cudaMemcpyDeviceToDevice,stream));
        });
        EXPECT_EQ(cache.stats().stream_bytes,per_layer*stride);
        EXPECT_EQ(cache.stats().download_bytes,0u);
        EXPECT_EQ(cache.pinned_bytes(),bank_bytes);
        // No explicit drain. The next layer's worker and the consuming
        // stream must finish before the pinned layers and slots are freed.
    }
    std::vector<uint8_t> data;
    result.download(data);
    for (size_t i=0;i<data.size();++i)
        ASSERT_EQ(data[i],i%stride<raw ? route[i/stride]+1 : 0);
}
} // namespace
#endif

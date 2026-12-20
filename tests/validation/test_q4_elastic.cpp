#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_budget.h"
#include "core/moe_storage.h"
#include "core/q4_cache.h"
#include <numeric>
#include <cstring>

namespace {
using namespace blackwell::qwen4;
using blackwell::moe::ExpertCache;
using Budget = ResidencyBudget;
using Q4CudaElastic = test_utils::CudaStreamTest;

constexpr size_t stride = Budget::page * 8;
constexpr size_t ceiling = 32 * stride + Budget::page;
constexpr Budget::Pressure kv_bound{1,100000,1,1}, expert_bound{1,1,1,100000};

// The second allocation may fail after the first pool has already shrunk.
// The next decision must see the actual reduced allocations and recover.
TEST(Q4CpuElastic, FailurePreservesCreditAndGracePeriod) {
    EXPECT_THROW(Budget(ceiling-1,ceiling,1,1,1,1,stride,32,1,257),std::length_error);
    EXPECT_THROW(Budget(ceiling,ceiling,2,1,1,1,stride,32,1,257),std::length_error);
    EXPECT_THROW(Budget(ceiling,ceiling,1,1,2,1,stride,32,1,257),std::length_error);
    EXPECT_THROW(Budget(ceiling,ceiling,1,1,1,1,stride,32,2,257),std::length_error);
    Budget b(ceiling,ceiling,1,1,1,1,stride,32,1,257);
    size_t slots = 32, pages = 1;
    auto ex = [&](size_t n) {
        EXPECT_LE(n*stride + pages*Budget::page,ceiling);
        slots = n;
    };
    auto kv = [&](size_t n) {
        EXPECT_LE(slots*stride + n*Budget::page,ceiling);
        pages = n;
    };
    auto fail = [](size_t) { throw std::bad_alloc(); };
    EXPECT_THROW(b.adjust(256,1,kv_bound,ex,fail),std::bad_alloc);
    EXPECT_EQ(slots,16u);
    EXPECT_EQ(b.used(),slots*stride + Budget::page);
    EXPECT_EQ(b.failures,1u);
    b.adjust(319,1,kv_bound,fail,fail);
    b.adjust(320,1,kv_bound,ex,kv);
    EXPECT_EQ(pages,129u);
    EXPECT_EQ(b.used(),ceiling);
    EXPECT_THROW(b.adjust(384,1,expert_bound,fail,kv),std::bad_alloc);
    EXPECT_EQ(pages,1u);
    EXPECT_EQ(b.failures,2u);
    b.adjust(0,0,{},ex,kv);
    EXPECT_EQ(b.used(),ceiling);
    EXPECT_EQ(slots,32u);
    EXPECT_EQ(pages,1u);
}

TEST_F(Q4CudaElastic, TwoPhysicalPoolsExchangeSlabsAndKeepExpertBytes) {
    ExpertCache::Preload bank{32,32,stride,32*stride,[](size_t key,std::span<uint8_t> dst) {
        std::fill(dst.begin(),dst.end(),uint8_t(key+1));
    }};
    ExpertCache::MigrationConfig cfg{};
    cfg.replicate = cfg.elastic = true;
    ExpertCache experts(bank,32,cfg);
    QsaCache cache(512,KvMode::ram,QsaPath::pointer,1,true);
    auto actual = [&] { return cache.budget().device + experts.device_bytes(); };
    const auto cap = actual();
    const auto pin = cache.budget().pinned + experts.pinned_bytes();
    const auto host = cache.budget().host;
    Budget b(cap,cap,host,host,pin,pin,stride,32,1,320);
    auto ex = [&](size_t n) {
        experts.resize_replicas(n);
        EXPECT_LE(actual(),cap);
    };
    auto kv = [&](size_t n) {
        cache.resize(n);
        EXPECT_LE(actual(),cap);
    };
    EXPECT_THROW(experts.resize_replicas(15),std::logic_error);
    EXPECT_THROW(cache.resize(2),std::invalid_argument);
    CudaVector<uint8_t> captured(32*64);
    auto read = [&] {
        for (int base=0; base<32; base+=8) {
            std::array<int,8> ids;
            std::iota(ids.begin(),ids.end(),base);
            experts.begin_token(1);
            experts.migrate(0,ids,stream,[&](size_t rank,const uint8_t* src) {
                if (!rank) EXPECT_THROW(experts.resize_replicas(16),std::logic_error);
                EXPECT_EQ(cudaMemcpyAsync(captured.d_ptr+(base+rank)*64,src,64,
                                          cudaMemcpyDeviceToDevice,stream),cudaSuccess);
            });
        }
    };
    for (size_t i=0;i<6;++i) {
        read();
        b.adjust(256+i*64,1,i%2 ? expert_bound : kv_bound,ex,kv);
        ASSERT_EQ(cudaStreamSynchronize(stream),cudaSuccess);
        std::vector<uint8_t> bytes;
        captured.download(bytes);
        for (size_t j=0;j<bytes.size();++j) ASSERT_EQ(bytes[j],1+j/64);
        EXPECT_EQ(actual(),b.used());
        EXPECT_EQ(b.experts,i%2 ? 32u : 16u);
        EXPECT_EQ(b.pages,i%2 ? 1u : 129u);
        EXPECT_EQ(experts.free_slots()+experts.stats().device_experts,b.experts);
        EXPECT_EQ(experts.stats().host_experts,32u);
        EXPECT_EQ(cache.budget().pinned + experts.pinned_bytes(),pin);
        EXPECT_EQ(cache.budget().host,host);
    }
    EXPECT_GT(experts.stats().evictions,0u);
    EXPECT_EQ(experts.stats().download_bytes,0u);
}

// Cross many 65-page ring wraps with distinct bit patterns. Force a real
// asynchronous prediction after cancellation and reclamation of physical slots.
TEST_F(Q4CudaElastic, RingWrapCancelPredictionAndRestorePast4096) {
    using blackwell::kv::PageView;
    constexpr int capacity = 4200;
    SpillStore store(capacity,1,true);
    const auto pin = store.stats().live_pinned;
    const int ok = 0;
    auto publish = [&] {
        store.seal();
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        store.commit(&ok);
    };
    auto pattern = [](int layer,int page) { return uint8_t(31*layer+page*13+page/256); };
    int pos = 0;
    for (int count : {15,1024,1024,1024,1024,1}) {
        store.begin(pos,count);
        EXPECT_THROW(store.resize(129),std::invalid_argument);
        for (int layer=0;layer<10;++layer) {
            for (int row=pos;row<pos+count;++row) {
                auto* ptr = store.append(layer,row);
                const int n = (std::min)(16-row%16,pos+count-row);
                if (row==pos || !(row%16))
                    ASSERT_EQ(cudaMemsetAsync(ptr,pattern(layer,row/16),n*2048,nullptr),cudaSuccess);
            }
        }
        publish();
        pos += count;
    }
    ASSERT_EQ(pos,4112);
    ASSERT_EQ(store.stats().d2h,257*10*Budget::page);
    CudaVector<PageView> table(258);
    CudaVector<int> ids(2051);
    CudaVector<float> dummy(4096);
    for (int pass=0;pass<4;++pass) {
        const int page = pass==0 ? 0 : pass==1 ? 1 : pass==2 ? 129 : 256;
        std::vector<int> selected(2051,-1);
        selected[0] = page*16;
        ids.upload(selected);
        store.begin(pos,1);
        for (int layer=0; layer<10; ++layer) {
            store.prefetch(layer);
            ASSERT_EQ(cudaMemsetAsync(store.append(layer,pos),0,2048,nullptr),cudaSuccess);
            PagedAttention op{pos,1,capacity,16,{table,258},{dummy,4096},{ids,2051},
                             {dummy,4096},{dummy,4096},blackwell::kv::Phase::decode,{}};
            store.attend(layer,op,table.d_ptr,[&](auto,float*) {
                PageView view{};
                ASSERT_EQ(cudaMemcpy(&view,table.d_ptr+page,sizeof(view),cudaMemcpyDeviceToHost),cudaSuccess);
                ASSERT_NE(view.data,nullptr);
                ASSERT_EQ(view.rows,16);
                std::vector<uint8_t> bytes(Budget::page);
                ASSERT_EQ(cudaMemcpy(bytes.data(),view.data,bytes.size(),cudaMemcpyDeviceToHost),cudaSuccess);
                EXPECT_TRUE(std::all_of(bytes.begin(),bytes.end(),
                    [&](uint8_t b){return b==pattern(layer,page);}));
            });
        }
        publish();
        ++pos;
        store.resize(129);
        store.resize(1);
        store.begin(pos,1);
        const auto before = store.stats().prefetches;
        store.prefetch(0);
        ASSERT_GT(store.stats().prefetches,before);
        ASSERT_TRUE(store.cancel());
        EXPECT_EQ(store.stats().available_device,Budget::page);
        EXPECT_EQ(store.stats().live_pinned,pin);
    }
    store.reset();
    EXPECT_THROW(store.begin(pos,1),std::logic_error);
    store.begin(0,1);
    EXPECT_TRUE(store.cancel());
}

// Validate the stable 512-group merge separately from the trained model.
// Reference ranks use the actual unrounded FP32 scores before selection.
TEST_F(Q4CudaElastic, LongIndexerStableAcrossEveryPowerOfTwoBoundary) {
    constexpr int n=5, capacity=1048576, groups=capacity/4;
    CudaVector<float> projected(n*640), query(n*512), keys(groups*128), tail(384), scores(n*groups);
    CudaVector<__nv_bfloat16> qnorm(128), knorm(128);
    CudaVector<int> ids(n*2051);
    for (bool tied : {true,false}) {
        if (!tied) {
            keys.upload(test_utils::random_uniform(keys.num_elements,125));
            projected.upload(test_utils::random_uniform(projected.num_elements,126));
            tail.upload(test_utils::random_uniform(tail.num_elements,127));
        }
        for (int end : {5,2049,4097,8193,16385,32769,65536,65537,131073,262145,524289,1048576}) {
            SCOPED_TRACE(end);
            Indexer op{end-n,n,capacity,{projected,n*640},{qnorm,128},{knorm,128},
                       {query,n*512},{keys,groups*128},{tail,384},{scores,n*groups},{ids,n*2051}};
            ASSERT_EQ(connected_indexer(op,true),cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
            std::vector<int> actual;
            std::vector<float> raw;
            scores.download(raw);
            ids.download(actual);
            for (int row=0; row<n; ++row) {
                const int visible=end-n+row+1;
                std::vector<int> ranked(visible/4);
                std::iota(ranked.begin(),ranked.end(),0);
                const auto* score=raw.data()+row*groups;
                ASSERT_TRUE(std::all_of(score,score+visible/4,[](float x){ return std::isfinite(x); }));
                // The long ranker materializes through the last 512-group
                // merge only. Leave unused workspace unconstrained.
                const int extent = (std::min)(groups,512*(1+end/2048));
                ASSERT_TRUE(std::all_of(score+visible/4,score+extent,[](float x){ return x<0 && std::isinf(x); }));
                std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return score[a]>score[b];});
                std::vector<int> expected(2051,-1);
                for (int i=0;i<(std::min)(2048,visible/4*4);++i) expected[i]=ranked[i/4]*4+i%4;
                for (int j=0;j<visible%4;++j) expected[2048+j]=visible/4*4+j;
                ASSERT_TRUE(std::equal(expected.begin(),expected.end(),actual.begin()+row*2051))
                    << "visible=" << visible << " tied=" << tied;
            }
        }
    }
}

// Construct a known, nonzero tie at the cutoff without trusting any score
// buffer. Dimension 127 is outside RoPE. The sixteen newly completed groups
// normalize to approximately sqrt(128), ahead of both older key classes.
TEST_F(Q4CudaElastic, StablePositiveCutoffAndGrowingCausalTail) {
    constexpr int n=64, start=131040, capacity=start+n+1, groups=capacity/4;
    CudaVector<float> projected(n*640), query(n*512), keys(groups*128), tail(384), scores(n*groups);
    CudaVector<__nv_bfloat16> qnorm(128), knorm(128);
    CudaVector<int> ids(n*2051);
    std::vector<float> history(groups*128), input(n*640);
    std::vector<int> high, tied;
    for (int g=0;g<start/4;++g) {
        if (g%137==0) {
            history[g*128+127]=2.f;
            high.push_back(g);
        } else if (g%11==0) {
            history[g*128+127]=1.f;
            tied.push_back(g);
        }
    }
    ASSERT_LT(high.size()+n/4,512u);
    ASSERT_GT(tied.size(),512u);
    for (int i=0;i<n;++i) {
        input[i*640+127]=1.f;
        input[i*640+639]=1.f;
    }
    keys.upload(history);
    projected.upload(input);
    Indexer op{start,n,capacity,{projected,n*640},{qnorm,128},{knorm,128},
               {query,n*512},{keys,groups*128},{tail,384},{scores,n*groups},{ids,n*2051}};
    auto invalid=op;
    invalid.start+=2;
    EXPECT_EQ(connected_indexer(invalid,true),cudaErrorInvalidValue);
    invalid=op;
    --invalid.scores.count;
    EXPECT_EQ(connected_indexer(invalid,true),cudaErrorInvalidValue);
    ASSERT_EQ(connected_indexer(op,true),cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
    std::vector<int> actual;
    ids.download(actual);
    for (int row=0;row<n;++row) {
        const int end=start+row+1;
        std::vector<int> order;
        for (int g=start/4;g<end/4;++g) order.push_back(g);
        order.insert(order.end(),high.begin(),high.end());
        order.insert(order.end(),tied.begin(),tied.end());
        for (int i=0;i<2048;++i)
            ASSERT_EQ(actual[row*2051+i],order[i/4]*4+i%4) << "row " << row << " slot " << i;
        for (int j=0;j<3;++j)
            ASSERT_EQ(actual[row*2051+2048+j],j<end%4 ? end/4*4+j : -1) << "row " << row;
    }
}

// Scatter a short reference's 2051 rows across all sixteen high nibbles.
// Physical order and the physical-index modulo 256 stay identical. Only
// descriptors and the 129 selected payload pages need actual GPU storage.
TEST_F(Q4CudaElastic, HighPositionBitsPreserveGlobalNormalization) {
    using blackwell::kv::PageView;
    constexpr int n=2051, short_end=65536, end=1<<20;
    constexpr int base=short_end-n, first=base/16, pages=short_end/16-first;
    CudaVector<__nv_bfloat16> data(pages*16*1024);
    CudaVector<PageView> table(end/16);
    CudaVector<int> ids(n), invalid(1);
    CudaVector<float> q(4096), gate(4096), output(4096), scratch(8720/4);
    q.upload(test_utils::random_uniform(4096,71));
    gate.upload(test_utils::random_uniform(4096,72));
    const auto values=test_utils::random_uniform(data.num_elements,73);
    std::vector<__nv_bfloat16> bf(values.size());
    std::transform(values.begin(),values.end(),bf.begin(),[](float x){ return __nv_bfloat16(x); });
    data.upload(bf);
    std::vector<float> control;
    for (int pass=0;pass<4;++pass) {
        const int cap=pass ? end : short_end;
        std::vector<int> selected(n);
        std::vector<PageView> views(table.num_elements,{data.d_ptr,16,blackwell::kv::Format::bf16});
        for (int i=0;i<n;++i) {
            const int pos=base+i, page=pos/16-first;
            const int high=pass ? page*15/(pages-1) : 0;
            const int id=pos+(high<<16);
            selected[n-1-i]=id;
            auto& view=views[id/16];
            view.data=pass==3 && page%2 ? nullptr : data.d_ptr+page*16*1024;
        }
        ASSERT_EQ(selected.front(),cap-1);
        table.upload(views);
        ids.upload(selected);
        PagedAttention op{cap-1,1,cap,16,{table,size_t(cap/16)},{q,4096},{ids,n},
                          {gate,4096},{output,4096},blackwell::kv::Phase::decode,{invalid,1},true};
        ASSERT_EQ(cudaMemsetAsync(output.d_ptr,0xff,4096*sizeof(float),nullptr),cudaSuccess);
        if (pass==3) spill_pointed(op,scratch.d_ptr,data.d_ptr+(base%16)*1024);
        else if (pass==2) intra(op,scratch.d_ptr,nullptr);
        else pointed(op,scratch.d_ptr,nullptr);
        ASSERT_EQ(cudaStreamSynchronize(nullptr),cudaSuccess);
        std::vector<int> status;
        invalid.download(status);
        ASSERT_EQ(status[0],0);
        std::vector<float> actual;
        output.download(actual);
        ASSERT_TRUE(std::all_of(actual.begin(),actual.end(),[](float x){return std::isfinite(x);}));
        if (!pass) control=actual;
        else EXPECT_EQ(std::memcmp(control.data(),actual.data(),4096*sizeof(float)),0) << pass;
    }
}
}
#endif

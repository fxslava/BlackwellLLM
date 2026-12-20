#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_budget.h"
#include "core/moe_storage.h"
#include "core/q4_cache.h"
#include <numeric>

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
}
#endif

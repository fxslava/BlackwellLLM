#ifdef BLACKWELL_Q4_DRAFTS
#include "common/cuda_test_utils.h"
#include "core/q4_cache.h"
#include <numeric>

namespace {
using namespace blackwell::qwen4;
namespace kv = blackwell::kv;
using Q4Spill = test_utils::CudaTest;

TEST(Q4SpillPlan, FixedStagingAndReplicaGrowth) {
    auto plan = [](int capacity,size_t slots) {
        return SpillStore::estimate(capacity,slots);
    };
    EXPECT_THROW(plan(128,0),std::invalid_argument);
    EXPECT_THROW(plan(128,655361),std::invalid_argument);
    EXPECT_THROW(plan(1048577,128),std::invalid_argument);
    auto a = plan(65536,1), b = plan(65536,129), c = plan(1048576,129);
    EXPECT_EQ(b.host,a.host);
    EXPECT_EQ(b.pinned,a.pinned);
    EXPECT_EQ(b.device-a.device,128*32768);
    EXPECT_EQ(c.device,b.device);
    EXPECT_GE(c.host,1048576ull*10*2048);
    EXPECT_LT(c.pinned,32ull<<20);
}

// The final row of page 127 and all of page 128 are provisional together.
// Cancellation retains the backing allocation but must preserve the first
// fifteen committed rows and discard every byte of the abandoned suffix.
TEST_F(Q4Spill, LazyBackingCrossBlockCancelAndRetry) {
    constexpr int cap=2065, page=32768, stride=2048;
    constexpr size_t initial=10ull*128*page, full=10ull*130*page;
    SpillStore store(cap,2,true);
    EXPECT_EQ(store.committed_bytes(),0u);
    std::vector<uint8_t> expected(10*2*page);
    std::mt19937 rng(7688);
    for (auto& b:expected) b=uint8_t(rng());
    const int ok=0;
    auto publish=[&] {
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        store.commit(&ok);
    };
    auto stage=[&](int pos,int count,bool discard) {
        store.begin(pos,count);
        for (int layer=0;layer<10;++layer) {
            for (int i=pos;i<pos+count;++i) {
                auto* dst=store.append(layer,i);
                if (i<2032) {
                    if (!(i%16)) CUDA_CHECK_THROW(cudaMemsetAsync(dst,0,page,nullptr));
                } else if (discard) {
                    CUDA_CHECK_THROW(cudaMemsetAsync(dst,0xaf,stride,nullptr));
                } else {
                    const auto* src=expected.data()+layer*2*page+(i-2032)*stride;
                    CUDA_CHECK_THROW(cudaMemcpy(dst,src,stride,cudaMemcpyHostToDevice));
                }
            }
        }
        store.seal();
    };
    stage(0,1024,false);
    publish();
    EXPECT_EQ(store.committed_bytes(),initial);
    stage(1024,1023,false);
    publish();
    EXPECT_EQ(store.committed_bytes(),initial);
    stage(2047,17,true);
    EXPECT_EQ(store.committed_bytes(),full);
    ASSERT_TRUE(store.cancel());
    EXPECT_EQ(store.committed_bytes(),full);
    EXPECT_THROW(store.begin(2064,1),std::logic_error);
    stage(2047,17,false);
    publish();
    CudaVector<kv::PageView> table(130);
    CudaVector<int> ids(2051);
    std::vector<int> selection(2051,-1);
    std::iota(selection.begin(),selection.begin()+32,2032);
    ids.upload(selection);
    store.begin(2064,1);
    for (int layer=0;layer<10;++layer) {
        CUDA_CHECK_THROW(cudaMemsetAsync(store.append(layer,2064),0,stride,nullptr));
        PagedAttention op{2064,1,cap,16,{table,130},{},{ids,2051},{},{},kv::Phase::decode,{}};
        store.attend(layer,op,table.d_ptr,[&](PagedAttention,float*) {
            std::vector<kv::PageView> views;
            table.download(views);
            std::vector<uint8_t> bytes(page);
            for (int p:{127,128}) {
                ASSERT_NE(views[p].data,nullptr);
                CUDA_CHECK_THROW(cudaMemcpy(bytes.data(),views[p].data,page,cudaMemcpyDeviceToHost));
                const auto* src=expected.data()+(layer*2+p-127)*page;
                EXPECT_EQ(std::memcmp(bytes.data(),src,page),0) << layer << " page " << p;
            }
        });
    }
    store.seal();
    publish();
    store.reset();
    EXPECT_EQ(store.committed_bytes(),full);
    EXPECT_EQ(store.stats().faults,20u);
}

TEST_F(Q4Spill, ResidentPrefixRequiresHitsAndPreservesOpenPageOnRetry) {
    SpillStore store(48,10,true);
    CudaVector<kv::PageView> table(2);
    CudaVector<int> position(1);
    CudaVector<int> ids(2051);
    std::vector<int> selected(2051,-1);
    std::iota(selected.begin(),selected.begin()+17,0);
    ids.upload(selected);
    int ok=0;
    auto commit=[&] {
        store.seal();
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        store.commit(&ok);
    };
    store.begin(0,16);
    for (int l=0;l<10;++l) for (int p=0;p<16;++p)
        CUDA_CHECK_THROW(cudaMemsetAsync(store.append(l,p),l,2048));
    commit();
    for (int pass=0;pass<4;++pass) {
        const int pos = pass==0 ? 16 : pass==3 ? 18 : 17;
        position.upload(std::vector<int>{pos});
        store.begin(pos,1);
        for (int l=0;l<10;++l) {
            store.prefetch(l);
            auto* row = store.append(l,pos);
            CUDA_CHECK_THROW(cudaMemsetAsync(row,pass+10,2048));
            PagedAttention op{pos,1,48,16,{table,2},{},{ids,2051},{},{},kv::Phase::decode,{}};
            const auto prior = store.stats();
            const bool hit = store.resident_prefix(l,op,table.d_ptr,true);
            // cancel discards clean replicas before the retry.
            ASSERT_EQ(hit,pass==1 || pass==3);
            if (!hit) store.attend(l,op,table.d_ptr,[](PagedAttention,float*) {},true);
            store.capture_descriptors(table.d_ptr,position.d_ptr,nullptr);
            std::vector<kv::PageView> pages;
            table.download(pages); // models the router visibility join
            ASSERT_NE(pages[0].data,nullptr);
            EXPECT_EQ(pages[0].rows,16);
            EXPECT_EQ(pages[1].rows,pos-15);
            EXPECT_EQ(static_cast<const unsigned char*>(pages[1].data)+2048*(pos-16),row);
            EXPECT_EQ(store.stats().d2h-prior.d2h,hit ? 0u : 8204u);
            unsigned char first;
            CUDA_CHECK_THROW(cudaMemcpy(&first,pages[0].data,1,cudaMemcpyDeviceToHost));
            EXPECT_EQ(first,l);
        }
        if (pass==1) ASSERT_TRUE(store.cancel());
        else commit();
    }
}

// Force the same physical slot through alternating logical layers and
// pages. Check all 32768 bytes, including arbitrary BF16 NaN bit patterns.
TEST_F(Q4Spill, DirtyAppendRepeatedCleanEvictionAndRollback) {
    constexpr int n=48;
    CudaVector<int> ids(2051);
    CudaVector<kv::PageView> table(3);
    int status=0;
    for (bool async : {false,true}) {
        SpillStore store(n,1,async);
        for (int epoch=1;epoch<=2;++epoch) {
            store.reset();
            const auto prior=store.stats();
            std::vector<uint8_t> data(10*32*2048);
            std::mt19937 rng(1034+epoch);
            for (auto& b:data) b=uint8_t(rng());
            int start=0;
            for (int rows:{13,19}) {
                store.begin(start,rows);
                EXPECT_THROW(store.resize(129),std::invalid_argument);
                for (int layer=0;layer<10;++layer) {
                    for (int i=start;i<start+rows;++i) {
                        auto* dst=store.append(layer,i);
                        CUDA_CHECK_THROW(cudaMemcpy(dst,data.data()+(layer*32+i)*2048,
                                                   2048,cudaMemcpyHostToDevice));
                    }
                }
                store.seal();
                CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
                store.commit(&status);
                start+=rows;
            }
            const auto written=store.stats();
            EXPECT_EQ(written.d2h-prior.d2h,data.size());
            for (int round=0;round<6;++round) {
                if (round==2) store.resize(129);
                if (round==3) store.resize(1);
                int page=round%2;
                std::vector<int> selected(2051,-1);
                selected[0]=16*page;
                selected[1]=16*page+15;
                selected[2]=16*page;
                ids.upload(selected);
                store.begin(start,1);
                for (int layer=0;layer<10;++layer) {
                    store.prefetch(layer);
                    auto* dst=store.append(layer,start);
                    CUDA_CHECK_THROW(cudaMemset(dst,epoch,2048));
                    PagedAttention op{start,1,n,16,{table,3},{},{ids,2051},{},{},kv::Phase::decode,{}};
                    store.attend(layer,op,table.d_ptr,[&](PagedAttention view,float*) {
                        std::vector<kv::PageView> views;
                        table.download(views);
                        ASSERT_TRUE(view.sparse);
                        ASSERT_NE(views[page].data,nullptr);
                        ASSERT_EQ(views[page].rows,16);
                        std::vector<uint8_t> actual(32768);
                        CUDA_CHECK_THROW(cudaMemcpy(actual.data(),views[page].data,actual.size(),
                                                    cudaMemcpyDeviceToHost));
                        EXPECT_EQ(0,std::memcmp(actual.data(),data.data()+(layer*2+page)*32768,32768));
                    });
                }
                store.seal();
                CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
                store.commit(&status);
                ++start;
            }
            EXPECT_GT(store.stats().evictions,prior.evictions);
            EXPECT_EQ(store.stats().d2h-written.d2h,60*2051*sizeof(int));
            EXPECT_THROW(store.prefetch(0),std::logic_error);
            store.begin(start,1);
            EXPECT_THROW(store.prefetch(10),std::logic_error);
            store.prefetch(0);
            if (async) EXPECT_THROW(store.prefetch(1),std::logic_error);
            EXPECT_TRUE(store.cancel());
            store.begin(start,1);
            EXPECT_TRUE(store.cancel());
            if (async) EXPECT_GT(store.stats().prefetches,prior.prefetches);
        }
    }
}

// Discard a sealed write, retry with distinct bits and exercise both cancel
// and destruction with a prediction submitted and no explicit caller drain.
TEST_F(Q4Spill, FailedSealRetryPredictionAndDestruction) {
    constexpr int cap=35, stride=2048;
    CudaVector<int> ids(2051);
    CudaVector<kv::PageView> table(3);
    std::vector<int> selection(2051,16);
    selection[0]=31;
    selection[1]=34; // future on both committed reads
    selection[2]=-1;
    ids.upload(selection);
    for (int epoch:{1,2}) {
        SpillStore store(cap,1,true);
        auto stage=[&](int pos,int count,int tag) {
            store.begin(pos,count);
            for (int layer=0;layer<10;++layer) {
                for (int i=pos;i<pos+count;++i) {
                    CUDA_CHECK_THROW(cudaMemsetAsync(store.append(layer,i),
                        tag+layer+i,stride,nullptr));
                }
            }
            store.seal();
        };
        const int ok=0, failed=1, base=epoch*50;
        stage(0,29,base);
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        store.commit(&ok);
        stage(29,3,200);
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        EXPECT_THROW(store.commit(&failed),std::runtime_error);
        ASSERT_TRUE(store.cancel());
        stage(29,3,190);
        ASSERT_TRUE(store.cancel());
        EXPECT_THROW(store.resize(2),std::invalid_argument);
        EXPECT_EQ(store.slots(),1u);
        store.resize(129);
        store.resize(1);
        stage(29,3,base);
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        store.commit(&ok);
        for (int pos:{32,33}) {
            store.begin(pos,1);
            for (int layer=0;layer<10;++layer) {
                const auto before=store.stats();
                store.prefetch(layer);
                if (pos==33) {
                    EXPECT_EQ(store.stats().prefetches-before.prefetches,1u);
                    EXPECT_THROW(store.prefetch(layer),std::logic_error);
                }
                CUDA_CHECK_THROW(cudaMemsetAsync(store.append(layer,pos),0,stride,nullptr));
                PagedAttention op{pos,1,cap,16,{table,3},{},{ids,2051},{},{},kv::Phase::decode,{}};
                store.attend(layer,op,table.d_ptr,[&](PagedAttention,float*) {
                    std::vector<kv::PageView> views;
                    table.download(views);
                    ASSERT_NE(views[1].data,nullptr);
                    std::vector<uint8_t> bytes(16*stride);
                    CUDA_CHECK_THROW(cudaMemcpy(bytes.data(),views[1].data,bytes.size(),
                                                cudaMemcpyDeviceToHost));
                    for (int row=0;row<16;++row) {
                        const auto first=bytes.begin()+row*stride;
                        ASSERT_TRUE(std::all_of(first,first+stride,[&](uint8_t b) {
                            return b==base+layer+16+row;
                        })) << "layer " << layer << " row " << row;
                    }
                });
                const auto after=store.stats();
                EXPECT_EQ(after.requests-before.requests,1u);
                EXPECT_EQ(after.payload_h2d-before.payload_h2d,32768u);
                EXPECT_EQ(after.useful-before.useful,pos==33 ? 1u : 0u);
            }
            store.seal();
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
            store.commit(&ok);
        }
        EXPECT_THROW(store.begin(34,2),std::logic_error);
        store.begin(34,1);
        const auto predictions=store.stats().prefetches;
        store.prefetch(0);
        ASSERT_EQ(store.stats().prefetches,predictions+1);
        if (epoch==1) ASSERT_TRUE(store.cancel());
    }
    CUDA_CHECK_THROW(cudaDeviceSynchronize());
}

TEST_F(Q4Spill, ExactResidentVsOverflowAndNormalRestore) {
    constexpr int cap=169;
    CudaVector<float> k(64*512),v(64*512),q(64*4096),gate(64*4096);
    CudaVector<float> out(64*4096),scratch(64*8720/4);
    CudaVector<int> ids(64*2051);
    q.upload(test_utils::random_uniform(64*4096,34));
    gate.upload(test_utils::random_uniform(64*4096,35));
    for (int slots:{1,8,128}) for (bool async:{false,true}) {
        QsaCache resident(cap,KvMode::gpu,QsaPath::pointer);
        QsaCache spill(cap,KvMode::ram,QsaPath::pointer,slots,async);
        int start=0;
        for (int rows:{15,1,16,5,64,1,64,3}) {
            const auto phase=rows==1 ? kv::Phase::decode : kv::Phase::prefill;
            resident.begin(start,rows,phase);
            spill.begin(start,rows,phase);
            for (int layer=0; layer<10; ++layer) {
                std::vector<int> selection(64*2051,-1);
                for (int i=0;i<rows;++i) {
                    int pos=start+i;
                    if (start<102) {
                        for (int j=0;j<=pos;++j) selection[i*2051+j]=pos-j;
                    } else {
                        // Mixed hits and holes, one-query and many-query unions,
                        // and the preceding decode row inside an open page.
                        for (int j=0;j<=i%6;++j) {
                            const int page=(j+i/4)%6;
                            for (int lane=0;lane<4;++lane)
                                selection[i*2051+4*j+lane]=page*16+(i%4)*4+lane;
                        }
                        selection[i*2051+100]=101;
                        selection[i*2051+101]=selection[i*2051];
                    }
                    selection[i*2051+2010]=pos+1;
                    selection[i*2051+2050]=pos;
                }
                ids.upload(selection);
                k.upload(test_utils::random_uniform(64*512,start*77+layer));
                v.upload(test_utils::random_uniform(64*512,start*37+layer+195));
                auto run=[&](QsaCache& cache) {
                    cache.prefetch(layer);
                    if (rows==1) cache.attend(layer,start,k,v,q,ids,gate,out);
                    else cache.connected(layer,start,rows,k,v,q,ids,gate,out,
                         {scratch.d_ptr,scratch.num_elements},
                         rows==64 ? QsaPath::intra_heads : QsaPath::pointer);
                    CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
                    std::vector<float> result;
                    out.download(result);
                    return result;
                };
                auto expected=run(resident);
                out.upload(std::vector<float>(64*4096,-100.f));
                auto actual=run(spill);
                ASSERT_EQ(0,std::memcmp(actual.data(),expected.data(),rows*4096*sizeof(float)))
                    << start << " layer " << layer << " slots " << slots << " async " << async;
            }
            resident.seal();
            spill.seal();
            CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
            resident.commit();
            spill.commit();
            start+=rows;
        }
        const auto t=spill.stats();
        EXPECT_EQ(t.requests,t.faults+t.hits);
        EXPECT_GT(t.faults,0u);
        if (slots==1) EXPECT_GT(t.tiled_queries,0u);
        if (slots==128) EXPECT_GT(t.hits,0u);
    }
}

// Compare a dense set of 2051 IDs and a set with holes, duplicates and
// masked future positions at short and long positions. Shifting by multiples
// of 65536 preserves causal membership, physical order and reduction residues.
TEST_F(Q4Spill, HighPositionBitsPreserveResiduesAndGather) {
    constexpr int n=3, cap=1048576, total=2051;
    CudaVector<float> q(n*4096),gate(n*4096),out(n*4096),scratch(n*74768/4);
    CudaVector<int> ids(n*total),invalid(1);
    CudaVector<__nv_bfloat16> data(144*16*1024);
    CudaVector<kv::PageView> table(cap/16);
    q.upload(test_utils::random_uniform(n*4096,205));
    gate.upload(test_utils::random_uniform(n*4096,47));
    auto x=test_utils::random_uniform(data.num_elements,105);
    data.upload(std::vector<__nv_bfloat16>(x.begin(),x.end()));
    auto run=[&](bool high,auto launch) {
        int position=high ? cap-n : 65536-n;
        std::vector<kv::PageView> pages(cap/16);
        std::vector<int> selection(n*total,-1);
        for (int row=0;row<n;++row) for (int i=0;i<total;++i) {
            if (row==2) continue;
            const int j=(i*107)%total;
            const int token=(row==1 && j>700) ? 0 : j;
            const int id=token+(high ? token/144*65536 : 0);
            selection[row*total+i]=id;
            pages[id/16]={data.d_ptr+(token/16)*16384,16,kv::Format::bf16};
        }
        selection[total+400]=position+2;
        selection[2*total]=position+2;
        pages[(position+2)/16]={data.d_ptr+143*16384,16,kv::Format::bf16};
        ids.upload(selection);
        table.upload(pages);
        out.upload(std::vector<float>(n*4096,high?-100.f:100.f));
        PagedAttention op{position,n,high?cap:65536,16,{table,size_t((position+n)/16)},
            {q,n*4096},{ids,n*total},{gate,n*4096},{out,n*4096},kv::Phase::prefill,{invalid,1},true};
        launch(op,scratch.d_ptr,nullptr);
        CUDA_CHECK_THROW(cudaGetLastError());
        CUDA_CHECK_THROW(cudaStreamSynchronize(nullptr));
        std::vector<float> result;
        out.download(result);
        std::vector<int> status;
        invalid.download(status);
        EXPECT_EQ(status[0],0);
        return result;
    };
    for (auto launch : {pointed,intra,tensor_prefill}) {
        const auto ref=run(false,launch);
        const auto actual=run(true,launch);
        EXPECT_EQ(0,std::memcmp(actual.data(),ref.data(),n*4096*sizeof(float)));
    }
}

} // namespace
#endif

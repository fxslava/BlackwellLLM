#pragma once
#include "q4_graphs.h"
#include "q4_offload.h"

namespace blackwell::qwen4::decoder_detail {

// All readers and upload destinations have been reserved by prefetch().
// The previous visibility event retired the lookup's directory reader.
// The next lookup only queries forecasts older than this L+2 batch.
struct OrderedCopies final : moe::ExpertCache::PrefetchSink {
    ExclusiveExperts& experts;
    NativeGraphs& graphs;
    OrderedCopies(ExclusiveExperts& e, NativeGraphs& g) : experts(e), graphs(g) {}

    void submit(size_t target, std::span<const Copy> copies, cudaStream_t transfer) override {
        using Order=NativeGraphs::Order;
        const int next=int(target)-1;
        const auto mode=graphs.order;
        const auto split=mode==Order::dma ? copies.size() :
                         mode==Order::interleave ? (copies.size()+1)/2 : size_t(0);
        auto upload=[&](size_t i) {
            experts.upload_prediction(target,copies[i].id,copies[i].slot,transfer);
        };
        for (size_t i=0;i<split;++i) upload(i);
        // PLE precedes layer 1. Attention needs the intervening KV decision
        // after its prologue. Only GDN can post the shared region directly.
        if (next>1) {
#ifdef BLACKWELL_QSA_RESEARCH
            const auto label="wave18.post."+std::to_string(next);
            QSA_RANGE(label.c_str());
#endif
            experts.project_layer(next);
            graphs.post(Region::front,next);
            if ((mode==Order::advance || mode==Order::flush) && next%4!=3) {
                experts.post_route();
                graphs.post(Region::shared,next);
            }
            if (mode==Order::flush) {
                const auto status=cudaStreamQuery(nullptr);
                if (status!=cudaErrorNotReady) CUDA_CHECK_THROW(status);
            }
        }
        for (size_t i=split;i<copies.size();++i) upload(i);
    }
};

} // namespace blackwell::qwen4::decoder_detail

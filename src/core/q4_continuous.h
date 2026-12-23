#pragma once
// Included next to Region in q4_graphs.h. One token is the transaction:
// no CPU lease is retired while any child graph can read it.
class Continuous {
    static constexpr int regions=int(Region::count);
    static constexpr int layers=40;
    using Row=ExclusiveExperts::OracleBinding;
    struct Event {
        cudaEvent_t e=nullptr;
        Event() { CUDA_CHECK_THROW(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)); }
        ~Event() { cudaEventDestroy(e); }
    };
    struct Definition {
        cudaGraph_t graph=nullptr;
        ~Definition() { if (graph) cudaGraphDestroy(graph); }
    };
    struct Batch {
        cudaGraphExec_t exec=nullptr;
        int end=0;
        ~Batch() { if (exec) cudaGraphExecDestroy(exec); }
    };
    const int width;
    const bool advance;
    const bool outside, paired, at_start;
    PinnedHostPool& host;
    Row* mapped=nullptr;
    Row* rows=static_cast<Row*>(host.base());
    std::array<Event,layers> ready, release;
    Event input, output;
    cudaStream_t compute=nullptr;
    std::array<Definition,2*layers*regions> definitions;
    // 0 = ordinary KV decisions, 1 = prefix, 2 = prefix with fourth-row pooling.
    Batch plans[3][2][layers];
    int source[3][layers]{};
    cudaEvent_t previous_gate=nullptr;
    int end=0, issued=0, variant=0;
    bool on_compute=false;
    size_t tokens=0, launches=0, singles=0, prefixes=0, total_nodes=0;
    size_t count_graphs=0, longest=0;
    void append(Batch& b, int start, int stop, int plane, int kv, cudaStream_t stream) {
        Definition d;
        CUDA_CHECK_THROW(cudaGraphCreate(&d.graph,0));
        cudaGraphNode_t prev=nullptr;
        auto child=[&](int layer,Region region,bool rotates) {
            cudaGraphNode_t next;
            auto body=definitions[((rotates ? plane : 0)*layers+layer)*regions+int(region)].graph;
            if (!body) throw std::logic_error("Unbound continuous graph child");
            CUDA_CHECK_THROW(cudaGraphAddChildGraphNode(&next,d.graph,prev ? &prev : nullptr,prev ? 1 : 0,body));
            prev=next;
            ++total_nodes;
        };
        for (int l=start;l<stop;++l) {
            const bool attn=l%4==3;
            cudaGraphNode_t next;
            // One release at the second layer gates both following uploads.
            // Thus they start at +1 and +2. Last target 39 can use L37.
            source[kv][l]=paired ? (std::min)(37,stop-1) : l;
            auto publish=[&] {
                if (advance || l>=38 || l!=source[kv][l]) return;
                CUDA_CHECK_THROW(cudaGraphAddEventRecordNode(&next,d.graph,prev ? &prev : nullptr,
                                                             prev ? 1 : 0,release[l].e));
                prev=next;
                ++total_nodes;
            };
            if (at_start) publish();
            child(l,Region::front,!attn);
            if (attn) {
                child(l,kv==2 ? Region::attentionPool : Region::attention,true);
                child(l,Region::attentionOut,false);
                child(l,Region::after_attention,false);
            }
            if (!at_start) publish();
            if (!outside && (!paired || l==start)) {
                // All uploads share one FIFO, so the final ready dominates.
                const int target=paired ? stop-1 : l;
                CUDA_CHECK_THROW(cudaGraphAddEventWaitNode(&next,d.graph,&prev,1,ready[target].e));
                prev=next;
                ++total_nodes;
            }
            child(l,Region::shared,false);
        }
        b.end=stop;
        CUDA_CHECK_THROW(cudaGraphInstantiate(&b.exec,d.graph,0));
        CUDA_CHECK_THROW(cudaGraphUpload(b.exec,stream));
        ++count_graphs;
    }
    void submit(ExclusiveExperts& experts, int until) {
        auto& forecast=experts.oracle_plan();
        while (issued<until) {
            const int layer=issued++;
            const auto& ids=forecast.oracle[forecast.cursor+layer];
            const auto gate=layer<2 || advance ? nullptr : release[source[variant][layer-2]].e;
            experts.oracle_cache().issue_oracle(layer,ids,rows[layer].projection,
                gate==previous_gate ? nullptr : gate,ready[layer].e);
            // An all-hit first target does not issue a transfer wait.
            if (rows[layer].projection.copied) previous_gate=gate;
        }
    }
public:
    Continuous(int n,PinnedHostPool& pool) : width(n), advance(Forecast::knob("BW18_ADVANCE",0,0,1)!=0),
                                outside(Forecast::knob("BW18_OUTSIDE",0,0,1)!=0),
                                paired(Forecast::knob("BW18_PAIR",0,0,1)!=0),
                                at_start(paired || Forecast::knob("BW18_START",0,0,1)!=0),host(pool) {
        if (paired && (width!=2 || advance))
            throw std::invalid_argument("BW18_PAIR requires two strict layers");
        if (host.capacity()!=sizeof(Row)*layers) throw std::logic_error("Bad continuous host allocation");
        if ((!advance && width>2) || Forecast::option("BW161_DESCRIPTOR")!="1" ||
            Forecast::option("BW17_SCATTER")!="early")
            throw std::invalid_argument("Continuous Oracle needs descriptor + early; widths above two require advance");
        void* device=nullptr;
        CUDA_CHECK_THROW(cudaHostGetDevicePointer(&device,host.base(),0));
        mapped=static_cast<Row*>(device);
        CUDA_CHECK_THROW(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
    }
    ~Continuous() {
        cudaStreamSynchronize(compute);
        cudaStreamDestroy(compute);
        std::fprintf(stderr,"[wave18-compute] tokens=%zu prefixes=%zu launches=%zu attention_splits=%zu longest=%zu\n",
                     tokens,prefixes,launches,singles,longest);
    }
    int* mirror(int layer) const { return reinterpret_cast<int*>(&mapped[layer].route); }
    int* status(int layer) const { return &mapped[layer].invalid; }
    void bind(int layer,ResidencyView& view) const {
        view.projected=mapped[layer].projection.table;
        view.packet=&mapped[layer].packet;
    }
    void keep(int index, cudaGraph_t graph) { definitions.at(index).graph=graph; }
    void build(cudaStream_t stream) {
        const auto start=std::chrono::steady_clock::now();
        for (int plane=0;plane<2;++plane) {
            for (int kv=0;kv<3;++kv) {
                for (int l=0;l<layers;) {
                    // Host PLE separates L0 from L1. Cold or sparse KV always
                    // keeps its real selection and page ownership decisions.
                    if (!kv && l%4==3) { source[kv][l]=l; ++l; continue; }
                    int stop=l ? (std::min)(layers,l+width) : 1;
                    if (!kv) stop=(std::min)(stop,l-l%4+3);
                    append(plans[kv][plane][l],l,stop,plane,kv,stream);
                    l=stop;
                }
            }
        }
        CUDA_CHECK_THROW(cudaStreamSynchronize(stream));
        const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        std::fprintf(stderr,"[wave18-plan] width=%d advance=%d outside=%d start=%d pair=%d graphs=%zu nodes=%zu pinned=%zu build_ms=%.4f\n",
                     width,int(advance),int(outside),int(at_start),int(paired),count_graphs,total_nodes,host.capacity(),ms);
    }
    void begin(bool prefix,int pos) {
        variant=prefix ? (pos%4==3 ? 2 : 1) : 0;
        ++tokens;
        prefixes+=prefix;
        end=issued=0;
        previous_gate=nullptr;
        on_compute=false;
        for (int l=0;l<layers;++l) rows[l].invalid=0;
    }
    void join() {
        if (on_compute) {
            CUDA_CHECK_THROW(cudaEventRecord(output.e,compute));
            CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,output.e,0));
            on_compute=false;
        }
    }
    bool run(ExclusiveExperts& experts,int l,int plane) {
        if (l<end) return true;
        auto& b=plans[variant][plane][l];
        if (!b.exec) {
            if (variant || l%4!=3) throw std::logic_error("Missing continuous window");
            join();
            submit(experts,l+1);
            if (!advance && at_start && l<38) {
                CUDA_CHECK_THROW(cudaEventRecord(release[l].e,nullptr));
                submit(experts,l+3);
            }
            ++singles;
            return false;
        }
        submit(experts,b.end);
        if (!on_compute) {
            CUDA_CHECK_THROW(cudaEventRecord(input.e,nullptr));
            CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,input.e,0));
            on_compute=true;
        }
        if (outside) CUDA_CHECK_THROW(cudaStreamWaitEvent(compute,ready[b.end-1].e,0));
        {
#ifdef BLACKWELL_QSA_RESEARCH
            char label[80];
            std::snprintf(label,sizeof(label),"wave18.compute.%d.%d",l,b.end-l);
            QSA_RANGE(label);
#endif
            CUDA_CHECK_THROW(cudaGraphLaunch(b.exec,compute));
        }
        end=b.end;
        // Submit the next pair immediately while this graph is executing.
        // Its release records throttle actual DMA on the transfer stream.
        if (!advance) submit(experts,(std::min)(layers,end+2));
        ++launches;
        longest=(std::max)(longest,size_t(end-l));
        if (!l) join(); // next consumer is the PLE residual on the legacy FIFO
        return true;
    }
    void split_release(int layer) {
        if (!advance && !at_start && layer<38) CUDA_CHECK_THROW(cudaEventRecord(release[layer].e,nullptr));
        CUDA_CHECK_THROW(cudaStreamWaitEvent(nullptr,ready[layer].e,0));
    }
    void drain() { CUDA_CHECK_THROW(cudaStreamSynchronize(compute)); }
    void validate(ExclusiveExperts& experts,std::stop_token stop) {
        // The visibility fence covers all records, scores and error words.
        // No slot or mapped row is reused until this completion.
        QSA_RANGE("wave18.validate");
        auto& f=experts.oracle_plan();
        for (int l=0;l<layers;++l) {
            const auto& r=rows[l];
            const auto& ids=f.oracle.at(f.cursor+l);
            experts.validate_route(r.route.ids,r.route.scores);
            if (!std::equal(ids.begin(),ids.end(),r.route.ids.begin()) || r.invalid ||
                r.packet.hits!=255 || r.packet.count)
                throw std::runtime_error("Continuous Oracle validation failed at "+std::to_string(f.cursor+l));
            auto sorted=ids;
            std::sort(sorted.begin(),sorted.end());
            unsigned mask=0;
            for (int j=0;j<8;++j) {
                const int id=sorted[j];
                if (r.packet.slots[j]!=r.projection.table[id] ||
                    r.packet.slots[j]!=experts.oracle_cache().projected_slot(l,id))
                    throw std::logic_error("Continuous Oracle stale slot");
                const auto* scales=experts.factors(l,id);
                for (int i=0;i<6;i+=2) {
                    const float a=scales[i], b=scales[i+1];
                    if (a<512*FLT_MIN || !std::isfinite((a*448.f)*6.f) || !(a*b>0) || !std::isfinite(a*b))
                        throw std::runtime_error("Invalid continuous expert factors");
                }
                const auto rank=std::find(ids.begin(),ids.end(),id)-ids.begin();
                if (r.projection.copied&(1u<<rank)) mask|=1u<<j;
            }
            if (f.log.is_open()) {
                f.log<<l<<",255,"<<(l<2 ? 0u : mask)<<",0";
                for (int id:sorted) f.log<<','<<id;
                int count=0;
                if (l<38) for (int j=0;j<8;++j) {
                    if (rows[l+2].projection.copied&(1u<<j)) {
                        f.log<<','<<int(f.oracle[f.cursor+l+2][j]);
                        ++count;
                    }
                }
                while (count++<8) f.log<<",-1";
                f.log<<'\n';
            }
        }
        if (stop.stop_requested()) throw OperationCancelled("Continuous Oracle cancelled");
        experts.oracle_cache().finish_oracle();
        f.cursor+=layers;
    }
};

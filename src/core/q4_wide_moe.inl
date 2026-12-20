// Member of Step. Validate the entire layer before dispatching any subset.
// A counting permutation preserves token order and stores the inverse rank
// directly. Disabling grouping keeps the same math with eight-row windows.
void wide_group(const float* x, float* routed, float* scores, const int* ids,
                ExclusiveExperts& experts, Scratch tmp, int rows, bool group) const {
    QSA_RANGE("QSA.expert_group");
    using Cache = moe::ExpertCache;
    constexpr int batch = Cache::kBatch;
    const int assignments = 8*rows;
    std::vector<int> selected(assignments), order(assignments);
    std::vector<float> probabilities(assignments);
    check(cudaMemcpy(selected.data(),ids,assignments*sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(probabilities.data(),scores,assignments*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0; i<assignments; i+=8)
        experts.validate_route({selected.data()+i,8},{probabilities.data()+i,8});
    portable::round_scores(scores,rows);
    check(cudaGetLastError());
    emit("scores",scores,assignments);
    check(cudaMemsetAsync(routed,0,rows*H*sizeof(float)));
    auto* permutation = tmp.take<int>(assignments);
    auto* flags = tmp.take<int>(ExclusiveExperts::batch_flags);
    auto* input = tmp.take(rows*H);
    auto* down = tmp.take(rows*H);
    const auto compute = experts.stream();
    const int window = group ? assignments : 64;
    for (int start=0; start<assignments; start+=window) {
        const int end = (std::min)(start+window,assignments);
        std::array<int,257> offset{};
        for (int i=start; i<end; ++i) {
            if (unsigned(selected[i])>=256) throw std::invalid_argument("Q4 router ID");
            ++offset[selected[i]+1];
        }
        for (int i=0; i<256; ++i) offset[i+1]+=offset[i];
        auto cursor = offset;
        for (int i=start; i<end; ++i) order[cursor[selected[i]]++]=i;
        check(cudaMemcpy(permutation,order.data(),(end-start)*sizeof(int),cudaMemcpyHostToDevice));
#ifdef BLACKWELL_QSA_RESEARCH
        // Reserve late singleton misses first so earlier GPU groups can run
        // during CPU execution. A failed layer drains every outstanding lease.
        struct Jobs {
            std::array<std::future<cpu::Result>,4> pending;
            std::array<int,4> ids{-1,-1,-1,-1};
            ~Jobs() { for (auto& f:pending) if (f.valid()) f.wait(); }
        } jobs;
        auto& teams = experts.singleton_teams();
        size_t active = 0;
        if (group && teams[0]) {
            QSA_RANGE("QSA.singleton_submit");
            std::array<float,H> host;
            for (int id=255; id>=0 && active<teams.size(); --id) {
                if (offset[id+1]-offset[id]!=1 || experts.on_device(layer,id)) continue;
                check(cudaMemcpy(host.data(),x+(order[offset[id]]/8)*H,sizeof(host),cudaMemcpyDeviceToHost));
                jobs.ids[active] = id;
                jobs.pending[active] = teams[active]->submit(experts.lease_host(layer,id),host,
                                                             cpu::Isa::native,stop);
                ++active;
            }
        }
#endif
        for (int id=0; id<256;) {
#ifdef BLACKWELL_QSA_RESEARCH
            if (active && jobs.ids[active-1]==id) {
                QSA_RANGE("QSA.singleton_join");
                auto result = jobs.pending[--active].get();
                experts.touch_singleton(layer,id);
                check(cudaMemcpy(down,result.down.data(),H*sizeof(float),cudaMemcpyHostToDevice));
                portable::scatter_rows(down,routed,scores,permutation+offset[id],1,nullptr);
                check(cudaGetLastError());
                ++id;
                continue;
            }
#endif
            std::array<int,batch> demand{};
            std::array<Cache::RowUse,batch> usage{};
            size_t count = 0;
            for (; id<256 && count<batch; ++id) {
#ifdef BLACKWELL_QSA_RESEARCH
                if (active && jobs.ids[active-1]==id) break;
#endif
                const auto n = offset[id+1]-offset[id];
                if (!n) continue;
                demand[count] = id;
                usage[count++] = {unsigned(n),unsigned(order[offset[id+1]-1]/8)};
            }
            if (!count) continue;
            check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
            experts.dispatch_wide(layer,{demand.data(),count},{usage.data(),count},
                [&](size_t j,const uint8_t* record) {
                    const int m = usage[j].count;
                    auto* ranks = permutation+offset[demand[j]];
                    portable::gather_rows(x,input,ranks,m,compute);
                    check(cudaGetLastError());
                    // Only the last m rows adjoin the scratch region. Keep
                    // the provisional clear bounded to the live span.
                    auto* group_down = down + (rows-m)*H;
                    clear_expert(group_down,tmp,m,compute);
                    expert(record,input,group_down,tmp,compute,experts.factors(layer,demand[j]),
                           flags+j*ExclusiveExperts::flags_per_expert,m,StatusInit::precleared);
                    portable::scatter_rows(group_down,routed,scores,ranks,m,compute);
                    check(cudaGetLastError());
                },stop);
            experts.check_batch(flags);
        }
    }
}

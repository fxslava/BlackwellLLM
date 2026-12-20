// Member of Step. Validate the entire layer before dispatching any subset.
// A counting permutation preserves token order and stores the inverse rank
// directly. Disabling grouping keeps the same math with eight-row windows.
void wide_group(const float* x, float* routed, float* scores, const int* ids,
                ExclusiveExperts& experts, Scratch tmp, int rows, bool group) const {
    QSA_RANGE("QSA.expert_group");
    using Cache = moe::ExpertCache;
    constexpr int batch = Cache::kBatch;
    const int assignments = 8*rows;
    if (!experts.stream() || assignments > ExclusiveExperts::Routes::capacity)
        throw std::invalid_argument("Q4 wide route extent");
    auto& [selected,order,probabilities] = experts.routes();
    // Keep the legacy stream wait outside the blocking pageable D2H call.
    // Otherwise it may also stall the concurrent bank upload API on WDDM.
    if (experts.stream_layers()) check(cudaStreamSynchronize(nullptr));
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
    // Only streamed banks keep every record alive through the last callback.
    // Demand migration can retire a slot immediately after each callback.
    bool banked = group && experts.stream_layers();
#ifdef BLACKWELL_QSA_RESEARCH
    banked = banked && !experts.singleton_teams()[0];
#endif
    BankGroup bank{};
    if (banked) {
        static_assert(batch==BankGroup::capacity && H==BankGroup::hidden && I==BankGroup::inner);
        static_assert(Nvfp4Record::scales==BankGroup::scale_count && Nvfp4Record::packed==3*H*I/2);
        bank.input = x;
        bank.down = down;
        bank.invalid = flags;
        auto work = tmp;
        if (uintptr_t(work.free.data())%alignof(float2)) work.take(1);
        bank.restored = work.take(2*rows*H);
        bank.gate_up = work.take(2*rows*I);
        bank.scales = work.take(batch*Nvfp4Record::scales);
        check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
    }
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
            int packed = 0;
            size_t count = 0;
            for (; id<256 && count<batch; ++id) {
#ifdef BLACKWELL_QSA_RESEARCH
                if (active && jobs.ids[active-1]==id) break;
#endif
                const auto n = offset[id+1]-offset[id];
                if (!n) continue;
                // Bound the provisional batch by the existing tile workspace.
                if (banked && packed+n>rows) break;
                packed += n;
                demand[count] = id;
                usage[count++] = {unsigned(n),unsigned(order[offset[id+1]-1]/8)};
            }
            if (!count) continue;
            if (!banked) check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
            experts.dispatch_wide(layer,{demand.data(),count},{usage.data(),count},
                [&](size_t j,const uint8_t* record) {
                    const int m = usage[j].count;
                    auto* ranks = permutation+offset[demand[j]];
                    if (banked) {
                        auto& entry = bank.experts[j];
                        entry.record = record;
                        std::copy_n(experts.factors(layer,demand[j]),6,entry.factors);
                        entry.end = offset[demand[j]+1]-offset[demand[0]];
                        if (j+1 != count) return;
                        QSA_RANGE("QSA.expert_gpu");
                        bank.count = int(count);
                        bank.ranks = permutation+offset[demand[0]];
                        experts.issue_group(count,[&] {
                            check(launch_bank_group(bank,compute));
                            // One stream preserves BF16 index_add order for tokens
                            // that route to several experts in this batch.
                            int begin = 0;
                            for (size_t i=0;i<count;++i) {
                                portable::scatter_rows(down+begin*H,routed,scores,bank.ranks+begin,
                                                       int(usage[i].count),compute);
                                check(cudaGetLastError());
                                begin = bank.experts[i].end;
                            }
                        });
                        return;
                    }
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
            if (!banked) experts.check_batch(flags);
        }
        // All provisional writers run in FIFO order. Only the sticky failure
        // flag survives scratch reuse. Join before publishing any residual.
        if (banked) experts.check_batch(flags);
    }
}

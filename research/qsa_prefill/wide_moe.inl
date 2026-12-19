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
        for (int id=0; id<256;) {
            std::array<int,batch> demand{};
            std::array<Cache::RowUse,batch> usage{};
            size_t count = 0;
            for (; id<256 && count<batch; ++id) {
                const auto n = offset[id+1]-offset[id];
                if (!n) continue;
                demand[count] = id;
                usage[count++] = {unsigned(n),unsigned(order[offset[id+1]-1]/8)};
            }
            if (!count) break;
            check(cudaMemsetAsync(flags,0,ExclusiveExperts::batch_flags*sizeof(int)));
            experts.dispatch_wide(layer,{demand.data(),count},{usage.data(),count},
                [&](size_t j,const uint8_t* record) {
                    const int m = usage[j].count;
                    auto* ranks = permutation+offset[demand[j]];
                    portable::gather_rows(x,input,ranks,m,compute);
                    check(cudaGetLastError());
                    clear_expert(down,tmp,m,compute);
                    expert(record,input,down,tmp,compute,experts.factors(layer,demand[j]),
                           flags+j*ExclusiveExperts::flags_per_expert,m);
                    portable::scatter_rows(down,routed,scores,ranks,m,compute);
                    check(cudaGetLastError());
                },stop);
            experts.check_batch(flags);
        }
    }
}

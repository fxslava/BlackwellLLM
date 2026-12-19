#pragma once
// Included inside q4_stage. Use a short real prefix for cheap repeated recovery.
void lifecycle(Generation& gen, ExclusiveExperts& experts, const Ids& prompt) {
    ASSERT_EQ(gen.position(),0u);
    const Ids prefix{9707,11,1879,0};
    ASSERT_GE(prompt.size(),4u);
    const auto suffix=std::span(prompt).last(4);
    // Compare the entire five-position prefix with GPU prefill, before
    // drawing any conclusions from the suffix logits or sampling.
    std::vector<std::vector<char>> boundary;
    size_t cursor=0;
    bool comparing=false, divergent=false;
    const Trace audit=[&](int layer,const char* op,const void* ptr,size_t bytes) {
        const std::string_view key(op);
        if (key!="mlp_input" && key!="ids" && key!="routed" && key!="output") return;
        if (comparing && (divergent || cursor==boundary.size())) return;
        std::vector<char> values(bytes);
        CUDA_CHECK_THROW(cudaMemcpy(values.data(),ptr,bytes,cudaMemcpyDeviceToHost));
        if (!comparing) {
            boundary.push_back(std::move(values));
        } else if (values!=boundary[cursor++]) {
            divergent=true;
            ADD_FAILURE() << "First CPU vs GPU prefix difference at row "
                << (cursor-1)/(40*4) << " layer " << layer << " " << op;
        }
    };
    const auto start=gen.generate(prefix,1,{},{},audit);
    ASSERT_EQ(start.tokens.size(),1u);
    const auto committed=gen.position();
    ASSERT_EQ(committed,prefix.size()+1);
    Ids replay=prefix;
    replay.push_back(start.tokens.front());
    replay.insert(replay.end(),suffix.begin(),suffix.end());

    // Admission must happen before any forward, output or expert work.
    bool touched=false;
    const Trace mark=[&](int,const char*,const void*,size_t){ touched=true; };
    const auto before=experts.stats();
    EXPECT_THROW(gen.generate(suffix,Generation::limit-committed-suffix.size()+1,
        [&](uint32_t){ touched=true; },{},mark),std::out_of_range);
    ASSERT_FALSE(touched);
    ASSERT_EQ(experts.stats().batches,before.batches);
    ASSERT_EQ(gen.position(),committed);

    // Cancel after a whole PLE tile commits, then inside the first decoded
    // row of a separate request. Neither failure can expose the suffix.
    const Ids tiled(65,9707);
    for (auto input : {std::span(tiled),suffix}) {
        std::stop_source source;
        size_t rows=0;
        const size_t interrupt=input.size()==65 ? 65 : input.size()+1;
        const Trace cancel=[&](int layer,const char* op,const void*,size_t) {
            if (layer==39 && std::string_view(op)=="output" && ++rows==interrupt)
                source.request_stop();
        };
        EXPECT_THROW(gen.generate(input,2,{},source.get_token(),cancel),std::runtime_error);
        ASSERT_TRUE(source.stop_requested());
        ASSERT_EQ(gen.position(),committed);
    }
    bool injected=false;
    const Trace fail=[&](int layer,const char* op,const void*,size_t) {
        if (layer==39 && std::string_view(op)=="output") {
            injected=true;
            throw std::bad_alloc();
        }
    };
    EXPECT_THROW(gen.generate(suffix,2,{},{},fail),std::bad_alloc);
    ASSERT_TRUE(injected);
    ASSERT_EQ(gen.position(),committed);

    // Capture full next-token logits after the retry. Replay the exact
    // committed IDs and suffix in one prompt with the same sampling seed.
    auto sample=[&](std::span<const uint32_t> input,std::vector<float>& logits) {
        size_t rows=0;
        const Trace capture=[&](int layer,const char* op,const void* ptr,size_t bytes) {
            if (comparing) audit(layer,op,ptr,bytes);
            if (std::string_view(op)!="logits") return;
            EXPECT_EQ(experts.hybrid(),rows>=input.size());
            if (++rows==input.size()) {
                logits.resize(bytes/sizeof(float));
                CUDA_CHECK_THROW(cudaMemcpy(logits.data(),ptr,bytes,cudaMemcpyDeviceToHost));
            }
        };
        return gen.generate(input,3,{},{},capture,HybridMode::gpu,HybridMode::first,
                            {},1.f,.95f,20,123u);
    };
    std::vector<float> retry,control;
    const auto continued=sample(suffix,retry);
    ASSERT_EQ(gen.position(),replay.size()+continued.tokens.size()+size_t(continued.eos));
    gen.reset();
    ASSERT_EQ(gen.position(),0u);
    // First replay the same scheduling history without any failed request.
    // Keep the all-GPU prefill comparison below as a separate strict check.
    ASSERT_EQ(gen.generate(prefix,1).tokens,start.tokens);
    std::vector<float> same;
    const auto clean=sample(suffix,same);
    ASSERT_EQ(retry.size(),same.size());
    ASSERT_EQ(std::memcmp(retry.data(),same.data(),same.size()*sizeof(float)),0);
    ASSERT_EQ(clean.tokens,continued.tokens);
    ASSERT_EQ(clean.terminal,continued.terminal);
    std::cout << "same-policy recovery exact" << std::endl;
    gen.reset();
    comparing=true;
    const auto single=sample(replay,control);
    if (!divergent) ASSERT_EQ(cursor,boundary.size());
    ASSERT_EQ(retry.size(),Generation::vocab);
    ASSERT_EQ(control.size(),retry.size());
    EXPECT_EQ(std::memcmp(retry.data(),control.data(),control.size()*sizeof(float)),0);
    EXPECT_EQ(single.tokens,continued.tokens);
    EXPECT_EQ(single.terminal,continued.terminal);

    gen.reset();
    Ids visible;
    const auto stopped=gen.generate(prefix,2,[&](uint32_t id){visible.push_back(id);},
        {},{},HybridMode::first,HybridMode::dynamic,start.tokens);
    EXPECT_TRUE(stopped.stopped);
    EXPECT_TRUE(visible.empty() && stopped.tokens.empty());
    EXPECT_EQ(gen.position(),committed);
    gen.reset();
    EXPECT_EQ(gen.generate(prefix,1).tokens,start.tokens);
    gen.reset();
}

// An INT8 replay must restore the actual decode trajectory, including its
// phase boundaries. An all-prompt replay would read different values.
void sealed_recovery(Generation& gen, const Ids& prompt) {
    ASSERT_GE(prompt.size(),16u);
    const auto suffix=std::span(prompt).last(2);
    gen.reset();
    const auto first=gen.generate(prompt,1);
    const size_t committed=gen.position();
    ASSERT_EQ(committed,prompt.size()+1);
    bool injected=false;
    const Trace fail=[&](int,const char* op,const void*,size_t) {
        if (std::string_view(op)=="logits") {
            injected=true;
            throw std::bad_alloc();
        }
    };
    EXPECT_THROW(gen.generate(suffix,1,{},{},fail),std::bad_alloc);
    ASSERT_TRUE(injected);
    ASSERT_EQ(gen.position(),committed);
    auto resume=[&](std::vector<float>& logits) {
        return gen.generate(suffix,1,{},{},[&](int,const char* op,const void* ptr,size_t bytes) {
            if (std::string_view(op)!="logits") return;
            size_t offset=logits.size();
            logits.resize(offset+bytes/sizeof(float));
            CUDA_CHECK_THROW(cudaMemcpy(logits.data()+offset,ptr,bytes,cudaMemcpyDeviceToHost));
        });
    };
    std::vector<float> retry,clean;
    const auto a=resume(retry);
    gen.reset();
    ASSERT_EQ(gen.generate(prompt,1).tokens,first.tokens);
    const auto b=resume(clean);
    ASSERT_EQ(retry.size(),3*Generation::vocab);
    ASSERT_EQ(retry,clean);
    ASSERT_EQ(a.tokens,b.tokens);
    ASSERT_EQ(a.terminal,b.terminal);
    gen.reset();
}

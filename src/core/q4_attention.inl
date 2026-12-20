// Member of decoder_detail::Step. Reuse the native BF16 GEMV, independent
// four-row indexer state, causal page transaction and final O projection.
void connected_full(const float* x, float* result, Scratch tmp, int rows) const {
    auto* cache = state.cache();
    if (!cache || !native || rows < 1 || rows > 64)
        throw std::invalid_argument("Wide QSA requires native GPU pages");
    cache->prefetch(layer/4);
    const auto base = prefix + "self_attn.";
    const size_t t = size_t(rows);
    auto* qg = tmp.take(t*D);
    auto* q = tmp.take(t*4096);
    auto* gate = tmp.take(t*4096);
    auto* k = tmp.take(t*512);
    auto* v = tmp.take(t*512);
    {
        QSA_RANGE("QSA.qkv");
        project(base+"q_proj",x,qg,D,H,rows);
        project(base+"k_proj",x,k,512,H,rows);
        project(base+"v_proj",x,v,512,H,rows);
        launch_qg_split_batched(qg,q,gate,16,256,rows,nullptr);
        check(cudaGetLastError());
        check(connected_qk(q,weight(base+"q_norm.weight",256).data,16,position,rows));
        check(connected_qk(k,weight(base+"k_norm.weight",256).data,2,position,rows));
    }
    const int c = state.capacity();
    const size_t groups = size_t(c/4);
    auto* iqk = tmp.take(t*640);
    auto* ids = tmp.take<int>(t*2051);
    {
        QSA_RANGE("QSA.index_projection");
        project(base+"indexer.index_qk_proj",x,iqk,640,H,rows);
    }
    auto* prepared = tmp.take(t*512);
    check(connected_indexer({position,rows,c,{iqk,t*640},
        weight(base+"indexer.q_layernorm.weight",128),weight(base+"indexer.k_layernorm.weight",128),
        {prepared,t*512},{state.keys(layer),groups*128},{state.tail(layer),384},
        {tmp.take(t*groups),t*groups},{ids,t*2051}},compact_path(state.path())));
#ifdef BLACKWELL_QSA_RESEARCH
    // Layer 39. Save staged K,V and the final 1024 Q,gate,ordered IDs.
    // Keep this out of normal builds and use a private, fresh output file.
    if (layer==39 && position<8192) {
        if (const char* path=std::getenv("BW_Q4_ATTN_FIXTURE"); path && *path) {
            std::ofstream file(path,std::ios::binary|std::ios::app);
            file.seekp(0,std::ios::end);
            const auto prior=std::streamoff(position)*1024+
                std::streamoff(position>7168 ? position-7168 : 0)*(8192+2051);
            if (rows!=64 || file.tellp()!=prior*4)
                throw std::runtime_error("Expected fresh aligned Q4 attention fixture");
            auto save = [&](const void* ptr,size_t count) {
                std::vector<char> bytes(count*4);
                check(cudaMemcpy(bytes.data(),ptr,bytes.size(),cudaMemcpyDeviceToHost));
                file.write(bytes.data(),bytes.size());
            };
            save(k,t*512);
            save(v,t*512);
            if (position>=7168) {
                save(q,t*4096);
                save(gate,t*4096);
                save(ids,t*2051);
            }
            file.close();
            if (!file) throw std::runtime_error("Cannot save Q4 attention fixture");
        }
    }
    // Private fixture only. Save the last 1024 prepared queries in order,
    // then the visible pooled keys once. No model bytes or control tokens.
    if (layer==39 && position>=7168 && position<8192) {
        if (const char* path=std::getenv("BW_Q4_INDEX_FIXTURE"); path && *path) {
            std::ofstream file(path,std::ios::binary|std::ios::app);
            file.seekp(0,std::ios::end);
            if (rows!=64 || file.tellp()!=std::streamoff(position-7168)*512*4)
                throw std::runtime_error("Expected fresh aligned Q4 index fixture");
            auto save = [&](const float* ptr,size_t count) {
                std::vector<float> values(count);
                check(cudaMemcpy(values.data(),ptr,count*sizeof(float),cudaMemcpyDeviceToHost));
                file.write(reinterpret_cast<const char*>(values.data()),count*sizeof(float));
            };
            save(prepared,t*512);
            if (position+rows==8192) save(state.keys(layer),2048*128);
            file.close();
            if (!file) throw std::runtime_error("Cannot save Q4 index fixture");
        }
    }
#endif
    for (int i=0; i<rows; ++i) emit("index_ids",ids+i*2051,2051);
    auto* out = tmp.take(t*4096);
    cache->connected(layer/4,position,rows,k,v,q,ids,gate,out,tmp.free,
        rows==64 && state.path()!=QsaPath::tensor ? QsaPath::intra_heads : state.path());
    {
        QSA_RANGE("QSA.out_projection");
        project(base+"o_proj",out,result,H,4096,rows);
    }
}

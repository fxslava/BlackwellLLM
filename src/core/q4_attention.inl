// Member of decoder_detail::Step. Reuse the native BF16 GEMV, independent
// four-row indexer state, causal page transaction and final O projection.
void connected_full(const float* x, float* result, Scratch tmp, int rows) const {
    auto* cache = state.cache();
    if (!cache || !native || rows < 1 || rows > 64)
        throw std::invalid_argument("Wide QSA requires native GPU pages");
    cache->prefetch(layer/4);
    constexpr std::string_view base = "self_attn.";
    const size_t t = size_t(rows);
    auto* qg = tmp.take(t*D);
    auto* q = tmp.take(t*4096);
    auto* gate = tmp.take(t*4096);
    auto* k = tmp.take(t*512);
    auto* v = tmp.take(t*512);
    {
        QSA_RANGE("QSA.qkv");
        project({base,"q_proj"},x,qg,D,H,rows);
        project({base,"k_proj"},x,k,512,H,rows);
        project({base,"v_proj"},x,v,512,H,rows);
        launch_qg_split_batched(qg,q,gate,16,256,rows,nullptr);
        check(cudaGetLastError());
        check(connected_qk(q,weight({base,"q_norm.weight"},256).data,16,position,rows));
        check(connected_qk(k,weight({base,"k_norm.weight"},256).data,2,position,rows));
    }
    const int c = state.capacity();
    const size_t groups = size_t(c/4);
    auto* iqk = tmp.take(t*640);
    auto* ids = tmp.take<int>(t*2051);
    {
        QSA_RANGE("QSA.index_projection");
        project({base,"indexer.index_qk_proj"},x,iqk,640,H,rows);
    }
    check(connected_indexer({position,rows,c,{iqk,t*640},
        weight({base,"indexer.q_layernorm.weight"},128),weight({base,"indexer.k_layernorm.weight"},128),
        {tmp.take(t*512),t*512},{state.keys(layer),groups*128},{state.tail(layer),384},
        {tmp.take(t*groups),t*groups},{ids,t*2051}},compact_path(state.path())));
    for (int i=0; i<rows; ++i) emit("index_ids",ids+i*2051,2051);
    auto* out = tmp.take(t*4096);
    cache->connected(layer/4,position,rows,k,v,q,ids,gate,out,tmp.free,
        rows==64 && state.path()!=QsaPath::tensor ? QsaPath::intra_heads : state.path());
    {
        QSA_RANGE("QSA.out_projection");
        project({base,"o_proj"},out,result,H,4096,rows);
    }
}

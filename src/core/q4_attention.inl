// Member of decoder_detail::Step. Reuse the native BF16 GEMV, independent
// four-row indexer state, causal page transaction and final O projection.
void connected_full(const float* x, float* result, Scratch tmp, int rows) const {
    if (rows == 1 && graphs && graphs->attention()) return graph_full(x,result,tmp);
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

// One-row BF16 RAM decode. Host dispatch chooses a prebuilt variant by
// fourth-row pooling and the radix threshold. Within each topology every
// kernel reads the same device position. Capture has no page side effects.
void graph_full(const float* x, float* result, Scratch tmp) const {
    QSA_RANGE("QSA.normal");
    constexpr std::string_view base = "self_attn.";
    auto* cache = state.cache();
    if (!cache || !native || state.path()!=QsaPath::pointer || trace)
        throw std::logic_error("Invalid QSA decode graph dispatch");
    const bool building = graphs->building();
    cache->begin_decode_attention(layer/4,position,building);
    const int c = state.capacity();
    const size_t groups = c/4;
    auto* qg = tmp.take(D);
    auto* q = tmp.take(4096);
    auto* gate = tmp.take(4096);
    auto* k = tmp.take(512);
    auto* v = tmp.take(512);
    auto* iqk = tmp.take(640);
    auto* ids = tmp.take<int>(2051);
    auto* queries = tmp.take(512);
    auto* scores = tmp.take(groups);
    auto* out = tmp.take(4096);
    auto* compact = tmp.take(8720/sizeof(float));
    const auto* pos = graphs->position();
    const auto index = [&](bool pool, bool radix) {
        const auto region = radix ? (pool ? Region::attentionLongPool : Region::attentionLong)
                                  : (pool ? Region::attentionPool : Region::attention);
        graphs->run(region,layer,[&](cudaStream_t stream) {
            if (graphs->fused(16)) {
                check(decode_projections(x,
                    weight({base,"q_proj"},D*H,true).data,
                    weight({base,"k_proj"},512*H,true).data,
                    weight({base,"v_proj"},512*H,true).data,
                    weight({base,"indexer.index_qk_proj"},640*H,true).data,
                    q,gate,k,v,iqk,stream));
            } else {
                project({base,"q_proj"},x,qg,D,H,1,stream);
                project({base,"k_proj"},x,k,512,H,1,stream);
                project({base,"v_proj"},x,v,512,H,1,stream);
                launch_qg_split_batched(qg,q,gate,16,256,1,stream);
                check(cudaGetLastError());
            }
            check(decode_qk(q,weight({base,"q_norm.weight"},256).data,16,pos,stream));
            check(decode_qk(k,weight({base,"k_norm.weight"},256).data,2,pos,stream));
            if (!graphs->fused(16)) project({base,"indexer.index_qk_proj"},x,iqk,640,H,1,stream);
            check(decode_indexer({0,1,c,{iqk,640},
                weight({base,"indexer.q_layernorm.weight"},128),
                weight({base,"indexer.k_layernorm.weight"},128),
                {queries,512},{state.keys(layer),groups*128},{state.tail(layer),384},
                {scores,groups},{ids,2051}},pos,pool,radix,stream));
            cache->capture_append(layer/4,k,v,pos,stream);
        });
    };
    if (building) {
        index(false,false);
        index(true,false);
        if (c>4096) index(false,true);
        if (c>4099) index(true,true);
    } else index(position%4==3,position>=4096);

    const bool projected = cache->decode_attention(layer/4,position,q,ids,gate,out,building,graphs->fused(128),
        [&](PagedAttention op) {
            graphs->run(Region::attentionOut,layer,[&](cudaStream_t stream) {
                cache->capture_descriptors(pos,stream,layer/4);
                decode_pointed(op,compact,pos,stream);
                check(cudaGetLastError());
                project({base,"o_proj"},out,result,H,4096,1,stream);
            });
        });
    if (!projected) project({base,"o_proj"},out,result,H,4096);
}

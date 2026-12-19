#include "q4_weights.h"
#include "memory_pool.h"
#include <cmath>

namespace blackwell::qwen4 {
namespace {
const std::string language = "model.language_model.";
const std::string ngram = language + "layers.1.ple.ple_embedding.";
using Shape = std::initializer_list<size_t>;

// Enumerate the expected text tensors, not arbitrary fields supplied by
// the checkpoint. SafetensorsLoader's selected path enforces local shards.
template<class Visit>
void schema(Visit visit, bool dense_only = false) {
    auto bf = [&](const std::string& name, Shape shape) { visit(name,"BF16",shape); };
    auto mix = [&](const std::string& base) {
        bf(base+"hc_norm.weight",{8192});
        bf(base+"input_mix_weight_down.weight",{256,8192});
        bf(base+"input_mix_weight_up.weight",{8192,256});
    };
    bf(language+"embed_tokens.weight",{248320,2048});
    bf("lm_head.weight",{248320,2048});
    mix(language+"hyper_connection_mixer.");
    for (int l=0;l<40;++l) {
        const auto layer=language+"layers."+std::to_string(l)+".";
        for (auto part : {"attn_hyper_connection.","mlp_hyper_connection."}) {
            mix(layer+part);
            bf(layer+part+"block_inject_weight.weight",{4,8192});
        }
        if (l%4==3) {
            const auto a=layer+"self_attn.";
            bf(a+"indexer.index_qk_proj.weight",{640,2048});
            bf(a+"indexer.q_layernorm.weight",{128});
            bf(a+"indexer.k_layernorm.weight",{128});
            bf(a+"k_norm.weight",{256});
            bf(a+"q_norm.weight",{256});
            bf(a+"k_proj.weight",{512,2048});
            bf(a+"v_proj.weight",{512,2048});
            bf(a+"q_proj.weight",{8192,2048});
            bf(a+"o_proj.weight",{2048,4096});
        } else {
            const auto a=layer+"linear_attn.";
            bf(a+"A_log",{32});
            bf(a+"conv1d.weight",{8192,1,4});
            bf(a+"dt_bias",{32});
            bf(a+"in_proj_a.weight",{32,2048});
            bf(a+"in_proj_b.weight",{32,2048});
            bf(a+"in_proj_qkv.weight",{8192,2048});
            bf(a+"in_proj_z.weight",{4096,2048});
            bf(a+"norm.weight",{128});
            bf(a+"out_proj.weight",{2048,4096});
        }
        const auto m=layer+"mlp.";
        bf(m+"gate.weight",{256,2048});
        bf(m+"shared_expert.down_proj.weight",{2048,512});
        bf(m+"shared_expert.gate_proj.weight",{512,2048});
        bf(m+"shared_expert.up_proj.weight",{512,2048});
        bf(m+"shared_expert_gate.weight",{1,2048});
        if (dense_only) continue;
        for (int e=0;e<256;++e) {
            const auto prefix=m+"experts."+std::to_string(e)+".";
            for (std::string_view proj : {"down","gate","up"}) {
                const auto p=prefix+std::string(proj)+"_proj.";
                const size_t out=proj=="down"?2048:512, in=proj=="down"?512:2048;
                visit(p+"weight","U8",Shape{out,in/2});
                visit(p+"weight_scale","F8_E4M3",Shape{out,in/16});
                visit(p+"input_scale","F32",Shape{});
                visit(p+"weight_scale_2","F32",Shape{});
            }
        }
    }
    const auto ple=language+"layers.1.ple.";
    bf(ple+"conv1d.weight",{8192,1,4});
    bf(ple+"key_proj.weight",{8192,2048});
    bf(ple+"value_proj.weight",{2048,2048});
    for (auto name : {"norm_conv","norm_key","norm_query"})
        bf(ple+name+".weight",{8192});
    if (dense_only) return;
    visit(ngram+"layer_multipliers","I64",Shape{3});
    visit(ngram+"ngram_heads_vocab_sizes","I64",Shape{16});
    visit(ngram+"ngram_heads_offsets","I64",Shape{16});
    visit(ngram+"ngram_embedding.weight_scale","F32",Shape{1});
    for (int i=0;i<128;++i)
        visit(ngram+"ngram_embedding.shard_"+std::to_string(i)+".weight","F8_E4M3",Shape{1250028,128});
}

// Shapes and element widths come only from the fixed schema above.
size_t tensor_bytes(std::string_view dtype, Shape shape) {
    size_t bytes = dtype=="BF16" ? 2 : dtype=="I64" ? 8 : dtype=="F32" ? 4 : 1;
    for (auto n : shape) bytes *= n;
    return bytes;
}
} // namespace

size_t TextWeights::dense_bytes() {
    static const size_t total = [] {
        size_t bytes = 0;
        schema([&](const std::string&,std::string_view dtype,Shape shape) {
            const auto count = tensor_bytes(dtype,shape);
            if (count > dense_limit-bytes) throw std::runtime_error("Qwen4 dense budget exceeded");
            bytes += count;
        },true);
        return bytes;
    }();
    return total;
}

std::ifstream& TextWeights::file(const TensorEntry& t) {
    auto& f=files_.try_emplace(t.file_path,t.file_path,std::ios::binary).first->second;
    if (!f) throw std::runtime_error("Cannot read Qwen4 shard "+t.file_path);
    return f;
}

TextWeights::TextWeights(const std::string& root) {
    SafetensorsLoader::Selection keys;
    schema([&](const std::string& key,std::string_view,Shape){ keys.insert(key); });
    const SafetensorsLoader loader(root+"/model.safetensors.index.json",keys);
    std::vector<const TensorEntry*> tensors;
    size_t bytes=0;
    schema([&](const std::string& key,std::string_view dtype,Shape shape) {
        const auto& t=loader.get_tensor(key);
        if (t.dtype!=dtype || t.byte_size!=tensor_bytes(dtype,shape) ||
            !std::equal(t.shape.begin(),t.shape.end(),shape.begin(),shape.end()))
            throw std::runtime_error("Qwen4 tensor dtype or shape mismatch: "+key);
        tensors.push_back(&t);
        if (dtype=="BF16") bytes+=t.byte_size;
    });
    if (bytes != dense_bytes()) throw std::runtime_error("Qwen4 dense size mismatch");
    std::sort(tensors.begin(),tensors.end(),[](auto* a,auto* b) {
        return std::tie(a->file_path,a->file_offset)<std::tie(b->file_path,b->file_offset);
    });
    for (size_t i=1;i<tensors.size();++i) {
        const auto& a=*tensors[i-1];
        const auto& b=*tensors[i];
        if (a.file_path==b.file_path && a.file_offset+a.byte_size>b.file_offset)
            throw std::runtime_error("Overlapping Qwen4 tensor: "+b.name);
    }
    auto read=[&](const std::string& key,auto& data) {
        const auto& t=loader.get_tensor(ngram+key);
        if (t.byte_size!=sizeof(data) ||
            !file(t).seekg(t.file_offset).read(reinterpret_cast<char*>(&data),sizeof(data)))
            throw std::runtime_error("Invalid Qwen4 metadata: "+key);
    };
    read("layer_multipliers",hash.multipliers);
    read("ngram_heads_vocab_sizes",hash.sizes);
    read("ngram_heads_offsets",hash.offsets);
    read("ngram_embedding.weight_scale",scale);
    if (!std::isfinite(scale) || scale<=0) throw std::runtime_error("Invalid Qwen4 PLE scale");
    (void)hash.rows(0,NgramHistory{});
    for (int i=0;i<128;++i) {
        const auto& t=loader.get_tensor(ngram+"ngram_embedding.shard_"+std::to_string(i)+".weight");
        parts.push_back({t.file_path,t.file_offset,t.byte_size,128});
    }
    if (NgramReader::layout(parts).bytes != ple_bytes)
        throw std::runtime_error("Qwen4 PLE size mismatch");
    sources_.resize(records);
    for (size_t id=0;id<records;++id) {
        const auto prefix=language+"layers."+std::to_string(id/256)+".mlp.experts."+
                          std::to_string(id%256)+".";
        size_t p=0;
        for (auto name : {"down","gate","up"}) {
            const auto proj=prefix+name+"_proj.";
            auto& f=file(loader.get_tensor(proj+"weight"));
            auto offset=[&](const char* field) {
                const auto& t=loader.get_tensor(proj+field);
                if (&file(t)!=&f) throw std::runtime_error("Split Qwen4 projection: "+proj);
                return t.file_offset;
            };
            sources_[id][p++]={&f,offset("weight"),offset("weight_scale"),
                               offset("input_scale"),offset("weight_scale_2")};
        }
    }
    // All geometry and physical extents have been checked before device allocation.
    PinnedHostPool chunk(upload_bytes);
    size_t allocated = 0;
    for (auto* tensor : tensors) {
        const auto& t=*tensor;
        if (t.dtype!="BF16") continue;
        auto& dst=dense[t.name];
        dst.allocate(t.byte_size/2);
        allocated += dst.size_bytes();
        auto& f=file(t);
        f.seekg(t.file_offset);
        for (size_t pos=0;pos<t.byte_size;pos+=chunk.capacity()) {
            const auto count=(std::min)(chunk.capacity(),t.byte_size-pos);
            if (!f.read(static_cast<char*>(chunk.base()),count)) throw std::runtime_error(t.name);
            CUDA_CHECK_THROW(cudaMemcpy(dst.get()+pos/2,chunk.base(),count,cudaMemcpyHostToDevice));
        }
    }
    if (allocated != bytes) throw std::runtime_error("Qwen4 dense allocation mismatch");
}
} // namespace blackwell::qwen4

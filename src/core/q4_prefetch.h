#pragma once
#include "kernels/q4_wide.h"
#include "moe_storage.h"
#include <fstream>
#include <cstdlib>
#include <string>
#include <array>
#include <bit>
#include <cmath>
#include <algorithm>

namespace blackwell::qwen4 {

// Draft-only, single engine owner. The route event also publishes any
// activation slice copied into the permanent tail of the pinned route row.
struct Forecast {
    static std::string option(const char* key) {
        const auto* p = std::getenv(key);
        return p ? p : "";
    }
    static bool enabled() { return !option("BW15_MODE").empty(); }
    static size_t hidden_bytes() {
        const auto name = option("BW15_MODE");
        if (name=="record" || name=="router" || name=="router_gate") return 2048*sizeof(float);
        if (name=="gpu_gate" || name=="gpu_router") return 256*sizeof(float);
        if (name=="linear" || name=="mlp" || name=="hybrid") return 128*sizeof(float);
        return 0;
    }
    bool mapped_gate() const { return mode=="gpu_gate" || mode=="gpu_router"; }
    const size_t width = hidden_bytes();
    const std::string mode = option("BW15_MODE");
    using Route = std::array<int,8>;
    std::ofstream dump, log;
    std::vector<std::array<unsigned char,8>> oracle;
    std::vector<float> weights, freq, cutoff;
    std::array<float,40*256> history{};
    // A trace concatenates committed conversations. Only explicit reset
    // advances the origin. Recovery replays from this origin, including
    // when an exception interrupted a single layer of the last token.
    size_t cursor = 0, origin = 0;
    static size_t knob(const char* key,size_t fallback,size_t low,size_t high) {
        const auto text = option(key);
        if (text.empty()) return fallback;
        size_t used;
        size_t v = std::stoul(text,&used);
        if (used!=text.size() || v<low || v>high) throw std::invalid_argument(key);
        return v;
    }
    const size_t h=knob("BW15_H",2,1,39), budget=knob("BW15_B",8,1,8);
    const size_t partition=knob("BW15_PART",0,0,320);
    const bool dry=knob("BW15_DRY",0,0,1)!=0;
    template<class T>
    static void load(std::vector<T>& dst, const std::string& path, size_t count) {
        std::ifstream in(path,std::ios::binary|std::ios::ate);
        const auto n=static_cast<size_t>(in.tellg());
        if (!in || !n || n%sizeof(T) || (count && n/sizeof(T)!=count) || n>128*1024*1024)
            throw std::invalid_argument("Invalid forecast data: "+path);
        dst.resize(n/sizeof(T));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(dst.data()),n)) throw std::runtime_error("Forecast read failed");
        if constexpr (std::is_same_v<T,float>)
            for (float v : dst) if (!std::isfinite(v)) throw std::invalid_argument("Nonfinite forecast weight");
    }
    Forecast() {
        if (!option("BW15_LOG").empty()) {
            log.exceptions(std::ios::failbit|std::ios::badbit);
            log.open(option("BW15_LOG"));
        }
        const auto base=option("BW15_WEIGHTS")+"/";
        const auto suffix="-"+std::to_string(h)+".bin";
        if (mode=="record" || mode=="trace") {
            dump.exceptions(std::ios::failbit|std::ios::badbit);
            dump.open(option("BW15_OUT"),std::ios::binary);
        } else if (mode=="oracle") {
            load(oracle,option("BW15_IDS"),0);
            if (oracle.size()%40) throw std::invalid_argument("Incomplete oracle token");
        } else if (mapped_gate()) {
            if (mode=="gpu_gate") load(cutoff,base+"gate"+suffix,40);
        } else if (mode=="router" || mode=="router_gate") {
            std::vector<uint16_t> gate;
            load(gate,option("BW15_ROUTER"),40*256*2048);
            weights.resize(gate.size());
            for (size_t i=0;i<gate.size();++i)
                weights[i]=std::bit_cast<float>(static_cast<uint32_t>(gate[i])<<16);
            if (mode=="router_gate") load(cutoff,base+"gate"+suffix,40);
        } else if (mode=="linear" || mode=="hybrid") {
            load(weights,base+"linear"+suffix,40*129*256);
        } else if (mode=="mlp") load(weights,base+"mlp"+suffix,40*(129*32+33*256));
        else if (mode=="transition") load(weights,base+"transition"+suffix,40*256*256);
        else if (mode!="recency" && mode!="frequency" && mode!="baseline")
            throw std::invalid_argument("Unknown BW15_MODE");
        if (mode=="frequency" || mode=="hybrid") load(freq,base+"freq.bin",40*256);
    }
    void reset() { history.fill(0); }
    void new_conversation() noexcept { origin = cursor; }
    void replay_prefix() noexcept { cursor = origin; }
    static void affine(const float* x, const float* w, int n, int m, float* out) {
        std::copy_n(w+n*m,m,out);
        for (int i=0;i<n;++i)
            for (int j=0;j<m;++j) out[j]+=x[i]*w[i*m+j];
    }
    size_t predict(size_t target,const Route& ids,const float* x,std::array<int,256>& candidates) const {
        if (mode=="oracle") {
            const auto& future=oracle.at(cursor+h);
            std::copy(future.begin(),future.end(),candidates.begin());
            return 8;
        }
        std::array<float,256> score{};
        if (mode=="linear" || mode=="hybrid") {
            affine(x,weights.data()+target*129*256,128,256,score.data());
        } else if (mode=="mlp") {
            const auto* w=weights.data()+target*(129*32+33*256);
            float hidden[32];
            affine(x,w,128,32,hidden);
            for (auto& f:hidden) f=(std::max)(0.f,f);
            affine(hidden,w+129*32,32,256,score.data());
        } else if (mapped_gate()) {
            std::copy_n(x,256,score.begin());
        } else if (mode=="transition") {
            for (int id:ids) {
                const auto* w=weights.data()+(target*256+id)*256;
                for (int j=0;j<256;++j) score[j]+=w[j];
            }
        } else if (mode=="recency") {
            std::copy_n(history.data()+target*256,256,score.begin());
        } else if (mode=="router" || mode=="router_gate") {
            for (int j=0;j<256;++j) {
                const auto* w=weights.data()+(target*256+j)*2048;
                float partial[8]{};
                for (int i=0;i<2048;i+=8)
                    for (int k=0;k<8;++k) partial[k]+=x[i+k]*w[i+k];
                for (float v:partial) score[j]+=v;
            }
        }
        size_t count=0;
        for (int j=0;j<256;++j) {
            if (!freq.empty()) score[j]+=freq[target*256+j];
            if (std::isfinite(score[j]) && (cutoff.empty() || score[j]>=cutoff[target]))
                candidates[count++]=j;
        }
        std::sort(candidates.begin(),candidates.begin()+count,[&](int a,int b){
            return score[a]==score[b] ? a<b : score[a]>score[b];
        });
        return count;
    }
    void submit(moe::ExpertCache& cache, size_t layer, const Route& ids,
                const Route& sorted, unsigned hits, const float* x, const int* directory,
                moe::ExpertCache::PrefetchSink* sink = nullptr) {
        if (dump.is_open()) {
            std::array<unsigned char,40> row{};
            for (int i=0;i<8;++i) row[i]=static_cast<unsigned char>(ids[i]);
            for (int i=0;i<256;++i) if (directory[i]>=0)
                row[8+i/8]|=static_cast<unsigned char>(1u<<(i%8));
            dump.write(reinterpret_cast<const char*>(row.data()),row.size());
            if (width) dump.write(reinterpret_cast<const char*>(x),width);
        }
        if (!oracle.empty() && (cursor>=oracle.size() || cursor%40!=layer ||
            !std::equal(ids.begin(),ids.end(),oracle[cursor].begin())))
            throw std::runtime_error("Oracle replay diverged at row "+std::to_string(cursor));
        Route chosen;
        chosen.fill(-1);
        if (mode=="recency") for (int id:ids) history[layer*256+id]=static_cast<float>(cursor+1);
        if (!dump.is_open() && mode!="baseline" && layer+h<40) {
            std::array<int,256> candidates;
            size_t n;
            {
                QSA_RANGE("wave15.predict");
                n=predict(layer+h,ids,x,candidates);
            }
            {
                QSA_RANGE("wave15.speculate");
                chosen=cache.prefetch(layer,layer+h,{candidates.data(),n},budget,partition,dry,sink);
            }
        }
        if (log.is_open()) {
            const auto stats=cache.stats();
            log << layer << ',' << hits << ',' << stats.last_prefetch_mask << ',' << stats.last_late_mask;
            for (int id:sorted) log << ',' << id;
            for (int id:chosen) log << ',' << id;
            log << '\n';
        }
        ++cursor;
    }
};
}

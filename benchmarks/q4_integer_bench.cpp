// MSVC /O2 /std:c++20 /EHsc /I src/core src/core/q4_integer.cpp benchmarks/q4_integer_bench.cpp
#include "q4_integer.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using blackwell::qwen4::cpu::IntegerTeam;
namespace {
constexpr size_t raw=1769496;
struct Group {
    std::array<float,2048> input;
    std::array<std::array<uint8_t,raw>,8> weights;
};
static_assert(sizeof(Group)==8192+8*raw);
}

int main(int argc,char** argv) try {
    if (argc!=7 && argc!=8) throw std::invalid_argument(
        "integer.exe data.bin auto|avx2|avx512|vnni|packed workers affinity spin iterations [output.bin]");
    std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
    const auto bytes=static_cast<std::streamoff>(file.tellg());
    if (bytes<=0 || size_t(bytes)%sizeof(Group)) throw std::runtime_error("Invalid group file");
    std::vector<Group> groups(size_t(bytes)/sizeof(Group));
    if (!file.seekg(0).read(reinterpret_cast<char*>(groups.data()),bytes))
        throw std::runtime_error("Failed to load groups");
    const std::string mode=argv[2];
    const int workers=std::stoi(argv[3]), affinity=std::stoi(argv[4]), spin=std::stoi(argv[5]);
    const int reps=std::stoi(argv[6]);
    if (reps<0 || workers<0 || workers>64 || (affinity&~1) || (spin&~1))
        throw std::invalid_argument("Invalid benchmark options");
    IntegerTeam team(size_t(workers),affinity!=0,spin!=0,mode.c_str());
    double pack_us=0;
    if (mode=="packed") {
        auto start=std::chrono::steady_clock::now();
        for (auto& g: groups)
            for (auto& record: g.weights) team.prepack(record.data());
        pack_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()
                /double(groups.size()*8);
    }
    std::array<float,8*2048> output;
    auto run=[&](size_t index,size_t n) {
        const auto& g=groups[index];
        const uint8_t* src[8]{};
        for (size_t i=0; i<n; ++i) src[i]=g.weights[i].data();
        team.dispatch({src,n},g.input.data(),output.data(),int(index%40));
        team.wait();
        return team.timing();
    };
    std::puts("mode,workers,affinity,spin,sets,pack_us,n,iteration,dispatch_us,execute_us,completion_us,total_us,quant_us");
    for (size_t sets: {size_t(1),groups.size()}) {
        for (size_t n=1; n<=8; ++n) {
            std::vector<IntegerTeam::Timing> timings;
            timings.reserve(reps);
            for (int i=0; i<8; ++i) run((sets+size_t(i)%sets+sets-8%sets)%sets,n);
            for (int i=0; i<reps; ++i) timings.push_back(run(size_t(i)%sets,n));
            int i=0;
            for (const auto& t: timings) {
                std::printf("%s,%d,%d,%d,%zu,%.4f,%zu,%d,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                    mode.c_str(),workers,affinity,spin,sets,pack_us,n,i++,t.dispatch_us,t.execute_us,
                    t.completion_us,t.total_us,t.quant_us);
            }
        }
        if (groups.size()==1) break;
    }
    if (argc==8) {
        std::ofstream out(argv[7],std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        for (size_t i=0; i<groups.size(); ++i) {
            run(i,8);
            out.write(reinterpret_cast<const char*>(output.data()),sizeof(output));
        }
        out.close();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}

// Offline comparison only. Single 8-expert decision with 4 idle workers.
#include <bit>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <cstdint>

int score(int cold,int cpu,int free) {
    constexpr int med[]{0,227,237,254,254,434,446,447,452};
    constexpr int tail[]{0,334,352,492,492,599,621,673,700};
    int misses=cold-cpu, loaded=std::min(free,misses), evict=misses-loaded;
    auto join=[=](int wave,int hit,int upload,int swap,int terminal,int status,int d2h,int h2d){
        int host=(8-cold)*hit+loaded*upload+evict*swap+(misses?terminal:0);
        return (cpu?d2h:0)+std::max(host+(cpu<8?status:0),cpu?std::max(host,wave)+h2d:0);
    };
    return 3*join(med[cpu],57,186,316,149,136,31,25)+join(tail[cpu],81,230,413,214,252,44,30);
}

template<int mode>
int choose_jobs(unsigned mask,int free) {
    int cold=std::popcount(mask),best=999999,choice=0;
    for(unsigned i=0;i<=(mode==0?255u:unsigned(cold));++i) {
        if(mode==0 && (i&~mask)) continue;
        int n=mode==0?std::popcount(i):int(i);
        int cost=score(cold,n,free);
        if(cost<best) best=cost,choice=n;
        else if(mode==2) break;
    }
    return choice;
}
template<int mode>
void bench(){
    using namespace std::chrono;
    uint32_t r=5, sum=0;
    auto start=steady_clock::now();
    for(int i=0;i<300000;++i) {
        r=r*1664525u+1013904223u;
        sum+=choose_jobs<mode>(r>>24,(r>>20)%9);
    }
    std::cout << mode << " " << duration<double,std::nano>(steady_clock::now()-start).count()/300000 << " ns checksum " << sum << "\n";
}
int main() {
    int diff=0;
    for (unsigned m=0;m<256;++m) for(int f=0;f<=8;++f) {
        if(choose_jobs<0>(m,f)!=choose_jobs<1>(m,f)) return 1;
        diff += choose_jobs<2>(m,f)!=choose_jobs<1>(m,f);
    }
    std::cout << diff << " greedy disagreements\n";
    bench<0>(); bench<1>(); bench<2>();
}

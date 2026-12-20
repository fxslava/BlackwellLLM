// Bounded static CRT profiler. No symbol resolution or logging while the CLI
// is running. Use only in a dedicated Release /MT build.
#include "core/q4_alloc_probe.h"
#define NOMINMAX
#include <windows.h>
#include <dbghelp.h>
#include <intrin.h>
#include <malloc.h>
#include <new.h>
#include <cstdio>
#include <new>

extern "C" __declspec(restrict) void* __cdecl _malloc_base(size_t);
extern "C" __declspec(restrict) void* __cdecl _calloc_base(size_t, size_t);
extern "C" __declspec(restrict) void* __cdecl _realloc_base(void*,size_t);
extern "C" void __cdecl _free_base(void*);

namespace {
using U=unsigned long long;
struct Entry {
    std::atomic<U> key, count, bytes, ticks;
};
constexpr size_t capacity=1<<18;
Entry records[capacity]{};
constinit std::atomic<U> lost{};
constinit std::atomic<bool> enabled{};
static uintptr_t image;
U now() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}
void record(void* site, unsigned kind, size_t size, U start) {
    if (!start) return;
    const auto ticks=now()-start;
    const U region=blackwell::alloc_probe::scope.load();
    const auto pc=static_cast<unsigned>(uintptr_t(site)-image);
    const U key=(region<<36)|(U(kind+1)<<32)|pc;
    const U index=(key*11400714819323198485ull)>>(64-18);
    for(size_t i=0;i<capacity;++i) {
        auto& e=records[(index+i)%capacity];
        U empty=0;
        if(e.key.compare_exchange_strong(empty,key) || empty==key) {
            ++e.count;
            e.bytes+=size;
            e.ticks+=ticks;
            return;
        }
    }
    ++lost;
}
U begin() {return enabled.load() ? now() : 0;}
}

extern "C" __declspec(restrict) void* __cdecl malloc(size_t n) {
    auto t=begin();
    auto p=_malloc_base(n);
    record(_ReturnAddress(),0,n,t);
    return p;
}
extern "C" __declspec(restrict) void* __cdecl calloc(size_t n,size_t width) {
    auto t=begin();
    auto p=_calloc_base(n,width);
    record(_ReturnAddress(),1,n*width,t);
    return p;
}
extern "C" __declspec(restrict) void* __cdecl realloc(void* old,size_t n) {
    auto t=begin();
    auto p=_realloc_base(old,n);
    record(_ReturnAddress(),2,n,t);
    return p;
}
extern "C" void __cdecl free(void* p) {
    auto t=begin();
    _free_base(p);
    record(_ReturnAddress(),3,0,t);
}
void* operator new(size_t n) {
    auto t=begin();
    for (;;) {
        if(auto p=_malloc_base(n)) {
            record(_ReturnAddress(),4,n,t);
            return p;
        }
        if (!_callnewh(n)) throw std::bad_alloc();
    }
}
void operator delete(void* p) noexcept {
    auto t=begin();
    _free_base(p);
    record(_ReturnAddress(),5,0,t);
}
void operator delete(void* p, size_t n) noexcept {
    auto t=begin();
    _free_base(p);
    record(_ReturnAddress(),6,n,t);
}

namespace blackwell::alloc_probe {
Dump::Dump() {
    image=uintptr_t(GetModuleHandle(nullptr));
    enabled=true;
}
Dump::~Dump() {
    enabled=false;
    const auto path=std::getenv("BW_ALLOC_CSV");
    if (!path) return;
    FILE* file=std::fopen(path,"wx");
    if (!file) return;
    const auto proc=GetCurrentProcess();
    SymSetOptions(SYMOPT_LOAD_LINES|SYMOPT_UNDNAME);
    SymInitialize(proc,nullptr,TRUE);
    LARGE_INTEGER freq;
    QueryPerformanceFrequency(&freq);
    std::fprintf(file,"lost=%llu\nscope,kind,rva,calls,bytes,us,file,line,function\n",lost.load());
    const char* names[]={"malloc","calloc","realloc","free","new","delete","sized_delete"};
    for(auto& e:records) {
        const auto key=e.key.load();
        if (!key) continue;
        const auto rva=unsigned(key);
        const auto addr=image+rva-1;
        alignas(SYMBOL_INFO) char buf[sizeof(SYMBOL_INFO)+2048]{};
        auto sym=reinterpret_cast<SYMBOL_INFO*>(buf);
        sym->SizeOfStruct=sizeof(SYMBOL_INFO);
        sym->MaxNameLen=2048;
        DWORD displacement;
        IMAGEHLP_LINE64 line{sizeof(IMAGEHLP_LINE64)};
        SymGetLineFromAddr64(proc,addr,&displacement,&line);
        SymFromAddr(proc,addr,nullptr,sym);
        const char* source=line.FileName ? std::strrchr(line.FileName,'\\') : nullptr;
        std::fprintf(file,"%llu,%s,%x,%llu,%llu,%.3f,%s,%lu,\"%s\"\n",key>>36,
          names[((key>>32)&15)-1],rva,e.count.load(),e.bytes.load(),
          e.ticks.load()*1e6/freq.QuadPart,source ? source+1 : "unknown",line.LineNumber,sym->Name);
    }
    std::fclose(file);
    SymCleanup(proc);
}
}

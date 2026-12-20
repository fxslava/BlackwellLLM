#pragma once
#ifdef BLACKWELL_Q4_ALLOC_PROFILE
#include <atomic>
namespace blackwell::alloc_probe {
// One CLI request. Attribute asynchronous worker allocations by owner interval.
inline std::atomic<unsigned> scope{0};
inline unsigned chunk=0;
struct Mark {
    unsigned prior;
    explicit Mark(unsigned code): prior(scope.exchange(code)) {}
    ~Mark() {scope.store(prior);}
};
struct Dump {
    Dump();
    ~Dump();
};
}
#define ALLOC_MARK(code) blackwell::alloc_probe::Mark alloc_mark(code)
#else
#define ALLOC_MARK(code) ((void)0)
#endif

#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace blackwell::qwen4 {

// One session owner. Driver slack and fixed tensors never become pool credit.
// A resize is synchronous at a drained tile boundary. Old reservations remain
// live until the releasing pool joins its consumers and returns successfully.
class ResidencyBudget {
public:
    static constexpr size_t page = 32768, group = 128, slab = 16;
    struct Pressure {
        uint64_t faults, kv_ns, expert_misses, expert_ns;
    };
    const size_t limit, fixed, stride, max_experts, min_pages, max_pages;
    size_t experts, pages, changes = 0, failures = 0;
    size_t last = 0;
    ResidencyBudget(size_t gpu, size_t planned, size_t host, size_t host_limit,
                    size_t pin, size_t pin_limit, size_t record, size_t slots,
                    size_t initial, size_t logical)
        : limit(gpu), fixed(planned-slots*record-initial*page), stride(record),
          max_experts(slots), min_pages(initial), max_pages(logical), experts(slots), pages(initial) {
        if (!slots || !record || planned>gpu || host>host_limit || pin>pin_limit ||
            slots>planned/record || initial>(planned-slots*record)/page || initial>logical)
            throw std::length_error("Q4 residency plan exceeds GPU, host or staging budget");
    }
    size_t used() const { return fixed+experts*stride+pages*page; }

    template<class ExpertResize, class PageResize>
    void adjust(size_t position, size_t upcoming, Pressure p, ExpertResize resize_experts, PageResize resize_pages) {
        if (!min_pages) return;
        const bool resetting = !position;
        if (!resetting && position < last+64) return;
        last=position;
        const auto demand = resetting ? min_pages :
            (std::min)(max_pages, ((position+upcoming+15)/16)*10);
        auto target = min_pages + (demand>min_pages ? (demand-min_pages+group-1)/group*group : 0);
        target=(std::min)(target,min_pages+(max_pages-min_pages)/group*group);
        // Observed exposed wait per transferred byte is a pressure proxy.
        // Leave an asymmetric dead band and change at most one expert slab
        // per epoch. Always spend unassigned credit before evicting experts.
        const double kv = double(p.kv_ns)/(double(p.faults)*page+1.);
        const double ex = double(p.expert_ns)/(double(p.expert_misses)*stride+1.);
        auto e=experts;
        if (resetting) e=max_experts;
        else if (target>pages && (target-pages)>(limit-used())/page && p.faults &&
                 kv>ex*1.25 && experts>slab)
            e=(experts-1)/slab*slab;
        else if (experts<max_experts && p.expert_misses && ex>kv*1.5 && p.faults)
            e=(std::min)(max_experts,experts+slab);
        const auto fit=(limit-fixed-e*stride)/page;
        const auto k=(std::min)(target,min_pages+(fit-min_pages)/group*group);
        auto change = [&](auto fn,size_t& n,size_t next) {
            if (n==next) return;
            try { fn(next); } catch (...) { ++failures; throw; }
            n=next;
            ++changes;
        };
        if (k<pages) change(resize_pages,pages,k);
        change(resize_experts,experts,e);
        change(resize_pages,pages,k);
    }
};
}

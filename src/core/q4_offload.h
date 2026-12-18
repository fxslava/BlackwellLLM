#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "kernels/moe_router.cuh"
#include "moe_storage.h"
#include <algorithm>
#include <array>
#include <istream>
#include <stdexcept>
#include <bitset>
#include <cmath>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace blackwell::qwen4 {

// Local aligned record layout. Each projection group is down, gate, up.
// Scalars are (activation scale, weight_scale_2) pairs. The former must
// never be folded into weight reconstruction. Offsets in the file need
// only satisfy the scalar dtype, not the device record alignment.
struct Nvfp4Record {
    static constexpr size_t packed = 3 * 524288;
    static constexpr size_t scales = 3 * 65536;
    static constexpr size_t scalars = 6 * sizeof(float);
    static constexpr size_t raw = packed + scales + scalars;
    static constexpr size_t stride = (raw + 15) & ~size_t(15);
    static_assert(raw == 1769496 && stride == raw + 8);

    // One entry per projection, in down/gate/up order. The pinned index
    // puts every projection's four fields in one file, but an expert can
    // span shards (layer 33, expert 48). Share one stream per physical file.
    struct Projection {
        std::istream* file;
        uint64_t weight, block, input, global;
    };
    using Source = std::array<Projection, 3>;

    static void read(const Source& src, std::span<uint8_t> dst) {
        if (dst.size() != raw) throw std::invalid_argument("Invalid NVFP4 record size");
        struct Field { std::istream* file; uint64_t offset; size_t bytes; };
        std::array<Field, 12> fields{};
        for (size_t p = 0; p < src.size(); ++p) {
            const auto& t = src[p];
            fields[p] = {t.file, t.weight, packed / 3};
            fields[3+p] = {t.file, t.block, scales / 3};
            fields[6+2*p] = {t.file, t.input, sizeof(float)};
            fields[7+2*p] = {t.file, t.global, sizeof(float)};
        }
        // Verify all twelve extents before the first destination write.
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto& f = fields[i];
            if (!f.file || (i >= 6 && f.offset % alignof(float)))
                throw std::invalid_argument("Invalid NVFP4 stream or scalar alignment");
            const std::streamoff end = f.file->seekg(0, std::ios::end).tellg();
            if (end < 0 || f.offset > uint64_t(end) || f.bytes > uint64_t(end) - f.offset)
                throw std::runtime_error("Truncated NVFP4 record");
            for (size_t j = 0; j < i; ++j) {
                const auto& prev = fields[j];
                if (f.file == prev.file && f.offset < prev.offset + prev.bytes &&
                    prev.offset < f.offset + f.bytes)
                    throw std::runtime_error("Overlapping NVFP4 fields");
            }
        }
        for (const auto& f : fields) {
            if (!f.file->seekg(static_cast<std::streamoff>(f.offset)).read(
                    reinterpret_cast<char*>(dst.data()), f.bytes))
                throw std::runtime_error("Short NVFP4 read");
            dst = dst.subspan(f.bytes);
        }
    }
};

// Q4 validates the entire route before dispatch. ExpertCache owns all
// residency, staging, last-use ordering, reset and cancellation state.
class ExclusiveExperts {
public:
    using Payload = std::vector<uint8_t>;
    using Bank = std::vector<Payload>;

    ExclusiveExperts(const moe::ExpertCache::Preload& source, size_t slots)
        : experts_(checked_count(source.experts_per_layer)), cache_(source, slots) {}

    ExclusiveExperts(Bank&& bank, size_t experts, size_t slots)
        : ExclusiveExperts(from_memory(bank, experts), slots) {}

    size_t pinned_bytes() const { return cache_.pinned_bytes(); }
    size_t device_bytes() const { return cache_.device_bytes(); }
    bool on_device(size_t layer, int expert) const { return cache_.on_device(layer, expert); }
    moe::CacheStats stats() const { return cache_.stats(); }
    [[nodiscard]] const uint8_t* acquire(size_t layer, int expert) {
        return cache_.acquire_record(layer, expert);
    }
    void release() { cache_.release(); }
    void cancel() { cache_.clear(); }

    // One downloaded launch_router_topk row. Validate all ranks before handing
    // out the first lease. The callback may enqueue default-stream work only.
    template<class Consume>
    void dispatch(size_t layer, std::span<const int> ids, std::span<const float> scores,
                  Consume&& consume) {
        if (ids.empty() || ids.size() > experts_ || ids.size() != scores.size())
            throw std::invalid_argument("Invalid routing shape");
        std::bitset<moe::kMaxRouterExperts> seen;
        float sum = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || size_t(ids[i]) >= experts_)
                throw std::invalid_argument("Invalid expert ID");
            if (seen.test(ids[i]) || !std::isfinite(scores[i]) || scores[i] < 0 || scores[i] > 1)
                throw std::invalid_argument("Invalid routing rank");
            seen.set(ids[i]);
            sum += scores[i];
        }
        if (std::abs(sum - 1.0f) > 1e-4f)
            throw std::invalid_argument("Unnormalized routing scores");
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto* data = acquire(layer, ids[i]);
            try {
                consume(ids[i], scores[i], data);
            } catch (...) {
                cancel();
                throw;
            }
            release();
        }
    }

private:
    static size_t checked_count(size_t count) {
        if (!count || count > moe::kMaxRouterExperts)
            throw std::invalid_argument("Invalid router expert count");
        return count;
    }

    static moe::ExpertCache::Preload from_memory(Bank& bank, size_t experts) {
        const size_t bytes = bank.empty() ? 0 : bank.front().size();
        for (const auto& data : bank)
            if (data.size() != bytes) throw std::invalid_argument("Unequal expert records");
        return {bank.size(), experts, bytes, 64ull << 30,
                [&bank](size_t key, std::span<uint8_t> dst) {
                    std::memcpy(dst.data(), bank[key].data(), dst.size());
                    Payload{}.swap(bank[key]);
                }};
    }

    size_t experts_;
    moe::ExpertCache cache_;
};

} // namespace blackwell::qwen4
#endif

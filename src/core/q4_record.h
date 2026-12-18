#pragma once
#ifdef BLACKWELL_Q4_DRAFTS

#include "moe_storage.h"
#include <array>
#include <istream>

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
    static constexpr size_t stride = moe::ExpertCache::aligned_stride(raw);
    static_assert(raw == 1769496 && stride == raw + 8);

    // One entry per projection, in down/gate/up order. The pinned index
    // puts every projection's four fields in one file, but an expert can
    // span shards (layer 33, expert 48). Share one stream per physical file.
    struct Projection {
        std::istream* file;
        uint64_t weight, block, input, global;
    };
    using Source = std::array<Projection, 3>;

    static constexpr size_t weight_offset(size_t p) { return p * (packed / 3); }
    static constexpr size_t block_offset(size_t p) { return packed + p * (scales / 3); }
    static constexpr size_t pair_offset(size_t p) { return packed + scales + 2*p*sizeof(float); }

    static void read(const Source& src, std::span<uint8_t> dst) {
        if (dst.size() != raw) throw std::invalid_argument("Invalid NVFP4 record size");
        struct Field { std::istream* file; uint64_t offset; size_t bytes, target; };
        std::array<Field, 12> fields{};
        for (size_t p = 0; p < src.size(); ++p) {
            const auto& t = src[p];
            fields[p] = {t.file, t.weight, packed / 3, weight_offset(p)};
            fields[3+p] = {t.file, t.block, scales / 3, block_offset(p)};
            fields[6+2*p] = {t.file, t.input, sizeof(float), pair_offset(p)};
            fields[7+2*p] = {t.file, t.global, sizeof(float), pair_offset(p)+sizeof(float)};
        }
        // Verify all twelve extents before the first destination write.
        std::istream* current = nullptr;
        std::streamoff end = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto& f = fields[i];
            if (!f.file || (i >= 6 && f.offset % alignof(float)))
                throw std::invalid_argument("Invalid NVFP4 stream or scalar alignment");
            if (current != f.file) {
                current = f.file;
                end = current->seekg(0, std::ios::end).tellg();
            }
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
                    reinterpret_cast<char*>(dst.data()+f.target), f.bytes))
                throw std::runtime_error("Short NVFP4 read");
        }
    }
};

} // namespace blackwell::qwen4
#endif

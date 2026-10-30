#pragma once
// TurboQuant compressed-KV codec -- the format definition.
//
// Format: docs/TURBOQUANT_KV.md. One *projected* coordinate is stored as one
// code of `bits` width: the top bit is the sign, the remaining `bits - 1` index
// a table of Lloyd-Max reconstruction levels of the half-normal |N(0,1)|.
// Codes pack LSB-first, so code i of a row lives at bit (i * bits) of word
// (i / codes_per_word) -- the even coordinate in the LOW nibble at 4 bits.
//
//   bits = 4 : 1 sign + 3 magnitude -> 8 levels, distortion 0.009501 (20.22 dB)
//   bits = 2 : 1 sign + 1 magnitude -> 2 levels, distortion 0.117482 ( 9.30 dB)
//
// The pipeline per token per KV head is FWHT -> Lloyd-Max -> RTN:
//   1. rotate the head's vector by P = diag(s) H_D / sqrt(D) (turboquant_project)
//      -- pure incoherence processing: P P^T = I exactly, so NOTHING is
//      approximated here; the rotation only makes each coordinate near-Gaussian,
//      which is the density the codebook below was designed for;
//   2. divide by the row's RMS (the codebook assumes a unit second moment);
//   3. round to nearest level (RTN against `boundaries`).
//
// WHY THE TWO GAINS DIFFER BETWEEN K AND V. Lloyd-Max optimality forces
// E[(X - Q(X)) Q(X)] = 0, hence E[X Q(X)] = E[Q(X)^2] = 1 - distortion: decoded
// keys shrink every attention logit by (1 - D). Softmax is NOT invariant to a
// multiplicative factor on its logits -- a uniform shrink flattens the
// distribution -- so the K plane is decoded with `key_gain` = 1/(1 - D), which
// restores E[<q, k_hat>] = <q, k>. Values enter a convex average where squared
// error is what matters, so the MSE-optimal table is used as designed, gain 1.
// The K gain is folded into the softmax scale by the attention launcher, never
// into the stored scale (which stays an honest RMS).
//
// Tables are GENERATED -- do not hand-edit:
//     python scripts/turboquant_design_codebook.py           # report + this block
//     python scripts/turboquant_design_codebook.py --check   # verify this header
// The 4-bit table reproduces the external reference's centroids_3bit.json
// (distortion 0.009501008) and the 2-bit table is Max's 1960 four-level
// symmetric Gaussian quantizer; test_turboquant_codec.cpp pins both.

#include <cstdint>

// Helpers that BOTH the host plumbing (buffer sizing, the CPU reference) and the
// kernels evaluate. nvcc needs the explicit annotation; MSVC must not see it.
#ifdef __CUDACC__
#  define TQ_HOST_DEVICE __host__ __device__
#else
#  define TQ_HOST_DEVICE
#endif

namespace blackwell {
namespace tq {

// ---------------------------------------------------------------------------
// Generated Lloyd-Max tables (scripts/turboquant_design_codebook.py)
// ---------------------------------------------------------------------------

// 2-bit: 1 sign + 1 magnitude bits, 2 half-normal levels, distortion 0.117481848 (9.3003 dB).
inline constexpr float kTqLut2[4] = {
    +0.452780035f, +1.510417608f, -0.452780035f, -1.510417608f,
};
inline constexpr float kTqBoundaries2[1] = { 0.981598822f };
inline constexpr float kTqDistortion2 = 0.117481848f;
inline constexpr float kTqKeyGain2    = 1.133121169f;

// 4-bit: 1 sign + 3 magnitude bits, 8 half-normal levels, distortion 0.009501008 (20.2223 dB).
inline constexpr float kTqLut4[16] = {
    +0.128395030f, +0.388048299f, +0.656759119f, +0.942340456f,
    +1.256231197f, +1.618046386f, +2.069017227f, +2.732589571f,
    -0.128395030f, -0.388048299f, -0.656759119f, -0.942340456f,
    -1.256231197f, -1.618046386f, -2.069017227f, -2.732589571f,
};
inline constexpr float kTqBoundaries4[7] = {
    0.258221665f, 0.522403709f, 0.799549788f, 1.099285827f,
    1.437138792f, 1.843531806f, 2.400803399f,
};
inline constexpr float kTqDistortion4 = 0.009501008f;
inline constexpr float kTqKeyGain4    = 1.009592143f;

// Widths the packed store supports. Both are byte-aligned (4 codes/byte at 2
// bits, 2 codes/byte at 4 bits), which is what lets every kernel read whole
// uint32 words with a constant shift ladder. A 3-bit field would straddle byte
// boundaries; it is left out deliberately, not forgotten.
enum class CodecMode : int32_t {
    Lloyd2 = 2,   // 2 bits per coordinate -- the V plane's shipping default
    Lloyd4 = 4,   // 4 bits per coordinate -- the K plane's shipping default
};

inline constexpr int32_t kMaxCodeBits      = 4;
inline constexpr int32_t kMaxLevels        = 1 << kMaxCodeBits;     // LUT entries
inline constexpr int32_t kMaxCodesPerWord  = 32 / 2;                // at 2 bits

// Everything a kernel needs to encode or decode, as a POD with NO CUDA types:
// core .cpp translation units (MSVC) include this header to size buffers, and
// every kernel takes one BY VALUE as a launch parameter, which puts the LUT in
// constant parameter space -- exactly the right bank for an index that is
// uniform across a warp's lanes. Never build one on the device.
struct CodecDesc {
    int32_t  bits;             // 2 or 4
    int32_t  mag_bits;         // bits - 1
    int32_t  mag_levels;       // 1 << mag_bits (entries of `boundaries` + 1)
    int32_t  codes_per_word;   // 32 / bits
    uint32_t code_mask;        // (1u << bits) - 1
    float    distortion;       // E[(X - Q(X))^2] at unit variance
    float    key_gain;         // 1 / (1 - distortion); see the header comment
    float    lut[kMaxLevels];        // signed alphabet, indexed BY THE STORED CODE
    float    boundaries[kMaxLevels]; // mag_levels - 1 entries used, ascending
};

// Host-side factory. Device code never calls this: it reads the descriptor the
// launcher passed by value.
inline constexpr CodecDesc codec_of(CodecMode mode) {
    CodecDesc d{};
    d.bits           = static_cast<int32_t>(mode);
    d.mag_bits       = d.bits - 1;
    d.mag_levels     = 1 << d.mag_bits;
    d.codes_per_word = 32 / d.bits;
    d.code_mask      = (1u << d.bits) - 1u;
    if (mode == CodecMode::Lloyd2) {
        d.distortion = kTqDistortion2;
        d.key_gain   = kTqKeyGain2;
        for (int i = 0; i < 4; ++i) d.lut[i] = kTqLut2[i];
        d.boundaries[0] = kTqBoundaries2[0];
    } else {
        d.distortion = kTqDistortion4;
        d.key_gain   = kTqKeyGain4;
        for (int i = 0; i < 16; ++i) d.lut[i] = kTqLut4[i];
        for (int i = 0; i < 7; ++i)  d.boundaries[i] = kTqBoundaries4[i];
    }
    return d;
}

// ---------------------------------------------------------------------------
// Storage geometry. `dim` is the PROJECTED dimension R (== head_dim; the
// expansion m > 1 of the external reference is not implemented -- see
// docs/TURBOQUANT_KV.md §3).
// ---------------------------------------------------------------------------

// Bytes one token's codes occupy for one KV head. dim * bits is a multiple of 8
// for every supported (dim, bits) pair, so this is exact.
TQ_HOST_DEVICE inline constexpr size_t code_bytes_per_row(int dim, CodecMode mode) {
    return static_cast<size_t>(dim) * static_cast<size_t>(mode) / 8u;
}

// uint32 words per row -- the unit every kernel actually loads.
TQ_HOST_DEVICE inline constexpr size_t code_words_per_row(int dim, CodecMode mode) {
    return static_cast<size_t>(dim) * static_cast<size_t>(mode) / 32u;
}

// Words of the sign bitmask for one projected dimension (one bit per coordinate).
TQ_HOST_DEVICE inline constexpr size_t sign_mask_words(int dim) {
    return (static_cast<size_t>(dim) + 31u) / 32u;
}

// Bits spent per element of the ORIGINAL K/V vector: the codes plus the single
// fp32 per-row scale amortised over the row. 4.125 at (256, Lloyd4) and 2.125 at
// (256, Lloyd2) -- 7.76x and 15.06x against the fp32 cache this replaces.
TQ_HOST_DEVICE inline constexpr float bits_per_element(int dim, CodecMode mode) {
    return (static_cast<float>(static_cast<int32_t>(mode)) * dim + 32.0f) / dim;
}

// ---------------------------------------------------------------------------
// Exact-window addressing. The first `sink` tokens and the most recent `recent`
// tokens are kept UNQUANTIZED (in the projected basis), because a pure low-bit
// cache collapses on retrieval tasks even at 4 bits -- the measured finding
// recorded in docs/TURBOQUANT_KV.md §5. The window store is
// [kv_heads][sink + recent][dim] fp32: slot t for a sink token, and a
// `recent`-slot ring addressed by t % recent above that.
//
// Returns -1 when token `t` is NOT in the window, i.e. when it must be read
// from the code plane. `pos` is the newest token of the sequence. A token below
// the sink never enters the ring, so the two regions never fight over a slot.
// ---------------------------------------------------------------------------
TQ_HOST_DEVICE inline int window_slot(int t, int pos, int sink, int recent) {
    if (t < sink) return t;
    if (recent > 0 && t > pos - recent) return sink + (t % recent);
    return -1;
}

// ---------------------------------------------------------------------------
// The sign vector IS part of the cache format. A code plane written under one
// sign vector is noise under another, so the seed is pinned by the runtime plan
// and must enter any cache-identity hash (docs/TURBOQUANT_KV.md §6). SplitMix64
// rather than <random>: one self-contained, platform-stable integer recurrence,
// so the same seed yields the same plane on every machine and in every build.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kDefaultSignSeed = 0x5EEDu;

inline void fill_sign_bits(uint32_t* out, int dim, uint32_t seed = kDefaultSignSeed) {
    uint64_t state = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(seed);
    const size_t words = sign_mask_words(dim);
    for (size_t w = 0; w < words; ++w) {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        // A set bit means "negate this coordinate" (see tq_sign_of below).
        out[w] = static_cast<uint32_t>(z) ^ static_cast<uint32_t>(z >> 32);
    }
}

#ifdef __CUDACC__
// ---------------------------------------------------------------------------
// Device helpers. All take the descriptor by const reference so it stays in
// parameter space; none of them touches global memory.
// ---------------------------------------------------------------------------

// +1.0 / -1.0 for coordinate `i` of the sign vector.
__device__ __forceinline__ float tq_sign_of(const uint32_t* __restrict__ sign_bits, int i) {
    return ((sign_bits[i >> 5] >> (i & 31)) & 1u) ? -1.0f : 1.0f;
}

// RTN: round |u| to the nearest Lloyd-Max level and pack the sign on top.
// A linear scan over at most 7 thresholds -- fully unrolled, no divergence
// (every lane walks the same `mag_levels - 1` comparisons), and cheaper than a
// binary search at this table size.
__device__ __forceinline__ uint32_t tq_encode(float u, const CodecDesc& c) {
    const float a = fabsf(u);
    uint32_t mag = 0;
    for (int i = 0; i < c.mag_levels - 1; ++i)
        mag += (a > c.boundaries[i]) ? 1u : 0u;
    return mag | ((u < 0.0f) ? (1u << c.mag_bits) : 0u);
}

// Code -> signed reconstruction level (the per-row scale is applied by the caller;
// folding it in once per row is what keeps this a single LUT read).
__device__ __forceinline__ float tq_decode(uint32_t code, const CodecDesc& c) {
    return c.lut[code];
}

// Code `i` out of a packed word.
__device__ __forceinline__ uint32_t tq_code_in_word(uint32_t word, int i, const CodecDesc& c) {
    return (word >> (i * c.bits)) & c.code_mask;
}

// Build one packed word from `codes_per_word` consecutive codes.
__device__ __forceinline__ uint32_t tq_pack_word(const uint8_t* __restrict__ codes,
                                                 const CodecDesc& c) {
    uint32_t w = 0;
    for (int i = 0; i < c.codes_per_word; ++i)
        w |= (static_cast<uint32_t>(codes[i]) & c.code_mask) << (i * c.bits);
    return w;
}
#endif // __CUDACC__

} // namespace tq
} // namespace blackwell

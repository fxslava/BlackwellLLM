#pragma once
// CPU reference for the TurboQuant compressed KV store (docs/TURBOQUANT_KV.md).
//
// Deliberately INDEPENDENT of the kernels wherever independence is worth having:
//
//   * the rotation is a DENSE fp64 matrix multiply by P = diag(s) H_D / sqrt(D),
//     never a butterfly, so it pins the FWHT factorisation rather than assuming
//     it;
//   * the quantizer picks its code by argmin over the signed alphabet, while the
//     kernel walks the precomputed decision thresholds -- so a `boundaries`
//     table inconsistent with `lut` fails the test instead of cancelling out;
//   * the packer here shifts codes one at a time from the logical order.
//
// What it DOES share with the kernels is the codebook itself (the lut values),
// because that table is pinned independently by
// `python scripts/turboquant_design_codebook.py --check`.
//
// Everything accumulates in double. These helpers are for test shapes, not for
// production sizes.
#include <cmath>
#include <cstdint>
#include <vector>

#include "common/cpu_reference.h"   // cpu_bf16_round
#include "kernels/turboquant_codec.cuh"

namespace test_utils {

namespace tq = blackwell::tq;

// --------------------------------------------------------------------------
// Rotation, the dense way
// --------------------------------------------------------------------------

inline bool tq_sign_negative(const std::vector<uint32_t>& signs, int i) {
    return ((signs[static_cast<size_t>(i) >> 5] >> (i & 31)) & 1u) != 0u;
}

// Sylvester Hadamard, entries +/-1, unnormalised: H[i][j] = (-1)^popcount(i & j).
inline std::vector<double> tq_hadamard_dense(int dim) {
    std::vector<double> h(static_cast<size_t>(dim) * dim);
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j) {
            unsigned bits = static_cast<unsigned>(i & j);
            int parity = 0;
            while (bits) { parity ^= static_cast<int>(bits & 1u); bits >>= 1; }
            h[static_cast<size_t>(i) * dim + j] = parity ? -1.0 : 1.0;
        }
    return h;
}

// P = diag(s) H_D / sqrt(D), row-major [dim][dim]. diag(s) scales the ROWS.
inline std::vector<double> tq_projection_dense(int dim, const std::vector<uint32_t>& signs) {
    std::vector<double> p = tq_hadamard_dense(dim);
    const double norm = 1.0 / std::sqrt(static_cast<double>(dim));
    for (int i = 0; i < dim; ++i) {
        const double s = tq_sign_negative(signs, i) ? -1.0 : 1.0;
        for (int j = 0; j < dim; ++j) p[static_cast<size_t>(i) * dim + j] *= s * norm;
    }
    return p;
}

// y = x P  (row vector times the matrix).
inline std::vector<double> tq_project_dense(const double* x, const std::vector<double>& p,
                                            int dim) {
    std::vector<double> y(static_cast<size_t>(dim), 0.0);
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            y[j] += x[i] * p[static_cast<size_t>(i) * dim + j];
    return y;
}

// x = y P^T.
inline std::vector<double> tq_unproject_dense(const double* y, const std::vector<double>& p,
                                              int dim) {
    std::vector<double> x(static_cast<size_t>(dim), 0.0);
    for (int i = 0; i < dim; ++i)
        for (int j = 0; j < dim; ++j)
            x[i] += y[j] * p[static_cast<size_t>(i) * dim + j];
    return x;
}

// --------------------------------------------------------------------------
// Codec, by nearest-centroid search
// --------------------------------------------------------------------------

struct TqEncoded {
    std::vector<uint8_t> codes;   // one logical code per coordinate
    float scale = 0.0f;           // the row's RMS, stored verbatim in fp32
};

// The kernel computes the RMS in fp32 with a shuffle-tree summation order; this
// accumulates in double. The two agree to ~1e-7 relative, which only matters for
// a coordinate sitting within that distance of a decision threshold --
// tq_min_boundary_margin() lets a test assert that its inputs are not.
inline TqEncoded tq_encode_ref(const std::vector<double>& y, tq::CodecMode mode) {
    const tq::CodecDesc c = tq::codec_of(mode);
    const int levels = 1 << c.bits;

    double sumsq = 0.0;
    for (double v : y) sumsq += v * v;
    TqEncoded out;
    out.scale = static_cast<float>(
        std::fmax(std::sqrt(sumsq / static_cast<double>(y.size())), 1e-8));

    out.codes.resize(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        const double u = y[i] / static_cast<double>(out.scale);
        int best = 0;
        double best_err = 1e300;
        for (int code = 0; code < levels; ++code) {
            const double err = std::fabs(u - static_cast<double>(c.lut[code]));
            if (err < best_err) { best_err = err; best = code; }
        }
        out.codes[i] = static_cast<uint8_t>(best);
    }
    return out;
}

// Smallest distance, in units of the normalised coordinate, from any coordinate
// of `y` to a decision threshold of `mode`. A test that wants bit-exact codes
// from two differently-rounded encoders should require this to exceed the fp32
// noise floor.
inline double tq_min_boundary_margin(const std::vector<double>& y, float scale,
                                     tq::CodecMode mode) {
    const tq::CodecDesc c = tq::codec_of(mode);
    double margin = 1e300;
    for (double v : y) {
        const double a = std::fabs(v / static_cast<double>(scale));
        for (int i = 0; i < c.mag_levels - 1; ++i)
            margin = std::fmin(margin, std::fabs(a - static_cast<double>(c.boundaries[i])));
    }
    return margin;
}

// Per-coordinate distance to the nearest decision threshold, in units of the
// normalised coordinate. A coordinate whose margin is below the fp32 noise floor
// can legitimately be coded differently by two encoders that round differently;
// a test comparing codes exempts exactly those and bounds how many there are.
inline std::vector<double> tq_boundary_margins(const std::vector<double>& y, float scale,
                                               tq::CodecMode mode) {
    const tq::CodecDesc c = tq::codec_of(mode);
    std::vector<double> out(y.size(), 1e300);
    for (size_t j = 0; j < y.size(); ++j) {
        const double a = std::fabs(y[j] / static_cast<double>(scale));
        for (int i = 0; i < c.mag_levels - 1; ++i)
            out[j] = std::fmin(out[j], std::fabs(a - static_cast<double>(c.boundaries[i])));
    }
    return out;
}

// Packed words -> one logical code per coordinate (the inverse of tq_pack_ref).
inline std::vector<uint8_t> tq_unpack_ref(const uint32_t* words, int dim,
                                          tq::CodecMode mode) {
    const int bits = static_cast<int>(mode);
    const int per_word = 32 / bits;
    const uint32_t mask = (1u << bits) - 1u;
    std::vector<uint8_t> codes(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i)
        codes[static_cast<size_t>(i)] = static_cast<uint8_t>(
            (words[i / per_word] >> ((i % per_word) * bits)) & mask);
    return codes;
}

inline std::vector<double> tq_decode_ref(const std::vector<uint8_t>& codes, float scale,
                                         tq::CodecMode mode) {
    const tq::CodecDesc c = tq::codec_of(mode);
    std::vector<double> y(codes.size());
    for (size_t i = 0; i < codes.size(); ++i)
        y[i] = static_cast<double>(c.lut[codes[i]]) * static_cast<double>(scale);
    return y;
}

// Codes -> packed uint32 words, LSB-first in logical order.
inline std::vector<uint32_t> tq_pack_ref(const std::vector<uint8_t>& codes,
                                         tq::CodecMode mode) {
    const int bits = static_cast<int>(mode);
    const int per_word = 32 / bits;
    std::vector<uint32_t> words(codes.size() / static_cast<size_t>(per_word), 0u);
    for (size_t i = 0; i < codes.size(); ++i) {
        const uint32_t mask = (1u << bits) - 1u;
        words[i / static_cast<size_t>(per_word)] |=
            (static_cast<uint32_t>(codes[i]) & mask)
            << ((i % static_cast<size_t>(per_word)) * static_cast<size_t>(bits));
    }
    return words;
}

// Signal and error power of one round trip, so a caller can POOL many rows: a
// single 256-coordinate row's SNR fluctuates by a couple of dB (the outermost
// decision cell is unbounded, and how many coordinates land in it is binomial),
// while the pooled figure converges on the codebook's design distortion.
struct TqPower { double signal = 0.0, error = 0.0; };

inline TqPower tq_round_trip_power(const std::vector<double>& y, tq::CodecMode mode) {
    const TqEncoded enc = tq_encode_ref(y, mode);
    const std::vector<double> rec = tq_decode_ref(enc.codes, enc.scale, mode);
    TqPower p;
    for (size_t i = 0; i < y.size(); ++i) {
        p.signal += y[i] * y[i];
        const double d = y[i] - rec[i];
        p.error += d * d;
    }
    return p;
}

// Round-trip SNR in dB over the projected row -- the codebook's design figure
// (20.22 dB at 4 bits, 9.30 at 2) is the asymptote this approaches.
inline double tq_round_trip_snr_db(const std::vector<double>& y, tq::CodecMode mode) {
    const TqEncoded enc = tq_encode_ref(y, mode);
    const std::vector<double> rec = tq_decode_ref(enc.codes, enc.scale, mode);
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        sig += y[i] * y[i];
        const double d = y[i] - rec[i];
        err += d * d;
    }
    return 10.0 * std::log10(sig / std::fmax(err, 1e-300));
}

// --------------------------------------------------------------------------
// The whole decode operator
// --------------------------------------------------------------------------

struct TqRefGeometry {
    int q_heads    = 16;
    int kv_heads   = 4;
    int head_dim   = 256;
    int sink       = 4;
    int recent     = 128;
    tq::CodecMode k_mode = tq::CodecMode::Lloyd4;
    tq::CodecMode v_mode = tq::CodecMode::Lloyd2;
    // Off only to measure what the gain buys; the kernels always apply it.
    bool key_debias = true;
};

// Decode attention over a quantized history, end to end and in fp64: project
// the history, encode it, then attend exactly as the kernel does -- scores in
// the projected basis with the key debias gain on compressed tokens only, the
// sink/recent window read unquantized, one inverse rotation at the end.
//
//   Q      : [q_heads][head_dim]            original basis
//   K, V   : [pos + 1][kv_heads][head_dim]  original basis, K already RoPE'd
//   returns  [q_heads][head_dim]            original basis, bf16-truncated
inline std::vector<float> tq_reference_decode(const TqRefGeometry& g,
                                              const std::vector<float>& Q,
                                              const std::vector<float>& K,
                                              const std::vector<float>& V,
                                              int pos,
                                              const std::vector<uint32_t>& signs) {
    const int d = g.head_dim;
    const int n = pos + 1;
    const std::vector<double> p = tq_projection_dense(d, signs);
    const tq::CodecDesc kc = tq::codec_of(g.k_mode);

    // --- the store, as launch_tq_kv_append would write it ---
    std::vector<std::vector<double>> k_rec(static_cast<size_t>(n) * g.kv_heads);
    std::vector<std::vector<double>> v_rec(k_rec.size());
    std::vector<std::vector<double>> k_exact(k_rec.size());
    std::vector<std::vector<double>> v_exact(k_rec.size());
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < g.kv_heads; ++h) {
            const size_t row = (static_cast<size_t>(t) * g.kv_heads + h);
            std::vector<double> kx(d), vx(d);
            for (int i = 0; i < d; ++i) {
                kx[i] = K[row * d + i];
                vx[i] = V[row * d + i];
            }
            const std::vector<double> kp = tq_project_dense(kx.data(), p, d);
            const std::vector<double> vp = tq_project_dense(vx.data(), p, d);
            const TqEncoded ke = tq_encode_ref(kp, g.k_mode);
            const TqEncoded ve = tq_encode_ref(vp, g.v_mode);
            k_rec[row] = tq_decode_ref(ke.codes, ke.scale, g.k_mode);
            v_rec[row] = tq_decode_ref(ve.codes, ve.scale, g.v_mode);
            k_exact[row] = kp;   // what the window keeps verbatim
            v_exact[row] = vp;
        }

    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
    const int gqa = g.q_heads / g.kv_heads;

    std::vector<float> out(static_cast<size_t>(g.q_heads) * d);
    for (int qh = 0; qh < g.q_heads; ++qh) {
        const int kvh = qh / gqa;
        std::vector<double> qx(d);
        for (int i = 0; i < d; ++i) qx[i] = Q[static_cast<size_t>(qh) * d + i];
        const std::vector<double> qp = tq_project_dense(qx.data(), p, d);

        std::vector<double> logit(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            const size_t row = static_cast<size_t>(t) * g.kv_heads + kvh;
            const bool exact = tq::window_slot(t, pos, g.sink, g.recent) >= 0;
            const std::vector<double>& k = exact ? k_exact[row] : k_rec[row];
            double s = 0.0;
            for (int i = 0; i < d; ++i) s += qp[i] * k[i];
            const double gain = (exact || !g.key_debias)
                                ? 1.0 : static_cast<double>(kc.key_gain);
            logit[static_cast<size_t>(t)] = s * inv_sqrt_d * gain;
        }

        double mx = -1e300;
        for (double s : logit) mx = std::fmax(mx, s);
        double den = 0.0;
        std::vector<double> prob(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            prob[static_cast<size_t>(t)] = std::exp(logit[static_cast<size_t>(t)] - mx);
            den += prob[static_cast<size_t>(t)];
        }

        std::vector<double> ctx(static_cast<size_t>(d), 0.0);
        for (int t = 0; t < n; ++t) {
            const size_t row = static_cast<size_t>(t) * g.kv_heads + kvh;
            const bool exact = tq::window_slot(t, pos, g.sink, g.recent) >= 0;
            const std::vector<double>& v = exact ? v_exact[row] : v_rec[row];
            const double w = prob[static_cast<size_t>(t)] / den;
            for (int i = 0; i < d; ++i) ctx[i] += w * v[i];
        }

        const std::vector<double> o = tq_unproject_dense(ctx.data(), p, d);
        for (int i = 0; i < d; ++i)
            out[static_cast<size_t>(qh) * d + i] =
                cpu_bf16_round(static_cast<float>(o[i]));
    }
    return out;
}

// Exact fp32 attention over the SAME history, for the quality comparison the
// compressed path has to be judged against (no rotation, no quantization).
inline std::vector<float> tq_exact_decode(const TqRefGeometry& g,
                                          const std::vector<float>& Q,
                                          const std::vector<float>& K,
                                          const std::vector<float>& V, int pos) {
    const int d = g.head_dim;
    const int n = pos + 1;
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(d));
    const int gqa = g.q_heads / g.kv_heads;

    std::vector<float> out(static_cast<size_t>(g.q_heads) * d);
    for (int qh = 0; qh < g.q_heads; ++qh) {
        const int kvh = qh / gqa;
        std::vector<double> logit(static_cast<size_t>(n));
        for (int t = 0; t < n; ++t) {
            const size_t row = static_cast<size_t>(t) * g.kv_heads + kvh;
            double s = 0.0;
            for (int i = 0; i < d; ++i)
                s += static_cast<double>(Q[static_cast<size_t>(qh) * d + i])
                     * static_cast<double>(K[row * d + i]);
            logit[static_cast<size_t>(t)] = s * inv_sqrt_d;
        }
        double mx = -1e300;
        for (double s : logit) mx = std::fmax(mx, s);
        double den = 0.0;
        for (int t = 0; t < n; ++t) {
            logit[static_cast<size_t>(t)] = std::exp(logit[static_cast<size_t>(t)] - mx);
            den += logit[static_cast<size_t>(t)];
        }
        for (int i = 0; i < d; ++i) {
            double acc = 0.0;
            for (int t = 0; t < n; ++t) {
                const size_t row = static_cast<size_t>(t) * g.kv_heads + kvh;
                acc += logit[static_cast<size_t>(t)] / den
                       * static_cast<double>(V[row * d + i]);
            }
            out[static_cast<size_t>(qh) * d + i] = cpu_bf16_round(static_cast<float>(acc));
        }
    }
    return out;
}

// Cosine similarity, the metric the integration suite reports.
inline double tq_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(std::fmax(na * nb, 1e-300));
}

}  // namespace test_utils

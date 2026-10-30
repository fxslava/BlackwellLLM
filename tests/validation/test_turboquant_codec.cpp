// TurboQuant codebook: the shipped constexpr tables in
// kernels/turboquant_codec.cuh ARE the cache format, so they are verified here
// against the two Lloyd-Max optimality conditions themselves rather than against
// a copy of the numbers:
//
//   nearest-neighbour: every decision threshold is the midpoint of its
//                      neighbouring reconstruction levels;
//   centroid:          every reconstruction level is the conditional mean of
//                      its own decision cell under |N(0,1)|.
//
// A table satisfying both is THE MSE-optimal quantizer of that bit width, which
// is what lets the engine claim the distortion (and therefore the key debias
// gain, which is a function of it) rather than measure it. The quadrature below
// is closed form -- for a Gaussian every Lloyd-Max quantity reduces to phi and
// Phi -- so this test needs no sampling and no tolerance beyond fp64 noise.
//
// `python scripts/turboquant_design_codebook.py --check` re-derives the same
// tables from scratch; this suite is the build-time half of that pair.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "common/cuda_test_utils.h"
#include "common/turboquant_reference.h"
#include "kernels/turboquant_codec.cuh"

namespace {

namespace tq = blackwell::tq;

constexpr double kInvSqrt2Pi = 0.39894228040143267794;

double phi(double x) {
    if (!std::isfinite(x)) return 0.0;
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

double cdf(double x) {
    if (x == std::numeric_limits<double>::infinity()) return 1.0;
    return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0)));
}

// Moments of N(0,1) restricted to [a, b]; b may be +inf.
struct Moments { double mass, first, second; };
Moments moments(double a, double b) {
    const double pa = phi(a), pb = phi(b);
    const double mass = cdf(b) - cdf(a);
    const double first = pa - pb;
    const double a_term = std::isfinite(a) ? a * pa : 0.0;
    const double b_term = std::isfinite(b) ? b * pb : 0.0;
    return {mass, first, mass + (a_term - b_term)};
}

// The magnitude levels and the cell edges they imply, for one codec.
struct Cells {
    std::vector<double> centroid;   // mag_levels
    std::vector<double> edge;       // mag_levels + 1, [0, ..., +inf)
};

Cells cells_of(tq::CodecMode mode) {
    const tq::CodecDesc c = tq::codec_of(mode);
    Cells out;
    for (int i = 0; i < c.mag_levels; ++i) out.centroid.push_back(c.lut[i]);
    out.edge.push_back(0.0);
    for (int i = 0; i < c.mag_levels - 1; ++i) out.edge.push_back(c.boundaries[i]);
    out.edge.push_back(std::numeric_limits<double>::infinity());
    return out;
}

const tq::CodecMode kModes[] = {tq::CodecMode::Lloyd2, tq::CodecMode::Lloyd4};

TEST(TurboQuantCodec, DescriptorGeometryIsConsistent) {
    for (tq::CodecMode mode : kModes) {
        const tq::CodecDesc c = tq::codec_of(mode);
        SCOPED_TRACE(c.bits);
        EXPECT_EQ(c.bits, static_cast<int32_t>(mode));
        EXPECT_EQ(c.mag_bits, c.bits - 1);
        EXPECT_EQ(c.mag_levels, 1 << c.mag_bits);
        EXPECT_EQ(c.codes_per_word, 32 / c.bits);
        EXPECT_EQ(c.code_mask, (1u << c.bits) - 1u);
        // Packing must be byte-aligned, which is the whole reason only 2 and 4
        // are offered (a 3-bit field would straddle byte boundaries).
        EXPECT_EQ(8 % c.bits, 0);
    }
}

// The sign bit is the top bit of the code, and the alphabet it indexes is
// strictly sign-symmetric -- that symmetry is what makes the sign bit
// distortion-free, so a kernel never has to branch on it.
TEST(TurboQuantCodec, AlphabetIsSignSymmetricAndAscending) {
    for (tq::CodecMode mode : kModes) {
        const tq::CodecDesc c = tq::codec_of(mode);
        SCOPED_TRACE(c.bits);
        for (int mag = 0; mag < c.mag_levels; ++mag) {
            EXPECT_GT(c.lut[mag], 0.0f) << "magnitude level " << mag;
            EXPECT_FLOAT_EQ(c.lut[mag | (1 << c.mag_bits)], -c.lut[mag]);
            if (mag > 0) EXPECT_GT(c.lut[mag], c.lut[mag - 1]);
        }
        for (int i = 1; i < c.mag_levels - 1; ++i)
            EXPECT_GT(c.boundaries[i], c.boundaries[i - 1]);
    }
}

// Condition 1: each threshold bisects its neighbouring levels. This is what
// makes the kernel's threshold walk (tq_encode) identical to a nearest-centroid
// search -- the reference's argmin -- so the two encoders cannot disagree except
// through floating-point noise at a cell edge.
TEST(TurboQuantCodec, ThresholdsAreNearestNeighbourMidpoints) {
    for (tq::CodecMode mode : kModes) {
        const tq::CodecDesc c = tq::codec_of(mode);
        SCOPED_TRACE(c.bits);
        for (int i = 0; i < c.mag_levels - 1; ++i)
            EXPECT_NEAR(static_cast<double>(c.boundaries[i]),
                        0.5 * (static_cast<double>(c.lut[i]) + c.lut[i + 1]), 1e-6)
                << "threshold " << i;
    }
}

// Condition 2: each level is the conditional mean of its cell under the
// half-normal. Together with the test above this certifies the table as THE
// Lloyd-Max quantizer of its bit width.
TEST(TurboQuantCodec, LevelsAreConditionalCellMeans) {
    for (tq::CodecMode mode : kModes) {
        const Cells cells = cells_of(mode);
        SCOPED_TRACE(static_cast<int>(mode));
        for (size_t i = 0; i < cells.centroid.size(); ++i) {
            const Moments m = moments(cells.edge[i], cells.edge[i + 1]);
            ASSERT_GT(m.mass, 1e-12);
            EXPECT_NEAR(cells.centroid[i], m.first / m.mass, 1e-6) << "level " << i;
        }
    }
}

// The distortion the descriptor publishes IS the table's distortion, and the key
// debias gain is exactly 1/(1 - distortion). Both are load-bearing: the gain is
// multiplied into every compressed attention logit (turboquant_codec.cuh), so a
// stale distortion silently mis-scales the softmax.
TEST(TurboQuantCodec, PublishedDistortionAndKeyGainAreExact) {
    for (tq::CodecMode mode : kModes) {
        const tq::CodecDesc c = tq::codec_of(mode);
        const Cells cells = cells_of(mode);
        SCOPED_TRACE(c.bits);

        double cell_sum = 0.0, mass_sum = 0.0;
        for (size_t i = 0; i < cells.centroid.size(); ++i) {
            const Moments m = moments(cells.edge[i], cells.edge[i + 1]);
            const double q = cells.centroid[i];
            cell_sum += m.second - 2.0 * q * m.first + q * q * m.mass;
            mass_sum += m.mass;
        }
        // The half-normal density is 2*phi on [0, inf); the factor 2 cancels
        // against the total mass, leaving the distortion of the sign-symmetric
        // extension, which has unit variance.
        const double distortion = cell_sum / mass_sum;
        EXPECT_NEAR(static_cast<double>(c.distortion), distortion, 1e-7);
        EXPECT_NEAR(static_cast<double>(c.key_gain), 1.0 / (1.0 - distortion), 1e-6);
        EXPECT_GT(c.key_gain, 1.0f);   // decoded keys always shrink, never grow
    }
}

// The published SNR, as the format spec quotes it: 20.22 dB at 4 bits,
// 9.30 dB at 2.
TEST(TurboQuantCodec, DistortionMatchesTheQuotedSnr) {
    EXPECT_NEAR(-10.0 * std::log10(tq::kTqDistortion4), 20.2223, 1e-3);
    EXPECT_NEAR(-10.0 * std::log10(tq::kTqDistortion2), 9.3003, 1e-3);
}

// End-to-end on Gaussian data: a rotated KV row is near-Gaussian by
// construction, so the encoder must actually reach the design SNR on one. This
// is the only test here that touches the reference encoder, and it is the one
// that would catch a scale statistic (RMS) that disagrees with the codebook's
// unit-second-moment assumption.
TEST(TurboQuantCodec, RoundTripReachesDesignSnrOnGaussianRows) {
    constexpr int kDim = 256;          // Qwen3.5 full-attention head_dim
    constexpr int kRows = 64;
    struct Case { tq::CodecMode mode; double design_db; };
    const Case cases[] = {{tq::CodecMode::Lloyd4, 20.2223}, {tq::CodecMode::Lloyd2, 9.3003}};

    for (const Case& cs : cases) {
        test_utils::TqPower pooled;
        double worst_db = 1e9;
        for (int r = 0; r < kRows; ++r) {
            const std::vector<float> x =
                test_utils::random_normal(static_cast<size_t>(kDim), 1000u + r, 0.37f);
            const std::vector<double> y(x.begin(), x.end());
            const test_utils::TqPower row = test_utils::tq_round_trip_power(y, cs.mode);
            pooled.signal += row.signal;
            pooled.error += row.error;
            worst_db = std::min(worst_db,
                                10.0 * std::log10(row.signal / std::fmax(row.error, 1e-300)));
        }
        SCOPED_TRACE(static_cast<int>(cs.mode));
        // Pooled over 16k coordinates the measured SNR lands on the design
        // figure; that is the claim the format spec makes.
        const double pooled_db = 10.0 * std::log10(pooled.signal / pooled.error);
        EXPECT_NEAR(pooled_db, cs.design_db, 0.2);
        // A single 256-coordinate row is far noisier: the outermost decision cell
        // is unbounded, so the handful of coordinates that land in it dominate the
        // row's error and their count is binomial. Measured worst-of-64 at 4 bits
        // is ~17.5 dB against a 20.22 dB design figure.
        EXPECT_GT(worst_db, cs.design_db - 3.5);
    }
}

// THE reason the K and V planes are decoded differently, and the law that
// governs how much a compressed key costs. Two effects, both measured here
// against closed-form predictions over many random (q, k) pairs:
//
//   SHRINKAGE. Lloyd-Max optimality forces E[X Q(X)] = E[Q(X)^2] = 1 - D, so a
//     logit computed against decoded keys is systematically scaled by (1 - D)
//     -- 11.7% at 2 bits, 0.95% at 4. Softmax is not invariant to that, so the
//     kernels multiply it back out with key_gain = 1/(1 - D). Measured as the
//     least-squares slope of approximate-vs-exact logits, which is exactly the
//     quantity the gain inverts.
//   DITHER. What the gain cannot remove is the residual around that slope. For
//     an isotropic quantization error e with per-coordinate variance D sigma_k^2,
//     std(<q, e>) = |q| |k| sqrt(D / dim), while the exact logits themselves
//     spread as |q| |k| / sqrt(dim). So the noise-to-spread ratio is sqrt(D),
//     independent of dim: 9.75% at 4 bits, 34.3% at 2. That ratio is why the K
//     plane ships at 4 bits -- at 2 bits the dither is a third of the logit
//     spread, which reorders a peaked softmax.
TEST(TurboQuantCodec, KeyPlaneLogitErrorMatchesTheory) {
    constexpr int kDim = 256;
    constexpr int kPairs = 512;
    const std::vector<uint32_t> signs = [] {
        std::vector<uint32_t> v(tq::sign_mask_words(kDim));
        tq::fill_sign_bits(v.data(), kDim);
        return v;
    }();
    const std::vector<double> p = test_utils::tq_projection_dense(kDim, signs);

    for (tq::CodecMode mode : kModes) {
        const tq::CodecDesc c = tq::codec_of(mode);
        const double d = static_cast<double>(c.distortion);
        SCOPED_TRACE(c.bits);

        double sum_ee = 0.0, sum_ea = 0.0, sum_aa = 0.0;
        for (int i = 0; i < kPairs; ++i) {
            const std::vector<float> qf =
                test_utils::random_normal(static_cast<size_t>(kDim), 300u + 2 * i, 0.7f);
            const std::vector<float> kf =
                test_utils::random_normal(static_cast<size_t>(kDim), 301u + 2 * i, 0.6f);
            const std::vector<double> qd(qf.begin(), qf.end());
            const std::vector<double> kd(kf.begin(), kf.end());

            const std::vector<double> qp = test_utils::tq_project_dense(qd.data(), p, kDim);
            const std::vector<double> kp = test_utils::tq_project_dense(kd.data(), p, kDim);
            const test_utils::TqEncoded enc = test_utils::tq_encode_ref(kp, mode);
            const std::vector<double> krec =
                test_utils::tq_decode_ref(enc.codes, enc.scale, mode);

            double exact = 0.0, approx = 0.0;
            for (int j = 0; j < kDim; ++j) {
                exact  += qp[j] * kp[j];
                approx += qp[j] * krec[j];
            }
            sum_ee += exact * exact;
            sum_ea += exact * approx;
            sum_aa += approx * approx;
        }

        // Shrinkage: the uncorrected slope IS 1 - distortion, and the published
        // gain is what makes it 1.
        const double slope = sum_ea / sum_ee;
        EXPECT_NEAR(slope, 1.0 - d, 0.02) << "measured slope " << slope;
        EXPECT_NEAR(slope * static_cast<double>(c.key_gain), 1.0, 0.02);

        // Dither: residual power about the regression line, relative to the
        // logit spread, is sqrt(distortion).
        const double residual = sum_aa - slope * slope * sum_ee;
        const double ratio = std::sqrt(std::fmax(residual, 0.0) / sum_ee);
        std::cout << "[turboquant] " << c.bits << "-bit keys: logit slope " << slope
                  << ", dither/spread " << ratio << " (sqrt(D) = " << std::sqrt(d) << ")\n";
        EXPECT_NEAR(ratio, std::sqrt(d), 0.1 * std::sqrt(d));
    }
}

// The scale is NOT part of the code field, so the per-element cost carries its
// amortised share. These are the numbers docs/TURBOQUANT_KV.md quotes for the
// Qwen3.5 geometry, and the ratio the engine prints at load.
TEST(TurboQuantCodec, PerElementCostMatchesTheSpec) {
    EXPECT_NEAR(tq::bits_per_element(256, tq::CodecMode::Lloyd4), 4.125f, 1e-4f);
    EXPECT_NEAR(tq::bits_per_element(256, tq::CodecMode::Lloyd2), 2.125f, 1e-4f);

    EXPECT_EQ(tq::code_bytes_per_row(256, tq::CodecMode::Lloyd4), 128u);
    EXPECT_EQ(tq::code_bytes_per_row(256, tq::CodecMode::Lloyd2), 64u);
    EXPECT_EQ(tq::code_words_per_row(256, tq::CodecMode::Lloyd4), 32u);  // one word per lane
    EXPECT_EQ(tq::code_words_per_row(256, tq::CodecMode::Lloyd2), 16u);
    EXPECT_EQ(tq::sign_mask_words(256), 8u);
}

// The window rule the writer and both readers share. Sink tokens never enter the
// ring, the ring never reports a token that has left the window, and a short
// sequence is entirely exact.
TEST(TurboQuantCodec, WindowSlotRule) {
    constexpr int kSink = 4, kRecent = 8;

    // Everything below sink + recent is exact, and the slots are distinct.
    std::vector<int> seen;
    for (int t = 0; t <= 11; ++t) {
        const int slot = tq::window_slot(t, /*pos=*/11, kSink, kRecent);
        EXPECT_GE(slot, 0) << "token " << t;
        seen.push_back(slot);
    }
    std::sort(seen.begin(), seen.end());
    EXPECT_EQ(std::unique(seen.begin(), seen.end()), seen.end()) << "slots must not alias";

    // At pos 100 only the sink and the last `recent` tokens stay exact.
    EXPECT_EQ(tq::window_slot(0, 100, kSink, kRecent), 0);
    EXPECT_EQ(tq::window_slot(3, 100, kSink, kRecent), 3);
    EXPECT_LT(tq::window_slot(4, 100, kSink, kRecent), 0);
    EXPECT_LT(tq::window_slot(92, 100, kSink, kRecent), 0);
    EXPECT_EQ(tq::window_slot(93, 100, kSink, kRecent), kSink + (93 % kRecent));
    EXPECT_EQ(tq::window_slot(100, 100, kSink, kRecent), kSink + (100 % kRecent));

    // recent == 0 keeps only the sink; sink == 0 keeps only the ring.
    EXPECT_LT(tq::window_slot(50, 100, kSink, 0), 0);
    EXPECT_EQ(tq::window_slot(2, 100, kSink, 0), 2);
    EXPECT_EQ(tq::window_slot(100, 100, 0, kRecent), 100 % kRecent);
}

}  // namespace

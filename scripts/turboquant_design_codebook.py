"""Offline Lloyd-Max codebook design for the TurboQuant compressed KV cache.

The runtime stores one code per *projected* coordinate: one sign bit plus
``bits - 1`` magnitude bits indexing a table of half-normal reconstruction
levels. Designing the magnitude levels on ``|N(0,1)|`` is exactly equivalent to
designing the symmetric ``2^bits``-level quantizer of ``N(0,1)``, and it is the
only pairing that leaves the sign bit distortion-free -- see
docs/TURBOQUANT_KV.md §2.

Everything here is closed form. For a Gaussian density every Lloyd-Max update
reduces to partial moments expressible through phi and Phi, so the iteration
converges to machine precision in a few hundred steps and needs no sampling.
Run it to regenerate (and to justify) the constexpr tables in
src/kernels/turboquant_codec.cuh:

    python scripts/turboquant_design_codebook.py            # report + C++ snippet
    python scripts/turboquant_design_codebook.py --check    # verify the shipped tables

THE TWO GAINS. A Lloyd-Max quantizer is MSE-optimal, which makes it the right
reconstruction for *values* (they enter a convex average, where squared error is
the quantity that matters). It is NOT unbiased for inner products: optimality
forces E[(X - Q(X)) Q(X)] = 0, hence

    E[X * Q(X)] = E[Q(X)^2] = 1 - D

so every attention logit computed against decoded *keys* is shrunk by (1 - D).
Softmax is not invariant to a multiplicative factor on its logits -- a uniform
shrink flattens the distribution -- so keys are decoded with the debias gain
1/(1 - D), which restores E[<q, k_hat>] = <q, k>. That single asymmetry between
the K and V planes is the whole reason both gains are tabulated here.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_erf = np.vectorize(math.erf, otypes=[np.float64])

REPO_ROOT = Path(__file__).resolve().parent.parent
CODEC_HEADER = REPO_ROOT / "src" / "kernels" / "turboquant_codec.cuh"

#: Bit widths the packed store supports: both are byte-aligned (4 codes/byte at
#: 2 bits, 2 codes/byte at 4 bits), which is what lets the kernels read whole
#: uint32 words. A 3-bit field would straddle byte boundaries and is left out
#: deliberately -- see the pack-width contract in turboquant_codec.cuh.
BIT_WIDTHS = (2, 4)


def normal_pdf(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    finite = np.isfinite(x)
    out[finite] = _INV_SQRT_2PI * np.exp(-0.5 * x[finite] ** 2)
    return out


def normal_cdf(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    finite = np.isfinite(x)
    out[finite] = 0.5 * (1.0 + _erf(x[finite] / _SQRT_2))
    out[~finite] = np.where(x[~finite] > 0, 1.0, 0.0)
    return out


def _segment_moments(a, b):
    """Moments of N(0,1) restricted to [a, b].

    mass   = int_a^b phi      = Phi(b) - Phi(a)
    first  = int_a^b x phi    = phi(a) - phi(b)
    second = int_a^b x^2 phi  = mass + (a phi(a) - b phi(b))
    """
    pa, pb = normal_pdf(a), normal_pdf(b)
    mass = normal_cdf(b) - normal_cdf(a)
    first = pa - pb
    # a*phi(a) -> 0 as a -> -inf, and likewise b*phi(b) as b -> +inf.
    a_term = np.where(np.isfinite(a), np.nan_to_num(a, posinf=0.0, neginf=0.0) * pa, 0.0)
    b_term = np.where(np.isfinite(b), np.nan_to_num(b, posinf=0.0, neginf=0.0) * pb, 0.0)
    return mass, first, mass + (a_term - b_term)


def _erfinv(y: float) -> float:
    """Winitzki seed refined by Newton steps; used only to seed the iteration."""
    if y <= -1.0:
        return -math.inf
    if y >= 1.0:
        return math.inf
    a = 0.147
    ln1my2 = math.log(1.0 - y * y)
    t1 = 2.0 / (math.pi * a) + ln1my2 / 2.0
    x = math.copysign(math.sqrt(max(math.sqrt(t1 * t1 - ln1my2 / a) - t1, 0.0)), y)
    for _ in range(6):
        x -= (math.erf(x) - y) / (2.0 / math.sqrt(math.pi) * math.exp(-x * x))
    return x


def lloyd_max_half_normal(n_levels: int, max_iter: int = 20000, tol: float = 1e-13) -> dict:
    """Design the MSE-optimal `n_levels`-level quantizer of |N(0,1)|.

    Returns centroids (ascending), the n_levels-1 interior decision thresholds,
    the distortion E[(X - Q(X))^2] under the unit-variance design density, and
    the two gains the runtime needs.
    """
    if n_levels < 2:
        raise ValueError("n_levels must be >= 2")

    # Seed at equiprobable quantiles of the half-normal.
    q = (np.arange(n_levels, dtype=np.float64) + 0.5) / n_levels
    centroids = np.array([_SQRT_2 * _erfinv(p) for p in q], dtype=np.float64)

    def edges_from(c):
        e = np.empty(n_levels + 1, dtype=np.float64)
        e[0], e[-1] = 0.0, math.inf
        e[1:-1] = 0.5 * (c[:-1] + c[1:])
        return e

    distortion, converged, it = math.inf, False, 0
    for it in range(1, max_iter + 1):
        edges = edges_from(centroids)
        mass, first, second = _segment_moments(edges[:-1], edges[1:])

        safe = mass > 1e-300
        new_centroids = np.where(safe, first / np.where(safe, mass, 1.0), centroids)
        shift = float(np.max(np.abs(new_centroids - centroids)))
        centroids = new_centroids

        cell_d = second - 2.0 * centroids * first + centroids**2 * mass
        # The half-normal density is 2*phi on [0, inf); the factor 2 cancels
        # against the total mass, so normalising by it gives the distortion of
        # the sign-symmetric extension -- which has variance 1.
        distortion = float(cell_d.sum() / mass.sum())

        # Stop on centroid movement, not on the distortion delta: distortion is
        # stationary to second order at the optimum, so a distortion-based test
        # halts while the levels are still ~1e-9 from their fixed point.
        if shift <= tol:
            converged = True
            break

    edges = edges_from(centroids)
    return {
        "n_levels": n_levels,
        "centroids": [float(c) for c in centroids],
        "boundaries": [float(e) for e in edges[1:-1]],
        "distortion": distortion,
        "snr_db": 10.0 * math.log10(1.0 / distortion),
        # Keys: restores E[<q, k_hat>] = <q, k> (see the module docstring).
        "key_debias_gain": 1.0 / (1.0 - distortion),
        # Values: MSE-optimal reconstruction is the table itself, gain 1.
        "value_gain": 1.0,
        "iterations": it,
        "converged": converged,
    }


def signed_alphabet(centroids) -> list:
    """The 2^bits-entry LUT indexed BY THE STORED CODE.

    Code layout is `sign << mag_bits | mag`, so the first half of the table is
    the positive levels in table order and the second half is their negatives.
    The kernels index this array directly; they never branch on the sign bit.
    """
    return [float(c) for c in centroids] + [float(-c) for c in centroids]


def design_all() -> dict:
    return {bits: lloyd_max_half_normal(1 << (bits - 1)) for bits in BIT_WIDTHS}


def emit_cpp(tables: dict) -> str:
    """The constexpr block in src/kernels/turboquant_codec.cuh, verbatim."""
    out = []
    for bits, t in sorted(tables.items()):
        lut = signed_alphabet(t["centroids"])
        out.append(f"// {bits}-bit: 1 sign + {bits - 1} magnitude bits, "
                   f"{t['n_levels']} half-normal levels, "
                   f"distortion {t['distortion']:.9f} ({t['snr_db']:.4f} dB).")
        out.append(f"inline constexpr float kTqLut{bits}[{len(lut)}] = {{")
        for i in range(0, len(lut), 4):
            row = ", ".join(f"{v:+.9f}f" for v in lut[i:i + 4])
            out.append(f"    {row},")
        out.append("};")
        bnd = ", ".join(f"{v:.9f}f" for v in t["boundaries"])
        out.append(f"inline constexpr float kTqBoundaries{bits}[{len(t['boundaries'])}] "
                   f"= {{ {bnd} }};")
        out.append(f"inline constexpr float kTqDistortion{bits} = {t['distortion']:.9f}f;")
        out.append(f"inline constexpr float kTqKeyGain{bits}    = {t['key_debias_gain']:.9f}f;")
        out.append("")
    return "\n".join(out)


def check_header(tables: dict) -> int:
    """Verify the shipped constexpr tables still match a fresh design."""
    if not CODEC_HEADER.exists():
        print(f"FAIL: {CODEC_HEADER} does not exist")
        return 1
    src = CODEC_HEADER.read_text(encoding="utf-8")
    failures = 0
    for bits, t in sorted(tables.items()):
        m = re.search(rf"kTqLut{bits}\[\d+\]\s*=\s*\{{(.*?)\}};", src, re.S)
        if not m:
            print(f"FAIL: kTqLut{bits} not found in the header")
            failures += 1
            continue
        got = [float(v) for v in re.findall(r"[-+]?\d+\.\d+(?:e[-+]?\d+)?", m.group(1))]
        want = signed_alphabet(t["centroids"])
        if len(got) != len(want):
            print(f"FAIL: kTqLut{bits} has {len(got)} entries, expected {len(want)}")
            failures += 1
            continue
        err = max(abs(a - b) for a, b in zip(got, want))
        verdict = "ok" if err <= 5e-9 else "FAIL"
        if err > 5e-9:
            failures += 1
        print(f"{verdict}: kTqLut{bits} max |delta| = {err:.2e}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true",
                    help="verify src/kernels/turboquant_codec.cuh against a fresh design")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write the designed tables to this path")
    args = ap.parse_args()

    tables = design_all()

    if args.check:
        return check_header(tables)

    print("TurboQuant magnitude codebooks (Lloyd-Max on |N(0,1)|)")
    print(f"{'bits':>5} {'levels':>7} {'distortion':>12} {'SNR dB':>8} "
          f"{'key gain':>9} {'iters':>6}")
    for bits, t in sorted(tables.items()):
        print(f"{bits:>5} {t['n_levels']:>7} {t['distortion']:>12.9f} "
              f"{t['snr_db']:>8.4f} {t['key_debias_gain']:>9.6f} {t['iterations']:>6}")

    # Anchor: the 4-bit table's 8 half-normal levels are the symmetric 16-level
    # Gaussian quantizer, distortion 0.009501008; the 2-bit table's 2 levels are
    # the symmetric 4-level one, 0.117478. Both are textbook values (Max 1960).
    # The shipped store keeps the per-row scale in fp32, not fp16. The external
    # reference rounds its scale to fp16 BEFORE choosing codes so that encoder and
    # decoder agree at the cell boundaries; keeping the scale fp32 on BOTH sides
    # satisfies that invariant without the rounding step, for 16 extra bits per
    # row -- 0.0625 bits/element at head_dim 256.
    print("\nPer-token cost at head_dim 256 (one fp32 scale per row, as shipped):")
    for bits, t in sorted(tables.items()):
        per_src = (bits * 256 + 32) / 256.0
        print(f"  {bits}-bit: {per_src:.3f} bits/element "
              f"({16.0 / per_src:.3f}x vs fp16, {32.0 / per_src:.3f}x vs fp32)")

    print("\n// ---- paste into src/kernels/turboquant_codec.cuh ----")
    print(emit_cpp(tables))

    if args.json:
        args.json.write_text(json.dumps(tables, indent=2), encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline ModelOpt NVFP4 oracle and exact CUDA dequantization checks."""
import argparse
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import ml_dtypes
import numpy as np

from q4_layout import OUT, PINS, SAMPLES, audit, digest, require, selections, verified

PROJECTIONS = ("Down", "Gate", "Up")


def decode(blobs):
    scalars = np.frombuffer(blobs["scalars"], "<f4").reshape(3, 2)
    scales = np.frombuffer(blobs["scales"], ml_dtypes.float8_e4m3fn).astype("<f4").reshape(3, -1)
    pairs = np.frombuffer(blobs["packed"], "u1").reshape(3, -1)
    for values in (scalars, scales):
        require(np.isfinite(values).all() and (values > 0).all(), "Bad scale")
    for p, label in enumerate(PROJECTIONS):
        k = 512 if p == 0 else 2048
        # The input quantizer's global scale never belongs in the weight.
        activation, global_weight = scalars[p]
        nibbles = np.stack((pairs[p] % 16, pairs[p] // 16), axis=-1)
        fp4 = nibbles.view(ml_dtypes.float4_e2m1fn).astype("<f4").reshape(-1, k // 16, 16)
        scale = scales[p].reshape(-1, k // 16, 1) * global_weight
        w = fp4 * scale
        require(np.isfinite(w).all(), "Nonfinite reference")
        # Require a discriminating sample for each packing and scale convention.
        require(np.any(w[..., ::2] != w[..., 1::2]), "No nibble-order witness")
        require(np.any(w != fp4 * np.roll(scale, 1, axis=1)), "No block-order witness")
        inverse = scales[p].reshape(scale.shape) / global_weight
        require(np.any(w != w * activation) and np.any(w != fp4 * inverse),
                "No scalar direction witness")
        print(f"{label} {w.shape[0]}x{k} input={activation:.9g} global={global_weight:.9g} "
              f"E4M3=[{scales[p].min():g},{scales[p].max():g}] peak={abs(w).max():.9g}")
        yield w.tobytes()


def negative_controls(exe, env, oracle, scalars):
    # Corrupt only the temporary Down oracle after the positive run.
    with oracle.open("rb") as f:
        down = np.fromfile(f, dtype="<f4", count=2048 * 512)
    activation, global_weight = np.frombuffer(scalars, "<f4", count=2)
    for reason, wrong in (("nibble order", down.reshape(-1, 2)[:, ::-1]),
                          ("inverse global scale", down / (global_weight * global_weight)),
                          ("input scale in weight", down * activation)):
        with oracle.open("r+b") as f:
            f.write(wrong.tobytes())
        result = subprocess.run([exe, "--gtest_filter=Export/Q4RealWeights.*/Down"],
                                env=env, text=True, capture_output=True, timeout=30)
        require(result.returncode == 1 and "activation probe=false" in result.stdout,
                f"Expected a weight mismatch for {reason}: {result.stdout[:1200]}")
        print("Rejected", reason)


def check(exe, sample, blobs, negative):
    layer, expert = sample
    prefix = OUT / f"L{layer}-E{expert}"
    print(prefix.name)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        oracle = Path(tmp) / "weights.f32"
        with oracle.open("wb") as file:
            for data in decode(blobs):
                file.write(data)
        sha = digest(oracle.read_bytes())
        require(sha == PINS["fp32_sha256"][prefix.name], "CPU oracle drift")
        print("FP32 oracle SHA-256", sha, flush=True)
        if exe:
            env = dict(os.environ, BLACKWELL_Q4_SLICE=str(prefix), BLACKWELL_Q4_ORACLE=str(oracle))
            xml = Path(tmp) / "result.xml"
            result = subprocess.run([exe, "--gtest_filter=Export/Q4RealWeights.*",
                                     "--gtest_color=no", f"--gtest_output=xml:{xml}"],
                                    env=env, text=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, timeout=90)
            print(result.stdout)
            result.check_returncode()
            passed = [case.get("classname") + "." + case.get("name")
                      for case in ET.parse(xml).iter("testcase")
                      if case.get("status") == "run" and case.get("result") == "completed"]
            expected = [f"Export/Q4RealWeights.EveryPackedPairAndBlock/{p}" for p in PROJECTIONS]
            require(sorted(passed) == sorted(expected), "Missing, skipped or duplicate cases")
            if negative:
                negative_controls(exe, env, oracle, blobs["scalars"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, help="Local golden_tests.exe. Omit for CPU audit only.")
    parser.add_argument("--slice", nargs=2, type=int, metavar=("LAYER", "EXPERT"))
    parser.add_argument("--negative-controls", action="store_true",
                        help="Also confirm the first selected slice rejects three corrupt oracles.")
    args = parser.parse_args()
    require(not args.negative_controls or args.exe, "Negative controls require --exe")
    chosen = [tuple(args.slice)] if args.slice else SAMPLES
    require(all(s in SAMPLES for s in chosen), "Unpinned slice")
    index, headers = audit()
    for sample in chosen:
        blobs = {}
        for target, _, _, size in selections(index, headers, [sample]):
            tag = Path(target).stem.split("-")[-1]
            blobs[tag] = verified(OUT / target, size, PINS["samples"][target])
        check(args.exe, sample, blobs, args.negative_controls and sample == chosen[0])
    print("Verified", len(chosen) * 3, "projections", "CPU + CUDA" if args.exe else "CPU only")


if __name__ == "__main__":
    main()

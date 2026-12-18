"""Offline Qwen3.6 prefix checks. Defaults to fixture inspection without a checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET


def check_fixture(folder, depth, model):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    ids = meta["token_ids"]
    rows = len(ids)
    if not (meta["layers"] == depth == len(meta["layer_types"])
            and 2 <= rows <= 128 and meta["prefill_tokens"] == rows - 1
            and meta["weights"] == "BF16" and meta["compute"] == "CPU FP32"
            and 0 < meta["top_k"] <= meta["num_experts"]):
        raise ValueError(f"{folder}: inconsistent manifest")
    if (folder / "tokens.bin").read_bytes() != struct.pack(f"<{rows}i", *ids):
        raise ValueError("Token mismatch")
    if model:
        for name, key in [("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")]:
            if hashlib.sha256((model / name).read_bytes()).hexdigest() != meta[key]:
                raise ValueError(f"{name} differs from reference")
    for layer, kind in enumerate(meta["layer_types"]):
        # The current manifest omits attention geometry. The engine validates
        # exact state sizes from the local configuration during a parity run.
        state = {"linear_attention": ("ssm", "conv"), "full_attention": ("k", "v")}[kind]
        widths = dict.fromkeys(["input", "shared", "routed", "hidden"], meta["hidden"])
        widths.update(ids=meta["top_k"], scores=meta["top_k"], logits=meta["num_experts"])
        widths.update(dict.fromkeys(state))
        for name, width in widths.items():
            path = folder / f"layer_{layer}_{name}.bin"
            size = path.stat().st_size
            if not size or size % 4 or (width is not None and size != 4 * rows * width):
                raise ValueError(f"Bad tensor size at {path}")
            if name in state:
                continue
            data = path.read_bytes()
            if name == "ids":
                if any(i < 0 or i >= meta["num_experts"] for i, in struct.iter_unpack("<i", data)):
                    raise ValueError(f"Invalid expert at {path}")
            elif not all(math.isfinite(x) for x, in struct.iter_unpack("<f", data)):
                raise ValueError(f"Nonfinite tensor at {path}")
    print(f"Fixture inspected: depth={depth}, tokens={rows}, revision={meta['revision']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, required=True, choices=(4, 8))
    parser.add_argument("--dumps", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--exe", type=Path, help="Run both parity cases after fixture inspection")
    args = parser.parse_args()
    if args.exe and not args.model_dir:
        parser.error("--exe requires --model-dir")
    folder = args.dumps or Path(__file__).resolve().parents[1] / "dumps" / f"qwen36_moe_{args.layers}"
    check_fixture(folder, args.layers, args.model_dir)
    if not args.exe:
        print("No engine run. Fixture inspection alone does not establish parity.")
        return
    env = dict(os.environ, BLACKWELL_MOE_MODEL=str(args.model_dir.resolve()))
    env[f"BLACKWELL_MOE_DUMPS_{args.layers}"] = str(folder.resolve())
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "results.xml"
        subprocess.run([args.exe.resolve(), f"--gtest_filter=*QwenMoePrefix*Layers{args.layers}",
                        f"--gtest_output=xml:{report}"], env=env, check=True)
        cases = ET.parse(report).findall(".//testcase")
        expected = {f"{test}/Layers{args.layers}" for test in ("RealGateAndTopK", "OffloadedDecoder")}
        if (len(cases) != 2 or {c.get("name") for c in cases} != expected
                or any(c.get("result") != "completed" or c.find("skipped") is not None for c in cases)):
            raise RuntimeError("Both selected cases must run and pass")


if __name__ == "__main__":
    main()

"""Offline checks using only finalized, pinned Q4 checkpoint files."""
import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import ml_dtypes
import numpy as np

from check_q4 import decode
from q4_layout import INDEX, PINS, REV, audit, digest, require, selections, validate_header, verified

GOLDEN = Path(__file__).resolve().parents[1]
L0 = "model.language_model.layers.0."
PLE = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
SHARDS = {"Layer0": "model-00002-of-00004.safetensors", "Ple": "model-00001-of-00004.safetensors"}


def manifest():
    state = json.loads((GOLDEN / "artifacts/qwen4-nvfp4-manifest.json").read_bytes())
    require(state["model_rev"] == REV and state["stage1_allowlist"] == list(SHARDS.values()),
            "Unexpected revision or allowlist")
    root = Path(state["model_dir"])
    require(root.resolve() == Path("F:/AI/models/Qwen4-35B-A3B-NVFP4").resolve(), "Unexpected root")
    return state, root


def checkpoint(mode, rehash):
    state, root = manifest()
    def metadata(name):
        row = state["files"][name]
        sha = PINS["files"][name]["sha256"] if name in PINS["files"] else row["sha256"]
        return json.loads(verified(root / name, row["bytes"], sha))
    index = metadata(INDEX)["weight_map"]
    cfg = metadata("config.json")["text_config"]
    require(cfg["num_experts"] == 256 and cfg["num_experts_per_tok"] == 8 and
            cfg["hidden_size"] == 2048 and cfg["hc_count"] == 4, "Unexpected decoder")
    quant = metadata("hf_quant_config.json")["quantization"]["quantized_layers"]
    require(quant[L0 + "mlp.experts"] == {"quant_algo": "NVFP4", "group_size": 16}
            and quant[PLE[:-1]]["quant_algo"] == "FP8", "Incorrect quantization")
    name = SHARDS[mode]
    pin = PINS["files"][name]
    path = root / name
    require(state["files"].get(name, {}).get("sha256") == pin["etag"] and
            path.stat().st_size == pin["bytes"], f"Missing or incomplete verified shard: {name}")
    with path.open("rb") as f:
        if rehash:
            require(hashlib.file_digest(f, "sha256").hexdigest() == pin["etag"], "Shard digest")
            f.seek(0)
        raw = f.read(pin["read"])
    require(digest(raw) == pin["sha256"], "Unexpected header")
    origin, h = validate_header(name, raw, pin["bytes"], index)
    require(set(h) == {key for key, file in index.items() if file == name}, "Missing indexed keys")
    return index, path, origin, h


def read_at(f, start, size):
    require(0 < size <= 64 << 20, "Excessive read")
    f.seek(start)
    data = f.read(size)
    require(len(data) == size, "Short read")
    return data


def quantize(x, g):
    scale = np.max(abs(x), axis=-1) / (np.float32(6) * g)
    scale[scale == 0] = 1
    local = scale.clip(2**-9, 448).astype(ml_dtypes.float8_e4m3fn)
    factor = local.astype("f") * g
    raw = x * np.reciprocal(factor)[..., None]
    quant = raw.clip(-6, 6).astype(ml_dtypes.float4_e2m1fn)
    codes = quant.view("u1")
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    restored = quant.astype("f") * factor[..., None]
    return local, packed, restored


def expert_chain(x, blobs, math=None, *, include_product=False):
    """Single routed row, FP32 portable activation casts, FP64 dots."""
    g = np.frombuffer(blobs["scalars"], "<f4").reshape(3, 2)[:, 0]
    weights = [np.frombuffer(w, "<f4").reshape(-1, k)
               for k, w in zip((512, 2048, 2048), decode(blobs), strict=True)]

    def project(p, v):
        _, _, restored = quantize(v.reshape(-1, 16), g[p])
        # Widen gate/up before rounding once for SwiGLU. Only down still
        # uses the ordered FP32 pair tree in the mixed-precision replay.
        if math and p == 0:
            return math.dot(restored.reshape(1, -1), weights[p], pair=True)[0]
        return (weights[p].astype("d") @ restored.ravel().astype("d")).astype("f")

    gate = project(1, x)
    up = project(2, x)
    product = (gate / (1 + np.exp(-gate))) * up
    rows = [project(0, product).tolist(), gate.tolist(), up.tolist()]
    if include_product:
        rows.append(product.tolist())
    return rows


def layer0(index, path, origin, h):
    runs = list(selections(index, {path.name: (origin, h)}, [(0, i) for i in range(256)]))
    require(len(runs) == 768 and sum(k.startswith(L0) for k in h) == 3094, "Layer coverage")
    records = []
    for expert in range(256):
        projections = []
        for proj, n, k in (("down", 2048, 512), ("gate", 512, 2048), ("up", 512, 2048)):
            offsets = []
            for field, dtype, shape in (("weight", "U8", [n, k // 2]),
                                        ("weight_scale", "F8_E4M3", [n, k // 16]),
                                        ("input_scale", "F32", []), ("weight_scale_2", "F32", [])):
                key = f"{L0}mlp.experts.{expert}.{proj}_proj.{field}"
                require((h[key]["dtype"], h[key]["shape"]) == (dtype, shape), key)
                offsets.append(origin + h[key]["data_offsets"][0])
            projections.append(offsets)
        records.append(projections)
    plan = {"path": str(path), "records": records}
    with path.open("rb") as f:
        def bf16(key):
            t = h[key]
            require(t["dtype"] == "BF16", key)
            a, b = t["data_offsets"]
            data = read_at(f, origin + a, b - a)
            values = np.frombuffer(data, ml_dtypes.bfloat16).astype("f").reshape(t["shape"])
            require(np.isfinite(values).all() and values.any(), key)
            return values
        # Every non-routed layer-0 tensor, plus the first full-attention indexer.
        for key in h:
            if key.startswith(L0) and ".mlp.experts." not in key:
                bf16(key)
        for key, shape in [("index_qk_proj", (640, 2048)), ("k_layernorm", (128,)),
                           ("q_layernorm", (128,))]:
            require(bf16("model.language_model.layers.3.self_attn.indexer." + key + ".weight").shape
                    == shape, "Indexer mismatch")
        for side in ("attn", "mlp"):
            for key, shape in [("block_inject_weight", [4, 8192]), ("hc_norm", [8192]),
                               ("input_mix_weight_down", [256, 8192]), ("input_mix_weight_up", [8192, 256])]:
                require(h[f"{L0}{side}_hyper_connection.{key}.weight"]["shape"] == shape, "HC mismatch")
        rng = np.random.default_rng(411)
        x = rng.uniform(-1, 1, 8192).astype("<f4")
        gate = bf16(L0 + "mlp.gate.weight")
        plan["gate_offset"] = origin + h[L0 + "mlp.gate.weight"]["data_offsets"][0]
        logits = gate.astype("d") @ x[:2048].astype("d")
        ranks = np.argsort(-logits, kind="stable")[:8]
        probs = np.exp(logits[ranks] - logits[ranks[0]])
        norm = bf16(L0 + "attn_hyper_connection.hc_norm.weight")
        # Explicit zero offset smoke. This does not infer a trained HC equation.
        normalized = x.astype("d") * norm / np.sqrt(np.mean(x.astype("d")**2) + 1e-6)
        plan.update(x=x.tolist(), norm=norm.tolist(), normalized=normalized.tolist(),
                    logits=logits.astype("f").tolist(), ids=ranks.tolist(), scores=(probs/probs.sum()).tolist())
        # Compare actual routed expert selected by the real router. The CPU
        # oracle sees raw file bytes, independent of cache packing and CUDA.
        plan["matmul"] = []
        trace = os.environ.get("BLACKWELL_Q4_TRACE") == "1"
        chain = os.environ.get("BLACKWELL_Q4_CHAIN") == "1"
        require(not (trace and chain), "Select isolated or connected replay separately")
        if chain:
            plan["chain"] = []
        for expert in (ranks if trace or chain else ranks[:1]):
            first = 3 * int(expert)
            blobs = {Path(tag).stem.split("-")[-1]: read_at(f, offset, length)
                     for tag, _, offset, length in runs[first:first+3]}
            if trace or expert == ranks[0]:
                plan["matmul"].extend(dots(x, blobs))
            if chain:
                plan["chain"].extend(expert_chain(x[:2048], blobs))
    print("Layer 0 router IDs", plan["ids"], "and 256 complete records")
    return plan


def ple(index, path, origin, h):
    scale = h[PLE + "weight_scale"]
    require((scale["dtype"], scale["shape"]) == ("F32", [1]), "PLE scale")
    plan = {"path": str(path), "parts": [], "rows": []}
    with path.open("rb") as f:
        value = float(np.frombuffer(read_at(f, origin + scale["data_offsets"][0], 4), "<f4")[0])
        require(np.isfinite(value) and value > 0, "Invalid PLE scale")
        plan["scale"] = value
        for part in range(128):
            t = h[PLE + f"shard_{part}.weight"]
            require((t["dtype"], t["shape"]) == ("F8_E4M3", [1250028, 128]), "PLE part")
            lo, hi = t["data_offsets"]
            plan["parts"].append([origin + lo, hi - lo])
            if part not in (0, 1, 63, 127):
                continue
            for row in (0, 625014, 1250027):
                pos = origin + lo + row * 128
                delta = pos % mmap.ALLOCATIONGRANULARITY
                with mmap.mmap(f.fileno(), delta + 128, access=mmap.ACCESS_READ, offset=pos-delta) as view:
                    raw = view[delta:delta+128]
                decoded = np.frombuffer(raw, ml_dtypes.float8_e4m3fn).astype("f") * np.float32(value)
                require(np.isfinite(decoded).all(), "Nonfinite PLE value")
                plan["rows"].append([part, row, list(raw), decoded.tolist()])
    print("PLE 128 parts, 12 mapped rows, global scale", value)
    return plan


def complete():
    state, root = manifest()
    pins = {k: v for k, v in PINS["files"].items() if k.endswith(".safetensors")}
    require(state["stage"] == "stage3_complete" and state["remaining_shards"] == []
            and state["progress"] is None and set(state["shard_inventory"]) == set(pins),
            "Checkpoint acquisition incomplete")
    for name, pin in pins.items():
        expected = {"bytes": pin["bytes"], "sha256": pin["etag"]}
        require(state["shard_inventory"][name] == expected and
                state["files"][name] == dict(expected, hf_etag=pin["etag"]), name)
    for name, row in state["files"].items():
        if name not in pins:
            path = (root / name).resolve()
            require(path.is_relative_to(root), "Metadata escaped model root")
            verified(path, row["bytes"], row["sha256"])
    return root, *audit(root)


def read_expert(root, index, headers, layer, expert):
    records = []
    planes = {"packed": bytearray(), "scales": bytearray(), "scalars": bytearray()}
    for proj in ("down", "gate", "up"):
        prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj."
        name = index[prefix + "weight"]
        origin, h = headers[name]
        offsets = []
        with (root / name).open("rb") as f:
            for field, plane in (("weight", "packed"), ("weight_scale", "scales"),
                                 ("input_scale", "scalars"), ("weight_scale_2", "scalars")):
                key = prefix + field
                require(index[key] == name, f"Split inside projection: {key}")
                lo, hi = h[key]["data_offsets"]
                offsets.append(origin + lo)
                planes[plane].extend(read_at(f, origin + lo, hi - lo))
        records.append(dict(path=str(root / name), offsets=offsets))
    return records, planes


def cross_shard(samples):
    root, index, headers = complete()
    x = np.random.default_rng(411).uniform(-1, 1, 8192).astype("<f4")
    cases = []
    for layer, expert in samples:
        records, planes = read_expert(root, index, headers, layer, expert)
        print("Expert", layer, expert, [Path(r["path"]).name for r in records])
        case = dict(layer=layer, expert=expert, records=records, matmul=dots(x, planes))
        if os.environ.get("BLACKWELL_Q4_CPU") == "1":
            activation = x[:2048].copy()
            if layer == 1:
                activation.fill(0)
            elif layer == 3:
                activation[::2] = -0.
                activation[1::4] = 0.
            elif layer == 20:
                activation = np.random.default_rng(411).normal(0, .05, 2048).astype("f")
            cpu = expert_chain(activation, planes, include_product=True)
            g = np.frombuffer(planes["scalars"], "<f4")[2]
            local, codes, restored = quantize(activation.reshape(-1, 16), g)
            case.update(activation=activation.tolist(), cpu=cpu,
                        local=local.view("u1").tolist(), codes=codes.ravel().tolist(),
                        restored=restored.ravel().tolist())
        cases.append(case)
    return dict(x=x.tolist(), cases=cases)


def dots(x, planes):
    rows = []
    for k, data in zip((512, 2048, 2048), decode(planes), strict=True):
        w = np.frombuffer(data, "<f4").reshape(-1, k)
        y = x[:3*k].reshape(3, k).astype("d") @ w.astype("d").T
        rows.append(y.flatten().tolist())
    return rows


def run_case(mode, plan, exe):
    base = GOLDEN / "dumps/qwen4/stage"
    base.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        data = Path(tmp) / "probe.json"
        xml = Path(tmp) / "results.xml"
        data.write_text(json.dumps(plan, allow_nan=False, separators=(",", ":")))
        require(data.stat().st_size < 2 << 20, "Probe too large")
        env = dict(os.environ, BLACKWELL_Q4_STAGE=str(data))
        subprocess.run([exe, "--gtest_filter=Q4Stage." + mode, f"--gtest_output=xml:{xml}"],
                       env=env, check=True, timeout=120)
        cases = list(ET.parse(xml).iter("testcase"))
        require(len(cases) == 1 and cases[0].get("result") == "completed" and
                cases[0].get("name") == mode, "Missing or skipped staged case")
        if mode == "CrossShard" and os.environ.get("BLACKWELL_Q4_CPU") == "1":
            require(any(p.get("name") == "cpu_probe" and p.get("value") == mode
                        for p in cases[0].iter("property")), "Missing CrossShard CPU verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*SHARDS, "Both", "Integrity", "CrossShard"], default="Both")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--rehash", action="store_true", help="Stream the finalized shard SHA-256 again")
    parser.add_argument("--expert", nargs=2, type=int, action="append", metavar=("LAYER", "ID"))
    args = parser.parse_args()
    cpu = os.environ.get("BLACKWELL_Q4_CPU", "0")
    if cpu not in ("0", "1") or (cpu == "1" and args.stage != "CrossShard"):
        parser.error("BLACKWELL_Q4_CPU=1 is only supported with --stage CrossShard (verification only)")
    if args.expert and args.stage != "CrossShard":
        parser.error("--expert requires CrossShard")
    if args.stage == "Integrity":
        complete()
        return
    if not args.exe:
        parser.error("--exe required for operator checks")
    if args.stage == "CrossShard":
        samples = args.expert or [(0, 253), (1, 0), (3, 7), (20, 127), (33, 48), (39, 255)]
        require(len(samples) <= 6 and all(0 <= l < 40 and 0 <= e < 256 for l, e in samples),
                "Expected up to six valid layer/expert pairs including a split")
        run_case(args.stage, cross_shard(samples), args.exe)
        return
    for mode in SHARDS if args.stage == "Both" else [args.stage]:
        plan = (layer0 if mode == "Layer0" else ple)(*checkpoint(mode, args.rehash))
        run_case(mode, plan, args.exe)


if __name__ == "__main__":
    main()

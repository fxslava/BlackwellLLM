"""Independent offline Qwen4 BF16 + native SM120 NVFP4 comparison in Golden."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch
import transformers
from torch import nn
from torch.nn.functional import scaled_mm, ScalingType, SwizzleType
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextConfig, Qwen4MoeTextModel, Qwen4MoeTextRotaryEmbedding,
)

from check_q4_stage import complete, quantize, read_expert
from q4_layout import REV, require
from q4_generation import kv_mode, MODES, OUT, TASKS, read_trace, result_dir, row_error, scores

CAPTURE = OUT / "q4-native.npz"
TEXT = "model.language_model."
FP8 = torch.float8_e4m3fn
FP4 = torch.float4_e2m1fn_x2
BF = torch.bfloat16


def blocked(scales):
    # cuBLAS 128-row by four-scale tiles. Within a tile, consecutive
    # groups of four bytes come from rows i, i+32, i+64, i+96.
    rows, cols = scales.shape
    return scales.reshape(rows//128, 4, 32, cols//4, 4).permute(0, 3, 2, 1, 4).contiguous().view(-1)


def matmul(a, b, sa, sb, ga, gb):
    recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
    order = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]
    return scaled_mm(a.view(FP4), b.view(FP4).T, [blocked(sa), ga], recipe,
                     [blocked(sb), gb], recipe, order, order, output_dtype=BF)


def check_layout():
    # Powers of two, nonuniform scales and disjoint nibble positions.
    i = torch.arange(128, device="cuda")
    x = torch.zeros(128, 64, dtype=torch.uint8, device="cuda")
    x[i, i//2] = torch.where(i%2 == 0, 2, 32).byte()
    w = torch.full_like(x, 0x42)
    a = (1 + (i[:, None] + i[:8]) % 4).float()
    b = (1 + (i[:, None] // 4 + i[:8] // 2) % 4).float()
    g = torch.tensor([.5], device="cuda")
    expected = (1 + i%2)[:, None] * a[i, i//16, None] * b[:, i//16].T * .25
    require(torch.equal(matmul(x, w, a.to(FP8), b.to(FP8), g, g), expected.to(BF)), "NVFP4 layout")


class Experts(nn.Module):
    """Only materialize selected records. Keep upstream router and weighted BF16 join."""
    def __init__(self, source, layer):
        super().__init__()
        self.source = source
        self.layer = layer

    def forward(self, hidden_states, top_k_index, top_k_weights):
        routes = top_k_index.cpu().numpy()
        result = torch.zeros_like(hidden_states)
        for expert in np.unique(routes):
            _, record = read_expert(*self.source, self.layer, int(expert))
            pos, rank = torch.where(top_k_index == int(expert))
            packed = torch.frombuffer(record["packed"], dtype=torch.uint8).cuda().view(3, -1)
            local = torch.frombuffer(record["scales"], dtype=FP8).cuda().view(3, -1)
            factors = np.frombuffer(record["scalars"], "<f4").reshape(3, 2)
            scales = torch.tensor(factors, device="cuda")

            def project(p, x):
                m, k = x.shape
                # Padded rows are discarded before any nonlinear operation.
                blocks, codes, _ = quantize(x.float().cpu().numpy().reshape(-1, 16), factors[p, 0])
                pa = torch.zeros(128, k//2, device="cuda", dtype=torch.uint8)
                sa = torch.zeros(128, k//16, device="cuda", dtype=torch.uint8)
                pa[:m].copy_(torch.from_numpy(codes.reshape(m, -1)))
                sa[:m].copy_(torch.from_numpy(blocks.view("u1").reshape(m, -1)))
                return matmul(pa, packed[p].view(-1, k//2), sa.view(FP8), local[p].view(-1, k//16),
                              scales[p, :1], scales[p, 1:])[:m]

            x = hidden_states[pos]
            down = project(0, nn.functional.silu(project(1, x)) * project(2, x))
            result.index_add_(0, pos, (down * top_k_weights[pos, rank, None]).to(BF))
        return result


class NgramRows(nn.Module):
    def __init__(self, files, index):
        super().__init__()
        self.files, self.index = files, index
        self.prefix = TEXT + "layers.1.ple.ple_embedding.ngram_embedding."
        key = self.prefix + "weight_scale"
        self.weight = files[index[key]].get_tensor(key).cuda().float()

    def forward(self, ids):
        def row(index):
            shard, offset = divmod(index, 1250028)
            key = self.prefix + f"shard_{shard}.weight"
            return self.files[self.index[key]].get_slice(key)[offset:offset+1]
        rows = torch.cat([row(i) for i in ids.flatten().tolist()])
        return (rows.cuda().float() * self.weight).to(BF).view(*ids.shape, 128)


def load(stack, source):
    root, index, headers = source
    config = Qwen4MoeTextConfig.from_dict(json.loads((root / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeTextModel(config)
    files = {f: stack.enter_context(safe_open(str(root / f), framework="pt")) for f in headers}
    for i, layer in enumerate(model.layers):
        layer.mlp.experts = Experts(source, i)
    model.layers[1].ple.ple_embedding.ngram_embedding = NgramRows(files, index)
    model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config).cuda()
    for name, old in list(model.named_parameters()) + list(model.named_buffers()):
        if not old.is_meta:
            continue
        key = TEXT + name
        tensor = files[index[key]].get_tensor(key)
        require(tensor.shape == old.shape and tensor.dtype == (BF if old.is_floating_point() else old.dtype), key)
        parent, attr = name.rsplit(".", 1)
        value = tensor.cuda()
        if isinstance(old, nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(model.get_submodule(parent), attr, value)
    head = files[index["lm_head.weight"]].get_tensor("lm_head.weight").cuda()
    require(all(t.is_cuda for t in (*model.parameters(), *model.buffers())), "Incomplete model")
    require(head.dtype == BF and head.shape == (248320, 2048), "LM head")
    return model.eval(), head


def validate(rows, n):
    def matrix(key, width):
        x = rows[key]
        require(x.shape == (n, width) and np.isfinite(x).all(), key)
        return x

    matrix("hidden", 2048)
    matrix("logits", 248320)
    for i in range(40):
        matrix(f"{i}output", 8192)
        matrix(f"{i}router", 256)
        ids = matrix(f"{i}ids", 8)
        require(ids.min() >= 0 and ids.max() < 256 and (np.diff(np.sort(ids)) > 0).all(), "Routes")
        weights = matrix(f"{i}scores", 8)
        # One BF16 rounding of normalized scores. Comparison uses the frozen FP32 gate.
        require(weights.min() >= 0 and abs(weights.sum(1) - 1).max() <= 2**-8, "Router mass")
        if i % 4 == 3:
            index = matrix(f"{i}index_ids", 2051)
            for t, row in enumerate(index):
                require(row.min() >= -1 and np.array_equal(np.sort(row[row >= 0]), np.arange(t+1)),
                        f"Causal index {t}/{i}")


def trace_hooks(model, chunks):
    def save(key, value):
        chunks[key].append(value.cpu().numpy())

    def norm_boundary(layer, args, output):
        from q4_decoder import Ordered
        from q4_semantics import norm
        if chunks or args[0].shape[1] == 1:
            return
        x = args[0][0, 0].float().cpu().numpy().reshape(4, 2048)
        weight = layer.weight.float().cpu().numpy().reshape(x.shape)
        native = output[0, 0].float().cpu().numpy().reshape(x.shape)
        require(output.dtype == BF and np.array_equal(x, np.broadcast_to(x[0], x.shape)), "HC input")
        for name, reference in (("ordered", Ordered.norm), ("numpy", norm)):
            print("t0/L0 attention HC norm vs", name, row_error(native.ravel(), reference(x, weight).ravel(), "norm"))

    model.layers[0].attn_hyper_connection.hc_norm.register_forward_hook(norm_boundary)

    def capture(layer, args, output):
        save(f"{layer.mlp.experts.layer}output", output[0].float())

    def router(i, output):
        logits, weights, indices = output
        save(f"{i}router", logits.float())
        save(f"{i}scores", weights.float())
        save(f"{i}ids", indices.int())

    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(capture)
        layer.mlp.gate.register_forward_hook(lambda m, args, y, i=i: router(i, y))
        if hasattr(layer, "self_attn"):
            layer.self_attn.indexer.register_forward_hook(
                lambda m, args, y, i=i: save(f"{i}index_ids", y[0].int()))


@torch.inference_mode()
def run(cases):
    check_layout()
    print("Native NVFP4 layout verified", torch.__version__, transformers.__version__, torch.cuda.get_device_name())
    with ExitStack() as stack:
        model, head = load(stack, complete())
        chunks = defaultdict(list)
        trace_hooks(model, chunks)
        targets = []
        for case in cases:
            print("Case", case["name"])
            chunks.clear()
            cache = None
            ids = case["prompt"] + case["target"][:-1]
            require(len(ids) <= 128, "Native short probe only")
            position = 0
            for batch in [case["prompt"]] + [[t] for t in case["target"][:-1]]:
                out = model(input_ids=torch.tensor([batch], device="cuda"), use_cache=True, cache=cache)
                position += len(batch)
                cache = out.cache
                require(cache.get_seq_length() == position, "Cache length")
                hidden = out.last_hidden_state[0]
                require(hidden.dtype == BF, "Hidden precision")
                chunks["hidden"].append(hidden.float().cpu().numpy())
                chunks["logits"].append(nn.functional.linear(hidden, head).float().cpu().numpy())
            rows = {k: np.concatenate(v) for k, v in chunks.items()}
            validate(rows, len(ids))
            if not targets:
                first = rows
            targets.append(rows["logits"][-len(case["target"]):].copy())
            print(case["name"], targets[-1].argmax(1))
        np.savez(CAPTURE, **first, cases=json.dumps(cases), revision=REV, targets=np.concatenate(targets))


def compare(cases, bf16=False):
    results = result_dir(bf16)
    with np.load(CAPTURE) as archive:
        ref = dict(archive)
    require(str(ref["revision"]) == REV and json.loads(str(ref["cases"])) == cases, "Wrong native inputs")
    n = len(cases[0]["prompt"]) + len(cases[0]["target"]) - 1
    validate(ref, n)
    targets = [i for c in cases for i in c["target"]]
    baseline = ref["targets"]
    require(baseline.shape == (len(targets), 248320) and
            np.array_equal(baseline[:len(cases[0]["target"])], ref["logits"][-len(cases[0]["target"]):]),
            "Target rows")
    summary = {"native": scores(baseline, targets, baseline)}
    manifest = OUT / "generation.json"
    expected = [c["name"] for c in json.loads(manifest.read_text("utf8"))["cases"]] + ["p64"]
    cutoff = max(manifest.stat().st_mtime_ns, Path(__file__).with_name("q4_decoder.py").stat().st_mtime_ns)
    require(CAPTURE.stat().st_mtime_ns >= max(cutoff, Path(__file__).stat().st_mtime_ns,
            Path(__file__).with_name("check_q4_stage.py").stat().st_mtime_ns), "Stale native reference")
    independent = OUT / "rel-independent.npz"
    require(independent.stat().st_mtime_ns >= cutoff, "Stale independent capture")
    with np.load(independent) as data:
        require(data["tokens"].tolist() == cases[0]["prompt"] + cases[0]["target"][:-1], "Different inputs")
        a, b = ref["0router"][0], data["0router"][0]
        i = int(np.argmax(abs(a-b)))
        summary["reference_comparison"] = dict(
            t0_l0_router=[i, float(a[i]), float(b[i])],
            native_ids=ref["0ids"][0].tolist(), numpy_ids=data["0ids"][0].tolist())
    for mode in MODES:
        path = results / f"generation-{mode}"
        require(all(path.with_suffix(s).stat().st_mtime_ns >= cutoff for s in (".trace", ".f32", ".json")),
                "Stale engine capture")
        run = json.loads(path.with_suffix(".json").read_text())
        require(run.get("kv", "legacy") == kv_mode() and run["arithmetic"] == ("bf16" if bf16 else "ordered") and
                run["revision"] == REV and run["policy"] == mode and
                [r["name"] for r in run["runs"]] == expected, "Wrong engine run")
        log = results / f"rel-sig-{mode}.log"
        require(log.stat().st_mtime_ns >= path.with_suffix(".json").stat().st_mtime_ns and
                "[  PASSED  ] 1 test" in log.read_text(errors="replace"), f"Unpaired or failed {mode}")
        logits = np.fromfile(path.with_suffix(".f32"), "<f4").reshape(-1, 248320)
        summary[mode] = scores(logits, targets, baseline)
        errors = [(i, error) for i, (a, r) in enumerate(zip(logits, baseline, strict=True))
                  if (error := row_error(a, r, "logits"))]
        summary[mode]["failed_rows"] = len(errors)
        summary[mode]["first_row_error"] = errors[0] if errors else None
        summary[mode]["first"] = read_trace(path.with_suffix(".trace"), ref, n)
    (results / "native-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    if any(summary[m]["first"] or summary[m]["failed_rows"] or summary[m]["top8"] != len(targets) for m in MODES):
        raise SystemExit(f"NO-GO: see {results / 'native-summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "compare"))
    parser.add_argument("--bf16", action="store_true", help="Compare the BF16 engine captures")
    args = parser.parse_args()
    plan = json.loads((OUT / "generation.json").read_text("utf8"))
    cases = [c for c in plan["cases"] if "target" in c]
    require(plan["revision"] == REV and [c["name"] for c in cases] == [t[0] for t in TASKS], "Wrong suite")
    if args.action == "run":
        run(cases)
    else:
        compare(cases, args.bf16)

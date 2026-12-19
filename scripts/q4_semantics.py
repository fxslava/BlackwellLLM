"""Independent, offline Q4 operator oracles. No model initialization or remote code.

See Transformers modeling_qwen4_moe.py (SHA256
9ff17dd92320b081b148e2352faa71d75ced1ae7f091bd5929bbba84869bc947)
and NVIDIA ModelOpt nvfp4_tensor.py (SHA256
471ccaba79b27b9df0dc52b65a98430657d4e69e9cec7487470ff80edd4f846c).
"""
import argparse
import os
import json
from pathlib import Path
import subprocess
import tempfile

import ml_dtypes as ml
import numpy as np

from check_q4_stage import GOLDEN, L0, checkpoint, quantize, manifest, ple, read_at, run_case
from q4_layout import PINS, digest, validate_header, REV, require, verified

SEED = 417


def tensor(file, origin, header, key, shape, dtype="BF16"):
    t = header[key]
    require((t["dtype"], t["shape"]) == (dtype, shape), key)
    lo, hi = t["data_offsets"]
    kind = {"BF16": ml.bfloat16, "I64": "<i8", "F32": "<f4"}[dtype]
    data = np.frombuffer(read_at(file, origin + lo, hi - lo), kind).reshape(shape)
    require(np.isfinite(data).all(), key)
    return data.astype("f") if dtype == "BF16" else data


def norm(x, weight):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6) * (1 + weight)


def sigmoid(x):
    with np.errstate(over='ignore'):  # sigmoid saturates to zero
        return 1 / (1 + np.exp(-x))


def hc_reference(file, origin, header, prefix, x, *, collapse=False, math=None):
    offsets = {}

    def weight(name, shape):
        key = prefix + name + ".weight"
        offsets[name] = origin + header[key]["data_offsets"][0]
        return tensor(file, origin, header, key, shape)

    normalize = norm if math is None else math.norm
    project = (lambda a, w: a @ w.T) if math is None else math.dot
    sig = sigmoid if math is None else math.sig
    z = normalize(x, weight("hc_norm", [8192]).reshape(4, 2048)).reshape(len(x), 8192)
    d = project(z, weight("input_mix_weight_down", [256, 8192])) / 4
    low = d * sig(d)
    high = project(low, weight("input_mix_weight_up", [8192, 256]))
    if math is None:
        mixed = (sigmoid(high) * z).reshape(x.shape).mean(axis=1)
    else:
        # Round once per stream contribution, then average the completed sum.
        gates = sig(high).reshape(x.shape)
        mixed = np.zeros_like(x[:, 0])
        for s in range(4):
            mixed = math.fma(gates[:, s], z.reshape(x.shape)[:, s], mixed)
        mixed *= np.float32(.25)
    plan = dict(weights=file.name, offsets=offsets, x=x, z=z, low=low, high=high, mixed=mixed)
    if not collapse:
        inject = 2 * sig(project(z, weight("block_inject_weight", [4, 8192])) / 4)
        plan["inject"] = inject
    return plan


def hyper(file, origin, header, rng):
    # Qwen4MoeTextGatedResidual and the decoder's post-block injection.
    x = rng.uniform(-1, 1, (2, 4, 2048)).astype("f")
    block = rng.uniform(-1, 1, (2, 2048)).astype("f")
    for branch in ("attn", "mlp"):
        plan = hc_reference(file, origin, header, L0 + branch + "_hyper_connection.", x)
        yield dict(plan, block=block, joined=x + plan["inject"][:, :, None] * block[:, None, :])
    state, root = manifest()
    name = "model-00004-of-00004.safetensors"
    pin = PINS["files"][name]
    require(state["files"][name]["sha256"] == pin["etag"] and (root/name).stat().st_size == pin["bytes"],
            "Missing final HC weights")
    info = PINS["files"]["model.safetensors.index.json"]
    index = json.loads(verified(root/"model.safetensors.index.json", info["bytes"], info["sha256"]))["weight_map"]
    with (root/name).open("rb") as f:
        raw = f.read(pin["read"])
        require(digest(raw) == pin["sha256"], "Unexpected final shard header")
        start, h = validate_header(name, raw, pin["bytes"], index)
        yield hc_reference(f, start, h, "model.language_model.hyper_connection_mixer.", x, collapse=True)


def activation(file, origin, header, rng):
    # NVFP4QTensor.quantize portable path, using the calibrated scalar.
    for proj, k in (("down", 512), ("gate", 2048), ("up", 2048)):
        prefix = L0 + "mlp.experts.253." + proj + "_proj."
        g = tensor(file, origin, header, prefix + "input_scale", [], "F32")[()]
        require(g > 0, prefix)
        x = rng.uniform(-1, 1, (3, k // 16, 16)).astype("f")
        x[0, 0] = -0.
        x[0, 1] *= 1e-6
        x[0, 2] *= 128
        local, packed, restored = quantize(x, g)
        print(prefix, "M=3 K=", k, "global=", g, flush=True)
        yield dict(x=x.ravel().tolist(), k=k, scale=float(g), local=local.view("u1").ravel().tolist(),
                   packed=packed.ravel().tolist(), restored=restored.ravel().tolist())


def ngram(file, origin, header, rng):
    from tokenizers import Tokenizer
    state, root = manifest()
    name = "tokenizer-compat/tokenizer.json"
    meta = state["files"][name]
    tokenizer = Tokenizer.from_str(verified(root/name, meta["bytes"], meta["sha256"]).decode())
    eos = 248044
    ids = tokenizer.encode("Qwen4, привет!\n你好").ids + [eos] + tokenizer.encode("after EOS").ids
    x = rng.uniform(-1, 1, (len(ids), 4, 2048)).astype("f")
    yield ple_reference(file, origin, header, ids, x)


def ple_reference(file, origin, header, ids, x, math=None):
    eos = 248044
    prefix = "model.language_model.layers.1.ple.ple_embedding."

    def parameters(key, size):
        return tensor(file, origin, header, prefix + key, [size], "I64")

    mult = parameters("layer_multipliers", 3)
    sizes = parameters("ngram_heads_vocab_sizes", 16)
    offsets = parameters("ngram_heads_offsets", 16)
    require(np.array_equal(offsets, np.cumsum(sizes) - sizes) and sizes.sum() <= 128*1250028, prefix)
    # Qwen4MoeTextNGramEmbedding. Pad to previous EOS for each missing predecessor.
    history = [eos, eos]
    hashes = []
    for token in ids:
        a, b, c = mult * [token, *history]
        hashes.append((np.repeat([a ^ b, a ^ b ^ c], 8) % sizes + offsets).tolist())
        history = [eos, eos] if token == eos else [token, history[0]]
    plan = ple(*checkpoint("Ple", False))
    del plan["rows"]
    with Path(plan["path"]).open("rb") as table:
        values = bytearray()
        for row in np.ravel(hashes):
            part, pos = divmod(int(row), 1250028)
            values.extend(read_at(table, plan["parts"][part][0] + pos * 128, 128))
    emb = np.frombuffer(values, ml.float8_e4m3fn).astype("f") * np.float32(plan["scale"])
    require(np.isfinite(emb).all(), "PLE embedding")
    print(prefix, "tokens", ids, "heads=16 width=128", flush=True)
    # Trained key/value projections, per-stream gate, and width-4 depthwise
    # causal convolution with dilation 3, including the last nine state rows.
    weight_offsets = {}
    def weight(name, shape):
        key = "model.language_model.layers.1.ple." + name + ".weight"
        weight_offsets[name] = origin + header[key]["data_offsets"][0]
        return tensor(file, origin, header, key, shape)

    def normalize(x, name):
        rms = norm if math is None else math.norm
        return rms(x.reshape(-1, 4, 2048), weight(name, [8192]).reshape(4, 2048))

    project = (lambda a, w: a @ w.T) if math is None else math.dot
    emb = emb.reshape(-1, 2048)
    key = normalize(project(emb, weight("key_proj", [8192, 2048])), "norm_key")
    value = project(emb, weight("value_proj", [2048, 2048]))
    query = normalize(x, "norm_query")
    if math is None:
        dot = (key * query).sum(axis=-1, keepdims=True) / np.float32(np.sqrt(2048))
    else:
        dot = math.warp(key, query)[..., None] * np.float32(1 / np.sqrt(2048))
    sig = sigmoid if math is None else math.sig
    sqrt = np.sqrt if math is None else math.sqrt
    gate = sig(np.sign(dot) * sqrt(np.maximum(abs(dot), 1e-6)))
    gated = gate * value[:, None]
    normalized = normalize(gated, "norm_conv")
    padded = np.pad(normalized, ((9, 0), (0, 0), (0, 0)))
    taps = weight("conv1d", [8192, 1, 4]).reshape(4, 2048, 4)
    if math is None:
        conv = sum(padded[i:i+len(ids)] * taps[..., i//3] for i in range(0, 10, 3))
        y = x + (gated + conv * sigmoid(conv))
    else:
        conv = np.zeros_like(gated)
        for j in range(4):
            conv = math.fma(padded[3*j:3*j+len(ids)], taps[..., j], conv)
        y = x + math.fma(conv, math.sig(conv), gated)
    return dict(plan, ids=ids, mult=mult.tolist(), sizes=sizes.tolist(), head_offsets=offsets.tolist(),
               hashes=hashes, embedding=emb, weights=file.name, offsets=weight_offsets,
               x=x, key=key, value=value, query=query, gated=gated, normalized=normalized,
               y=y, next_history=padded[-9:])


def bf16(x):
    return x.astype(ml.bfloat16).astype("f")


def rotate(x, positions, *, native=False):
    freq = 1 / np.float_power(1e7, np.arange(32) / 32).astype("f")
    angles = positions.astype("f")[:, None, None] * freq
    a, b = x[..., :32], x[..., 32:64]
    c, s = np.cos(angles), np.sin(angles)
    if native:
        c, s = bf16(c), bf16(s)
        return np.concatenate([bf16(bf16(a*c) - bf16(b*s)), bf16(bf16(b*c) + bf16(a*s)), x[..., 64:]], axis=-1)
    return np.concatenate([a*c - b*s, b*c + a*s, x[..., 64:]], axis=-1)


def select_groups(q, keys, end):
    scores = np.maximum(q[end-1] @ keys.T, 0).sum(axis=0) / np.float32(np.sqrt(128))
    groups = np.argsort(-scores, kind="stable")[:512]
    indices = np.full(2051, -1, dtype=np.int32)
    indices[:4*len(groups)] = (4*groups[:, None] + np.arange(4)).ravel()
    indices[2048:2048+end%4] = np.arange(4*(end//4), end)
    valid = indices[indices >= 0]
    require(len(np.unique(valid)) == min(end//4, 512)*4 + end%4 and (valid < end).all(), "Causality")
    return indices


def indexer(file, origin, header, rng):
    # Qwen4MoeTextQSAIndexer, single unpadded sequence. Probe the transition
    # to 513 complete groups without materializing a quadratic attention mask.
    prefix = "model.language_model.layers.3.self_attn.indexer."
    projection = tensor(file, origin, header, prefix + "index_qk_proj.weight", [640, 2048])
    qw = tensor(file, origin, header, prefix + "q_layernorm.weight", [128])
    kw = tensor(file, origin, header, prefix + "k_layernorm.weight", [128])
    x = rng.uniform(-1, 1, (2055, 2048)).astype("f")
    projected = (x @ projection.T).reshape(-1, 5, 128)
    q = rotate(norm(projected[:, :4], qw), np.arange(len(x)))
    raw = projected[:, 4]

    def compress(keys, start):
        means = keys.reshape(-1, 4, 128).mean(axis=1)
        return rotate(norm(means, kw)[:, None], np.arange(start, start + len(keys), 4))[:, 0]

    # Compare cached ragged chunks (tail carried over) against fresh prefixes.
    cached, tail = raw[:0], raw[:0]
    start = 0
    probes = [1, 3, 4, 5, *range(2047, 2056)]
    expected = []
    for end in probes:
        window = np.concatenate((tail, raw[start:end]))
        count = len(window)//4*4
        cached = np.concatenate((cached, compress(window[:count], 4*len(cached))))
        tail = window[count:]
        fresh = compress(raw[:end//4*4], 0)
        np.testing.assert_array_equal(tail, raw[end//4*4:end])
        np.testing.assert_array_equal(cached, fresh)
        np.testing.assert_array_equal(select_groups(q, cached, end), select_groups(q, fresh, end))
        expected.append(select_groups(q, fresh, end))
        start = end
    print(prefix, "T=2055 H=2048 FP32 ragged vs fresh exact keys, tails, selections at lengths", probes)


    # Independent native indexer oracle at the projected-row boundary.
    # Mean in FP32, round before normalization, then round the weighted norm,
    # phases, both rotary products and the sum. Group scores stay FP32.
    projected_b = bf16(projected)
    query_b = rotate(bf16(norm(projected_b[:, :4], qw)), np.arange(len(x)), native=True)
    raw_b = projected_b[:4*len(cached), 4].reshape(-1, 4, 128)
    pooled_b = bf16(raw_b.mean(axis=1))
    keys_b = rotate(bf16(norm(pooled_b, kw))[:, None], np.arange(0, 4*len(cached), 4), native=True)[:, 0]
    expected_b = np.stack([select_groups(query_b, keys_b[:end//4], end) for end in probes])

    # Qwen4MoeTextAttention before the output gate. Compute only probe
    # queries against all physical KV rows, selecting the CPU causal mask.
    attention = prefix.removesuffix("indexer.")
    def weight(name, shape):
        return tensor(file, origin, header, attention + name + ".weight", shape)

    positions = np.array(probes) - 1
    qa = (x[positions] @ weight("q_proj", [8192, 2048]).T).reshape(-1, 16, 512)[..., :256]
    qa = rotate(norm(qa, weight("q_norm", [256])), positions)
    ka = (x @ weight("k_proj", [512, 2048]).T).reshape(-1, 2, 256)
    ka = rotate(norm(ka, weight("k_norm", [256])), np.arange(len(x)))
    va = (x @ weight("v_proj", [512, 2048]).T).reshape(-1, 2, 256)
    attended = np.empty_like(qa)
    for t, ids in enumerate(expected):
        rows = np.sort(ids[ids >= 0])
        for h in range(16):
            logits = ka[rows, h//8] @ qa[t, h] / 16
            probs = np.exp(logits - logits.max())
            attended[t, h] = (probs / probs.sum()) @ va[rows, h//8]
    scores = np.maximum(q[positions] @ cached.T, 0).sum(axis=1) / np.float32(np.sqrt(128))
    scores_b = np.maximum(query_b[positions] @ keys_b.T, 0).sum(axis=1) / np.float32(np.sqrt(128))
    hidden = np.arange(len(cached)) >= (positions[:, None] + 1)//4
    scores[hidden] = 0
    scores_b[hidden] = 0
    offsets = {n: origin + header[prefix + n + ".weight"]["data_offsets"][0]
               for n in ("q_layernorm", "k_layernorm")}
    yield dict(weights=file.name, offsets=offsets, projected=projected, queries=q, keys=cached,
               probes=probes, expected=np.stack(expected), scores=scores, qa=qa, ka=ka, va=va,
               attended=attended, projected_b=projected_b, expected_b=expected_b, scores_b=scores_b)


def engine_root(legacy):
    """Allow a paired integration worktree without changing historical defaults."""
    root = os.environ.get("Q4_ENGINE_ROOT")
    return Path(root).resolve(strict=True) if root else GOLDEN.parent / legacy


def revision(root):
    return subprocess.check_output(["git", "describe", "--always", "--dirty", "--abbrev=40"],
                                   cwd=root, text=True).strip()


MODES = {"Hyper": hyper, "Activation": activation, "Ngram": ngram, "Indexer": indexer, "IndexerPerf": indexer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--exe", type=Path, help="Omit only for CPU reference inspection")
    args = parser.parse_args()
    print("engine", revision(engine_root("BlackwellLLM-QSA")), "golden", revision(GOLDEN),
          "model", REV, "seed", SEED, "mode", args.mode, "CPU FP32", "GPU parity" if args.exe else "oracle only",
          "exact codes/IDs/decoded values, selection sets and GPU stable order, relative L2 <1e-5, max <2e-5*peak+1e-6", flush=True)
    _, path, origin, header = checkpoint("Layer0", False)
    with path.open("rb") as file:
        for plan in MODES[args.mode](file, origin, header, np.random.default_rng(SEED)):
            arrays = [v for v in plan.values() if isinstance(v, np.ndarray)]
            require(sum(v.nbytes for v in arrays) <= 64 << 20 and
                    all(v.dtype in ("float32", "int32") and np.isfinite(v).all() for v in arrays),
                    "Invalid reference arrays")
            if args.exe:
                base = GOLDEN / "dumps/qwen4/stage"
                base.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=base) as tmp:
                    for key, value in plan.items():
                        if isinstance(value, np.ndarray):
                            plan[key] = str(Path(tmp) / (key + ".bin"))
                            value.tofile(plan[key])
                    run_case(args.mode, plan, args.exe)
            else:
                print("Reference arrays", {k: v.shape for k, v in plan.items() if isinstance(v, np.ndarray)})


if __name__ == "__main__":
    main()

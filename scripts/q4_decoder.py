"""Independent, uninterrupted Q4 CPU reference and strict per-row trace comparison."""
import argparse
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import time

import ml_dtypes as ml
import numpy as np

from check_q4_stage import GOLDEN, complete, expert_chain, read_at, read_expert
from q4_layout import REV, digest, require
from q4_semantics import hc_reference, norm, ple_reference, revision, rotate, select_groups, sigmoid, tensor

IDS = [9707, 11, 1879, 0]
TEXT = "model.language_model."


def silu(x):
    return x * sigmoid(x)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def linear_attention(x, weight):
    # Gated delta rule, directly evaluating the recurrence from a zero state.
    def project(name):
        return x @ weight("in_proj_" + name + ".weight").T

    decay = np.exp(-np.exp(weight("A_log")) * np.logaddexp(0, project("a") + weight("dt_bias")))
    beta = sigmoid(project("b"))
    z = project("z").reshape(-1, 32, 128)
    taps = weight("conv1d.weight")[:, 0]
    raw = np.pad(project("qkv"), ((3, 0), (0, 0)))
    conv = sum(raw[i:i+len(x)] * taps[:, i] for i in range(4))
    q, k, v = np.split(silu(conv), [2048, 4096], axis=1)

    def prepare(a):
        heads = np.repeat(a.reshape(-1, 16, 128), 2, axis=1)
        return heads / np.sqrt((heads * heads).sum(axis=-1, keepdims=True) + 1e-6)

    q, k = prepare(q) / np.float32(np.sqrt(128)), prepare(k)
    v = v.reshape(-1, 32, 128)
    state = np.zeros((32, 128, 128), "f")
    output = np.empty_like(v)
    for t in range(len(x)):
        state *= decay[t, :, None, None]
        corr = (v[t] - np.einsum("hi,hij->hj", k[t], state)) * beta[t, :, None]
        state += k[t, :, :, None] * corr[:, None, :]
        output[t] = np.einsum("hi,hij->hj", q[t], state)
    normalized = output / np.sqrt((output * output).mean(axis=-1, keepdims=True) + 1e-6)
    y = normalized * weight("norm.weight") * silu(z)
    return y.reshape(len(x), -1) @ weight("out_proj.weight").T


def full_attention(x, weight, trace):
    pos = np.arange(len(x))
    index = (x @ weight("indexer.index_qk_proj.weight").T).reshape(-1, 5, 128)
    iq = rotate(norm(index[:, :4], weight("indexer.q_layernorm.weight")), pos)
    end = len(x) // 4 * 4
    pooled = index[:end, 4].reshape(-1, 4, 128).mean(axis=1)
    ik = rotate(norm(pooled, weight("indexer.k_layernorm.weight"))[:, None], pos[:end:4])[:, 0]
    indices = np.stack([select_groups(iq, ik[:i//4], i) for i in range(1, len(x)+1)])
    trace["index_ids"] = indices
    q_gate = (x @ weight("q_proj.weight").T).reshape(-1, 16, 512)
    q = rotate(norm(q_gate[..., :256], weight("q_norm.weight")), pos)
    k = (x @ weight("k_proj.weight").T).reshape(-1, 2, 256)
    k = rotate(norm(k, weight("k_norm.weight")), pos)
    v = (x @ weight("v_proj.weight").T).reshape(-1, 2, 256)
    y = np.empty_like(q)
    for t, ids in enumerate(indices):
        rows = np.sort(ids[ids >= 0])
        for h in range(16):
            probs = softmax(k[rows, h//8] @ q[t, h] / 16)
            y[t, h] = probs @ v[rows, h//8]
    gated = y * sigmoid(q_gate[..., 256:])
    return gated.reshape(len(x), -1) @ weight("o_proj.weight").T


class Reference:
    def __init__(self, stack):
        self.root, self.index, self.headers = complete()
        self.files = {name: stack.enter_context((self.root / name).open("rb")) for name in self.headers}

    def source(self, key):
        shard = self.index[key]
        return self.files[shard], *self.headers[shard]

    def rows(self, key, start, count):
        file, origin, h = self.source(key)
        t = h[key]
        require(t["dtype"] == "BF16" and t["shape"] == [248320, 2048], key)
        require(0 <= start < start + count <= 248320, key)
        raw = read_at(file, origin + t["data_offsets"][0] + start * 4096, count * 4096)
        return np.frombuffer(raw, ml.bfloat16).astype("f").reshape(count, -1)

    def embed(self):
        emb = np.concatenate([self.rows(TEXT + "embed_tokens.weight", token, 1) for token in IDS])
        return np.repeat(emb[:, None], 4, axis=1)

    def hc(self, prefix, x, collapse=False):
        return hc_reference(*self.source(prefix + "hc_norm.weight"), prefix, x, collapse=collapse)

    def head(self, x):
        hidden = self.hc(TEXT + "hyper_connection_mixer.", x, True)["mixed"]
        logits = np.empty((len(x), 248320), "f")
        for start in range(0, 248320, 4096):
            tile = logits[:, start:start+4096]
            tile[:] = hidden @ self.rows("lm_head.weight", start, tile.shape[1]).T
        return dict(hidden=hidden, logits=logits)

    def layer(self, layer, x):
        prefix = TEXT + f"layers.{layer}."
        trace = dict(input=x)

        def weight(name):
            key = prefix + name
            file, origin, h = self.source(key)
            return tensor(file, origin, h, key, h[key]["shape"])

        if layer == 1:
            source = self.source(prefix + "ple.key_proj.weight")
            x = trace["ple"] = ple_reference(*source, IDS, x)["y"]
        hc = self.hc(prefix + "attn_hyper_connection.", x)
        a = trace["attn_input"] = hc["mixed"]
        if layer % 4 == 3:
            attn = full_attention(a, lambda key: weight("self_attn." + key), trace)
        else:
            attn = linear_attention(a, lambda key: weight("linear_attn." + key))
        trace["attn"] = attn
        x = trace["attn_join"] = x + hc["inject"][:, :, None] * attn[:, None]
        hc = self.hc(prefix + "mlp_hyper_connection.", x)
        b = trace["mlp_input"] = hc["mixed"]
        router = trace["router"] = b @ weight("mlp.gate.weight").T
        ids = trace["ids"] = np.argsort(-router, kind="stable")[:, :8].astype("i")
        selected = np.take_along_axis(softmax(router), ids, axis=1)
        scores = trace["scores"] = selected / selected.sum(axis=1, keepdims=True)
        routed = np.zeros_like(b)
        for t in range(len(b)):
            for rank in np.argsort(ids[t]):
                _, planes = read_expert(self.root, self.index, self.headers, layer, int(ids[t, rank]))
                with redirect_stdout(None):  # Suppress the per-projection range diagnostics.
                    down, _, _ = expert_chain(b[t], planes)
                routed[t] += scores[t, rank] * np.asarray(down, "f")
        trace["routed"] = routed
        gate = b @ weight("mlp.shared_expert.gate_proj.weight").T
        up = b @ weight("mlp.shared_expert.up_proj.weight").T
        shared = (silu(gate) * up) @ weight("mlp.shared_expert.down_proj.weight").T
        shared = trace["shared"] = shared * sigmoid(b @ weight("mlp.shared_expert_gate.weight").T)
        trace["output"] = x + hc["inject"][:, :, None] * (routed + shared)[:, None]
        return trace


def top8(row):
    ids = np.argsort(-row, kind="stable")[:8]
    return [(int(i), round(float(row[i]), 6)) for i in ids]


def capture(folder, layer, key, ref):
    rows = []
    for t, row in enumerate(ref):
        path = folder / f"{t}_{layer}_{key}.bin"
        require(path.stat().st_size == row.nbytes, f"Bad extent {path}")
        rows.append(np.fromfile(path, row.dtype).reshape(row.shape))
    return np.stack(rows)


def compare(folder, layer, trace, label="uninterrupted"):
    failures = []
    for key, ref in trace.items():
        require(ref.dtype in ("float32", "int32") and np.isfinite(ref).all(), key)
        if key == "logits":
            for t, row in enumerate(ref):
                print("reference", t, "top8", top8(row))
        if not folder:
            continue
        actual = capture(folder, layer, key, ref)
        for t, (a, r) in enumerate(zip(actual, ref, strict=True)):
            delta = a.astype("d") - r
            peak = float(np.max(abs(r)))
            absolute = float(np.max(abs(delta)))
            relative = np.linalg.norm(delta) / max(np.linalg.norm(r.astype("d")), 1e-300)
            if ref.dtype == "int32":
                ok = np.array_equal(a, r)
            else:
                ok = relative < 1e-5 and absolute < 2e-5 * peak + 1e-6
                if key in ("router", "scores"):
                    ok &= absolute <= (2e-5 if key == "router" else 2e-6)
            if key == "logits":
                print("engine", t, "top8", top8(a))
                ok &= np.array_equal(np.argsort(-r, kind="stable")[:8], np.argsort(-a, kind="stable")[:8])
            point = f"{label} L{layer} t{t} {key}"
            if not ok:
                failures.append(point)
            print(point, f"abs={absolute:.8g} rel={relative:.8g} peak={peak:.8g}",
                  "OK" if ok else "FAIL")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="directory with every {position}_{layer}_{name}.bin")
    parser.add_argument("--localize", action="store_true", help="also rerun failed layers from captured inputs")
    args = parser.parse_args()
    require(not args.localize or args.compare, "Localization needs --compare")
    print("engine", revision(GOLDEN.parent / "BlackwellLLM-MoE"), "golden", revision(GOLDEN),
          "model", REV, "script_sha256", digest(Path(__file__).read_bytes()), "IDs", IDS, "NumPy", np.__version__,
          "CPU FP32, expert dots FP64 cast FP32, exact routes/index/top8, relL2 <1e-5, max <2e-5*peak+1e-6,",
          "router <=2e-5, scores <=2e-6", args.compare or "reference only", flush=True)
    failures = []
    start = time.perf_counter()
    with ExitStack() as stack:
        model = Reference(stack)
        x = model.embed()
        for layer in range(40):
            trace = model.layer(layer, x)
            failed = compare(args.compare, layer, trace)
            if failed and args.localize:
                captured = capture(args.compare, layer, "input", x)
                if np.isfinite(captured).all():
                    local = model.layer(layer, captured)
                    issues = compare(args.compare, layer, local, "local")
                    print("captured-input", layer, "first failure", next(iter(issues), "none"))
            failures.extend(failed)
            x = trace["output"]
            print("layer", layer, "elapsed_s", round(time.perf_counter()-start, 3), flush=True)
        failures.extend(compare(args.compare, 40, model.head(x)))
    print("elapsed_s", time.perf_counter()-start, "failures", len(failures), "first", next(iter(failures), "none"))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

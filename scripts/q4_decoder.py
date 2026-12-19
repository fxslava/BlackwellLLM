"""Independent, uninterrupted Q4 CPU reference and strict per-row trace comparison."""
import argparse
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
import time

import ml_dtypes as ml
import numpy as np

from check_q4_stage import GOLDEN, complete, expert_chain, read_at, read_expert
from q4_layout import REV, digest, require
from q4_semantics import engine_root, hc_reference, norm, ple_reference, revision, rotate, select_groups, sigmoid, tensor

IDS = [9707, 11, 1879, 0]
TEXT = "model.language_model."


def silu(x):
    return x * sigmoid(x)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def linear_attention(x, weight, math=None):
    # Gated delta rule, directly evaluating the recurrence from a zero state.
    dot = math.dot if math else lambda a, w: a @ w.T
    activate = math.silu if math else silu

    def project(name):
        return dot(x, weight("in_proj_" + name + ".weight"))

    def read_state(keys, matrix):
        if not math:
            return np.einsum("hi,hij->hj", keys, matrix)
        # One serial accumulator for each output channel.
        acc = np.zeros_like(keys)
        for i in range(keys.shape[1]):
            acc = math.fma(keys[:, i:i+1], matrix[:, i], acc)
        return acc

    dt = project("a") + weight("dt_bias")
    if math:
        decay = math.exp(-math.exp(weight("A_log")) * math.softplus(dt))
        beta = math.sig(project("b"))
    else:
        decay = np.exp(-np.exp(weight("A_log")) * np.logaddexp(0, dt))
        beta = sigmoid(project("b"))
    z = project("z").reshape(-1, 32, 128)
    taps = weight("conv1d.weight")[:, 0]
    raw = np.pad(project("qkv"), ((3, 0), (0, 0)))
    conv = np.zeros_like(raw[3:])
    for i in range(4):
        rows = raw[i:i+len(x)]
        conv = math.fma(rows, taps[:, i], conv) if math else conv + rows * taps[:, i]
    q, k, v = np.split(activate(conv), [2048, 4096], axis=1)

    def prepare(a):
        heads = np.repeat(a.reshape(-1, 16, 128), 2, axis=1)
        if math:
            return heads * math.rsqrt(math.tree(heads * heads) + 1e-6)[..., None]
        return heads / np.sqrt((heads * heads).sum(axis=-1, keepdims=True) + 1e-6)

    q, k = prepare(q), prepare(k)
    q = q * math.rsqrt(np.float32(128)) if math else q / np.float32(np.sqrt(128))
    v = v.reshape(-1, 32, 128)
    state = np.zeros((32, 128, 128), "f")
    output = np.empty_like(v)
    for t in range(len(x)):
        rate = decay[t, :, None, None]
        past = rate * state
        corr = (v[t] - read_state(k[t], past)) * beta[t, :, None]
        update = k[t, :, :, None] * corr[:, None, :]
        # The memory read rounds the decayed state. The write contracts
        # decay with the rounded rank-one update instead.
        state = math.fma(rate, state, update) if math else past + update
        output[t] = read_state(q[t], state)
    if math:
        normalized = output * math.rsqrt(math.tree(output * output) / 128 + 1e-6)[..., None]
    else:
        normalized = output / np.sqrt((output * output).mean(axis=-1, keepdims=True) + 1e-6)
    # output_gate_type controls the GDN output, hidden_act controls the convolution.
    y = normalized * weight("norm.weight") * (math.sig(z) if math else sigmoid(z))
    return dot(y.reshape(len(x), -1), weight("out_proj.weight"))


def full_attention(x, weight, trace, math=None):
    dot = math.dot if math else lambda a, w: a @ w.T
    normalize = math.norm if math else norm
    pos = np.arange(len(x))

    def rotary(heads, positions, indexer=False):
        if not math:
            return rotate(heads, positions)
        if indexer:
            freq = 1 / np.float_power(1e7, np.arange(32) / 32).astype("f")
            angle = (positions.astype("f")[:, None, None] * freq).astype("d")
            s, c = np.sin(angle).astype("f"), np.cos(angle).astype("f")
        else:
            angle = positions.astype("f")[:, None, None] * math.freq(np.arange(32, dtype="f"))
            s, c = math.sin(angle), math.cos(angle)
        a, b = heads[..., :32], heads[..., 32:64]
        return np.concatenate([math.fma(a, c, -b*s), math.fma(a, s, b*c), heads[..., 64:]], axis=-1)

    index = dot(x, weight("indexer.index_qk_proj.weight")).reshape(-1, 5, 128)
    iq = rotary(normalize(index[:, :4], weight("indexer.q_layernorm.weight")), pos, True)
    end = len(x) // 4 * 4
    pooled = index[:end, 4].reshape(-1, 4, 128).mean(axis=1)
    ik = rotary(normalize(pooled, weight("indexer.k_layernorm.weight"))[:, None], pos[:end:4], True)[:, 0]
    # At most one completed group in this four-token fixture.
    indices = np.stack([select_groups(iq, ik[:i//4], i) for i in range(1, len(x)+1)])
    trace["index_ids"] = indices
    q_gate = dot(x, weight("q_proj.weight")).reshape(-1, 16, 512)
    q = rotary(normalize(q_gate[..., :256], weight("q_norm.weight")), pos)
    k = dot(x, weight("k_proj.weight")).reshape(-1, 2, 256)
    k = rotary(normalize(k, weight("k_norm.weight")), pos)
    v = dot(x, weight("v_proj.weight")).reshape(-1, 2, 256)
    y = np.empty_like(q)
    for t, ids in enumerate(indices):
        rows = np.sort(ids[ids >= 0])
        if not math:
            for h in range(16):
                probs = softmax(k[rows, h//8] @ q[t, h] / 16)
                y[t, h] = probs @ v[rows, h//8]
            continue
        peak = np.full((16, 1), -np.inf, "f")
        total = np.zeros_like(peak)
        acc = np.zeros_like(q[t])
        for r in rows:
            # Reduce adjacent pairs within 32 channels, then add eight
            # partials in order. Update online softmax in physical KV order.
            parts = (q[t] * np.repeat(k[r], 8, axis=0)).reshape(16, 8, 32)
            while parts.shape[-1] > 1:
                parts = parts[..., ::2] + parts[..., 1::2]
            score = np.cumsum(parts, axis=1)[:, -1] / 16
            new_peak = np.maximum(peak, score)
            old, mass = math.exp(peak - new_peak), math.exp(score - new_peak)
            total = math.fma(total, old, mass)
            acc = math.fma(acc, old, mass * np.repeat(v[r], 8, axis=0))
            peak = new_peak
        y[t] = math.div(acc, total)
    gated = y * (math.sig if math else sigmoid)(q_gate[..., 256:])
    return dot(gated.reshape(len(x), -1), weight("o_proj.weight"))


class Ordered:
    """Independent FP32 arithmetic schedule. No engine library or capture inputs."""

    def __init__(self):
        import q4_rounding
        self.ops = q4_rounding

    def __getattr__(self, key):
        return getattr(self.ops, key)

    @staticmethod
    def norm(x, w):
        variance = np.mean(np.square(x.astype("d")), axis=-1, keepdims=True)
        return x * (1 / np.sqrt(variance + np.float32(1e-6))).astype("f") * (1 + w)

    @staticmethod
    def tree(x):
        while x.shape[-1] > 1:
            left, right = np.split(x, 2, axis=-1)
            x = left + right
        return x[..., 0]

    def warp(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        partial = np.zeros((*x.shape[:-1], 32), "f")
        for i in range(0, x.shape[-1], 32):
            partial = self.fma(x[..., i:i+32], y[..., i:i+32], partial)
        return self.tree(partial)

    def scores(self, router, ids):
        e = self.exp(router - router.max(axis=-1, keepdims=True))
        sums = np.cumsum(e.reshape(len(e), -1, 32), axis=1)[:, -1]
        selected = self.div(np.take_along_axis(e, ids, axis=1), self.tree(sums)[:, None])
        return self.div(selected, np.cumsum(selected, axis=1)[:, -1:])


class Reference:
    def __init__(self, stack, math=None):
        self.math = math
        self.dot = math.dot if math else lambda x, w: x @ w.T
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
        return hc_reference(*self.source(prefix + "hc_norm.weight"), prefix, x, collapse=collapse, math=self.math)

    def head(self, x):
        hidden = self.hc(TEXT + "hyper_connection_mixer.", x, True)["mixed"]
        logits = np.empty((len(x), 248320), "f")
        for start in range(0, 248320, 4096):
            tile = logits[:, start:start+4096]
            tile[:] = self.dot(hidden, self.rows("lm_head.weight", start, tile.shape[1]))
        return dict(hidden=hidden, logits=logits)

    def layer(self, layer, x):
        prefix = TEXT + f"layers.{layer}."
        trace = dict(input=x)
        math = self.math
        fma = math.fma if math else lambda a, b, c: a * b + c

        def weight(name):
            key = prefix + name
            file, origin, h = self.source(key)
            return tensor(file, origin, h, key, h[key]["shape"])

        if layer == 1:
            source = self.source(prefix + "ple.key_proj.weight")
            x = trace["ple"] = ple_reference(*source, IDS, x, math=math)["y"]
        hc = self.hc(prefix + "attn_hyper_connection.", x)
        a = trace["attn_input"] = hc["mixed"]
        if layer % 4 == 3:
            attn = full_attention(a, lambda key: weight("self_attn." + key), trace, math=math)
        else:
            attn = linear_attention(a, lambda key: weight("linear_attn." + key), math=math)
        trace["attn"] = attn
        x = trace["attn_join"] = fma(hc["inject"][:, :, None], attn[:, None], x)
        hc = self.hc(prefix + "mlp_hyper_connection.", x)
        b = trace["mlp_input"] = hc["mixed"]
        router = trace["router"] = self.dot(b, weight("mlp.gate.weight"))
        ids = trace["ids"] = np.argsort(-router, kind="stable")[:, :8].astype("i")
        if math:
            scores = math.scores(router, ids)
        else:
            selected = np.take_along_axis(softmax(router), ids, axis=1)
            scores = selected / selected.sum(axis=1, keepdims=True)
        trace["scores"] = scores
        routed = np.zeros_like(b)
        for t in range(len(b)):
            for rank in np.argsort(ids[t]):
                _, planes = read_expert(self.root, self.index, self.headers, layer, int(ids[t, rank]))
                with redirect_stdout(None):  # Suppress the per-projection range diagnostics.
                    down, _, _ = expert_chain(b[t], planes, math=math)
                routed[t] += scores[t, rank] * np.asarray(down, "f")
        trace["routed"] = routed
        gate = self.dot(b, weight("mlp.shared_expert.gate_proj.weight"))
        up = self.dot(b, weight("mlp.shared_expert.up_proj.weight"))
        activated = math.silu(gate) if math else silu(gate)
        shared = self.dot(activated * up, weight("mlp.shared_expert.down_proj.weight"))
        scalar = self.dot(b, weight("mlp.shared_expert_gate.weight"))
        shared = trace["shared"] = shared * (math.sig(scalar) if math else sigmoid(scalar))
        trace["output"] = fma(hc["inject"][:, :, None], (routed + shared)[:, None], x)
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
    parser.add_argument("--ordered", action="store_true", help="independent FP32 hardware arithmetic schedule")
    args = parser.parse_args()
    require(not args.localize or args.compare, "Localization needs --compare")
    print("engine", revision(engine_root("BlackwellLLM-MoE")), "golden", revision(GOLDEN),
          "model", REV, "script_sha256", digest(Path(__file__).read_bytes()), "IDs", IDS, "NumPy", np.__version__,
          "ordered FP32" if args.ordered else "CPU FP32, expert dots FP64 cast FP32",
          "exact routes/index/top8, relL2 <1e-5, max <2e-5*peak+1e-6,",
          "router <=2e-5, scores <=2e-6", args.compare or "reference only", flush=True)
    failures = []
    start = time.perf_counter()
    with ExitStack() as stack:
        model = Reference(stack, Ordered() if args.ordered else None)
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

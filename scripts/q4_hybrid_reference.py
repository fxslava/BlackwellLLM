"""Golden component replay, using pinned weights and captured GPU decoder inputs.
See HYBRID_REFERENCE.md for build steps. Requires no CUDA runtime or GPU.
"""
from collections import Counter
from contextlib import redirect_stdout
import ctypes as ct

import numpy as np

from check_q4_stage import GOLDEN, complete, expert_chain, quantize, read_expert
from q4_layout import require


def main():
    dll = ct.CDLL(str(GOLDEN / "out" / "q4_hybrid_reference.dll"))
    ptr = ct.c_void_p
    dll.project_cpu.argtypes = [ptr] * 3
    dll.quantize_cpu.argtypes = [ptr, ct.c_size_t, ct.c_float, ptr, ptr, ptr]
    dll.join_cpu.argtypes = [ptr] * 4
    model = complete()
    counts, worst, errors = Counter(), Counter(), []

    def compare(key, name, actual, expected):
        require(actual.shape == expected.shape and np.isfinite(actual).all() and
                np.isfinite(expected).all(), f"Invalid {key}/{name}")
        delta = actual.astype("d") - expected.astype("d")
        peak = np.max(np.abs(expected.astype("d")))
        mx = np.max(np.abs(delta))
        rel = np.linalg.norm(delta) / np.linalg.norm(expected.astype("d")) if peak else mx
        counts[name] += 1
        worst[name + "_rel"] = max(worst[name + "_rel"], rel)
        worst[name + "_abs"] = max(worst[name + "_abs"], mx)
        if not ((rel < 1e-5 and mx < 2e-5 * peak + 1e-6) if peak else mx == 0):
            errors.append((key, name, f"rel={rel} max={mx} peak={peak} i={np.argmax(np.abs(delta))}"))

    def quant(key, name, x, scale):
        local, packed, restored = quantize(x.reshape(-1, 16), scale)
        out = np.empty_like(restored)
        blocks = np.empty(local.shape, "u1")
        codes = np.empty_like(packed)
        require(not dll.quantize_cpu(x.ctypes.data, x.size, scale, out.ctypes.data,
                                     codes.ctypes.data, blocks.ctypes.data), key)
        for label, a, b in (("codes", codes, packed), ("scale", blocks, local.view("u1")),
                            ("restored", out.view("u4"), restored.view("u4"))):
            if not np.array_equal(a, b):
                errors.append((key, name, label, "block", np.argwhere(a != b)[0][0]))
        counts["quant"] += 1
        return np.column_stack((blocks, codes))

    def expert(layer, eid, x, label, score=None):
        key = f"{label}/L{layer}/E{eid}"
        records, blobs = read_expert(*model, layer, eid)
        if (layer, eid) == (33, 48):
            require(len({r["path"] for r in records}) > 1, "Missing split-shard coverage")
        record = b"".join(blobs[k] for k in ("packed", "scales", "scalars"))
        require(len(record) == 1769496 and x.shape == (2048,) and x.flags.c_contiguous and
                x.dtype == np.float32 and np.isfinite(x).all(), key)
        rows = np.empty(3584, "f")
        require(not dll.project_cpu(record, x.ctypes.data, rows.ctypes.data), key)
        gate, up, product, down = np.split(rows, (512, 1024, 1536))
        with redirect_stdout(None):
            d, g, u = (np.array(v, "f") for v in expert_chain(x, blobs))
        p = (g / (1 + np.exp(-g))) * u
        for name, actual, ref in (("gate", gate, g), ("up", up, u), ("product", product, p),
                                  ("down", down, d)):
            compare(key, name, actual, ref)
        if score is not None:
            compare(key, "weighted", score * down, score * d)
        scales = np.frombuffer(blobs["scalars"], "<f4")[::2]
        quant(key, "gate", x, scales[1])
        quant(key, "up", x, scales[2])
        observed = quant(key, "product", product, scales[0])
        reference = quant(key, "reference_product", p, scales[0])
        if not np.array_equal(observed, reference):
            block, field = map(int, np.argwhere(observed != reference)[0])
            region = slice(block*16, (block+1)*16)
            print(key, "product rounding crossed boundary at block", block,
                  "scale/code byte", field, "CPU", observed[block, field],
                  "FP64", reference[block, field], "CPU inputs", product[region].tolist(),
                  "FP64 inputs", p[region].tolist())
        return down, d

    def capture(t, layer, name, n, dtype="<f4"):
        path = GOLDEN / "out" / "q4-decoder" / f"{t}_{layer}_{name}.bin"
        a = np.fromfile(path, dtype)
        require(a.size == n and np.isfinite(a).all(), path)
        return a

    # Diagnostic only. Do not mix the ordered comparison into FP64 counts.
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-crossing", action="store_true")
    if parser.parse_args().gate_crossing:
        from q4_decoder import Ordered
        ordered = Ordered()
        x = capture(2, 6, "mlp_input", 2048)
        different = []
        for eid in capture(2, 6, "ids", 8, "<i4"):
            _, blobs = read_expert(*model, 6, int(eid))
            record = b"".join(blobs[k] for k in ("packed", "scales", "scalars"))
            rows = np.empty(3584, "f")
            require(not dll.project_cpu(record, x.ctypes.data, rows.ctypes.data), str(eid))
            gate, up, product, down = np.split(rows, (512, 1024, 1536))
            with redirect_stdout(None):
                d, g, u = (np.array(v, "f") for v in expert_chain(x, blobs, ordered))
            p = (g / (1 + np.exp(-g))) * u
            require(np.array_equal(product, p), f"SwiGLU {eid}")
            require(np.array_equal(gate, g) and np.array_equal(up, u), f"Gate/up {eid}")
            scale = np.frombuffer(blobs["scalars"], "<f4")[0]
            a = quantize(product.reshape(-1, 16), scale)
            b = quantize(p.reshape(-1, 16), scale)
            changed = np.flatnonzero(np.any(a[2] != b[2], axis=1))
            for block in changed:
                start = int(block)*16
                peak = start + np.argmax(abs(product[start:start+16]))
                print("t2/L6", eid, "block", block, "peak", peak, product[peak], p[peak],
                      "scales", a[0][block], b[0][block], "down differences", np.sum(down != d))
            if len(changed) or not np.array_equal(down, d):
                different.append(int(eid))
        require(not different, f"CPU vs ordered GPU disagreement {different}")
        return

    for layer in (0, 1, 7, 20, 33, 39):
        for t in range(4):
            x = capture(t, layer, "mlp_input", 2048)
            ids = capture(t, layer, "ids", 8, "<i4")
            scores = capture(t, layer, "scores", 8)
            require(len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 256 and
                    min(scores) >= 0 and abs(scores.sum() - 1) < 1e-4, "Invalid route")
            evaluated = [expert(layer, int(i), x, f"t{t}", score)
                         for i, score in zip(ids, scores, strict=True)]
            down = np.stack([e[0] for e in evaluated])
            ref = np.zeros_like(x)
            joined = np.empty_like(x)
            for i in np.argsort(ids):
                ref += scores[i] * evaluated[i][1]
            key = f"t{t}/L{layer}"
            require(not dll.join_cpu(ids.ctypes.data, scores.ctypes.data,
                                     down.ctypes.data, joined.ctypes.data), key)
            compare(key, "joined", joined, ref)
            compare(key, "gpu_routed", capture(t, layer, "routed", 2048), ref)
        print("checked layer", layer, "errors", len(errors), flush=True)

    # Explicit probes do not count as router selections.
    sparse = np.zeros(2048, "f")
    sparse[::2] = -0.
    sparse[1::23] = np.linspace(-1, 1, sparse[1::23].size, dtype="f")
    for label, x in (("zero", np.zeros_like(sparse)), ("sparse", sparse),
                     ("dense", np.random.default_rng(411).normal(0, .05, 2048).astype("f")),
                     ("captured", capture(3, 33, "mlp_input", 2048))):
        expert(33, 48, x, label)
    print("counts", dict(counts))
    print("worst", {k: float(v) for k, v in worst.items()})
    print("failures", len(errors), "first", errors[0] if errors else None)
    require(not errors, "Ordered CPU projection gate failed")


if __name__ == "__main__":
    main()

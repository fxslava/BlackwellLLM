"""Summarize Golden Q4Stage.Decoder held-out trials. Run in Golden root."""
import csv
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median


def summarize(path):
    def load(filename):
        with filename.open(newline="") as stream:
            return [r for r in csv.DictReader(stream)]
    tokens = load(path)
    layers = load(path.with_name(path.stem + "-layers.csv"))
    keys = [(str(i), str(s), str(t)) for i in range(3)
            for s, length in enumerate((16, 19, 13)) for t in range(length)]
    if [(r["repeat"], r["seq"], r["t"]) for r in tokens] != keys or len(layers) != len(keys)*40:
        raise ValueError(f"{path} incomplete run")
    for i, token in enumerate(tokens):
        row = layers[40*i:40*i+40]
        if ([(r["repeat"], r["seq"], r["t"], int(r["layer"])) for r in row]
                != [(*keys[i], j) for j in range(40)]
                or sum(int(r["cpu"]) for r in row) != int(token["cpu"])
                or sum(int(token[k]) for k in ("cpu", "hits", "misses")) != 320):
            raise ValueError(f"{path} invalid layer {i}")

    def pct(rows, key):
        x = sorted(float(r[key]) for r in rows)
        return tuple(round(v, 3) for v in (median(x), x[ceil(.95*len(x))-1]))

    decode = [r for r in tokens if r["t"] != "0"]
    rows = [r for r in layers if r["t"] != "0"]
    mixed = [r for r in rows if 0 < int(r["cpu"]) < 8]
    print(path.stem, "P50/P95, ms per token, us per layer")
    for key in ("repeat", "seq"):
        print(key, [pct([r for r in decode if r[key] == str(i)], "ms") for i in range(3)])
    ms = sum(float(r["ms"]) for r in decode)
    print("first", pct([r for r in tokens if r["t"] == "0"], "ms"),
          "decode", len(decode), pct(decode, "ms"), "tok/s", round(len(decode)*1000/ms, 3))
    print("decode totals", {k: sum(int(r[k]) for r in decode)
                            for k in ("cpu", "hits", "misses", "upload", "download")})
    print("peak WS/commit, min free", *(max(int(r[k]) for r in tokens) for k in ("peak_ws","commit")),
          min(int(r["free_device"]) for r in tokens))
    print("host intervals", {k: pct(rows,k) for k in ("host_us","lookup","assignment","input_wait",
          "dispatch","gpu_issue","cpu_wait","return_issue","status","cpu_span","cpu_work","prepare")})
    print("cpu counts", Counter(r["cpu"] for r in rows), "mixed", len(mixed),
          "observed cpu/gpu stalls", *(sum(int(r[k]) for r in mixed) for k in ("cpu_late","gpu_late")))
    teams = int(path.stem.split("-")[-1])
    print("worker wall occupancy %",round(sum(float(r["cpu_work"]) for r in rows)/(ms*10*teams),2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true", help="Read only BF16 connected captures")
    args = parser.parse_args()
    root = Path("out/bf16" if args.bf16 else "out")
    samples = sorted(root.glob("connected-*-[1-6].csv"))
    if not samples:
        raise SystemExit(f"No connected captures in {root}")
    for sample in samples:
        summarize(sample)

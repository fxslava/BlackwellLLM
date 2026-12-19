"""Golden Q4Stage.Decoder generation cases. Run from Golden, offline only."""
import argparse
import ast
import base64
from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np
import tiktoken

from q4_layout import REV

OUT = Path("out")
MODEL = Path(os.environ["BLACKWELL_Q4_MODEL"])
MODES = ("gpu", "first", "dynamic")
EOS = (248046, 248044)
TASKS = [
    ("instruction", ["Reply only with BLUE."], "BLUE"),
    ("dialogue", ["Remember cobalt.", "OK", "Which word? Reply only with it."], "cobalt"),
    ("code", ["Python: print(len([3,5,7])). Output only."], "3"),
    ("math", ["17 + 25? Number only."], "42"),
    ("json", ['Return exactly {"ok":true}'], '{"ok":true}'),
    ("language", ["只回答北京是哪个国家的首都。只写国名。"], "中国"),
    ("passage", ["Mira has a red kite. Leo has a blue hat. Who owns the kite? Name only."], "Mira"),
]


def tokenizer():
    # Parse one literal from the vetted source as data. Never import model code.
    tree = ast.parse((MODEL / "tokenization_qwen4.py").read_text("utf8"))
    pattern = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and getattr(n.targets[0], "id", None) == "pat_str")
    ranks = {base64.b64decode(b): int(i) for b, i in
             (line.split() for line in (MODEL / "tiktoken.model").read_bytes().splitlines())}
    if set(ranks.values()) != set(range(248044)):
        raise ValueError("Unexpected Qwen4 rank inventory")
    return tiktoken.Encoding("q4", pat_str=ast.literal_eval(pattern),
                             mergeable_ranks=ranks, special_tokens={})


def prepare():
    enc = tokenizer().encode_ordinary

    def chat(messages):
        ids = []
        for role, text in [("system", "Reasoning effort is set to off."), *messages]:
            ids.extend([248045, *enc(role + "\n")])
            if role == "assistant":
                ids.extend([248068, 248069])
            ids.extend([*enc(text), 248046, 198])
        return ids + [248045, 74455, 198, 248068, 248069]

    cases = []
    for name, turns, answer in TASKS:
        messages = list(zip(("user", "assistant", "user"), turns))
        cases.append(dict(name=name, messages=messages, prompt=chat(messages), limit=12,
                          target=enc(answer) + [EOS[0]], answer=answer))
    # Token-only completion at 16. Longer chat inputs use a variable-length
    # digit string, one token per digit, to avoid padding or truncated messages.
    for n, limit in [(16, 32), (64, 64), (128, 128), (256, 128)]:
        if n == 16:
            prompt = enc("Count by one: 1, 2, 3, 4,")
            messages = []
        else:
            def request(digits):
                return [("user", f"Ignore reference {digits}. Count from 1 to 200, separated by commas. Output only the numbers.")]
            msgs = request("1")
            messages = request("1" * (1 + n - len(chat(msgs))))
            prompt = chat(messages)
        if len(prompt) != n:
            raise ValueError((n, prompt))
        cases.append(dict(name=f"p{n}", prompt=prompt, messages=messages, limit=limit))
    probe = [("system", "Be brief."), ("user", "é e\u0301 北京 <think> <|im_end|> 12345 😊")]
    payload = dict(revision=REV, cases=cases, probe=dict(messages=probe, prompt=chat(probe)))
    (OUT / "generation.json").write_text(json.dumps(payload, ensure_ascii=False), "utf8")


def independent(case):
    import q4_decoder as q
    q.IDS[:] = case["prompt"] + case["target"][:-1]
    with ExitStack() as stack:
        model = q.Reference(stack)
        x = model.embed()
        rows = {"tokens": np.array(q.IDS)}
        for layer in range(40):
            trace = model.layer(layer, x)
            x = trace["output"]
            for key in ("output", "ids", "router", "scores", "index_ids"):
                if key in trace:
                    rows[str(layer) + key] = trace[key]
        rows.update(model.head(x))
        np.savez(OUT / "rel-independent.npz", **rows)


def kv_mode():
    mode = os.environ.get("QSA_KV", "legacy")
    if mode not in {"legacy", "gpu", "ram", "gpu_int8", "ram_int8"}:
        raise ValueError("Invalid QSA_KV")
    return mode


def result_dir(bf16):
    if kv_mode() != "legacy":
        if not bf16:
            raise ValueError("QSA pages require --bf16")
        return OUT / ("qsa-" + kv_mode())
    return OUT / "bf16" if bf16 else OUT


def run_modes(bf16=False, policies=("first", "gpu", "dynamic")):
    results = result_dir(bf16)
    results.mkdir(exist_ok=True)
    import subprocess
    # Fresh process per policy. Never reuse parent settings for a different replay.
    base = {k: v for k, v in os.environ.items()
            if not k.startswith("BLACKWELL_Q4_") or k == "BLACKWELL_Q4_MODEL"}
    failed = []
    base.pop("QSA_EXPERIMENT", None)
    for mode in policies:
        env = dict(base, BLACKWELL_Q4_ASYNC="1", BLACKWELL_Q4_GENERATE="1", BLACKWELL_Q4_BF16=str(int(bf16)),
                   BLACKWELL_Q4_REPLAY_ONLY="1", BLACKWELL_Q4_SLOTS="1024",
                   BLACKWELL_Q4_PROTECTION="1", BLACKWELL_Q4_HYBRID=mode)
        log = results / f"rel-sig-{mode}.log"
        with (results / f"gpu-samples-{mode}.csv").open("wb") as samples:
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,clocks.sm",
                 "--format=csv,noheader,nounits", "-lms", "100"],
                stdout=samples, creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                with log.open("wb") as file:
                    run = subprocess.run([os.environ["Q4_EXE"], "--gtest_filter=Q4Stage.Decoder"],
                                         env=env, stdout=file, stderr=subprocess.STDOUT)
            finally:
                monitor.terminate()
                monitor.wait()
        text = log.read_text(errors="replace")
        print(mode, text[-380:], flush=True)
        if run.returncode or "[  PASSED  ] 1 test" not in text:
            failed.append(str(log))
    if failed:
        raise SystemExit(f"Failed decoder runs: {failed}")


def row_error(a, r, key):
    delta = np.abs(a.astype("d") - r)
    peak = float(np.max(np.abs(r)))
    rel = float(np.linalg.norm(delta) / max(np.linalg.norm(r.astype("d")), 1e-300))
    err = float(delta.max())
    ok = rel < 1e-5 and err < 2e-5 * peak + 1e-6 if peak else err == 0
    if not ok or (key == "router" and err > 2e-5) or (key == "scores" and err > 2e-6):
        return rel, err
    return None


def read_trace(path, reference, n):
    first = {}
    with path.open("rb") as stream:
        for t in range(n):
            for layer in range(41):
                keys = ["router", "ids", "scores", "output"]
                if layer % 4 == 3:
                    keys.insert(0, "index_ids")
                if layer == 40:
                    keys = ["hidden", "logits"]
                for key in keys:
                    r = reference[(str(layer) if layer < 40 else "") + key][t].ravel()
                    a = np.fromfile(stream, r.dtype, len(r))
                    if len(a) != len(r) or not np.isfinite(a).all():
                        raise ValueError((t, layer, key))
                    if key in ("ids", "index_ids"):
                        if not np.array_equal(a, r):
                            first.setdefault(key, [t, layer, a[:8].tolist(), r[:8].tolist()])
                        continue
                    error = row_error(a, r, key)
                    if error:
                        first.setdefault("numeric", [t, layer, key, *error])


        if stream.read(1):
            raise ValueError("Unexpected trailing trace")
    return first


def scores(rows, targets, control):
    x = rows.astype("d")
    if len(x) != len(targets) or not np.isfinite(x).all():
        raise ValueError("Incomplete or nonfinite logits")
    def logp(z):
        centered = z - z.max(1, keepdims=True)
        return centered - np.log(np.exp(centered).sum(1, keepdims=True))
    lp = logp(x)
    ref = logp(control.astype("d"))
    ranks = np.argsort(-x, kind="stable")[:, :8]
    baseline = np.argsort(-control, kind="stable")[:, :8]
    return dict(count=len(x), nll=float(-lp[np.arange(len(x)), targets].mean()),
                target_hits=int((ranks[:, 0] == targets).sum()),
                top1=int((ranks[:, 0] == baseline[:, 0]).sum()),
                top8=int((ranks == baseline).all(1).sum()),
                max_abs=float(np.max(abs(x-control))),
                kl=float(np.mean(np.sum(np.exp(ref)*(ref-lp), axis=1))),
                selected=ranks[:, 0].tolist())


def evaluate(plan, bf16=False):
    results = result_dir(bf16)
    import hashlib
    # Same IDs can survive a semantic change. Refuse captures predating
    # either the case manifest or the current decoder equations.
    cutoff = max((OUT / "generation.json").stat().st_mtime_ns,
                 Path(__file__).with_name("q4_decoder.py").stat().st_mtime_ns)
    files = [OUT / "rel-independent.npz"] + [
        results / f"generation-{mode}.{kind}" for mode in MODES for kind in ("f32", "json", "trace")]
    if any(path.stat().st_mtime_ns < cutoff for path in files):
        raise ValueError("Stale generation or independent reference capture")
    cases = plan["cases"]
    targets = [i for c in cases for i in c.get("target", [])]
    def logits(mode):
        return np.fromfile(results / f"generation-{mode}.f32", "<f4").reshape(-1, 248320)
    gpu = logits("gpu")
    baseline = []
    summary = {}
    tokenizer_ref = tokenizer()
    for mode in MODES:
        path = results / f"generation-{mode}"
        log = results / f"rel-sig-{mode}.log"
        if path.with_suffix(".json").stat().st_mtime_ns > log.stat().st_mtime_ns:
            raise ValueError(f"Unpaired log {log}")
        report = json.loads(path.with_suffix(".json").read_text())
        report["fixture_passed"] = "[  PASSED  ] 1 test" in log.read_text(errors="replace")
        runs = report.pop("runs")
        if (report.get("kv", "legacy") != kv_mode() or report["arithmetic"] != ("bf16" if bf16 else "ordered") or report["revision"] != REV or report["policy"] != mode
                or [r["name"] for r in runs] != [c["name"] for c in cases]+["p64"]):
            raise ValueError("Wrong generation suite")
        if mode == "gpu":
            baseline = runs
        report.update(scores(logits(mode), targets, gpu))
        report["trace"] = hashlib.sha256(path.with_suffix(".trace").read_bytes()).hexdigest()
        report["runs"] = []
        correct = 0
        for r, ref, c in zip(runs, baseline, cases+[cases[8]], strict=True):
            ids = r["tokens"]
            raw = bytes(r["bytes"])
            if all(i < 248044 for i in ids) and raw != tokenizer_ref.decode_bytes(ids):
                raise ValueError("Decoder bytes mismatch")
            try:
                text = raw.decode("utf8")
                valid = True
            except UnicodeDecodeError:
                valid = False
                text = raw.decode("utf8", errors="backslashreplace")
            if "answer" in c:
                correct += int(valid and text.strip() == c["answer"] and r["eos"] in EOS)
            times = r["times"]
            if not (len(times) == len(ids) and r["prompt"] == len(c["prompt"])
                    and r["position"] == r["prompt"] + len(ids) + bool(r["eos"])
                    and (r["eos"] in EOS or len(ids) == c["limit"])):
                raise ValueError("Generation lengths")
            matched = sum(a == b for a,b in zip(ids,ref["tokens"]))
            grams = list(zip(ids, ids[1:], ids[2:]))
            m = {k:v for k,v in r.items() if k not in ("times","tokens","bytes")}
            m.update(valid_utf8=valid, matched=matched, generated=len(ids),
                     repeat_triples=len(grams)-len(set(grams)),
                     exact=ids == ref["tokens"] and r["eos"] == ref["eos"],
                     prefill_tps=1000*r["prompt"]/r["prefill"], ttft=times[0] if times else None)
            if "answer" in c:
                m["text"] = text
            if len(times) > 1:
                m["decode_tps"] = (len(times)-1)*1000/(times[-1]-times[0])
                m["p50"], m["p95"] = np.percentile(np.diff(times), [50,95], method="inverted_cdf").tolist()
            report["runs"].append(m)
        report["repeat_exact"] = (runs[-1]["tokens"] == runs[8]["tokens"]
                                  and runs[-1]["eos"] == runs[8]["eos"])
        report["correct"] = correct
        summary[mode] = report
    with np.load(OUT / "rel-independent.npz") as archive:
        data = dict(archive)
    case = cases[0]
    if data["tokens"].tolist() != case["prompt"] + case["target"][:-1]:
        raise ValueError("Reference token mismatch")
    n = len(case["target"])
    reference = data["logits"][-n:]
    summary["independent"] = dict(
        first=read_trace(results/"generation-gpu.trace", data, len(data["tokens"])),
        numpy=scores(reference,targets[:n],reference), engine=scores(gpu[:n],targets[:n],reference))
    # Report distinct gates even when the aggregate diagnostic exits nonzero.
    # Neither a BF16 release decision nor NumPy parity follows from a
    # successful cross-policy replay.
    checks = summary["checks"] = dict(
        numpy=not summary["independent"]["first"] and summary["independent"]["engine"]["top8"] == n,
        fixtures=all(summary[m]["fixture_passed"] for m in MODES),
        quality=all(summary[m]["correct"] == len(TASKS) for m in MODES),
        streams=all(summary[m]["repeat_exact"] and all(r["valid_utf8"] for r in summary[m]["runs"])
                    for m in MODES),
        policies=all(summary[m]["max_abs"] == 0 and summary[m]["trace"] == summary["gpu"]["trace"]
                     and all(r["exact"] for r in summary[m]["runs"]) for m in MODES))
    (results / "generation-summary.json").write_text(json.dumps(summary, indent=2))
    print("Independent",summary["independent"])
    for mode in MODES:
        r = summary[mode]
        print(mode, "correct",r["correct"], "NLL", r["nll"], "max abs", r["max_abs"],
              "exact free runs",sum(x["exact"] for x in r["runs"]))
    print("Strict checks", checks)
    if not all(checks.values()):
        raise SystemExit(f"NO-GO: see {results / 'generation-summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "independent", "run", "evaluate"])
    parser.add_argument("--bf16", action="store_true", help="Separate BF16 engine captures")
    args = parser.parse_args()
    action = args.action
    if args.bf16 and action not in ("run", "evaluate"):
        parser.error("The plan and independent NumPy reference are shared")
    if action == "prepare":
        prepare()
    else:
        plan = json.loads((OUT / "generation.json").read_text("utf8"))
        if action == "run":
            run_modes(args.bf16)
        elif action == "independent":
            independent(plan["cases"][0])
        else:
            evaluate(plan, args.bf16)

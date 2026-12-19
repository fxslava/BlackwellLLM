"""Opt-in QSA experiments and matched comparisons. Never overwrite the legacy controls."""
import argparse
import json
import os
import subprocess

import numpy as np

from q4_generation import MODES, OUT, kv_mode, result_dir, run_modes, scores


def experiment(name):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("BLACKWELL_Q4_") or k == "BLACKWELL_Q4_MODEL"}
    env.update(QSA_EXPERIMENT=name, BLACKWELL_Q4_GENERATE="1", BLACKWELL_Q4_BF16="1",
               BLACKWELL_Q4_ASYNC="1", BLACKWELL_Q4_REPLAY_ONLY="1", BLACKWELL_Q4_SLOTS="1024",
               BLACKWELL_Q4_PROTECTION="1", BLACKWELL_Q4_HYBRID="gpu")
    log = OUT / f"{name}-{kv_mode()}.log"
    with log.open("wb") as stream:
        run = subprocess.run([env["Q4_EXE"], "--gtest_filter=Q4Stage.Decoder"],
                             stdout=stream, stderr=subprocess.STDOUT, env=env)
    output = log.read_text(errors="replace")
    rows = [json.loads(row[len(name)+1:]) for row in output.splitlines() if row.startswith(name+" ")]
    print(json.dumps(rows, indent=2))
    if (run.returncode or "[  PASSED  ] 1 test" not in output
            or len(rows) != (5 if name == "prefill" else 1)):
        raise SystemExit(f"NO-GO: see {log}")


def compare():
    mode = kv_mode()
    if mode == "legacy":
        raise ValueError("Select private QSA_KV")
    target = result_dir(True)
    baseline = OUT / "pre-bf16"
    plan = json.loads((OUT / "generation.json").read_text("utf8"))
    answers = [token for case in plan["cases"] for token in case.get("target", [])]
    summary = {}
    for policy in MODES:
        control, test = [folder / f"generation-{policy}" for folder in (baseline, target)]
        a, b = [json.loads(p.with_suffix(".json").read_text("utf8")) for p in (control, test)]
        for report, tag, base in ((a, "legacy", baseline), (b, mode, target)):
            log = base / f"rel-sig-{policy}.log"
            if (report.get("kv", "legacy") != tag or report["policy"] != policy
                    or report["revision"] != plan["revision"] or report["arithmetic"] != "bf16"
                    or "[  PASSED  ] 1 test" not in log.read_text(errors="replace")
                    or len(report["runs"]) != 12):
                raise ValueError(f"Incomplete or foreign capture {log}")
        logits = [np.fromfile(p.with_suffix(".f32"), "<f4").reshape(len(answers), 248320)
                  for p in (control, test)]
        if not all(np.isfinite(x).all() for x in logits):
            raise ValueError("Non-finite teacher logits")
        delta = scores(logits[1], answers, logits[0])
        delta["trace_equal"] = control.with_suffix(".trace").read_bytes() == test.with_suffix(".trace").read_bytes()
        delta["changed_runs"] = []
        delta["greedy"] = []
        for x, y in zip(a["runs"], b["runs"], strict=True):
            if (x["name"], x["prompt"], x["repeat"]) != (y["name"], y["prompt"], y["repeat"]):
                raise ValueError("Unmatched prompts")
            if (x["tokens"], x["eos"]) != (y["tokens"], y["eos"]):
                delta["changed_runs"].append([x["name"], x["repeat"]])
            delta["greedy"].append([y["name"], y["tokens"], y["eos"]])
        summary[policy] = delta
        print(policy, {k: v for k, v in delta.items() if k not in ("selected", "greedy")})
    (target/"matched.json").write_text(json.dumps(summary, indent=2))
    if not mode.endswith("_int8") and any(d["changed_runs"] or not d["trace_equal"] or d["max_abs"]
                                         for d in summary.values()):
        raise SystemExit("NO-GO: changed BF16 replay")


def residency():
    """Additional matched GPU expert policy only. Never count as a three-policy pass."""
    mode = kv_mode()
    other = {"ram": "gpu", "gpu_int8": "ram_int8"}[mode]
    run_modes(True, policies=("gpu",))
    control, trial = [OUT / ("qsa-"+name) / "generation-gpu" for name in (other, mode)]
    reports = [json.loads(p.with_suffix(".json").read_text("utf8")) for p in (control, trial)]
    for p, tag, report in zip((control, trial), (other, mode), reports, strict=True):
        if (report["policy"] != "gpu" or report["kv"] != tag or report["arithmetic"] != "bf16"
                or report["revision"] != reports[0]["revision"] or len(report["runs"]) != 12
                or "[  PASSED  ] 1 test" not in (p.parent/"rel-sig-gpu.log").read_text(errors="replace")):
            raise ValueError(f"Incomplete residency fixture {p}")
    for ext in (".f32", ".trace"):
        if control.with_suffix(ext).read_bytes() != trial.with_suffix(ext).read_bytes():
            raise ValueError(f"Residency changed {ext}")
    for x, y in zip(*(r["runs"] for r in reports), strict=True):
        if any(x[key] != y[key] for key in ("name", "repeat", "prompt", "tokens", "eos")):
            raise ValueError(f"Residency changed {x['name']}")
    print("Exact teacher, trace and 12 generations", other, mode)


def footprint():
    """Only matched generation captures. Timed rates use the fixed p256 workload."""
    mode = kv_mode()
    directory = OUT / "pre-bf16" if mode == "legacy" else result_dir(True)
    rows = {}
    for policy in (("gpu",) if mode in {"ram", "gpu_int8"} else MODES):
        report = json.loads((directory / f"generation-{policy}.json").read_text("utf8"))
        runs = report["runs"]
        if (len(runs) != 12 or report["policy"] != policy or report.get("kv", "legacy") != mode
                or report["arithmetic"] != "bf16" or "[  PASSED  ] 1 test" not in
                (directory / f"rel-sig-{policy}.log").read_text(errors="replace")):
            raise ValueError(f"Incomplete or foreign performance capture {policy}")
        run, = (r for r in runs if r["name"] == "p256")
        used = [int(line.split(",")[2]) for line in (directory / f"gpu-samples-{policy}.csv")
                .read_text().splitlines() if len(line.split(",")) == 4 and line.split(",")[2].strip().isdigit()]
        rows[policy] = dict(prefill_tps=1000*run["prompt"]/run["prefill"],
                            decode_tps=1000*(len(run["times"])-1)/(run["times"][-1]-run["times"][0]),
                            peak_working_set=max(r["peak_ws"] for r in runs),
                            sampled_device_mib=max(used), reported_pinned=report["pinned"],
                            pages=run.get("pages"))
    print(json.dumps(rows, indent=2))
    (directory/"footprint.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prefill", "retrieval", "compare", "footprint", "residency"])
    action = parser.parse_args().action
    if action == "residency":
        residency()
    elif action == "footprint":
        footprint()
    elif action == "compare":
        compare()
    else:
        experiment(action)

"""Max-plus replay for Golden Q4 routes or full decoder (Nsight Systems SQLite)."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sqlite3
from statistics import median


def route(db, start, end, cold, chain=False, reuse=False):
    # The single slot waits on last_use before download. Both transfers
    # drain before the next consumer. Hot mode uses only the default stream.
    jobs = {}
    for table, field in (("KERNEL", "value"), ("MEMCPY", "bytes"), ("MEMSET", "'reset'")):
        join = "JOIN StringIds ON shortName=id" if table == "KERNEL" else ""
        for a, b, cid, name in db.execute(
                f"SELECT start,end,correlationId,{field} FROM CUPTI_ACTIVITY_KIND_{table} {join} "
                "WHERE start BETWEEN ? AND ?", (start, end)):
            if table == "MEMCPY":
                name = {1769504: "swap", 96: "status", 4: "flag", 8: "flag"}[name]
            if cid in jobs:
                raise ValueError("ambiguous correlation")
            jobs[cid] = a, b, name
    counts = Counter(j[2] for j in jobs.values())
    expected = Counter(status=1, reset=24, check_scales=24, gemm=24, swap=16*cold)
    if chain:
        n = 9 if reuse else 24
        expected.update(quantize=n, reset=n, swiglu_kernel=8, flag=17 if reuse else 40)
    if counts != expected:
        raise ValueError(f"unexpected route: {counts}")
    calls = db.execute("SELECT start,end,correlationId,value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
                       "JOIN StringIds ON nameId=id WHERE start BETWEEN ? AND ? ORDER BY start",
                       (start, end)).fetchall()
    totals = Counter()
    # Host and GPU clocks for observed work and counterfactual masks.
    masks = ("full", "no_swap", "no_dot", "no_issue", "no_gap", "no_scale", "no_quant", "no_swiglu")
    host = dict.fromkeys(masks, start)
    gpu = host.copy()
    prev = start
    swapping = False
    for a, b, cid, api in calls:
        api = api.split("_")[0]
        if api == "cudaStreamWaitEvent":
            swapping = True
        # Omit staging gaps immediately before wait and first reset.
        staging = swapping
        if api == "cudaMemsetAsync":
            swapping = False
        join = api in ("cudaStreamSynchronize", "cudaMemcpy")
        issue = api in ("cudaLaunchKernel", "cudaMemsetAsync", "cudaEventRecord")
        if issue:
            totals["issue"] += b - a
        if join:
            totals["swap_wait" if swapping else "status_wait"] += b - a
        job = jobs.pop(cid, None)
        if job:
            x, y, kind = job
            gap = x - max(a, gpu["full"])
            if gap < 0:
                raise ValueError("unexpected GPU overlap")
            totals[kind] += y - x
            totals["gap"] += gap
        tail = b - max(a, job[1] if job else gpu["full"]) if join else b - a
        if tail < 0:
            raise ValueError("join precedes GPU completion")
        for m in masks:
            if m == "no_swap" and swapping:
                continue
            if not (m == "no_swap" and staging):
                host[m] += a - prev
            if job:
                masked = ((m == "no_dot" and kind == "gemm") or
                          (m == "no_quant" and kind == "quantize") or
                          (m == "no_swiglu" and kind == "swiglu_kernel") or
                          (m == "no_scale" and kind in ("reset", "check_scales")))
                gpu[m] = (max(host[m], gpu[m]) + (0 if m == "no_gap" else gap)
                          + (0 if masked else y - x))
            if join:
                host[m] = max(host[m], gpu[m])
            if not (issue and m == "no_issue"):
                host[m] += tail
        prev = b
    if jobs or host["full"] != prev or bool(totals["swap"]) != cold or not totals["status"]:
        raise ValueError("incomplete replay")
    totals.update({m: h - start + end - prev for m, h in host.items()})
    return totals


def union_ns(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(b, end)
    return total


def decoder(db, start, end, owner):
    # Assign asynchronous work to the range containing the host submission.
    # Host ranges can end before their GPU work, so report both separately.
    layers, sections = [], []
    for a, b, name in db.execute(
            "SELECT start,end,text FROM NVTX_EVENTS WHERE start>=? AND end<=? AND globalTid=? ORDER BY start",
            (start, end, owner)):
        if name and name.startswith("q4-L"):
            layers.append((a, b, name))
        elif name in ("q4-ffn", "q4-ple", "q4-head"):
            sections.append((a, b, name))
    if ([n for _, _, n in layers] != [f"q4-L{i}" for i in range(40)] or
            any(x[1] > y[0] for x, y in zip(layers, layers[1:])) or
            Counter(n for _, _, n in sections) != {"q4-ffn": 40, "q4-ple": 1, "q4-head": 1}):
        raise ValueError("Missing or overlapping decoder ranges")

    jobs = {}
    for table, field in (("KERNEL", "value,0"), ("MEMCPY", "copyKind,bytes"), ("MEMSET", "'reset',0")):
        join = "JOIN StringIds ON shortName=id" if table == "KERNEL" else ""
        for a, b, stream, cid, name, size in db.execute(
                f"SELECT start,end,streamId,correlationId,{field} FROM CUPTI_ACTIVITY_KIND_{table} {join} "
                "WHERE start>=? AND start<?", (start, end)):
            if cid in jobs or b > end or b < a:
                raise ValueError("Ambiguous or incomplete CUDA task")
            if table == "MEMCPY":
                name = {1: "H2D", 2: "D2H", 8: "D2D"}[name]
                if size == 1769504:
                    name = "expert_" + name
                elif size == 2048 and name == "H2D":
                    name = "ple_H2D"
            jobs[cid] = a, b, stream, table, name, size
    if not jobs:
        raise ValueError("No GPU activity")

    # Observed max-plus path. Each clock carries its critical predecessor's
    # decomposition. A GPU task follows both host release and its own stream.
    # Unexplained delay includes event dependencies and scheduling latency.
    # At stream sync infer the most recently issued stream on that thread.
    # Keep measured host tails; no counterfactual speedups are inferred.
    hosts, streams, last = {}, {}, {}
    durations, counts, intervals = defaultdict(Counter), Counter(), defaultdict(list)
    for a, b, cid, tid, api in db.execute(
            "SELECT start,end,correlationId,globalTid,value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "JOIN StringIds ON nameId=id WHERE start>=? AND start<? ORDER BY start", (start, end)):
        api = api.split("_")[0]
        if not api.startswith("cuda"):
            continue
        previous, path = hosts.get(tid, (start, Counter()))
        if previous > a or b > end:
            raise ValueError("Overlapping runtime API ranges")
        path["host"] += a - previous
        launch = api.startswith("cudaLaunch")
        sync = api in ("cudaStreamSynchronize", "cudaMemcpy", "cudaDeviceSynchronize")
        if launch or sync:
            label = "launch" if launch else "sync"
            intervals[label].append((a, b))
            counts[label] += 1
        ranges = [n for lo, hi, n in layers + sections if lo <= a < hi and tid == owner]
        if launch or sync:
            for n in ranges:
                durations[n][label] += b - a
        job = jobs.pop(cid, None)
        if job:
            x, y, stream, kind, name, size = job
            ready, predecessor = streams.get(stream, (start, Counter()))
            gap = x - max(ready, a)
            if gap < 0:
                raise ValueError("Invalid submission or stream order")
            task = (predecessor if ready > a else path).copy()
            task["device_gap"] += gap
            task[kind] += y - x
            streams[stream] = y, task
            last[tid] = stream
            intervals[kind].append((x, y))
            intervals["gpu"].append((x, y))
            if name == "ple_H2D":
                intervals["ple_H2D"].append((x, y))
            for n in ["all", *ranges]:
                durations[n][kind] += y - x
                if size or name in ("gemm", "half_gemv_warp_kernel", "quantize"):
                    durations[n][name] += y - x
            if size:
                counts[name + "_bytes"] += size
                counts[name + "_copies"] += 1
            if kind == "KERNEL":
                counts["kernels"] += 1
                counts["expert_gemm"] += name == "gemm"
        if sync and tid in last:
            ready, predecessor = streams[last[tid]]
            if a < ready <= b:
                path = predecessor.copy()
                a = ready
        path["launch" if launch else "sync_tail" if sync else "host"] += b - a
        hosts[tid] = b, path
    if jobs or owner not in hosts or counts["kernels"] != counts["launch"]:
        raise ValueError("Uncorrelated decoder trace")
    done, critical = hosts[owner]
    critical["host"] += end - done
    if sum(critical.values()) != end - start:
        raise ValueError("Invalid critical path")
    active = {k: union_ns(v) for k, v in intervals.items()}
    active.update(wall=end-start, idle=end-start-active["gpu"],
                  ple_compute_overlap=active["KERNEL"] + active.get("ple_H2D", 0) -
                  union_ns(intervals["KERNEL"] + intervals["ple_H2D"]),
                  compute_copy_overlap=active["KERNEL"] + active["MEMCPY"] -
                  union_ns(intervals["KERNEL"] + intervals["MEMCPY"]))
    for a, b, name in layers + sections:
        durations[name]["host_range"] += b - a

    def us(values):
        return {k: round(v / 1000, 3) for k, v in values.items()}

    print("counts", dict(counts))
    print("union_us", us(active))
    print("observed_critical_path_us", us(critical))
    for name in ["all", "q4-ple", "q4-ffn", "q4-head", *(n for _, _, n in layers)]:
        print(name, "submitted_work_us", us(durations[name]))
    return counts


def decoder_runs(db):
    print("Union times overlap across categories. Only critical path terms are additive.",
          "Submission buckets include nested ranges. Stream joins inferred from host issue order.")
    for mode in ("q4-prefill", "q4-decode"):
        runs = db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text=? ORDER BY start",
                          (mode,)).fetchall()
        if not runs:
            raise ValueError("Missing " + mode)
        for i, row in enumerate(runs):
            print(mode, "sample", i, "first" if not i else "repeat")
            counts = decoder(db, *row)
            if counts["expert_gemm"] != 40 * 8 * 3 or counts["ple_H2D_copies"] != 1:
                raise ValueError("Incomplete expert or PLE trace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--chain", action="store_true", help="M=1 activation, gate/up, SwiGLU, down")
    parser.add_argument("--decoder", action="store_true", help="Single-token prefill and decode NVTX ranges")
    args = parser.parse_args()
    if args.decoder:
        if args.chain:
            parser.error("--chain and --decoder are mutually exclusive")
        with sqlite3.connect(Path(args.trace).resolve().as_uri() + "?mode=ro", uri=True) as db:
            decoder_runs(db)
        return
    with sqlite3.connect(args.trace) as db:
        for mode in (("chain-cold", "chain-hot", "reuse-cold", "reuse-hot")
                     if args.chain else ("q4-cold", "q4-hot")):
            rows = [route(db, a, b, mode.endswith("cold"), args.chain, mode.startswith("reuse")) for a, b in db.execute(
                "SELECT start,end FROM NVTX_EVENTS WHERE text=?", (mode,))]
            if len(rows) != 7:
                raise ValueError("expected seven warmed routes per mode")
            print(mode, "median us", {k: round(median(r[k] for r in rows)/1000, 2)
                                     for k in rows[0]})


if __name__ == "__main__":
    main()

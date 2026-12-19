"""Max-plus replay for Golden Q4 routes or full decoder (Nsight Systems SQLite)."""
import argparse
from collections import Counter, defaultdict, namedtuple
from pathlib import Path
import sqlite3
from statistics import median, quantiles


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


Submission = namedtuple("Submission", "issue returned begin end name size")


def expert_projections(work, experts, legacy):
    # Archived FP32 captures use three gemm kernels. Current ordered
    # captures widen only gate and up. Reject partial or mixed traces.
    expected = (3*experts, 0) if legacy else (experts, 2*experts)
    return (work["gemm"], work["gemm64"]) == expected


def hybrid_layers(db, owner, layers, sections, submissions, counts, durations, intervals, legacy):
    # NVTX point marks may have a NULL end. Pair each to the *host* FFN range.
    marks = db.execute(
        "SELECT start,text FROM NVTX_EVENTS WHERE start>=? AND start<? "
        "AND globalTid=? AND text LIKE 'cpu=%' ORDER BY start",
        (layers[0][0], layers[-1][1], owner)).fetchall()
    if len(marks) != len(layers):
        raise ValueError(f"Expected one CPU count per layer, got {len(marks)}")
    ffns = [r for r in sections if r[2] == "q4-ffn"]
    previous = None
    for (lo, hi, label), (first, last, _), (at, text) in zip(layers, ffns, marks):
        if not (lo <= first <= at < last <= hi and text in {f"cpu={i}" for i in range(9)}):
            raise ValueError(f"Invalid CPU mark in {label}: {text}")
        cpu = int(text[-1])
        counts["cpu_experts"] += cpu
        counts["gpu_experts"] += 8 - cpu
        rows = submissions[label]
        ffn = [r for r in rows if first <= r.issue < last]
        work = Counter(r.name for r in ffn)
        if not expert_projections(work, 8-cpu, legacy) or work["scatter_kernel"] != 8 or work["finish_kernel"] != 1:
            raise ValueError(f"Incomplete hybrid expert or join kernels in {label}: {work}")
        copies = Counter((r.name, r.size) for r in ffn if r.name in ("H2D", "D2H"))
        expected = Counter([("D2H", 64), ("H2D", 32)])
        if cpu:
            expected.update([("D2H", 8192), ("H2D", 8192*cpu)])
        if cpu < 8:
            expected["D2H", 224] += 1
        if copies != expected:
            raise ValueError(f"Unexpected hybrid transfers in {label}: {copies}, expected {expected}")
        d = durations[label]
        route, = (r for r in ffn if r.name == "D2H" and r.size == 64)
        topk, = (r for r in rows if r.name == "router_topk")
        gate = rows[rows.index(topk)-1]
        if gate.name != "half_gemv_warp_kernel" or topk.end > route.returned:
            raise ValueError(f"Unmatched router submission in {label}")
        d.update(router_gpu=topk.end-topk.begin + gate.end-gate.begin,
                 route_host=route.returned-route.issue, route_tail=route.returned-topk.end,
                 route_dma=route.end-route.begin, ffn_host=last-first, continuation_host=hi-last)
        for r in ffn:
            if r.name in ("scatter_kernel", "finish_kernel"):
                d[r.name] += r.end-r.begin
            elif r.name in ("H2D", "D2H") and r.size >= 8192:
                name = "activation_D2H" if r.name == "D2H" else "result_H2D"
                intervals[name].append((r.begin, r.end))
                d[name] = r.end-r.begin
                d[name+"_issue"] = r.returned-r.issue
        # Successive residual completions include the real inter-layer waits.
        # Layer zero has no prior residual. Keep the token head separate.
        join, = (r for r in rows if r.issue >= last and r.name == "hc_join")
        d["continuation_gpu"] = join.end-join.begin
        if previous is not None:
            d["layer_to_layer"] = join.end-previous
        previous = join.end
    for key in ("layer_to_layer", "ffn_host", "router_gpu", "route_host", "route_tail",
                "route_dma", "activation_D2H", "result_H2D", "scatter_kernel", "finish_kernel",
                "continuation_host", "continuation_gpu"):
        sample = [durations[n][key]/1000 for _, _, n in layers if key in durations[n]]
        if sample:
            p95 = quantiles(sample, n=20, method="inclusive")[-1] if len(sample)>1 else sample[0]
            print("layer_us", key, "n", len(sample), "p50", round(median(sample),3), "p95", round(p95,3))


def decoder(db, start, end, owner, hybrid=False, legacy=False):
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
    # Match event generations by CUPTI sync ID, never by reusable event handle.
    # No device timestamps for the events themselves. Model them as zero
    # duration edges and leave scheduling delay in device_gap.
    # Keep measured host tails; no counterfactual speedups are inferred.
    syncs = {cid: (stream, event) for cid, stream, event in db.execute(
        "SELECT correlationId,streamId,eventSyncId FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION "
        "WHERE start>=? AND start<?", (start, end))}
    records = {cid: (stream, event) for cid, stream, event in db.execute(
        "SELECT e.correlationId,e.streamId,e.eventSyncId FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT e "
        "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId) WHERE r.start>=? AND r.start<?",
        (start, end))}
    hosts, streams, events = {}, {}, {}
    initial = (start, Counter())
    durations, counts, intervals = defaultdict(Counter), Counter(), defaultdict(list)
    submissions = defaultdict(list)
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
        sync = api in ("cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy", "cudaDeviceSynchronize")
        if api in ("cudaEventRecord", "cudaStreamWaitEvent", "cudaEventSynchronize", "cudaStreamSynchronize"):
            counts[api] += 1
            intervals[api].append((a, b))
        if api == "cudaEventRecord":
            stream, event = records[cid]
            events[event] = streams.get(stream, initial)
        if api in ("cudaStreamWaitEvent", "cudaEventSynchronize"):
            stream, event = syncs[cid]
            # A prior token was fully drained. A wait on its event cannot
            # extend this token's dependency chain.
            if event not in events:
                counts["external_event"] += 1
            dependency = events.get(event, initial)
            if api == "cudaStreamWaitEvent" and dependency[0] > streams.get(stream, initial)[0]:
                streams[stream] = dependency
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
            if hybrid and ranges and ranges[0].startswith("q4-L"):
                submissions[ranges[0]].append(Submission(a,b,x,y,name,size))
            ready, predecessor = streams.get(stream, (start, Counter()))
            gap = x - max(ready, a)
            if gap < 0:
                raise ValueError("Invalid submission or stream order")
            task = (predecessor if ready > a else path).copy()
            task["device_gap"] += gap
            task[kind] += y - x
            streams[stream] = y, task
            intervals[kind].append((x, y))
            intervals["gpu"].append((x, y))
            if name in ("ple_H2D", "expert_H2D", "expert_D2H"):
                intervals[name].append((x, y))
            for n in ["all", *ranges]:
                durations[n][kind] += y - x
                if size or name in ("gemm", "gemm64", "half_gemv_warp_kernel", "quantize"):
                    durations[n][name] += y - x
            if size:
                counts[name + "_bytes"] += size
                counts[name + "_copies"] += 1
            if kind == "KERNEL":
                counts["kernels"] += 1
                if name in ("gemm", "gemm64"):
                    counts[name] += 1
                    counts["expert_gemm"] += 1
        if sync:
            if api == "cudaDeviceSynchronize":
                joined = max(streams.values(), key=lambda s: s[0], default=initial)
            elif api == "cudaEventSynchronize":
                joined = dependency
            elif api == "cudaStreamSynchronize":
                joined = streams.get(syncs[cid][0], initial)
            else:
                joined = streams[job[2]] if job else initial
            ready, predecessor = joined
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
    if hybrid:
        hybrid_layers(db, owner, layers, sections, submissions, counts, durations, intervals, legacy)
    active = {k: union_ns(v) for k, v in intervals.items()}
    def overlap(a, b):
        return active.get(a, 0) + active.get(b, 0) - union_ns(intervals[a] + intervals[b])

    active.update(wall=end-start, idle=end-start-active["gpu"],
                  ple_compute_overlap=overlap("KERNEL", "ple_H2D"),
                  compute_copy_overlap=overlap("KERNEL", "MEMCPY"),
                  upload_compute_overlap=overlap("KERNEL", "expert_H2D"),
                  recovery_compute_overlap=overlap("KERNEL", "expert_D2H"),
                  duplex_overlap=overlap("expert_H2D", "expert_D2H"))
    if hybrid:
        active.update(activation_compute_overlap=overlap("KERNEL", "activation_D2H"),
                      result_compute_overlap=overlap("KERNEL", "result_H2D"))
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


def decoder_runs(db, samples=None, hybrid=False, legacy=False):
    print("Union times overlap across categories. Only critical path terms are additive.",
          "Submission buckets include nested ranges. CUPTI stream and event edges, observed scheduling gaps.")
    for mode in ("q4-prefill", "q4-decode"):
        runs = db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text=? ORDER BY start",
                          (mode,)).fetchall()
        if not runs or (samples is not None and len(runs) != samples):
            raise ValueError(f"Unexpected {mode} samples: {len(runs)}")
        for i, row in enumerate(runs):
            print(mode, "sample", i, "first" if not i else "repeat")
            counts = decoder(db, *row, hybrid=hybrid, legacy=legacy)
            if not expert_projections(counts, 40 * 8 - counts["cpu_experts"], legacy) or counts["ple_H2D_copies"] != 1:
                raise ValueError("Incomplete expert or PLE trace")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--chain", action="store_true", help="M=1 activation, gate/up, SwiGLU, down")
    parser.add_argument("--decoder", action="store_true", help="Single-token prefill and decode NVTX ranges")
    parser.add_argument("--hybrid", action="store_true", help="Validate per-layer cpu=N marks and hybrid transfers")
    parser.add_argument("--samples", type=int, help="Require this many decoder samples per mode")
    parser.add_argument("--legacy-fp32", action="store_true", help="Archived decoder traces with FP32 gate/up")
    args = parser.parse_args()
    if args.legacy_fp32 and not args.decoder:
        parser.error("--legacy-fp32 requires --decoder")
    if args.hybrid and not args.decoder:
        parser.error("--hybrid needs --decoder")
    if args.samples is not None and (not args.decoder or args.samples < 1):
        parser.error("--samples needs --decoder and a positive count")
    if args.decoder:
        if args.chain:
            parser.error("--chain and --decoder are mutually exclusive")
        with sqlite3.connect(Path(args.trace).resolve().as_uri() + "?mode=ro", uri=True) as db:
            decoder_runs(db, args.samples, args.hybrid, args.legacy_fp32)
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

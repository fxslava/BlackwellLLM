"""Offline Max-Plus replay for one late-streamed wide Q4 prefill.

Requires Nsight Systems SQLite from a research build. Times in ns.
The observed path includes measured release gaps. Sensitivities retain
all host work, event generations and issue order. Use --joint for paired
expert DMA sensitivities after changing kernel costs and release gaps,
or --pipeline to vary expert issue, packing and graph-like scheduling.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict, namedtuple
from functools import partial
import heapq
import json
from pathlib import Path
import sqlite3
from statistics import median

PREFIX = "CUPTI_ACTIVITY_KIND_"
SYNCS = {"cudaStreamSynchronize", "cudaEventSynchronize", "cudaDeviceSynchronize", "cudaMemcpy"}
Job = namedtuple("Job", "a b stream kind name size")


def union_ns(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(b, end)
    return total


def load_gpu(db, bounds):
    jobs = {}
    for kind, field in (("KERNEL", "value,0"), ("MEMCPY", "copyKind,bytes"), ("MEMSET", "'reset',0")):
        link = "JOIN StringIds ON shortName=id" if kind == "KERNEL" else ""
        for a, b, cid, stream, name, size in db.execute(
                f"SELECT start,end,correlationId,streamId,{field} FROM {PREFIX}{kind} {link} "
                "WHERE start>=? AND start<?", bounds):
            if cid in jobs or b > bounds[1] or b < a:
                raise ValueError(f"Ambiguous or incomplete CUDA job {cid}")
            if kind == "MEMCPY":
                name = {1: "H2D", 2: "D2H", 8: "D2D"}[name]
                # Demand moves one record. Layer streaming moves eight.
                if size == 8*1769504 and name == "H2D":
                    name = "expert_" + name
            jobs[cid] = Job(a, b, stream, kind, name, size)
    return jobs


def layers_and_ranges(db, bounds, owner):
    # Associate GPU work with NVTX at CPU submission, independently of
    # completion. Keep the innermost matching label for exclusive totals.
    ranges = defaultdict(list)
    ends, spans = [], Counter()
    for a, b, tid, name in db.execute(
            "SELECT start,end,globalTid,text FROM NVTX_EVENTS "
            "WHERE start>=? AND end<=? AND text LIKE 'QSA.%' ORDER BY start DESC,end", bounds):
        ranges[tid].append((a, b, name[4:]))
    for a, b, name in reversed(ranges[owner]):
        if name == "layer":
            if ends and ends[-1] > a:
                raise ValueError("Overlapping decoder layers")
            ends.append(b)
            spans[(len(ends) - 1) % 40] += b-a
    if not ends or len(ends) % 40:
        raise ValueError(f"Expected whole 40-layer tiles, found {len(ends)} ranges")
    stacks = defaultdict(list)
    offsets = Counter()

    def active(tid, issued):
        stack = stacks[tid]
        while ranges[tid] and ranges[tid][-1][0] <= issued:
            lo, hi, name = ranges[tid].pop()
            while stack and stack[-1][0] <= lo:
                stack.pop()
            if name == "layer":
                offsets[tid] += 1
            stack.append((hi, name))
        while stack and stack[-1][0] <= issued:
            stack.pop()
        index = (offsets[tid]-1) % 40 if stack and stack[0][1] == "layer" else -1
        return index, stack[-1][1] if stack else "outside"

    return len(ends)//40, active, spans


def host_events(db, bounds, owner):
    """Interleave CUDA API submissions with measured std::async edges.

    Every issue starts one worker. An eager worker waits for the previous
    upload before entering its range. Issue, active worker and wait ranges
    therefore share ordinal order even if the threads start out of order.
    """
    markers = defaultdict(list)
    for a,b,tid,name in db.execute(
            "SELECT start,end,globalTid,text FROM NVTX_EVENTS WHERE start>=? AND end<=? "
            "AND text IN ('QSA.issue_upload','QSA.upload_worker','QSA.wait_upload') ORDER BY start", bounds):
        markers[name].append((a,b,tid))
    edges = []
    for i, (issue,worker,wait) in enumerate(zip(markers["QSA.issue_upload"],
            markers["QSA.upload_worker"],markers["QSA.wait_upload"],strict=True)):
        if (issue[2]!=owner or wait[2]!=owner or worker[2]==owner or
                not (issue[0]<=worker[0]<worker[1]<=wait[1] and issue[1]<=wait[0])):
            raise ValueError(f"unmatched layer upload {i}")
        edges.extend([(issue[0],issue[0],i,owner,"issue"),(worker[0],worker[0],i,worker[2],"begin"),
                      (worker[1],worker[1],i,worker[2],"finish"),(wait[0],wait[1],i,owner,"wait")])
    # Process wait at its end so worker completion is known at the join.
    def key(event):
        return event[1] if event[4]=="wait" else event[0]
    calls = db.execute(
        f"SELECT start,end,correlationId,globalTid,value FROM {PREFIX}RUNTIME "
        "JOIN StringIds ON nameId=id WHERE start>=? AND start<? ORDER BY start", bounds)
    return heapq.merge(sorted(edges,key=key),calls,key=key)



SCENARIOS = ("observed", "no_kv", "no_expert", "perfect_issue", "double_link",
             "half_kv", "tensor_score", "no_launch_gaps", "no_bank_pack", "coupled_expert")
Clock = namedtuple("Clock", "times path")


def joint_profiles(gap, reset, moe, gdn):
    """Integer percentages of measured service retained on the same DAG."""
    return {
        "no_gaps": {"device_gap": 0},
        "only_moe": {"moe": moe},
        "only_gdn": {"gdn": gdn},
        "only_reset": {"other_reset": reset},
        "scheduling": {"device_gap": gap, "other_reset": reset},
        "compute": {"moe": moe, "gdn": gdn},
        "joint": {"device_gap": gap, "other_reset": reset, "moe": moe, "gdn": gdn},
        "joint_no_gaps": {"device_gap": 0, "other_reset": reset, "moe": moe, "gdn": gdn},
    }


def pipeline_profiles(issue, pack, launch, gap):
    """Reduce expert submission and graph-eligible scheduling independently."""
    submit = {"expert_api": issue, "expert_gap": issue}
    packing = {"bank_pack": pack}
    graph = {"graph_launch": launch, "graph_gap": gap}
    return {
        "issue_api": {"expert_api": issue},
        "issue_gap": {"expert_gap": issue},
        "issue": submit,
        "packing": packing,
        "producer": submit | packing,
        "graph_launch": {"graph_launch": launch},
        "graph_gap": {"graph_gap": gap},
        "graph": graph,
        "pipeline": submit | packing | graph,
    }


def sensitivities(profiles):
    # For each profile rerun the same dependencies with full expert DMA,
    # 2x bandwidth (1 us setup retained), and no expert DMA. Most arcs have
    # identical service in all three worlds. Precompute their coefficients.
    # A refined target can also be a legacy role, e.g. graph_gap is
    # a subset of device_gap. Each profile discounts an arc only once.
    weights = {}
    zeros = (0,) * (3*len(profiles))

    def savings(d, role, half, target=None):
        if role == "expert_H2D":
            return (0, half, d)*len(profiles)
        key = role, target
        if key not in weights:
            weights[key] = tuple(100-p.get(target, p.get(role, 100)) for p in profiles.values())
            if not any(weights[key]):
                weights[key] = None
        if weights[key] is None:
            return zeros
        return tuple(v for pct in weights[key] for v in ((d*pct+50)//100,)*3)
    return savings


def projections(profiles, times, start, end):
    rows = {}
    for i, (name, costs) in enumerate(profiles.items()):
        full, faster, free = times[3*i:3*i+3]
        if not start <= free <= faster <= full <= end:
            raise ValueError(f"Non-monotonic projection {name}")
        rows[name] = dict(retained_pct=costs, wall_ns=full-start, saved_ns=end-full,
                          double_expert_saved_ns=full-faster, exposed_expert_ns=full-free)
    return rows


def join(x, y):
    return Clock(tuple(map(max, x.times, y.times)), y.path if y.times[0] > x.times[0] else x.path)


def advance(x, d, role, dma=None, coincident=0, *, extra=None, target=None):
    if d < 0:
        raise ValueError(f"Negative interval {role} {d}")
    if not d:
        return x
    # Keep one microsecond of setup in bandwidth and byte-reduction cases.
    half = max(0, d-1000)//2
    savings = (0, d if dma == "kv" else 0, d if dma == "expert" else 0,
               d if role == "dma_gap" else 0, half if dma else 0,
               half if dma == "kv" else 0, round(d*2/3) if role == "score" else 0,
               d if role == "device_gap" else 0, d if role == "bank_pack" else 0,
               d if dma == "expert" else coincident)
    if extra:
        savings += extra(d, role, half, target)
    chain = x.path.copy()
    chain[role] += d
    return Clock(tuple(t+d-s for t, s in zip(x.times, savings)), chain)


def classify(j, stage):
    if j.name == "expert_H2D":
        return "expert_H2D", "expert"
    if j.name == "D2H":
        if stage == "kv_persist":
            return "persist_D2H", "kv"
        if stage == "attention" and j.size % 8204 == 0:
            return "ids_D2H", "kv"
    if j.name == "H2D" and stage in ("kv_predict", "kv_service"):
        if j.size % 32768:
            return "table_H2D", "kv"
        return ("predict_H2D" if stage == "kv_predict" else "demand_H2D"), "kv"
    if j.kind != "KERNEL":
        return "other_" + j.name, None
    if stage == "kv_service":
        stage = "attention"
    if stage in ("expert_group", "expert_gpu", "shared_expert", "router"):
        stage = "moe"
    return stage, None


def matched(kernels, intervals):
    """Duration association for identical kernel names, geometry and layer.

    Selection on overlap biases long kernels. No causal inference.
    """
    lookup = {}
    for family in ("kv", "expert"):
        ends, starts = [], []
        for a, b in sorted(intervals[family]):
            if ends and a <= ends[-1]:
                ends[-1] = max(ends[-1], b)
            else:
                starts.append(a)
                ends.append(b)
        lookup[family] = starts, ends
    cells = defaultdict(lambda: defaultdict(list))
    for key, a, b in kernels:
        mask = []
        for family, (starts, ends) in lookup.items():
            pos = bisect_right(ends, a)
            if pos < len(starts) and starts[pos] < b:
                mask.append(family)
        cells[key]["+".join(mask)].append(b-a)
    result = {}
    for family in lookup:
        base = busy = n = pairs = 0
        for obs in cells.values():
            if len(obs[""]) >= 5 and len(obs[family]) >= 3:
                count = len(obs[family])
                n += count
                pairs += 1
                base += count*median(obs[""])
                busy += count*median(obs[family])
        result[family] = dict(cells=pairs, jobs=n, baseline_ns=base, busy_ns=busy,
                              delta_pct=100*(busy/base-1) if base else None)
    return result


def replay(db, prefix=None, joint=None, pipeline=None):
    profiles = joint_profiles(*joint) if joint else {}
    if pipeline:
        profiles.update(pipeline_profiles(*pipeline))
    step = partial(advance, extra=sensitivities(profiles)) if profiles else advance

    (start, end, owner), = db.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='wave3.prefill'")
    dropped = any("CUPTI dropped" in str(row) for row in db.execute("SELECT * FROM DIAGNOSTIC_EVENT"))
    if prefix is not None:
        if prefix < 1:
            raise ValueError("Expected positive tile count")
        end, = db.execute("""SELECT end FROM NVTX_EVENTS WHERE text='QSA.kv_publish'
            AND start>=? AND end<=? ORDER BY start LIMIT 1 OFFSET ?""",
                          (start, end, prefix-1)).fetchone()
        if db.execute(f"SELECT max(end) FROM {PREFIX}KERNEL").fetchone()[0] < end:
            raise ValueError("Prefix extends past CUDA data")
    elif dropped:
        raise ValueError("Incomplete CUDA trace. Retry with periodic flushing.")
    bounds = start, end
    tiles, label, _ = layers_and_ranges(db, bounds, owner)
    jobs = load_gpu(db, bounds)
    geometry = {cid: dims for cid, *dims in db.execute(
        f"SELECT correlationId,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ "
        f"FROM {PREFIX}KERNEL WHERE start>=? AND start<?", bounds)}
    records = {cid: (s, gen) for cid, s, gen in db.execute(
        f"SELECT e.correlationId,e.streamId,e.eventSyncId FROM {PREFIX}CUDA_EVENT e "
        f"JOIN {PREFIX}RUNTIME r USING(correlationId) WHERE r.start>=? AND r.start<?", bounds)}
    syncs = {cid: (s, gen) for cid, s, gen in db.execute(
        f"SELECT correlationId,streamId,eventSyncId FROM {PREFIX}SYNCHRONIZATION "
        "WHERE start>=? AND start<?", bounds)}
    # Preserve a shared lane per direction across streams when submissions agree
    # with physical order. Count exceptions instead of inventing causal edges.
    previous, lane, transfers = {}, {}, {}
    for cid, j in sorted(jobs.items(), key=lambda item: item[1].a):
        if j.name in ("H2D", "expert_H2D", "D2H"):
            direction = j.name[-3:]
            if direction in lane and jobs[lane[direction]].b <= j.a:
                previous[cid] = lane[direction]
            lane[direction] = cid

    zero = Clock((start,)*(len(SCENARIOS)+3*len(profiles)), Counter())
    hosts, streams, events, releases, completed = {}, {}, {}, {}, {}
    worker = zero
    intervals = defaultdict(list)
    work, sizes, counts, api_time = Counter(), Counter(), Counter(), Counter()
    kernels = []
    # Prefix integral of expert DMA. Optionally attribute concurrent
    # compute-stream gaps to copy interference for sensitivity analysis.
    begin, finish, area = [], [], [0]
    for a, b in sorted((j.a,j.b) for j in jobs.values() if j.name == "expert_H2D"):
        if finish and finish[-1] > a:
            raise ValueError("Overlapping bank transfers")
        begin.append(a)
        finish.append(b)
        area.append(area[-1]+b-a)

    def integral(t):
        k = bisect_right(finish, t)
        return area[k]+(max(0,t-begin[k]) if k<len(begin) else 0)

    # Split host gaps at phase boundaries, including the end of publication.
    edges = []
    for a, b, tid, name in db.execute("""SELECT start,end,globalTid,substr(text,5)
            FROM NVTX_EVENTS WHERE start>=? AND end<=? AND
            text IN ('QSA.kv_publish','QSA.kv_persist','QSA.kv_predict','QSA.kv_service')
            ORDER BY start""", bounds):
        edges.extend([(a,a,0,tid,"boundary"), (b,b,0,tid,"boundary")])
        api_time[name+"_inclusive"] += b-a
    # Add leaf host work to the CUDA API sequence. Publish contains an
    # event query, so split the enclosing range at its API boundaries.
    markers = db.execute("""SELECT start,end,0,globalTid,substr(text,5)
        FROM NVTX_EVENTS WHERE start>=? AND end<=? AND
        text IN ('QSA.kv_lookup','QSA.kv_pack','QSA.bank_pack') ORDER BY start""", bounds)
    calls = host_events(db, bounds, owner)
    for a, b, cid, tid, api in heapq.merge(calls, markers, sorted(edges), key=lambda x: x[1] if x[4]=="wait" else x[0]):
        host = hosts.get(tid, zero)
        if api == "begin":
            host = join(releases.pop(cid), worker)
        if api.startswith("cu") and not api.startswith("cuda"):
            continue
        _, gap_stage = label(tid, a-1)
        gap = "worker_cpu" if tid != owner else "owner_cpu"
        if gap_stage in ("kv_service", "kv_predict", "kv_publish", "kv_persist"):
            gap = gap_stage + "_cpu"
        host = step(host, a-host.times[0], gap)
        if api == "issue":
            releases[cid] = host
        elif api == "finish":
            completed[cid] = worker = host
        elif api == "wait":
            host = join(host, completed.pop(cid))
            host = step(host, b-host.times[0], "worker_join_tail")
            counts["banks"] += 1
            counts["bank_wait_ns"] += b-a
        elif api in ("kv_pack", "bank_pack", "kv_lookup"):
            host = step(host, b-a, api)
            api_time[api] += b-a
        elif api.startswith("cuda"):
            api = api.split("_")[0]
            sync = api in SYNCS
            kind = "sync" if sync else "launch" if api.startswith("cudaLaunch") else "api"
            api_time[("owner_" if tid == owner else "worker_")+kind] += b-a
            dep = zero
            if api == "cudaEventRecord":
                stream, gen = records[cid]
                events[gen] = join(host, streams.get(stream, zero))
            elif api in ("cudaEventSynchronize", "cudaStreamWaitEvent"):
                stream, gen = syncs[cid]
                if gen not in events:
                    counts["external_event"] += 1
                dep = events.get(gen, zero)
                if api == "cudaStreamWaitEvent":
                    streams[stream] = join(streams.get(stream, zero), join(dep, host))
            job = jobs.pop(cid, None)
            host_target = None
            if job:
                layer, stage = label(tid, a)
                role, dma = classify(job, stage)
                gap_target = None
                if dma == "expert":
                    gap_target = "expert_gap"
                    if api == "cudaMemcpyAsync":
                        host_target = "expert_api"
                elif job.kind == "KERNEL" and role in ("gdn", "attention", "moe"):
                    gap_target = "graph_gap"
                    if kind == "launch":
                        host_target = "graph_launch"
                task = join(host, streams.get(job.stream, zero))
                if cid in previous:
                    prior = transfers.get(previous[cid])
                    if prior:
                        task = join(task, prior)
                    else:
                        counts["link_reorder"] += 1
                coincident = 0
                if job.kind == "KERNEL" and job.a > task.times[0]:
                    coincident = integral(job.a)-integral(task.times[0])
                task = step(task, job.a-task.times[0], "dma_gap" if dma else "device_gap",
                            coincident=coincident, target=gap_target)
                duration = job.b-job.a
                streams[job.stream] = step(task, duration, role, dma)
                work[role] += duration
                pair = job.a, job.b
                intervals["gpu"].append(pair)
                if job.size:
                    sizes[role] += job.size
                    transfers[cid] = streams[job.stream]
                if dma:
                    intervals[dma].append(pair)
                    intervals[role].append(pair)
                if job.kind == "KERNEL":
                    intervals["compute"].append(pair)
                    kernels.append(((layer, role, *geometry[cid]), *pair))
            elif kind == "launch":
                raise ValueError(f"Missing GPU work {cid}")
            if sync:
                if api == "cudaStreamSynchronize":
                    dep = streams.get(syncs[cid][0], zero)
                elif api == "cudaDeviceSynchronize":
                    for other in streams.values():
                        dep = join(dep, other)
                elif api == "cudaMemcpy" and job:
                    dep = streams[job.stream]
                if dep.times[0] <= b:
                    host = join(host, dep)
                else:
                    counts["early_"+api] += 1
            host = step(host, b-host.times[0], "sync_tail" if sync else kind, target=host_target)
        hosts[tid] = host
    if jobs or releases or completed or counts["banks"] != 40*tiles:
        raise ValueError(f"Incomplete trace {len(jobs)} unmatched jobs, {counts}")
    if sizes["expert_H2D"] != tiles*18119720960:
        raise ValueError("Unexpected streamed volume")
    root = hosts[owner]
    root = step(root, end-root.times[0], "owner_cpu")
    if sum(root.path.values()) != end-start:
        raise ValueError("Invalid critical path")
    if sizes["ids_D2H"] != tiles*1024*10*8204 or sizes["persist_D2H"] != tiles*1024*10*2048:
        raise ValueError("Expected complete, aligned RAM tiles")
    active = {k: union_ns(v) for k, v in intervals.items()}
    overlap = {k: active[k]+active["compute"]-union_ns(v+intervals["compute"])
               for k, v in intervals.items() if k not in ("compute", "gpu")}
    families = {}
    for family, members in (("expert", ["expert_H2D"]),
                            ("kv", ["ids_D2H","persist_D2H","table_H2D","demand_H2D","predict_H2D"])):
        payload = sum(sizes[m] for m in members)
        families[family] = dict(bytes=payload, GBps=payload/active[family],
                                overlap_pct=100*overlap[family]/active[family],
                                uncovered_ns=active[family]-overlap[family],
                                chain_ns=sum(root.path[m] for m in members))
    data = dict(prefix=prefix, capture_dropped_records=dropped, tiles=tiles, families=families, streams=len(streams), wall_ns=end-start, counts=counts,
                idle_ns=end-start-active["gpu"], bytes=sizes, gpu_ns=work,
                active_ns=active, overlap_ns=overlap, critical_ns=root.path,
                saved_ns=dict(zip(SCENARIOS, (end-t for t in root.times))),
                host_ns=api_time, duration_association=matched(kernels, intervals))
    if profiles:
        data["projections"] = projections(profiles, root.times[len(SCENARIOS):], start, end)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--prefix", type=int, help="Diagnostic only. Stop at Nth KV publication, even in a truncated report")
    scope.add_argument("--trial", type=Path, help="independent CLI timing JSON")
    parser.add_argument("--joint", type=int, nargs=4, metavar=("GAP", "RESET", "MOE", "GDN"),
                        help="Percent of each measured cost retained (0..100). Add paired expert DMA projections.")
    parser.add_argument("--pipeline", type=int, nargs=4, metavar=("ISSUE", "PACK", "LAUNCH", "GAP"),
                        help="Retained %% for expert API/release, packing, and GDN/attention/MoE kernel launch and gap.")
    args = parser.parse_args()
    for option in ("joint", "pipeline"):
        if any(not 0 <= x <= 100 for x in getattr(args, option) or ()):
            parser.error(f"--{option} expects percentages between 0 and 100")
    with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
        data = replay(db, args.prefix, args.joint, args.pipeline)
    if args.trial:
        row, = json.loads(args.trial.read_bytes())["rows"]
        if (row["prompt_tokens"] != data["tiles"]*1024 or row["tiled"] or
                row["stream_bytes"] != data["bytes"]["expert_H2D"]):
            raise ValueError("Mismatched CLI geometry, overflow or expert traffic")
        data["cli_ms"] = row["prefill_ms"]
        data["error_ms"] = data["wall_ns"]/1e6-row["prefill_ms"]
        if abs(data["error_ms"]) > row["prefill_ms"]*.001:
            raise ValueError("CLI time differs by more than 0.1%")
    print(json.dumps(data, indent=2))

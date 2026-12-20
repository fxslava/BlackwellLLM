"""Attribute release gaps in a complete QSA replay to observed intervals.

Follow the winning FIFO, event, thread and transfer predecessors using the
same observed timestamps and tie order as q4_replay. Retain only gap nodes.
Report correlations with owner activity. No WDDM scheduling data is assumed.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3

from q4_replay import PREFIX, SYNCS, classify, host_events, layers_and_ranges, load_gpu


def attribute(db, *, transfers_only=False, on_gap=None):
    (start, end, owner), = db.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='wave3.prefill'")
    if any("CUPTI dropped" in str(row) for row in db.execute("SELECT * FROM DIAGNOSTIC_EVENT")):
        raise ValueError("Incomplete trace")
    bounds = start, end
    tiles, label, _ = layers_and_ranges(db, bounds, owner)
    jobs = load_gpu(db, bounds)
    sizes = dict(db.execute(f"SELECT correlationId,bytes FROM {PREFIX}MEMSET WHERE start>=? AND start<?", bounds))
    records = {cid: (s, gen) for cid, s, gen in db.execute(
        f"SELECT e.correlationId,e.streamId,e.eventSyncId FROM {PREFIX}CUDA_EVENT e "
        f"JOIN {PREFIX}RUNTIME r USING(correlationId) WHERE r.start>=? AND r.start<?", bounds)}
    syncs = {cid: (s, gen) for cid, s, gen in db.execute(
        f"SELECT correlationId,streamId,eventSyncId FROM {PREFIX}SYNCHRONIZATION "
        "WHERE start>=? AND start<?", bounds)}
    previous, lane, transfers = {}, {}, {}
    expert_starts, expert_ends = [], []
    for cid, j in sorted(jobs.items(), key=lambda item: item[1].a):
        if j.name == "expert_H2D":
            expert_starts.append(j.a)
            expert_ends.append(j.b)
        if j.name in ("H2D", "expert_H2D", "D2H"):
            direction = j.name[-3:]
            if direction in lane and jobs[lane[direction]].b <= j.a:
                previous[cid] = lane[direction]
            lane[direction] = cid

    # Clocks contain a timestamp, a reverse link and the last edge type.
    # Host-only subranges carry no extra joins, so need no separate nodes.
    def latest(x, y):
        return y if y[0] > x[0] else x

    zero = worker = (start, None, "initial")
    hosts, streams, events, releases, completed = {}, {}, {}, {}, {}
    starts, ends, api_names = [], [], []
    reset_bytes, reset_work, reset_counts, owner_api = Counter(), Counter(), Counter(), Counter()
    for a, b, cid, tid, api in host_events(db, bounds, owner):
        host = hosts.get(tid, zero)
        if api == "begin":
            host = latest(releases.pop(cid), worker)
        if api.startswith("cu") and not api.startswith("cuda"):
            continue
        host = (a, host[1], "submission")
        if api == "issue":
            releases[cid] = host
        elif api == "finish":
            completed[cid] = worker = host
        elif api == "wait":
            host = latest(host, completed.pop(cid))
        elif api.startswith("cuda"):
            api = api.split("_")[0]
            if tid == owner:
                starts.append(a)
                ends.append(b)
                api_names.append(api)
                owner_api[api] += b-a
            dep = zero
            if api == "cudaEventRecord":
                stream, gen = records[cid]
                events[gen] = latest(host, streams.get(stream, zero))
            elif api in ("cudaEventSynchronize", "cudaStreamWaitEvent"):
                stream, gen = syncs[cid]
                dep = events.get(gen, zero)
                if api == "cudaStreamWaitEvent":
                    wait = latest(dep, host)
                    streams[stream] = latest(streams.get(stream, zero), (wait[0], wait[1], "event_wait"))
            job = jobs.pop(cid, None)
            if job:
                _, stage = label(tid, a)
                role, dma = classify(job, stage)
                task = latest(host, streams.get(job.stream, zero))
                if cid in previous:
                    task = latest(task, transfers.get(previous[cid], zero))
                name = job.name
                if cid in sizes:
                    size = sizes[cid]
                    name = "reset_" + (str(size) if size <= 224 else "large")
                    reset_bytes[name] += size
                    reset_work[name] += job.b-job.a
                    reset_counts[name] += 1
                edge, prev, source = task
                if bool(dma) == transfers_only and job.a > edge:
                    prev = (prev, edge, job.a, b, source, stage, role if dma else name)
                streams[job.stream] = (job.b, prev, "stream")
                if job.size:
                    transfers[cid] = streams[job.stream]
            elif api.startswith("cudaLaunch"):
                raise ValueError(f"Missing device job {cid}")
            if api in SYNCS:
                if api == "cudaStreamSynchronize":
                    dep = streams.get(syncs[cid][0], zero)
                elif api == "cudaDeviceSynchronize":
                    for other in streams.values():
                        dep = latest(dep, other)
                elif api == "cudaMemcpy" and job:
                    dep = streams[job.stream]
                if dep[0] <= b:
                    host = latest(host, dep)
        hosts[tid] = (b, host[1], "host")
    if jobs or releases or completed:
        raise ValueError("Incomplete CUDA activity")

    counts = defaultdict(Counter)
    link = hosts[owner][1]
    total = 0
    while link:
        link, a, b, returned, source, stage, name = link
        d = b-a
        if on_gap is not None:
            on_gap(a, b, returned, source, name)
        total += d
        counts["stage_ns"][stage] += d
        counts["job_ns"][name] += d
        counts["edge_ns"][source] += d
        bucket = next((str(u) for u in (1, 5, 10, 25, 50, 100, 250, 500, 1000)
                       if d < 1000*u), "inf")
        counts["upper_us_count"][bucket] += 1
        counts["upper_us_ns"][bucket] += d
        inside = max(0, min(b, returned)-a)
        counts["issue_ns"]["in_own_api"] += inside
        counts["issue_ns"]["after_return"] += d-inside
        if returned <= a:
            counts["issue_ns"]["already_queued_at_release"] += d
        i = bisect_right(expert_ends, a)
        while i < len(expert_starts) and expert_starts[i] < b:
            counts["expert_dma_ns"][stage] += min(b, expert_ends[i])-max(a, expert_starts[i])
            i += 1
        i = bisect_right(ends, a)
        other = d
        while i < len(starts) and starts[i] < b:
            elapsed = min(b, ends[i])-max(a, starts[i])
            counts["owner_ns"][api_names[i]] += elapsed
            other -= elapsed
            i += 1
        counts["owner_ns"]["between"] += other
    return dict(tiles=tiles, gap_ns=total, reset_bytes=reset_bytes, reset_counts=reset_counts,
                reset_ns=reset_work, owner_api_ns=owner_api, **counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--dma", action="store_true", help="Analyze transfer release gaps instead of compute and reset gaps")
    parser.add_argument("--replay", type=Path, help="Require agreement with q4_replay JSON")
    args = parser.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
        data = attribute(db, transfers_only=args.dma)
    if args.replay:
        report = json.loads(args.replay.read_bytes())
        role = "dma_gap" if args.dma else "device_gap"
        if data["tiles"] != report["tiles"] or data["gap_ns"] != report["critical_ns"].get(role, 0):
            raise ValueError("Mismatched winning chain")
    print(json.dumps(data, indent=2))

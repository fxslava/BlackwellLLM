"""Compare connected Nsight node captures without assuming one kernel per API."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from q4_replay import union_ns


def measure(path):
    row, = json.loads((path / "turn.json").read_bytes())["rows"]
    if not (path / "verified").is_file():
        raise ValueError("Missing verified CLI result")
    with sqlite3.connect((path / "turn.sqlite").resolve().as_uri() + "?mode=ro", uri=True) as db:
        if any("CUPTI dropped" in str(x) for x in db.execute("SELECT * FROM DIAGNOSTIC_EVENT")):
            raise ValueError("Dropped trace records")
        (start, end, owner), = db.execute(
            "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='wave3.prefill'")
        bounds = start, end
        if abs(end - start - row["prefill_ms"] * 1e6) > (end - start) * .001:
            raise ValueError("Mismatched CLI and NVTX timings")
        kernels = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL "
                                  "WHERE start>=? AND end<=?", bounds))
        nodes, = db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL "
                            "WHERE start>=? AND end<=? AND graphNodeId>0", bounds).fetchone()
        copies = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                                 "WHERE start>=? AND end<=?", bounds))
        resets = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET "
                                 "WHERE start>=? AND end<=?", bounds))
        bursts = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                                 "WHERE start>=? AND end<=? AND bytes=14156032 AND copyKind=1", bounds))
        if len(bursts) * 14156032 != row["stream_bytes"]:
            raise ValueError("Incomplete expert DMA trace")
        calls, ns = Counter(), Counter()
        for name, count, duration in db.execute(
                "SELECT s.value,count(*),sum(r.end-r.start) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON s.id=r.nameId WHERE r.start>=? AND r.end<=? AND r.globalTid=? "
                "GROUP BY 1", (*bounds, owner)):
            api = name.split("_v")[0]
            if any(key in api for key in ("Launch", "Graph", "Capture")):
                calls[api] += count
                ns[api] += duration
    compute = union_ns(kernels)
    dma = union_ns(bursts)
    return dict(kernel_count=len(kernels), graph_nodes=nodes, active_ns=compute, wall_ns=end-start,
                idle_ns=end-start-union_ns(kernels+copies+resets),
                expert_overlap_pct=100*(compute+dma-union_ns(kernels+bursts))/dma,
                calls=calls, owner_ns=ns, owner_total_ns=sum(ns.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct", type=Path)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    base, trial = measure(args.direct), measure(args.graph)
    if base["calls"]["cudaGraphLaunch"] or not trial["calls"]["cudaGraphLaunch"]:
        raise ValueError("Expected direct then graph")
    if base["kernel_count"] != trial["kernel_count"]:
        raise ValueError("Unequal kernel populations. Check --cuda-graph-trace=node and trajectory")
    print(json.dumps(dict(direct=base, graph=trial), indent=2))

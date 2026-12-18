"""Max-plus replay for Golden's fixed, serialized Q4 route (Nsight Systems SQLite)."""
import argparse
from collections import Counter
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--chain", action="store_true", help="M=1 activation, gate/up, SwiGLU, down")
    args = parser.parse_args()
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

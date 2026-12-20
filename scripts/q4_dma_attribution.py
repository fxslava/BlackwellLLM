"""Cross-check winning DMA release intervals against owner route readback."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sqlite3

from q4_gaps import attribute
from q4_replay import PREFIX


def measure(db, report):
    (start, end, owner), = db.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='wave3.prefill'")
    copies = list(db.execute(f"""
        SELECT r.start,r.end,m.start,m.end,m.bytes,m.copyKind,m.srcKind,m.dstKind,r.globalTid
        FROM {PREFIX}MEMCPY m JOIN {PREFIX}RUNTIME r USING(correlationId)
        WHERE m.start>=? AND m.end<=? ORDER BY r.start""", (start, end)))
    # Full 1024-row tiles, eight int IDs and eight float probabilities per token.
    # In the Wave 7 trace the 32 KiB pageable reads are exclusive to the router.
    reads = [(x, y) for x, y, _, _, n, k, _, dst, tid in copies
             if n == 32768 and k == 2 and dst == 0 and tid == owner]
    ends = [y for _, y in reads]

    def overlap(a, b):
        i = bisect_right(ends, a)
        total = 0
        while i < len(reads) and reads[i][0] < b:
            x, y = reads[i]
            total += min(y, b)-max(x, a)
            i += 1
        return total

    stages, api, slots = Counter(), Counter(), Counter()

    def observe(a, b, returned, source, role):
        inside = max(a, min(returned, b))
        family = "expert" if role == "expert_H2D" else "kv"
        stages[family+"_inside"] += inside-a
        stages[family+"_after"] += b-inside
        if family == "expert":
            stages["expert_inside_read"] += overlap(a, inside)
            stages["expert_after_read"] += overlap(inside, b)

    trace = attribute(db, transfers_only=True, on_gap=observe)
    if trace["gap_ns"] != report["critical_ns"]["dma_gap"]:
        raise ValueError("Wrong trace or replay")
    bursts = [(x, y, a, b, src) for x, y, a, b, n, k, src, _, tid in copies
              if n == 14156032 and k == 1 and tid != owner]
    if len(bursts) != 32*40*trace["tiles"]:
        raise ValueError("Expected 32 eight-record bursts per streamed bank")
    for i, (x, y, a, b, src) in enumerate(bursts):
        api["pinned_count"] += int(src == 1)
        api["duration_ns"] += y-x
        if y-x >= 1000000:
            api["slow_count"] += 1
            api["slow_ns"] += y-x
            api["slow_in_route_ns"] += overlap(x, y)
            slots[i%32] += 1
        api["queue_nonempty"] += int(i%32 != 0 and bursts[i-1][3] > x)
        api["recycling_violation"] += int(i%32 >= 2 and bursts[i-2][3] > x)
    return dict(bursts=len(bursts), reads=len(reads), api=api, slow_slots=slots,
                chain_ns=stages, release_ns=trace["edge_ns"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("replay", type=Path)
    args = p.parse_args()
    with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
        data = measure(db, json.loads(args.replay.read_bytes()))
    print(json.dumps(data, indent=2))

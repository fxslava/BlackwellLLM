"""Summarize private Wave 16.1 GPU delivery captures without embedding model data."""
import argparse
import csv
import json
import math
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

STRIDE = 1769504


def summarize(rows):
    if not rows:
        raise ValueError("empty measurement bucket")
    out = {"count": len(rows)}
    for key in rows[0]:
        values = sorted(r[key] for r in rows if r[key] is not None)
        if values:
            if len(values) != len(rows):
                out[key + "_count"] = len(values)
            out[key] = [round(x, 3) for x in (
                statistics.median(values), values[math.ceil(.95 * len(values)) - 1],
                values[math.ceil(.99 * len(values)) - 1])]
    return out


def micro(path):
    grouped = defaultdict(list)
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            arm = record.pop("arm")
            n = int(record.pop("misses"))
            key = (n, arm)
            if int(record.pop("iteration")) != len(grouped[key]):
                raise ValueError("missing or duplicate sample")
            v = {k: float(x) for k, x in record.items()}
            v["resident_us"] = v["hit_end"] - v["hit_start"]
            v["delivery_us"] = v["delivery_end"] - v["delivery_start"]
            v["compute_us"] = v["cold_end"] - v["scales_start"]
            if min(v.values()) < 0:
                raise ValueError("invalid timestamps")
            grouped[key].append(v)
    if len(grouped) != 127 or len(set(map(len, grouped.values()))) != 1:
        raise ValueError("incomplete sweep")
    return {f"{n}/{arm}": summarize(rows) for (n, arm), rows in grouped.items()}


def capture(path, csv_path, mode, pairs=None):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        events = db.execute("""
            WITH gpu AS (
                SELECT k.start, k.end, k.correlationId, s.value AS name
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                UNION ALL
                SELECT start, end, correlationId, 'CE'
                FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 AND bytes=1769504
            )
            SELECT g.name, g.start, g.end, r.start, r.end
            FROM gpu g LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.correlationId=g.correlationId ORDER BY g.start
        """).fetchall()
    with csv_path.open(newline="") as f:
        routes = list(csv.reader(f))
    groups = []
    active = None
    for evt in events:
        if evt[0] == "router_topk":
            if active is not None:
                raise ValueError("missing scatter")
            active = [evt]
        elif active is not None:
            active.append(evt)
            if evt[0] == "decode_scatter":
                groups.append(active)
                active = None
    if len(routes) != len(groups) or active is not None or len(routes) % 40:
        raise ValueError(f"{mode}: routing rows {len(routes)} vs GPU groups {len(groups)}")
    buckets = defaultdict(list)
    copies = 0
    misses = 0
    for i, (events, route) in enumerate(zip(groups, routes)):
        if int(route[0]) != i % 40:
            raise ValueError("invalid layer ordering")
        n = 8 - int(route[1]).bit_count()
        misses += n
        t0 = events[0][2]
        ce = [e for e in events if e[0] == "CE"]
        copies += len(ce)
        sm = [e for e in events if e[0] == "sm_stage_host"]
        early = [e for e in events if e[0].startswith(("early_", "mapped_expert_"))]
        computed = [e for e in events if e[0].startswith("bank_")]
        lookup = next(e for e in events if e[0] == "residency_lookup")
        path = mode
        if mode == "adaptive":
            path = "direct" if n == 1 else "sm" if n <= 3 else "baseline"
        mapped = n and path in ("direct", "promote")
        if (path == "baseline" and len(ce) != n or
                path in ("direct", "sm") and ce or
                n and path == "sm" and len(sm) != 1 or
                not early or len(ce) > n):
            raise ValueError(f"{mode}: inconsistent GPU activities in row {i}")
        # A mixed mapped kernel cannot be split by expert from CUPTI spans.
        # Include the mapped scalar load in lookup as the first access proxy.
        bulk = early if mapped else sm if n and path == "sm" else ce
        first = lookup if mapped else bulk[0] if bulk else None
        def dt(a, b):
            return (a - b) / 1000

        def intersect(left, right):
            return sum(max(0, min(a[2], b[2]) - max(a[1], b[1]))
                       for a in left for b in right) / 1000

        busy = sum(dt(b, a) for _, a, b, _, _ in bulk)
        last = max(early[-1][2], bulk[-1][2] if bulk else 0, ce[-1][2] if ce else 0)
        row = dict(
            delivery_busy_us=busy, ce_copies=len(ce),
            first_us=dt(first[1], t0) if first else None,
            bulk_us=dt(bulk[0][1], t0) if bulk else None,
            api_end_to_first_us=dt(first[1], first[4]) if first else None,
            api_start_from_router_us=dt(first[3], t0) if first else None,
            ce_api_us=sum(dt(e[4], e[3]) for e in ce),
            overlap_resident_us=intersect(bulk, early) if not mapped and 0 < n < 8 else None,
            promotion_overlap_us=intersect(ce, early) if mode == "promote" and ce else None,
            exposed_after_early_us=max(0., dt(last, early[-1][2])) if not mapped else None,
            cold_compute_us=dt(computed[-1][2], computed[0][1]) if computed else None,
            post_join_gap_us=dt((computed or [events[-1]])[0][1], last),
            span_us=dt(events[-1][2], t0),
            payload_GBs=n * STRIDE / (1000 * busy) if busy else None)
        if pairs is not None:
            pairs[(i, tuple(route[1:12]))] = (n, row)
        buckets[str(n)].append(row)
        buckets["all"].append(row)
    return dict(copies=copies, misses=misses, groups={k: summarize(v) for k, v in buckets.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--captures", nargs="*", default=[])
    parser.add_argument("--reference", choices=("baseline", "repeat"), default="baseline")
    args = parser.parse_args()
    output = {"statistics": ["p50", "p95", "p99"], "isolated": micro(args.input / "delivery.csv")}
    if args.captures:
        folder = args.input / "captures"
        pairs = defaultdict(dict)
        output["integrated"] = {}
        for mode in args.captures:
            output["integrated"][mode] = capture(
                folder / ("ns-" + mode) / "turn.sqlite", folder / (mode + ".csv"),
                "baseline" if mode == "repeat" else mode, pairs[mode])
        if args.reference not in pairs:
            parser.error("include the reference arm in --captures")
        output["reference"] = args.reference
        output["paired"] = {}
        reference = pairs[args.reference]
        for mode, observations in pairs.items():
            if mode == args.reference:
                continue
            groups = defaultdict(list)
            for key, (n, row) in observations.items():
                # Same token and layer, same hit mask and ordered expert IDs.
                if key in reference:
                    delta = reference[key][1]["span_us"] - row["span_us"]
                    groups[str(n)].append({"saved_us": delta})
                    groups["all"].append({"saved_us": delta})
            output["paired"][mode] = {
                k: dict(**summarize(v), wins=sum(x["saved_us"] > 0 for x in v),
                        mean_saved_us=round(statistics.mean(x["saved_us"] for x in v), 3))
                for k, v in groups.items()}
    print(json.dumps(output, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()


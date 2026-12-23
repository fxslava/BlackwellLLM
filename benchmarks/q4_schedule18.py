"""Audit synchronized Wave 18 probe windows, ordinary and optional Nsight mode.

python -B benchmarks/q4_schedule18.py schedule.csv [micro.sqlite]
The second argument expects trace.csv next to schedule.csv, initialized by
the executable --trace option. Nsight requires node-level CUDA and NVTX.
"""

import argparse
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
import csv
from itertools import groupby
from pathlib import Path
import sqlite3

BYTES = 1769504
COLUMNS = ["order", "copies", "kib", "stream", "span", "depth"]


def quantile(xs, q=50):
    return sorted(xs)[(len(xs) * q - 1) // 100]


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def expected():
    for order in (
        "compute",
        "dma",
        "between",
        "advance",
        "ahead",
        "joined",
        "wait",
        "embedded",
    ):
        for n in (0, 1, 2, 4, 8):
            yield order, n, 0, "nb", 0, 0
        for cfg in ("legacy", "hi_compute", "hi_dma"):
            yield order, 4, 0, cfg, 0, 0
        for c in (64, 128, 256, 512, 1024):
            yield order, 4, c, "nb", 0, 0
    for order in ("compute", "dma"):
        for n in (0, 3):
            for span in (1, 2, 4, 8, 16, 40):
                yield order, n, 0, "nb", span, 40
        for d in (1, 2, 4, 8, 16):
            yield order, 3, 0, "nb", 1, d


def trials(path, trace):
    seen = defaultdict(set)
    with path.open(newline="", encoding="utf-8-sig") as src:
        items = (
            {k: v if k in ("order", "stream") else int(v) for k, v in row.items()}
            for row in csv.DictReader(src)
        )

        def key(r):
            return tuple(r[k] for k in COLUMNS), r["block"], r["rep"]

        for (case, block, rep), records in groupby(items, key):
            assert (block, rep) not in seen[case]
            seen[case].add((block, rep))
            rows = list(records)
            r = rows[0]
            count = 40 if r["span"] else 1
            assert len(rows) == count
            for i, t in enumerate(rows):
                assert t["layer"] == i and t["trace"] == trace
                assert (
                    t["drained_ns"]
                    >= t["submit_ns"]
                    >= t["copy_api_ns"] + t["fence_ns"]
                )
            points = [t[k + str(i)] for t in rows for i in range(5) for k in ("s", "e")]
            assert points[0] == 0 and points == sorted(points)
            yield case, r, points
    assert set(seen) == set(expected())
    for case, ids in seen.items():
        reps = (1 if case[4] else 3) if trace else (6 if case[4] else 35)
        assert ids == {(i, j) for i in range(3) for j in range(reps)}


def gaps(points, span):
    # Repeated (router, producer, scatter, merge, residual) sequences.
    g = [b - a for a, b in zip(points[1::2], points[2::2])]
    entry = g[4::5]
    boundaries = [dt for i, dt in enumerate(entry, 1) if i % span == 0]
    return dict(
        front=g[0::5],
        pre=g[1::5],
        post=g[2::5],
        residual=g[3::5],
        next=entry,
        boundary=boundaries,
    )


def time_index(rows):
    data = list(rows)
    starts = [r[0] for r in data]

    def read(lo, hi):
        records = data[bisect_left(starts, lo) : bisect_left(starts, hi)]
        assert all(lo <= a < b <= hi for a, b, *_ in records)
        return records

    return read


def busy(intervals):
    end = total = 0
    for a, b, *_ in sorted(intervals):
        total += max(0, b - max(end, a))
        end = max(end, b)
    return total


def physical(path, database):
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        windows = list(
            db.execute(
                "SELECT start,end FROM NVTX_EVENTS WHERE text='W18.trial' ORDER BY start"
            )
        )
        assert all(a[1] <= b[0] for a, b in zip(windows, windows[1:]))
        kernels = time_index(
            db.execute(
                "SELECT start,end,gridX,graphNodeId,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
            )
        )
        copies = time_index(
            db.execute(
                "SELECT start,end,bytes,copyKind,srcKind,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
            )
        )
        runtime = {
            cid: (a, b)
            for a, b, cid in db.execute(
                "SELECT start,end,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
            )
        }
    for (lo, hi), (case, r, _) in zip(windows, trials(path, True), strict=True):
        ks = kernels(lo, hi)
        cs = copies(lo, hi)
        count = 40 if r["span"] else 1
        assert [x[2] for x in ks] == [1, 1, 8, 1, 1] * count
        assert all(node and lo <= runtime[cid][0] <= a for a, _, _, node, cid in ks)
        assert all(ks[i - 1][1] <= ks[i][0] for i in range(1, len(ks)))
        # Every graph contains exactly the kernels expected by its cell.
        ids = [k[-1] for k in ks]
        if r["span"]:
            widths = [min(count - i, r["span"]) * 5 for i in range(0, count, r["span"])]
        else:
            widths = {"joined": [1, 1, 3], "embedded": [1, 4]}.get(r["order"], [1] * 5)
        assert [len(list(g)) for _, g in groupby(ids)] == widths
        assert len(set(ids)) == len(widths)
        assert all(cs[i - 1][1] <= cs[i][0] for i in range(1, len(cs)))
        lead = [ks[i - 1][1] - runtime[ids[i]][1] for i in range(2, len(ks), 5)]
        pre_overlap = sum(
            max(0, min(ks[i][0], b) - max(ks[i - 1][1], a))
            for i in range(2, len(ks), 5)
            for a, b, *_ in cs
        )
        chunk = r["kib"] * 1024 or BYTES
        one = [min(chunk, BYTES - i) for i in range(0, BYTES, chunk)]
        assert [x[2] for x in cs] == one * (r["copies"] * count)
        assert all(
            k == 1 and src == 1 and lo <= runtime[cid][0] <= a
            for a, _, _, k, src, cid in cs
        )
        assert len({c[-1] for c in cs}) == len(cs)
        if r["order"] == "wait" and cs:
            assert cs[-1][1] <= ks[2][0]
        both = ks + cs
        wall = max(t[1] for t in both) - min(t[0] for t in both)
        compute, h2d, occupied = busy(ks), busy(cs), busy(both)
        assert 0 <= compute + h2d - occupied <= min(compute, h2d)
        assert compute == sum(b - a for a, b, *_ in ks)
        points = [t for k in ks for t in k[:2]]
        spans = gaps(points, r["span"])
        payload = r["copies"] * count * BYTES
        yield (
            case,
            dict(
                wall_us=wall / 1000,
                pre_h2d_us=pre_overlap / 1000,
                lead_us=quantile(lead) / 1000,
                graphs=len(widths),
                compute_us=compute / 1000,
                no_compute_us=(wall - compute) / 1000,
                idle_us=(wall - occupied) / 1000,
                h2d_us=h2d / 1000,
                overlap_us=(compute + h2d - occupied) / 1000,
                h2d_gbs=payload / h2d if h2d else 0,
                sustained_gbs=payload / (cs[-1][1] - cs[0][0]) if cs else 0,
                api_us=sum(runtime[c[-1]][1] - runtime[c[-1]][0] for c in cs) / 1000,
                chunks=len(cs),
                payload_bytes=payload,
                **{name + "_us": sum(values) / 1000 for name, values in spans.items()},
            ),
        )


def summarize(path, database):
    groups = defaultdict(list)
    for case, r, points in trials(path, False):
        groups[case].append((r, points))
    summary = []
    for case, rows in sorted(groups.items()):
        span = case[4]
        s = dict(zip(COLUMNS, case))
        s.update(
            samples=len(rows),
            priority=rows[0][0]["priority"],
            copy_priority=rows[0][0]["copy_priority"],
        )
        by_gap = defaultdict(list)
        for r, pts in rows:
            for k, values in gaps(pts, span).items():
                by_gap[k].extend(values)
        for name, values in by_gap.items():
            for q in (50, 95):
                s[f"{name}_p{q}_us"] = quantile(values, q) / 1000 if values else ""
            s[name + "_80_130"] = sum(80000 <= x <= 130000 for x in values)
        for name in (
            "submit",
            "copy_api",
            "fence",
            "drained",
            "active_submit",
            "compute_span",
            "all_gaps",
        ):

            def measure(r, p):
                if name == "active_submit":
                    return r["submit_ns"] - r["fence_ns"]
                if name == "compute_span":
                    return p[-1]
                if name == "all_gaps":
                    return sum(b - a for a, b in zip(p[1::2], p[2::2]))
                return r[name + "_ns"]

            for q in (50, 95):
                s[f"{name}_p{q}_us"] = (
                    quantile([measure(r, p) for r, p in rows], q) / 1000
                )
        for block in range(3):
            for key in ("pre", "post"):
                vals = [
                    v
                    for r, p in rows
                    if r["block"] == block
                    for v in gaps(p, span)[key]
                ]
                s[f"{key}_b{block}_us"] = quantile(vals) / 1000
        summary.append(s)
    write(path.with_name("schedule-stats.csv"), summary)
    print(len(groups), "cells,", sum(map(len, groups.values())), "ordinary trials")
    if database:
        captured = defaultdict(list)
        for case, values in physical(path.with_name("trace.csv"), database):
            captured[case].append(values)
        assert set(captured) == set(groups)
        rows = []
        for case, runs in sorted(captured.items()):
            row = dict(zip(COLUMNS, case))
            row["samples"] = len(runs)
            row.update(
                {
                    name: round(quantile([run[name] for run in runs]), 4)
                    for name in runs[0]
                }
            )
            rows.append(row)
        write(path.with_name("physical.csv"), rows)
        print(sum(map(len, captured.values())), "physical trials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("sqlite", type=Path, nargs="?")
    args = parser.parse_args()
    summarize(args.raw, args.sqlite)

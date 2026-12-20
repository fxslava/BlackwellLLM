"""Read a bench_q4_graphs log and a separate CUDA Graph node trace."""
from collections import defaultdict
from pathlib import Path
import argparse
import csv
import sqlite3
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("samples", type=Path)
p.add_argument("trace", type=Path)
args = p.parse_args()
samples = defaultdict(list)
nodes, repeat = {}, {}
with args.samples.open(encoding="utf-8-sig") as f:
    for row in csv.reader(f):
        if row[0] == "setup":
            nodes[row[1]] = int(row[3])
            print(*row)
        elif row[0] == "update":
            print(*row)
        elif row[0] == "sample":
            samples[row[1],row[2]].append(tuple(map(float,row[5:])))
            repeat[row[1]] = int(row[4])
if len(samples) != 24 or any(len(x) != 11 for x in samples.values()):
    raise ValueError("Incomplete benchmark")
with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
    ranges = db.execute("SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'w8.%'")
    print("operator mode issue_us cuda_event_us wall_us profiled_gap_us")
    for label,a,b in ranges:
        _,op,mode = label.split(".")
        jobs = db.execute("""SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
                             WHERE start>=? AND end<=? ORDER BY start""", (a,b)).fetchall()
        if len(jobs) != nodes[op]*repeat[op]:
            raise ValueError(f"Incomplete kernel trace {label}")
        gap = sum(c-t for (_,t),(c,_) in zip(jobs,jobs[1:]))
        values = samples.pop((op,mode))
        print(op, mode, *(round(statistics.median(col),2) for col in zip(*values)),
              round(gap/1000/repeat[op],2))
    if samples:
        raise ValueError("Missing NVTX ranges")

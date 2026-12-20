"""Audit host probe CSV and a separate complete Nsight trace. No GPU."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3

def host(path):
    phases = defaultdict(Counter)
    chunks = defaultdict(Counter)
    layers = defaultdict(Counter)
    sites = defaultdict(Counter)
    visits = defaultdict(Counter)
    visit_sites = defaultdict(Counter)
    with path.open(encoding="utf-8") as file:
        if next(file).strip() != "lost=0":
            raise ValueError("Heap table overflow")
        for r in csv.DictReader(file):
            phase, rest = divmod(int(r["scope"]), 1000000)
            chunk, layer = divmod(rest, 100)
            name = ["init","prefill","decode","teardown"][phase]
            calls = int(r["calls"])
            kind = r["kind"]
            row = Counter({kind:calls, "us":float(r["us"])})
            if kind in ("malloc","new","calloc","realloc"):
                row["allocated"] = calls
                row["bytes"] = int(r["bytes"])
            else:
                row["released"] = calls
            phases[name].update(row)
            if chunk:
                chunks[f"{name}/{chunk}"].update(row)
            if layer:
                layers[f"{name}/{layer-1}"].update(row)
            site = f"{r['file']}:{r['line']}"
            sites[f"{name}/{site}"].update(row)
            if name in ("prefill", "decode"):
                bucket = str(layer-1) if layer else "outside"
                visit = f"{name}/{chunk}/{bucket}"
                visits[visit].update(row)
                visit_sites[f"{visit}/{site}/{r['rva']}"].update(row)
    return dict(phases=phases, chunks=chunks, layers=layers, sites=sites,
                visits=visits, visit_sites=visit_sites)

def reset_visits(db, start, end, last):
    """Owner submission intervals. Keep resets outside layers in separate bins."""
    from bisect import bisect_right
    marks = list(db.execute("SELECT start,end FROM NVTX_EVENTS "
                            "WHERE text='QSA.layer' AND start>=? AND end<=? ORDER BY start", (start,last)))
    pubs = [e for e, in db.execute("SELECT end FROM NVTX_EVENTS "
                                  "WHERE text='QSA.kv_publish' AND end>=? ORDER BY end", (start,))]
    if len(marks) != 40*len(pubs):
        raise ValueError("Missing layer or publication in allocation trace")
    times = [a for a,_ in marks]
    visits = defaultdict(Counter)
    for t, ns, size, gpu in db.execute("""
        SELECT r.start,r.end-r.start,m.bytes,m.end-m.start FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN CUPTI_ACTIVITY_KIND_MEMSET m USING(correlationId)
        WHERE r.start>=? AND r.start<=? ORDER BY r.start""", (start,last)):
        phase = "prefill" if t < end else "decode"
        chunk = bisect_right(pubs,t)
        pos = bisect_right(times,t)-1
        layer = pos%40 if pos>=0 and t<marks[pos][1] else "outside"
        visits[f"{phase}/{chunk+1}/{layer}"].update(calls=1, api_ns=ns, reset_bytes=size, gpu_ns=gpu)
    return visits

def memory_events(db, start, end, last):
    """Nsight memory audit. Track live API-managed bytes, excluding static device symbols."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='CUDA_GPU_MEMORY_USAGE_EVENTS'").fetchone():
        return None
    data = defaultdict(Counter)
    for t, kind, op, size in db.execute("""
        SELECT start,memKind,memoryOperationType,bytes FROM CUDA_GPU_MEMORY_USAGE_EVENTS
        WHERE memKind IN (1,2) ORDER BY start,rowid"""):
        if op not in (0,1):
            raise ValueError(f"Unknown memory operation {op}")
        row = data[{1:"pinned",2:"device"}[kind]]
        phase = "init" if t<start else "prefill" if t<end else "decode" if t<=last else "teardown"
        verb = "alloc" if not op else "free"
        row[phase+"_"+verb+"_calls"] += 1
        row[phase+"_"+verb+"_bytes"] += size
        row["live_bytes"] += -size if op else size
        if row["live_bytes"] < 0:
            raise ValueError("Incomplete memory capture")
        row["peak_bytes"] = max(row["peak_bytes"], row["live_bytes"])
        if t < start:
            row["prefill_entry_bytes"] = row["live_bytes"]
    return data

def cuda(path):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        if any('CUPTI dropped' in str(row) for row in db.execute("SELECT * FROM DIAGNOSTIC_EVENT")):
            raise ValueError("Dropped trace records")
        (start, end), = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='wave3.prefill'")
        last, = db.execute("SELECT max(end) FROM NVTX_EVENTS WHERE text='QSA.kv_publish'").fetchone()
        if last <= end:
            raise ValueError("No decode interval")
        totals = defaultdict(Counter)
        for t, api, n, ns, size, gpu in db.execute("""
            SELECT CASE WHEN r.start<? THEN 'init' WHEN r.start<? THEN 'prefill'
              WHEN r.start<=? THEN 'decode' ELSE 'teardown' END AS period,
              s.value,count(*),sum(r.end-r.start),sum(m.bytes),sum(m.end-m.start)
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            LEFT JOIN CUPTI_ACTIVITY_KIND_MEMSET m USING(correlationId)
            WHERE s.value LIKE '%lloc%' OR s.value LIKE '%ree%' OR s.value LIKE '%egister%'
               OR s.value LIKE '%reate%' OR s.value LIKE '%estroy%' OR s.value LIKE '%emset%'
            GROUP BY period,s.value""", (start,end,last)):
            totals[t][api] = dict(calls=n, ns=ns, reset_bytes=size, gpu_ns=gpu)
        events = memory_events(db,start,end,last)
        if events is not None:
            totals["memory_events"] = events
        totals["reset_visits"] = reset_visits(db,start,end,last)
    return totals

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace",type=Path)
    p.add_argument("--heap",type=Path)
    args=p.parse_args()
    print(json.dumps(dict(cuda=cuda(args.trace) if args.trace else None,
                          host=host(args.heap) if args.heap else None),indent=2))

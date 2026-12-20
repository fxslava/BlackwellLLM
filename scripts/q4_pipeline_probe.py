"""Summarize synthetic Q4 pipeline trials and the separate CUDA activity capture."""
import argparse
import csv
from pathlib import Path
import sqlite3
from statistics import median


def simultaneous(a, b):
    # All intervals within each list must be disjoint.
    for seq in (a, b):
        if any(end > start for (_, end), (start, _) in zip(seq, seq[1:])):
            raise ValueError("Unexpected overlap within one lane")
    return sum(max(0, min(d, y)-max(c, x)) for c, d in a for x, y in b)


def report(db, mode):
    # The profile run shuffles one warmup and one measured round.
    ranges = list(db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start", (mode,)))
    if len(ranges) != 2:
        raise ValueError(f"{mode}: expected warmup and one measured range")
    a, b = ranges[-1]
    kernels = list(db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL "
                              "WHERE start>=? AND end<=? ORDER BY start", (a,b)))
    copies = list(db.execute("SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                             "WHERE start>=? AND end<=? AND copyKind=1 ORDER BY start", (a,b)))
    high = [(s,e) for s,e,n in copies if n == 4<<20]
    bank = [(s,e) for s,e,n in copies if n != 4<<20]
    payload = sum(n for s,e,n in copies)-(4<<20)
    if (len(high) != 1 or len(kernels) != 320 or
            payload != (0 if mode=="compute" else 256*1769504)):
        raise ValueError(f"{mode}: unexpected GPU work")
    packs = list(db.execute("SELECT start,end FROM NVTX_EVENTS "
                            "WHERE text='pipe.pack' AND start>=? AND end<=? ORDER BY start", (a,b)))
    if len(packs)!=len(bank):
        raise ValueError(f"{mode}: missing pack or transfer")
    active = sum(e-s for s,e in bank)
    return (active/1e6, simultaneous(bank,kernels)/1e6,
            simultaneous(bank,packs)/1e6, simultaneous(kernels,packs)/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with args.trials.open(newline="") as file:
        trials = list(csv.DictReader(file))
    with sqlite3.connect(args.trace.resolve().as_uri()+"?mode=ro", uri=True) as db:
        if any("CUPTI dropped" in str(row) for row in db.execute("SELECT * FROM DIAGNOSTIC_EVENT")):
            raise ValueError("Incomplete trace")
        modes = sorted({row["mode"] for row in trials})
        if len(modes)!=10:
            raise ValueError("Incomplete trial matrix")
        columns = list(trials[0])[2:]
        print("mode", *columns, "dma", "dma_compute", "dma_pack", "compute_pack")
        for mode in modes:
            rows = [r for r in trials if r["mode"]==mode]
            if sorted(int(r["trial"]) for r in rows)!=list(range(7)):
                raise ValueError("Missing or repeated trial")
            medians = [median(float(r[k]) for r in rows) for k in columns]
            print(mode, *(f"{v:.3f}" for v in medians+list(report(db,mode))))


if __name__=="__main__":
    main()

"""Summarize Wave 17 schedule.csv by mode and transfer count."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

def summarize(path):
    groups = defaultdict(list)
    with path.open(newline="") as src:
        for r in csv.DictReader(src):
            groups[r.pop("mode"), int(r.pop("n"))].append({k:int(v) for k,v in r.items()})
    assert len(groups) == 180
    with path.with_name("schedule-stats.csv").open("w", newline="") as dst:
        writer = None
        for (mode,n), rows in sorted(groups.items()):
            assert len(rows)==105
            assert {(r["block"],r["rep"]) for r in rows} == {(i,j) for i in range(3) for j in range(35)}
            assert all(0<=r["pre_ns"]+r["post_ns"]<=r["span_ns"] for r in rows)
            summary = dict(mode=mode,n=n)
            for name in ("pre","post","span","submit","update","prepare"):
                values = sorted(r[name+"_ns"] for r in rows if name!="prepare" or r["rep"]==0)
                for q in (50,95):
                    summary[f"{name}_p{q}_us"] = values[(q*len(values)-1)//100]/1000
            summary["pre_80_130"] = sum(80000<=r["pre_ns"]<=130000 for r in rows)
            for i in range(3):
                summary[f"pre_b{i}_us"]=median(r["pre_ns"] for r in rows if r["block"]==i)/1000
                summary[f"free_delta_b{i}"]=next(r["free_delta_bytes"] for r in rows if r["block"]==i)
            if not writer:
                writer = csv.DictWriter(dst,fieldnames=summary)
                writer.writeheader()
            writer.writerow(summary)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    summarize(parser.parse_args().input)

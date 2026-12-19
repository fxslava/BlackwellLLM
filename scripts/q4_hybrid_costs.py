"""Fit rank submission intervals from Q4Stage.Decoder Nsight traces."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import median
import sqlite3

def summarize(db):
    ranges = db.execute("SELECT start,end FROM NVTX_EVENTS WHERE text='q4-ffn' ORDER BY start").fetchall()
    if len(ranges) != 640:
        raise ValueError("Expected 4 repeats of 4 tokens x 40 layers")
    calls = db.execute(
        "SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON nameId=id "
        "WHERE value LIKE 'cuda%' ORDER BY start").fetchall()
    metrics = defaultdict(list)
    for i,(a,b) in enumerate(ranges):
        if i < 40:
            continue
        ncopy = nlaunch = ranks = writeback = 0
        start = terminal = None
        for x,y,api in calls[bisect_left(calls,(a,)):bisect_left(calls,(b,))]:
            if api.startswith("cudaEventRecord"):
                if start is None:
                    start = y
                elif nlaunch:
                    if nlaunch != 12 or ncopy > 2:
                        raise ValueError(f"{nlaunch=} {ncopy=}")
                    if i >= 160 or ncopy == 1:
                        metrics[("hit", "free", "swap")[ncopy]].append((y-start)/1000)
                    writeback += int(ncopy == 2)
                    start, ncopy, nlaunch = y, 0, 0
                    ranks += 1
            if start is None:
                continue
            if api.startswith("cudaLaunchKernel"):
                nlaunch += 1
            if api.startswith("cudaEventSynchronize"):
                terminal = y
                if i >= 160:
                    metrics["terminal"].append((y-x)/1000)
            if api.startswith("cudaMemcpyAsync"):
                if ranks == 8:
                    if writeback and i >= 160:
                        metrics["publish per eviction"].append((x-terminal)/1000/writeback)
                    continue
                ncopy += 1
            if api.startswith("cudaStreamSynchronize") and i >= 160:
                metrics["status"].append((y-x)/1000)
        if ranks != 8:
            raise ValueError("Missing expert")
    for name,rows in metrics.items():
        rows.sort()
        print(name,len(rows),"median",round(median(rows),2),"p95",round(rows[(95*len(rows)-1)//100],2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    with sqlite3.connect(parser.parse_args().database.resolve().as_uri() + "?mode=ro&immutable=1",uri=True) as db:
        summarize(db)

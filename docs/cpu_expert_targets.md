# CPU targets for a fixed top-eight route

## Measurements available before Wave 2

The [connected Layer 0 record](handoffs/qwen4-drafts.md#measurements-and-next-actions)
and Golden out/q4-final3-Connected.log identify the historical run as
Engine 224715d48df52a391bf601ee8292e11b99289a2b and Golden
4d18574ecfe833bab160de7ca97479c40f31d39f on model
00b1f612ea8c24739c2fc38d010d92ce54349e22. This is a comparator for
the 62ed0f7 / 5c473a4 implementation branch. The input is seed 411, M=1,
with real router ranks 253,151,159,110,252,74,200,199. Gate/up conversion
is reused only because all their activation scales match. GPU weight
scale expansion is outside timing. Status checks, host launch gaps and
synchronization are inside. Router selection, preload, weighted join,
shared expert and residual are outside.

Seven warmed **unprofiled** repetitions gave median 1,212.0 µs resident and
4,294.2 µs with one slot and eight forced evictions. Gross wall averages
are 151.50 and 536.78 µs per expert. The 385.28 µs difference estimates
the full swap premium per expert for this schedule. It includes staging,
synchronization and serialization effects. A CPU expert below 536.78 µs
is interesting even with no independent resident work. A marginal swap
with a free slot or overlapped DMA needs a new measurement.

## Primary targets

From the seven **profiled** reuse-hot ranges in Golden
out/q4-final3-route.sqlite, measure NVTX entry to the end of each third
GEMM, including the first conversion and preceding dependency checks.
The final status read follows the last GEMM. These are actual prefixes
of one eight-expert submission. They are provisional budgets, since changing
the number of submissions changes driver behavior and profiling adds cost.
There is no claim of measured CPU capacity here.

| Resident prefix | Median GPU µs | CPU experts needed | Serial µs/expert ceiling | Parallel team deadline µs |
|---:|---:|---:|---:|---:|
| 1 | 263.88 | 7 | 37.70 | 263.88 |
| 2 | 419.70 | 6 | 69.95 | 419.70 |
| 3 | 578.42 | 5 | 115.68 | 578.42 |
| 4 | 735.10 | 4 | 183.78 | 735.10 |
| 5 | 890.72 | 3 | 296.91 | 890.72 |
| 6 | 1,047.94 | 2 | 523.97 | 1,047.94 |
| 7 | 1,209.21 | 1 | 1,209.21 | 1,209.21 |
| 8 | 1,350.53 | 0 | — | — |

The final profiled resident join is 1,380.73 µs, of which the summed GEMMs
use 91.62 µs. A future backend eliminating host joins may remove most
of this slack. Recompute the table on every GPU execution schedule change.
For each team arrangement measure the largest c such that all c results
are ready before the resident join, and also compare the combined wall
against an unprofiled GPU-only control of the **same resident subset**.
A delayed GPU completion due to contention cannot count as extra slack.

## Secondary targets

With one occupied unprotected slot each cold miss writes a victim back
before upload. Each transfer covers 1,769,504 bytes. The reuse-cold
profile medians were 497.794 µs H2D and 500.419 µs D2H per eight (about
28.4 and 28.3 GB/s). The median combined DMA was 998.03 µs. The 1,570.76 µs
in swap waits overlaps these transfers. Never add waits to DMA.
The table holds eight cold requests fixed and uses the measured profiled
cold prefixes to set trial targets. Transfer is m times the per-swap DMA
average. The GPU term includes DMA, host work and dependent kernels.
C(c) is the time to finish all CPU jobs at the chosen concurrency.

| Cold | CPU | Migrated m | DMA estimate µs | Trial critical path µs before final join |
|---:|---:|---:|---:|---|
| 8 | 0 | 8 | 998.03 | 4,684.12 |
| 8 | 1 | 7 | 873.28 | max(C(1), 4,197.18) |
| 8 | 2 | 6 | 748.52 | max(C(2), 3,603.12) |
| 8 | 4 | 4 | 499.02 | max(C(4), 2,474.92) |
| 8 | 6 | 2 | 249.51 | max(C(6), 1,304.66) |
| 8 | 8 | 0 | 0 | C(8) |

With only one cold migration into a previously occupied slot, first-use
cost also depends on the victim. A one-slot route of length one becomes
a hit after warmup. Force a distinct victim between samples if measuring
this case. To test contention, compare equal bytes, copy directions and
pinned staging with and without active CPU work, using CUDA event or trace
durations for DMA and separate host wall timings. Report overlap coverage.
The stream probe's 46 GB/s is a read estimate, not a simultaneous PCIe budget.

## Max-plus model for the generational scheduler

Use one DAG per actual route. Let R be the later of route and input
readiness. No work on a later decoder layer is assumed. Resource times
refer to the last job reserving that resource, so simultaneous independent
branches combine by max. All durations are measured functions of concurrency,
cache state and record size. Keep the CPU submission and GPU launch thread
available in resource accounting.

* CPU finish = max(R, RAM lease ready, team free, dispatch ready) +
  C(team, active teams, working set, concurrent DMA). The team owns
  disjoint rows or complete experts, with barriers at the SwiGLU/down
  dependency. A CPU lease blocks migration of its key.
* Stage finish = max(R, RAM lease drain, staging buffer free, host worker
  free) + host staging. Victim download finish = max(last GPU consumer,
  copy engine free, writeback buffer free, slot reserved) + D2H. Enforce
  baseline submission order when replaying the synchronous path. Skip
  writeback for a free slot. Protected victims are infeasible.
* Upload finish = max(stage finish, victim download finish, H2D engine
  free, slot safe) + H2D. Include host restoration and publication before
  reuse of staging and release of the old key. Time DMA and staging with
  the same active CPU footprint as C. Re-evaluate the overlap intervals
  when a duration changes. A shared bandwidth resource can also serialize
  chunks in a conservative replay.
* GPU finish = max(R, resident-ready or upload completion, compute stream
  free, submission ready) + dependent GPU execution. Include host status
  dependencies as separate edges when replaying individual kernels.
* Routed window = max(last CPU result, last GPU result) − R. The subsequent
  ordered weighted join and any shared FFN dependencies gate the layer
  output. Measure activation transfer separately and omit it in these
  initial comparisons.
* For equal routing, compare exposed completion times. Charge migration
  the predicted probability of victim reuse times its exposed reload cost,
  and credit the new key's reuse probability times its avoided future
  critical-path cost over a fixed horizon. Prefetch only into a legal slot
  when expected savings exceed victim and bandwidth costs. Reuse estimates
  require route histories. A repeated fixed route cannot train this policy.

## Reproduce prefix extraction

Use Python with the original profile directory as working directory.

```python
import sqlite3,statistics
db=sqlite3.connect('file:q4-final3-route.sqlite?mode=ro&immutable=1',uri=True)
for label in ['reuse-hot','reuse-cold']:
    rows=[]
    for a,b in db.execute('select start,end from NVTX_EVENTS where text=? order by start',(label,)):
        ends=[(t-a)/1000 for (t,) in db.execute("select end from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on shortName=id where start between ? and ? and value='gemm' order by start",(a,b))]
        assert len(ends)==24
        rows.append(ends[2::3]+[(b-a)/1000])
    assert len(rows)==7
    print(label,len(rows))
    for n,r in enumerate(zip(*rows),1):
        m=statistics.median(r)
        print(n,round(m,2),round(min(r),2),round(max(r),2),round(m/max(8-n,1),2))

```

Golden scripts/q4_cpm.py --chain on the same file validates the job counts,
correlation IDs and transfer ordering. The ninth printed value is the NVTX
exit including status.

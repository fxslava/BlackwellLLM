"""Reconstruct the observed single-slot DeepSeek smoke DAG from Nsight Systems SQLite.

Trace timestamps are ns. Each finish is service time plus the maximum
predecessor finish on the host, compute stream and transfer stream. The
service path is a lower bound. GPU dispatch gaps are not charged to kernels. The
difference to NVTX wall time is reported separately. Stage "mla" includes
surrounding normalizations and residual addition. Layer -1 is setup, 27 is
the output head. Node numbers restart at zero per phase.

PowerShell from the handoff's worktree, after setting $t and BLACKWELL_DSV2_INDEX.
Use a fresh stem for each trace. Keep Golden export off during measurements.

$env:BLACKWELL_DSV2_DECODER = '1'
$env:BLACKWELL_DSV2_TIMING = '1'
$env:BLACKWELL_DSV2_TRACE_DIR = $null
$ns = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.2.1/target-windows-x64/nsys.exe'
$filter = '--gtest_filter=MoeCheckpointSmoke.Dsv2Exclusive'
& $t $filter *> out/cpm-clock.log
if ($LASTEXITCODE) { throw 'timed smoke failed' }
& $ns profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-memory-usage=true --export=sqlite -o out/cpm-run $t $filter
if ($LASTEXITCODE) { throw 'trace failed' }
python -B scripts/analyze_dsv2_cpm.py out/cpm-run.sqlite --clock-log out/cpm-clock.log
"""
import argparse
import csv
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


class Graph:
    def __init__(self):
        self.nodes = []
        self.add("start", -1, "control", 0)

    def add(self, stage, layer, resource, duration, *deps):
        preds = tuple(dict.fromkeys(deps))
        ready = max((self.nodes[p][5] for p in preds), default=0)
        if duration < 0:
            raise ValueError(f"negative duration {stage}: {duration}")
        self.nodes.append((stage, layer, resource, preds, duration, ready + duration))
        return len(self.nodes) - 1

    def finish(self, node):
        return self.nodes[node][5]

    def path(self, sink):
        critical = set()
        while sink:
            critical.add(sink)
            sink = max(self.nodes[sink][3], key=self.finish)
        return critical


def peak_allocated(db):
    live = peak = 0
    for op, size in db.execute("""SELECT memoryOperationType, bytes
            FROM CUDA_GPU_MEMORY_USAGE_EVENTS WHERE memKind = 2 ORDER BY start"""):
        live += size if op == 0 else -size
        peak = max(peak, live)
    if not peak or live:
        raise ValueError(f"incomplete device allocation trace: peak={peak}, remaining={live}")
    return peak


def activities(db):
    ops = defaultdict(list)
    for table, detail in [("KERNEL", "0,0"), ("MEMSET", "0,bytes"), ("MEMCPY", "copyKind,bytes")]:
        for cid, start, end, stream, kind, size in db.execute(f"""
                SELECT correlationId,start,end,streamId,{detail}
                FROM CUPTI_ACTIVITY_KIND_{table} ORDER BY start"""):
            ops[cid].append((start, end, stream, table, kind, size))
    return ops


def intervals(db, start, end, tid):
    # NVTX scopes and CUDA runtime calls are nested on one host submitter.
    events = []
    for a, b, text, layer in db.execute("""SELECT start,end,text,uint64Value FROM NVTX_EVENTS
            WHERE globalTid=? AND start>=? AND end<=? AND text LIKE 'ds/%'""", (tid, start, end)):
        events.extend([(a, 1, text[3:], layer), (b, 0, text[3:], layer)])
    for a, b, cid, api in db.execute("""SELECT r.start,r.end,r.correlationId,s.value
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
            WHERE r.globalTid=? AND r.start>=? AND r.end<=? AND s.value LIKE 'cuda%'""",
                                    (tid, start, end)):
        events.append((a, 2, api.split('_')[0], (b, cid)))
    scopes, layer, cursor = [], -1, start
    for t, action, name, value in sorted(events + [(end, 3, '', None)]):
        if t < cursor:
            raise ValueError(f'overlapping host calls at {t}')
        stage = scopes[-1] if scopes else 'harness'
        if t > cursor:
            yield cursor, t, layer, stage, '', None
        cursor = t
        if action == 1:
            if name in ('layer', 'moe'):
                layer = value
            elif name == 'logits':
                layer = 27
            scopes.append('mla' if name == 'layer' else name)
        elif action == 0:
            scopes.pop()
        elif action == 2:
            cursor, cid = value
            yield t, cursor, layer, stage, name, cid


def analyze(db, ops, phase, writer, layer_rows):
    start, end, tid, name = phase
    graph = Graph()
    cpu = compute = transfer = last_use = 0
    completed = {0: start}
    stats = Counter()
    layers = defaultdict(Counter)
    # Service DAG. Each issue forks host and stream progress. A sync joins
    # its actual stream. Charge only the part after device completion to the
    # CPU at the join, never the entire blocking interval plus its DMA.
    for a, b, layer, stage, api, cid in intervals(db, start, end, tid):
        elapsed = b - a
        join = 0
        if api == 'cudaEventRecord':
            last_use = compute  # one slot, release follows the expert down projection
        if api == 'cudaStreamWaitEvent':
            stats['fences'] += 1
            if completed[last_use] > a:
                stats['pending_at_fence'] += 1
        for g0, g1, stream, op, kind, size in ops.get(cid, ()):
            if not start <= g0 <= g1 <= end:
                raise ValueError(f'activity outside phase: {cid}')
            duration = g1 - g0
            if stage == 'swap':
                if op != 'MEMCPY' or kind not in (1, 2) or size != 8650764:
                    raise ValueError(f'unexpected expert transfer: {cid}')
                direction = 'H2D' if kind == 1 else 'D2H'
                stats[direction + '_copies'] += 1
                layers[layer][direction + '_copies'] += 1
                stats['dma_ns'] += duration
                # D2H waits on the slot's last use, not subsequent scatter/gather.
                transfer = graph.add(direction, layer, 'dma', duration, cpu, transfer,
                                     last_use if kind == 2 else 0)
                completed[transfer] = g1
            else:
                work = 'kernel' if op == 'KERNEL' else 'device_io'
                compute = graph.add(stage, layer, work, duration, cpu, compute)
                completed[compute] = g1
                stats[work + '_ns'] += duration
                if work == 'kernel':
                    stats[stage + '_ns'] += duration
                    layers[layer][stage + '_kernel_ns'] += duration
                if api == 'cudaMemcpy' and g1 <= b:
                    join = compute  # synchronous readback or completed upload
        if stage in ('pack', 'unpack'):
            stats[stage + '_ns'] += elapsed
        if api == 'cudaStreamSynchronize':
            join = transfer if stage == 'swap' else compute
            if stage == 'swap':
                stats['stalls'] += 1
                stats['blocked_ns'] += elapsed
                layers[layer]['blocked_ns'] += elapsed
        if join:
            if completed[join] > b:
                raise ValueError(f'activity ends after its sync: {cid}')
            elapsed = b - max(a, completed[join])
            if stage == 'swap':
                stats['sync_tail_ns'] += elapsed
        cpu = graph.add(stage, layer, 'join' if join else 'host', elapsed, cpu, join)

    sink = graph.add('done', 27, 'control', 0, cpu, compute, transfer)
    path_nodes = graph.path(sink)
    stats['wall_ns'] = end - start
    stats['cpm_ns'] = graph.finish(sink)
    stats['gap_ns'] = stats['wall_ns'] - stats['cpm_ns']
    if (stats['stalls'] != stats['H2D_copies'] + stats['D2H_copies']
            or stats['fences'] != stats['D2H_copies'] or not stats['stalls']):
        raise ValueError(f'{name}: incomplete copy or staging trace')
    for i, (stage, layer, resource, deps, duration, finish) in enumerate(graph.nodes):
        critical = i in path_nodes
        if resource == 'dma' or stage in ('pack', 'unpack'):
            group = 'swap'
        elif resource == 'kernel':
            group = 'compute'
        elif resource == 'join':
            group = 'sync_tail'
        else:
            group = 'other'
        if critical:
            stats['cp_' + group + '_ns'] += duration
            layers[layer]['cp_' + group + '_ns'] += duration
        writer.writerow((name, i, layer, stage, resource, ' '.join(map(str, deps)),
                         duration, finish, int(critical)))
    if stats['gap_ns'] < 0:
        raise ValueError(f'{name}: critical path exceeds measured wall')
    layer_rows.extend(dict(phase=name, layer=i, **r) for i, r in sorted(layers.items()))
    return dict(phase=name, **stats)


def combine_clocks(path, rows):
    # These are separate runs. Require identical routing traffic before
    # reporting the lighter event-only run next to the instrumented one.
    times = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('[ds-time] phase/'):
            phase = line.split()[1].split('/')[1]
            times[phase] = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', line)}
    for row in rows:
        t = times[row['phase']]
        if (row['H2D_copies'] != t['misses'] or row['D2H_copies'] != t['evictions']
                or t['evictions'] != t['writebacks'] or t['hits'] or t['file_bytes']):
            raise ValueError('inconsistent one-slot traffic across runs')
        row.update({'clock_' + k: v for k, v in t.items()})


def write_csv(path, rows, columns):
    with path.open('w', newline='') as f:
        keys = sorted(set().union(*(r.keys() for r in rows)) - set(columns))
        out = csv.DictWriter(f, fieldnames=columns + keys, restval=0)
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--clock-log', type=Path, help='separate unprofiled DSV2 timing log')
    args = parser.parse_args()
    db = sqlite3.connect(args.trace.resolve().as_uri() + '?mode=ro', uri=True)
    ops = activities(db)
    peak = peak_allocated(db)
    phases = list(db.execute("""SELECT start,end,globalTid,substr(text,7)
                FROM NVTX_EVENTS WHERE text LIKE 'phase/%' ORDER BY start"""))
    if [p[3] for p in phases] != ['forced', 'prefill4', 'prefill3', 'decode',
                                   'seq0', 'seq1', 'seq2', 'seq3']:
        raise ValueError('expected one complete DSV2 decoder timing smoke')
    with args.trace.with_suffix('.dag.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('phase', 'node', 'layer', 'stage', 'resource', 'predecessors',
                         'service_ns', 'finish_ns', 'critical'))
        layer_rows = []
        rows = [analyze(db, ops, phase, writer, layer_rows) for phase in phases]
    if args.clock_log:
        combine_clocks(args.clock_log, rows)
    write_csv(args.trace.with_suffix('.summary.csv'), rows, ['phase'])
    write_csv(args.trace.with_suffix('.layers.csv'), layer_rows, ['phase', 'layer'])
    print(f'Peak traced live device allocations: {peak} bytes')
    print('Phase           Wall   Service     Swap  Compute   SyncTail    Other      Gap (ms)')
    for row in rows:
        print(f"{row['phase']:10}", *(f"{row.get(k + '_ns', 0) / 1e6:9.3f}" for k in
              ('wall', 'cpm', 'cp_swap', 'cp_compute', 'cp_sync_tail', 'cp_other', 'gap')))


if __name__ == '__main__':
    main()

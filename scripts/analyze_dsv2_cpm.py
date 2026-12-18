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

Offline replay reads only the saved DAG and sibling summary. It writes
.scenarios, .paths, .slack, .thresholds, .sweep and (with clocks) .vram CSVs.
python -B scripts/analyze_dsv2_cpm.py out/cpm-run.dag.csv
"""
import argparse
import csv
import random
import re
import sqlite3
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import NamedTuple

EXPERT_BYTES = 8650764
PHASES = ['forced', 'prefill4', 'prefill3', 'decode', 'seq0', 'seq1', 'seq2', 'seq3']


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
                if op != 'MEMCPY' or kind not in (1, 2) or size != EXPERT_BYTES:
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


# A request is the contiguous swap_in region, including its host calls and
# joins. The cold "swap" share uses just staging and DMA, as in analyze().
SWAP_STAGES = {'pack', 'unpack', 'swap', 'D2H', 'H2D'}


class Acquisition(NamedTuple):
    ids: list[int]
    down: int | None
    up: int
    prior_use: int


def acquisitions(nodes):
    """Locate each acquisition and the kernel that last used the previous slot."""
    blocks = []
    for is_swap, group in groupby(range(len(nodes)), key=lambda i: nodes[i][0] in SWAP_STAGES):
        if not is_swap:
            continue
        ids = list(group)
        stages = [nodes[i][0] for i in ids if nodes[i][0] != 'swap']
        if stages not in (['pack', 'D2H', 'H2D', 'unpack'], ['pack', 'H2D']):
            raise ValueError(f'bad swap region at {ids[0]}: {stages}')
        down = next((i for i in ids if nodes[i][0] == 'D2H'), None)
        up = next(i for i in ids if nodes[i][0] == 'H2D')
        last_use = 0
        if blocks:
            # One-slot DAG order is host issue, preceding H2D, expert down.
            if down is None or len(nodes[down][3]) != 3:
                raise ValueError('missing one-slot last-use edge')
            _, previous, last_use = nodes[down][3]
            if (previous != blocks[-1].up or nodes[last_use][0] != 'moe'
                    or nodes[last_use][2] != 'kernel'):
                raise ValueError('unexpected transfer or last-use predecessor')
        blocks.append(Acquisition(ids, down, up, last_use))
    if not blocks:
        raise ValueError('no acquisitions in cold DAG')
    return blocks


def mask_hits(nodes, blocks, misses):
    """Keep one eviction slot for misses. Hits use separate resident slots.

    Preserve node IDs. Bypass *all* swap operations on hits, including waits
    on the last expert, so a hit cannot force a host/compute rendezvous.
    Retained transfers keep measured service, even for the first eviction.
    """
    parents = [n[3] for n in nodes]
    service = [n[4] for n in nodes]
    last_transfer = last_kernel = 0
    for j, block in enumerate(blocks):
        if j not in misses:
            bypass = (parents[block.ids[0]][0],)
            for i in block.ids:
                parents[i] = bypass
                service[i] = 0
            continue
        down = block.down
        if down is not None:
            parents[down] = tuple(dict.fromkeys((parents[down][0], last_transfer, last_kernel)))
        last_transfer = block.up
        if j + 1 < len(blocks):
            # The next original eviction records this request's last use.
            last_kernel = blocks[j + 1].prior_use
    parents[-1] = tuple(dict.fromkeys((*parents[-1][:2], last_transfer)))
    return parents, service


def forward(parents, service):
    finish = [0] * len(service)
    for i, pred in enumerate(parents):
        if pred:
            best = finish[pred[0]]
            for p in pred[1:]:
                if finish[p] > best:
                    best = finish[p]
            finish[i] = best + service[i]
    path = []
    i = len(service) - 1
    while i:
        if service[i]:
            path.append(i)
        i = max(parents[i], key=finish.__getitem__)
    return finish, path[::-1]


def latest_starts(parents, service, makespan):
    """Reverse max-plus pass. Total float of u -> v is LS[v] - EF[u]."""
    latest = [makespan] * len(service)
    for i in reversed(range(len(service))):
        latest[i] -= service[i]
        for p in parents[i]:
            latest[p] = min(latest[p], latest[i])
    return latest


def category(node):
    stage, _, resource = node[:3]
    if resource == 'dma' or stage in ('pack', 'unpack'):
        return 'swap'
    if stage == 'swap':
        return 'swap_control'
    if resource == 'join':
        return 'sync_tail'
    if resource == 'host':
        return 'host'  # launch/submission, grouping and other host work
    return resource


def scenarios(name, graph, cold, samples, tables):
    nodes = graph.nodes
    blocks = acquisitions(nodes)
    count = len(blocks)
    classes = [category(n) for n in nodes]
    if (count != int(cold['H2D_copies'])
            or sum(b.down is not None for b in blocks) != int(cold['D2H_copies'])):
        raise ValueError(f'{name}: transfer count mismatch')

    def report(regime, misses, placement=''):
        parents, service = mask_hits(nodes, blocks, misses)
        finish, path = forward(parents, service)
        cp = Counter()
        for i in path:
            stage, layer, resource = nodes[i][:3]
            cp[classes[i]] += service[i]
            tables['paths'].append(dict(phase=name, regime=regime, node=i, layer=layer,
                                        stage=stage, resource=resource, service_ns=service[i],
                                        finish_ns=finish[i]))
        if sum(cp.values()) != finish[-1]:
            raise ValueError('critical path does not reconcile')
        if regime == 'cold':
            if (finish != [n[5] for n in nodes] or finish[-1] != int(cold['cpm_ns'])
                    or cp['swap'] != int(cold['cp_swap_ns'])):
                raise ValueError(f'{name}: cold replay does not match measurement')
        latest = latest_starts(parents, service, finish[-1])
        dma_slack = []
        for j in sorted(misses):
            for i in blocks[j].ids:
                if nodes[i][2] == 'dma':
                    dma_slack.append(latest[i] - (finish[i] - service[i]))
                for p in parents[i]:
                    if not p:
                        continue
                    slack = latest[i] - finish[p]
                    if slack < 0:
                        raise ValueError('negative edge slack')
                    tables['slack'].append(dict(phase=name, regime=regime, acquisition=j,
                                                layer=nodes[i][1], source=p, target=i,
                                                source_stage=nodes[p][0], target_stage=nodes[i][0],
                                                source_resource=nodes[p][2], target_resource=nodes[i][2],
                                                slack_ns=slack))
        row = dict(phase=name, regime=regime, placement=placement,
                   measured_wall_ns='', measured_swap_wall_pct='',
                   hits=count - len(misses), misses=len(misses),
                   cpm_ns=finish[-1], swap_pct=100 * cp['swap'] / finish[-1],
                   dma_nodes=len(dma_slack), zero_slack_dma=dma_slack.count(0),
                   max_dma_slack_ns=max(dma_slack, default=0))
        row.update({'cp_' + k + '_ns': v for k, v in cp.items()})
        if regime == 'cold':
            row.update(measured_wall_ns=int(cold['wall_ns']),
                       measured_swap_wall_pct=100 * cp['swap'] / int(cold['wall_ns']))
        tables['scenarios'].append(row)
        return row

    base = report('cold', set(range(count)))
    hot = report('hot', set())
    # One permutation per placement. Increase misses one at a time near the
    # crossover. The counts are grouped requests, not per-token router hits.
    orders = [random.Random(seed).sample(range(count), count) for seed in range(samples)]
    first = [None] * samples

    def point(m):
        runs = []
        for seed, order in enumerate(orders):
            parents, service = mask_hits(nodes, blocks, set(order[:m]))
            finish, path = forward(parents, service)
            swap = sum(service[i] for i in path if classes[i] == 'swap')
            if first[seed] is None and 2 * swap >= finish[-1]:
                first[seed] = m
            runs.append((100 * swap / finish[-1], finish[-1], seed))
        shares, times, _ = zip(*runs)
        tables['sweep'].append(dict(phase=name, misses=m, hits=count - m, hit_pct=100 * (1 - m / count),
                                    placements=samples, median_cpm_ns=median(times),
                                    min_cpm_ns=min(times), max_cpm_ns=max(times),
                                    median_swap_pct=median(shares), min_swap_pct=min(shares),
                                    max_swap_pct=max(shares)))
        # Median by swap share, with time and seed as deterministic tie breakers.
        return sorted(runs)[samples // 2]

    crossing = None
    # Use the first median crossing, without assuming that masking a
    # specific transfer changes the path by its whole service time.
    for m in range(count + 1):
        share, _, seed = point(m)
        if crossing is None and share >= 50:
            crossing = m
            report('warm', set(orders[seed][:m]), seed)
        if all(x is not None for x in first):
            break
    if crossing is None:
        raise ValueError(f'{name}: no swap-dominated crossover')
    for k in sorted({round(count * f) for f in (.05, .1, .25, .5, .75, 1)}):
        if k > m:
            point(k)
    bounds = dict(phase=name, requests=count, first_swap_misses=crossing,
                  min_first_misses=min(first), max_first_misses=max(first),
                  swap_bound_hit_pct=100 * (1 - crossing / count),
                  non_swap_hit_pct=100 * (1 - (crossing - 1) / count))
    tables['thresholds'].append(bounds)
    print(f"{name:10} {base['cpm_ns'] / 1e6:9.3f} {base['measured_swap_wall_pct']:6.1f}% "
          f"{hot['cpm_ns'] / 1e6:9.3f} "
          f"{hot.get('cp_kernel_ns', 0) / 1e6:9.3f} {hot.get('cp_host_ns', 0) / 1e6:9.3f} "
          f"{hot.get('cp_sync_tail_ns', 0) / 1e6:8.3f} {hot.get('cp_device_io_ns', 0) / 1e6:9.3f}  "
          f"{bounds['swap_bound_hit_pct']:.2f}-{bounds['non_swap_hit_pct']:.2f}%")


def read_graph(rows):
    graph = Graph()
    for i, row in enumerate(rows):
        preds = tuple(map(int, row['predecessors'].split()))
        if int(row['node']) != i or any(p < 0 or p >= i for p in preds):
            raise ValueError(f'invalid DAG order at node {i}')
        if i and not preds:
            raise ValueError(f'disconnected node {i}')
        if i:
            graph.add(row['stage'], int(row['layer']), row['resource'], int(row['service_ns']), *preds)
        if graph.nodes[i] != (row['stage'], int(row['layer']), row['resource'], preds,
                              int(row['service_ns']), int(row['finish_ns'])):
            raise ValueError(f'inconsistent node {i}')
    if graph.nodes[-1][0] != 'done' or len(graph.nodes[-1][3]) != 3:
        raise ValueError('missing host/compute/transfer sink')
    return graph


def vram_budget(summary):
    # The timed run has one GPU slot allocated already. Use the minimum
    # phase-end free memory across the smoke, including the decoder.
    mib = 1 << 20
    free = min(int(r['clock_free_bytes']) for r in summary)
    total, = {int(r['clock_total_bytes']) for r in summary}
    reserve = 1536 * mib  # Dsv2Exclusive smoke headroom
    slots = min(16, 96 * mib // EXPERT_BYTES)  # ExpertCache, exclusive mode
    # FFN groups each layer's routes by expert. The forced probe alone
    # repeats a layer with the same input. Never sum across replays.
    sets = {r['phase']: int(r['H2D_copies']) for r in summary}
    sets['forced'] -= 6
    sets['all_routed'] = 26 * 64
    for name, count in sets.items():
        pool = count * EXPERT_BYTES
        extra = pool - EXPERT_BYTES
        yield dict(phase=name, experts=count, pool_mib=pool / mib, extra_mib=extra / mib,
                   total_mib=total / mib, baseline_free_mib=free / mib, reserve_mib=reserve / mib,
                   projected_free_mib=(free - extra) / mib, fits_with_reserve=free - extra >= reserve,
                   cache_limit_slots=slots, fits_current_cache=count <= slots)


def replay(path, samples):
    stem = str(path)[:-len('.dag.csv')]
    with open(stem + '.summary.csv', newline='') as f:
        summary = list(csv.DictReader(f))
    if [r['phase'] for r in summary] != PHASES:
        raise ValueError('expected complete one-slot summary')
    tables = defaultdict(list)
    print('Cold swap / measured wall, hot service breakdown (ms), warm 50% swap / service')
    print('Phase           Cold    Swap       Hot    Kernel      Host     Sync       I/O   Hit bracket')
    with path.open(newline='') as f:
        groups = groupby(csv.DictReader(f), key=lambda r: r['phase'])
        for (name, rows), cold in zip(groups, summary, strict=True):
            if name != cold['phase']:
                raise ValueError('phase mismatch between DAG and summary')
            scenarios(name, read_graph(rows), cold, samples, tables)
    if 'clock_free_bytes' in summary[0]:
        tables['vram'] = list(vram_budget(summary))
        print('Hot VRAM (MiB)  Experts      Pool     Extra    Free left  Fits reserve / cache')
        for r in tables['vram']:
            print(f"{r['phase']:14} {r['experts']:7} {r['pool_mib']:9.2f} {r['extra_mib']:9.2f} "
                  f"{r['projected_free_mib']:12.2f}  {r['fits_with_reserve']} / {r['fits_current_cache']}")
    else:
        print('VRAM projection needs a summary exported with --clock-log')
    for key, rows in tables.items():
        columns = ['phase']
        if 'regime' in rows[0]:
            columns.append('regime')
        write_csv(Path(stem + '.' + key + '.csv'), rows, columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path, help='Nsight SQLite trace or exported .dag.csv')
    parser.add_argument('--clock-log', type=Path, help='separate unprofiled DSV2 timing log')
    parser.add_argument('--samples', type=int, help='odd number of warm placements for .dag.csv (default 9)')
    args = parser.parse_args()
    if args.trace.name.endswith('.dag.csv'):
        if args.clock_log or (args.samples is not None and (args.samples < 1 or args.samples % 2 == 0)):
            parser.error('DAG replay uses the sibling summary and requires positive odd --samples')
        replay(args.trace, args.samples or 9)
        return
    if args.samples is not None:
        parser.error('--samples requires a .dag.csv input')
    db = sqlite3.connect(args.trace.resolve().as_uri() + '?mode=ro', uri=True)
    ops = activities(db)
    peak = peak_allocated(db)
    phases = list(db.execute("""SELECT start,end,globalTid,substr(text,7)
                FROM NVTX_EVENTS WHERE text LIKE 'phase/%' ORDER BY start"""))
    if [p[3] for p in phases] != PHASES:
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

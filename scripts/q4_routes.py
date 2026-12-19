"""Offline Q4 expert residency replay from Q4Stage.Decoder routes or four-row captures.

Run from Golden: python scripts/q4_routes.py out/q4-routes.csv
Replay check: append --verify out/q4-routes-replay.csv --policy g2_frequency --slots 1024
Hardware capture fallback: python scripts/q4_routes.py out/q4-decoder
Every sequence starts cold. Exclusive transfers include one aligned upload per
miss and one recovery per eviction, excluding teardown and speculative copies.
The access file describes the original 16-slot path unless --verify selects
a replay. Reuse distance counts intervening distinct (layer, expert) keys.
Elapsed time is in accesses and decoder steps, blank on first use. Frequency
counts all uses through this access. Layer overlap counts the common top-eight
keys with the preceding step at the same physical layer.
"""
import argparse
from bisect import bisect_left, insort
from collections import Counter
import csv
from itertools import groupby
from pathlib import Path
import struct
from typing import NamedTuple

from check_q4_stage import GOLDEN
from q4_layout import REV, digest, require
from q4_semantics import engine_root, revision

LAYERS, TOP, EXPERTS = 40, 8, 256
STEP = LAYERS * TOP
STRIDE = 1769504
BUDGETS = (16, 320, 640, 1024)
POLICIES = ("existing", "persistent", "g1_lru", "g2_lru", "g1_frequency", "g2_frequency", "offline_opt")


class Event(NamedTuple):
    sequence: str
    generation: int
    layer: int
    rank: int
    expert: int
    score: float
    hit: int | None
    victim_plus_one: int | None = None

    @property
    def key(self):
        return self.layer, self.expert


def read_trace(source, replay=False):
    if source.is_dir():
        # The existing decoder fixture records router rank, before the
        # consumer sorts the eight leases by physical expert ID.
        for t in range(4):
            for layer in range(LAYERS):
                prefix = source / f"{t}_{layer}_"
                ids = struct.unpack("<8i", Path(f"{prefix}ids.bin").read_bytes())
                scores = struct.unpack("<8f", Path(f"{prefix}scores.bin").read_bytes())
                for rank in sorted(range(TOP), key=ids.__getitem__):
                    yield Event(source.name, t, layer, rank, ids[rank], scores[rank], None)
    else:
        with source.open(newline="", encoding="utf-8-sig") as file:
            rows = csv.reader(file, strict=True)
            fields = Event._fields if replay else Event._fields[:-1]
            require(next(rows, []) == list(fields), "Unexpected route CSV header")
            for row in rows:
                require(len(row) == len(fields), "Wrong route field count")
                seq, gen, layer, rank, expert, score, hit = row[:7]
                require(seq.isdecimal() and hit in ("0", "1"), "Invalid route sequence or hit")
                yield Event(seq, int(gen), int(layer), int(rank), int(expert), float(score), int(hit),
                            int(row[7]) if replay else None)


def validate(events):
    require(events and len(events) % STEP == 0, "Incomplete generation")
    for start in range(0, len(events), TOP):
        row = events[start:start+TOP]
        require(all(e.generation == start//STEP and e.layer == start//TOP % LAYERS and
                    0 <= e.expert < EXPERTS and 0 <= e.score <= 1 for e in row), f"Geometry at {start}")
        require(all(a.expert < b.expert for a, b in zip(row, row[1:])), f"Dispatch order at {start}")
        ranked = sorted(row, key=lambda e: e.rank)
        require([e.rank for e in ranked] == list(range(TOP)) and
                all(a.score >= b.score for a, b in zip(ranked, ranked[1:])) and
                abs(sum(e.score for e in row)-1) <= 1e-4, f"Router ranks or probabilities at {start}")


def reuse(events):
    # Fenwick tree over the last occurrence of each distinct physical record.
    # A previous use's stack distance counts distinct records since that use.
    tree = [0] * (len(events)+1)
    last, frequency = {}, Counter()

    def update(index, delta):
        i = index+1
        while i < len(tree):
            tree[i] += delta
            i += i & -i

    for i, event in enumerate(events):
        key = event.key
        old = last.get(key)
        distance = elapsed = age = None
        if old is not None:
            elapsed = i-old
            age = event.generation - events[old].generation
            distance = len(last)
            j = old+1
            while j:
                distance -= tree[j]
                j -= j & -j
            update(old, -1)
        last[key] = i
        frequency[key] += 1
        update(i, 1)
        yield distance, elapsed, age, frequency[key]


def simulate(events, slots, policy, stats):
    # Partition by protection, then frequency if enabled, then LRU. Soft
    # fallback always takes the best protected victim if no older one exists.
    depth = {"g1_lru": 1, "g1_frequency": 1, "g2_lru": 2, "g2_frequency": 2}.get(policy, 0)
    future = {}
    if policy == "offline_opt":
        upcoming = {}
        for i in reversed(range(len(events))):
            key = events[i].key
            future[i] = upcoming.get(key, len(events))
            upcoming[key] = i
    resident = {}
    bins = [[] for _ in range(depth+1)]
    for i, event in enumerate(events):
        if depth and i % STEP == 0:
            bins = [[] for _ in range(depth+1)]
            for entry in resident.values():
                bins[max(0, depth + entry[1]//STEP - event.generation)].append(entry)
            for group in bins:
                group.sort()
        key = event.key
        previous = resident.pop(key, None)
        hit = previous is not None
        victim = None
        fallback = False
        if hit:
            group = bins[max(0, depth + previous[1]//STEP - event.generation)]
            group.pop(bisect_left(group, previous))
        elif len(resident) == slots:
            fallback = not bins[0]
            _, _, victim = next(group for group in bins if group).pop(0)
            del resident[victim]
        priority = stats[i][3] if policy.endswith("_frequency") else -future.get(i, 0)
        resident[key] = entry = (priority, i, key)
        insort(bins[depth], entry)
        if policy in ("existing", "persistent", "g1_lru", "g2_lru"):
            distance = stats[i][0]
            require(hit == (distance is not None and distance < slots), "LRU stack invariant")
        if policy == "existing" and event.hit is not None:
            require(event.hit == hit, f"Recorded hit disagrees at {event.sequence} access {i}")
        yield hit, victim, fallback


def preload(source, replay=False):
    traces = {}
    for seq, group in groupby(read_trace(source, replay), key=lambda e: e.sequence):
        require(seq not in traces, "Repeated sequence label")
        traces[seq] = list(group)
        validate(traces[seq])
    expected = {source.name: 4} if source.is_dir() else {"0": 21, "1": 28, "2": 18}
    require([(seq, len(events)//STEP) for seq, events in traces.items()] == list(expected.items()),
            "Missing, reordered or incomplete Q4Stage.Decoder prompts")
    if source.is_file():
        print("csv_sha256", digest(source.read_bytes()))
    for seq, events in traces.items():
        print("sequence", seq, "steps", len(events)//STEP, "accesses", len(events),
              "observed_hits", sum(e.hit for e in events) if source.is_file() else "unavailable")
    return traces


def analyze(events, accesses, selected, replay):
    stats = list(reuse(events))
    overlap = Counter()
    for i, (_, _, age, _) in enumerate(stats):
        overlap[i//TOP] += age == 1
    trials = [(p, s) for s in BUDGETS for p in POLICIES if p != "existing" or s == 16]
    if selected not in trials:
        trials.append(selected)  # additional one-slot replay
    for policy, slots in trials:
        counts = Counter(accesses=len(events), continuing=len(events)-STEP)
        for i, (hit, victim, fallback) in enumerate(simulate(events, slots, policy, stats)):
            e = events[i]
            counts["hits"] += hit
            counts["score_hit"] += hit * e.score
            counts["score"] += e.score
            counts["evictions"] += victim is not None
            counts["fallbacks"] += fallback
            counts["previous_generation"] += stats[i][2] == 1
            counts["unique"] += stats[i][0] is None
            if (policy, slots) == selected:
                observed = e if replay is None else replay[i]
                if replay is not None:
                    expected = 0 if victim is None else victim[0]*EXPERTS + victim[1] + 1
                    require(observed.victim_plus_one == expected, f"Victim mismatch at {e.sequence} access {i}")
                    require(observed.hit == hit, f"Replay hit mismatch at {e.sequence} access {i}")
                accesses.append((*observed, policy, slots, i, int(hit), *stats[i], overlap[i//TOP],
                                 *(victim or (None, None)), 0 if hit else STRIDE, STRIDE if victim else 0))
        yield (policy, slots), counts


def summarize(sequence, key, counts):
    policy, slots = key
    n, hits = counts["accesses"], counts["hits"]
    return dict(sequence=sequence, policy=policy, slots=slots, device_bytes=slots*STRIDE,
                generations=n//STEP, accesses=n, unique=counts["unique"],
                previous_generation=counts["previous_generation"], hits=hits,
                continuing_hit_rate=hits/counts["continuing"],
                hit_rate=hits/n, weighted_hit_rate=counts["score_hit"]/counts["score"],
                misses=n-hits, evictions=counts["evictions"], fallbacks=counts["fallbacks"],
                h2d_bytes=(n-hits)*STRIDE, d2h_bytes=counts["evictions"]*STRIDE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="Preload and validate without replay")
    parser.add_argument("--verify", type=Path, help="Check all replay routes, scores and residency decisions")
    parser.add_argument("--policy", choices=POLICIES[:-1], default="existing")
    parser.add_argument("--slots", type=int, choices=(1, *BUDGETS), default=16)
    args = parser.parse_args()
    source = args.source.resolve()
    out = GOLDEN / "out"
    require(source.is_relative_to(out.resolve()), "Use a capture in Golden/out")
    require(args.policy != "existing" or args.slots == 16, "Existing policy requires 16 slots")
    require(args.verify or (args.policy, args.slots) == ("existing", 16), "Select a replay CSV with --verify")
    stem = (args.verify or source).stem
    files = [out / f"{stem}-{suffix}.csv" for suffix in ("access", "summary")]
    print("engine", revision(engine_root("BlackwellLLM-MoE")), "golden", revision(GOLDEN),
          "model", REV, "analysis_sha256", digest(Path(__file__).read_bytes()), "source", source)
    traces = preload(source)
    replay = None
    if args.verify:
        require(args.verify.resolve().is_relative_to(out.resolve()) and args.verify.is_file(),
                "Use a replay CSV in Golden/out")
        require(not source.samefile(args.verify), "Replay must be a separate capture")
        replay = preload(args.verify, replay=True)
        require(traces.keys() == replay.keys(), "Different sequence labels")
        for seq, events in traces.items():
            for i, (e, actual) in enumerate(zip(events, replay[seq], strict=True)):
                require(e[:-2] == actual[:-2], f"Route or score mismatch at {seq} access {i}")
    if args.validate_only:
        return
    totals, summaries, accesses = {}, [], []
    for seq, events in traces.items():
        for key, counts in analyze(events, accesses, (args.policy, args.slots), replay and replay[seq]):
            totals.setdefault(key, Counter()).update(counts)
            summaries.append(summarize(seq, key, counts))
    require(len(accesses) == sum(map(len, traces.values())), "Incomplete replay")
    with files[0].open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow((*Event._fields, "policy", "slots", "access", "resident_before", "reuse_distance",
                         "elapsed_accesses", "elapsed_generations", "frequency", "layer_overlap",
                         "evicted_layer", "evicted_expert", "h2d_bytes", "d2h_bytes"))
        writer.writerows(accesses)
    with files[1].open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
        for key, counts in totals.items():
            row = summarize("ALL", key, counts)
            writer.writerow(row)
            print(row)
    print("Sequences", len(traces), *files)


if __name__ == "__main__":
    main()

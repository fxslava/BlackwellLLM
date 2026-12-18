"""Explicit, resumable checkpoint acquisition. Never imported by tests."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time

import requests

from q4_layout import REV, INDEX, PINS, require

ROOT = Path("F:/AI/models/Qwen4-35B-A3B-NVFP4")
MANIFEST = Path(__file__).resolve().parents[1] / "artifacts/qwen4-nvfp4-manifest.json"
REPO = "nvidia/Qwen4-35B-A3B-NVFP4"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
SHARDS = [f"model-{i:05d}-of-00004.safetensors" for i in [2, 1]]
STAGE3 = [f"model-{i:05d}-of-00004.safetensors" for i in [3, 4]]
META = ["config.json", "hf_quant_config.json", INDEX, "generation_config.json",
        "tokenizer_config.json", "tiktoken.model", "README-tokenizer.md",
        "encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/merges.txt", "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json"]
LOCAL = threading.local()
MIB = 1 << 20


def session():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        LOCAL.http.trust_env = False
        LOCAL.http.max_redirects = 5
    return LOCAL.http


def identity(row):
    return row.get("lfs", {}).get("sha256", row["blobId"])


def atomic_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def request_piece(row, start, count):
    name = row["rfilename"]
    stop = start + count - 1
    headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
    for attempt in range(5):
        try:
            with session().get(BASE + name, headers=headers, stream=True, timeout=(6, 25)) as r:
                if r.status_code in (408, 429, 500, 502, 503, 504):
                    raise requests.ConnectionError(f"HTTP {r.status_code}")
                initial = (r.history or [r])[0].headers
                require(initial.get("x-repo-commit") == REV, f"Revision mismatch {name} HTTP {r.status_code}")
                etag = initial.get("x-linked-etag", initial.get("etag", "")).strip('"')
                require(etag == identity(row), f"ETag mismatch {name}")
                exact = f"bytes {start}-{stop}/{row['size']}"
                require((r.status_code == 206 and r.headers.get("content-range") == exact) or
                        (r.status_code == 200 and count == row["size"] and name in META),
                        f"Unconfirmed range {name} {start} HTTP {r.status_code}")
                require(int(r.headers.get("content-length", count)) == count, "Bad content length")
                buf = bytearray()
                deadline = time.monotonic() + 120
                for piece in r.iter_content(MIB):
                    require(len(piece) <= count - len(buf), "Oversized response")
                    if time.monotonic() > deadline:
                        raise requests.Timeout("Chunk deadline")
                    buf.extend(piece)
                if len(buf) != count:
                    raise requests.ConnectionError("Short read")
                return buf
        except requests.RequestException as exc:
            if attempt == 4:
                raise RuntimeError(f"Transfer failed {name} offset {start} {type(exc).__name__}") from None
            time.sleep(2**attempt)


def check(row, path):
    size = path.stat().st_size
    require(size == row["size"], f"Wrong file size: {path.name}")
    sha = hashlib.sha256()
    obj = hashlib.sha1(f"blob {size}\0".encode()) if "lfs" not in row else sha
    with path.open("rb") as f:
        while buf := f.read(4 * MIB):
            sha.update(buf)
            if obj is not sha:
                obj.update(buf)
    require(obj.hexdigest() == identity(row), f"Digest mismatch: {path.name}")
    return {"bytes": size, "sha256": sha.hexdigest(), "hf_etag": identity(row)}


def metadata(name):
    row = listing[name]
    path = ROOT / name
    require(path.resolve().is_relative_to(ROOT), "Destination escaped")
    if path.exists():
        return check(row, path)
    path.parent.mkdir(exist_ok=True)
    require(row["size"] <= 16 * MIB, f"Oversized metadata: {name}")
    data = request_piece(row, 0, row["size"])
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as f:
        f.write(data)
    result = check(row, part)
    part.rename(path)
    return result


def publish(stage, progress=None):
    state["stage"] = stage
    state["remaining_shards"] = [s for s in state["shard_inventory"] if s not in state["files"]]
    state["free_bytes"] = shutil.disk_usage(ROOT).free
    state["progress"] = progress
    atomic_json(MANIFEST, state)


def preflight():
    global listing, state
    require(not any((ROOT / s).exists() or (ROOT / (s + ".part")).exists() for s in STAGE3),
            "Stage 3 already started. Use --stage3 to preserve the manifest")
    free = shutil.disk_usage(ROOT.anchor).free
    print("Preflight free bytes", free, flush=True)
    require(ROOT.resolve() == ROOT, "Refusing redirected target")
    MANIFEST.parent.mkdir(exist_ok=True)
    info = session().get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
                         timeout=(6, 15)).json()
    require(info["sha"] == REV, "Revision mismatch")
    listing = {item["rfilename"]: item for item in info["siblings"]}
    for name, pin in PINS["files"].items():
        row = listing[name]
        require(row["size"] == pin["bytes"] and identity(row) == pin["etag"], "Pin drift")
    required = sum(listing[s]["size"] for s in META + SHARDS if not (ROOT / s).exists())
    require(free > required + 2**30, "Insufficient staging space")
    ROOT.mkdir(exist_ok=True)
    state = {"repo": REPO, "model_rev": REV, "model_dir": ROOT.as_posix(),
             "requested_baseline": {"engine_head": "132c249", "golden_head": "658b5e5"},
             "acquisition_baseline": {"engine_head": "ff82405", "golden_head": "f73397d"},
             "initial_free_bytes": free, "files": {}, "stage1_allowlist": SHARDS,
             "shard_inventory": {name: {"bytes": row["size"], "sha256": identity(row)}
                                 for name, row in listing.items() if name.endswith(".safetensors")}}
    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_bytes())
        require(previous["model_rev"] == REV, "Manifest revision mismatch")
        state["initial_free_bytes"] = previous["initial_free_bytes"]
    with cf.ThreadPoolExecutor(5) as pool:
        for name, result in zip(META, pool.map(metadata, META)):
            state["files"][name] = result
            print(name, result["bytes"], flush=True)
    w = json.loads((ROOT / INDEX).read_bytes())["weight_map"]
    layer = {k: v for k, v in w.items() if k.startswith("model.language_model.layers.0.")}
    ple = {k: v for k, v in w.items() if ".ngram_embedding." in k}
    require(set(layer.values()) == {SHARDS[0]} and set(ple.values()) == {SHARDS[1]}, "Allowlist drift")
    require(sum(".mlp.experts." in k for k in layer) == 256 * 3 * 4, "Incomplete layer")
    for field in ("shared_expert", "hc_norm.weight", "linear_attn.norm.weight", "mlp.gate.", "linear_attn", "hyper_connection"):
        require(any(field in k for k in layer), f"Missing layer field {field}")
    state["coverage"] = {"layer0_keys": len(layer), "ngram_embedding_keys": len(ple), "index_keys": len(w)}
    publish("metadata_verified")
    print("Stage 0 verified", state["coverage"], flush=True)


def resume_stage3():
    global listing, state
    state = json.loads(MANIFEST.read_bytes())
    require(ROOT.resolve() == ROOT and state["model_dir"] == ROOT.as_posix() and
            state["repo"] == REPO and state["model_rev"] == REV, "Wrong staged checkpoint")
    inventory = state["shard_inventory"]
    require(set(inventory) == set(SHARDS + STAGE3), "Unexpected shard inventory")
    listing = {}
    for name, row in inventory.items():
        pin = PINS["files"][name]
        require(row == {"bytes": pin["bytes"], "sha256": pin["etag"]}, f"Pin drift: {name}")
        listing[name] = {"rfilename": name, "size": row["bytes"], "blobId": row["sha256"],
                         "lfs": {"sha256": row["sha256"]}}
    free = shutil.disk_usage(ROOT).free
    required = sum(inventory[s]["bytes"] for s in STAGE3 if not (ROOT / s).exists())
    print("Preflight free bytes", free, "required", required, flush=True)
    require(free > required + 2**30, "Insufficient staging space")
    for name in META + SHARDS:
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT), "Destination escaped")
        if name in META:
            row = state["files"][name]
            require(path.stat().st_size == row["bytes"] and
                    hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"],
                    f"Metadata digest mismatch: {name}")
        else:
            require(check(listing[name], path) == state["files"][name], f"Manifest drift: {name}")
            print("SHA256 verified", name, flush=True)
    state["stage3_allowlist"] = STAGE3


CHUNK = 32 * MIB
WORKERS = 8


def shard(name):
    row = listing[name]
    size = row["size"]
    path = ROOT / name
    require(path.resolve().is_relative_to(ROOT), "Destination escaped")
    if path.exists():
        return check(row, path)
    part = path.with_suffix(".safetensors.part")
    journal = path.with_suffix(".safetensors.progress.json")
    resume = {"sha256": identity(row), "chunk_bytes": CHUNK, "chunks": {}}
    if journal.exists():
        saved = json.loads(journal.read_bytes())
        require(saved["sha256"] == identity(row) and saved["chunk_bytes"] == CHUNK,
                "Invalid partial file identity")
        if part.exists():
            resume = saved
    elif part.exists():
        raise ValueError(f"Unmanaged .part file {part.name}")
    atomic_json(journal, resume)
    done = resume["chunks"]
    offsets = range(0, size, CHUNK)
    with part.open("r+b" if part.exists() else "xb+") as f:
        for start in offsets:
            key = str(start)
            if key in done:
                f.seek(start)
                actual = hashlib.sha256(f.read(min(size - start, CHUNK))).hexdigest()
                if actual != done[key]:
                    del done[key]
        todo = [start for start in offsets if str(start) not in done]
        received = 0
        began = time.monotonic()
        def copy(start):
            count = min(CHUNK, size - start)
            buf = request_piece(row, start, count)
            sha = hashlib.sha256(buf).hexdigest()
            with lock:
                f.seek(start)
                require(f.write(buf) == count, "Short write")
            return str(start), count, sha
        lock = threading.Lock()
        with cf.ThreadPoolExecutor(WORKERS) as pool:
            futures = [pool.submit(copy, start) for start in todo]
            try:
                for future in cf.as_completed(futures):
                    key, count, sha = future.result()
                    received += count
                    done[key] = sha
                    if len(done) % 8 == 0 or len(done) == len(offsets):
                        with lock:
                            f.flush()
                        atomic_json(journal, resume)
                        amount = sum(min(CHUNK, size - int(i)) for i in done)
                        rate = received / (time.monotonic() - began) / MIB
                        print(name, amount, "/", size, round(rate, 2), "MiB/s", flush=True)
                        publish("downloading", {"name": name, "bytes_written": amount, "bytes": size})
            except BaseException:
                for job in futures:
                    job.cancel()
                raise
        f.flush()
        os.fsync(f.fileno())
    publish("verifying_sha256", {"name": name})
    result = check(row, part)
    part.rename(path)
    journal.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", required=True, action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--stage3", action="store_true", help="Complete shards 3 and 4 after Stage 2")
    args = parser.parse_args()
    if args.stage3:
        resume_stage3()
    else:
        preflight()
        if args.metadata_only:
            return
    for name in (STAGE3 if args.stage3 else SHARDS):
        state["files"][name] = shard(name)
        publish("verified", {"name": name})
        print("SHA256 verified", name, flush=True)
    publish("stage3_complete" if args.stage3 else "stage2_complete")


if __name__ == "__main__":
    main()

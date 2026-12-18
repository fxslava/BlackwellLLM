"""Pinned Qwen4 metadata and physical ranges. No network or tensor runtimes."""
import hashlib
import json
import math
from pathlib import Path

PINS = json.loads(Path(__file__).with_name("q4_ranges.json").read_text())
REV = PINS["revision"]
OUT = Path(__file__).resolve().parents[1] / "dumps/qwen4" / REV
INDEX = "model.safetensors.index.json"
SAMPLES = [(0, 0), (20, 127), (39, 255)]
WIDTHS = {"F32": 4, "I64": 8, "BF16": 2, "U8": 1, "F8_E4M3": 1}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verified(path, size, sha):
    require(0 < size <= 16 << 20 and path.stat().st_size == size, f"Size mismatch: {path.name}")
    with path.open("rb") as f:
        data = f.read(size)
    require(digest(data) == sha, f"SHA-256 mismatch: {path.name}")
    return data


def unique(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate JSON key")
    return result


def validate_header(name, raw, size, index):
    length = int.from_bytes(raw[:8], "little")
    require(length == len(raw) - 8 and 0 < length < size - 8, "Invalid header extent")
    header = json.loads(raw[8:], object_pairs_hook=unique)
    header.pop("__metadata__", None)
    cursor = 0
    for key, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
        require(index.get(key) == name, f"Wrong shard for {key}")
        lo, hi = entry["data_offsets"]
        shape = entry["shape"]
        require(type(lo) is int and type(hi) is int and cursor == lo < hi <= size - len(raw),
                f"Overlap, hole or invalid range: {key}")
        require(isinstance(shape, list) and all(type(d) is int and d > 0 for d in shape),
                f"Invalid shape: {key}")
        width = WIDTHS[entry["dtype"]]
        require(hi - lo == math.prod(shape) * width and (len(raw) + lo) % width == 0,
                f"Invalid byte count or alignment: {key}")
        cursor = hi
    require(cursor + len(raw) == size, "Incomplete shard table")
    return len(raw), header


def audit(root=OUT):
    """Audit the offline header cache or a complete, independently rehashed checkpoint."""
    headers = {}
    for name, info in PINS["files"].items():
        if name.endswith(".json"):
            continue
        if root == OUT:
            data = verified(root / (name + ".header"), info["read"], info["sha256"])
        else:
            path = root / name
            require(path.stat().st_size == info["bytes"], f"Wrong size: {name}")
            with path.open("rb") as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == info["etag"], f"Digest: {name}")
                f.seek(0)
                data = f.read(info["read"])
            require(digest(data) == info["sha256"], f"Header: {name}")
            print(f"Verified {name} {info['bytes']} {info['etag']}", flush=True)
        headers[name] = data
    def metadata(name):
        info = PINS["files"][name]
        return json.loads(verified(root / name, info["bytes"], info["sha256"]), object_pairs_hook=unique)
    config, manifest = metadata("config.json"), metadata(INDEX)
    index = manifest["weight_map"]
    for name, raw in headers.items():
        headers[name] = validate_header(name, raw, PINS["files"][name]["bytes"], index)
    require(sum(len(h) for _, h in headers.values()) == len(index) == 124267, "Index coverage")
    require(sum(PINS["files"][name]["bytes"] - origin for name, (origin, _) in headers.items())
            == manifest["metadata"]["total_size"], "Payload size mismatch")
    group = config["quantization_config"]["config_groups"]["group_0"]
    for field in ("weights", "input_activations"):
        require(group[field] == dict(dynamic=False, num_bits=4, type="float", group_size=16),
                f"Unexpected quantization: {field}")
    alignments = {}
    for layer in range(40):
        bank = f"model.language_model.layers.{layer}.mlp.experts"
        require(bank in group["targets"], "Missing expert target")
        for expert in range(256):
            for proj, n, k in [("down", 2048, 512), ("gate", 512, 2048), ("up", 512, 2048)]:
                prefix = f"{bank}.{expert}.{proj}_proj."
                for field, dtype, shape in [
                    ("weight", "U8", [n, k // 2]), ("weight_scale", "F8_E4M3", [n, k // 16]),
                    ("weight_scale_2", "F32", []), ("input_scale", "F32", [])]:
                    key = prefix + field
                    origin, h = headers[index[key]]
                    t = h[key]
                    require((t["dtype"], t["shape"]) == (dtype, shape), f"Invalid {key}")
                    if shape:
                        alignments.setdefault(index[key], set()).add((origin + t["data_offsets"][0]) % 16)
    print("Validated 4 shards, 124267 tensors, 122880 expert fields. Offsets mod 16:", alignments)
    return index, headers


def selections(index, headers, samples):
    # Three exact byte runs per expert. No reading through unrelated gaps.
    for layer, expert in samples:
        prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
        for tag, fields in [("scalars", ["input_scale", "weight_scale_2"]),
                            ("scales", ["weight_scale"]), ("packed", ["weight"])]:
            keys = [prefix + proj + "_proj." + field
                    for proj in ("down", "gate", "up") for field in fields]
            shard = index[keys[0]]
            origin, header = headers[shard]
            spans = [header[key]["data_offsets"] for key in keys]
            if any(index[key] != shard for key in keys) or any(
                    a[1] != b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError("Unexpected projection layout")
            yield f"L{layer}-E{expert}-{tag}.bin", shard, origin + spans[0][0], spans[-1][1] - spans[0][0]

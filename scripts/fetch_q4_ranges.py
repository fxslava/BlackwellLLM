"""Opt-in range acquisition for one pinned export. Never imported by tests."""
import argparse
import re
import time
from urllib.parse import urlparse

import requests

from q4_layout import INDEX, OUT, PINS, REV, SAMPLES, audit, digest, require, selections, verified

BASE = f"https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4/resolve/{REV}/"
MIB = 1 << 20


class Reader:
    def __init__(self):
        self.session = requests.Session()
        self.session.trust_env = False
        self.deadline = time.monotonic() + 180
        self.remaining = 60 * MIB

    def read(self, name, start, length):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", name) or not name.endswith((".json", ".safetensors")):
            raise ValueError("Invalid repository path")
        if (name not in PINS["files"] or start < 0 or not 0 < length <= min(self.remaining, 16 * MIB)
                or start + length > PINS["files"][name]["bytes"]
                or (name.endswith(".safetensors") and length == PINS["files"][name]["bytes"])):
            raise ValueError("Range budget exceeded")
        self.remaining -= length
        end = start + length - 1
        url = BASE + name
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        for hop in range(4):
            if time.monotonic() >= self.deadline:
                raise TimeoutError("Range deadline")
            with self.session.get(url, headers=headers, allow_redirects=False,
                                  stream=True, timeout=(4, 10)) as r:
                if not hop:
                    if r.headers.get("X-Repo-Commit") != REV:
                        raise ValueError(f"{name}: revision mismatch or HTTP {r.status_code}")
                    etag = r.headers.get("X-Linked-Etag", r.headers.get("ETag", "")).strip('"')
                if r.is_redirect:
                    url = requests.compat.urljoin(url, r.headers["Location"])
                    target = urlparse(url)
                    if target.scheme != "https" or not (target.hostname == "huggingface.co" or
                            (target.hostname or "").endswith((".huggingface.co", ".hf.co"))):
                        raise ValueError("Unexpected redirect")
                    continue
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                if (r.status_code != 206 or not match or tuple(map(int, match.groups()[:2])) != (start, end)
                        or int(r.headers.get("Content-Length", length)) != length
                        or r.headers.get("Content-Encoding", "identity") != "identity"):
                    raise ValueError(f"{name}: rejected HTTP {r.status_code} or mismatched range")
                size = int(match[3])
                if end >= size or (name.endswith(".safetensors") and length >= size):
                    raise ValueError("Invalid or whole shard range")
                info = {"bytes": size, "etag": etag}
                if any(PINS["files"][name][k] != v for k, v in info.items()):
                    raise ValueError("Changed file identity")
                data = bytearray()
                while len(data) < length:
                    if time.monotonic() >= self.deadline:
                        raise TimeoutError("Range deadline")
                    chunk = r.raw.read(min(length - len(data), 65536))
                    if not chunk:
                        raise ValueError("Short response")
                    data.extend(chunk)
                return bytes(data)
        raise ValueError("Too many redirects")


def acquire(reader, name, start, size, target, sha):
    path = OUT / target
    if path.exists():
        verified(path, size, sha)
        return
    data = reader.read(name, start, size)
    require(digest(data) == sha, f"Bad range digest: {target}")
    with path.open("xb") as f:
        f.write(data)
    print(target, start, size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", required=True, action="store_true",
                        help="Allow HTTPS ranges for missing pinned data only.")
    parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    reader = Reader()
    for name, info in PINS["files"].items():
        target = name if name in ("config.json", INDEX) else name + ".header"
        acquire(reader, name, 0, info["read"], target, info["sha256"])
    index, headers = audit()
    for target, name, start, size in selections(index, headers, SAMPLES):
        acquire(reader, name, start, size, target, PINS["samples"][target])
    print("New response bytes", 60 * MIB - reader.remaining)


if __name__ == "__main__":
    main()

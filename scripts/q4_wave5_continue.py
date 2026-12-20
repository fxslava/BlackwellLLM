"""Run without an external GPU mutex. Each --lazy child holds the shared lease."""
import argparse
import json
from pathlib import Path
import re
import subprocess


def exercise(exe, model, count, turns):
    cmd = [str(exe), "--model", model, "--lazy", "--execution", "gpu", "--ctx", "4096",
           "--prefill-mode", "wide", "--prefill-width", "128", "--temperature", "0.8",
           "--seed", "109", "--trace-tokens", "--max-new-tokens", str(count)]
    result = subprocess.run(cmd, input="\n".join([*turns, "exit", ""]).encode(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log = result.stdout.decode("utf8", "replace")
    if result.returncode or "[error]" in log:
        raise RuntimeError(log)
    ids = [[int(x) for x in row.split()] for row in re.findall(r"^\[tokens\]([ 0-9]*)", log, re.M)]
    stats = [tuple(map(int, row)) for row in re.findall(
        r"\[stats\] prompt_tokens=(\d+) generated_tokens=(\d+) eos=(\d+) position=(\d+)", log)]
    if not ids or len(ids) != len(stats) or any(len(x) != row[1] for x, row in zip(ids, stats)):
        raise ValueError(log)
    return ids, stats, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--model", default="F:/AI/models/Qwen4-35B-A3B-NVFP4")
    args = parser.parse_args()
    prompt = "Count from one to one hundred, one number per line."
    whole, original, _ = exercise(args.exe, args.model, 8, [prompt])
    split, stats, log = exercise(args.exe, args.model, 4,
        [prompt, "/cancel-after 1", "/continue", "/continue", "Keep counting.", "/reset", prompt])
    if len(stats) != 4 or len(whole[0]) != 8 or whole[0] != split[0] + split[1]:
        raise AssertionError((original, whole, log))
    p = stats[0][3]
    if (f"[cancelled] position={p}" not in log or stats[1] != (0, 4, 0, p + 4)
            or stats[1][3] != original[0][3] or not stats[2][0]
            or stats[2][3] != p + 4 + sum(stats[2][:3])
            or "[reset] position=0" not in log or stats[3] != stats[0] or split[3] != split[0]):
        raise AssertionError(log)
    print(json.dumps({"whole": whole, "split": split, "stats": stats}))


if __name__ == "__main__":
    main()

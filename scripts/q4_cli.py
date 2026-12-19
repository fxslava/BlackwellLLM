"""Opt-in real-process checks for the paired Blackwell chat executable.

Run from Golden. 'verify' checks deterministic replay against existing captures.
'quality' reports a conversation recall probe separately from the seven-task gate.
'qwen35' exercises a separately supplied dense Qwen3.5 model.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess

from q4_layout import REV, require

OUT = Path("out")
FIRST = "Reply only with BLUE."
RECALL = "What color did you just answer? Reply only with the color in uppercase."
LIMIT = 12


def invoke(exe, flags, turns=(), code=0):
    data = "".join(line + "\n" for line in turns).encode("utf8")
    result = subprocess.run([exe, *flags], input=data, capture_output=True, timeout=600)
    stdout = result.stdout.decode("utf8").replace("\r\n", "\n")
    stderr = result.stderr.decode("utf8", errors="replace")
    require(result.returncode == code,
            f"CLI exit {result.returncode} instead of {code}: {stderr[-1200:]}\n{stdout[-1200:]}")
    if code:
        require(("[usage]" if code == 2 else "[error]") in stderr and "[stats]" not in stdout,
                f"Missing failure diagnostics: {stderr}")
    return stdout, stderr


def arguments(exe):
    usage, _ = invoke(exe, ["--help"])
    require("Usage:" in usage and "--inspect" in usage, "Missing CLI usage")
    for flags in (["--unknown"], ["--model"], ["--ctx", "4294967296"],
                  ["--temperature", "nan"], ["--schedule", "bogus"], ["--kv", "bad"],
                  ["--chat", "--serve"], ["--prefill", "loop"], ["--slots", "0"]):
        invoke(exe, flags, code=2)
    print("CLI usage and invalid arguments verified")


def check_plans(exe, model):
    plan, _ = invoke(exe, [*model, "--inspect"])
    for field in ("architecture=qwen4_moe", "context=384", "schedule=first", "kv=gpu",
                  "arithmetic=bf16", "tuning=auto", "top_p=1", "temperature=0"):
        require(field in plan.split(), f"Missing {field}: {plan}")
    budgets = re.findall(r"(?:ram|vram|pinned)_bytes=(\d+)/(\d+)", plan)
    require(len(budgets) == 3 and all(0 < int(used) <= int(cap) for used, cap in budgets), plan)
    print(plan.strip())
    # --serve uses another default. Select the actual inspected Q4 directory
    # explicitly so a tokenizer or a missing dense checkpoint cannot mask a guard.
    root = re.search(r"^model=(.+?) architecture=qwen4_moe ", plan, re.M)
    require(root, "Missing Qwen4 model directory")
    _, refusal = invoke(exe, ["--model", root[1], "--serve"], code=1)
    require("Qwen4" in refusal and "--serve" in refusal, refusal)

    # Real template size is known after tokenizer setup, before the loader.
    for flags in (["--ctx", "4", "--max-new-tokens", "1"],
                  ["--ctx", "128", "--system", "extra " * 128]):
        stdout, error = invoke(exe, [*model, *flags], code=1)
        require("shortest user message" in error and "[Safetensors]" not in stdout,
                f"Impossible template admitted or loaded weights: {error}")

    # Keep the same usable cap for all trials. Auto may resize only an
    # unpinned expert pool. An explicit fitting count must remain exact.
    limited = [*model, "--inspect", "--vram-mib", "7300"]
    auto, _ = invoke(exe, limited)
    slots = re.search(r"\bslots=(\d+)\b", auto)
    memory = re.search(r"\bvram_bytes=(\d+)/(\d+)\b", auto)
    require(slots and 0 < int(slots[1]) < 1024 and memory and
            0 < int(memory[1]) <= int(memory[2]) <= 7300 * (1 << 20), auto)
    pinned, _ = invoke(exe, [*limited, "--slots", "128"])
    require("slots=128" in pinned.split(), pinned)
    for extra in (["--slots", "1024"], ["--autotune", "manual"]):
        _, error = invoke(exe, [*limited, *extra], code=1)
        require("requested migration slots" in error, error)
    print("Qwen4 --serve refused. Automatic slots at 7300 MiB:", slots[1],
          "Explicit 128 retained, explicit 1024 and manual defaults rejected.")
    explicit = ["--ctx=192", "--max-new-tokens", "8", "--execution", "gpu", "--schedule", "dynamic",
                "--teams", "2", "--threads", "1", "--slots", "128", "--protection", "0",
                "--chunk", "7", "--ple", "ssd", "--kv", "ram_int8", "--arithmetic", "bf16",
                "--autotune", "manual", "--preference", "performance", "--temperature", "0.5",
                "--top-p", "0.75", "--top-k", "5", "--seed", "42"]
    plan, _ = invoke(exe, [*model, "--inspect", *explicit])
    for field in ("context=192", "max_new_tokens=8", "schedule=dynamic", "teams=2", "threads=1",
                  "slots=128", "protection=0", "chunk=7", "kv=ram_int8", "ple=ssd", "tuning=manual",
                  "preference=performance", "temperature=0.5", "top_p=0.75", "top_k=5", "seed=42"):
        require(field in plan.split(), f"Missing {field}: {plan}")
    print(plan.strip())
    for bad in (["--ctx", "385"], ["--arithmetic", "ordered", "--kv", "gpu"],
                ["--preference", "quality", "--kv", "ram_int8"], ["--execution", "gpu", "--teams", "2"],
                ["--ram-mib", "1"], ["--vram-mib", "1"], ["--pinned-mib", "1"]):
        invoke(exe, [*model, "--inspect", *bad], code=1)


def completed(block):
    fields = re.search(r"^\[stats\] (.+)$", block, re.M)
    tokens = re.search(r"^\[tokens\]([ 0-9]*)$", block, re.M)
    require(fields and tokens and tokens.end() < fields.start(), f"Missing trace/stats: {block}")
    ids = list(map(int, tokens[1].split()))
    record = dict(item.split("=", 1) for item in fields[1].split())
    prompt, count, eos, position = [int(record[k]) for k in
                                    ("prompt_tokens", "generated_tokens", "eos", "position")]
    require(prompt > 0 and count == len(ids) and 0 <= count <= LIMIT and eos in (0, 1)
            and (eos or count == LIMIT) and position >= prompt + count + eos, str(record))
    for phase, n in (("prefill", prompt), ("decode", count)):
        ms = float(record[phase + "_ms"])
        rate = float(record[phase + "_tps"])
        require(math.isfinite(ms) and ms > 0 and math.isfinite(rate)
                and math.isclose(rate, 1000*n/ms, rel_tol=0.002, abs_tol=0.01), str(record))
    answer = block.split("Assistant > ", 1)[1].split("\n[tokens]", 1)[0]
    return dict(text=answer, tokens=ids, prompt=prompt, eos=eos, position=position)


def reference(policy):
    directory = OUT/"qsa-gpu"
    data = json.loads((directory/f"generation-{policy}.json").read_text("utf8"))
    log = (directory/f"rel-sig-{policy}.log").read_text("utf8", errors="replace")
    require("[  PASSED  ] 1 test" in log and len(data["runs"]) == 12, "Unverified Golden run")
    require(data["revision"] == REV and data["policy"] == policy and data["kv"] == "gpu"
            and data["arithmetic"] == "bf16", "Wrong Golden baseline")
    return {r["name"]: dict(text=bytes(r["bytes"]).decode("utf8"), tokens=r["tokens"],
                             prompt=r["prompt"], eos=int(bool(r["eos"])), position=r["position"])
            for r in data["runs"] if r["name"] in ("instruction", "language")}


def conversation(exe, flags, dense, policy):
    turns = [FIRST, "/cancel-after 1", RECALL, "3"*2048, RECALL, "/reset", FIRST, RECALL]
    if not dense:
        turns += ["/reset", "只回答北京是哪个国家的首都。只写国名。"]
    stdout, stderr = invoke(exe, [*flags, "--trace-tokens", "--max-new-tokens", str(LIMIT)], turns+["exit"])
    print(stdout, flush=True)
    print(stderr, flush=True)
    blocks = stdout.split("User > ")
    require(len(blocks) == len(turns)+2, "Unexpected interactive turn count")
    require(("architecture=qwen3_5_text" if dense else "architecture=qwen4_moe") in blocks[0].split(),
            "Wrong effective architecture")
    require(stderr.count("[error]") == 1 and re.search(r"\[error\].*context", stderr, re.I),
            "Expected one recoverable context error")
    first = completed(blocks[1])
    require(first["tokens"], "Empty first generation")
    require(f"[cancelled] position={first['position']}" in blocks[3]
            and "[tokens]" not in blocks[3] and "[stats]" not in blocks[3], "Cancellation mutated history")
    require("[stats]" not in blocks[4] and "[tokens]" not in blocks[4], "Overflow committed a response")
    require("[reset] position=0" in blocks[6], "Reset failed")
    second = completed(blocks[5])
    require(second["position"] > first["position"], "Missing committed continuation")
    require((first, second) == (completed(blocks[7]), completed(blocks[8])),
            "Cancel/overflow recovery differs from clean reset replay")
    if not dense:
        require(f"schedule={policy}" in blocks[0].split() and "arithmetic=bf16" in blocks[0].split()
                and "kv=gpu" in blocks[0].split(), "Unexpected CLI execution plan")
        baseline = reference(policy)
        require(first == baseline["instruction"], "First prompt differs from Golden token/byte/EOS control")
        require(second["position"] == first["position"]+second["prompt"]+len(second["tokens"])+second["eos"],
                "Unexpected continuation position")
        require("[reset] position=0" in blocks[9] and completed(blocks[10]) == baseline["language"],
                "UTF-8 prompt or response differs from Golden")
    print("Verified cancellation, overflow, retained history, trace, timing and reset replay")


def console_break(exe):
    """Use only the child process group. Requires a Windows console."""
    import signal
    from threading import Timer

    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0,
                          creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) as child:
        timer = Timer(300, child.kill)
        timer.start()
        try:
            # Wait for the first generated byte of a long response, before
            # any newline or stats. A buffered-only stream cannot pass this.
            child.stdin.write(b"Count from 1 to 100 separated by commas.\n")
            transcript = bytearray()
            while not transcript.endswith(b"Assistant > "):
                byte = child.stdout.read(1)
                require(byte, f"CLI closed during startup: {transcript[-1000:]}")
                transcript.extend(byte)
            byte = child.stdout.read(1)
            require(byte and byte not in b"\r\n", "No live generated byte")
            transcript.extend(byte)
            child.send_signal(signal.CTRL_BREAK_EVENT)
            tail, _ = child.communicate((FIRST+"\n"+RECALL+"\nexit\n").encode())
            transcript.extend(tail)
            text = transcript.decode("utf8", errors="replace").replace("\r\n", "\n")
            print(text, flush=True)
            require(child.returncode == 0 and "[error]" not in text, "Console break execution failed")
            require("[cancelled] position=0" in text and text.count("[stats]") == 2 and
                    "max_new_tokens=64" in text and "position=30 " in text and "position=58 " in text,
                    "Expected a rolled-back request and two completed default turns")
        finally:
            timer.cancel()
            if child.poll() is None:
                child.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["arguments", "inspect", "verify", "quality", "qwen35", "console"])
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Omit to exercise the Qwen4 CLI default")
    parser.add_argument("--execution", choices=["first", "gpu", "dynamic"])
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    model = ["--model", str(args.model)] if args.model else []
    if args.execution and args.action not in ("verify", "quality"):
        parser.error("--execution applies only to verify and quality")
    if args.action == "console":
        if model:
            parser.error("console verifies the default invocation without arguments")
        console_break(exe)
    elif args.action == "arguments":
        arguments(exe)
    elif args.action == "inspect":
        check_plans(exe, model)
    elif args.action == "qwen35":
        if not model or args.execution:
            parser.error("qwen35 requires --model and no expert policy")
        conversation(exe, [*model, "--ctx", "384", "--temperature", "0"], True, None)
    else:
        flags = model + (["--execution", args.execution] if args.execution else [])
        if args.action == "verify":
            conversation(exe, flags, False, args.execution or "first")
        else:
            stdout, stderr = invoke(exe, [*flags, "--trace-tokens", "--max-new-tokens", str(LIMIT)],
                                    [FIRST, RECALL, "exit"])
            print(stdout, flush=True)
            require("[error]" not in stderr, stderr)
            blocks = stdout.split("User > ")
            require(len(blocks) == 4, "Expected two completed quality turns")
            for block in blocks[1:3]:
                row = completed(block)
                require(row["text"].strip() == "BLUE" and row["eos"], "Conversation recall failed")


if __name__ == "__main__":
    main()

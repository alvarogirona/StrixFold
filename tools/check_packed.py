"""Compare serial and burst prompt logits, output hashes and cache offsets on an isolated head."""
import argparse
import concurrent.futures
import json
import random
import subprocess
import threading
import time

from bench_concurrent import stream


def traces():
    logs = subprocess.run(["podman", "logs", "strixfold-head"], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    logits = [json.loads(line) for line in logs.splitlines() if line.startswith('{"prompt_logits":')]
    return logits, logs.count("lanes: packed prefill ")


def run(i, prompt, gate=None, tokens=32):
    item = dict(kind="chat", prompt=prompt, name=str(i), thinking=True, top_k=20)
    r = stream("http://127.0.0.1:18080", "dsv41", item, tokens, 0.7, 1214 + i, gate=gate)
    if r.get("error") or r["tokens"] != tokens or not r["token_sha"]:
        raise RuntimeError((i, r.get("error"), r["tokens"]))
    return r["prompt_tokens"], r["cached_tokens"], r["token_sha"]


def check(prompts, warm, *, wide=False, control=False):
    before, initial = traces()
    tokens = 12 if wide else 32
    serial = [run(i, p, tokens=tokens) for i, p in enumerate(prompts)]
    gate = threading.Barrier(len(prompts), timeout=30)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(run, i, p, gate, tokens) for i, p in enumerate(prompts)]
        burst = [j.result() for j in jobs]
    elapsed = time.monotonic() - start
    after, count = traces()
    rows = after[len(before):]
    n = len(prompts)
    if len(rows) != 2 * n or (count > initial) == control:
        raise RuntimeError(("unexpected logits or pair count", len(rows), count - initial))
    for group in (rows[:n], rows[n:]):
        if sorted(r["rows"] for r in group) != sorted(r[0] for r in serial):
            raise RuntimeError("prompt length mismatch")
    def signatures(group):
        return sorted((r["rows"], r["sha256"]) for r in group)

    if signatures(rows[:n]) != signatures(rows[n:]):
        raise RuntimeError(("prompt logits changed", rows))
    if burst != serial or not all(bool(r[1]) == warm for r in burst):
        raise RuntimeError(("token or cache mismatch", serial, burst))
    fresh = [length - (cached or 0) for length, cached, _ in burst]
    if wide and not all(512 <= n <= 1024 for n in fresh):
        raise RuntimeError(("expected split prompts", fresh))
    print(json.dumps(dict(warm=warm, pairs=count - initial, fresh=fresh,
                          burst_seconds=elapsed, results=burst)), flush=True)


def words(seed, n):
    return " ".join(random.Random(seed).choices("east west green road lake sky river red".split(), k=n))


def check_wide(control):
    # Measure template overhead rather than assuming a specific tokenizer.
    overhead = run(0, words(1214, 128), tokens=1)[0] - 128
    for lengths in [(512, 513, 575, 620, 639, 640, 711, 767),
                    (768, 781, 810, 831, 880, 896, 1024, 1024)]:
        check([words(100 + i, n - overhead) for i, n in enumerate(lengths)], False,
              wide=True, control=control)
    histories = []
    for i, fresh in enumerate((512, 513, 538, 572, 601, 617, 639, 640)):
        base = 8192 + 512 * (i % 3)
        history = words(600 + i, base + 160)
        length, _, _ = run(i, history, tokens=1)
        histories.append(history + " " + words(700 + i, base + fresh - length))
    check(histories, True, wide=True, control=control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-only", action="store_true")
    parser.add_argument("--control", action="store_true", help="require no packed calls for wide prompts")
    args = parser.parse_args()
    if args.control and not args.wide_only:
        parser.error("--control requires --wide-only")
    if args.wide_only:
        check_wide(args.control)
        raise SystemExit
    for lengths in [(34, 35, 40, 55, 66, 94, 98, 99, 101, 190),
                    (120, 139, 154, 168, 206, 225, 270, 308, 399, 467)]:
        check([words(i, n) for i, n in enumerate(lengths)], False)
    histories = [words(300 + i, 8192 + 512 * (i % 3) + 145) for i in range(8)]
    for i, history in enumerate(histories):
        run(i, history, tokens=1)
    check([h + " " + words(500 + i, 40 + i * 27) for i, h in enumerate(histories)], True)

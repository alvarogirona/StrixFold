"""Compare serial and burst prompt logits, output hashes and cache offsets on an isolated head."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time

from bench_concurrent import stream


def traces():
    logs = subprocess.run(["podman", "logs", "strixfold-head"], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
    logits = [json.loads(line) for line in logs.splitlines() if line.startswith('{"prompt_logits":')]
    pairs = [line for line in logs.splitlines() if "lanes: packed prefill " in line]
    return logits, len(pairs), sum(line.endswith(" rows after decode") for line in pairs)


def request(i, prompt, gate=None, tokens=32):
    item = dict(kind="chat", prompt=prompt, name=str(i), thinking=True, top_k=20)
    r = stream("http://127.0.0.1:18080", "dsv41", item, tokens, 0.7, 1214 + i, gate=gate)
    if r.get("error") or r["tokens"] != tokens or not r["token_sha"] or not r["first"]:
        raise RuntimeError((i, r.get("error"), r["tokens"]))
    return r


def run(i, prompt, gate=None, tokens=32):
    r = request(i, prompt, gate, tokens)
    return r["prompt_tokens"], r["cached_tokens"], r["token_sha"]


def check(prompts, warm, *, wide=False, control=False):
    before, initial, _ = traces()
    tokens = 12 if wide else 32
    serial = [run(i, p, tokens=tokens) for i, p in enumerate(prompts)]
    gate = threading.Barrier(len(prompts), timeout=30)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(run, i, p, gate, tokens) for i, p in enumerate(prompts)]
        burst = [j.result() for j in jobs]
    elapsed = time.monotonic() - start
    after, count, _ = traces()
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


def measure(prompts, expected, tokens, control, require_yield):
    before, initial, previous = traces()
    gate = threading.Barrier(len(prompts), timeout=30)
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(request, i, p, gate, tokens) for i, p in enumerate(prompts)]
        runs = [job.result() for job in jobs]
    after, count, resumed = traces()
    rows = after[len(before):]
    actual = [(r["prompt_tokens"] - (r["cached_tokens"] or 0), r["cached_tokens"] or 0)
              for r in runs]
    if actual != expected:
        raise RuntimeError(("unexpected fresh/cached rows", actual, expected))
    signatures = sorted((r["rows"], r["sha256"]) for r in rows)
    if [n for n, _ in signatures] != sorted(sum(x) for x in expected):
        raise RuntimeError("missing prompt logit signatures")
    if (count > initial) == control:
        raise RuntimeError(("unexpected packed pair count", count - initial))
    yields = resumed - previous
    if require_yield and not 0 < yields <= count - initial:
        raise RuntimeError(("no completed packed continuation after decode", yields))
    start = min(r["sent"] for r in runs)
    last_first = max(r["first"] for r in runs)
    wall = max(r["last"] for r in runs) - start
    overlap = min(r["last"] for r in runs) - last_first
    if overlap <= 0:
        raise RuntimeError("no concurrent decode interval; increase --tokens")
    gaps = [b[0] - a[0] for r in runs for a, b in zip(r["pieces"], r["pieces"][1:])]
    # Hash lengths with the logits: responses can arrive in a different order.
    digest = hashlib.sha256(json.dumps(signatures).encode()).hexdigest()
    return dict(n=len(runs), tokens=tokens, pairs=count - initial, yields=yields, rows=[list(x) for x in actual],
                logits=digest, hashes=[r["token_sha"] for r in runs],
                wall_s=wall, wall_tps=len(runs) * tokens / wall,
                mean_ttft_s=statistics.mean(r["ttft_s"] for r in runs),
                last_ttft_s=last_first - start, max_gap_s=max(gaps, default=0),
                overlap_s=overlap)


def benchmark(args):
    # A single common document keeps the same 8192-row checkpoint across
    # bursts. These tails end before the next reusable 512-row checkpoint.
    cold = (512, 640, 767, 768, 831, 896, 1024, 573, 695, 809)
    warm = (512, 513, 538, 572, 601, 617, 639, 640, 552, 590)
    reference = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            r = json.loads(line)
            reference[r["case"], r["n"], r["rep"]] = r
    with args.out.open("x") as out:
        for case, lengths in (("cold", cold), ("cached", warm)):
            base = 8192 if case == "cached" else 0
            prefix = words(1214, base + 160)
            length = run(0, prefix, tokens=1)[0]
            for n in args.levels:
                # Unique prompt lengths within a burst, even when n changes.
                expected = [(size, base) for size in lengths[:n]]
                prompts = [prefix + " " + words(1500 + i, size + base - length)
                           for i, (size, _) in enumerate(expected)]
                for rep in range(args.reps):
                    result = measure(prompts, expected, args.tokens, args.control, args.require_yield)
                    result.update(case=case, rep=rep)
                    if args.reference:
                        ref = reference[case, n, rep]
                        for k in ("tokens", "rows", "logits", "hashes"):
                            if result[k] != ref[k]:
                                raise RuntimeError((case, n, rep, k, "differs from control"))
                    print(json.dumps(result), file=out, flush=True)
                    print(case, n, rep, "pairs", result["pairs"], "yields", result["yields"],
                          "mean %.2fs last %.2fs wall %.2f t/s together %.2fs" %
                          (result["mean_ttft_s"], result["last_ttft_s"], result["wall_tps"],
                           result["overlap_s"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-only", action="store_true")
    parser.add_argument("--control", action="store_true", help="require no packed calls for wide prompts")
    parser.add_argument("--require-yield", action="store_true", help="require resumed pairs in every burst")
    parser.add_argument("--out", type=Path, help="benchmark simultaneous wide bursts instead of serial checks")
    parser.add_argument("--reference", type=Path, help="compare benchmark digests and cache offsets")
    parser.add_argument("--levels", type=int, nargs="+", choices=(7, 10), default=[7, 10])
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=320)
    args = parser.parse_args()
    if args.require_yield and (args.control or not args.out):
        parser.error("--require-yield requires --out and cannot be combined with --control")
    if args.out:
        if args.wide_only or args.reps < 1 or args.tokens < 2:
            parser.error("benchmark requires at least two tokens and one repetition without --wide-only")
        benchmark(args)
        raise SystemExit
    if args.reference:
        parser.error("--reference requires --out")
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

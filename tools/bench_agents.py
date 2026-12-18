"""Repeatable, independent multi-agent bursts. Save token digests, not prompts or outputs."""
import argparse
import concurrent.futures
import json
import math
import random
import statistics
import threading
from pathlib import Path

from bench_concurrent import aggregates, stream

TASKS = (
    "Build a bounded concurrent FIFO in Go with tests for cancellation.",
    "Write an RFC for migrating a payments ledger to an append-only schema.",
    "Explain DNS resolution and negative caching with concrete examples.",
    "Implement an incremental CSV reader in Rust. Include quoted newlines.",
    "Derive and implement an algorithm for finding bridges in a graph.",
    "Write a travel essay contrasting Florence and Kyoto in spring.",
    "Design a distributed job queue. Analyze what happens after a power outage.",
    "Describe how a compiler generates SSA, using worked examples.",
    "Implement a Python parser for ISO dates with property tests.",
    "Prove the central limit theorem under explicit assumptions.",
)


def quantile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def long_histories(base, size, count):
    """Prime one common document, then branch into independent cached sessions."""
    def words(seed, n):
        rng = random.Random(seed)
        return " " + " ".join(rng.choices("east west green road lake sky river red".split(), k=n))

    def prime(text, name):
        item = dict(kind="chat", prompt=text, name=name, thinking=True)
        r = stream(base, "dsv41", item, 1, 0, 3)
        if r.get("error") or r["tokens"] != 1 or not r["prompt_tokens"]:
            raise RuntimeError((name, r.get("error"), r["tokens"]))
        print("prime", name, r["prompt_tokens"], "cached", r["cached_tokens"], flush=True)

    document = words(1214, size + 160)
    prime(document, "shared")
    histories = []
    for i in range(count):
        # A long outlier in both groups, with offsets spread across a disk block.
        extra = (size if i == 6 else (i % 4 + 1) * 2048) + (i * 389) % 2048
        text = document + words(1500 + i, extra)
        prime(text, i)
        histories.append(text)
    return histories


def burst(base, n, tokens, mode, rep, cold_size, histories=None):
    gate = threading.Barrier(n, timeout=30)
    ready = [threading.Event() for _ in range(n)]
    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n + 1) as pool:
        for i in range(n):
            prompt = TASKS[i]
            if histories is not None:
                # Append a synthetic turn independent of sampled output.
                histories[i] += (" north south" * 50) + "\nIgnore the list above. " + prompt
                prompt = histories[i]
            item = dict(kind="chat", prompt=prompt, name=str(i), ready=ready[i], thinking=mode != "greedy",
                        top_k=40 if i % 2 else 20)
            temp = 0 if mode == "greedy" or (mode == "mixed" and i % 3 == 0) else 0.7
            tasks.append(pool.submit(stream, base, "dsv41", item, tokens, temp, 1214 + i, True, gate))
        fill = None
        if mode == "fill":
            rng = random.Random(100 + rep)
            prompt = " ".join(rng.choices("east west green road lake sky river red".split(), k=cold_size or 8192))
            if cold_size:
                prompt += "\nIgnore the list. Write a Python implementation of binary search with unit tests."
            if not all(event.wait(30) for event in ready):
                raise RuntimeError("not all streams started")
            limit = 32 if cold_size else 8
            fill = stream(base, "dsv41", dict(kind="chat", prompt=prompt, name="cold"), limit, 0, 3)
            if fill.get("error") or fill["tokens"] != limit or not fill["token_sha"] or not fill["first"]:
                raise RuntimeError(fill.get("error", "incomplete cold response"))
        runs = [t.result() for t in tasks]
    for r in runs:
        if r.get("error") or r["tokens"] != tokens or not r["token_sha"] or not r["decode_tps"]:
            raise RuntimeError((r["prompt"], r.get("error"), r["tokens"], r["token_sha"]))
    elapsed = max(r["last"] for r in runs) - min(r["sent"] for r in runs)
    gaps = [b[0] - a[0] for r in runs for a, b in zip(r["pieces"], r["pieces"][1:])]
    row = dict(n=n, mode=mode, rep=rep, tokens=tokens, wall_tps=n * tokens / elapsed,
               decode_tps=aggregates(runs)["aggregate_tps"], p95_gap_ms=quantile(gaps, .95) * 1000,
               max_gap_ms=max(gaps) * 1000, last_ttft=max(r["ttft_s"] for r in runs),
               median_stream=statistics.median(r["decode_tps"] for r in runs),
               hashes=[r["token_sha"] for r in runs])
    if histories is not None:
        overlap = min(r["last"] for r in runs) - max(r["first"] for r in runs)
        if overlap <= 0:
            raise RuntimeError("no full-concurrency interval; increase --tokens")
        row.update(prompts=[r["prompt_tokens"] for r in runs], cached=[r["cached_tokens"] for r in runs],
                   ttft=[r["ttft_s"] for r in runs], overlap_s=overlap,
                   estimated_steady_tps=row["decode_tps"] if n == 1 else aggregates(runs)["steady_tps"])
        if not all(row["cached"]):
            raise RuntimeError("missing cache hit: %s" % row["cached"])
        row["prefilled"] = sum(row["prompts"]) - sum(row["cached"])
    if fill:
        if not all(r["first"] < fill["sent"] < fill["first"] < r["last"] for r in runs):
            raise RuntimeError("cold prompt did not overlap all streams; increase --tokens")
        row.update(cold_size=cold_size, cold_ttft=fill["ttft_s"], cold_hash=fill["token_sha"],
                   during_fill_chunks=sum(fill["sent"] <= t < fill["first"] for r in runs for t, _ in r["pieces"]))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 7, 10])
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--cold-size", type=int, default=0, help="cold prompt in words plus coding task (0: legacy 8K list)")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--modes", nargs="+", choices=["sampled", "greedy", "mixed", "fill"],
                   default=["sampled", "mixed", "fill"])
    p.add_argument("--reference", type=Path)
    p.add_argument("--long-prefix", type=int, help="prime long sampled sessions sharing this many words")
    args = p.parse_args()
    if args.long_prefix and (args.modes != ["sampled"] or not 1 <= min(args.levels) <= max(args.levels) <= len(TASKS)):
        p.error("--long-prefix requires --modes sampled and 1-10 agents")
    base = "http://127.0.0.1:18080"
    ref = {}
    if args.reference:
        for line in args.reference.read_text().splitlines():
            r = json.loads(line)
            ref[r["mode"], r["n"], r["rep"], r["tokens"]] = r
    with args.out.open("x") as f:
        histories = long_histories(base, args.long_prefix, max(args.levels)) if args.long_prefix else None
        for mode in args.modes:
            for n in args.levels:
                if mode == "fill" and n >= 10:
                    continue
                for rep in range(args.reps):
                    r = burst(base, n, args.tokens, mode, rep, args.cold_size, histories)
                    if histories:
                        print("fresh", r["prefilled"], "last TTFT %.2fs overlap %.2fs" %
                              (r["last_ttft"], r["overlap_s"]), flush=True)
                    print(json.dumps(r), file=f, flush=True)
                    print(mode, n, rep, "wall %.2f decode %.2f gap p95 %.0f max %.0f ms" %
                          (r["wall_tps"], r["decode_tps"], r["p95_gap_ms"], r["max_gap_ms"]),
                          "cold", r.get("cold_ttft"), r.get("during_fill_chunks"), flush=True)
                    if args.reference:
                        expected = ref[mode, n, rep, args.tokens]
                        if any(r.get(k, 0) != expected.get(k, 0) for k in ("hashes", "cold_size", "cold_hash", "prompts")):
                            raise RuntimeError("token digest mismatch against reference")


if __name__ == "__main__":
    main()

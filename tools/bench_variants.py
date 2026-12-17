"""Matched agent waves against one dual-view server; store no prompts or generations."""
import argparse
import concurrent.futures
import json
import statistics
import threading

from bench_agents import TASKS, quantile
from bench_concurrent import aggregates, stream


def wave(base, names, n, mode, rep, tokens, reference):
    gate = threading.Barrier(n, timeout=30)
    edited = [mode == "edited" or (mode == "mixed" and (i + rep) % 2 == 1) for i in range(n)]

    def run(i):
        task = dict(prompt=TASKS[i], name=str(i), thinking=True, kind="chat",
                    require_model=True, top_k=40)
        r = stream(base, names[edited[i]], task, tokens, 0.7, 1214 + i, gate=gate)
        if r.get("error") or r["tokens"] != tokens or not r["token_sha"] or not r["decode_tps"]:
            raise RuntimeError((mode, n, i, r.get("error"), r["tokens"]))
        return r

    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        runs = list(pool.map(run, range(n)))
    overlap = min(r["last"] for r in runs) - max(r["first"] for r in runs)
    if overlap <= 0:
        raise RuntimeError("no full-concurrency interval; increase --tokens")
    elapsed = max(r["last"] for r in runs) - min(r["sent"] for r in runs)
    gaps = [b[0] - a[0] for r in runs for a, b in zip(r["pieces"], r["pieces"][1:])]
    hashes = [r["token_sha"] for r in runs]
    mismatch = []
    for i, digest in enumerate(hashes):
        key = (i, edited[i])
        if mode == "mixed" and key not in reference:
            raise RuntimeError("missing single-variant reference")
        if reference.setdefault(key, digest) != digest:
            mismatch.append(i)
    return dict(n=n, mode=mode, rep=rep, tokens=tokens, edited=edited, hashes=hashes,
                mismatch=mismatch, wall_tps=n * tokens / elapsed, elapsed=elapsed,
                decode_tps=aggregates(runs)["aggregate_tps"], overlap_s=overlap,
                median_stream=statistics.median(r["decode_tps"] for r in runs),
                last_ttft=max(r["ttft_s"] for r in runs), p95_gap_ms=quantile(gaps, .95) * 1000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:18080")
    p.add_argument("--standard", default="deepseek-v4.1-flash-1214")
    p.add_argument("--edited", default="deepseek-v4.1-flash-1214-uncensored")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    names = [args.standard, args.edited]
    if args.reps < 2 or args.reps % 2 or len(set(names)) != 2 or args.tokens < 16:
        p.error("use distinct IDs, an even number of repetitions >= 2 and >= 16 tokens")
    reference = {}
    with open(args.out, "x") as f:
        for n in (1, 7, 10):
            for rep in range(args.reps):
                modes = ["standard", "edited", "mixed"]
                for mode in modes if rep % 2 == 0 else reversed(modes):
                    r = wave(args.base, names, n, mode, rep, args.tokens, reference)
                    print(json.dumps(r), file=f, flush=True)
                    print(n, mode, rep, round(r["wall_tps"], 2), "wall tok/s; mismatches:", r["mismatch"], flush=True)
                    if r["mismatch"]:
                        raise RuntimeError("token digest changed")
            if not any(reference[i, False] != reference[i, True] for i in range(n)):
                raise RuntimeError("variant outputs indistinguishable")


if __name__ == "__main__":
    main()

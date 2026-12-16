"""Reproduce the 1214 agent tail lengths behind a short, shared prefix."""
import argparse
import json
import random
import re
from pathlib import Path

from bench_concurrent import stream


def read_logits(path):
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.startswith('{"prompt_logits":')]
    pairs = [(r["rows"], r["sha256"]) for r in rows if r["rows"] >= 8192]
    if len(pairs) < 3 or len(pairs) % 2 != 1 or any(not re.fullmatch("[a-f0-9]{64}", s) for _, s in pairs):
        raise RuntimeError(f"missing or invalid prompt logit records in {path}")
    if pairs[1::2] != pairs[2::2]:
        raise RuntimeError(f"cold/warm logit mismatch in {path}")
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:18080")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--tails", type=int, nargs="+", default=[
        699, 1476, 1984, 819, 716, 983, 1084, 1200, 1371, 1595, 1758, 1865, 2252,
        639, 640, 641, 768, 1024, 1152, 1280, 1664, 1792, 2048, 2049, 2175, 2176])
    p.add_argument("--coarse", action="store_true")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("CONTROL", "CANDIDATE"))
    args = p.parse_args()
    if args.compare:
        old, new = map(read_logits, args.compare)
        if len(old) != 1 + 2 * len(args.tails) or old != new:
            raise RuntimeError("incomplete sweep or mismatched prompt logits")
        print(f"Matched {len(old)} prompt logit hashes including the shared prefix")
        return
    if args.blocks < 4:
        p.error("--blocks must be at least 4")
    rng = random.Random(2175)

    def words(n):
        return " " + " ".join(rng.choices("east west green road lake sky river red".split(), k=n))

    def request(prompt, expected):
        r = stream(args.base, "dsv41", dict(kind="chat", prompt=prompt, name="boundary", thinking=True),
                   1, 0.7, 1214)
        if r.get("error") or not r["token_sha"] or r["tokens"] != 1 or r["cached_tokens"] != expected:
            raise RuntimeError((r.get("error"), r.get("cached_tokens"), expected))
        print(json.dumps({k: r[k] for k in ("prompt_tokens", "cached_tokens", "token_sha")}), flush=True)
        return r["prompt_tokens"]

    prefix = words(args.blocks * 2048 + 160)
    base = args.blocks * 2048
    extra = request(prefix, 0) - base
    for tail in args.tails:
        if tail <= extra:
            p.error("each tail must exceed the shared prefix overhead")
        prompt = prefix + words(tail - extra)
        if request(prompt, base) != base + tail:
            raise RuntimeError("unexpected tokenization")
        # Full disk blocks may leave exactly 128 replay tokens. Fine
        # checkpoints must leave at least 129 for the prompt kernels.
        full = (tail - 128) // 2048 * 2048
        fine = (tail - 129) // 512 * 512
        request(prompt, base + (full if args.coarse else max(full, fine)))


if __name__ == "__main__":
    main()

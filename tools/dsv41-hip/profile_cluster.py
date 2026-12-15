"""Single-client DeepSeek context sweep. No prompt or completion text is logged."""
import argparse
import json
import random
import re
import secrets
import subprocess
import time
import urllib.request
from pathlib import Path

WORDS = "north south east west green blue white red upper lower main road hill river field tree path car boat house street book stone".split()
TASK = "\nIgnore the list. Write a complete Python implementation of an LRU cache with type hints, docstrings, and extensive unit tests."


def counters(links):
    data = {}
    for link in links:
        base = Path("/sys/class/net") / link
        fields = ("rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped", "rx_errors", "tx_errors")
        data[link] = {k: int((base / "statistics" / k).read_text()) for k in fields}
    if links:
        tcp = subprocess.check_output(["ss", "-Htin", "sport >= :29620 and sport <= :29645"], text=True)
        data["tcp"] = {key: sum(map(int, re.findall(r"\b" + key + r":(\d+)", tcp)))
                       for key in ("bytes_sent", "bytes_retrans", "bytes_received")}
    return data


def request(args, prompt, draft, limit):
    body = dict(model=args.model, messages=[dict(role="user", content=prompt)],
                max_tokens=limit, temperature=0, draft=draft,
                chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    before = counters(args.links)
    start = time.time()
    tick = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as response:
        result = json.load(response)
    elapsed = time.monotonic() - tick
    after = counters(args.links)
    network = {k: {f: v - before[k][f] for f, v in row.items()} for k, row in after.items()}
    return dict(start=start, elapsed=elapsed, network=network,
                finish=result["choices"][0]["finish_reason"],
                **{k: result.get(k) for k in ("timings", "tensorfold", "usage", "speculative")})


def suffix_sweep(args, log, size, overhead):
    # Keep one full cache block boundary, then diverge immediately afterwards.
    # The first warmup crosses the replay window so the prefix can be kept.
    rng = random.Random(args.seed + size)
    prefix = " " + " ".join(rng.choices(WORDS, k=size))
    for i, length in enumerate([512, *args.suffixes]):
        if length <= overhead + 1 or i >= len(WORDS):
            raise ValueError("Invalid suffix length or too many variants")
        tail = [WORDS[i]] + rng.choices(WORDS, k=length - overhead - 1)
        row = request(args, prefix + " " + " ".join(tail) + TASK, True, args.tokens)
        row.update(size=size, mode="warmup" if not i else "suffix", suffix=length, seed=args.seed)
        print(json.dumps(row), file=log, flush=True)
        t = row["timings"]
        print(size, length, t["cache_n"], round(t["prompt_ms"], 2), row["tensorfold"]["token_sha"], flush=True)
        if row["usage"]["prompt_tokens"] != size + length or t["cache_n"] != (size if i else 0):
            raise RuntimeError("Unexpected tokenization or cache boundary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--links", nargs="*", default=[])
    parser.add_argument("--sizes", nargs="+", type=int, default=[8192, 32768, 131072, 409600])
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--suffixes", nargs="+", type=int,
                        help="Measure incremental prefill after each aligned prefix instead of replay triples")
    parser.add_argument("--seed", type=int, default=secrets.randbits(32))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x") as log:
        for size in args.sizes:
            rng = random.Random(args.seed + size)
            words = rng.choices(WORDS, k=size + 1024)
            # Calibrate chat template overhead on an unrelated short prefix.
            probe = request(args, " west" * 64 + TASK, True, 1)
            overhead = probe["usage"]["prompt_tokens"] - 64
            if args.suffixes:
                if size % 2048:
                    raise ValueError("Suffix sweep requires aligned prefix lengths")
                suffix_sweep(args, log, size, overhead)
                continue
            n = size - overhead
            if n < 128:
                raise ValueError("Context too small")
            for mode, count, draft in (("cold", n, True), ("append", n + 1024, True),
                                       ("replay", n + 1024, False)):
                print(size, mode, "starting", flush=True)
                row = request(args, " " + " ".join(words[:count]) + TASK, draft, args.tokens)
                row.update(size=size, mode=mode, seed=args.seed, draft=draft)
                print(json.dumps(row), file=log, flush=True)
                t = row["timings"]
                print(row["usage"]["prompt_tokens"], t, flush=True)
                if row["usage"]["prompt_tokens"] != size + count - n:
                    raise RuntimeError("Unexpected tokenization; check the test vocabulary")
                if mode == "cold" and t["cache_n"]:
                    raise RuntimeError("Cold prefix reused; retry with a fresh seed")
                if row["tensorfold"]["drafts"] != draft:
                    raise RuntimeError("Server ignored draft setting")


if __name__ == "__main__":
    main()

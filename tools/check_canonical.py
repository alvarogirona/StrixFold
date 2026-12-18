"""Replay deterministic continuations and compare token IDs and prompt-logit hashes.

Run against fresh, isolated servers with TF_DS_LOGITS_SHA=1. Use --warm only
with TF_DS_CANONICAL_PREFILL=1. The log comparison ignores shorter warmups.
"""
import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path


def post(base, route, **fields):
    req = urllib.request.Request(base + route, data=json.dumps(fields).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def run(args, model, boundary, seed):
    rng = random.Random(seed)
    words = " ".join(rng.choices("east west green road lake sky river red".split(), k=boundary))
    prefix = post(args.base, "/tokenize", prompt=words)["tokens"]
    task = post(args.base, "/tokenize", prompt="\nIgnore the list. Write a long essay about networking.\n",
                add_special_tokens=False)["tokens"]
    prompt = prefix[:boundary - 32 - len(task)] + task
    expected_source = boundary - (512 if boundary > 8192 else 2048)
    results = []
    for turn, limit in enumerate((192, 48)):
        data = post(args.base, "/v1/completions", model=model, prompt=prompt, max_tokens=limit,
                    ignore_eos=True, temperature=0.7, top_k=20, top_p=0.95, seed=seed,
                    return_token_ids=True)
        timing = data["tensorfold"]
        ids = timing["token_ids"]
        usage = data["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        expected = 0 if turn == 0 else (boundary if args.warm else expected_source)
        if (usage["prompt_tokens"], len(ids), cached) != (len(prompt), limit, expected):
            raise RuntimeError((turn, len(prompt), usage, len(ids), expected))
        results.append(dict(model=model, turn=turn, rows=len(prompt), cached=cached,
                            sha=timing["token_sha"], ttft=timing["time_to_first_token"],
                            prefill=timing["prefill_seconds"]))
        print(json.dumps(results[-1]), flush=True)
        if turn == 0:
            prompt = prompt + ids + task
            time.sleep(args.idle)
    return results


def logits(path, rows):
    records = []
    for line in path.read_text().splitlines():
        if '{"prompt_logits":' in line:
            record = json.loads(line[line.index('{"prompt_logits":'):])
            if record["rows"] in rows:
                records.append((record["rows"], record["sha256"]))
    if [n for n, _ in records] != rows or not all(re.fullmatch("[a-f0-9]{64}", s) for _, s in records):
        raise RuntimeError(f"missing or invalid prompt logits in {path}")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:18080")
    p.add_argument("--model", default="dsv41")
    p.add_argument("--edited", help="also check a second variant")
    p.add_argument("--warm", action="store_true")
    p.add_argument("--idle", type=float, default=4.0)
    p.add_argument("--out", type=Path)
    p.add_argument("--compare", type=Path, nargs=4, metavar=("COLD", "COLD_LOG", "WARM", "WARM_LOG"))
    args = p.parse_args()
    if args.compare:
        a, log_a, b, log_b = args.compare
        cold, warm = (json.loads(f.read_text()) for f in (a, b))
        rows = [r["rows"] for r in cold]
        if not rows or len(rows) % 2 or logits(log_a, rows) != logits(log_b, rows):
            raise RuntimeError("prompt logits differ")
        for x, y in zip(cold, warm, strict=True):
            if not x["sha"] or any(x[k] != y[k] for k in ("model", "turn", "rows", "sha")):
                raise RuntimeError("token digest mismatch")
            if x["turn"] and y["cached"] <= x["cached"]:
                raise RuntimeError("no extra cache reuse")
        print(f"Matched {len(rows)} full prompt-logit and generated-token hashes")
        return
    if not args.out:
        p.error("specify --out or --compare")
    results = []
    for model in filter(None, (args.model, args.edited)):
        for boundary in (4096, 10240):
            results.extend(run(args, model, boundary, boundary + 1214))
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

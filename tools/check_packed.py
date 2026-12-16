"""Compare serial and burst prompt logits, output hashes and cache offsets on an isolated head."""
import concurrent.futures
import json
import random
import subprocess
import threading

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


def check(prompts, warm):
    before, initial = traces()
    serial = [run(i, p) for i, p in enumerate(prompts)]
    gate = threading.Barrier(len(prompts), timeout=30)
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        jobs = [pool.submit(run, i, p, gate) for i, p in enumerate(prompts)]
        burst = [j.result() for j in jobs]
    after, count = traces()
    rows = after[len(before):]
    n = len(prompts)
    if len(rows) != 2 * n or count <= initial:
        raise RuntimeError(("missing logits or no pairs", len(rows), count - initial))
    for group in (rows[:n], rows[n:]):
        if sorted(r["rows"] for r in group) != sorted(r[0] for r in serial):
            raise RuntimeError("prompt length mismatch")
    if sorted(r["sha256"] for r in rows[:n]) != sorted(r["sha256"] for r in rows[n:]):
        raise RuntimeError(("prompt logits changed", rows))
    if burst != serial or not all(bool(r[1]) == warm for r in burst):
        raise RuntimeError(("token or cache mismatch", serial, burst))
    print(json.dumps(dict(warm=warm, pairs=count - initial, results=burst)), flush=True)


def words(seed, n):
    return " ".join(random.Random(seed).choices("east west green road lake sky river red".split(), k=n))


if __name__ == "__main__":
    for lengths in [(34, 35, 40, 55, 66, 94, 98, 99, 101, 190),
                    (120, 139, 154, 168, 206, 225, 270, 308, 399, 467)]:
        check([words(i, n) for i, n in enumerate(lengths)], False)
    histories = [words(300 + i, 8192 + 512 * (i % 3) + 145) for i in range(8)]
    for i, history in enumerate(histories):
        run(i, history, tokens=1)
    check([h + " " + words(500 + i, 40 + i * 27) for i, h in enumerate(histories)], True)

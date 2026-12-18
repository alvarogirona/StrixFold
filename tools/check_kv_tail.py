"""Check cold/warm equivalence and retrieval inside each partial DSV41 block."""
import argparse
import json
import random
import urllib.request

from bench_concurrent import stream


def retrieve(base, prompt):
    body = dict(model="dsv41", messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=192, chat_template_kwargs={"enable_thinking": True})
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.load(response)
    return (result["choices"][0]["message"]["content"].strip(),
            result["usage"]["prompt_tokens_details"]["cached_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18080")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--coarse", action="store_true")
    args = parser.parse_args()
    if args.blocks < 4:
        parser.error("use at least four 2048-token blocks")
    failures = 0
    for offset in (512, 1024, 1536):
        rng = random.Random(1214 + offset + args.blocks)

        def words(n):
            return " " + " ".join(rng.choices("east west green road lake sky river red".split(), k=n))

        block = args.blocks * 2048
        code = str(rng.randrange(100000, 999999))
        prefix = words(block + offset - 160) + "\nThe reference number is " + code + ".\n" + words(360)
        item = dict(kind="chat", prompt=prefix + "\nIgnore the list. Write a Python function to sort a list.",
                    name=str(offset), thinking=True)
        runs = [stream(args.base, "dsv41", item, 96, 0.7, 1214) for _ in range(2)]
        for r in runs:
            if r.get("error") or not r["token_sha"] or r["tokens"] != 96:
                raise RuntimeError((r.get("error"), r["tokens"]))
        answer, cached = retrieve(args.base, prefix + "\nReturn only the six-digit reference number.")
        expected = block if args.coarse else block + offset
        row = dict(offset=offset, prompts=[r["prompt_tokens"] for r in runs],
                   cached=[r["cached_tokens"] for r in runs] + [cached],
                   hashes=[r["token_sha"] for r in runs], retrieved=answer == code)
        print(json.dumps(row), flush=True)
        if (row["cached"] != [0, expected, expected] or not row["retrieved"]
                or row["hashes"][0] != row["hashes"][1]):
            failures += 1
    if failures:
        raise SystemExit(f"{failures} tail checks failed")


if __name__ == "__main__":
    main()

"""Print a Markdown summary, rejecting incomplete or contaminated sweeps."""
import json
import sys
from pathlib import Path


def summarize(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if not rows or len(rows) % 3:
        raise ValueError(f"{path}: incomplete sweep")
    print(f"\n### {Path(path).stem}\n")
    print("| Prompt | Mode | Cached | Prefill t/s | Decode t/s | TTFT s | Accepted % | Sent GB | Retrans MB | RX errors |")
    print("|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for start in range(0, len(rows), 3):
        triple = rows[start:start + 3]
        cold, append, replay = triple
        size = cold["size"]
        if [r["mode"] for r in triple] != ["cold", "append", "replay"]:
            raise ValueError("Unexpected mode order")
        if cold["timings"]["cache_n"] or not all(r["timings"]["cache_n"] for r in triple[1:]):
            raise ValueError(f"Unexpected cache result at {size}")
        if append["tensorfold"]["token_sha"] != replay["tensorfold"]["token_sha"]:
            raise ValueError(f"Different greedy outputs with drafts disabled at {size}")
        for r in triple:
            t, net = r["timings"], r["network"]
            prompt = r["usage"]["prompt_tokens"]
            if prompt != size + (0 if r is cold else 1024) or prompt != t["cache_n"] + t["prompt_n"]:
                raise ValueError(f"Unexpected prompt length at {size}")
            tcp = net.get("tcp")
            traffic = "n/a | n/a | n/a"
            if tcp:
                errors = sum(link.get("rx_errors", 0) for link in net.values())
                traffic = f"{tcp['bytes_sent']/1e9:.2f} | {tcp['bytes_retrans']/1e6:.2f} | {errors}"
            print(f"| {prompt} | {r['mode']} | {t['cache_n']} | {t['prompt_per_second']:.1f} | "
                  f"{t['predicted_per_second']:.1f} | {r['tensorfold']['time_to_first_token']:.2f} | "
                  f"{100*r['speculative']['acceptance_rate']:.1f} | {traffic} |")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("Usage: profile_report.py RUN.jsonl [RUN.jsonl ...]")
    for filename in sys.argv[1:]:
        summarize(filename)

"""Compare profile_cluster.py --suffixes JSONL files in request order."""
import argparse
import json
from pathlib import Path


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or rows[0]["mode"] != "warmup":
        raise ValueError(f"{path}: expected suffix sweep")
    for row in rows:
        mode = row["mode"]
        if mode not in ("warmup", "suffix"):
            raise ValueError(f"{path}: unexpected {mode}")
        cached = 0 if mode == "warmup" else row["size"]
        total = row["size"] + row["suffix"]
        t = row["timings"]
        if t["cache_n"] != cached or t["prompt_n"] != total - cached or t["prompt_ms"] <= 0:
            raise ValueError(f"{path}: unexpected prompt or cache count")
    return rows


def compare(baseline, candidate):
    old, new = read(baseline), read(candidate)
    print(f"\n{baseline.stem} vs {candidate.stem}")
    print("prefix   fresh     base ms    new ms   reduction   tokens  logits")
    changed = logits_changed = 0
    base_ms = new_ms = 0
    for a, b in zip(old, new, strict=True):
        if any(a[k] != b[k] for k in ("seed", "size", "mode", "suffix")):
            raise ValueError("Unmatched prompts")
        same = a["tensorfold"]["token_sha"] == b["tensorfold"]["token_sha"]
        changed += not same
        if ("logits_sha256" in a) != ("logits_sha256" in b):
            raise ValueError("Missing logits digest on one side")
        logits = "-"
        if "logits_sha256" in a:
            logits = "same" if a["logits_sha256"] == b["logits_sha256"] else "DIFF"
            logits_changed += logits == "DIFF"
        t, u = a["timings"], b["timings"]
        x, y = t["prompt_ms"], u["prompt_ms"]
        if a["mode"] == "suffix":
            base_ms += x
            new_ms += y
        print(f"{t['cache_n']:6} {t['prompt_n']:7} {x:11.2f} {y:9.2f} {1-y/x:10.1%}   "
              f"{'same' if same else 'DIFF':6}  {logits}")
    if not base_ms:
        raise ValueError("No cached requests")
    print(f"Total cached prefill: {base_ms:.1f} -> {new_ms:.1f} ms ({1-new_ms/base_ms:.1%} reduction)")
    if changed or logits_changed:
        raise ValueError(f"{changed} different output hashes, {logits_changed} different logits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.candidates:
        compare(args.baseline, path)

"""Verify and compare the four isolated 1214 configurations in a benchmark directory."""
import argparse
import json
import statistics
from pathlib import Path

LEVELS = (1, 2, 4, 7, 10)
MODES = ("basefix", "fair", "pack", "both")


def load(path, key):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{path}: duplicate measurements")
    return indexed


def compare(directory):
    waves, turns = {}, {}
    for mode in MODES:
        waves[mode] = load(directory / f"dash-{mode}.jsonl", lambda r: (r["concurrency"], r["rep"]))
        turns[mode] = load(directory / f"turns-{mode}.jsonl", lambda r: r["n"])
        if set(turns[mode]) != set(LEVELS) or set(waves[mode]) != {(n, i) for n in LEVELS for i in range(2)}:
            raise ValueError(f"{mode}: expected two waves and one cached burst per level")
        for (n, rep), row in waves[mode].items():
            ref = waves[MODES[0]][n, rep]
            if (row["config"] != ref["config"] or row["rev"] != ref["rev"] or row["error"] or
                    row["streamsOk"] != n or len(row["streams"]) != n or row["streamsFailed"] or
                    row["totalDecodeTokens"] != n * (row["config"]["maxTokens"] - 1) or
                    any(s["completionTokens"] != row["config"]["maxTokens"] for s in row["streams"])):
                raise ValueError(f"{mode} C{n} rep {rep}: incomplete or incomparable wave")
        for n, row in turns[mode].items():
            ref = turns[MODES[0]][n]
            if (len(row["hashes"]) != n or not all(row["hashes"]) or len(row["cached"]) != n or
                    not all(row["cached"]) or row["overlap_s"] <= 0 or
                    any(row[k] != ref[k] for k in ("hashes", "tokens", "prompts", "cached", "mode", "rep"))):
                raise ValueError(f"{mode} C{n}: different tokens, cache or workload")

    def mean(mode, n, field):
        return statistics.mean(waves[mode][n, rep][field] for rep in range(2))

    for title, cell in [
        ("SparkDash: aggregate tok/s / mean first token ms",
         lambda m, n: f"{mean(m, n, 'aggregateDecodeTps'):.1f} / {mean(m, n, 'meanTtftMs'):.0f}"),
        ("Cached: wall tok/s / last first token s / max gap s",
         lambda m, n: f"{turns[m][n]['wall_tps']:.1f} / {turns[m][n]['last_ttft']:.2f} / "
                      f"{turns[m][n]['max_gap_ms'] / 1000:.2f}"),
    ]:
        print(f"\n{title}\n\n| Agents | Control | Fair | Pack | Both |\n|---:|---:|---:|---:|---:|")
        for n in LEVELS:
            print(f"| {n} | " + " | ".join(cell(m, n) for m in MODES) + " |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)

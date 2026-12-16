"""Compare matched production, synchronous wide and overlapped wide bursts."""
import argparse
import statistics
from pathlib import Path

from report_sparkdash import load


def compare(directory, repeat=False):
    modes = ("prod", "wide", "overlap")
    if repeat:
        modes += ("prod-repeat", "overlap-repeat")
    runs = {m: load(directory / f"overlap-1214-{m}.jsonl",
                    lambda r: (r["case"], r["n"], r["rep"])) for m in modes}
    reps = {key[2] for key in runs["prod"]}
    cases = [(case, n) for case in ("cold", "cached") for n in (7, 10)]
    expected = {(case, n, rep) for case, n in cases for rep in reps}
    for mode, rows in runs.items():
        if not reps or set(rows) != expected:
            raise ValueError(f"{mode}: incomplete burst matrix")
        for key, row in rows.items():
            case, n, _ = key
            ref = runs["prod"][key]
            if (len(row["rows"]) != n or len(row["hashes"]) != n or not all(row["hashes"]) or
                    not row["logits"] or row["overlap_s"] <= 0 or
                    not 0 <= row["pairs"] <= n // 2 or (row["pairs"] == 0) != mode.startswith("prod") or
                    any(not 512 <= size <= 1024 or cached != (8192 if case == "cached" else 0)
                        for size, cached in row["rows"]) or
                    any(row[k] != ref[k] for k in ("tokens", "rows", "logits", "hashes"))):
                raise ValueError(f"{mode} {key}: unmatched workload, unverified outputs or missing overlap")

    def mean(mode, case, n, field):
        return statistics.mean(runs[mode][case, n, rep][field] for rep in reps)

    print("Production / wide / overlap; percent change of overlap from each baseline (first run)")
    for field in ("mean_ttft_s", "last_ttft_s", "wall_tps", "max_gap_s", "overlap_s", "pairs"):
        print(field)
        for case, n in cases:
            prod, wide, overlap = [mean(m, case, n, field) for m in modes[:3]]
            delta = (f" {overlap / prod - 1:+.1%} / {overlap / wide - 1:+.1%}"
                     if prod and wide else "")
            print(f"{case:6} {n:2}: {prod:.2f} / {wide:.2f} / {overlap:.2f}{delta}")
    if repeat:
        print("Production / overlap; two-run means and change from production")
        for field in ("mean_ttft_s", "last_ttft_s", "wall_tps", "max_gap_s", "overlap_s"):
            print(field)
            for case, n in cases:
                prod, overlap = [statistics.mean(mean(m + suffix, case, n, field)
                                                 for suffix in ("", "-repeat"))
                                 for m in ("prod", "overlap")]
                print(f"{case:6} {n:2}: {prod:.2f} / {overlap:.2f} {overlap / prod - 1:+.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--repeat", action="store_true", help="also check reverse-order production and overlap runs")
    args = parser.parse_args()
    compare(args.directory, args.repeat)

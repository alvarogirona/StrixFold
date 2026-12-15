"""Check exact token parity and median CPU encoding time on long prompts."""
import argparse
import json
from pathlib import Path
import random
import runpy
import statistics
import string
import subprocess
import tempfile

from profile_cluster import TASK, WORDS


def run(checker, tokenizer, cases, output):
    subprocess.run([checker, tokenizer, cases, output], check=True)
    return json.loads(output.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--stress", action="store_true", help="Include mixed scripts and low-reuse text")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    src = Path(__file__).resolve().parents[2] / "zig/src/families/dsv41"
    # Use distinct source files as one large message; no user requests.
    code = "\n".join((src / f).read_text() for f in
                     ("lanes.zig", "model.zig", "prompt.zig", "round.zig", "tcp_coll.zig"))
    texts = {str(n): " " + " ".join(random.Random(126157 + n).choices(WORDS, k=n)) + TASK
             for n in (131072, 409600)}
    texts["code"] = code
    if args.stress:
        parity = runpy.run_path(str(Path(__file__).resolve().parents[1] / "zig/tokenizer_parity.py"))
        texts["mixed"] = " ".join(parity["FIXED"]) * 180
        rng = random.Random(126157)
        texts["unique"] = " ".join("".join(rng.choices(string.ascii_lowercase, k=14))
                                   for _ in range(40000))
    with tempfile.TemporaryDirectory() as d:
        cases, out = Path(d) / "in.json", Path(d) / "out.json"
        for label, text in texts.items():
            cases.write_text(json.dumps({"encode": [text.encode().hex()], "decode": []}))
            expected = None
            times = [[], []]
            for i in range(args.rounds):
                for j in (i % 2, 1 - i % 2):
                    result = run((args.base, args.new)[j].resolve(), args.tokenizer, cases, out)
                    ids = result["encode"][0]
                    if expected is None:
                        expected = ids
                    if ids != expected:
                        raise ValueError(f"{label}: different token ids")
                    times[j].append(result["encode_ms"])
            old, new = map(statistics.median, times)
            print(f"{label}: {len(expected)} ids, {old:.1f} -> {new:.1f} ms "
                  f"({1-new/old:.1%} reduction) {times}", flush=True)


if __name__ == "__main__":
    main()

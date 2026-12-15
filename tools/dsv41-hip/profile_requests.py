"""Generate reproducible native lanes input, independent of the tokenizer."""
import argparse
import json
import random

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out")
parser.add_argument("--size", type=int, default=8192)
parser.add_argument("--tokens", type=int, default=64)
args = parser.parse_args()
rng = random.Random(1214)
with open(args.out, "x") as f:
    json.dump({"requests": [dict(name="profile", prompt=rng.choices(range(1000, 30000), k=args.size),
                                 max_tokens=args.tokens)]}, f)

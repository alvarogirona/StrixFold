"""Collect or report local StrixFold counters. No API payloads or labels stored."""
import argparse
import os
from pathlib import Path
import sqlite3
import time
import urllib.request


FIELDS = ("generation_tokens_total", "generation_tokens_running", "prompt_tokens_total",
          "prompt_tokens_cached_total", "request_prefill_seconds_sum", "requests_running",
          "requests_waiting")
DEFAULT = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state")) / "strixfold/throughput.db"


def sample(url):
    values = {}
    with urllib.request.urlopen(url, timeout=3) as response:
        for line in response:
            if line.startswith(b"tensorfold:"):
                name, value = line.decode().split()[:2]
                key = name.removeprefix("tensorfold:")
                if key in FIELDS:
                    values[key] = float(value)
    return tuple(values[k] for k in FIELDS)


def collect(db, url):
    deadline = time.monotonic()
    online = None
    while True:
        try:
            row = sample(url)
        except (OSError, ValueError, KeyError) as err:
            if online is not False:
                print("Metrics unavailable:", err, flush=True)
            online = False
        else:
            now = time.time()
            with db:
                db.execute("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)", (now, *row))
                db.execute("DELETE FROM samples WHERE ts < ?", (now - 30 * 86400,))
            if not online:
                print("Collecting StrixFold counters every 10 seconds", flush=True)
            online = True
        deadline += 10
        if deadline < time.monotonic():
            deadline = time.monotonic() + 10
        time.sleep(max(0, deadline - time.monotonic()))


def rates(rows):
    elapsed = output = fresh = prefill = 0
    for a, b in zip(rows, rows[1:]):
        dt = b[0] - a[0]
        # Completion transfers live tokens to the finished counter. Accumulate
        # signed changes so a transient transfer race cancels on the next poll.
        if not 0 < dt <= 15 or any(b[i] < a[i] for i in (1, 3, 4, 5)):
            continue
        elapsed += dt
        output += b[1] + b[2] - a[1] - a[2]
        fresh += (b[3] - b[4]) - (a[3] - a[4])
        prefill += b[5] - a[5]
    return (elapsed, output / elapsed if elapsed and output >= 0 else None,
            fresh / prefill if prefill and fresh >= 0 else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--url", default="http://127.0.0.1:18080/metrics")
    p.add_argument("--db", type=Path, default=DEFAULT)
    p.add_argument("--minutes", type=int, nargs="+", default=[5, 10, 20])
    args = p.parse_args()
    os.umask(0o077)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db)
    db.execute("""CREATE TABLE IF NOT EXISTS samples (
        ts REAL PRIMARY KEY, finished INTEGER, live INTEGER, prompt INTEGER,
        cached INTEGER, prefill_seconds REAL, running INTEGER, waiting INTEGER)""")
    if args.collect:
        return collect(db, args.url)
    now = time.time()
    last = db.execute("SELECT ts,running,waiting FROM samples ORDER BY ts DESC LIMIT 1").fetchone()
    if last:
        print(f"Last sample {now-last[0]:.0f}s ago: {last[1]} running, {last[2]} waiting")
    for minutes in args.minutes:
        rows = db.execute("SELECT * FROM samples WHERE ts >= ? ORDER BY ts",
                          (now - minutes * 60 - 5,)).fetchall()
        seconds, gen, pp = rates(rows)
        fmt = lambda x: "n/a" if x is None else f"{x:.1f}"
        print(f"{minutes}m: {seconds:.0f}s observed | output {fmt(gen)} tok/s | prefill {fmt(pp)} tok/s")


if __name__ == "__main__":
    main()

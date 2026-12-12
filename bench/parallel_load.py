#!/usr/bin/env python3
"""parallel_load.py — how much aggregate throughput do N sticky bands buy?

Fires N concurrent /v1/chat/completions streams at one limbo server, each
request claiming its own band (1..N) so the scheduler pins it to its own
slot. Reports per-stream tok/s, TTFT, and the aggregate — the scaling curve
that tells us whether 8 slots multiply throughput or just divide it.

Stdlib only. Tokens are counted as streamed delta chunks; treat absolutes as approximate,
the ratios between levels are the signal.

    python3 bench/parallel_load.py --levels 1,2,4,8 --max-tokens 160 [--url http://127.0.0.1:8080]
"""
import argparse
import json
import os
import threading
import time
import urllib.request

LIMBO = os.environ.get("LIMBO_URL", "http://127.0.0.1:8080")

SYSTEM = "You are a throughput probe. Answer exactly as asked, nothing else."
USER = "Count from 1 to 80, one number per line. No other text."


def chat_stream(band, max_tokens, on_piece=None, timeout=600):
    """One streaming chat completion on a sticky band. Returns (ttft_ms, chunks, wall_s)."""
    body = json.dumps({
        "model": "bench", "stream": True, "band": band, "enable_thinking": False,
        "max_tokens": max_tokens, "temperature": 0,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": USER}],
    }).encode()
    req = urllib.request.Request(
        LIMBO + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as up:
        for raw in up:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                piece = ((json.loads(payload).get("choices") or [{}])[0]
                         .get("delta", {})).get("content")
            except json.JSONDecodeError:
                continue
            if piece:
                if ttft is None:
                    ttft = (time.monotonic() - t0) * 1000
                chunks += 1
                if on_piece:
                    on_piece()
    wall = time.monotonic() - t0
    return (ttft, chunks, wall)


def run_level(n, max_tokens, barrier):
    """n workers start simultaneously; returns list of result dicts."""
    results = [None] * n
    errors = []

    def worker(i):
        band = i + 1  # bands 1..8: the proven distinct-slot permutation
        try:
            barrier.wait()
            ttft, chunks, wall = chat_stream(band, max_tokens)
            results[i] = {"band": band, "ttft_ms": round(ttft),
                          "chunks": chunks, "wall_s": round(wall, 2),
                          "tok_s": round(chunks / wall, 1) if wall > 0 else 0}
        except Exception as e:  # keep the level's table intact, note the loss
            errors.append({"band": i + 1, "err": str(e)})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    barrier0 = threading.Barrier(n)
    # rebind: worker uses the shared barrier
    threads = []
    for i in range(n):
        t = threading.Thread(target=lambda i=i: (barrier0.wait(), _w(i, n, max_tokens, barrier0, results, errors)))
        threads.append(t)
    # simpler: inline worker closure
    threads = []
    for i in range(n):
        def w(i=i):
            band = i + 1
            try:
                barrier0.wait()
                ttft, chunks, wall = chat_stream(band, max_tokens)
                results[i] = {"band": band, "ttft_ms": round(ttft),
                              "chunks": chunks, "wall_s": round(wall, 2),
                              "tok_s": round(chunks / wall, 1) if wall > 0 else 0}
            except Exception as e:
                errors.append({"band": band, "err": str(e)})
        threads.append(threading.Thread(target=w))
    t_start = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    level_wall = time.monotonic() - t_start
    return results, errors, level_wall


def _w(*_args):  # unused placeholder kept out of the way
    pass


def main():
    global LIMBO
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=LIMBO, help="the server (default $LIMBO_URL or :8080)")
    ap.add_argument("--out", help="write the rows of every level to this JSON file")
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--cooldown", type=float, default=2.0)
    args = ap.parse_args()
    LIMBO = args.url.rstrip("/")
    levels = [int(x) for x in args.levels.split(",")]

    # warm every band once so no level pays first-touch slot costs
    print("warmup: touching bands 1..%d" % max(levels))
    for band in range(1, max(levels) + 1):
        try:
            chat_stream(band, 4)
        except Exception as e:
            print("  warmup band %d failed: %s" % (band, e))

    rows = []
    for n in levels:
        results, errors, level_wall = run_level(n, args.max_tokens, None)
        ok = [r for r in results if r]
        agg = sum(r["tok_s"] for r in ok)
        ttfts = sorted(r["ttft_ms"] for r in ok)
        row = {
            "concurrency": n,
            "per_stream_tok_s": [r["tok_s"] for r in ok],
            "mean_stream_tok_s": round(sum(r["tok_s"] for r in ok) / len(ok), 1) if ok else 0,
            "aggregate_tok_s": round(agg, 1),
            "ttft_ms_min_mean_max": [ttfts[0], round(sum(ttfts) / len(ttfts)), ttfts[-1]] if ttfts else None,
            "level_wall_s": round(level_wall, 1),
            "errors": errors,
        }
        rows.append(row)
        print(json.dumps(row))
        if n != levels[-1]:
            time.sleep(args.cooldown)

    print("\n== scaling summary ==")
    print("%-4s %-10s %-10s %-14s %s" % ("N", "agg tok/s", "mean str", "TTFT med ms", "speedup vs N=1"))
    base = next((r["aggregate_tok_s"] for r in rows if r["concurrency"] == 1), None)
    for r in rows:
        ttft_med = r["ttft_ms_min_mean_max"][1] if r["ttft_ms_min_mean_max"] else "-"
        sp = ("%.2fx" % (r["aggregate_tok_s"] / base)) if base else "-"
        print("%-4d %-10s %-10s %-14s %s" % (r["concurrency"], r["aggregate_tok_s"],
                                             r["mean_stream_tok_s"], ttft_med, sp))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        print("\nwrote " + args.out)


if __name__ == "__main__":
    main()
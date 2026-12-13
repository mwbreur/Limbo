#!/usr/bin/env python3
"""limbo_pool.py — the 8 slots as a parallel worker pool for harness work.

Takes a manifest of tasks (JSONL: one {"id","system","user","max_tokens"} per
line), runs up to --workers tasks at once, each on its own sticky band of the
limbo server so the scheduler pins every task to its own slot. Results land
in an output JSONL as tasks finish (observable while running), plus a summary
with per-task tok/s and the aggregate — the pool's real throughput.

Bands 1..8 are the proven distinct-slot permutation (the Eightfold Veil
daemons claim the same bands; do not run both at once).

    python3 tools/limbo_pool.py --manifest tasks.jsonl --out results.jsonl
    echo '{"id":"t1","system":"...","user":"...","max_tokens":300}' > tasks.jsonl

Exit code 0 only if every task succeeded.
"""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time
import urllib.request

DEF_HOST = "http://127.0.0.1:8080"


def chat_stream(host, band, system, user, max_tokens, temp, timeout):
    """One streaming completion on a sticky band. Returns (text, ttft_ms, chunks, wall_s)."""
    body = json.dumps({
        "model": "pool", "stream": True, "band": band, "enable_thinking": False,
        "max_tokens": max_tokens, "temperature": temp,
        "messages": ([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": user}],
    }).encode()
    req = urllib.request.Request(
        host + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    t0 = time.monotonic()
    ttft = None
    chunks = 0
    out = []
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
                out.append(piece)
    wall = time.monotonic() - t0
    return "".join(out), (round(ttft) if ttft is not None else None), chunks, wall


def worker(wid, host, q, out_lock, out_fh, args):
    """Pull tasks until empty; each task runs on this worker's own band."""
    band = wid + 1
    while True:
        try:
            task = q.get_nowait()
        except queue.Empty:
            return
        tid = task.get("id", "?")
        rec = {"id": tid, "band": band, "worker": wid, "ok": False}
        try:
            text, ttft, chunks, wall = chat_stream(
                host, band, task.get("system", ""), task.get("user", ""),
                int(task.get("max_tokens", 300)), float(task.get("temp", 0)),
                args.timeout)
            rec.update({"ok": True, "text": text, "ttft_ms": ttft,
                        "chunks": chunks, "wall_s": round(wall, 2),
                        "tok_s": round(chunks / wall, 1) if wall > 0 else 0})
        except Exception as e:
            rec["err"] = "%s: %s" % (type(e).__name__, e)
        with out_lock:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_fh.flush()
        q.task_done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="JSONL of tasks")
    ap.add_argument("--out", required=True, help="JSONL results, written as tasks finish")
    ap.add_argument("--host", default=DEF_HOST)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900, help="per-request socket timeout, s")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be at least 1")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be a finite number greater than 0")
    if os.path.abspath(args.manifest) == os.path.abspath(args.out):
        ap.error("--out must not overwrite --manifest")

    tasks = []
    try:
        with open(args.manifest, encoding="utf-8") as f:
            for ln, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    task = json.loads(line)
                except json.JSONDecodeError as e:
                    sys.exit("manifest line %d: %s" % (ln, e))
                if not isinstance(task, dict):
                    sys.exit("manifest line %d: each task must be a JSON object" % ln)
                for key in ("system", "user"):
                    if key in task and not isinstance(task[key], str):
                        sys.exit("manifest line %d: %s must be a string" % (ln, key))
                raw_max_tokens = task.get("max_tokens", 300)
                raw_temp = task.get("temp", 0)
                if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int):
                    sys.exit("manifest line %d: max_tokens must be an integer" % ln)
                if isinstance(raw_temp, bool) or not isinstance(raw_temp, (int, float)):
                    sys.exit("manifest line %d: temp must be a number" % ln)
                task["max_tokens"] = raw_max_tokens
                task["temp"] = float(raw_temp)
                if task["max_tokens"] < 0 or not math.isfinite(task["temp"]) or task["temp"] < 0:
                    sys.exit("manifest line %d: max_tokens and temp must be non-negative (temp finite)" % ln)
                tasks.append(task)
    except OSError as e:
        sys.exit("cannot read manifest: %s" % e)
    if not tasks:
        sys.exit("manifest is empty")
    workers = min(args.workers, len(tasks), 8)  # bands 1..8 are the ceiling

    q = queue.Queue()
    for t in tasks:
        q.put(t)
    out_lock = threading.Lock()
    t_start = time.monotonic()
    threads = []
    with open(args.out, "w") as out_fh:
        for wid in range(workers):
            th = threading.Thread(target=worker, args=(wid, args.host, q, out_lock, out_fh, args))
            th.start()
            threads.append(th)
        for th in threads:
            th.join()
    wall = time.monotonic() - t_start

    recs = [json.loads(l) for l in open(args.out)]
    ok = [r for r in recs if r["ok"]]
    agg = round(sum(r["tok_s"] for r in ok), 1)
    print(json.dumps({
        "tasks": len(recs), "ok": len(ok), "failed": len(recs) - len(ok),
        "workers": workers, "wall_s": round(wall, 1),
        "aggregate_tok_s": agg,
        "mean_stream_tok_s": round(agg / len(ok), 1) if ok else 0,
        "failed_ids": [r["id"] for r in recs if not r["ok"]],
    }, indent=1))
    sys.exit(0 if len(ok) == len(recs) else 1)


if __name__ == "__main__":
    main()
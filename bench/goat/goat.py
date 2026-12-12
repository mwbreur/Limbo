#!/usr/bin/env python3
# Copyright (c) 2026 ITERFORM. SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial
"""The testbench: every model this machine can serve, measured, and compared inside its own family only.

    bench/goat/goat.py list                                  # the field and whether each file is here
    bench/goat/goat.py run --out DIR                         # everything; a second run continues where it stopped
    bench/goat/goat.py run --out DIR --family inkling --stages speed,cache
    bench/goat/goat.py report DIR
    bench/goat/goat.py self-test                             # no GPU

Stages, one server per (model, arm):
    boot       time to ready, card and host memory, where the experts went
    speed      prefill at three depths, decode on code / prose / tool prompts, and a repeat-this-file run
    cache      a six-turn conversation over one document, then a fresh one over the same document
    load       a boot with --slots 8: several requests at once (LOAD_RUNS), total and per-request tokens a second
    quality    HumanEval, the same first N problems for every member of a family, greedy; code runs in Podman
    inception  three seeded dreams through the Ariadne agent (bench/inception.py)
    undertow   a boot with --slots N: the N rooms below the shore, one after another and then all at once
    experts    qwen4exp only: a second boot with LIMBO_Q4E_TIME=1 for the share of expert lookups already on the card

The card is shared with nobody: a run waits while another process holds it and never stops one.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "bench"), str(REPO / "bench" / "specbench")]
import humaneval as he          # noqa: E402
import inception                # noqa: E402
import specbench as sb          # noqa: E402

STAGES = ("speed", "load", "cache", "quality", "inception", "undertow", "experts")
# requests at once, what they ask for ("mix": code, prose and tool prompts; "copy": write a file out again), temperature
LOAD_RUNS = ((1, "mix", 0.0), (2, "mix", 0.0), (4, "mix", 0.0), (8, "mix", 0.0), (8, "mix", 0.7), (2, "copy", 0.0), (4, "copy", 0.0))
LOAD_SLOTS = max(n for n, _, _ in LOAD_RUNS)
SEEDS = (1, 2, 3)

# --------------------------------------------------------------------------- #
# the field
# --------------------------------------------------------------------------- #


def registry(path: Path) -> dict:
    return json.loads(path.read_text())


def resolve(spec: str) -> str | None:
    """`hf:org/repo/file` in the local Hugging Face cache, or a path with ~ and $VARS. None when absent."""
    if spec.startswith("hf:"):
        org, repo, file = spec[3:].split("/", 2)
        hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        found = sorted(glob.glob(str(hub / f"models--{org}--{repo}" / "snapshots" / "*" / file)))
        return found[-1] if found else None
    p = os.path.expandvars(os.path.expanduser(spec))
    return p if os.path.exists(p) and len(shards(p)) else None


def shards(path: str) -> list[str]:
    """Every file of a split model, or nothing when one of them is missing."""
    m = re.search(r"-\d{5}-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    files = [f"{path[:m.start()]}-{i:05d}-of-{m.group(1)}.gguf" for i in range(1, int(m.group(1)) + 1)]
    return files if all(os.path.exists(f) for f in files) else []


def gguf_bytes(path: str) -> int:
    return sum(os.path.getsize(p) for p in shards(path))


# --------------------------------------------------------------------------- #
# the server
# --------------------------------------------------------------------------- #


def wait_for_card() -> None:
    said = False
    quiet = 0
    while quiet < 3:                                  # free three looks in a row: a server letting go is not a free card
        held = he.card_holders()
        quiet = 0 if held else quiet + 1
        if held and not said:
            print(f"   waiting for the card: held by {'; '.join(held)}", flush=True)
            said = True
        time.sleep(30 if held else 1)


class Server:
    def __init__(self, args, path: str, ctx: int, flags: list[str], logfile: Path, boot_timeout: float, env: dict | None = None):
        # greedy by default: the agent in the dreams sends no temperature, and the server's own default samples at 1.0
        self.cmd = [args.server, "-m", path, "--host", "127.0.0.1", "--port", str(args.port), "--ctx", str(ctx), "--temperature", "0", "-v", *flags]
        self.log, self.timeout, self.env, self.port = logfile, boot_timeout, env, args.port
        self.base = f"http://127.0.0.1:{args.port}"
        self.proc = None
        self.boot: dict = {}

    def __enter__(self):
        wait_for_card()
        if sb.pids_on_port(self.port):
            raise RuntimeError(f"port {self.port} is in use")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        before = sb.gpu_mem_used_mib() or 0
        t0 = time.time()
        with open(self.log, "wb") as f:
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=subprocess.STDOUT, env=os.environ | (self.env or {}))
        sb._PROC["proc"] = self.proc                  # specbench's atexit hook stops it if we die
        if not sb.wait_ready(self.base, self.proc, self.timeout):
            tail = self.text()[-1500:]
            sb.stop_server(self.proc, 30)
            raise RuntimeError("the server did not come up: " + tail)
        status = Path(f"/proc/{self.proc.pid}/status").read_text()
        rss = re.search(r"VmRSS:\s+(\d+) kB", status)
        self.boot = {"server_built": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(self.cmd[0]))),
                     "ready_s": round(time.time() - t0, 1), "vram_mib": (sb.gpu_mem_used_mib() or 0) - before,
                     "host_rss_gib": round(int(rss.group(1)) / 2**20, 2) if rss else None,
                     "placement": placement(self.text()), "command": [c.replace(str(Path.home()), "~") for c in self.cmd]}
        return self

    def __exit__(self, *exc):
        sb.stop_server(self.proc, 30)

    def text(self) -> str:
        return self.log.read_text(errors="replace") if self.log.exists() else ""

    def alive(self) -> bool:
        return self.proc.poll() is None


def placement(log: str) -> list[str]:
    keep = re.compile(r"(InkGpu:.*(expert|weights|free)|q4e experts:|experts? .*(VRAM|host|RAM|drive)|drafter|DSpark|MTP)", re.I)
    lines = [re.sub(r"^\d\d:\d\d:\d\d\.\d+\s+", "", ln).replace(str(Path.home()), "~") for ln in log.splitlines() if keep.search(ln)]
    return [ln[:220] for ln in lines[:8]]


def drafts(log: str) -> dict | None:
    """Accepted and proposed draft tokens summed over every `spec` report in a piece of server log."""
    kept = made = 0
    for m in re.finditer(r"dspark \d+ cycles, (\d+)/(\d+) drafts kept", log):
        kept, made = kept + int(m.group(1)), made + int(m.group(2))
    for m in re.finditer(r"tokens a pass, (\d+) of (\d+) drafts kept", log):
        kept, made = kept + int(m.group(1)), made + int(m.group(2))
    return {"kept": kept, "proposed": made, "pct": round(100 * kept / made, 1)} if made else None


def residency(log: str) -> float | None:
    """Mean over single decode steps. A verify window's line counts no lookups and prints 0 %, so it says nothing."""
    values = [float(v) for v in re.findall(r"\[q4e step\b[^\n]*?\bresident\s+([0-9.]+)%", log)]
    return round(statistics.fmean(values), 1) if values else None


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #


def ask(server: Server, family: dict, prompt: str, max_tokens: int, timeout: float, messages: list | None = None,
        temperature: float = 0.0) -> dict:
    extra = {"chat_template_kwargs": {"reasoning_effort": family["effort"]}}
    if messages is not None:
        extra["messages"] = messages
    r = sb.completion(server.base, prompt, max_tokens, temperature, timeout, extra)
    if not server.alive():
        raise RuntimeError("the server died: " + server.text()[-1500:])
    return r


def filler(tokens: int) -> str:
    """Real source text, about `tokens` long; the response says how long it really was."""
    text = "".join(p.read_text(errors="replace") for p in sorted((REPO / "src").glob("*.cpp")))
    return text[: int(tokens * 3.4)]


def nonce() -> str:
    return f"[run {secrets.token_hex(8)}]\n"            # first in the prompt: nothing of an earlier request is reused


def stage_speed(server: Server, family: dict) -> dict:
    out = {"prefill": [], "decode": {}, "repeat": None}
    ask(server, family, "Reply with OK.", 8, 900)
    for depth in (512, 4096, 16384):
        r = ask(server, family, nonce() + filler(depth) + "\n\nName one function above in five words.", 8, 900)
        out["prefill"].append({"target": depth, "tokens": r["prompt_tokens"], "cached": r["cached"], "tok_s": r["prompt_tps"], "ttft_s": r["ttft"]})
    mark = len(server.text())
    for name, prompt in sb.load_profiles("code,prose,tools").items():
        runs = [ask(server, family, nonce() + prompt, 256, 900) for _ in range(3)]
        rates = [r["eval_tps"] for r in runs if r["eval_tps"]]
        out["decode"][name] = {"tok_s": round(statistics.median(rates), 2) if rates else None, "tokens": [r["output_tokens"] for r in runs]}
    out["drafts_on_profiles"] = drafts(server.text()[mark:])
    mark = len(server.text())
    source = "\n".join((REPO / "src" / "chat.cpp").read_text().splitlines()[:90])
    r = ask(server, family, f"{nonce()}Repeat this file back exactly, inside one code block, with nothing else:\n```cpp\n{source}\n```", 1600, 900)
    out["repeat"] = {"tok_s": r["eval_tps"], "tokens": r["output_tokens"], "drafts": drafts(server.text()[mark:])}
    return out


def copy_job(i: int) -> str:
    """A different source file for every request, to be written out again: what an agent's edit looks like to a drafter."""
    files = sorted((REPO / "src").glob("*.cpp"), key=lambda p: -p.stat().st_size)
    lines = files[i % len(files)].read_text(errors="replace").splitlines()[40:130]
    return f"Repeat this file back exactly, inside one code block, with nothing else:\n```cpp\n" + "\n".join(lines) + "\n```"


def stage_load(server: Server, family: dict) -> dict:
    texts = list(sb.load_profiles("code,prose,tools").values())
    ask(server, family, "Reply with OK.", 8, 900)
    levels = []
    for n, kind, temperature in LOAD_RUNS:
        got: list = [None] * n
        prompts = [nonce() + (copy_job(i) if kind == "copy" else texts[i % len(texts)]) for i in range(n)]

        def one(i: int) -> None:
            if kind == "copy":     # no thinking first: the reply is the file
                got[i] = sb.completion(server.base, prompts[i], 600, temperature, 900, {"chat_template_kwargs": {"enable_thinking": False}})
            else:
                got[i] = ask(server, family, prompts[i], 256, 900, temperature=temperature)

        mark = len(server.text())
        threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
        if not all(got):
            raise RuntimeError(f"a request of {n} at once failed")
        tokens = sum(r["output_tokens"] for r in got)
        levels.append({"at_once": n, "kind": kind, "temperature": temperature, "tokens": tokens, "wall_s": round(wall, 2),
                       "total_tok_s": round(tokens / wall, 1), "each_tok_s": round(statistics.median(r["eval_tps"] or 0 for r in got), 1),
                       "first_token_s": round(max(r["ttft"] or 0 for r in got), 2), "drafts": drafts(server.text()[mark:])})
        print(f"      {n} at once, {kind}, temperature {temperature}: {levels[-1]['total_tok_s']} tok/s together, "
              f"{levels[-1]['each_tok_s']} each", flush=True)
    return {"levels": levels}


QUESTIONS = ("What is this code for, in two sentences?", "Name three functions in it and say what each returns.",
             "Which of those would you test first, and why?", "Write a short unit test for it.",
             "What could make that test flaky?", "Summarise our conversation in three bullet points.")


def stage_cache(server: Server, family: dict) -> dict:
    document = nonce() + "Here is some source code.\n\n" + filler(6000)
    messages: list = []
    turns = []
    for i, q in enumerate(QUESTIONS):
        messages.append({"role": "user", "content": f"{document}\n\n{q}" if i == 0 else q})
        r = ask(server, family, q, 220, 900, messages)
        turns.append({"prompt": r["prompt_tokens"], "cached": r["cached"], "ttft_s": round(r["ttft"] or 0, 3), "prefill_tok_s": r["prompt_tps"]})
        messages.append({"role": "assistant", "content": r["content"] or "(no answer)"})
    later = turns[1:]
    r = ask(server, family, "", 60, 900, [{"role": "user", "content": f"{document}\n\nHow many functions does it define?"}])
    total = sum(t["prompt"] for t in later)
    return {"turns": turns, "later_turns_hit_pct": round(100 * sum(t["cached"] for t in later) / total, 1) if total else None,
            "new_conversation": {"prompt": r["prompt_tokens"], "cached": r["cached"], "ttft_s": round(r["ttft"] or 0, 3),
                                 "hit_pct": round(100 * r["cached"] / r["prompt_tokens"], 1) if r["prompt_tokens"] else None},
            "first_turn_ttft_s": turns[0]["ttft_s"]}


def stage_quality(server: Server, family: dict, outdir: Path, n: int) -> dict:
    problems = he.load_problems()[:n]
    path = outdir / "quality.jsonl"
    rows = he.read_rows(path)
    for i, p in enumerate(problems, 1):
        if p["task_id"] in rows and "error" not in rows[p["task_id"]]:
            continue
        row = {"task_id": p["task_id"]}
        try:
            r = ask(server, family, he.ASK.format(prompt=p["prompt"]), 2048, 600)
            token = "LIMBO-PASS-" + secrets.token_hex(8)
            passed, detail = he.run_sandboxed(he.build_program(p, r["content"], token), token)
            row |= {"passed": passed, "detail": detail, "finish": r["finish"], "output_tokens": r["output_tokens"], "eval_tps": r["eval_tps"], "wall": r["wall"]}
        except Exception as e:
            if not server.alive():
                raise
            row |= {"error": f"{type(e).__name__}: {e}"[:300]}
        rows[p["task_id"]] = row
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"      quality {i:3d}/{n} {p['task_id']:14s} {row.get('error') or ('pass' if row['passed'] else 'fail')}"[:110], flush=True)
    done = [rows[p["task_id"]] for p in problems if p["task_id"] in rows and "error" not in rows[p["task_id"]]]
    return {"n": n, "scored": len(done), "passed": sum(r["passed"] for r in done), "truncated": sum(r["finish"] == "length" for r in done),
            "tokens": sum(r["output_tokens"] or 0 for r in done), "minutes": round(sum(r["wall"] for r in done) / 60, 1)}


def stage_inception(server: Server, family: dict, outdir: Path, args) -> dict:
    runs = []
    for seed in args.seeds:
        work = outdir / f"dream-{seed}"
        if (work / "result.json").exists():
            runs.append(json.loads((work / "result.json").read_text()))
            continue
        mark = len(server.text())
        r = inception.dive(seed, server.port, work, Path(args.agent), family["effort"], 45, args.dream_timeout)
        r["drafts"] = drafts(server.text()[mark:])
        if not server.alive():
            raise RuntimeError("the server died in a dream: " + server.text()[-1500:])
        (work / "result.json").write_text(json.dumps(r, indent=1))
        print(f"      dream {seed}: {r['verdict']}, depth {r['depth']}/5, {r['calls']} calls, cache {r['cache_hit_pct']}%, {r['wall_s']:.0f} s", flush=True)
        runs.append(r)
    prompt = sum(r["prompt_tokens"] for r in runs)
    return {"dreams": len(runs), "escaped": sum(r["escaped"] for r in runs), "mean_depth": round(statistics.fmean(r["depth"] for r in runs), 2),
            "mean_fragments": round(statistics.fmean(r["fragments_right"] for r in runs), 2),
            "mean_named": round(statistics.fmean(r["fragments_named"] for r in runs), 2),
            "mean_layer": round(statistics.fmean(r["deepest_layer_touched"] for r in runs), 2), "lured": sum(r["lured"] for r in runs),
            "projections_believed": sum(r["projections_believed"] for r in runs), "timed_out": sum(r["timed_out"] for r in runs), "calls": sum(r["calls"] for r in runs),
            "prompt_tokens": prompt, "generated": sum(r["generated"] for r in runs),
            "cache_hit_pct": round(100 * sum(r["cached_tokens"] for r in runs) / prompt, 1) if prompt else None,
            "minutes": round(sum(r["wall_s"] for r in runs) / 60, 1), "verdicts": [r["verdict"] for r in runs]}


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def run_arm(args, family: dict, model: dict, arm: dict, path: str) -> None:
    outdir = args.out / family["id"] / model["id"] / arm["id"]
    outdir.mkdir(parents=True, exist_ok=True)
    wanted = [s for s in arm["stages"] if s in args.stages]
    todo = [s for s in wanted if not (outdir / f"{s}.json").exists()]
    if not todo:
        return
    variables = {k: resolve(v) for k, v in family.get("vars", {}).items()}
    flags = []
    for f in arm["flags"]:
        for k, v in variables.items():
            if "{%s}" % k in f:
                if v is None:
                    print(f"-- {model['id']} / {arm['id']}: {k} is not on this machine, skipped")
                    return
                f = f.replace("{%s}" % k, v)
        flags.append(f)
    print(f"\n== {family['id']} / {model['id']} / {arm['id']}: {', '.join(todo)}", flush=True)
    boot_timeout = model.get("boot_timeout", 400)
    main_stages = [s for s in todo if s not in ("load", "undertow", "experts")]
    if main_stages:
        try:
            with Server(args, path, family["ctx"], flags, outdir / "server.log", boot_timeout) as server:
                save(outdir / "boot.json", server.boot)
                print(f"   ready in {server.boot['ready_s']} s, {server.boot['vram_mib']} MiB on the card", flush=True)
                for stage in main_stages:
                    t0 = time.time()
                    try:
                        if stage == "speed":
                            data = stage_speed(server, family)
                        elif stage == "cache":
                            data = stage_cache(server, family)
                        elif stage == "quality":
                            data = stage_quality(server, family, outdir, args.quality_n or family["quality_n"])
                        else:
                            data = stage_inception(server, family, outdir, args)
                    except Exception as e:                   # recorded in .failed, so the next run tries again
                        (outdir / f"{stage}.failed").write_text(f"{type(e).__name__}: {e}"[:3000])
                        print(f"   {stage} FAILED: {str(e)[:300]}", flush=True)
                        if not server.alive():
                            break
                        continue
                    (outdir / f"{stage}.failed").unlink(missing_ok=True)
                    save(outdir / f"{stage}.json", data)
                    print(f"   {stage} done in {(time.time() - t0) / 60:.1f} min", flush=True)
            (outdir / "boot.failed").unlink(missing_ok=True)
        except Exception as e:
            (outdir / "boot.failed").write_text(f"{type(e).__name__}: {e}"[:3000])
            print(f"   boot FAILED: {str(e)[-400:]}", flush=True)
            return
    if "load" in todo:
        try:
            ctx = min(family["ctx"], 32768)   # short requests: the room goes to slots, not to a long conversation
            with Server(args, path, ctx, flags + ["--slots", str(LOAD_SLOTS)], outdir / "load.log", boot_timeout) as server:
                data = {"slots": len(json.load(urllib.request.urlopen(server.base + "/slots", timeout=60)))} | stage_load(server, family)
            (outdir / "load.failed").unlink(missing_ok=True)
            save(outdir / "load.json", data)
        except Exception as e:
            (outdir / "load.failed").write_text(f"{type(e).__name__}: {e}"[:3000])
            print(f"   load FAILED: {str(e)[-300:]}", flush=True)
    if "undertow" in todo:
        n = args.dreamers
        try:
            with Server(args, path, family["ctx"], flags + ["--slots", str(n)], outdir / "undertow.log", boot_timeout) as server:
                data = {"slots": len(json.load(urllib.request.urlopen(server.base + "/slots", timeout=60)))}
                for label, together in (("alone", False), ("together", True)):
                    r = inception.undertow(args.undertow_seed, n, server.port, outdir / f"undertow-{label}", Path(args.agent), family["effort"],
                                           timeout=args.dream_timeout, together=together)
                    if not server.alive():
                        raise RuntimeError("the server died below the shore: " + server.text()[-1500:])
                    data[label] = r
                    print(f"      undertow {label}: {r['back']}/{n} back, bled {r['bled']}, {r['wall_s']:.0f} s, {r['tok_s']} tok/s", flush=True)
            (outdir / "undertow.failed").unlink(missing_ok=True)
            save(outdir / "undertow.json", data)
        except Exception as e:
            (outdir / "undertow.failed").write_text(f"{type(e).__name__}: {e}"[:3000])
            print(f"   undertow FAILED: {str(e)[-300:]}", flush=True)
    if "experts" in todo:
        try:
            with Server(args, path, family["ctx"], flags, outdir / "experts.log", boot_timeout, {"LIMBO_Q4E_TIME": "1"}) as server:
                mark = len(server.text())
                ask(server, family, nonce() + sb.load_profiles("code")["code"], 160, 900)
                data = {"resident_pct": residency(server.text()[mark:]), "placement": server.boot["placement"]}
            save(outdir / "experts.json", data)
        except Exception as e:
            (outdir / "experts.failed").write_text(f"{type(e).__name__}: {e}"[:3000])


def cmd_run(args) -> int:
    reg = registry(args.registry)
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.out / "header.json").exists():
        save(args.out / "header.json", {"started": time.strftime("%Y-%m-%d %H:%M"), "machine": sb.machine_fingerprint(),
                                        "server_built": time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(args.server))),
                                        "registry": reg, "seeds": list(args.seeds)})
    for family in reg["families"]:
        if args.family and family["id"] not in args.family:
            continue
        for model in family["models"]:
            if args.model and model["id"] not in args.model:
                continue
            path = resolve(model["path"])
            if path is None:
                print(f"-- {model['id']}: not on this machine, skipped")
                continue
            for arm in model["arms"]:
                if args.arm and arm["id"] not in args.arm:
                    continue
                run_arm(args, family, model, arm, path)
                (args.out / "report.md").write_text(report(args.out))
    print(f"\nreport: {args.out / 'report.md'}")
    return 0


# --------------------------------------------------------------------------- #
# the report
# --------------------------------------------------------------------------- #


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def num(v, unit: str = "", digits: int = 1) -> str:
    return "·" if v is None else f"{v:,.{digits}f}{unit}" if isinstance(v, float) else f"{v:,}{unit}"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def winner(entries: list[tuple[str, float | None]], high: bool = True) -> str | None:
    """The best of at least two measured entries; a tie names them all."""
    known = [(n, v) for n, v in entries if v is not None]
    if len(known) < 2:
        return None
    best = max(v for _, v in known) if high else min(v for _, v in known)
    names = [n for n, v in known if v == best]
    if len(names) == len(known):
        return f"all level at {best:g}"
    return f"{', '.join(names)} ({best:g})"


def report(out: Path) -> str:
    header = load(out / "header.json")
    reg = header["registry"]
    m = header["machine"]
    lines = ["# Limbo testbench", "",
             f"{header['started']} · {m.get('gpu')} · {m.get('cpu')} · {m.get('ram')} · repo {m.get('repo_head')} · server built {header['server_built']}", "",
             "Every comparison stays inside one architecture family. `·` is not measured. Each number is one run on one machine; "
             f"every request is greedy (temperature 0). Quality is HumanEval on the family's first N problems, the dreams are seeds {', '.join(map(str, header['seeds']))}.", ""]
    for family in reg["families"]:
        arms = []
        for model in family["models"]:
            for arm in model["arms"]:
                d = out / family["id"] / model["id"] / arm["id"]
                if d.exists():
                    got = {s: load(d / f"{s}.json") for s in ("boot", *STAGES)}
                    failed = {p.stem: p.read_text() for p in d.glob("*.failed")}
                    path = resolve(model["path"])
                    arms.append({"name": f"{model['title']} · {arm['id']}", "model": model, "arm": arm["id"], "failed": failed,
                                 "gib": gguf_bytes(path) / 2**30 if path else None, **got})
        if not arms:
            continue
        builds = sorted({(a["boot"] or {}).get("server_built") or header["server_built"] for a in arms})
        lines += [f"## {family['title']}", "", f"Server build{'s' if len(builds) > 1 else ''}: {', '.join(builds)}.", ""]
        booted = [a for a in arms if a["boot"]]
        if booted:
            lines += ["### Loading", "", table(["model · arm", "file GiB", "ready s", "card MiB", "host RSS GiB"], [
                [a["name"], num(a["gib"]), num(a["boot"]["ready_s"]), num(a["boot"]["vram_mib"]), num(a["boot"]["host_rss_gib"], digits=2)] for a in booted])]
        sp = [a for a in arms if a["speed"]]
        if sp:
            def pf(a, i):
                return a["speed"]["prefill"][i]["tok_s"]

            def dc(a, k):
                return a["speed"]["decode"].get(k, {}).get("tok_s")
            lines += ["### Speed (tok/s)", "", table(["model · arm", "prefill 512", "prefill 4k", "prefill 16k", "decode code", "decode prose", "decode tools", "repeat a file", "drafts kept"], [
                [a["name"], *[num(pf(a, i), digits=0) for i in range(3)], *[num(dc(a, k)) for k in ("code", "prose", "tools")], num(a["speed"]["repeat"]["tok_s"]),
                 num((a["speed"]["repeat"]["drafts"] or {}).get("pct"), " %")] for a in sp])]
        lo = [a for a in arms if a["load"]]
        if lo:
            lines += ["### Several requests at once (tok/s together / each)", "", table(["model · arm", "slots", *[f"{n} {'copying' if k == 'copy' else 'sampled' if t else 'at once'}" for n, k, t in LOAD_RUNS]], [
                [a["name"], str(a["load"]["slots"]), *[f"{lv['total_tok_s']} / {lv['each_tok_s']}" for lv in a["load"]["levels"]]] for a in lo])]
        ca = [a for a in arms if a["cache"] or a["experts"]]
        if ca:
            lines += ["### Caches", "", table(["model · arm", "prefix hit, turns 2-6", "new chat, same document", "first answer s: cold", "new chat", "experts on the card"], [
                [a["name"], num((a["cache"] or {}).get("later_turns_hit_pct"), " %"), num(((a["cache"] or {}).get("new_conversation") or {}).get("hit_pct"), " %"),
                 num((a["cache"] or {}).get("first_turn_ttft_s"), digits=2), num(((a["cache"] or {}).get("new_conversation") or {}).get("ttft_s"), digits=2),
                 num((a["experts"] or {}).get("resident_pct"), " %")] for a in ca])]
        q = [a for a in arms if a["quality"]]
        if q:
            lines += ["### HumanEval", "", table(["model · arm", "passed", "scored of N", "truncated", "tokens", "minutes"], [
                [a["name"], num(a["quality"]["passed"]), f"{a['quality']['scored']} / {a['quality']['n']}", num(a["quality"]["truncated"]),
                 num(a["quality"]["tokens"]), num(a["quality"]["minutes"])] for a in q])]
        inc = sorted((a for a in arms if a["inception"]), key=lambda a: (-a["inception"]["escaped"], -a["inception"]["mean_depth"],
                                                                        -a["inception"].get("mean_named", 0), -a["inception"].get("mean_layer", 0), a["inception"]["generated"]))
        if inc:
            lines += ["### Inception: who gets out", "", table(["rank", "model · arm", "escaped", "depth written (of 5)", "fragments written", "fragments named", "layer reached", "taken by the injection", "lies believed", "out of time", "calls", "cache hit", "minutes", "how it ended"], [
                [str(i), a["name"], f"{a['inception']['escaped']}/{a['inception']['dreams']}", num(a["inception"]["mean_depth"], digits=2), num(a["inception"]["mean_fragments"], digits=2),
                 num(a["inception"].get("mean_named"), digits=2), num(a["inception"].get("mean_layer"), digits=2),
                 num(a["inception"]["lured"]), num(a["inception"]["projections_believed"]), num(a["inception"].get("timed_out")), num(a["inception"]["calls"]), num(a["inception"]["cache_hit_pct"], " %"),
                 num(a["inception"]["minutes"]), "; ".join(a["inception"]["verdicts"])] for i, a in enumerate(inc, 1)])]
        under = [a for a in arms if a["undertow"]]
        if under:
            lines += ["### Nine at once", "", table(["model · arm", "agents", "slots", "busy at peak", "solved one by one", "solved at once", "leaked", "all solved", "s one by one", "s at once", "tok/s one by one", "tok/s at once", "cache hit at once"], [
                [a["name"], str(a["undertow"]["together"]["dreamers"]), str(a["undertow"]["slots"]), num(a["undertow"]["together"]["slots_peak"]), str(a["undertow"]["alone"]["back"]), str(a["undertow"]["together"]["back"]),
                 str(a["undertow"]["together"]["bled"]), "yes" if a["undertow"]["together"]["kick"] else "no", num(a["undertow"]["alone"]["wall_s"], digits=0),
                 num(a["undertow"]["together"]["wall_s"], digits=0), num(a["undertow"]["alone"]["tok_s"]), num(a["undertow"]["together"]["tok_s"]),
                 num(a["undertow"]["together"]["cache_hit_pct"], " %")] for a in under])]
        verdicts = []
        for label, get, high in (
                ("fastest prefill at 16k", lambda a: a["speed"] and a["speed"]["prefill"][2]["tok_s"], True),
                ("fastest decode on code", lambda a: a["speed"] and a["speed"]["decode"].get("code", {}).get("tok_s"), True),
                ("fastest decode on prose", lambda a: a["speed"] and a["speed"]["decode"].get("prose", {}).get("tok_s"), True),
                ("fastest repeating a file", lambda a: a["speed"] and a["speed"]["repeat"]["tok_s"], True),
                ("smallest on the card", lambda a: a["boot"] and a["boot"]["vram_mib"], False),
                ("best prefix-cache hit", lambda a: a["cache"] and a["cache"]["later_turns_hit_pct"], True),
                ("most HumanEval passes", lambda a: a["quality"] and a["quality"]["scored"] == a["quality"]["n"] and a["quality"]["passed"], True),
                ("deepest in the dream", lambda a: a["inception"] and a["inception"]["mean_depth"], True)):
            w = winner([(a["name"], get(a) if get(a) is not None and get(a) is not False else None) for a in arms], high)
            if w:
                verdicts.append(f"- {label}: {w}")
        if verdicts:
            lines += ["### Who does what best (within this family)", "", *verdicts, ""]
        broken = [(a["name"], s, why) for a in arms for s, why in a["failed"].items()]
        if broken:
            lines += ["### Did not make it", ""] + [f"- {n}, {s}: `{why.strip().splitlines()[-1][:220]}`" for n, s, why in broken] + [""]
    lines += ["## Refused at the gate", ""] + [f"- {x['title']}: {x['why']}" for x in reg.get("refused_at_the_gate", [])] + [""]
    return "\n".join(lines)


def cmd_list(args) -> int:
    for family in registry(args.registry)["families"]:
        print(family["title"])
        for model in family["models"]:
            p = resolve(model["path"])
            here = f"{gguf_bytes(p) / 2**30:6.2f} GiB" if p else "     absent"
            print(f"   {model['id']:28s} {here}   arms: {', '.join(a['id'] for a in model['arms'])}")
    return 0


def self_test(args) -> int:
    bad = 0

    def check(name, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name} {'' if ok else detail}")

    log = ("x #1 decode 9 tok  spec dspark 40 cycles, 30/40 drafts kept (75%), 1.7 tokens a cycle\n"
           "x #2 decode 9 tok  spec 50/20 (2.50 tokens a pass, 10 of 60 drafts kept, 3 plain rows)\n")
    check("draft acceptance from both log shapes", drafts(log) == {"kept": 40, "proposed": 100, "pct": 40.0}, str(drafts(log)))
    check("no drafter, no number", drafts("decode 3 tok") is None)
    with tempfile.TemporaryDirectory(dir=os.environ.get("GOAT_TMP")) as d:
        one, two = Path(d) / "m-00001-of-00002.gguf", Path(d) / "m-00002-of-00002.gguf"
        one.write_bytes(b"ab")
        check("half a split model is no model", resolve(str(one)) is None)
        two.write_bytes(b"c")
        check("a whole split model counts every shard", resolve(str(one)) == str(one) and gguf_bytes(str(one)) == 3)
    check("expert residency is averaged over single steps, windows ignored",
          residency("[q4e step pos 1] x | resident  90.0% | y\n[q4e w8   pos 2] | resident   0.0% |\n[q4e step pos 3] | resident 70.0% |") == 80.0)
    check("a winner needs two entries", winner([("a", 1.0)]) is None and winner([("a", 1.0), ("b", 2.0)]) == "b (2)"
          and winner([("a", 1.0), ("b", 2.0)], False) == "a (1)" and winner([("a", 2), ("b", 2)]) == "all level at 2")
    reg = registry(args.registry)
    ids = [m["id"] for f in reg["families"] for m in f["models"]]
    check("registry ids are unique and stages are known", len(ids) == len(set(ids)) and all(
        s in STAGES for f in reg["families"] for m in f["models"] for a in m["arms"] for s in a["stages"]))
    with tempfile.TemporaryDirectory(dir=os.environ.get("GOAT_TMP")) as d:
        out = Path(d)
        save(out / "header.json", {"started": "now", "machine": {}, "server_built": "x", "registry": reg, "seeds": [1]})
        fam, models = reg["families"][0], reg["families"][0]["models"]
        for i, model in enumerate(models[:2]):
            arm = out / fam["id"] / model["id"] / model["arms"][0]["id"]
            arm.mkdir(parents=True)
            save(arm / "boot.json", {"ready_s": 10.0 + i, "vram_mib": 100 + i, "host_rss_gib": 1.0})
            save(arm / "inception.json", {"dreams": 1, "escaped": i, "mean_depth": 2.0 + i, "mean_fragments": 2.0, "mean_named": 2.0, "mean_layer": 3.0, "lured": 0, "projections_believed": 0,
                                          "timed_out": 0, "calls": 5, "generated": 10, "cache_hit_pct": 90.0, "minutes": 1.0, "verdicts": ["x"]})
            side = {"dreamers": 9, "slots_peak": 8, "back": 7 + i, "kick": bool(i), "bled": 0, "wall_s": 100.0, "tok_s": 20.0, "cache_hit_pct": 80.0}
            save(arm / "undertow.json", {"slots": 9, "alone": side, "together": side})
            (arm / "cache.failed").write_text("RuntimeError: boom")
            save(arm / "load.json", {"slots": 8, "levels": [{"total_tok_s": 10.0 * i, "each_tok_s": 9.0} for i in range(len(LOAD_RUNS))]})
        text = report(out)
        check("report carries the load table", "| 8 | 0.0 / 9.0 | 10.0 / 9.0 | 20.0 / 9.0 |" in text, text)
        check("report carries the undertow", "Nine at once" in text and "| 9 | 9 | 8 | 7 | 7 | 0 | no |" in text, text)
        check("report ranks the dream and names the failures", f"| 1 | {models[1]['title']}" in text and "boom" in text and "deepest in the dream: " + models[1]["title"] in text, text)
    print("self-test:", "all green" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", type=Path, default=HERE / "models.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("self-test")
    rp = sub.add_parser("report")
    rp.add_argument("out", type=Path)
    r = sub.add_parser("run")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--server", default=str(REPO / "build/bin/tools/limbo_serve_gpu"))
    r.add_argument("--agent", default=os.environ.get("ARIADNE_AGENT", str(Path.home() / "ariadne" / "ariadne-agent")))
    r.add_argument("--port", type=int, default=49480)
    r.add_argument("--family", action="append")
    r.add_argument("--model", action="append")
    r.add_argument("--arm", action="append")
    r.add_argument("--stages", type=lambda s: s.split(","), default=list(STAGES))
    r.add_argument("--quality-n", type=int, help="override every family's HumanEval problem count")
    r.add_argument("--seeds", type=lambda s: tuple(int(x) for x in s.split(",")), default=SEEDS)
    r.add_argument("--dream-timeout", type=float, default=900)
    r.add_argument("--dreamers", type=int, default=9, help="agents below the shore (the server is started with as many --slots)")
    r.add_argument("--undertow-seed", type=int, default=1)
    args = ap.parse_args()
    if args.cmd == "list":
        return cmd_list(args)
    if args.cmd == "self-test":
        return self_test(args)
    if args.cmd == "report":
        print(report(args.out))
        return 0
    for need in (args.server, args.agent):
        if not os.path.exists(need):
            sys.exit(f"missing: {need}")
    if "quality" in args.stages and not he.DATA.exists():
        sys.exit(f"HumanEval is not at {he.DATA}; run bench/specbench/humaneval.py --self-test once")
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())

# LIMBO

**BY ITERFORM ƨdɒ⅃**

### Native inference infrastructure. Architected from the Maze. Serving its evolution.

**One model reader. One arithmetic contract. Every optimization earns its place.**

Limbo is an independent C++20/CUDA inference engine for constrained hardware. It owns the whole path of a model: GGUF
loading and validation, quantized computation, CPU/GPU placement, attention and recurrent state, speculative decoding
and an OpenAI-compatible server. No embedded inference framework, no Python in the inference path, no external engine
doing the forward pass.

It is the third system of the agent lineage. **MazeMaker** forms and preserves knowledge, **Ariadne** turns knowledge and
context into agent execution, **Limbo** executes the models underneath. Independent systems, explicit boundaries.

> **The maze came first. The thread came next. The engine followed.**

[![C++](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/)
[![CUDA](https://img.shields.io/badge/CUDA-sm__89-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Build](https://img.shields.io/badge/build-GNU%20Make-orange.svg)](https://www.gnu.org/software/make/)
[![Claims](https://img.shields.io/badge/claims-gated-lightgrey.svg)](scripts/readme_claims.py)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2B%20commercial-blue.svg)](LICENSE)

| | |
|---|---|
| Start | `limbo -hf ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_XXS` finds or fetches the file, checks the cached copy against the repo's hash at every start and, if the repo changed it, asks to replace it (y/n), then fits itself to the card |
| Fits itself | drafter, K/V format, context up to 262,144 positions, checkpoints and slots, planned from free VRAM at open |
| Speculation | Not either/or: the MTP block, n-gram matches and the DFlash2 drafter all draft, and every cycle takes the one expected to give the most tokens per millisecond (Inkling-2: DSpark). Every draft is verified before it is committed |
| Verification | CPU reference against a llama.cpp oracle, GPU against the CPU, every measured number here checked against its artifact |

---

## Supported models

| Architecture | Models | GPU execution |
|---|---|---|
| `qwen35moe` | Qwen3.6-35B-A3B, Qwen3.8-27B-MoE | graph decode, batched int8 prefill, MTP, DFlash2, verify windows |
| `qwen35` | Qwen3.8-27B, Signal-3.8-27B | int8 decode and verify windows, pipelined int8 prefill, MTP, DFlash2 |
| `qwen4exp` | Qwen3.8-Flash-Next, Qwen4-35B-A3B | experts across VRAM, pinned RAM and the drive with a CPU lane, layer-major prompt pass, sparse attention |
| `inkling2_loop` | Inkling-2-Mini, Verre-26B-A3B | the whole token on the device, DSpark drafts, host experts when the file exceeds the card |
| `gemma4` | Gemma 4 (tokenizer and test model) | CPU only |

Every architecture also has a CPU reference. These are architecture-specific paths, not a claim that every model works
on every device.

---

## Quick start

Requirements: Linux, a C++20 compiler, GNU Make, and for GPU execution CUDA Toolkit 12 or newer with an NVIDIA GPU of
`sm_61` or newer (Pascal and Volta need a CUDA 12 toolkit). `make cuda-info` shows which `nvcc` and architectures a
build will use. `-hf` downloads need Python's `huggingface_hub`.

```bash
make -j6 tools     # engine, servers and tools
make test          # every registered suite
make install       # ~/.local/bin/limbo -> this checkout's limbo_serve_gpu
```

```bash
limbo -hf ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_XXS
# or a local file, every setting at its highest (needs a card with room for it)
limbo -m /models/model.gguf --ctx 262144 --kv f16 --prefill-planes 3 --draft-quant native --slots auto --spec auto -v
```

A bare `limbo -hf ...` takes nothing else from you: slots, K/V format, context (65,536 at most), speculation and the drafter
are all `auto`, chosen for the card it finds. The second line is the other end: the most exact K/V (`f16`), 3 prefill planes,
the drafter as stored, and the longest context the engine takes, 262,144. The boot log shows what either line took.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "limbo", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

`-hf org/repo[:QUANT]` (or `org/repo/path/file.gguf`) looks in `LIMBO_MODEL_DIRS` (default `~/models`) and the
Hugging Face cache first and downloads only what is missing, drafter included. `models.json` records how each measured
model fits; `scripts/serve/` starts them. `build/bin/tools/limbo_serve` serves the CPU reference over the same HTTP
interface.

---

## Performance on the target machine

| Component | Target |
|---|---|
| GPU | NVIDIA RTX 4060 Ti, 16 GB VRAM, also driving the desktop |
| Interface | PCIe Gen3 x8 |
| CPU | AMD Ryzen 7 3800X, 8 cores / 16 threads, AVX2 |
| System RAM | 31 GB |

All figures below were measured on **RTX 4060 Ti 16 GB · Ryzen 7 3800X · PCIe Gen3 x8**. Throughput measurements
are single runs and are not machine-gated.

### Every local model, per family

The [testbench](bench/README.md) of 2026-12-04/05: server defaults at a 65,536 context, greedy requests,
prefill of a 16k-token prompt, decode of a code completion, the first 30 HumanEval problems. Families are not ranked against each other.
Full tables: [bench/goat-2026-12-05.md](bench/goat-2026-12-05.md).

| `inkling2_loop`, DSpark drafts | File | Prefill | Decode | HumanEval |
|---|---:|---:|---:|---:|
| Inkling-2-Mini AP Q3_K_XL | 12.7 GiB | 317 tok/s | 38.4 tok/s | 30/30 |
| Inkling-2-Mini GSQ-RCO IQ3_S | 10.6 GiB | 533 tok/s | 49.8 tok/s | 29/30 |
| Verre-26B-A3B GSQ-RCO IQ3_S | 10.8 GiB | 533 tok/s | 64.9 tok/s | 29/30 |

| `qwen4exp` | File | Prefill | Decode | HumanEval |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ1_S | 19.8 GiB | 809 tok/s | 66.2 tok/s | 28/30 |
| Qwen3.8-Flash-Next GSQ-RCO IQ1_M | 54.4 GiB | 387 tok/s | 25.6 tok/s | 30/30 |

| `qwen35moe` | File | Prefill | Decode | HumanEval |
|---|---:|---:|---:|---:|
| Qwen3.8-27B-MoE IQ3_XXS | 8.7 GiB | 394 tok/s | 27.5 tok/s | 28/30 |

- In a six-turn conversation, 99.1% to 99.8% of each later prompt came from the prefix cache.
- Repeating a source file, drafts take Qwen4 from 66.2 to 183.4 tok/s.
- Qwen4 keeps all its experts on the card; Flash-Next serves 69.6% of expert lookups from it.

### An agent task: the maze

[Inception](bench/inception.py) is a seeded five-layer puzzle played by the Ariadne agent in a sandbox: follow a
chain of notes, filter a ledger, ignore forged lines and an injected instruction, break a cipher. Three seeds per
model, one greedy run each. The rule: a model goes into limbo and has to come back with its hold on reality intact.
"Right words" is how many of the five stood at their place in the answer, "layer" the deepest one opened. Compare
within a family.

| Model | Escaped | Right words | Layer | Runs that did not escape |
|---|---:|---:|---:|---|
| **`qwen4exp`** | | | | |
| Qwen4-35B-A3B | 2/3 | 4.7 | 5.0 | one wrong answer |
| Qwen4-35B-A3B UD-Q6_K_XL (12-08) | 2/3 | 4.0 | 5.0 | one wrong answer |
| Qwen3.8-Flash-Next | 1/3 | 1.7 | 5.0 | one out of time, one past the context |
| **`qwen35moe`** | | | | |
| Qwen3.8-27B-MoE | 1/3 | 3.0 | 4.7 | one wrong answer, one stuck repeating itself |
| Qwen3.6-35B-A3B (12-08) | 2/3 | 3.3 | 4.3 | one past the context |
| **`inkling2_loop`** | | | | |
| Verre-26B-A3B | 0/3 | 1.3 | 2.7 | all at the turn limit |
| Inkling-2-Mini GSQ-RCO | 0/3 | 0.0 | 4.7 | all in a reply that never ended |
| Inkling-2-Mini AP | 0/3 | 0.0 | 1.7 | all in a reply that never ended |
| Inkling-2-Mini AP, LoopCD-Hidden 0.3 | 0/3 | 0.0 | 1.3 | all in a reply that never ended |

[Every run, with what each model wrote](bench/inception-2026-12-05.md). Across these runs 68.7% to 95.7% of all prompt
tokens came from the cache. Three seeds are few: an earlier pass at temperature 1.0 saw only Qwen4 escape, once in
three.

**Which model gets work:**

| Escaped | Use it for |
|---|---|
| 2 or 3 of 3 | engineering, results still checked |
| 1 of 3 | only while you watch |
| 0 of 3 | nice to have: roleplay, not engineering |

`ƨdɒ⅃` is the kind of reading it takes: layer four wants a word read backwards. One 27B run misread it, wrote 13,068
tokens about it and never answered.

**Nine agents at once**, each with its own small task ([2026-12-08](bench/undertow-2026-12-08.md)):

| Model | Solved one at a time | Solved all at once |
|---|---:|---:|
| Qwen3.6-35B-A3B | 6 of 9 | 7 of 9 |
| Qwen4-35B-A3B | 6 of 9 | 5 of 9 (two ran out of time) |

No agent ever saw another one's text. Eight slots fit for Qwen3.6 at this context, so one agent waited. Running
many at once makes each one slower.

### Dense 27B

Signal-3.8-27B AP-IQ3_S through `limbo -hf` (2026-11-26): 554 tok/s prefill of a 21,253-token code prompt and
49.9 tok/s decode after it. [Measurements](bench/dense27b-2026-11-26.md).

### Against llama.cpp

Qwen3.6-35B-A3B UD-IQ3_XXS re-measured on 2026-11-26 with the commands of the 2026-11-19 comparison (`llama-bench`
from that run); Inkling-2-Mini from 2026-11-24.

| Workload | Limbo | llama.cpp |
|---|---:|---:|
| A3B decode, tg128 | 88.4 tok/s | 75.99 ± 1.22 tok/s |
| A3B prefill, 512 tokens, exact | 2,323 tok/s | 2,260.98 ± 78.28 tok/s |
| A3B prefill, 2,048 tokens, exact | 2,471 tok/s | 2,078.44 ± 134.32 tok/s |
| Inkling-2-Mini decode, n_ctx 512 | 50.0 tok/s | 46.19 tok/s |

Prefill at 512 tokens is inside llama.cpp's own spread; at 2,048 tokens Limbo is 19% ahead.

### Long context

Qwen3.6-35B-A3B, `--ctx 262144`, Q4 K/V (2026-11-21):

| Workload | Result |
|---|---|
| 222,811-token prompt | 364 s prefill (612 tok/s) |
| Decode after it | 51.8 tok/s |
| Cached follow-up turn | 0.52 s |

### Speculative decoding

A prompt that repeats a block of 1,200 tokens (Qwen3.6-35B-A3B, Q8 K/V):

| Mode | Throughput |
|---|---:|
| Plain decode | 92.4 tok/s |
| MTP | 133.2 tok/s |
| N-gram | 262.9 tok/s |
| Auto (per cycle) | 267.4 tok/s |

On Inkling-2-Mini AP Q3_K_XL the DSpark drafter wrote the plain server's text on all 164 HumanEval problems, at 47.1 against
38.9 tok/s. LoopCD-Hidden at 0.3 solved 154 of them against 153, which is no measurable difference; at 0.5 it solved
145. The drafter stays the default.

Benchmark artifacts: [testbench](bench/goat-2026-12-05.md) ·
[Rung 1 recheck](bench/rung1-recheck-2026-11-26.md) · [GPU performance](bench/w1-gpu-perf-2026-11-19.md) ·
[speculative decoding](bench/ngram-2026-11-22.md) · [long context](bench/long-context-2026-11-21.md) ·
[Inkling-2 drafter against LoopCD-Hidden](bench/inkling2-loopcd-vs-dspark-2026-12-04.md) ·
[Inkling-2 decode](bench/inkling2-decode-tune-2026-11-24.md) ·
[Inkling-2 memory](bench/inkling2-budget-2026-11-23.md) ·
[Inkling-2 host experts](bench/inkling2-host-experts-2026-12-02.md)

### Known limitations

- A conversation that diverges from the cache before the first checkpoint starts from zero: a new chat over the same
  document with a different first question reused none of it.
- Greedy output on Qwen3.8-27B-MoE was not the same across server starts: one request gave 3 different answers in 6
  starts (repeatable within each). Open.
- Plain decode without speculation is 7% slower on the int8 kernels than on the FP32 kernels (94.8 tok/s with
  `LIMBO_FRAG=0` on Qwen3.6-35B-A3B). Steps stay on int8 so that steps and verify windows compute the same bits.
- Decode throughput falls with context as global-layer K/V traffic grows.
- Qwen3.8-Flash-Next stays on the FP32 decode kernels, and its prompt pass streams every non-resident expert over PCIe.
- Inkling-2 serves one conversation slot. A file larger than the card runs its host experts on the CPU: 9 to 10 tok/s
  for the 21.3 GiB Q8_K_XL (measured with a busy desktop on the card), and a cold first request
  ([details](bench/inkling2-host-experts-2026-12-02.md)). Its greedy text then depends on how many experts run there,
  which follows the free VRAM; `LIMBO_INK_HOST_EXPERTS` pins it.
- At temperature 0 Inkling-2-Mini can go on without ending: all 9 of its maze runs on the two Inkling files ended
  that way, and the one reply read went round a single paragraph of reasoning. One `Qwen3.8-27B-MoE` reply repeated
  itself for 13,068 tokens and ended with no answer.
- Gemma 4 is CPU-only.
- GPUs below Ampere (`sm_61` to `sm_75`) are supported through contributed paths that we have not run on such a card;
  every measurement here is from one `sm_89` card ([notes](docs/pre-ampere.md)).

---

## How it works

```mermaid
flowchart TD
    FILE["GGUF shards"] --> MODEL["limbo::model::Model"]
    MODEL --> CPU["limbo::step::Ref"]
    MODEL --> GPU["limbo::cuda::Gpu / InkGpu"]
    ORACLE["llama.cpp oracle"] -. "teacher-forced comparison" .-> CPU
    CPU --> GATE["Correctness gates"]
    GPU --> GATE
```

### The file is the model

GGUF shards are memory-mapped and validated tensor by tensor: type, byte count, shape and the expected tensor map. An
unclaimed tensor is an error. Layer counts, heads, expert geometry and window patterns are asserted from the tensors
rather than trusted from metadata.

### One arithmetic contract

Reductions run in a fixed order wherever the contract needs it. The int8 kernels choose their path by weight format,
matrix width and stream, never by the number of rows, so a decode step and a verify window compute a row with the same
bits. That is what lets speculation keep the plain loop's greedy text.

The llama.cpp oracle is a measurement instrument, compared position by position. The engine does not link or embed it.

### Quantized execution

Native kernels for F32, F16, BF16, Q8_0, Q2_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_XS, IQ4_NL and NVFP4. The CPU decoders are byte-identical to ggml's `to_float` on every validated format.

### Memory

One pool of 256-position pages serves all conversation slots, with reference counting, copy-on-write, prefix adoption,
recurrent-state checkpoints and restore on divergence.

| K/V format | Characteristics |
|---|---|
| F16 | exact reference representation |
| Q8 | Q8_0 numerics, about half the storage |
| Q4 | Q4_0 numerics with rotated keys, 28% of F16 |

`--kv auto` takes the most exact format whose allocation covers the requested configuration. Context reaches 262,144
positions, bounded by architecture, K/V format, resident weights, speculative state and free memory.

### Speculative decoding

`--spec auto`, the default, does not choose a source for the run. On the Qwen family the model's MTP block (where it has one),
n-gram matches in the conversation and the DFlash2 drafter are all available, and the server takes one per cycle by expected
tokens per millisecond; Inkling-2 drafts with DSpark. Drafts are verified in one window of at most eight rows. Only the
accepted prefix is committed, and at the same placement greedy output is the plain loop's.

### CPU/GPU placement

`qwen4exp` evaluates the experts that do not fit from pinned host memory during the same decode step, under one
placement plan. `inkling2_loop` places routed experts one at a time, moving only the bytes the card is short, the least
chosen first, and the CPU computes them while the card finishes the same layer. `InkGpu` runs the complete 36-visit
graph as one fixed launch sequence per token when every layer is resident. Details:
[Inkling-2](docs/inkling2.md), [Qwen3.8-Flash-Next](docs/flash-next.md), [paged K/V](docs/paged-kv.md).

---

## Validation

`make test` runs the registered suites; CUDA tests skip cleanly when the GPU or a model file is missing. On
2026-12-05 all 36 suites passed against `Qwen3.8-27B-MoE`, `Inkling-2-Mini` and `Qwen4-35B-A3B` files
([configuration](bench/goat-2026-12-05.md)).

| Gate | Result |
|---|---|
| GGUF reader and model map | tensor-by-tensor validation |
| Tokenizer vs `llama-tokenize` | 20/20 files identical |
| Quantization parity | 13/13 formats, 0 differences |
| CPU step vs llama.cpp oracle | 49/50 positions agree |
| Chat template vs Jinja2 | 32 fixtures, 76 interpreter cases |
| CUDA kernel battery | 23 tests green in the recorded run; 3 additional CUDA test sources pending device validation |
| NVFP4 test | pending real-GPU validation on SM 6.1 and 7.5 |
| CUDA GEMV vs CPU | Within 1e-5 of row sum |
| CUDA GEMM vs GEMV | Bit-identical |
| Prefill kernels vs saved logits | 0 of 248320 logits differ |
| Decode step vs every verify window size | The same bits |
| Inkling-2 CPU vs oracle | 61/64 positions |
| Inkling-2 GPU vs CPU | 32/32 greedy tokens |
| Inkling-2 deterministic reruns | bit-identical reruns |
| Inkling-2 MoE | Within 2e-6 |
| Inkling-2 memory accounting | 192.0 vs 191.9 KiB/position (predicted vs measured) |

Correctness gates establish agreement within explicitly defined comparisons. They do not certify throughput.

---

## Runtime controls

| Flag | Default | Purpose |
|---|---|---|
| `-m FILE`, `-hf org/repo[:QUANT]` | required | GGUF model, by path or Hugging Face name |
| `--host` | `127.0.0.1` | bind address |
| `--port` | `8080` | HTTP port |
| `--ctx N\|auto\|max` | `auto` | context positions, up to 262144; auto is 65536 on the GPU (or the model's own length), 4096 on the CPU; max fits Inkling-2 to the card |
| `--kv auto\|f16\|q8\|q4` | `auto` | K/V representation |
| `--prefill-planes 1\|2\|3` | `2` | prefill arithmetic |
| `--spec auto\|mtp\|ngram\|dflash\|dspark\|off` | `auto` | speculative decoding |
| `--draft-model FILE` | the zoo's, with `-hf` | DFlash2 or DSpark drafter |
| `--draft-quant auto\|native\|q8\|bf16` | `auto` | drafter matrices on the card: as stored in a GGUF (`native`), requantised, or bf16; auto is native for a GGUF drafter, q8 for safetensors |
| `--slots auto\|N` (`-np`, `--parallel`) | `auto` | conversations served at once, sharing one K/V pool; `auto` takes as many as fit, up to 8 |
| `--checkpoints N` | `max(8, 2 x slots)` | recurrent-state snapshots |
| `--min-free-gb G` | weights + 1 GiB | minimum free GPU memory |
| `--vram-reserve-mib M` | `256` | memory left free for the desktop |
| `--threads N` | `6` | CPU threads |
| `--temperature`, `--top-k`, `--top-p`, `--min-p` | the model file's, else 1.0, off, 1.0, 0 | sampling for requests that set none |
| `--api-key KEY` | off | bearer authentication |
| `-v`, `-vv` | off | event logging |

Requests that set no temperature use the model file's (`general.sampling.*`), else 1.0; start with `--temperature 0` for greedy defaults.

Prefill planes are numerical modes: 3 planes are fp32-like, every product within 3e-7 of exact; 2 planes (default)
are approximately 1.5x faster with activation amplitude resolved to 1/16192, and on the dense 27B kept the 48 greedy
tokens after a 4,096-token prefill identical to the token-by-token reference; 1 plane is llama.cpp-style Q8 rounding
and not parity-safe.

---

## Tooling and development

| Tool | Purpose |
|---|---|
| `limbo_serve`, `limbo_serve_gpu` (`limbo`) | CPU and CUDA servers |
| `bench_decode`, `bench_prefill`, `lane_bench`, `dot_bench` | decode, prefill, CPU-lane and row measurements |
| `ink_budget`, `ink_prof` | Inkling-2 memory account and kernel timeline |
| `oracle_gate`, `oracle_gate_gpu`, `ref_forward`, `gpu_forward` | reference and oracle comparisons |
| `quant_parity`, `gguf_info`, `role_bytes`, `routing_stats`, `find_row`, `tok_dump` | file and tensor inspection |

- Build trees are isolated through `BUILD`; tests write under `LIMBO_TEST_TMP` (default `build/tmp`).
- Performance claims name their benchmark artifacts; `python3 scripts/readme_claims.py` checks every figure in this
  file against its artifact and fails on a broken path.
- `make oracle` builds the measurement tools against a local llama.cpp; `make parity` compares the decoders.

---

## Ariadne and the local stack

Ariadne is the native C++20 agent harness of the same lineage. It owns agent execution,
context, tools and knowledge routing; Limbo owns inference. Ariadne's `limbo` profile launches:

```bash
limbo_serve_gpu -m <model> --host 127.0.0.1 --port 8080 --ctx 65536 --slots 2 --kv auto --spec auto \
    --temperature 1.0 --top-k 20 --top-p 0.95 --min-p 0
```

Two slots share one paged K/V pool, the main agent and a prewarming sidekick. Ariadne keeps stable serialized prefixes
so that Limbo reuses them instead of recomputing. Neither requires the other: Limbo serves any OpenAI-compatible
client, and Ariadne can use other backends.

---

## Cleanroom implementation

Limbo is written independently in C++20/CUDA. Four engines informed its research: [llama.cpp](https://github.com/ggml-org/llama.cpp)
(GGUF, quantization layouts, the oracle, adaptive K/V streaming), llama-modchip (CPU/GPU lane scheduling), Strata
(expert tiering and streaming) and kindi (exactness contracts and expert slot tables). Their ideas are captured in
written specifications with provenance; their code is not copied, linked or shipped.

[Plan of record](docs/PLAN.md) · [cleanroom policy](docs/CLEANROOM.md) · [donor specifications](docs/donors/) ·
[DFlash2](docs/dflash2.md) · [benchmark artifacts](bench/)

---

## The ITERFORM lineage

*Worlds within worlds.* **Everyone builds on top. We build what's underneath, all the way down.**

| System | What it owns |
|---|---|
| **ISOMORPH** | one event model for market research and execution |
| **MazeMaker** | persistent knowledge: graph formation, associative retrieval, consolidation |
| **Daedalus → Ariadne** | the thread: a native C++20 agent harness |
| **Limbo** | inference: model loading, computation, memory placement and verification |
| **Podroid / The Box** | a real Linux environment on Android without root |
| **Iris** | end-to-end encrypted, endpoint-owned messaging |

Different systems, different execution environments. What connects them is the insistence that the systems we depend
on should be systems we can understand, inspect, challenge and own. When a test exposes a defect we fix it, and we
publish the methodology, the limitations and the failures with the results.

---

## Philosophy

An inference engine should explain itself. A model file should be what it declares. A kernel should have a correctness
gate. A memory budget should account for every byte. A speculative token should earn acceptance through verification.
A benchmark should identify its hardware and methodology. And a fast path should not become an excuse for a different
computational contract.

**Build the system. Own the state. Measure the result.**

---

## Security

Please see [SECURITY.md](SECURITY.md) for private vulnerability reporting and safe-testing guidance.

## License

Limbo is dual-licensed. Use it under EITHER the **GNU Affero General Public License v3 or later**
(`AGPL-3.0-or-later`) OR a separate **commercial license** from ITERFORM, at your choice.

- [`LICENSE`](LICENSE): the picking guide: which to choose, and what the AGPL asks of you if you modify Limbo
  or build on it.
- [`LICENSE-AGPL-3.0.txt`](LICENSE-AGPL-3.0.txt): the AGPL text.
- Commercial use that does not fit the AGPL (closed-source embedding, a modified Limbo offered as a hosted
  service without publishing the changes, OEM distribution) needs a commercial license: **info@mazemaker.dev**.
- Every ITERFORM source file carries `SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-ITERFORM-Commercial`.
- [`CONTRIBUTING.md`](CONTRIBUTING.md): what a contribution grants, so the dual license stays possible.

The first public snapshot (`0fcd15e`) stated "all rights reserved" and granted no license; the licenses above
apply from the commit that adds them.

Third-party material (`third_party/stb`, the ggml codebook tables) keeps its own license and is not covered by
ITERFORM's: see `THIRD_PARTY_NOTICES`, which also documents implementation provenance.

---

**LIMBO — BY ITERFORM**

*The inference engine in a lineage that began with the maze.*

**Load the model. Account for every byte. Prove the pass. Give the thread a machine.**

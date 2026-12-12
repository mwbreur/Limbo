# Limbo, measured

One machine, every number: RTX 4060 Ti 16 GB (it also drives the desktop), Ryzen 7 3800X, PCIe Gen3 x8, 31 GB RAM.
One run per number unless its note says more. Greedy, unless a table says a temperature.

## The short answer

| question | answer | read |
|---|---|---|
| Does it compute what llama.cpp computes? | Yes. The tokenizer is byte-exact, the CPU reference and the GPU match llama.cpp's logits, and a batched pass equals each slot run alone (largest logit difference 0.00e+00). | [tokenizer](tok-gate-2026-11-19.md) · [CPU gate](w1-cpu-gate-2026-11-19.md) · [batched](batched-2026-12-09.md) |
| How fast is one request? | Qwen3.6-35B-A3B IQ3_XXS: prefill 2,323 tok/s at 512 tokens (llama.cpp 2,261), decode 88 tok/s plain (llama.cpp 76), 158 to 184 with drafts. | [recheck](rung1-recheck-2026-11-26.md) · [batched](batched-2026-12-09.md) |
| How fast are several at once? | Qwen3.6, 8 requests together: 266 tok/s, 45 each (one alone: 97). Qwen4-35B-A3B IQ2_XXS, 16 requests: 265 tok/s, 16 each. Qwen4 GSQ IQ3_XXS: 37 tok/s alone, 135 tok/s with 8. | [batched](batched-2026-12-09.md) · [GSQ note](qwen4-gsq-kv-2026-12-09.md) |
| How long a context? | 262,144 positions on the 16 GB card; a 222,811-token prompt was answered. | [long context](long-context-2026-11-21.md) |
| What does a smaller K/V cache cost? | Qwen4 GSQ IQ3_XXS: nothing visible. Perplexity does not move (6.0971 f16, 6.0963 Q8), the puzzle is solved 3 of 3 with either, and the next-token KLD of Q8 against f16 (0.0065 to 0.0094 in Limbo, 0.0135 to 0.0163 in llama.cpp on the same machine) is no larger than what a different batch size alone causes. | [GSQ note](qwen4-gsq-kv-2026-12-09.md) |
| Can a model finish a job alone? | 4 of 21 runs got out of the puzzle on 2026-12-05; Qwen3.6 and Qwen4 Q6_K_XL each 2 of 3 on 2026-12-08; Qwen4 GSQ IQ3_XXS 3 of 3 on 2026-12-09 with either K/V format. | [puzzle](inception-2026-12-05.md) · [nine at once](undertow-2026-12-08.md) · [GSQ](qwen4-gsq-kv-2026-12-09.md#the-same-model-through-the-benchmark) |

## The benchmark

There is one: Inception. One command per setting.

```bash
bench/inception.py run MODEL.gguf                  # boots limbo on a port of its own, runs everything, stops it, writes bench/results/
bench/inception.py run MODEL.gguf --kv q8 --spec off --ctx 32768   # other flags go to the server unchanged
bench/inception.py run --port 8081                 # a server that is already running (nothing is started or stopped)
bench/inception.py run MODEL.gguf --quick          # one dream, 1 and 2 at once
bench/inception.py report                          # every result so far, one table
```

It plays a seeded five-layer puzzle (follow signed notes, filter a ledger, find the one true log line, ignore a planted
override, undo a letter shift) with the headless Ariadne agent in a sandbox without network, first alone three times, then
1, 2, 4 and 8 agents at once on the same server. The numbers come from the server's own timings while the agent plays.

| question | column of the table |
|---|---|
| does the model finish a job on its own | `back` (of 3), `depth` (layers right, of 5) |
| how fast is one request | `decode`, `prefill` (tokens a second) |
| how much comes from the cache | `cache %` |
| how fast are several at once | `x1` `x2` `x4` `x8` (tokens a second in total, tool time included) |
| does one room leak into another | `bled` (must be 0) |
| where did the weights go | `experts on card` (qwen4exp) |
| what does a setting cost | run again with that flag; the rows sit side by side |

The card must be free: a run says who holds it and ends, it never stops another process. Compare rows of one model file only.

What a result looks like (Qwen4-35B-A3B GSQ IQ3_XXS, the same file with two K/V formats, [the note](qwen4-gsq-kv-2026-12-09.md#the-same-model-through-the-benchmark)):

| run | kv | spec | ctx | slots | back | depth | decode | prefill | cache % | x1 | x2 | x4 | x8 | back at once | bled | experts on card |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-09 gsq-iq3xxs | q8 | auto | 65536 | 8 | 3/3 | 5.00 | 110.2 | 999 | 82.4 | 104.2 | 91.6 | 129.2 | 212.8 | 1/1 2/2 4/4 5/8 | 0 | 7802 |
| 2026-12-09 gsq-iq3xxs-kv-f16 | f16 | auto | 65536 | 8 | 3/3 | 5.00 | 117.5 | 1078 | 79.9 | 101.0 | 101.6 | 126.4 | 168.8 | 1/1 2/2 4/4 7/8 | 0 | 7313 |

`bench/inception.py --self-test` checks the whole path without a GPU.

## Go deeper

1. **This page.** The answers.
2. **One note per question**, each with its method, its tables and its commands:
   - correct: [first measurement session](probe-2026-11-19.md), [tokenizer](tok-gate-2026-11-19.md), [CPU reference vs llama.cpp](w1-cpu-gate-2026-11-19.md), [the graph](rung1-graph-spec.md), [other architectures](arch-coverage-2026-11-20.md), [Inkling-2 CPU](inkling2-cpu-gate-2026-11-23.md), [qwen4exp on the GPU](flash-next-gpu-gate-2026-11-22.md)
   - one request, fast: [first GPU run](w1-gpu-poc-2026-11-19.md), [GPU gate](w1-gpu-perf-2026-11-19.md), [decode tuning](w1-decode-tune-2026-11-20.md), [prefill tuning](w1-prefill-tune-2026-11-20.md), [attention warps](attention-warps-2026-12-02.md), [dense 27B](dense27b-2026-11-26.md), [qwen4exp decode](flash-next-gpu-perf-2026-11-22.md), [OpenMP or pool](omp-vs-pool-2026-11-20.md)
   - guessing ahead: [the model's own block](server-spec-2026-11-21.md), [n-gram](ngram-2026-11-22.md), [DFlash2](dflash-2026-11-22.md), [Inkling-2 and DSpark](inkling-2026-12-09.md), [LoopCD or DSpark](inkling2-loopcd-vs-dspark-2026-12-04.md)
   - serving and parallel: [GSQ: K/V cache and parallel requests](qwen4-gsq-kv-2026-12-09.md), [server](serve-2026-11-19.md), [server on the GPU](serve-gpu-2026-11-19.md), [paged K/V](paged-kv-2026-11-21.md), [the tape](w3-tape-2026-11-20.md), [prefix cache](prefixcache-verdict-2026-12-08.md), [batched passes](batched-2026-12-09.md), [nine agents at once](undertow-2026-12-08.md)
   - models that do not fit the card: [Inkling-2 memory budget](inkling2-budget-2026-11-23.md), [decode tuning](inkling2-decode-tune-2026-11-24.md), [experts in host memory](inkling2-host-experts-2026-12-02.md), [file layout](rung3-layout-2026-11-19.md)
   - which model: [the testbench over every local model](goat-2026-12-05.md), [the puzzle](inception-2026-12-05.md)
3. **Run it yourself.** [The benchmark](#the-benchmark), above.
4. **The raw data**, folders beside this page:
   - `goat/`: the testbench and the puzzle driver; `specbench/`: the fitting harness, results per run
   - `oracle/`, `raw/`, `fixtures/`: what llama.cpp itself produced (greedy outputs, logits, chat-template cases) and the gates compare against
   - `prompts/`, `corpus/`: the inputs
   - `w1-cpu-gate-2026-11-19/`, `flash-next-2026-11-22/`, `arch-coverage-2026-11-20/`: the data of the note with the same name

## The older tools

They produced the dated notes and still work; the benchmark above is the front door.

```bash
bench/goat/goat.py run --out DIR      # every model in goat/models.json, more stages (HumanEval, speed at three depths, cache); run again to continue
bench/goat/goat.py report DIR
python3 bench/parallel_load.py --url http://127.0.0.1:8080     # 1, 2, 4, 8 plain requests at once, no agent
make kld && build/bin/tools/limbo_kld -m MODEL.gguf -f TEXT --kv q8 --ref REF.bin   # a K/V format against f16, next-token distribution
```

## How to read a number

Greedy is not bit-reproducible everywhere: a cached prefix, a new boot or a batch can round differently. Three seeds
only resolve large differences. A verdict is about that file, served by `limbo` with those settings, not about every
build of a model. Solved means all five words in `thread.txt` and `AWAKE <words>` in the answer within 45 turns and 900 s.

| puzzles solved | the model is used for |
|---|---|
| 2 or 3 of 3 | engineering, results still checked |
| 1 of 3 | only with someone watching |
| 0 of 3 | chat and roleplay, not engineering |

Correctness is a different kind of number: `make test` and `tools/oracle_gate*` compare against llama.cpp's own outputs.

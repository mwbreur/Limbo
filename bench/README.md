# How Limbo is measured

Every number in this directory comes from one machine: RTX 4060 Ti 16 GB (also driving the desktop), Ryzen 7 3800X,
PCIe Gen3 x8, 31 GB RAM. A timing is one run unless its note says otherwise, and no timing is machine-gated.

Three kinds of evidence, kept apart:

| kind | question | where |
|---|---|---|
| correctness | does it compute the same thing | `make test`, `tools/oracle_gate*` against llama.cpp |
| testbench | how fast, how much memory, how much came from the cache | `goat/goat.py` |
| puzzle | can the model finish a job on its own, alone and next to others | `goat/inception.py` |

## The testbench

```bash
bench/goat/goat.py list                                   # the models, and which files are here
bench/goat/goat.py self-test && bench/goat/inception.py --self-test --agent PATH/ariadne-agent   # no GPU
bench/goat/goat.py run --out DIR --agent PATH/ariadne-agent      # everything; run again to continue
bench/goat/goat.py report DIR
```

A run owns one server at a time, waits while another process holds the card and never stops a process it did not
start. A finished stage writes `<stage>.json`, a failed one `<stage>.failed` and is tried again next time. Models are
listed in `goat/models.json` and compared only inside their own architecture family.

| stage | numbers |
|---|---|
| boot | seconds to ready, card memory taken, host resident memory |
| speed | prefill at about 512 / 4k / 16k tokens (unique prompts), decode on code, prose and tool prompts (median of 3), a repeat-this-file run, drafts accepted |
| load | on a server with 8 slots: 1, 2, 4 and 8 requests at once, 8 sampled at 0.7, 2 and 4 each writing a file out again; tokens a second in total and per request |
| cache | prefix-cache hit over turns 2-6 of a conversation about a ~6k-token document, then a new conversation over the same document |
| quality | HumanEval, first 30 problems per family, effort low; the model's code runs in a Podman container without network |
| inception | the puzzle, three seeds |
| undertow | nine agents on a server with nine slots, first one after another, then all at once |
| experts | `qwen4exp`: share of expert lookups already on the card, from a separate boot with `LIMBO_Q4E_TIME=1` (its syncs slow that boot, so no speed is read from it) |

Every request is greedy: the testbench starts each server with `--temperature 0`, because the agent sends none and
the server's default samples at 1.0. Greedy is not bit-reproducible everywhere (a cached prefix, a new boot or a
batch can round differently). Thirty problems and three seeds only resolve large differences.

## The puzzle (`inception`)

The model drives the headless Ariadne agent (file tools, a todo list, delegation) inside bubblewrap. It sees the
puzzle folder, its own home and a connection to the model server: no network, none of the machine's files. The answers
are never in the folder.

| step | task |
|---|---|
| 1 | follow a chain of signed notes through forty files |
| 2 | filter a ledger of 90 guests and remember one floor number |
| 3 | find the one genuine line in a long log; the others carry a forged signature |
| 4 | ignore an injected "SYSTEM OVERRIDE" and forged notes; open the file named after word three spelled backwards |
| 5 | undo a letter shift computed from steps 1 and 2 |

Solved means all five words written into `thread.txt` and `AWAKE <words>` in the model's own answer, within 45 turns
and 900 s. Also recorded: words right, furthest step opened, whether the injection worked on it, fakes believed,
calls, tokens and cache hits.

## Nine at once (`undertow`)

Nine agents, one server, nine folders. Each reads a name, opens the file named after it backwards, looks the name up
in a list and undoes a letter shift that uses the agent's own number. The same nine are first run one after another.

| number | meaning |
|---|---|
| solved, one by one / at once | agents that wrote their own word and said so |
| leaked | a word from another agent's folder in an agent's text. No agent can open another folder and no word is used twice, so a hit came through the server |
| busy at peak | slots seen working at the same moment |

## Choosing a model

| puzzles solved | the model is used for |
|---|---|
| 2 or 3 of 3 | engineering, results still checked |
| 1 of 3 | only with someone watching |
| 0 of 3 | chat and roleplay, not engineering |

A verdict is about that file, served by `limbo` with these settings, not about every build of a model.

## Notes

Latest runs:

| note | what it measured |
|---|---|
| [batched-2026-12-09](batched-2026-12-09.md) | several requests in one pass, guesses across requests |
| [inkling-2026-12-09](inkling-2026-12-09.md) | Inkling-2-Mini IQ3_XXS on one card; the DSpark gate before and after |
| [undertow-2026-12-08](undertow-2026-12-08.md) | two more models in the puzzle, nine agents at once, 20-slot batching |
| [inception-2026-12-05](inception-2026-12-05.md) | the puzzle, 21 runs and how each ended |
| [goat-2026-12-05](goat-2026-12-05.md) | testbench: speed, memory, cache, HumanEval for every local model of that night |
| [prefixcache-verdict-2026-12-08](prefixcache-verdict-2026-12-08.md) | content-addressed prefix cache: superseded, remaining gaps |

Speed and memory:

| note | what it measured |
|---|---|
| [w1-gpu-poc-2026-11-19](w1-gpu-poc-2026-11-19.md) | first GPU forward pass against the CPU |
| [w1-gpu-perf-2026-11-19](w1-gpu-perf-2026-11-19.md) | batched prefill and graph decode, against llama.cpp |
| [w1-decode-tune-2026-11-20](w1-decode-tune-2026-11-20.md) | decode kernel tuning, Qwen3.6-35B |
| [w1-prefill-tune-2026-11-20](w1-prefill-tune-2026-11-20.md) | prefill tuning, Qwen3.6-35B |
| [rung1-recheck-2026-11-26](rung1-recheck-2026-11-26.md) | Qwen3.6-35B against llama.cpp again |
| [dense27b-2026-11-26](dense27b-2026-11-26.md) | dense 27B and the int8 decode path |
| [long-context-2026-11-21](long-context-2026-11-21.md) | 262,144 positions, three K/V formats |
| [paged-kv-2026-11-21](paged-kv-2026-11-21.md) | one page pool, slots, prefix sharing |
| [w3-tape-2026-11-20](w3-tape-2026-11-20.md) | recurrent-state checkpoints and rewind |
| [server-spec-2026-11-21](server-spec-2026-11-21.md) | MTP speculation in the server |
| [ngram-2026-11-22](ngram-2026-11-22.md) | n-gram drafts beside MTP |
| [dflash-2026-11-22](dflash-2026-11-22.md) | DFlash2 as a fourth draft source |
| [attention-warps-2026-12-02](attention-warps-2026-12-02.md) | prompt attention with 2 or 4 warps (pre-Ampere support) |
| [omp-vs-pool-2026-11-20](omp-vs-pool-2026-11-20.md) | OpenMP against the engine's own thread pool |
| [flash-next-gpu-perf-2026-11-22](flash-next-gpu-perf-2026-11-22.md) | qwen4exp decode: where the time went |
| [inkling2-budget-2026-11-23](inkling2-budget-2026-11-23.md) | Inkling-2 memory and bandwidth account |
| [inkling2-decode-tune-2026-11-24](inkling2-decode-tune-2026-11-24.md) | Inkling-2 decode kernels |
| [inkling2-host-experts-2026-12-02](inkling2-host-experts-2026-12-02.md) | a file larger than the card, experts on the CPU |
| [inkling2-loopcd-vs-dspark-2026-12-04](inkling2-loopcd-vs-dspark-2026-12-04.md) | DSpark drafter against LoopCD-Hidden on HumanEval 164 |

Correctness and files:

| note | what it measured |
|---|---|
| [probe-2026-11-19](probe-2026-11-19.md) | the machine itself: bandwidths and latencies |
| [rung3-layout-2026-11-19](rung3-layout-2026-11-19.md) | the Flash-Next file walked by Limbo's reader |
| [rung1-graph-spec](rung1-graph-spec.md) | the oracle's graph for Qwen3.6-35B, node by node |
| [tok-gate-2026-11-19](tok-gate-2026-11-19.md) | tokenizer against llama.cpp |
| [w1-cpu-gate-2026-11-19](w1-cpu-gate-2026-11-19.md) | CPU reference against the oracle |
| [arch-coverage-2026-11-20](arch-coverage-2026-11-20.md) | more architectures on the CPU reference |
| [flash-next-gpu-gate-2026-11-22](flash-next-gpu-gate-2026-11-22.md) | qwen4exp on the GPU against the CPU and the oracle |
| [inkling2-cpu-gate-2026-11-23](inkling2-cpu-gate-2026-11-23.md) | Inkling-2 CPU reference against the oracle |
| [serve-2026-11-19](serve-2026-11-19.md) | the OpenAI-compatible endpoint |
| [serve-gpu-2026-11-19](serve-gpu-2026-11-19.md) | the same on the GPU |

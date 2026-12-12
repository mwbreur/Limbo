# C verdict — content-addressed prefix cache: SUPERSEDED by bands, residual gaps quantified (2026-12-08)

> Since 2026-12-09 the GPU server defaults to `--slots auto` and answers its slots at once (see [batched-2026-12-09.md](batched-2026-12-09.md)):
> "the default of one slot" and "served one at a time" below describe 2026-12-08.

The handbrake list ranked "C: content-addressed prefix cache on kvpool (hash/refcount/LRU)" third.
After reading the pool (include/limbo/kvpool.hpp, src/kvpool.cpp), the routing (src/serve.cpp
route/route_admit/plan_reuse/find_lender/adopt) and the pool doc (docs/paged-kv.md), the call is
**do not build it as designed**. The recurrent snapshot (reason 2) carries the verdict.

## 1. Bands cover the interleaving case, on two or more slots

Bands (sticky slot homes, `route_admit`) keep a conversation's slot across interleaved traffic from
other conversations, which is what C was ranked for. They need `--slots 2` or more and a client that
sends `band`: with the default of one slot, or with Ariadne as it is (it sends none), nothing changes.
Bands are routing, not scheduling; requests are still served one at a time.

## 2. The wall is the recurrent snapshot, not KV addressing

What vLLM's APC keeps — blocks of KV for dead conversations — assumes attention-only state:
KV at position p is a pure function of the token prefix, so any block can be re-pointed at and
generation continues. Limbo's hybrid models carry recurrent state that is only valid where it was
computed. The code reflects this exactly:

- plan_reuse keeps at most the newest checkpoint at or below the common prefix;
- find_lender/adopt can only synthesise a snapshot at a lender's *live tape end*;
- checkpoints are taken at message boundaries (--checkpoints 8, --checkpoint-gap 64), which is the
  semantically correct resume granularity anyway.

A content-hash cache would index KV that cannot be *continued from* without a snapshot at that
position. Block-hash hits between checkpoints are therefore unusable, and at checkpoint positions
the tape comparison find_lender/plan_reuse already do is content matching with O(tape) — over
τ few slots and one bounded tape each, hashing saves nothing measurable.

## 3. What it would cost

Keeping cached pages alive past their holder slot needs a holder-abstraction in PagePool today
(refcounts are slot tables), a share-by-page-list backend API (share(dst,src,n) is single-source
from 0), and index/eviction policies on top. That is a pool-forcing change for zero resumption
points gained, per reason 2.

## Residual gaps, recorded and deferred

- **Dead-conversation KV**: vLLM can still serve a shared prefix from a killed conversation's
  blocks; limbo recomputes it. Only matters once cross-band base-prompt reuse (the template
  opening, already learned by `opening` discounting in routing) shows up as measurable prefill.
- **Content-aware eviction**: pool pressure moves "the coldest page of the biggest slot"
  (design doc); no hit-rate signal exists yet. If 400 ("the pool holds N positions, the prompt
  needs M") ever shows up in the vline log, this is where hash hits would go first.

Re-scope C as "pool holder abstraction + hit-rate stats" only when one of those two is measured.
Until then: bands are the cache.
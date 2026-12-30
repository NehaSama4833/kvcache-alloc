# kvcache-alloc

A real implementation of the memory-management idea underneath [vLLM's PagedAttention](https://arxiv.org/abs/2309.06180):
divide the KV cache into fixed-size physical blocks instead of reserving one contiguous region per
sequence, and let a continuous-batching scheduler admit/preempt sequences against that block pool.

This is not a simulator that asserts PagedAttention is better -- it's two real, independent
allocators (a block allocator and a naive contiguous allocator) plus a real scheduler, with tests
that force genuine failure modes (external fragmentation, pool exhaustion, livelock) to actually
happen, and a benchmark that runs the same synthetic workload against both and records what
happened.

## What's actually implemented

- **`internal/allocator/block.go`** -- `BlockAllocator`: a fixed pool of same-size blocks with a
  free list, reference counting, copy-on-write, and per-sequence block lists ("page tables").
  Supports `Fork` (cheap sequence forking for beam search / parallel sampling -- shares blocks by
  refcount, no copying) and `EnsureWritable` (the actual copy-on-write trigger before a shared
  block is written to).
- **`internal/allocator/contiguous.go`** -- `ContiguousAllocator`: the pre-PagedAttention
  approach. First-fit over a flat pool, with real coalescing on free. Used as the baseline to
  demonstrate the two problems PagedAttention solves, by actually triggering them in tests and in
  the benchmark below, not by asserting them.
- **`internal/allocator/scheduler.go`** -- `Scheduler`: a continuous-batching loop. Each `Step()`
  admits waiting sequences when room allows, decodes one token per running sequence, and --under
  memory pressure-- preempts a running sequence (frees its blocks, re-queues it for restart) rather
  than crashing. Recomputation-based preemption only (vLLM also supports swap-to-CPU; that's not
  modeled here).
- **`cmd/benchmark/main.go`** -- runs a synthetic 200-request workload against both allocators on
  the same arrival order and the same per-token clock, writes `results/raw.json` and prints a
  summary (saved as `results/run.log`).

## Two real bugs this project actually hit (and how they were fixed)

Both of these were caught by a test failing, not found by inspection, and both are genuine
scheduling bugs, not typos:

**1. Preemption livelock.** The first version of `Scheduler.Step` picked a preemption victim with
"any other currently-running sequence." Under tight memory (two sequences contending for a pool
that can only hold one of them at a time), this caused a true livelock: every step, whichever
sequence had just made progress got evicted to make room for the other, forever, with zero net
progress for either. `go test` caught this directly --
`TestSchedulerPreemptsUnderMemoryPressureAndTracksRecomputeCost` reported `0 finished` after 30
simulated steps. Fixed by making the victim policy strict FCFS: `Running` is kept in arrival order,
and a stalled sequence may only preempt a *younger* sequence (one admitted more recently than
itself), never an older one, and only preempts itself if it's already the youngest. This guarantees
the oldest sequence in the system always runs to completion without interruption, which breaks the
cycle.

**2. Finished sequences never released their blocks.** After fixing bug #1, a different test
started failing: with the livelock gone, one sequence would legitimately finish first -- but the
scheduler removed it from `Running` without calling `Free()` on it, so its blocks stayed reserved
forever. The other sequence then waited forever for memory that had already been "returned" by a
completed generation. Fixed by freeing a sequence's blocks at the moment it's marked finished
(this also meant capturing its final token count before `Free()` resets it to 0, since `Free()`'s
contract -- resetting state for a future recomputation -- is the right behavior for preemption but
not for a sequence that's actually done).

Both fixes are a few lines; the bugs they fixed were real enough that the test suite genuinely
could not pass without them.

## Tests

20 tests, all passing (`go test ./... -v`, full output in `results/test.log`):

- 9 tests on the block allocator: exact block accounting, block reuse before new allocation, pool
  exhaustion, freeing, fork/copy-on-write sharing, and that freeing one forked child doesn't free
  blocks still referenced by its sibling.
- 5 tests on the contiguous allocator, including
  `TestContiguousAllocatorSuffersRealExternalFragmentation`, which genuinely demonstrates the
  failure mode by name: 5 sequences of 20 slots exactly fill a 100-slot pool; freeing every other
  one leaves 60 total free slots but no single hole bigger than 20, so a 30-slot request **fails**
  despite 60 free slots existing, while a 20-slot request succeeds. This isn't asserted, it's
  produced.
- 6 scheduler tests, including the preemption/recompute-cost test described above and two for the
  counters the benchmark reports (blocked admissions, unused slots).

`go vet ./...` is clean.

## Benchmark: what the two allocators actually do with the same workload

`go run ./cmd/benchmark` generates 200 synthetic requests against a seeded RNG. Each request has a
`promptLen`, a `maxBudget` (what a caller's `max_tokens` parameter would reserve), and an
`actualLen` (where the model actually stops -- skewed toward stopping well short of the budget,
which is the realistic, well-documented reason KV-cache reservation wastes memory: callers have to
plan for a worst case they rarely hit). The contiguous allocator must reserve the full `maxBudget`
up front because it can't grow a reservation later; the paged allocator grows block-by-block as
tokens are actually produced and never reserves unused budget.

Both simulations see the identical arrival order and run on the same per-token tick clock, on a
pool sized at 6000 tokens (375 blocks x 16 tokens/block) -- deliberately tight relative to the
total budget requested (53,256 tokens), so both allocators face real admission contention.

Actual results from this run (`results/raw.json`, full log in `results/run.log`):

| | paged | contiguous |
|---|---|---|
| requests finished | 200 / 200 | 200 / 200 |
| ticks to finish all 200 | **272** | 780 |
| admissions turned down (one request, one tick) | 95 | 41,729 |
| of those, pool genuinely full | 95 | 14,970 |
| of those, **external fragmentation** (enough total free space, no hole big enough) | cannot happen | **26,759** |
| preemptions | 48 | n/a (model doesn't support preemption) |
| peak utilization | 100.0% | 99.9% |
| token slots held but never used, counted as each request finishes | 1,606 | **38,014** |

Both allocators get all 200 requests through, so this isn't rigged to make one fail outright. The
paged one finishes in about a third of the ticks. 26,759 of the contiguous allocator's refusals
happened while enough total space was free, just not in one piece, which is the external
fragmentation `TestContiguousAllocatorSuffersRealExternalFragmentation` shows in a small case.

The waste is different too. The contiguous allocator reserves the whole `max_tokens` budget, and
this workload only used 28.6% of it (15,242 of 53,256 tokens), so 38,014 slots sat reserved and
empty. The paged allocator isn't free of waste: the last block of each sequence is usually only
partly full, which added up to 1,606 slots over the 200 requests.

The benchmark is reproducible: `genWorkload` is seeded (`rand.NewSource(42)`), so re-running
`go run ./cmd/benchmark` reproduces these exact numbers.

## Honest caveats

- This models the *memory accounting* of PagedAttention and continuous batching, not actual GPU
  tensor storage, CUDA kernels, or attention computation. "Copying" a block on write is tracked as
  a refcount/pointer operation, not a real memcpy of KV tensor data.
- Only recomputation-based preemption is modeled. Real vLLM also supports swapping preempted
  sequences' KV cache to CPU memory instead of discarding it; that's a meaningfully different
  tradeoff (CPU<->GPU transfer cost vs. full recompute cost) and isn't implemented here.
- A preempted sequence starts again from its prompt and gets one token per step. vLLM would put the
  tokens it had already generated back in one prefill, so the paged step count is on the high side.
- A "tick" or "step" is one token for every running sequence, with prefill free. It is not time.
- A preempted sequence goes to the back of the waiting queue, so admission is not strictly first
  come, first served.
- The workload generator's "early stopping" distribution (`frac := r.Float64() * r.Float64()`) is
  a reasonable skew toward early EOS, not a measurement from a real model's actual output-length
  distribution.
- The scheduler's admission policy is simple FCFS with no fairness/priority scheme beyond "protect
  whoever arrived first" -- real serving systems (and real vLLM) have more elaborate scheduling
  policies (priority, SLOs, chunked prefill, etc.) that are out of scope here.
- `go vet` and the test suite are clean, but this has not been run under `go test -race`
  specifically because there's no actual concurrency in this implementation (the scheduler is a
  single-threaded loop) -- a real serving system would need to think hard about concurrent access
  to the block pool, which this project does not address.

## Running it

```
go test ./... -v     # 20 tests
go vet ./...
go run ./cmd/benchmark   # regenerates results/raw.json and prints the comparison above
```

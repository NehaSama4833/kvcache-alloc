// Command benchmark runs the same synthetic workload against both allocators -- the paged
// (PagedAttention-style) BlockAllocator+Scheduler and the naive pre-vLLM ContiguousAllocator --
// and records what actually happens to each, so the comparison in the README is backed by numbers
// this program produced, not asserted.
//
// Both simulations run on the same discrete per-token "tick" clock and the same request arrival
// order, so they see an identical workload. The only thing that differs is the memory strategy:
//   - Contiguous must reserve a request's FULL token budget (maxBudget) up front, because it can't
//     grow a reservation later. maxBudget is what a real serving API's "max_tokens" parameter looks
//     like: a conservative upper bound the caller sets before generation starts.
//   - Paged grows a sequence's blocks incrementally as tokens are actually produced, and only ever
//     reserves what has actually been generated so far (actualLen is the point the model happens to
//     emit an end-of-sequence token, decided by the workload generator below, standing in for a real
//     model's EOS decision).
//
// That difference is exactly the problem PagedAttention was built to solve: requests almost never
// use their whole token budget, and a reservation-based allocator pays for the gap on every single
// request, for the entire time it's in flight.
package main

import (
	"encoding/json"
	"fmt"
	"math/rand"
	"os"

	"kvcache-alloc/internal/allocator"
)

type request struct {
	id        int
	promptLen int
	maxBudget int // what the caller asked to reserve (the old contiguous allocator's requirement)
	actualLen int // where the model actually stops (prompt + real decode length)
}

func genWorkload(n int, seed int64) []request {
	r := rand.New(rand.NewSource(seed))
	reqs := make([]request, n)
	for i := 0; i < n; i++ {
		promptLen := 4 + r.Intn(24)                // 4..27
		maxBudget := promptLen + 100 + r.Intn(300) // a conservative caller-set ceiling
		// Real decode lengths cluster well below the budget -- most requests hit a natural
		// stopping point long before the worst case the caller had to plan for. This is modeled,
		// not measured from a real model, but the shape (heavily skewed toward "stops early") is
		// the documented, common reason KV-cache reservation systems waste memory.
		frac := r.Float64() * r.Float64() // skews toward small values
		decodeLen := 1 + int(frac*float64(maxBudget-promptLen-1))
		actualLen := promptLen + decodeLen
		if actualLen > maxBudget {
			actualLen = maxBudget
		}
		reqs[i] = request{id: i, promptLen: promptLen, maxBudget: maxBudget, actualLen: actualLen}
	}
	return reqs
}

type pagedResult struct {
	NumRequests                    int     `json:"num_requests"`
	Finished                       int     `json:"finished"`
	Preemptions                    int     `json:"preemptions"`
	StepsRun                       int     `json:"steps_run"`
	PeakUtilization                float64 `json:"peak_utilization"`
	FinalInternalFragTokens        int     `json:"final_internal_fragmentation_tokens"`
	AdmissionFailuresDueToPoolFull int     `json:"admission_failures_due_to_pool_full"`
}

func runPaged(reqs []request, numBlocks, blockSize int) pagedResult {
	a := allocator.NewBlockAllocator(numBlocks, blockSize)
	s := allocator.NewScheduler(a)
	promptLens := map[int]int{}
	for _, req := range reqs {
		s.Submit(req.id, req.promptLen, req.actualLen)
		promptLens[req.id] = req.promptLen
	}
	res := pagedResult{NumRequests: len(reqs)}
	peakUtil := 0.0
	maxSteps := 0
	for _, req := range reqs {
		maxSteps += req.actualLen
	}
	maxSteps += len(reqs) * 2 // headroom for preemption re-admission/recompute
	for i := 0; i < maxSteps && len(s.Finished) < len(reqs); i++ {
		before := len(s.Waiting)
		s.Step(promptLens)
		if u := s.Utilization(); u > peakUtil {
			peakUtil = u
		}
		if len(s.Waiting) > before && len(s.Running) == 0 && a.FreeBlockCount() == 0 {
			// genuinely stuck: every block in use and nothing waiting can be admitted. Shouldn't
			// happen with this workload/pool sizing, but count it honestly if it does.
			res.AdmissionFailuresDueToPoolFull++
		}
	}
	res.Finished = len(s.Finished)
	res.Preemptions = s.Preemptions
	res.StepsRun = s.StepsRun
	res.PeakUtilization = peakUtil
	res.FinalInternalFragTokens = s.TotalInternalFragmentation()
	return res
}

type contiguousResult struct {
	NumRequests                    int     `json:"num_requests"`
	Finished                       int     `json:"finished"`
	AdmissionAttempts              int     `json:"admission_attempts"`
	FragmentationBlockedAdmissions int     `json:"fragmentation_blocked_admissions"`
	PoolFullBlockedAdmissions      int     `json:"pool_full_blocked_admissions"`
	TotalWastedTokens              int     `json:"total_wasted_tokens_reserved_but_never_used"`
	PeakUtilization                float64 `json:"peak_utilization"`
}

// runContiguous simulates the same arrival pattern against the naive contiguous allocator. Each
// admitted request reserves its FULL maxBudget immediately (the only option available to an
// allocator that can't grow a reservation), fills to promptLen instantly (prefill), then advances
// one token per tick until actualLen, then frees. A request is retried every tick until admitted.
func runContiguous(reqs []request, poolSize int) contiguousResult {
	a := allocator.NewContiguousAllocator(poolSize)
	res := contiguousResult{NumRequests: len(reqs)}

	type active struct {
		seq *allocator.ContigSequence
		req request
	}
	waiting := append([]request{}, reqs...)
	var running []active
	peakUtil := 0.0

	maxTicks := 0
	for _, req := range reqs {
		maxTicks += req.actualLen
	}
	maxTicks += len(reqs) * 50 // headroom for admission retries while blocked

	for tick := 0; tick < maxTicks && res.Finished < len(reqs); tick++ {
		// admission: try to admit waiting requests in arrival order, first-fit.
		stillWaiting := waiting[:0]
		for _, req := range waiting {
			res.AdmissionAttempts++
			seq, err := a.Allocate(req.id, req.maxBudget)
			if err != nil {
				if a.FreeSpace() >= req.maxBudget {
					// enough total free space existed, but no single hole was big enough --
					// this is external fragmentation blocking an admission that a paged
					// allocator (no "hole shape" to worry about) would never have blocked.
					res.FragmentationBlockedAdmissions++
				} else {
					res.PoolFullBlockedAdmissions++
				}
				stillWaiting = append(stillWaiting, req)
				continue
			}
			seq.NumTokens = req.promptLen // prefill fills immediately
			running = append(running, active{seq: seq, req: req})
		}
		waiting = stillWaiting

		// decode: advance each running request one token toward its real stopping point.
		i := 0
		for i < len(running) {
			r := &running[i]
			if r.seq.NumTokens >= r.req.actualLen {
				res.TotalWastedTokens += r.seq.InternalFragmentation()
				a.Free(r.seq)
				res.Finished++
				running = append(running[:i], running[i+1:]...)
				continue
			}
			r.seq.NumTokens++
			i++
		}

		used := poolSize - a.FreeSpace()
		if u := float64(used) / float64(poolSize); u > peakUtil {
			peakUtil = u
		}
	}
	res.PeakUtilization = peakUtil
	return res
}

func main() {
	const numRequests = 200
	const blockSize = 16
	// Size the pool so it's genuinely tight for the contiguous allocator's reservation style
	// (sum of average maxBudget would vastly exceed this), forcing real admission contention for
	// both allocators rather than a pool so large neither ever has to wait.
	const poolTokens = 6000
	numBlocks := poolTokens / blockSize

	reqs := genWorkload(numRequests, 42)

	paged := runPaged(reqs, numBlocks, blockSize)
	contig := runContiguous(reqs, numBlocks*blockSize)

	fmt.Printf("=== kvcache-alloc benchmark: %d requests, pool = %d tokens (%d blocks x %d) ===\n\n",
		numRequests, poolTokens, numBlocks, blockSize)

	fmt.Println("-- paged (PagedAttention-style block allocator + continuous-batching scheduler) --")
	fmt.Printf("finished:              %d / %d\n", paged.Finished, paged.NumRequests)
	fmt.Printf("preemptions:           %d\n", paged.Preemptions)
	fmt.Printf("scheduler steps run:   %d\n", paged.StepsRun)
	fmt.Printf("peak utilization:      %.1f%%\n", paged.PeakUtilization*100)
	fmt.Printf("internal frag @ end:   %d tokens (unused slack in last blocks of still-running seqs)\n", paged.FinalInternalFragTokens)
	fmt.Printf("pool-full admission stalls: %d\n\n", paged.AdmissionFailuresDueToPoolFull)

	fmt.Println("-- contiguous (naive first-fit, reserves full max_tokens budget up front) --")
	fmt.Printf("finished:                        %d / %d\n", contig.Finished, contig.NumRequests)
	fmt.Printf("admission attempts:              %d\n", contig.AdmissionAttempts)
	fmt.Printf("blocked by EXTERNAL FRAGMENTATION (enough total free space, no hole big enough): %d\n", contig.FragmentationBlockedAdmissions)
	fmt.Printf("blocked because pool genuinely full:  %d\n", contig.PoolFullBlockedAdmissions)
	fmt.Printf("peak utilization:                %.1f%%\n", contig.PeakUtilization*100)
	fmt.Printf("tokens reserved but never used (pure internal-fragmentation waste): %d\n", contig.TotalWastedTokens)

	totalBudget := 0
	totalActual := 0
	for _, r := range reqs {
		totalBudget += r.maxBudget
		totalActual += r.actualLen
	}
	fmt.Printf("\nworkload shape: total max_tokens budget requested = %d, total tokens actually generated = %d (%.1f%% of budget actually used)\n",
		totalBudget, totalActual, 100*float64(totalActual)/float64(totalBudget))

	out := struct {
		Paged      pagedResult      `json:"paged"`
		Contiguous contiguousResult `json:"contiguous"`
		Workload   struct {
			NumRequests int `json:"num_requests"`
			TotalBudget int `json:"total_max_tokens_budget"`
			TotalActual int `json:"total_tokens_actually_generated"`
			PoolTokens  int `json:"pool_tokens"`
			BlockSize   int `json:"block_size"`
		} `json:"workload"`
	}{Paged: paged, Contiguous: contig}
	out.Workload.NumRequests = numRequests
	out.Workload.TotalBudget = totalBudget
	out.Workload.TotalActual = totalActual
	out.Workload.PoolTokens = poolTokens
	out.Workload.BlockSize = blockSize

	f, err := os.Create("results/raw.json")
	if err != nil {
		fmt.Fprintln(os.Stderr, "could not write results/raw.json:", err)
		os.Exit(1)
	}
	defer f.Close()
	enc := json.NewEncoder(f)
	enc.SetIndent("", "  ")
	if err := enc.Encode(out); err != nil {
		fmt.Fprintln(os.Stderr, "could not encode results:", err)
		os.Exit(1)
	}
}

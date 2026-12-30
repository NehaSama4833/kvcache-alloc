package allocator

// Scheduler models vLLM's continuous-batching loop at the level that matters for memory
// management: each Step() decodes one token for every running sequence, admits waiting sequences
// when room allows, and -- when the block pool is exhausted mid-step -- PREEMPTS a running
// sequence (frees its blocks, returns it to the waiting queue) rather than crashing. A preempted
// sequence must later be recomputed from scratch (this is vLLM's actual recomputation-based
// preemption strategy, as opposed to swapping to CPU memory, which this project does not model).
type Scheduler struct {
	Alloc       *BlockAllocator
	Running     []*Sequence
	Waiting     []*Sequence
	Finished    []*Sequence
	MaxLen      map[int]int // sequence ID -> total tokens it will ever need (prompt + decode)
	Preemptions int
	StepsRun    int
	// BlockedAdmissions counts, over all steps, each time a waiting sequence was not admitted
	// because there were too few free blocks for its prompt.
	BlockedAdmissions int
	// UnusedSlotsAtFinish adds up, over finished sequences, the slots left empty in each one's
	// last block. This is the internal fragmentation the block allocator really pays.
	UnusedSlotsAtFinish int
}

func NewScheduler(alloc *BlockAllocator) *Scheduler {
	return &Scheduler{Alloc: alloc, MaxLen: map[int]int{}}
}

// Submit adds a new sequence request to the waiting queue with its prompt length and the total
// length (prompt + decode budget) it is expected to need.
func (s *Scheduler) Submit(id, promptLen, totalLen int) {
	seq := s.Alloc.NewSequence(id)
	seq.NumTokens = 0
	s.MaxLen[id] = totalLen
	s.Waiting = append(s.Waiting, seq)
}

// admittable reports whether admitting a sequence's prompt right now would fit in free blocks.
func (s *Scheduler) admittable(promptLen int) bool {
	needed := s.Alloc.blocksNeededFor(promptLen)
	return s.Alloc.CanAllocate(needed)
}

// Step performs one continuous-batching iteration:
//  1. Try to admit waiting sequences (prefill) while blocks are available.
//  2. Decode one token for every running sequence.
//  3. If decoding a sequence would need a new block but none are free, preempt the
//     LATEST-admitted running sequence (vLLM's default recompute victim policy) to free space,
//     retrying until either the step's sequences all get their token or nothing more can be freed.
func (s *Scheduler) Step(promptLens map[int]int) {
	s.StepsRun++
	// 1. admission
	stillWaiting := s.Waiting[:0]
	for _, seq := range s.Waiting {
		pl := promptLens[seq.ID]
		if s.admittable(pl) {
			if _, err := s.Alloc.AppendTokens(seq, pl); err != nil {
				stillWaiting = append(stillWaiting, seq)
				continue
			}
			s.Running = append(s.Running, seq)
		} else {
			s.BlockedAdmissions++
			stillWaiting = append(stillWaiting, seq)
		}
	}
	s.Waiting = stillWaiting

	// 2. decode one token per running sequence, oldest (earliest-admitted) first. s.Running is
	// kept in arrival order (admission always appends to the back), so index 0 is always the
	// longest-running sequence. Victim selection for preemption ALWAYS picks the YOUNGEST
	// (last) sequence strictly after the one currently stalled -- this is what makes it true
	// FCFS: an older sequence is never evicted to make room for a younger one. Without this
	// invariant, two sequences contending for the same scarce pool can preempt each other
	// forever (a real livelock this project's tests originally caught: see README).
	i := 0
	for i < len(s.Running) {
		seq := s.Running[i]
		if seq.NumTokens >= s.MaxLen[seq.ID] {
			// A finished generation's blocks are no longer needed once its output has been
			// returned, so release them back to the pool. Without this, a finished sequence
			// would hold its blocks forever and anything still waiting could starve
			// permanently even though the work that needed them is done. Free() resets
			// NumTokens to 0 as part of its normal (preemption) contract, so record the final
			// token count first -- the Finished record should still say how much was generated.
			finalTokens := seq.NumTokens
			s.UnusedSlotsAtFinish += seq.InternalFragmentation(s.Alloc.BlockSize)
			s.Alloc.Free(seq)
			seq.NumTokens = finalTokens
			s.Finished = append(s.Finished, seq)
			s.Running = append(s.Running[:i], s.Running[i+1:]...)
			continue
		}
		cow, err := s.Alloc.EnsureWritable(seq)
		_ = cow
		if err == nil {
			_, err = s.Alloc.AppendTokens(seq, 1)
		}
		if err != nil {
			// out of blocks: preempt the youngest sequence strictly AFTER index i (never an
			// older one, and never i itself unless i is the only/youngest sequence left).
			victimIdx := len(s.Running) - 1
			if victimIdx <= i {
				// i is already the youngest (or only) sequence; nothing younger exists to
				// sacrifice for it, so i must yield for itself this step.
				victimIdx = i
			}
			victim := s.Running[victimIdx]
			victim.RecomputeCost += victim.NumTokens
			s.Alloc.Free(victim)
			victim.Preempted = true
			s.Waiting = append(s.Waiting, victim)
			s.Running = append(s.Running[:victimIdx], s.Running[victimIdx+1:]...)
			s.Preemptions++
			if victimIdx == i {
				// i preempted itself; it's gone from Running now, don't retry it this step.
				continue
			}
			continue // a younger sequence was freed; retry i's decode now that room exists
		}
		i++
	}
}

// Utilization returns the fraction of total physical blocks currently in use (not free).
func (s *Scheduler) Utilization() float64 {
	used := s.Alloc.NumBlocks - s.Alloc.FreeBlockCount()
	return float64(used) / float64(s.Alloc.NumBlocks)
}

// TotalInternalFragmentation sums wasted last-block slots across all running sequences.
func (s *Scheduler) TotalInternalFragmentation() int {
	total := 0
	for _, seq := range s.Running {
		total += seq.InternalFragmentation(s.Alloc.BlockSize)
	}
	return total
}

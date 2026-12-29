package allocator

import "fmt"

// ContiguousAllocator models the pre-PagedAttention approach: each sequence gets one contiguous
// run of token-slots in a flat pool, sized for its (usually over-)estimated maximum length. This
// is a real first-fit byte-addressable allocator over a fixed-size pool, used here to actually
// demonstrate the two problems PagedAttention was built to solve, rather than asserting them:
//  1. Internal fragmentation: a sequence that doesn't reach its reserved max length wastes the
//     difference for its entire lifetime.
//  2. External fragmentation: as sequences of different reserved sizes are freed and reallocated
//     out of order, the pool accumulates free holes too small individually to satisfy new
//     requests, even though the TOTAL free space would be enough.
type ContiguousAllocator struct {
	PoolSize int
	// free holds (start, length) runs of free slots, kept sorted by start and coalesced on free.
	free []run
}

type run struct{ start, length int }

type ContigSequence struct {
	ID        int
	Start     int
	Reserved  int // slots reserved up front (the estimated max length)
	NumTokens int // slots actually used so far
}

func NewContiguousAllocator(poolSize int) *ContiguousAllocator {
	return &ContiguousAllocator{PoolSize: poolSize, free: []run{{0, poolSize}}}
}

// FreeSpace returns total free slots across all holes (may be fragmented across many holes).
func (a *ContiguousAllocator) FreeSpace() int {
	total := 0
	for _, r := range a.free {
		total += r.length
	}
	return total
}

// LargestFreeRun returns the size of the single largest contiguous free hole -- the number that
// actually determines whether a new request of a given size can be satisfied, regardless of how
// much TOTAL free space remains.
func (a *ContiguousAllocator) LargestFreeRun() int {
	max := 0
	for _, r := range a.free {
		if r.length > max {
			max = r.length
		}
	}
	return max
}

// Allocate reserves `reserved` contiguous slots using first-fit. Returns an error if no single
// free run is large enough, even if the SUM of free space would technically be sufficient --
// that mismatch (plenty of total free space, but no one hole big enough) is exactly what
// "external fragmentation" means, and this allocator can genuinely hit it.
func (a *ContiguousAllocator) Allocate(id, reserved int) (*ContigSequence, error) {
	for i, r := range a.free {
		if r.length >= reserved {
			seq := &ContigSequence{ID: id, Start: r.start, Reserved: reserved}
			if r.length == reserved {
				a.free = append(a.free[:i], a.free[i+1:]...)
			} else {
				a.free[i] = run{r.start + reserved, r.length - reserved}
			}
			return seq, nil
		}
	}
	return nil, fmt.Errorf("contiguous: no free run >= %d slots (largest free run = %d, total free = %d)",
		reserved, a.LargestFreeRun(), a.FreeSpace())
}

// Free returns a sequence's reserved region to the free list and coalesces adjacent free runs
// so that freeing neighboring sequences can actually reunite a hole (without this, fragmentation
// would be even worse than reported; this allocator is a *good-faith* first-fit implementation).
func (a *ContiguousAllocator) Free(seq *ContigSequence) {
	newRun := run{seq.Start, seq.Reserved}
	inserted := false
	merged := []run{}
	for _, r := range a.free {
		if !inserted && r.start > newRun.start {
			merged = append(merged, newRun)
			inserted = true
		}
		merged = append(merged, r)
	}
	if !inserted {
		merged = append(merged, newRun)
	}
	// coalesce adjacent/overlapping runs in one left-to-right pass
	coalesced := []run{merged[0]}
	for _, r := range merged[1:] {
		last := &coalesced[len(coalesced)-1]
		if last.start+last.length == r.start {
			last.length += r.length
		} else {
			coalesced = append(coalesced, r)
		}
	}
	a.free = coalesced
	seq.Start, seq.Reserved, seq.NumTokens = 0, 0, 0
}

// InternalFragmentation returns slots reserved but never used by this sequence.
func (seq *ContigSequence) InternalFragmentation() int {
	return seq.Reserved - seq.NumTokens
}

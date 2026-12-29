package allocator

import "testing"

func TestContiguousAllocateReturnsFirstFitRun(t *testing.T) {
	a := NewContiguousAllocator(100)
	seq, err := a.Allocate(1, 30)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if seq.Start != 0 || seq.Reserved != 30 {
		t.Fatalf("expected start=0 reserved=30, got start=%d reserved=%d", seq.Start, seq.Reserved)
	}
	if a.FreeSpace() != 70 {
		t.Fatalf("expected 70 free, got %d", a.FreeSpace())
	}
}

func TestContiguousAllocateFailsWhenRequestExceedsTotalPool(t *testing.T) {
	a := NewContiguousAllocator(50)
	if _, err := a.Allocate(1, 60); err == nil {
		t.Fatal("expected an error allocating more than the whole pool")
	}
}

func TestContiguousFreeAndCoalesceReunitesAdjacentHoles(t *testing.T) {
	a := NewContiguousAllocator(100)
	s1, _ := a.Allocate(1, 20)
	s2, _ := a.Allocate(2, 20)
	s3, _ := a.Allocate(3, 20)
	a.Free(s1)
	a.Free(s2)
	// s1 and s2's regions are adjacent (0-20, 20-40) and both free now -> should coalesce into one 40-slot run
	if a.LargestFreeRun() != 40 {
		t.Fatalf("expected coalesced 40-slot run, got largest free run = %d", a.LargestFreeRun())
	}
	a.Free(s3)
	if a.LargestFreeRun() != 100 {
		t.Fatalf("expected the whole pool to coalesce back to 100, got %d", a.LargestFreeRun())
	}
}

// This is the real demonstration of external fragmentation: free space exists in total, but no
// single hole is big enough, so a request that could easily be satisfied by a paged allocator
// genuinely fails here.
func TestContiguousAllocatorSuffersRealExternalFragmentation(t *testing.T) {
	a := NewContiguousAllocator(100)
	// allocate 5 sequences of 20 slots each, filling the pool exactly
	seqs := make([]*ContigSequence, 5)
	for i := 0; i < 5; i++ {
		s, err := a.Allocate(i, 20)
		if err != nil {
			t.Fatalf("unexpected error allocating seq %d: %v", i, err)
		}
		seqs[i] = s
	}
	if a.FreeSpace() != 0 {
		t.Fatalf("pool should be exactly full, got %d free", a.FreeSpace())
	}
	// free every OTHER sequence (0, 2, 4) -> 3 non-adjacent 20-slot holes = 60 total free space,
	// but no single hole is bigger than 20.
	a.Free(seqs[0])
	a.Free(seqs[2])
	a.Free(seqs[4])
	if a.FreeSpace() != 60 {
		t.Fatalf("expected 60 total free space, got %d", a.FreeSpace())
	}
	if a.LargestFreeRun() != 20 {
		t.Fatalf("expected largest free run to still be 20 (non-adjacent holes), got %d", a.LargestFreeRun())
	}
	// a request for 30 slots should FAIL even though 60 slots are free in total
	if _, err := a.Allocate(99, 30); err == nil {
		t.Fatal("expected allocation of 30 to fail due to external fragmentation despite 60 free slots total")
	}
	// but a request for 20 slots (fits one hole exactly) should succeed
	if _, err := a.Allocate(100, 20); err != nil {
		t.Fatalf("expected a 20-slot request to succeed in one of the existing holes: %v", err)
	}
}

func TestContiguousInternalFragmentationIsReservedMinusUsed(t *testing.T) {
	seq := &ContigSequence{Reserved: 50, NumTokens: 12}
	if got := seq.InternalFragmentation(); got != 38 {
		t.Fatalf("expected 38, got %d", got)
	}
}

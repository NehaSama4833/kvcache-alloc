package allocator

import "testing"

func TestAppendTokensAllocatesExactlyEnoughBlocks(t *testing.T) {
	a := NewBlockAllocator(10, 4) // 10 blocks, 4 tokens/block
	seq := a.NewSequence(1)
	n, err := a.AppendTokens(seq, 9) // needs ceil(9/4) = 3 blocks
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if n != 3 {
		t.Fatalf("expected 3 new blocks, got %d", n)
	}
	if len(seq.Blocks) != 3 {
		t.Fatalf("expected seq to hold 3 blocks, got %d", len(seq.Blocks))
	}
	if a.FreeBlockCount() != 7 {
		t.Fatalf("expected 7 free blocks remaining, got %d", a.FreeBlockCount())
	}
}

func TestAppendTokensReusesCurrentBlockBeforeAllocatingNew(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	seq := a.NewSequence(1)
	a.AppendTokens(seq, 3) // 1 block, 1 slot free in it
	freeBefore := a.FreeBlockCount()
	n, err := a.AppendTokens(seq, 1) // fits in the existing block's slack
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if n != 0 {
		t.Fatalf("expected 0 new blocks (should reuse slack), got %d", n)
	}
	if a.FreeBlockCount() != freeBefore {
		t.Fatalf("free block count should be unchanged")
	}
}

func TestAllocateFailsWhenPoolExhausted(t *testing.T) {
	a := NewBlockAllocator(2, 4)
	seq := a.NewSequence(1)
	if _, err := a.AppendTokens(seq, 9); err == nil { // needs 3 blocks, only 2 exist
		t.Fatal("expected an error when requesting more blocks than exist")
	}
}

func TestFreeReturnsBlocksToPool(t *testing.T) {
	a := NewBlockAllocator(4, 4)
	seq := a.NewSequence(1)
	a.AppendTokens(seq, 10) // 3 blocks
	if a.FreeBlockCount() != 1 {
		t.Fatalf("expected 1 free block, got %d", a.FreeBlockCount())
	}
	a.Free(seq)
	if a.FreeBlockCount() != 4 {
		t.Fatalf("expected all 4 blocks free after Free(), got %d", a.FreeBlockCount())
	}
	if len(seq.Blocks) != 0 {
		t.Fatalf("expected seq.Blocks to be cleared")
	}
}

func TestForkSharesBlocksWithoutConsumingNewOnes(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	parent := a.NewSequence(1)
	a.AppendTokens(parent, 8) // 2 blocks
	freeBefore := a.FreeBlockCount()
	child := a.Fork(parent, 2)
	if a.FreeBlockCount() != freeBefore {
		t.Fatalf("Fork should not consume any new physical blocks, free count changed from %d to %d", freeBefore, a.FreeBlockCount())
	}
	if len(child.Blocks) != len(parent.Blocks) {
		t.Fatalf("child should share the same number of blocks as parent")
	}
	for i := range parent.Blocks {
		if child.Blocks[i] != parent.Blocks[i] {
			t.Fatalf("child block %d should be identical to parent's (shared), got %d vs %d", i, child.Blocks[i], parent.Blocks[i])
		}
	}
}

func TestEnsureWritableCopiesSharedBlockOnWrite(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	parent := a.NewSequence(1)
	a.AppendTokens(parent, 5) // 2 blocks, last one shared with 1 slot used
	child := a.Fork(parent, 2)
	lastBlockBeforeCOW := child.Blocks[len(child.Blocks)-1]

	copied, err := a.EnsureWritable(child)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !copied {
		t.Fatal("expected EnsureWritable to trigger a copy since the block is shared (refcount 2)")
	}
	if child.Blocks[len(child.Blocks)-1] == lastBlockBeforeCOW {
		t.Fatal("expected child's last block to be a NEW block id after copy-on-write")
	}
	// parent's block should be untouched
	if parent.Blocks[len(parent.Blocks)-1] != lastBlockBeforeCOW {
		t.Fatal("parent's block should not have changed")
	}
}

func TestEnsureWritableIsNoOpWhenBlockAlreadyExclusive(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	seq := a.NewSequence(1)
	a.AppendTokens(seq, 3)
	lastBlock := seq.Blocks[len(seq.Blocks)-1]
	copied, err := a.EnsureWritable(seq)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if copied {
		t.Fatal("expected no copy for an exclusively-owned block")
	}
	if seq.Blocks[len(seq.Blocks)-1] != lastBlock {
		t.Fatal("block id should be unchanged")
	}
}

func TestInternalFragmentationMatchesUnusedSlotsInLastBlock(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	seq := a.NewSequence(1)
	a.AppendTokens(seq, 9) // 3 blocks, last block has 1 token used, 3 unused
	if got := seq.InternalFragmentation(4); got != 3 {
		t.Fatalf("expected 3 unused slots, got %d", got)
	}
	a.AppendTokens(seq, 3) // now exactly 12 tokens, 3 full blocks, 0 fragmentation
	if got := seq.InternalFragmentation(4); got != 0 {
		t.Fatalf("expected 0 unused slots when exactly full, got %d", got)
	}
}

func TestFreeingOneForkedChildDoesNotFreeSharedBlocksStillUsedByOther(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	parent := a.NewSequence(1)
	a.AppendTokens(parent, 8) // 2 blocks
	child := a.Fork(parent, 2)
	freeBefore := a.FreeBlockCount()

	a.Free(child)
	if a.FreeBlockCount() != freeBefore {
		t.Fatalf("freeing child should not return blocks still referenced by parent; free count %d -> %d",
			freeBefore, a.FreeBlockCount())
	}
	a.Free(parent)
	if a.FreeBlockCount() != freeBefore+2 {
		t.Fatalf("freeing the last reference should return the blocks; got %d free, want %d",
			a.FreeBlockCount(), freeBefore+2)
	}
}

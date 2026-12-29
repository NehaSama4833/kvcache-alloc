// Package allocator implements a PagedAttention-style (vLLM) KV-cache block allocator: physical
// GPU memory for the KV cache is divided into fixed-size blocks, and each sequence's cache is a
// list of block IDs (a page table), not one contiguous region. This eliminates EXTERNAL
// fragmentation (no "hole too small to reuse" problem, since every block is the same size and any
// free block can satisfy any request) at the cost of INTERNAL fragmentation (a sequence's last
// block is usually only partially full). It also supports copy-on-write block sharing, which is
// what makes beam search / parallel sampling cheap in real vLLM: forked sequences share blocks by
// reference count until one of them actually writes a new token into a shared block.
package allocator

import "fmt"

// BlockAllocator owns a fixed pool of physical blocks, each holding BlockSize token-slots of KV
// cache. It tracks per-block reference counts so multiple sequences can share a block (CoW).
type BlockAllocator struct {
	BlockSize int
	NumBlocks int
	refCount  []int // refCount[i] == 0 means block i is free
	freeList  []int // stack of free block IDs, for O(1) allocation
}

// Sequence tracks one generation sequence's logical KV cache as a list of physical block IDs plus
// how many of the last block's slots are actually used (for fragmentation accounting).
type Sequence struct {
	ID            int
	Blocks        []int
	NumTokens     int
	Preempted     bool
	RecomputeCost int // how many tokens would need to be recomputed if preempted and resumed
}

func NewBlockAllocator(numBlocks, blockSize int) *BlockAllocator {
	free := make([]int, numBlocks)
	for i := range free {
		free[i] = numBlocks - 1 - i // push in reverse so block 0 pops first (deterministic, easier to reason about in tests)
	}
	return &BlockAllocator{
		BlockSize: blockSize,
		NumBlocks: numBlocks,
		refCount:  make([]int, numBlocks),
		freeList:  free,
	}
}

func (a *BlockAllocator) FreeBlockCount() int { return len(a.freeList) }

// blocksNeededFor returns how many blocks are needed to hold numTokens tokens.
func (a *BlockAllocator) blocksNeededFor(numTokens int) int {
	if numTokens == 0 {
		return 0
	}
	return (numTokens + a.BlockSize - 1) / a.BlockSize
}

// CanAllocate reports whether `extraBlocks` more physical blocks are currently free.
func (a *BlockAllocator) CanAllocate(extraBlocks int) bool {
	return len(a.freeList) >= extraBlocks
}

func (a *BlockAllocator) allocateOneBlock() (int, error) {
	n := len(a.freeList)
	if n == 0 {
		return -1, fmt.Errorf("allocator: out of physical blocks")
	}
	id := a.freeList[n-1]
	a.freeList = a.freeList[:n-1]
	a.refCount[id] = 1
	return id, nil
}

// NewSequence creates a fresh sequence with no blocks allocated yet.
func (a *BlockAllocator) NewSequence(id int) *Sequence {
	return &Sequence{ID: id}
}

// AppendTokens grows a sequence by numNewTokens, allocating new physical blocks only when the
// sequence's current last block is full (the actual vLLM allocation trigger: you don't allocate a
// whole new block until you've run out of room in the last one). Returns the number of NEW
// physical blocks allocated (0 if the growth fit entirely in already-allocated slack).
func (a *BlockAllocator) AppendTokens(seq *Sequence, numNewTokens int) (int, error) {
	if numNewTokens < 0 {
		return 0, fmt.Errorf("allocator: negative token count")
	}
	totalAfter := seq.NumTokens + numNewTokens
	blocksNeeded := a.blocksNeededFor(totalAfter)
	newBlocks := blocksNeeded - len(seq.Blocks)
	if newBlocks > 0 && !a.CanAllocate(newBlocks) {
		return 0, fmt.Errorf("allocator: need %d more blocks, only %d free", newBlocks, len(a.freeList))
	}
	allocated := 0
	for len(seq.Blocks) < blocksNeeded {
		id, err := a.allocateOneBlock()
		if err != nil {
			return allocated, err
		}
		seq.Blocks = append(seq.Blocks, id)
		allocated++
	}
	seq.NumTokens = totalAfter
	return allocated, nil
}

// Fork creates a new sequence that shares ALL of the parent's blocks via reference counting
// (no data is copied) -- this is the real mechanism that makes vLLM's parallel sampling / beam
// search cheap: N forked beams share the prompt's KV blocks until one of them diverges.
func (a *BlockAllocator) Fork(parent *Sequence, childID int) *Sequence {
	child := &Sequence{ID: childID, NumTokens: parent.NumTokens}
	child.Blocks = make([]int, len(parent.Blocks))
	copy(child.Blocks, parent.Blocks)
	for _, b := range parent.Blocks {
		a.refCount[b]++
	}
	return child
}

// EnsureWritable performs copy-on-write on the LAST block of seq if it is shared (refCount > 1):
// allocates a fresh block, "copies" the logical content (we track this via the byte count copied,
// not actual bytes, since this models the cache's block bookkeeping, not real tensor data), and
// rewrites seq's last block pointer to the new, now-exclusively-owned block. This must happen
// before writing a new token into a block that might be shared with another sequence (e.g. a
// sibling beam), otherwise the write would corrupt the other sequence's cache. Returns whether a
// copy actually happened (false if the block was already exclusively owned, the common case).
func (a *BlockAllocator) EnsureWritable(seq *Sequence) (bool, error) {
	if len(seq.Blocks) == 0 {
		return false, nil
	}
	lastIdx := len(seq.Blocks) - 1
	lastBlock := seq.Blocks[lastIdx]
	if a.refCount[lastBlock] <= 1 {
		return false, nil // exclusively owned already, no CoW needed
	}
	newBlock, err := a.allocateOneBlock()
	if err != nil {
		return false, err
	}
	// the new block "inherits" the old block's current content (copy), then the old block's
	// reference from this sequence is released.
	a.refCount[lastBlock]--
	seq.Blocks[lastIdx] = newBlock
	return true, nil
}

// Free releases every block owned by seq, decrementing each block's reference count and
// returning any block that reaches zero references back to the free list.
func (a *BlockAllocator) Free(seq *Sequence) {
	for _, b := range seq.Blocks {
		a.refCount[b]--
		if a.refCount[b] == 0 {
			a.freeList = append(a.freeList, b)
		} else if a.refCount[b] < 0 {
			panic(fmt.Sprintf("allocator: block %d refcount went negative", b))
		}
	}
	seq.Blocks = nil
	seq.NumTokens = 0
}

// InternalFragmentation returns, for a single sequence, the number of unused token-slots in its
// last allocated block (0 if the sequence has no blocks or its token count exactly fills its
// blocks). This is the real cost PagedAttention accepts in exchange for eliminating external
// fragmentation.
func (seq *Sequence) InternalFragmentation(blockSize int) int {
	if len(seq.Blocks) == 0 {
		return 0
	}
	used := seq.NumTokens % blockSize
	if used == 0 {
		return 0 // last block exactly full
	}
	return blockSize - used
}

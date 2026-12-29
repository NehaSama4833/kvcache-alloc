package allocator

import "testing"

func TestSchedulerAdmitsAndRunsASingleSequenceToCompletion(t *testing.T) {
	a := NewBlockAllocator(10, 4)
	s := NewScheduler(a)
	s.Submit(1, 2, 6) // prompt 2 tokens, total budget 6 tokens
	promptLens := map[int]int{1: 2}
	for i := 0; i < 10 && len(s.Finished) == 0; i++ {
		s.Step(promptLens)
	}
	if len(s.Finished) != 1 {
		t.Fatalf("expected sequence to finish, Running=%d Waiting=%d Finished=%d", len(s.Running), len(s.Waiting), len(s.Finished))
	}
	if s.Finished[0].NumTokens != 6 {
		t.Fatalf("expected finished sequence to have 6 tokens, got %d", s.Finished[0].NumTokens)
	}
}

func TestSchedulerDoesNotAdmitWhenPromptWouldNotFit(t *testing.T) {
	a := NewBlockAllocator(1, 4) // only 1 block = 4 slots total
	s := NewScheduler(a)
	s.Submit(1, 10, 10) // prompt needs 3 blocks, pool only has 1
	promptLens := map[int]int{1: 10}
	s.Step(promptLens)
	if len(s.Running) != 0 {
		t.Fatal("sequence should not have been admitted, it cannot fit")
	}
	if len(s.Waiting) != 1 {
		t.Fatal("sequence should remain in the waiting queue")
	}
}

func TestSchedulerPreemptsUnderMemoryPressureAndTracksRecomputeCost(t *testing.T) {
	// Small pool: enough for one sequence's prompt comfortably, but not for two sequences to
	// both grow to completion without contention.
	a := NewBlockAllocator(3, 4) // 3 blocks = 12 slots
	s := NewScheduler(a)
	s.Submit(1, 4, 12) // will eventually need 3 blocks on its own
	s.Submit(2, 4, 12)
	promptLens := map[int]int{1: 4, 2: 4}
	for i := 0; i < 30 && len(s.Finished) < 2; i++ {
		s.Step(promptLens)
	}
	if s.Preemptions == 0 {
		t.Fatal("expected at least one preemption under this memory pressure, got 0")
	}
	if len(s.Finished) != 2 {
		t.Fatalf("expected both sequences to eventually finish despite preemption, got %d finished", len(s.Finished))
	}
}

func TestUtilizationReflectsFractionOfBlocksInUse(t *testing.T) {
	a := NewBlockAllocator(4, 4)
	s := NewScheduler(a)
	seq := a.NewSequence(1)
	a.AppendTokens(seq, 8) // 2 of 4 blocks used
	s.Running = append(s.Running, seq)
	if got := s.Utilization(); got != 0.5 {
		t.Fatalf("expected utilization 0.5, got %f", got)
	}
}

package allocator_test

import (
	"sync"
	"testing"
	"time"

	"gpucache/allocator"
	"gpucache/device"
)

// TestConcurrentAccess exercises the allocator under concurrent access.
// Allocation/step transitions are serialized (as in a real framework, which
// drives step context from one place under the allocator's global lock), while
// many goroutines concurrently take snapshots and read stats to stress the
// locking. Run with -race to detect data races.
func TestConcurrentAccess(t *testing.T) {
	dev := device.New(device.Config{
		Name: "race", Capacity: 4 << 30,
		AllocLatency: time.Microsecond, FreeLatency: time.Microsecond,
	})
	a := allocator.NewCaching(dev, allocator.DefaultConfig())
	a.SetMaxEvents(0)

	const readers = 8
	const rounds = 60
	var wg sync.WaitGroup
	stop := make(chan struct{})

	// concurrent readers: snapshots + stats while allocation is happening
	for r := 0; r < readers; r++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					_ = a.TakeSnapshot("race", 0, 0)
					_ = a.Stats()
				}
			}
		}()
	}

	// serialized allocation workload (single producer, realistic step context)
	for r := 0; r < rounds; r++ {
		a.BeginStep(r)
		for k := 0; k < 4; k++ {
			size := uint64(256<<10 + (r%4)*256<<10)
			if _, err := a.Alloc("concurrent", size, k%4, r*10+k+1, allocator.ScopeStep); err != nil {
				t.Fatalf("alloc failed: %v", err)
			}
		}
		if r%3 == 0 {
			a.Pump(map[int]uint64{0: uint64(r*10 + 10)})
		}
		if err := a.EndStep(r); err != nil {
			t.Fatalf("end step failed: %v", err)
		}
	}

	close(stop)
	wg.Wait()

	// drain every stream with a completion point past any produced seq.
	done := map[int]uint64{}
	for s := 0; s < 4; s++ {
		done[s] = 1 << 40
	}
	a.Pump(done)
	st := a.Stats()
	if st.Allocated != 0 {
		t.Fatalf("expected zero live allocations, got %d", st.Allocated)
	}
	if st.PendingBytes != 0 {
		t.Fatalf("expected no pending bytes after full drain, got %d", st.PendingBytes)
	}
	assertLayout(t, a)
}

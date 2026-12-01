package allocator_test

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"gpucache/allocator"
	"gpucache/device"
)

func testDevice(cap uint64) *device.Device {
	return device.New(device.Config{
		Name: "test", Capacity: cap,
		AllocLatency: time.Microsecond, FreeLatency: time.Microsecond,
	})
}

// smallDeviceConfig scales segment sizes down so the default 256MiB/64MiB
// segments fit inside the tiny devices used by OOM/cap tests.
func smallDeviceConfig() allocator.Config {
	cfg := allocator.DefaultConfig()
	cfg.SmallSegmentSize = 16 << 20
	cfg.LargeSegmentSize = 16 << 20
	cfg.LargeSegmentGran = 4 << 20
	cfg.MaxCacheBytes = 0
	return cfg
}

// TestTilingNoOverlap: at every moment, blocks of each segment tile the
// segment exactly and blocks marked used never overlap.
func TestTilingNoOverlap(t *testing.T) {
	dev := testDevice(1 << 30)
	a := allocator.NewCaching(dev, allocator.DefaultConfig())
	a.BeginStep(0)
	h1, err := a.Alloc("a", 2<<20, 0, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	h2, err := a.Alloc("b", 3<<20, 1, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	h3, err := a.Alloc("c", 128<<10, 0, 2, allocator.ScopeStep)
	if err != nil {
		t.Fatal(err)
	}
	assertLayout(t, a)

	if err := a.Free(h2, 1, 2); err != nil {
		t.Fatal(err)
	}
	a.Pump(map[int]uint64{1: 2})
	assertLayout(t, a)

	// reuse h2's former block
	h4, err := a.Alloc("d", 1<<20, 1, 3, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	_ = h4
	assertLayout(t, a)

	if err := a.Free(h1, 0, 3); err != nil {
		t.Fatal(err)
	}
	_ = a.EndStep(0)
	a.Pump(map[int]uint64{0: 3, 1: 3})
	assertLayout(t, a)

	if h3.Addr == h1.Addr {
		t.Fatal("distinct allocations returned the same address")
	}
}

// assertLayout verifies the segment tiling and global disjointness invariants.
func assertLayout(t *testing.T, a *allocator.CachingAllocator) {
	t.Helper()
	snap := a.TakeSnapshot("test", 0, 0)
	var usedRanges [][2]uint64
	for _, seg := range snap.Segments {
		var covered uint64
		var next uint64
		first := true
		for _, b := range seg.Blocks {
			if first {
				if b.Addr != seg.Addr {
					t.Fatalf("segment @0x%x first block starts at 0x%x", seg.Addr, b.Addr)
				}
				next = b.Addr
				first = false
			}
			if b.Addr != next {
				t.Fatalf("gap/overlap in segment @0x%x at block 0x%x", seg.Addr, b.Addr)
			}
			next = b.Addr + b.Size
			covered += b.Size
			if b.State == "used" {
				usedRanges = append(usedRanges, [2]uint64{b.Addr, b.Addr + b.Size})
			}
		}
		if covered != seg.Size {
			t.Fatalf("segment @0x%x: blocks cover %d of %d bytes", seg.Addr, covered, seg.Size)
		}
	}
	for i := range usedRanges {
		for j := i + 1; j < len(usedRanges); j++ {
			x, y := usedRanges[i], usedRanges[j]
			if x[0] < y[1] && y[0] < x[1] {
				t.Fatalf("overlapping used blocks: [0x%x,0x%x) and [0x%x,0x%x)",
					x[0], x[1], y[0], y[1])
			}
		}
	}
}

// TestReuseHit: a freed-then-completed block is handed out again without a new
// device allocation.
func TestReuseHit(t *testing.T) {
	dev := testDevice(1 << 30)
	a := allocator.NewCaching(dev, allocator.DefaultConfig())

	h1, err := a.Alloc("x", 4<<20, 0, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	before := dev.Stats().AllocCalls
	if err := a.Free(h1, 0, 2); err != nil {
		t.Fatal(err)
	}
	a.Pump(map[int]uint64{0: 2})
	// while the block sits cached, the process still holds it from the device
	if idle := a.Stats(); idle.CacheOverhead < 4<<20 {
		t.Fatalf("cache overhead should be >=4MiB while block is cached, got %d", idle.CacheOverhead)
	}
	h2, err := a.Alloc("y", 4<<20, 0, 3, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	if h2.Addr != h1.Addr {
		t.Fatalf("expected reuse of 0x%x, got 0x%x", h1.Addr, h2.Addr)
	}
	if got := dev.Stats().AllocCalls; got != before {
		t.Fatalf("expected no new device alloc, calls went %d -> %d", before, got)
	}
	st := a.Stats()
	if st.ReuseHitRate < 0.5 {
		t.Fatalf("reuse hit rate too low: %.2f", st.ReuseHitRate)
	}
}

// TestPoolSegregation: requirement 2 - large blocks can never be eaten by
// small allocations, and vice versa.
func TestPoolSegregation(t *testing.T) {
	dev := testDevice(2 << 30)
	cfg := allocator.DefaultConfig()
	a := allocator.NewCaching(dev, cfg)

	// large allocation (> SmallMax=20MiB) -> large pool segment
	big, err := a.Alloc("weight", 64<<20, 0, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	// many small allocations -> must never carve into the large segment
	var smalls []allocator.Handle
	for i := 0; i < 30; i++ {
		h, err := a.Alloc("temp", 256<<10, 1, i+2, allocator.ScopePersistent)
		if err != nil {
			t.Fatal(err)
		}
		smalls = append(smalls, h)
	}
	snap := a.TakeSnapshot("test", 0, 0)
	bigSeg := findSegment(snap, big.Addr)
	if bigSeg == nil {
		t.Fatal("large segment missing")
	}
	if bigSeg.Pool != 1 {
		t.Fatal("large allocation landed in small pool")
	}
	for _, b := range bigSeg.Blocks {
		if b.State == "used" && b.Addr != big.Addr {
			t.Fatalf("small allocation %d leaked into large segment 0x%x", b.AllocID, bigSeg.Addr)
		}
	}

	// after freeing the big block and completing its event, a small alloc
	// still must not take the large block
	if err := a.Free(big, 0, 2); err != nil {
		t.Fatal(err)
	}
	a.Pump(map[int]uint64{0: 2})
	h, err := a.Alloc("tiny", 128<<10, 0, 3, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	if h.Addr >= bigSeg.Addr && h.Addr < bigSeg.Addr+bigSeg.Size {
		t.Fatal("small allocation consumed a large-pool block")
	}
}

func findSegment(s *allocator.Snapshot, addr uint64) *allocator.SegmentView {
	for i := range s.Segments {
		seg := &s.Segments[i]
		if addr >= seg.Addr && addr < seg.Addr+seg.Size {
			return seg
		}
	}
	return nil
}

// TestCrossStreamGating: requirement 3 - a block freed on stream 1 cannot be
// reused on stream 2 until stream 1's event fires; same stream reuses at once.
func TestCrossStreamGating(t *testing.T) {
	dev := testDevice(1 << 30)
	a := allocator.NewCaching(dev, allocator.DefaultConfig())

	h, err := a.Alloc("buf", 2<<20, 0, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Free(h, 0, 5); err != nil { // pending on stream 0 seq 5
		t.Fatal(err)
	}
	// stream 1 tries to grab memory while stream 0's event is incomplete:
	// it must NOT get the pending block.
	h2, err := a.Alloc("other", 2<<20, 1, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	if h2.Addr == h.Addr {
		t.Fatal("cross-stream reuse happened before the source stream completed")
	}
	// same stream can reuse the pending block immediately
	h3, err := a.Alloc("same", 2<<20, 0, 6, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	if h3.Addr != h.Addr {
		t.Fatal("same-stream pending block was not reused immediately")
	}
	// now stream 0 completes; no panic, layout stays valid
	a.Pump(map[int]uint64{0: 6, 1: 1})
	assertLayout(t, a)
}

// TestOOMReclaimAndSnapshot: requirement 4 + 7 - when the device is full, the
// allocator first returns whole idle segments and retries; a real OOM carries
// a detailed snapshot with the largest free block and fragmentation hotspot.
func TestOOMReclaimAndSnapshot(t *testing.T) {
	dir := t.TempDir()
	dev := testDevice(64 << 20)
	cfg := smallDeviceConfig()
	cfg.SnapshotDir = dir
	a := allocator.NewCaching(dev, cfg)

	// fill the card, then free everything so segments sit cached
	var hs []allocator.Handle
	for i := 0; i < 3; i++ {
		h, err := a.Alloc("filler", 16<<20, 0, i+1, allocator.ScopePersistent)
		if err != nil {
			t.Fatal(err)
		}
		hs = append(hs, h)
	}
	for i, h := range hs {
		if err := a.Free(h, 0, i+10); err != nil {
			t.Fatal(err)
		}
	}
	a.Pump(map[int]uint64{0: 99})
	if dev.Stats().FreeCalls != 0 {
		t.Fatal("cached segments should not be returned eagerly")
	}

	// a big request that no cached block fits forces reclaim + retry
	big, err := a.Alloc("big", 40<<20, 0, 100, allocator.ScopePersistent)
	if err != nil {
		t.Fatalf("reclaim retry should have succeeded: %v", err)
	}
	if dev.Stats().FreeCalls == 0 {
		t.Fatal("expected whole segments to be returned during reclaim")
	}
	_ = big

	// exhaust for real and demand more -> OOM with snapshot
	_, err = a.Alloc("oom", 64<<20, 1, 1, allocator.ScopePersistent)
	if err == nil {
		t.Fatal("expected OOM error")
	}
	var oom *allocator.OOMError
	if !asOOM(err, &oom) {
		t.Fatalf("expected *OOMError, got %T: %v", err, err)
	}
	if oom.Snapshot == nil || len(oom.Snapshot.Segments) == 0 {
		t.Fatal("OOM error must carry a full snapshot")
	}
	if oom.Snapshot.MaxContiguousFree > oom.Snapshot.Reserved {
		t.Fatal("snapshot max free block larger than reserved memory")
	}
	matches, _ := filepath.Glob(filepath.Join(dir, "oom-snapshot-*.json"))
	if len(matches) == 0 {
		t.Fatalf("no snapshot file exported to %s", dir)
	}
	for _, m := range matches {
		if info, err := os.Stat(m); err != nil || info.Size() == 0 {
			t.Fatalf("snapshot %s missing or empty", m)
		}
	}
}

func asOOM(err error, target **allocator.OOMError) bool {
	for err != nil {
		if o, ok := err.(*allocator.OOMError); ok {
			*target = o
			return true
		}
		type unwrapper interface{ Unwrap() error }
		u, ok := err.(unwrapper)
		if !ok {
			return false
		}
		err = u.Unwrap()
	}
	return false
}

// TestProcessCap: requirement 5 - the per-process cap triggers OOM even though
// the physical card still has room, and the error names the cap.
func TestProcessCap(t *testing.T) {
	dev := testDevice(4 << 30) // card has 4 GiB
	cfg := smallDeviceConfig()
	cfg.ProcessCap = 64 << 20 // process limited to 64 MiB
	a := allocator.NewCaching(dev, cfg)

	h, err := a.Alloc("ok", 32<<20, 0, 1, allocator.ScopePersistent)
	if err != nil {
		t.Fatal(err)
	}
	_, err = a.Alloc("over", 64<<20, 0, 2, allocator.ScopePersistent)
	if err == nil {
		t.Fatal("cap violation should fail")
	}
	var oom *allocator.OOMError
	if !asOOM(err, &oom) || oom.ProcessCap != 64<<20 {
		t.Fatalf("error should mention process cap: %v", err)
	}
	if dev.Stats().Reserved > 64<<20 {
		t.Fatal("process reserved more than its cap")
	}
	// freeing the held block lets the process allocate again
	if err := a.Free(h, 0, 3); err != nil {
		t.Fatal(err)
	}
	a.Pump(map[int]uint64{0: 3})
	if _, err := a.Alloc("again", 48<<20, 0, 4, allocator.ScopePersistent); err != nil {
		t.Fatalf("expected success after freeing below cap: %v", err)
	}
}

// TestStepArena: requirement 6 - step-scoped allocs are reclaimed in one bulk
// operation at EndStep and become reusable in the next step.
func TestStepArena(t *testing.T) {
	dev := testDevice(1 << 30)
	a := allocator.NewCaching(dev, allocator.DefaultConfig())

	var stepAddrs []uint64
	for step := 0; step < 3; step++ {
		a.BeginStep(step)
		var hs []allocator.Handle
		for i := 0; i < 8; i++ {
			h, err := a.Alloc("step-temp", 512<<10, 0, step*100+i+1, allocator.ScopeStep)
			if err != nil {
				t.Fatal(err)
			}
			hs = append(hs, h)
			stepAddrs = append(stepAddrs, h.Addr)
		}
		// one persistent allocation per step must stay alive across EndStep
		p, err := a.Alloc("persist", 1<<20, 1, 1, allocator.ScopePersistent)
		if err != nil {
			t.Fatal(err)
		}
		if err := a.EndStep(step); err != nil {
			t.Fatal(err)
		}
		a.Pump(map[int]uint64{0: uint64(step*100 + 100), 1: 1})
		st := a.Stats()
		if st.Allocated < p.Size {
			t.Fatalf("step %d: persistent alloc lost during arena reclaim", step)
		}
	}
	st := a.Stats()
	if st.ArenaBulkFrees < 24 {
		t.Fatalf("expected >=24 arena bulk frees, got %d", st.ArenaBulkFrees)
	}
	// device allocation count must stay small: arena segments are reused
	if st.DeviceAllocs > 6 {
		t.Fatalf("arena not reused across steps: %d device allocs", st.DeviceAllocs)
	}
	assertLayout(t, a)
}

// TestCoalescing: adjacent freed blocks merge back into one big free block.
func TestCoalescing(t *testing.T) {
	dev := testDevice(1 << 30)
	cfg := allocator.DefaultConfig()
	cfg.SmallSegmentSize = 8 << 20 // force the four 1MiB blocks into one segment
	a := allocator.NewCaching(dev, cfg)
	var hs []allocator.Handle
	for i := 0; i < 4; i++ {
		h, err := a.Alloc("c", 1<<20, 0, i+1, allocator.ScopePersistent)
		if err != nil {
			t.Fatal(err)
		}
		hs = append(hs, h)
	}
	for i, h := range hs {
		if err := a.Free(h, 0, i+10); err != nil {
			t.Fatal(err)
		}
	}
	a.Pump(map[int]uint64{0: 99})
	big, err := a.Alloc("big", 4<<20, 0, 100, allocator.ScopePersistent)
	if err != nil {
		t.Fatalf("coalesced block should satisfy 4MiB request: %v", err)
	}
	_ = big
	st := a.Stats()
	if st.ExternalFrag > 0.01 && st.Cached > 0 {
		t.Fatalf("fragmentation remains after coalesce: %.2f", st.ExternalFrag)
	}
}

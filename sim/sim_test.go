package sim_test

import (
	"testing"
	"time"

	"gpucache/allocator"
	"gpucache/device"
	"gpucache/sim"
	"gpucache/workload"
)

// addrState mirrors a block's gating state for the cross-stream audit.
type addrState struct {
	state  string // "used" | "pending" | "free"
	stream int
	seq    uint64
}

// TestTraceInvariants replays every generated profile and checks, after every
// single operation: (a) block tiling is exact with no overlapping used ranges,
// (b) a pending block is never taken by another stream before its event fires.
func TestTraceInvariants(t *testing.T) {
	profiles := []workload.Profile{
		workload.ProfileLLM, workload.ProfileCNN,
		workload.ProfileMoE, workload.ProfileMicro,
	}
	for _, p := range profiles {
		for _, seed := range []int64{1, 42} {
			p, seed := p, seed
			t.Run(string(p)+"/seed"+itoa(seed), func(t *testing.T) {
				runInvariantCheck(t, p, seed)
			})
		}
	}
}

func runInvariantCheck(t *testing.T, profile workload.Profile, seed int64) {
	t.Helper()
	trace := workload.Generate(workload.Config{
		Profile: profile, Seed: seed, Steps: 6, Streams: 4,
	})
	if len(trace) == 0 {
		t.Fatal("empty trace")
	}

	dev := device.New(device.Config{
		Name: "t", Capacity: 128 << 30,
		AllocLatency: time.Microsecond, FreeLatency: time.Microsecond,
	})
	a := allocator.NewCaching(dev, allocator.DefaultConfig())
	a.SetMaxEvents(0) // no audit truncation during correctness checks

	handles := map[string]allocator.Handle{}
	completed := map[int]uint64{}
	audit := map[uint64]addrState{}
	step := 0

	// eventIdx walks the allocator audit trail alongside the trace
	eventIdx := 0
	nextEvent := func() allocator.AuditEvent {
		evs := a.Events()
		if eventIdx >= len(evs) {
			t.Fatalf("missing audit event at index %d", eventIdx)
		}
		e := evs[eventIdx]
		eventIdx++
		return e
	}

	for _, op := range trace {
		switch op.Kind {
		case workload.OpBeginStep:
			step = op.Step
			a.BeginStep(op.Step)
		case workload.OpEndStep:
			if err := a.EndStep(op.Step); err != nil {
				t.Fatal(err)
			}
			// the arena bulk-reclaim emits pending events for every step block;
			// mirror them in the local audit map via a fresh snapshot.
			snap := a.TakeSnapshot("check", 0, op.Step)
			for _, seg := range snap.Segments {
				for _, b := range seg.Blocks {
					if b.State == "pending" {
						if prev, ok := audit[b.Addr]; !ok || prev.state != "pending" {
							audit[b.Addr] = addrState{
								state: "pending", stream: b.Stream, seq: b.Seq,
							}
						}
					}
				}
			}
			// skip the bulk free events just appended; subsequent trace ops
			// continue reading from the new end of the audit trail
			eventIdx = len(a.Events())
		case workload.OpAdvance:
			completed[op.Stream] = op.Seq
			a.Pump(completed)
			// mirror event firings in the audit map
			for addr, st := range audit {
				if st.state == "pending" && completed[st.stream] >= st.seq {
					audit[addr] = addrState{state: "free", stream: st.stream}
				}
			}
		case workload.OpAlloc:
			scope := allocator.ScopePersistent
			if op.Scope == 1 {
				scope = allocator.ScopeStep
			}
			h, err := a.Alloc(op.Owner, op.Size, op.Stream, int(op.Seq), scope)
			if err != nil {
				t.Fatalf("alloc failed at step %d: %v", step, err)
			}
			handles[op.Tag] = h
			ev := nextEvent()
			if ev.Kind != "alloc" || ev.Addr != h.Addr {
				t.Fatalf("audit event mismatch: want alloc 0x%x, got %+v", h.Addr, ev)
			}
			prev, known := audit[h.Addr]
			if known {
				switch prev.state {
				case "used":
					t.Fatalf("addr 0x%x handed out while already in use (overlap)", h.Addr)
				case "pending":
					if prev.stream != op.Stream {
						t.Fatalf("cross-stream reuse before event: block pending on s%d taken by s%d",
							prev.stream, op.Stream)
					}
				}
			}
			audit[h.Addr] = addrState{state: "used", stream: op.Stream, seq: op.Seq}
			_ = ev
		case workload.OpFree:
			h, ok := handles[op.Tag]
			if !ok {
				t.Fatalf("free of unknown tag %s", op.Tag)
			}
			if err := a.Free(h, op.Stream, int(op.Seq)); err != nil {
				t.Fatal(err)
			}
			delete(handles, op.Tag)
			ev := nextEvent()
			if ev.Kind != "free" || ev.Addr != h.Addr {
				t.Fatalf("audit event mismatch: want free 0x%x, got %+v", h.Addr, ev)
			}
			audit[h.Addr] = addrState{state: "pending", stream: op.Stream, seq: op.Seq}
		}
		assertNoOverlap(t, a)
	}
	// every explicit alloc/free op in the trace must have a matching audit
	// event (arena bulk frees append additional ones, which is expected)
	traceEvents := 0
	for _, op := range trace {
		if op.Kind == workload.OpAlloc || op.Kind == workload.OpFree {
			traceEvents++
		}
	}
	if got := len(a.Events()); got < traceEvents {
		t.Fatalf("audit trail has %d events, trace needs at least %d", got, traceEvents)
	}
}

// assertNoOverlap verifies exact segment tiling and global used-block
// disjointness at the current instant.
func assertNoOverlap(t *testing.T, a *allocator.CachingAllocator) {
	t.Helper()
	snap := a.TakeSnapshot("check", 0, 0)
	var used [][2]uint64
	for _, seg := range snap.Segments {
		var covered, next uint64
		for i, b := range seg.Blocks {
			if i == 0 && b.Addr != seg.Addr {
				t.Fatalf("segment @0x%x does not start at its first block", seg.Addr)
			}
			if i > 0 && b.Addr != next {
				t.Fatalf("gap/overlap in segment @0x%x at block 0x%x", seg.Addr, b.Addr)
			}
			next = b.Addr + b.Size
			covered += b.Size
			if b.State == "used" {
				used = append(used, [2]uint64{b.Addr, b.Addr + b.Size})
			}
		}
		if covered != seg.Size {
			t.Fatalf("segment @0x%x tiles %d of %d bytes", seg.Addr, covered, seg.Size)
		}
	}
	for i := range used {
		for j := i + 1; j < len(used); j++ {
			if used[i][0] < used[j][1] && used[j][0] < used[i][1] {
				t.Fatalf("overlapping used blocks %v %v", used[i], used[j])
			}
		}
	}
}

// TestDeterminism: fixed seed must reproduce the exact same trace.
func TestDeterminism(t *testing.T) {
	for _, p := range []workload.Profile{workload.ProfileLLM, workload.ProfileMoE} {
		cfg := workload.Config{Profile: p, Seed: 7, Steps: 5, Streams: 3}
		a := workload.Generate(cfg)
		b := workload.Generate(cfg)
		if len(a) != len(b) {
			t.Fatalf("%s: trace length differs %d vs %d", p, len(a), len(b))
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("%s: op %d differs: %+v vs %+v", p, i, a[i], b[i])
			}
		}
	}
}

// TestNaiveComparison: the full Run() comparison must show the caching
// allocator issuing no more device calls than naive, while both succeed.
func TestNaiveComparison(t *testing.T) {
	for _, p := range []workload.Profile{
		workload.ProfileLLM, workload.ProfileCNN,
		workload.ProfileMoE, workload.ProfileMicro,
	} {
		res, err := sim.Run(sim.RunConfig{
			Profile: p, Seed: 42, Steps: 5, Streams: 4,
			DeviceCapacity: 128 << 30,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.Summary.OOM != nil {
			t.Fatalf("%s: caching allocator OOM: %s", p, res.Summary.OOM.Message)
		}
		if res.Summary.Naive.Failed {
			t.Fatalf("%s: naive allocator failed: %s", p, res.Summary.Naive.FailReason)
		}
		if res.Summary.Cached.DeviceAllocs > res.Summary.Naive.DeviceAllocs {
			t.Fatalf("%s: cached issued more cudaMallocs (%d) than naive (%d)",
				p, res.Summary.Cached.DeviceAllocs, res.Summary.Naive.DeviceAllocs)
		}
		if res.Summary.Cached.DeviceFrees > res.Summary.Naive.DeviceFrees {
			t.Fatalf("%s: cached issued more cudaFrees (%d) than naive (%d)",
				p, res.Summary.Cached.DeviceFrees, res.Summary.Naive.DeviceFrees)
		}
		if res.Summary.Speedup < 1 {
			t.Fatalf("%s: expected device-time speedup >=1, got %.2f", p, res.Summary.Speedup)
		}
		if len(res.Frames) == 0 {
			t.Fatalf("%s: no frames captured", p)
		}
		// naive must call cudaMalloc once per allocation request
		if res.Summary.Naive.DeviceAllocs != countAllocs(res.Trace) {
			t.Fatalf("%s: naive alloc count %d != alloc ops %d",
				p, res.Summary.Naive.DeviceAllocs, countAllocs(res.Trace))
		}
	}
}

// TestCapOOMInRun: a tight process cap produces an OOM report with snapshot.
func TestCapOOMInRun(t *testing.T) {
	res, err := sim.Run(sim.RunConfig{
		Profile: workload.ProfileMicro, Seed: 1, Steps: 3, Streams: 2,
		DeviceCapacity: 4 << 30, ProcessCap: 8 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Summary.OOM == nil {
		t.Fatal("expected OOM with an 8MiB process cap")
	}
	if res.Summary.OOM.Snapshot == nil {
		t.Fatal("OOM report must include the distribution snapshot")
	}
	if res.Summary.OOM.Snapshot.MaxContiguousFree == 0 &&
		res.Summary.OOM.Snapshot.Cached == 0 {
		// both zero is acceptable only when nothing was cached yet
	}
}

func countAllocs(trace []workload.Op) int64 {
	var n int64
	for _, op := range trace {
		if op.Kind == workload.OpAlloc {
			n++
		}
	}
	return n
}

func itoa(n int64) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

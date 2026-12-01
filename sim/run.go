// Package sim replays a generated workload trace against allocators,
// collects per-operation frames for the web UI, and compares the caching
// allocator against the naive baseline.
package sim

import (
	"fmt"

	"gpucache/allocator"
	"gpucache/device"
	"gpucache/workload"
)

// Frame is the UI-facing state at one sampled operation. Segment blocks are
// trimmed to the fields the page needs so a multi-hundred-frame response stays
// small enough for snappy browser loading.
type Frame struct {
	Index    int                        `json:"index"`
	Step     int                        `json:"step"`
	OpDesc   string                     `json:"op_desc"`
	Stream   int                        `json:"stream"`
	Stats    allocator.Stats            `json:"stats"`
	Segments []allocator.SegmentView    `json:"segments"`
	Hotspot  *allocator.FragmentHotspot `json:"hotspot,omitempty"`
}

// trimFrame drops block fields that the visualization never reads.
func trimFrame(f Frame) Frame {
	for i := range f.Segments {
		for j := range f.Segments[i].Blocks {
			f.Segments[i].Blocks[j].AllocID = 0
			f.Segments[i].Blocks[j].Seq = 0
		}
	}
	return f
}

// Summary is the end-of-run comparison.
type Summary struct {
	Profile        string     `json:"profile"`
	Seed           int64      `json:"seed"`
	Steps          int        `json:"steps"`
	Streams        int        `json:"streams"`
	OpCount        int        `json:"op_count"`
	Cached         Side       `json:"cached"`
	Naive          Side       `json:"naive"`
	AllocCallRatio float64    `json:"alloc_call_ratio"`
	FreeCallRatio  float64    `json:"free_call_ratio"`
	Speedup        float64    `json:"speedup"` // naive device time / cached device time
	PeakSavingPct  float64    `json:"peak_saving_pct"`
	EndHoldRatio   float64    `json:"end_hold_ratio"` // cached/naive memory still held at end
	OOM            *OOMReport `json:"oom,omitempty"`
}

// Side is one allocator's final numbers.
type Side struct {
	DeviceAllocs     int64   `json:"device_allocs"`
	DeviceFrees      int64   `json:"device_frees"`
	DeviceTimeNS     uint64  `json:"device_time_ns"`
	PeakReserved     uint64  `json:"peak_reserved"`
	EndReserved      uint64  `json:"end_reserved"` // still held when the trace ends
	ReuseHitRate     float64 `json:"reuse_hit_rate"`
	CacheOverhead    uint64  `json:"cache_overhead"`
	ExternalFrag     float64 `json:"external_frag"`
	IntraFrag        float64 `json:"intra_frag"`
	InterSegmentFree uint64  `json:"inter_segment_free"`
	Failed           bool    `json:"failed"`
	FailReason       string  `json:"fail_reason,omitempty"`
}

// OOMReport captures a failure and its snapshot.
type OOMReport struct {
	Allocator string              `json:"allocator"`
	OpIndex   int                 `json:"op_index"`
	Step      int                 `json:"step"`
	Message   string              `json:"message"`
	Snapshot  *allocator.Snapshot `json:"snapshot,omitempty"`
}

// RunConfig controls a simulation run.
type RunConfig struct {
	Profile        workload.Profile
	Seed           int64
	Steps          int
	Streams        int
	DeviceCapacity uint64
	ProcessCap     uint64
	AllocLatencyNS int64
	FreeLatencyNS  int64
	RealSleep      bool
	SnapshotDir    string
	MaxCacheBytes  uint64
	MaxFrames      int
}

// Result is everything the UI and tests need from one run.
type Result struct {
	Config  RunConfig     `json:"-"`
	Trace   []workload.Op `json:"-"`
	Frames  []Frame       `json:"frames"`
	Summary Summary       `json:"summary"`
	// Events are the caching allocator's audit trail for correctness checks.
	Events []allocator.AuditEvent `json:"-"`
}

const defaultMaxFrames = 350

// Run executes the trace twice: once with the caching allocator, once naive.
func Run(rc RunConfig) (*Result, error) {
	if rc.DeviceCapacity == 0 {
		rc.DeviceCapacity = 8 << 30
	}
	if rc.AllocLatencyNS == 0 {
		rc.AllocLatencyNS = 2_000_000
	}
	if rc.FreeLatencyNS == 0 {
		rc.FreeLatencyNS = 1_000_000
	}
	if rc.MaxFrames == 0 {
		rc.MaxFrames = defaultMaxFrames
	}

	trace := workload.Generate(workload.Config{
		Profile: rc.Profile, Seed: rc.Seed,
		Steps: rc.Steps, Streams: rc.Streams,
	})

	res := &Result{Config: rc, Trace: trace}

	// --- caching allocator run ---
	devCfg := device.Config{
		Name: "GPU0-cached", Capacity: rc.DeviceCapacity,
		AllocLatency: dur(rc.AllocLatencyNS), FreeLatency: dur(rc.FreeLatencyNS),
		RealSleep: rc.RealSleep,
	}
	cdev := device.New(devCfg)
	ccfg := allocator.DefaultConfig()
	ccfg.ProcessCap = rc.ProcessCap
	ccfg.MaxCacheBytes = rc.MaxCacheBytes
	ccfg.SnapshotDir = rc.SnapshotDir
	calloc := allocator.NewCaching(cdev, ccfg)

	oom := replay(calloc, trace, rc, res, true)
	cstats := calloc.Stats()
	res.Events = calloc.Events()
	if oom != nil {
		res.Summary.OOM = oom
	}
	res.Summary.Cached = Side{
		DeviceAllocs: cstats.DeviceAllocs, DeviceFrees: cstats.DeviceFrees,
		DeviceTimeNS: cstats.DeviceTimeNS, PeakReserved: cstats.PeakReserved,
		EndReserved:  cstats.Reserved,
		ReuseHitRate: cstats.ReuseHitRate, CacheOverhead: cstats.CacheOverhead,
		ExternalFrag: cstats.ExternalFrag, IntraFrag: cstats.IntraFrag,
		InterSegmentFree: cstats.InterSegmentFree,
		Failed:           oom != nil,
		FailReason:       failReason(oom),
	}

	// --- naive baseline run (always runs; expected to succeed if cached did) ---
	ndev := device.New(device.Config{
		Name: "GPU0-naive", Capacity: rc.DeviceCapacity,
		AllocLatency: dur(rc.AllocLatencyNS), FreeLatency: dur(rc.FreeLatencyNS),
		RealSleep: rc.RealSleep,
	})
	naive := allocator.NewNaive(ndev, rc.ProcessCap)
	noom := replay(naive, trace, rc, nil, false)
	nstats := naive.Stats()
	res.Summary.Naive = Side{
		DeviceAllocs: nstats.DeviceAllocs, DeviceFrees: nstats.DeviceFrees,
		DeviceTimeNS: nstats.DeviceTimeNS, PeakReserved: nstats.PeakReserved,
		EndReserved: nstats.Reserved,
		Failed:      noom != nil, FailReason: failReason(noom),
	}

	res.Summary.Profile = string(rc.Profile)
	res.Summary.Seed = rc.Seed
	res.Summary.Steps = rc.Steps
	res.Summary.Streams = rc.Streams
	res.Summary.OpCount = len(trace)

	if nstats.DeviceAllocs > 0 {
		res.Summary.AllocCallRatio = float64(cstats.DeviceAllocs) / float64(nstats.DeviceAllocs)
	}
	if nstats.DeviceFrees > 0 {
		res.Summary.FreeCallRatio = float64(cstats.DeviceFrees) / float64(nstats.DeviceFrees)
	}
	if cstats.DeviceTimeNS > 0 {
		res.Summary.Speedup = float64(nstats.DeviceTimeNS) / float64(cstats.DeviceTimeNS)
	}
	if nstats.PeakReserved > 0 {
		res.Summary.PeakSavingPct = (1 - float64(cstats.PeakReserved)/float64(nstats.PeakReserved)) * 100
	}
	// end-of-run retained memory: the cached allocator legitimately keeps idle
	// blocks for reuse, so this is usually a negative "saving" by design.
	if nstats.Reserved > 0 {
		res.Summary.EndHoldRatio = float64(cstats.Reserved) / float64(nstats.Reserved)
	}
	return res, nil
}

func failReason(o *OOMReport) string {
	if o == nil {
		return ""
	}
	return o.Message
}

func dur(ns int64) (d duration) { return durationFromNS(ns) }

// replay drives one allocator through the trace. When collect is true frames
// are sampled into res. It returns an OOM report if the run failed.
func replay(a allocator.Allocator, trace []workload.Op, rc RunConfig, res *Result, collect bool) *OOMReport {
	handles := map[string]allocator.Handle{}
	completed := map[int]uint64{}
	step := 0

	// sample at most rc.MaxFrames frames, always including the final op
	frameEvery := 1
	if collect && rc.MaxFrames > 0 && len(trace) > rc.MaxFrames {
		frameEvery = (len(trace) + rc.MaxFrames - 1) / rc.MaxFrames
	}

	for i, op := range trace {
		var err error
		desc := describe(op)
		switch op.Kind {
		case workload.OpBeginStep:
			step = op.Step
			a.BeginStep(op.Step)
		case workload.OpEndStep:
			err = a.EndStep(op.Step)
		case workload.OpAdvance:
			completed[op.Stream] = op.Seq
			a.Pump(completed)
		case workload.OpAlloc:
			scope := allocator.ScopePersistent
			if op.Scope == 1 {
				scope = allocator.ScopeStep
			}
			var h allocator.Handle
			h, err = a.Alloc(op.Owner, op.Size, op.Stream, int(op.Seq), scope)
			if err == nil {
				handles[op.Tag] = h
			}
		case workload.OpFree:
			h, ok := handles[op.Tag]
			if ok {
				err = a.Free(h, op.Stream, int(op.Seq))
				if err == nil {
					delete(handles, op.Tag)
				}
			}
		}
		if err != nil {
			return makeOOM(a, err, i, step)
		}
		if collect && (i%frameEvery == 0 || i == len(trace)-1) {
			res.Frames = append(res.Frames, trimFrame(captureFrame(a, i, step, desc, op.Stream)))
		}
	}
	return nil
}

func makeOOM(a allocator.Allocator, err error, idx, step int) *OOMReport {
	rep := &OOMReport{OpIndex: idx, Step: step, Message: err.Error()}
	if ca, ok := a.(*allocator.CachingAllocator); ok {
		rep.Allocator = "caching"
		rep.Snapshot = ca.LastSnapshot()
	} else {
		rep.Allocator = "naive"
	}
	return rep
}

func captureFrame(a allocator.Allocator, idx, step int, desc string, stream int) Frame {
	st := a.Stats()
	f := Frame{Index: idx, Step: step, OpDesc: desc, Stream: stream, Stats: st}
	if ca, ok := a.(*allocator.CachingAllocator); ok {
		snap := ca.TakeSnapshot("frame", 0, step)
		f.Segments = snap.Segments
		f.Hotspot = snap.Hotspot
	}
	return f
}

func describe(op workload.Op) string {
	switch op.Kind {
	case workload.OpBeginStep:
		return fmt.Sprintf("begin step %d", op.Step)
	case workload.OpEndStep:
		return fmt.Sprintf("end step %d (arena reclaim)", op.Step)
	case workload.OpAdvance:
		return fmt.Sprintf("stream %d seq %d completes", op.Stream, op.Seq)
	case workload.OpAlloc:
		scope := "persistent"
		if op.Scope == 1 {
			scope = "step"
		}
		return fmt.Sprintf("alloc %s (%s, s%d#%d) %s",
			op.Owner, scope, op.Stream, op.Seq, allocator.HumanBytes(op.Size))
	case workload.OpFree:
		return fmt.Sprintf("free %s (s%d#%d) %s",
			op.Owner, op.Stream, op.Seq, allocator.HumanBytes(op.Size))
	default:
		return "?"
	}
}

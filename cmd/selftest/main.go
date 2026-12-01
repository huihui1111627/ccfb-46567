// Command selftest runs every workload profile against both allocators,
// verifies the overlap and cross-stream invariants, and prints the device-call
// and peak-memory comparison against the naive baseline.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"gpucache/allocator"
	"gpucache/device"
	"gpucache/sim"
	"gpucache/workload"
)

func main() {
	seed := flag.Int64("seed", 42, "fixed RNG seed for trace generation")
	steps := flag.Int("steps", 8, "training steps per profile")
	streams := flag.Int("streams", 4, "parallel CUDA streams")
	capGiB := flag.Int("capacity", 128, "simulated device capacity in GiB")
	procCap := flag.Int("process-cap", 0, "per-process cap in MiB (0 = unlimited)")
	outDir := flag.String("out", "runs", "directory for run JSON files")
	snapDir := flag.String("snapshots", "snapshots", "directory for OOM snapshots")
	flag.Parse()

	fmt.Println("=== GPU caching allocator self-test ===")
	fmt.Printf("seed=%d steps=%d streams=%d device=%dGiB\n\n",
		*seed, *steps, *streams, *capGiB)

	failures := 0
	var summaries []sim.Summary

	for _, p := range workload.Profiles {
		res, err := sim.Run(sim.RunConfig{
			Profile:        p,
			Seed:           *seed,
			Steps:          *steps,
			Streams:        *streams,
			DeviceCapacity: uint64(*capGiB) << 30,
			ProcessCap:     uint64(*procCap) << 20,
			SnapshotDir:    *snapDir,
		})
		if err != nil {
			fmt.Printf("[%s] run error: %v\n", p, err)
			failures++
			continue
		}

		ok := verifyInvariants(p, res)
		if !ok {
			failures++
		}
		printSummary(res, ok)
		summaries = append(summaries, res.Summary)

		if err := writeRunJSON(*outDir, string(p), res); err != nil {
			fmt.Printf("  warning: could not write run json: %v\n", err)
		}
	}

	if failures > 0 {
		fmt.Printf("\nSELF-TEST FAILED: %d profile(s) violated invariants\n", failures)
		os.Exit(1)
	}
	fmt.Println("\nAll invariant checks passed. Run JSON written to ./runs/")
}

func verifyInvariants(p workload.Profile, res *sim.Result) bool {
	// Re-run the trace directly so we can inspect every intermediate state.
	trace := res.Trace
	dev := device.New(device.Config{
		Name: "verify", Capacity: res.Config.DeviceCapacity,
		AllocLatency: time.Microsecond, FreeLatency: time.Microsecond,
	})
	a := allocator.NewCaching(dev, allocator.DefaultConfig())
	a.SetMaxEvents(0)

	handles := map[string]allocator.Handle{}
	completed := map[int]uint64{}
	audit := map[uint64]struct {
		state  string
		stream int
		seq    uint64
	}{}

	for _, op := range trace {
		switch op.Kind {
		case workload.OpBeginStep:
			a.BeginStep(op.Step)
		case workload.OpEndStep:
			if err := a.EndStep(op.Step); err != nil {
				fmt.Printf("[%s] EndStep error: %v\n", p, err)
				return false
			}
			snap := a.TakeSnapshot("verify", 0, op.Step)
			for _, seg := range snap.Segments {
				for _, b := range seg.Blocks {
					if b.State == "pending" {
						audit[b.Addr] = struct {
							state  string
							stream int
							seq    uint64
						}{"pending", b.Stream, b.Seq}
					}
				}
			}
		case workload.OpAdvance:
			completed[op.Stream] = op.Seq
			a.Pump(completed)
			for addr, st := range audit {
				if st.state == "pending" && completed[st.stream] >= st.seq {
					audit[addr] = struct {
						state  string
						stream int
						seq    uint64
					}{"free", st.stream, st.seq}
				}
			}
		case workload.OpAlloc:
			scope := allocator.ScopePersistent
			if op.Scope == 1 {
				scope = allocator.ScopeStep
			}
			h, err := a.Alloc(op.Owner, op.Size, op.Stream, int(op.Seq), scope)
			if err != nil {
				fmt.Printf("[%s] unexpected alloc failure: %v\n", p, err)
				return false
			}
			handles[op.Tag] = h
			if prev, known := audit[h.Addr]; known {
				if prev.state == "used" {
					fmt.Printf("[%s] OVERLAP: 0x%x reallocated while in use\n", p, h.Addr)
					return false
				}
				if prev.state == "pending" && prev.stream != op.Stream {
					fmt.Printf("[%s] CROSS-STREAM VIOLATION: s%d took block pending on s%d\n",
						p, op.Stream, prev.stream)
					return false
				}
			}
			audit[h.Addr] = struct {
				state  string
				stream int
				seq    uint64
			}{"used", op.Stream, op.Seq}
			// tiling check after every allocation
			if !checkTiling(p, a) {
				return false
			}
		case workload.OpFree:
			h, ok := handles[op.Tag]
			if !ok {
				fmt.Printf("[%s] free of unknown tag %s\n", p, op.Tag)
				return false
			}
			if err := a.Free(h, op.Stream, int(op.Seq)); err != nil {
				fmt.Printf("[%s] free error: %v\n", p, err)
				return false
			}
			delete(handles, op.Tag)
			audit[h.Addr] = struct {
				state  string
				stream int
				seq    uint64
			}{"pending", op.Stream, op.Seq}
		}
	}
	return true
}

func checkTiling(p workload.Profile, a *allocator.CachingAllocator) bool {
	snap := a.TakeSnapshot("verify", 0, 0)
	var used [][2]uint64
	for _, seg := range snap.Segments {
		var covered, next uint64
		for i, b := range seg.Blocks {
			if i > 0 && b.Addr != next {
				fmt.Printf("[%s] tiling broken in segment 0x%x\n", p, seg.Addr)
				return false
			}
			next = b.Addr + b.Size
			covered += b.Size
			if b.State == "used" {
				used = append(used, [2]uint64{b.Addr, b.Addr + b.Size})
			}
		}
		if covered != seg.Size {
			fmt.Printf("[%s] segment 0x%x not fully tiled\n", p, seg.Addr)
			return false
		}
	}
	for i := range used {
		for j := i + 1; j < len(used); j++ {
			if used[i][0] < used[j][1] && used[j][0] < used[i][1] {
				fmt.Printf("[%s] overlapping used blocks\n", p)
				return false
			}
		}
	}
	return true
}

func printSummary(res *sim.Result, ok bool) {
	c, n := res.Summary.Cached, res.Summary.Naive
	status := "PASS"
	if !ok {
		status = "FAIL"
	}
	fmt.Printf("[%s] invariants: %s  ops=%d\n", res.Summary.Profile, status, res.Summary.OpCount)
	fmt.Printf("  cudaMalloc calls: cached=%-6d naive=%-6d  (%.1f%% as many)\n",
		c.DeviceAllocs, n.DeviceAllocs, res.Summary.AllocCallRatio*100)
	fmt.Printf("  cudaFree   calls: cached=%-6d naive=%-6d  (%.1f%% as many)\n",
		c.DeviceFrees, n.DeviceFrees, res.Summary.FreeCallRatio*100)
	fmt.Printf("  device call time: cached=%-10v naive=%-10v speedup=%.1fx\n",
		time.Duration(c.DeviceTimeNS), time.Duration(n.DeviceTimeNS), res.Summary.Speedup)
	fmt.Printf("  peak reserved:    cached=%-8s naive=%-8s saving=%.1f%%\n",
		allocator.HumanBytes(c.PeakReserved), allocator.HumanBytes(n.PeakReserved),
		res.Summary.PeakSavingPct)
	fmt.Printf("  reuse hit rate:   %.1f%%   cache overhead: %s   intra-seg frag: %.1f%%\n",
		c.ReuseHitRate*100, allocator.HumanBytes(c.CacheOverhead), c.IntraFrag*100)
	fmt.Printf("  idle whole segments (reclaimable): %s\n",
		allocator.HumanBytes(c.InterSegmentFree))
	if res.Summary.OOM != nil {
		fmt.Printf("  OOM: %s (snapshot attached)\n", res.Summary.OOM.Allocator)
	}
	fmt.Println()
}

func writeRunJSON(dir, profile string, res *sim.Result) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, profile+".json"), data, 0o644)
}

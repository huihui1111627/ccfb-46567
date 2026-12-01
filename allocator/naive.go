package allocator

import (
	"gpucache/device"
)

// Allocator is the common interface exercised by the simulator so the caching
// allocator and the naive one can be compared on identical request sequences.
type Allocator interface {
	BeginStep(step int)
	Alloc(owner string, size uint64, stream, seq int, scope Scope) (Handle, error)
	Free(h Handle, stream, seq int) error
	EndStep(step int) error
	// Pump reports per-stream completed sequence numbers.
	Pump(completed map[int]uint64)
	Stats() Stats
}

// Naive allocator: every Alloc is a real device cudaMalloc, every free waits
// for the stream event then does a real cudaFree. It still respects the
// process cap so the comparison is apples-to-apples.
type Naive struct {
	dev *device.Device
	cap uint64

	meta      map[uint64]*naiveMeta
	streamSeq map[int]uint64
	pending   []naivePending

	userAllocs int64
	peak       uint64
}

type naiveMeta struct {
	size   uint64
	stream int
	owner  string
	scope  Scope
}

type naivePending struct {
	addr   uint64
	size   uint64
	stream int
	seq    uint64
}

// NewNaive builds the baseline allocator.
func NewNaive(dev *device.Device, processCap uint64) *Naive {
	return &Naive{
		dev:       dev,
		cap:       processCap,
		meta:      make(map[uint64]*naiveMeta),
		streamSeq: make(map[int]uint64),
	}
}

func (n *Naive) BeginStep(int) {}

func (n *Naive) Alloc(owner string, size uint64, stream, seq int, scope Scope) (Handle, error) {
	size = (size + device.Alignment - 1) &^ (device.Alignment - 1)
	n.streamSeq[stream] = uint64(seq)
	n.userAllocs++

	if n.cap > 0 {
		ds := n.dev.Stats()
		if ds.Reserved+size > n.cap {
			return Handle{}, &OOMError{
				Need: size, Reserved: ds.Reserved, Capacity: ds.Capacity,
				ProcessCap: n.cap, Reason: "process cap exceeded (naive)",
				Analysis: "naive allocator holds nothing back to reclaim",
			}
		}
	}
	addr, err := n.dev.Alloc(size)
	if err != nil {
		ds := n.dev.Stats()
		return Handle{}, &OOMError{
			Need: size, Reserved: ds.Reserved, Capacity: ds.Capacity,
			ProcessCap: n.cap, Reason: "device OOM (naive)",
			Analysis: "naive allocator cannot retry after reclaim",
		}
	}
	n.meta[addr] = &naiveMeta{size: size, stream: stream, owner: owner, scope: scope}
	if ds := n.dev.Stats(); ds.Reserved > n.peak {
		n.peak = ds.Reserved
	}
	return Handle{ID: addr, Addr: addr, Size: size}, nil
}

func (n *Naive) Free(h Handle, stream, seq int) error {
	m := n.meta[h.Addr]
	if m == nil {
		return nil
	}
	n.streamSeq[stream] = uint64(seq)
	n.pending = append(n.pending, naivePending{
		addr: h.Addr, size: m.size, stream: stream, seq: uint64(seq),
	})
	delete(n.meta, h.Addr)
	return nil
}

func (n *Naive) EndStep(step int) error { return nil }

func (n *Naive) Pump(completed map[int]uint64) {
	kept := n.pending[:0]
	for _, p := range n.pending {
		if done, ok := completed[p.stream]; ok && done >= p.seq {
			_ = n.dev.Free(p.addr) // real free every time
		} else {
			kept = append(kept, p)
		}
	}
	n.pending = kept
}

func (n *Naive) Stats() Stats {
	ds := n.dev.Stats()
	var allocated, pendingBytes uint64
	for _, m := range n.meta {
		allocated += m.size
	}
	for _, p := range n.pending {
		pendingBytes += p.size
	}
	return Stats{
		DeviceAllocs: ds.AllocCalls,
		DeviceFrees:  ds.FreeCalls,
		DeviceTimeNS: ds.AllocLatencyNS + ds.FreeLatencyNS,
		UserAllocs:   n.userAllocs,
		Reserved:     ds.Reserved,
		Allocated:    allocated,
		PendingBytes: pendingBytes,
		Cached:       0,
		PeakReserved: maxU64(n.peak, ds.PeakReserved),
	}
}

func maxU64(a, b uint64) uint64 {
	if a > b {
		return a
	}
	return b
}

// Package device simulates the physical GPU memory allocation interface
// (cudaMalloc/cudaFree 替身) with configurable latency and a hard card-wide
// capacity. Latency can either be real wall-clock sleeping or accumulated on a
// simulated clock so that tests stay fast and deterministic.
package device

import (
	"errors"
	"fmt"
	"sync"
	"time"
)

// Alignment mirrors the 256-byte alignment CUDA requires for device pointers.
const Alignment uint64 = 256

// ErrOOM is returned when the card has no enough physical memory left.
var ErrOOM = errors.New("device: out of memory (card capacity exhausted)")

// Config configures a simulated GPU device.
type Config struct {
	Name         string
	Capacity     uint64        // total physical memory on the card
	AllocLatency time.Duration // cost of one cudaMalloc call
	FreeLatency  time.Duration // cost of one cudaFree call
	RealSleep    bool          // true: actually sleep; false: simulated clock
}

// Segment is one contiguous range currently held from the device.
type Segment struct {
	Addr uint64
	Size uint64
}

// Stats are the raw device-level counters.
type Stats struct {
	AllocCalls     int64  `json:"alloc_calls"`
	FreeCalls      int64  `json:"free_calls"`
	AllocLatencyNS uint64 `json:"alloc_latency_ns"`
	FreeLatencyNS  uint64 `json:"free_latency_ns"`
	Reserved       uint64 `json:"reserved"`
	PeakReserved   uint64 `json:"peak_reserved"`
	Capacity       uint64 `json:"capacity"`
}

// Device is the simulated GPU.
type Device struct {
	mu sync.Mutex

	name      string
	capacity  uint64
	allocLat  time.Duration
	freeLat   time.Duration
	realSleep bool

	segments map[uint64]*Segment
	nextAddr uint64

	allocCalls int64
	freeCalls  int64
	allocNS    uint64
	freeNS     uint64
	reserved   uint64
	peak       uint64
	clockNS    uint64
}

// New builds a simulated device.
func New(cfg Config) *Device {
	if cfg.Capacity == 0 {
		cfg.Capacity = 8 << 30
	}
	if cfg.AllocLatency == 0 {
		cfg.AllocLatency = 2 * time.Millisecond
	}
	if cfg.FreeLatency == 0 {
		cfg.FreeLatency = time.Millisecond
	}
	return &Device{
		name:      cfg.Name,
		capacity:  cfg.Capacity,
		allocLat:  cfg.AllocLatency,
		freeLat:   cfg.FreeLatency,
		realSleep: cfg.RealSleep,
		segments:  make(map[uint64]*Segment),
		nextAddr:  1 << 32, // fake GPU pointer base, keeps logs readable
	}
}

func alignUp(v, a uint64) uint64 {
	return (v + a - 1) &^ (a - 1)
}

func (d *Device) charge(lat time.Duration) {
	if d.realSleep {
		time.Sleep(lat)
	}
	d.clockNS += uint64(lat)
}

// Alloc asks the card for a fresh contiguous range. This is the slow path the
// caching allocator tries hard to avoid.
func (d *Device) Alloc(size uint64) (uint64, error) {
	d.mu.Lock()
	defer d.mu.Unlock()

	if size == 0 {
		return 0, errors.New("device: zero-size allocation")
	}
	size = alignUp(size, Alignment)

	d.charge(d.allocLat)
	d.allocCalls++
	d.allocNS += uint64(d.allocLat)

	if d.reserved+size > d.capacity {
		return 0, fmt.Errorf("%w: need %d bytes, reserved %d, capacity %d",
			ErrOOM, size, d.reserved, d.capacity)
	}

	addr := d.nextAddr
	d.nextAddr += size
	d.segments[addr] = &Segment{Addr: addr, Size: size}
	d.reserved += size
	if d.reserved > d.peak {
		d.peak = d.reserved
	}
	return addr, nil
}

// Free returns a range previously obtained with Alloc to the card.
func (d *Device) Free(addr uint64) error {
	d.mu.Lock()
	defer d.mu.Unlock()

	seg, ok := d.segments[addr]
	if !ok {
		return fmt.Errorf("device: free of unknown address 0x%x", addr)
	}

	d.charge(d.freeLat)
	d.freeCalls++
	d.freeNS += uint64(d.freeLat)

	d.reserved -= seg.Size
	delete(d.segments, addr)
	return nil
}

// Stats returns a copy of the device counters.
func (d *Device) Stats() Stats {
	d.mu.Lock()
	defer d.mu.Unlock()
	return Stats{
		AllocCalls:     d.allocCalls,
		FreeCalls:      d.freeCalls,
		AllocLatencyNS: d.allocNS,
		FreeLatencyNS:  d.freeNS,
		Reserved:       d.reserved,
		PeakReserved:   d.peak,
		Capacity:       d.capacity,
	}
}

// ClockNS is the accumulated simulated time spent inside device calls.
func (d *Device) ClockNS() uint64 {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.clockNS
}

// Capacity reports the card capacity.
func (d *Device) Capacity() uint64 {
	return d.capacity
}

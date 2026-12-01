// Package allocator implements a CUDA-caching-allocator style memory manager
// on top of the simulated device: freed blocks are cached, stream events gate
// cross-stream reuse, large and small pools are segregated, and step-local
// allocations are bulk-reclaimed via an arena.
package allocator

import (
	"fmt"
	"strings"
	"time"
)

// Scope decides how long an allocation is meant to live.
type Scope int

const (
	// ScopePersistent allocations (weights, optimizer states) live until freed.
	ScopePersistent Scope = iota
	// ScopeStep allocations belong to the current training step and are all
	// reclaimed together when the step ends.
	ScopeStep
)

// BlockState is the lifecycle state of a block inside a segment.
type BlockState int

const (
	StateFree    BlockState = iota // cached, fully reusable by any stream
	StateUsed                      // handed out to an allocation
	StatePending                   // freed, but a cross-stream event has not fired
)

func (s BlockState) String() string {
	switch s {
	case StateFree:
		return "free"
	case StateUsed:
		return "used"
	case StatePending:
		return "pending"
	default:
		return "?"
	}
}

// Handle is what callers get back from Alloc.
type Handle struct {
	ID   uint64
	Addr uint64
	Size uint64
}

// Block is a sub-range of a Segment. The blocks of every segment form an
// exact, non-overlapping tiling of that segment.
type Block struct {
	Addr    uint64
	Size    uint64
	State   BlockState
	AllocID uint64 // valid when StateUsed
	Owner   string // workload-level label, e.g. "weight:attn.wq"
	Scope   Scope  // valid when StateUsed
	Stream  int    // last/current owning stream
	Seq     uint64 // stream sequence number when freed (pending)
	Pool    int    // 0 = small pool, 1 = large pool
	Arena   bool   // block is part of a step arena
	Step    int    // step id this step-scoped block belongs to
}

// Segment is a whole range held from the device, tiled by blocks.
type Segment struct {
	Addr     uint64
	Size     uint64
	Pool     int
	Arena    bool
	Step     int // arena step when Arena is true
	Blocks   []*Block
	LastUsed uint64 // monotonic tick for LRU reclaim ordering
}

// Config controls the caching allocator.
type Config struct {
	// ProcessCap limits how much memory THIS process may hold (requirement 5).
	// 0 means unlimited (only the device capacity applies).
	ProcessCap uint64
	// SmallMax: allocations <= SmallMax go to the small pool; bigger ones to
	// the large pool (requirement 2).
	SmallMax uint64
	// SmallSegmentSize is the segment size used for the small pool.
	SmallSegmentSize uint64
	// LargeSegmentSize is the standard segment size for the large pool;
	// requests larger than this still get a dedicated segment.
	LargeSegmentSize uint64
	// LargeSegmentGran rounds up oversized large-pool segment sizes.
	LargeSegmentGran uint64
	// MinSplit: a free block smaller than 2*MinSplit is never split.
	MinSplit uint64
	// MaxCacheBytes: when the cache holds more than this many idle bytes, whole
	// empty segments are returned to the device. 0 = keep everything cached.
	MaxCacheBytes uint64
	// SnapshotDir receives OOM snapshots ("" = in-memory only).
	SnapshotDir string
}

// DefaultConfig returns sensible defaults for a multi-GB training workload.
func DefaultConfig() Config {
	return Config{
		ProcessCap:       0,
		SmallMax:         20 << 20, // 20 MiB: PyTorch-style large/small threshold
		SmallSegmentSize: 64 << 20,
		LargeSegmentSize: 256 << 20,
		LargeSegmentGran: 20 << 20, // round oversized large segments to 20 MiB
		MinSplit:         1 << 16,  // 64 KiB
		MaxCacheBytes:    2 << 30,  // return idle segments beyond 2 GiB
		SnapshotDir:      "",
	}
}

// Stats is the allocator-level view shown on the web page.
type Stats struct {
	DeviceAllocs        int64   `json:"device_allocs"`      // real cudaMalloc calls
	DeviceFrees         int64   `json:"device_frees"`       // real cudaFree calls
	UserAllocs          int64   `json:"user_allocs"`        // allocation requests
	ReusedBlocks        int64   `json:"reused_blocks"`      // served from cache
	ServedBySplit       int64   `json:"served_by_split"`    // served by splitting a block
	PendingReuse        int64   `json:"reused_pending"`     // same-stream pending reuse
	ArenaBulkFrees      int64   `json:"arena_bulk_frees"`   // step arena reclaims
	SegmentReclaims     int64   `json:"segments_reclaimed"` // whole segments given back
	CapReclaims         int64   `json:"cap_reclaims"`       // reclaims forced by OOM/cap
	RetriesAfterReclaim int64   `json:"retries_after_reclaim"`
	DeviceTimeNS        uint64  `json:"device_time_ns"`
	Reserved            uint64  `json:"reserved"`      // held from the device
	Allocated           uint64  `json:"allocated"`     // bytes in used blocks
	Cached              uint64  `json:"cached"`        // bytes in free blocks
	PendingBytes        uint64  `json:"pending_bytes"` // awaiting stream events
	PeakReserved        uint64  `json:"peak_reserved"`
	PeakAllocated       uint64  `json:"peak_allocated"`
	ReuseHitRate        float64 `json:"reuse_hit_rate"`     // reused / user requests
	CacheOverhead       uint64  `json:"cache_overhead"`     // reserved - allocated
	ExternalFrag        float64 `json:"external_frag"`      // intra-segment: 1 - maxFree/totalFree
	InterSegmentFree    uint64  `json:"inter_segment_free"` // bytes in wholly-free segments
	IntraFrag           float64 `json:"intra_frag"`         // fragmentation inside mixed segments
}

// AuditEvent records a block-level event for cross-stream correctness checks.
type AuditEvent struct {
	OpIndex  int    `json:"op_index"`
	Kind     string `json:"kind"` // "alloc" | "free"
	Addr     uint64 `json:"addr"`
	Size     uint64 `json:"size"`
	Stream   int    `json:"stream"`
	Seq      uint64 `json:"seq"`
	Reused   bool   `json:"reused"`
	FromPool int    `json:"from_pool"`
	Owner    string `json:"owner"`
}

// OOMError carries the detailed occupancy analysis required by requirement 4.
type OOMError struct {
	Need         uint64
	Reserved     uint64
	Capacity     uint64
	ProcessCap   uint64
	Reason       string
	Analysis     string
	Snapshot     *Snapshot
	SnapshotPath string
}

func (e *OOMError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "out of memory: need %s, reserved %s",
		humanBytes(e.Need), humanBytes(e.Reserved))
	if e.ProcessCap > 0 {
		fmt.Fprintf(&b, ", process cap %s", humanBytes(e.ProcessCap))
	}
	fmt.Fprintf(&b, ", device capacity %s (%s)\n", humanBytes(e.Capacity), e.Reason)
	b.WriteString(e.Analysis)
	if e.SnapshotPath != "" {
		fmt.Fprintf(&b, "\nsnapshot written: %s", e.SnapshotPath)
	}
	return b.String()
}

// humanBytes renders byte counts like 1.50GiB.
func humanBytes(n uint64) string {
	const (
		ki = 1 << 10
		mi = 1 << 20
		gi = 1 << 30
	)
	switch {
	case n >= gi:
		return fmt.Sprintf("%.2fGiB", float64(n)/gi)
	case n >= mi:
		return fmt.Sprintf("%.2fMiB", float64(n)/mi)
	case n >= ki:
		return fmt.Sprintf("%.2fKiB", float64(n)/ki)
	default:
		return fmt.Sprintf("%dB", n)
	}
}

// HumanBytes is exported for the web layer.
func HumanBytes(n uint64) string { return humanBytes(n) }

// durationNS is a small helper used in stats formatting.
func durationNS(ns uint64) time.Duration { return time.Duration(ns) }

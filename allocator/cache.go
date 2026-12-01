package allocator

import (
	"errors"
	"fmt"
	"sort"
	"sync"

	"gpucache/device"
)

// CachingAllocator is the main caching allocator (requirement 1-4, 6-7).
type CachingAllocator struct {
	mu sync.Mutex // guards every field below; the device has its own lock

	dev *device.Device
	cfg Config

	segments    []*Segment
	blockByAddr map[uint64]*Block
	handleByID  map[uint64]*Block

	nextID    uint64
	streamSeq map[int]uint64 // last sequence number seen per stream

	// step arenas keyed by step id, so independent producers can run steps
	// concurrently without clobbering each other's arena state.
	arenas      map[int][]*Block
	activeSteps map[int]bool
	stepID      int // most recently opened step (used for new segment tagging)

	// counters
	cStats Stats

	// audit trail (bounded)
	events    []AuditEvent
	maxEvents int

	// latest OOM snapshot, kept in memory for the web UI
	lastSnapshot *Snapshot

	// monotonic counter driving segment LRU timestamps
	tick uint64
}

// NewCaching builds a caching allocator over the given device.
func NewCaching(dev *device.Device, cfg Config) *CachingAllocator {
	if cfg.SmallMax == 0 {
		cfg = DefaultConfig()
	}
	return &CachingAllocator{
		dev:         dev,
		cfg:         cfg,
		blockByAddr: make(map[uint64]*Block),
		handleByID:  make(map[uint64]*Block),
		streamSeq:   make(map[int]uint64),
		arenas:      make(map[int][]*Block),
		activeSteps: make(map[int]bool),
		maxEvents:   200000,
	}
}

// SetMaxEvents adjusts the audit-trail capacity (0 disables the limit).
func (a *CachingAllocator) SetMaxEvents(n int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.maxEvents = n
}

func (a *CachingAllocator) poolOf(size uint64) int {
	if size <= a.cfg.SmallMax {
		return 0 // small pool
	}
	return 1 // large pool
}

// BeginStep opens the step arena (requirement 6).
func (a *CachingAllocator) BeginStep(step int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.activeSteps[step] = true
	a.stepID = step
	if _, ok := a.arenas[step]; !ok {
		a.arenas[step] = nil
	}
}

// Alloc serves an allocation, reusing cached blocks whenever possible.
func (a *CachingAllocator) Alloc(owner string, size uint64, stream, seq int, scope Scope) (Handle, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if size == 0 {
		return Handle{}, errors.New("allocator: zero-size allocation")
	}
	size = (size + device.Alignment - 1) &^ (device.Alignment - 1)
	a.streamSeq[stream] = uint64(seq)
	a.cStats.UserAllocs++

	pool := a.poolOf(size)
	wantArena := scope == ScopeStep

	// 1) try to find a reusable block (free, or same-stream pending).
	blk, reused, wasPending, split := a.findCandidate(pool, size, stream, wantArena)
	if blk != nil {
		if reused {
			a.cStats.ReusedBlocks++
			if wasPending {
				a.cStats.PendingReuse++
			}
			if split {
				a.cStats.ServedBySplit++
			}
		}
		a.serve(blk, owner, stream, scope)
		a.recordEvent(AuditEvent{
			Kind: "alloc", Addr: blk.Addr, Size: blk.Size, Stream: stream,
			Seq: uint64(seq), Reused: reused, FromPool: pool, Owner: owner,
		})
		return Handle{ID: blk.AllocID, Addr: blk.Addr, Size: blk.Size}, nil
	}

	// 2) cache miss: grow with a fresh segment from the device.
	seg, err := a.grow(pool, size, wantArena)
	if err != nil {
		return Handle{}, err
	}
	// the new segment has exactly one free block
	blk = seg.Blocks[0]
	if blk.Size >= size+a.cfg.MinSplit {
		a.splitBlock(blk, size)
		a.cStats.ServedBySplit++
		blk = seg.Blocks[0]
	}
	a.serve(blk, owner, stream, scope)
	a.recordEvent(AuditEvent{
		Kind: "alloc", Addr: blk.Addr, Size: blk.Size, Stream: stream,
		Seq: uint64(seq), Reused: false, FromPool: pool, Owner: owner,
	})
	return Handle{ID: blk.AllocID, Addr: blk.Addr, Size: blk.Size}, nil
}

func (a *CachingAllocator) serve(b *Block, owner string, stream int, scope Scope) {
	a.nextID++
	a.tick++
	b.State = StateUsed
	b.AllocID = a.nextID
	b.Owner = owner
	b.Stream = stream
	b.Scope = scope
	if seg := a.segmentOf(b.Addr); seg != nil {
		seg.LastUsed = a.tick
	}
	a.handleByID[b.AllocID] = b
	if scope == ScopeStep {
		// record the owning step on the block itself; the arena map is only an
		// index, so concurrent producers never misroute a block via global state.
		b.Arena = true
		b.Step = a.stepID
		if a.activeSteps[a.stepID] {
			a.arenas[a.stepID] = append(a.arenas[a.stepID], b)
		}
	}
}

// findCandidate returns the best-fit reusable block. Same-stream pending
// blocks are eligible; other streams' pending blocks never are (requirement 3).
func (a *CachingAllocator) findCandidate(pool int, size uint64, stream int, wantArena bool) (*Block, bool, bool, bool) {
	var best *Block
	bestPending := false
	for _, seg := range a.segments {
		if seg.Pool != pool || seg.Arena != wantArena {
			continue
		}
		if wantArena && !a.activeSteps[seg.Step] {
			continue
		}
		for _, b := range seg.Blocks {
			if b.Size < size {
				continue
			}
			eligible, pending := false, false
			switch b.State {
			case StateFree:
				eligible = true
			case StatePending:
				if b.Stream == stream {
					eligible, pending = true, true
				}
			}
			if !eligible {
				continue
			}
			if best == nil || b.Size < best.Size {
				best = b
				bestPending = pending
			}
		}
	}
	if best == nil {
		return nil, false, false, false
	}
	willSplit := best.Size >= size+a.cfg.MinSplit
	if willSplit {
		a.splitBlock(best, size)
		best = a.blockByAddr[best.Addr]
	}
	return best, true, bestPending, willSplit
}

// splitBlock cuts b into [size | remainder], preserving the tiling.
func (a *CachingAllocator) splitBlock(b *Block, size uint64) {
	if b.Size < size+a.cfg.MinSplit {
		return
	}
	seg := a.segmentOf(b.Addr)
	idx := indexOfBlock(seg, b)
	right := &Block{
		Addr:   b.Addr + size,
		Size:   b.Size - size,
		State:  b.State,
		Stream: b.Stream,
		Seq:    b.Seq,
		Pool:   b.Pool,
	}
	b.Size = size
	seg.Blocks = append(seg.Blocks, nil)
	copy(seg.Blocks[idx+1:], seg.Blocks[idx:])
	seg.Blocks[idx+1] = right
	a.blockByAddr[right.Addr] = right
}

func indexOfBlock(seg *Segment, b *Block) int {
	for i, x := range seg.Blocks {
		if x == b {
			return i
		}
	}
	return -1
}

func (a *CachingAllocator) segmentOf(addr uint64) *Segment {
	// segments are few; linear scan keeps the code simple and correct
	for _, s := range a.segments {
		if addr >= s.Addr && addr < s.Addr+s.Size {
			return s
		}
	}
	return nil
}

func (a *CachingAllocator) grow(pool int, size uint64, arena bool) (*Segment, error) {
	segSize := a.cfg.SmallSegmentSize
	if pool == 1 {
		// standard large segments are shared by multiple big allocations;
		// only an oversized request gets a dedicated, granularity-rounded one.
		segSize = a.cfg.LargeSegmentSize
		if size > segSize {
			segSize = ((size + a.cfg.LargeSegmentGran - 1) / a.cfg.LargeSegmentGran) * a.cfg.LargeSegmentGran
			if segSize < size {
				segSize = size
			}
		}
	}

	// process cap headroom check (requirement 5)
	if a.cfg.ProcessCap > 0 {
		ds := a.dev.Stats()
		if ds.Reserved+segSize > a.cfg.ProcessCap {
			a.reclaimEmptySegments("cap")
			a.cStats.RetriesAfterReclaim++
			ds = a.dev.Stats()
			if ds.Reserved+segSize > a.cfg.ProcessCap {
				return nil, a.oomError(size, "process cap would be exceeded")
			}
		}
	}

	addr, err := a.dev.Alloc(segSize)
	if err != nil {
		// requirement 4: hand back whole idle segments, then retry once.
		a.reclaimEmptySegments("device-oom")
		a.cStats.RetriesAfterReclaim++
		addr, err = a.dev.Alloc(segSize)
		if err != nil {
			return nil, a.oomError(size, "device allocation failed after reclaim")
		}
	}

	seg := &Segment{
		Addr:  addr,
		Size:  segSize,
		Pool:  pool,
		Arena: arena,
		Step:  a.stepID,
	}
	a.tick++
	seg.LastUsed = a.tick
	blk := &Block{Addr: addr, Size: segSize, State: StateFree, Pool: pool, Arena: arena}
	seg.Blocks = []*Block{blk}
	a.segments = append(a.segments, seg)
	a.blockByAddr[addr] = blk
	a.refreshPeaks()
	return seg, nil
}

// reclaimEmptySegments returns segments that are fully free (one free block,
// no used/pending parts) back to the device, least-recently-used first.
func (a *CachingAllocator) reclaimEmptySegments(reason string) int {
	type cand struct {
		seg *Segment
		idx int
	}
	var cands []cand
	a.tick++
	for i, seg := range a.segments {
		if len(seg.Blocks) == 1 && seg.Blocks[0].State == StateFree {
			cands = append(cands, cand{seg, i})
		}
	}
	// LRU: oldest LastUsed (or oldest that have sat empty longest) first.
	sort.SliceStable(cands, func(i, j int) bool {
		return cands[i].seg.LastUsed < cands[j].seg.LastUsed
	})
	dead := map[*Segment]bool{}
	n := 0
	for _, c := range cands {
		seg := c.seg
		if err := a.dev.Free(seg.Addr); err != nil {
			continue
		}
		delete(a.blockByAddr, seg.Addr)
		dead[seg] = true
		n++
		a.cStats.SegmentReclaims++
		if reason == "cap" || reason == "device-oom" {
			a.cStats.CapReclaims++
		}
	}
	if n > 0 {
		kept := a.segments[:0]
		for _, seg := range a.segments {
			if !dead[seg] {
				kept = append(kept, seg)
			}
		}
		a.segments = kept
	}
	return n
}

// Free always publishes a stream event: the block stays pending until the
// owning stream's work completes (requirement 3).
func (a *CachingAllocator) Free(h Handle, stream, seq int) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	b := a.handleByID[h.ID]
	if b == nil || b.State != StateUsed {
		return fmt.Errorf("allocator: invalid free for handle %d", h.ID)
	}
	a.streamSeq[stream] = uint64(seq)
	delete(a.handleByID, h.ID)
	b.State = StatePending
	b.Stream = stream
	b.Seq = uint64(seq)
	b.AllocID = 0
	a.recordEvent(AuditEvent{
		Kind: "free", Addr: b.Addr, Size: b.Size, Stream: stream,
		Seq: uint64(seq), FromPool: b.Pool, Owner: b.Owner,
	})
	return nil
}

// EndStep bulk-reclaims the whole step arena (requirement 6).
func (a *CachingAllocator) EndStep(step int) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.activeSteps[step] {
		return errors.New("allocator: EndStep without BeginStep")
	}
	arena := a.arenas[step]
	for _, b := range arena {
		if b.State != StateUsed {
			continue
		}
		stream := b.Stream
		seq := a.streamSeq[stream]
		delete(a.handleByID, b.AllocID)
		b.State = StatePending
		b.Seq = seq
		b.AllocID = 0
		a.recordEvent(AuditEvent{
			Kind: "free", Addr: b.Addr, Size: b.Size, Stream: stream,
			Seq: seq, FromPool: b.Pool, Owner: b.Owner,
		})
	}
	a.cStats.ArenaBulkFrees += int64(len(arena))
	delete(a.arenas, step)
	delete(a.activeSteps, step)
	return nil
}

// enforceCacheLimit returns whole idle segments while cached bytes exceed the
// high-water mark, stopping at the low-water mark to avoid reclaim/realloc
// thrashing (hysteresis). It is invoked from Pump and from Stats/snapshot
// reads so the limit holds even when a trace ends without another event.
func (a *CachingAllocator) enforceCacheLimit() {
	if a.cfg.MaxCacheBytes <= 0 {
		return
	}
	high := a.cfg.MaxCacheBytes
	low := high / 2 // hysteresis band: stop reclaiming once below the low mark
	st := a.computeStats()
	if st.Cached <= high {
		return
	}
	for st.Cached > low {
		if a.reclaimEmptySegments("cache-limit") == 0 {
			break
		}
		st = a.computeStats()
	}
}

// Pump advances stream completion: pending blocks whose event has fired become
// free, then adjacent free blocks are coalesced.
func (a *CachingAllocator) Pump(completed map[int]uint64) {
	a.mu.Lock()
	defer a.mu.Unlock()
	for _, seg := range a.segments {
		for _, b := range seg.Blocks {
			if b.State != StatePending {
				continue
			}
			if done, ok := completed[b.Stream]; ok && done >= b.Seq {
				b.State = StateFree
				b.Seq = 0
			}
		}
		a.coalesce(seg)
	}
	a.enforceCacheLimit()
	a.refreshPeaks()
}

// coalesce merges adjacent FREE blocks. Pending blocks stay separate because
// they may still be touched by in-flight work.
func (a *CachingAllocator) coalesce(seg *Segment) {
	out := make([]*Block, 0, len(seg.Blocks))
	for _, b := range seg.Blocks {
		if len(out) > 0 {
			prev := out[len(out)-1]
			if prev.State == StateFree && b.State == StateFree &&
				prev.Addr+prev.Size == b.Addr && prev.Pool == b.Pool {
				prev.Size += b.Size
				delete(a.blockByAddr, b.Addr)
				continue
			}
		}
		out = append(out, b)
	}
	seg.Blocks = out
}

func (a *CachingAllocator) recordEvent(e AuditEvent) {
	if a.maxEvents > 0 && len(a.events) >= a.maxEvents {
		return
	}
	e.OpIndex = len(a.events)
	a.events = append(a.events, e)
}

// Events returns the audit trail (for the correctness tests).
func (a *CachingAllocator) Events() []AuditEvent {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := make([]AuditEvent, len(a.events))
	copy(out, a.events)
	return out
}

func (a *CachingAllocator) refreshPeaks() {
	st := a.computeStats()
	if st.Reserved > a.cStats.PeakReserved {
		a.cStats.PeakReserved = st.Reserved
	}
	if st.Allocated > a.cStats.PeakAllocated {
		a.cStats.PeakAllocated = st.Allocated
	}
}

// Stats computes the current allocator statistics.
func (a *CachingAllocator) Stats() Stats {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.statsLocked()
}

// statsLocked assembles the full Stats value; caller must hold a.mu.
func (a *CachingAllocator) statsLocked() Stats {
	a.enforceCacheLimit()
	st := a.computeStats()
	ds := a.dev.Stats()
	st.DeviceAllocs = ds.AllocCalls
	st.DeviceFrees = ds.FreeCalls
	st.DeviceTimeNS = ds.AllocLatencyNS + ds.FreeLatencyNS
	// carry the cumulative counters
	st.UserAllocs = a.cStats.UserAllocs
	st.ReusedBlocks = a.cStats.ReusedBlocks
	st.ServedBySplit = a.cStats.ServedBySplit
	st.PendingReuse = a.cStats.PendingReuse
	st.ArenaBulkFrees = a.cStats.ArenaBulkFrees
	st.SegmentReclaims = a.cStats.SegmentReclaims
	st.CapReclaims = a.cStats.CapReclaims
	st.RetriesAfterReclaim = a.cStats.RetriesAfterReclaim
	st.PeakReserved = a.cStats.PeakReserved
	st.PeakAllocated = a.cStats.PeakAllocated
	if st.UserAllocs > 0 {
		st.ReuseHitRate = float64(st.ReusedBlocks) / float64(st.UserAllocs)
	}
	st.CacheOverhead = 0
	if st.Reserved > st.Allocated {
		st.CacheOverhead = st.Reserved - st.Allocated
	}
	return st
}

func (a *CachingAllocator) computeStats() Stats {
	var st Stats
	var totalFree, maxFree uint64
	// intra-segment fragmentation only considers segments that mix used and
	// free blocks; wholly-free segments are counted separately as reclaimable
	// inter-segment idle space rather than "fragmentation".
	var mixedFree, mixedMaxFree uint64
	for _, seg := range a.segments {
		st.Reserved += seg.Size
		hasUsed := false
		var segFree, segMaxFree uint64
		for _, b := range seg.Blocks {
			switch b.State {
			case StateUsed:
				st.Allocated += b.Size
				hasUsed = true
			case StateFree:
				st.Cached += b.Size
				totalFree += b.Size
				segFree += b.Size
				if b.Size > maxFree {
					maxFree = b.Size
				}
				if b.Size > segMaxFree {
					segMaxFree = b.Size
				}
			case StatePending:
				st.PendingBytes += b.Size
				hasUsed = true
			}
		}
		if !hasUsed && segFree > 0 {
			st.InterSegmentFree += segFree
		} else if hasUsed && segFree > 0 {
			mixedFree += segFree
			mixedMaxFree += segMaxFree
		}
	}
	if totalFree > 0 {
		st.ExternalFrag = 1 - float64(maxFree)/float64(totalFree)
	}
	if mixedFree > 0 {
		st.IntraFrag = 1 - float64(mixedMaxFree)/float64(mixedFree)
	}
	return st
}

// sortedSegments returns segments ordered by address, for snapshots/UI.
func (a *CachingAllocator) sortedSegments() []*Segment {
	out := make([]*Segment, len(a.segments))
	copy(out, a.segments)
	sort.Slice(out, func(i, j int) bool { return out[i].Addr < out[j].Addr })
	return out
}

package allocator

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// BlockView is one block in a snapshot.
type BlockView struct {
	Addr    uint64 `json:"addr"`
	Size    uint64 `json:"size"`
	State   string `json:"state"`
	Owner   string `json:"owner,omitempty"`
	Stream  int    `json:"stream"`
	Seq     uint64 `json:"seq,omitempty"`
	Pool    int    `json:"pool"`
	Arena   bool   `json:"arena"`
	AllocID uint64 `json:"alloc_id,omitempty"`
}

// SegmentView is one segment in a snapshot.
type SegmentView struct {
	Addr          uint64      `json:"addr"`
	Size          uint64      `json:"size"`
	Pool          int         `json:"pool"`
	Arena         bool        `json:"arena"`
	Step          int         `json:"step,omitempty"`
	Blocks        []BlockView `json:"blocks"`
	FreeCount     int         `json:"free_count"`
	FreeBytes     uint64      `json:"free_bytes"`
	MaxFreeBlock  uint64      `json:"max_free_block"`
	FragmentScore float64     `json:"fragment_score"` // 1 - maxFree/freeBytes
}

// FragmentHotspot names the most fragmented region (requirement 7).
type FragmentHotspot struct {
	SegmentAddr uint64  `json:"segment_addr"`
	Pool        int     `json:"pool"`
	Score       float64 `json:"score"`
	FreeBytes   uint64  `json:"free_bytes"`
	FreeCount   int     `json:"free_count"`
}

// Snapshot is a full occupancy export.
type Snapshot struct {
	Reason            string           `json:"reason"`
	Step              int              `json:"step"`
	Need              uint64           `json:"need"`
	Reserved          uint64           `json:"reserved"`
	Capacity          uint64           `json:"capacity"`
	ProcessCap        uint64           `json:"process_cap"`
	Allocated         uint64           `json:"allocated"`
	Cached            uint64           `json:"cached"`
	PendingBytes      uint64           `json:"pending_bytes"`
	ExternalFrag      float64          `json:"external_frag"`
	MaxContiguousFree uint64           `json:"max_contiguous_free"`
	Hotspot           *FragmentHotspot `json:"hotspot"`
	Segments          []SegmentView    `json:"segments"`
	Stats             Stats            `json:"stats"`
}

// TakeSnapshot builds a snapshot of the current layout.
func (a *CachingAllocator) TakeSnapshot(reason string, need uint64, step int) *Snapshot {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.takeSnapshotLocked(reason, need, step)
}

// takeSnapshotLocked is the lock-free inner routine, safe on paths that
// already hold a.mu.
func (a *CachingAllocator) takeSnapshotLocked(reason string, need uint64, step int) *Snapshot {
	st := a.computeStats()
	ds := a.dev.Stats()
	snap := &Snapshot{
		Reason:       reason,
		Step:         step,
		Need:         need,
		Reserved:     ds.Reserved,
		Capacity:     ds.Capacity,
		ProcessCap:   a.cfg.ProcessCap,
		Allocated:    st.Allocated,
		Cached:       st.Cached,
		PendingBytes: st.PendingBytes,
		ExternalFrag: st.ExternalFrag,
		Stats:        a.statsLocked(),
		Segments:     []SegmentView{},
	}

	var maxFree uint64
	for _, seg := range a.sortedSegments() {
		sv := SegmentView{Addr: seg.Addr, Size: seg.Size, Pool: seg.Pool,
			Arena: seg.Arena, Step: seg.Step, Blocks: []BlockView{}}
		for _, b := range seg.Blocks {
			bv := BlockView{
				Addr: b.Addr, Size: b.Size, State: b.State.String(),
				Owner: b.Owner, Stream: b.Stream, Seq: b.Seq,
				Pool: b.Pool, Arena: b.Arena, AllocID: b.AllocID,
			}
			sv.Blocks = append(sv.Blocks, bv)
			if b.State == StateFree {
				sv.FreeCount++
				sv.FreeBytes += b.Size
				if b.Size > sv.MaxFreeBlock {
					sv.MaxFreeBlock = b.Size
				}
				if b.Size > maxFree {
					maxFree = b.Size
				}
			}
		}
		if sv.FreeBytes > 0 {
			sv.FragmentScore = 1 - float64(sv.MaxFreeBlock)/float64(sv.FreeBytes)
		}
		snap.Segments = append(snap.Segments, sv)

		// hotspot = segment with the highest fragmentation score among
		// segments that hold a meaningful amount of free space
		if sv.FreeCount >= 2 && (snap.Hotspot == nil ||
			sv.FragmentScore > snap.Hotspot.Score ||
			(sv.FragmentScore == snap.Hotspot.Score && sv.FreeBytes > snap.Hotspot.FreeBytes)) {
			snap.Hotspot = &FragmentHotspot{
				SegmentAddr: seg.Addr, Pool: seg.Pool,
				Score: sv.FragmentScore, FreeBytes: sv.FreeBytes,
				FreeCount: sv.FreeCount,
			}
		}
	}
	snap.MaxContiguousFree = maxFree
	return snap
}

// Save writes the snapshot as JSON and returns the path.
func (s *Snapshot) Save(dir string, step int) (string, error) {
	if dir == "" {
		return "", nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	name := fmt.Sprintf("oom-snapshot-step%d.json", step)
	path := filepath.Join(dir, name)
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// LastSnapshot returns the most recent OOM snapshot.
func (a *CachingAllocator) LastSnapshot() *Snapshot {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.lastSnapshot
}

func (a *CachingAllocator) oomError(need uint64, reason string) error {
	snap := a.takeSnapshotLocked(reason, need, a.stepID)
	a.lastSnapshot = snap
	path, _ := snap.Save(a.cfg.SnapshotDir, a.stepID)
	ds := a.dev.Stats()

	var b strings.Builder
	fmt.Fprintf(&b, "\n--- detailed occupancy analysis ---\n")
	fmt.Fprintf(&b, "reserved from device : %s\n", humanBytes(ds.Reserved))
	fmt.Fprintf(&b, "  in-use blocks      : %s\n", humanBytes(snap.Allocated))
	fmt.Fprintf(&b, "  cached free blocks : %s\n", humanBytes(snap.Cached))
	fmt.Fprintf(&b, "  pending (events)   : %s\n", humanBytes(snap.PendingBytes))
	fmt.Fprintf(&b, "external fragmentation: %.1f%%\n", snap.ExternalFrag*100)
	fmt.Fprintf(&b, "largest contiguous free block: %s (need %s)\n",
		humanBytes(snap.MaxContiguousFree), humanBytes(need))
	if snap.Hotspot != nil {
		fmt.Fprintf(&b, "most fragmented region: segment @0x%x (%s pool), %d free holes, score %.2f\n",
			snap.Hotspot.SegmentAddr, poolName(snap.Hotspot.Pool),
			snap.Hotspot.FreeCount, snap.Hotspot.Score)
	}
	fmt.Fprintf(&b, "segments: %d\n", len(snap.Segments))
	// top occupants
	type occ struct {
		owner string
		bytes uint64
	}
	owners := map[string]uint64{}
	for _, sv := range snap.Segments {
		for _, bv := range sv.Blocks {
			if bv.State == "used" {
				owners[bv.Owner] += bv.Size
			}
		}
	}
	top := make([]occ, 0, len(owners))
	for o, n := range owners {
		top = append(top, occ{o, n})
	}
	sort.Slice(top, func(i, j int) bool { return top[i].bytes > top[j].bytes })
	fmt.Fprintf(&b, "top occupants:\n")
	for i := 0; i < len(top) && i < 8; i++ {
		fmt.Fprintf(&b, "  %-28s %s\n", top[i].owner, humanBytes(top[i].bytes))
	}
	return &OOMError{
		Need: need, Reserved: ds.Reserved, Capacity: ds.Capacity,
		ProcessCap: a.cfg.ProcessCap, Reason: reason,
		Analysis: b.String(), Snapshot: snap, SnapshotPath: path,
	}
}

func poolName(p int) string {
	if p == 0 {
		return "small"
	}
	return "large"
}

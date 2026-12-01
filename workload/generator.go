// Package workload generates deterministic allocation/free sequences that
// mimic typical training workloads: big persistent weights plus waves of
// small temporary tensors spread across multiple CUDA streams.
package workload

import (
	"fmt"
	"math/rand"
)

// OpKind enumerates the generated operations.
type OpKind int

const (
	OpAlloc OpKind = iota
	OpFree
	OpBeginStep
	OpEndStep
	OpAdvance // stream event completion
)

// Op is one operation in a generated trace.
type Op struct {
	Kind   OpKind
	Owner  string
	Size   uint64
	Stream int
	Seq    uint64
	Scope  int // 0 persistent, 1 step
	Step   int
	Tag    string // stable tag so the runner can match alloc/free pairs
}

// Profile identifies a workload model.
type Profile string

const (
	ProfileLLM   Profile = "llm"   // big weights, long-lived activations
	ProfileCNN   Profile = "cnn"   // many mid-size conv temporaries
	ProfileMoE   Profile = "moe"   // a few giant expert weights, many small tokens
	ProfileMicro Profile = "micro" // tiny model, heavy small-allocation churn
)

// Profiles lists all built-in profiles.
var Profiles = []Profile{ProfileLLM, ProfileCNN, ProfileMoE, ProfileMicro}

// Config controls trace generation.
type Config struct {
	Profile Profile
	Seed    int64
	Steps   int
	Streams int
}

// miB / giB byte helpers.
func miB(n int) uint64 { return uint64(n) << 20 }
func giB(n int) uint64 { return uint64(n) << 30 }

type liveAlloc struct {
	tag    string
	owner  string
	size   uint64
	stream int
	seq    uint64
	scope  int
	step   int
}

// generator holds the deterministic RNG and trace-building state.
type generator struct {
	rng         *rand.Rand
	cfg         Config
	streams     int
	seq         []uint64 // next sequence number per stream
	done        []uint64 // last completed sequence per stream
	persist     map[string]*liveAlloc
	tempor      []*liveAlloc
	tagN        int
	currentStep int
	ops         []Op
}

func (g *generator) nextSeq(stream int) uint64 {
	g.seq[stream]++
	return g.seq[stream]
}

// Generate builds the full operation trace for the requested profile.
func Generate(cfg Config) []Op {
	if cfg.Streams <= 0 {
		cfg.Streams = 4
	}
	if cfg.Steps <= 0 {
		cfg.Steps = 12
	}
	g := &generator{
		rng:     rand.New(rand.NewSource(cfg.Seed)),
		cfg:     cfg,
		streams: cfg.Streams,
		seq:     make([]uint64, cfg.Streams),
		done:    make([]uint64, cfg.Streams),
		persist: map[string]*liveAlloc{},
	}
	switch cfg.Profile {
	case ProfileLLM:
		g.genLLM()
	case ProfileCNN:
		g.genCNN()
	case ProfileMoE:
		g.genMoE()
	default:
		g.genMicro()
	}
	return g.ops
}

// ---- trace building helpers -------------------------------------------------

func (g *generator) emit(o Op) { g.ops = append(g.ops, o) }

func (g *generator) newTag(prefix string) string {
	g.tagN++
	return fmt.Sprintf("%s#%d", prefix, g.tagN)
}

// allocPersistent creates a weight-like allocation that survives every step.
func (g *generator) allocPersistent(owner string, size uint64, stream int) {
	seq := g.nextSeq(stream)
	tag := g.newTag("p")
	g.persist[tag] = &liveAlloc{tag: tag, owner: owner, size: size, stream: stream, seq: seq}
	g.emit(Op{Kind: OpAlloc, Owner: owner, Size: size, Stream: stream, Seq: seq, Scope: 0, Tag: tag})
}

// allocTemp creates a temporary on a randomly chosen stream.
func (g *generator) allocTemp(owner string, size uint64, scope int) *liveAlloc {
	stream := g.rng.Intn(g.streams)
	seq := g.nextSeq(stream)
	tag := g.newTag("t")
	la := &liveAlloc{tag: tag, owner: owner, size: size, stream: stream, seq: seq,
		scope: scope, step: g.currentStep}
	g.tempor = append(g.tempor, la)
	g.emit(Op{Kind: OpAlloc, Owner: owner, Size: size, Stream: stream, Seq: seq,
		Scope: scope, Tag: tag, Step: g.currentStep})
	return la
}

func (g *generator) freeTemp(la *liveAlloc) {
	seq := g.nextSeq(la.stream)
	g.emit(Op{Kind: OpFree, Owner: la.owner, Size: la.size, Stream: la.stream,
		Seq: seq, Tag: la.tag, Step: g.currentStep})
}

// complete advances a stream: all operations issued on it so far finish.
func (g *generator) complete(stream int) {
	g.done[stream] = g.seq[stream]
	g.emit(Op{Kind: OpAdvance, Stream: stream, Seq: g.done[stream]})
}

func (g *generator) completeAll() {
	for s := 0; s < g.streams; s++ {
		g.complete(s)
	}
}

func (g *generator) beginStep(i int) {
	g.currentStep = i
	g.emit(Op{Kind: OpBeginStep, Step: i})
}

func (g *generator) endStep() {
	g.completeAll() // step boundary: every stream's work drains (sync point)
	g.emit(Op{Kind: OpEndStep, Step: g.currentStep})
	// one more completion tick so the arena's bulk-free events also fire
	g.completeAll()
	// step-scoped temporaries are reclaimed in bulk by the arena; explicit
	// persistent-scope temporaries must already have been freed.
	g.tempor = g.tempor[:0]
}

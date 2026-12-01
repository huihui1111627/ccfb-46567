package workload

// All traces follow the same skeleton:
//
//	setup:   persistent weights / optimizer states (few, very large)
//	per step: BeginStep -> waves of temporaries on random streams, including
//	          some persistent-scope scratch freed on a *different* stream,
//	          interleaved with stream completion events -> EndStep (arena bulk
//	          reclaim for step-scoped tensors)
//	teardown: weights freed, final drain
//
// The mix of huge persistent allocs and floods of small temps exercises pool
// segregation; cross-stream frees exercise event-gated reuse.

func (g *generator) crossStreamFree(la *liveAlloc) {
	other := (la.stream + 1 + g.rng.Intn(g.streams-1)) % g.streams
	if g.streams == 1 {
		other = la.stream
	}
	seq := g.nextSeq(other)
	g.emit(Op{Kind: OpFree, Owner: la.owner, Size: la.size, Stream: other,
		Seq: seq, Tag: la.tag, Step: g.currentStep})
}

// randSize picks a size in [lo, hi] in 256 KiB-ish granular steps.
func (g *generator) randSize(lo, hi uint64) uint64 {
	if hi <= lo {
		return lo
	}
	span := (hi - lo) >> 18
	if span == 0 {
		return lo
	}
	return lo + uint64(g.rng.Int63n(int64(span)+1))<<18
}

// tempWave emits n temporaries of scope 1 (step arena). As the wave's kernel
// work finishes mid-step, stream completion events are interleaved so the
// allocator can recycle arena blocks before the step ends - mirroring real
// training where short kernels complete while later layers are still running.
func (g *generator) tempWave(prefix string, n int, lo, hi uint64) {
	for i := 0; i < n; i++ {
		g.allocTemp(prefix, g.randSize(lo, hi), 1)
		if i > 0 && i%(n/3+1) == 0 {
			g.complete(g.rng.Intn(g.streams))
		}
	}
}

// scratchWave emits persistent-scope temporaries, then frees them - some on a
// different stream - before the step ends.
func (g *generator) scratchWave(prefix string, n int, lo, hi uint64) {
	las := make([]*liveAlloc, 0, n)
	for i := 0; i < n; i++ {
		las = append(las, g.allocTemp(prefix, g.randSize(lo, hi), 0))
	}
	// let some work complete, including on the owning streams
	g.complete(g.rng.Intn(g.streams))
	for i, la := range las {
		if i%3 == 0 && g.streams > 1 {
			g.crossStreamFree(la) // event on a different stream -> pending
		} else {
			g.freeTemp(la)
		}
		if i%7 == 0 {
			g.complete(g.rng.Intn(g.streams)) // interleaved completions
		}
	}
}

// carryScratch allocates persistent-scope buffers that outlive the current
// step; they are freed at the start of the next step. Interleaving them with
// step-arena blocks inside the same small-pool segments produces genuine
// intra-segment fragmentation (free holes between still-used blocks).
func (g *generator) carryScratch(prefix string, n int, lo, hi uint64) []*liveAlloc {
	out := make([]*liveAlloc, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, g.allocTemp(prefix, g.randSize(lo, hi), 0))
	}
	return out
}

// releaseCarry frees the previous step's carried buffers, some cross-stream.
func (g *generator) releaseCarry(carry []*liveAlloc) {
	g.complete(g.rng.Intn(g.streams))
	for i, la := range carry {
		if i%2 == 0 && g.streams > 1 {
			g.crossStreamFree(la)
		} else {
			g.freeTemp(la)
		}
	}
	g.completeAll()
}

func (g *generator) genLLM() {
	// 32 transformer layers: qkv/attn-out/mlp weights + Adam states (2x).
	for l := 0; l < 32; l++ {
		g.allocPersistent(fmtOwner("weight:attn.qkv", l), miB(192), 0)
		g.allocPersistent(fmtOwner("weight:attn.proj", l), miB(64), 0)
		g.allocPersistent(fmtOwner("weight:mlp.fc1", l), miB(256), 0)
		g.allocPersistent(fmtOwner("weight:mlp.fc2", l), miB(64), 1)
		g.allocPersistent(fmtOwner("optim:m", l), miB(576), 1)
		g.allocPersistent(fmtOwner("optim:v", l), miB(576), 0)
	}
	g.allocPersistent("weight:embedding", giB(2), 0)
	g.completeAll()

	var carry []*liveAlloc
	for s := 0; s < g.cfg.Steps; s++ {
		g.beginStep(s)
		if len(carry) > 0 {
			g.releaseCarry(carry) // free last step's persistent scratch
		}
		// long activation chain, step-scoped
		g.tempWave("act:attn-in", 10, miB(8), miB(32))
		g.complete(g.rng.Intn(g.streams))
		g.tempWave("act:softmax", 14, miB(4), miB(16))
		g.scratchWave("scratch:reduce", 6, miB(2), miB(48))
		carry = g.carryScratch("carry:norm-state", 5, miB(2), miB(20))
		g.tempWave("act:mlp", 12, miB(16), miB(64))
		g.complete(g.rng.Intn(g.streams))
		g.tempWave("grad:layer", 10, miB(8), miB(32))
		g.endStep()
	}
	g.teardown()
}

func (g *generator) genCNN() {
	// ResNet-ish: fewer, mid-size weights; lots of conv workspace temporaries.
	for l := 0; l < 50; l++ {
		g.allocPersistent(fmtOwner("weight:conv", l), miB(36), 0)
		g.allocPersistent(fmtOwner("weight:bn", l), miB(2), 0)
		if l%4 == 0 {
			g.allocPersistent(fmtOwner("optim:m", l), miB(38), 1)
		}
	}
	g.completeAll()

	var carry []*liveAlloc
	for s := 0; s < g.cfg.Steps; s++ {
		g.beginStep(s)
		if len(carry) > 0 {
			g.releaseCarry(carry)
		}
		g.tempWave("act:conv-out", 24, miB(1), miB(8))
		g.scratchWave("scratch:im2col", 10, miB(1), miB(12))
		g.complete(g.rng.Intn(g.streams))
		carry = g.carryScratch("carry:bn-momentum", 6, miB(1), miB(6))
		g.tempWave("act:pool", 12, miB(1), miB(4))
		g.tempWave("grad:conv", 20, miB(1), miB(8))
		g.complete(g.rng.Intn(g.streams))
		g.endStep()
	}
	g.teardown()
}

func (g *generator) genMoE() {
	// 8 experts with giant FFN weights; token dispatch creates many small allocs.
	for e := 0; e < 8; e++ {
		g.allocPersistent(fmtOwner("weight:expert.fc1", e), giB(1)+miB(512), 0)
		g.allocPersistent(fmtOwner("weight:expert.fc2", e), giB(1)+miB(512), 1)
	}
	g.allocPersistent("weight:router", miB(128), 0)
	g.allocPersistent("optim:router-m", miB(128), 0)
	g.completeAll()

	var carry []*liveAlloc
	for s := 0; s < g.cfg.Steps; s++ {
		g.beginStep(s)
		if len(carry) > 0 {
			g.releaseCarry(carry)
		}
		// flood of tiny per-token buffers
		g.tempWave("token:dispatch", 60, miB(1)/4, miB(2))
		g.complete(g.rng.Intn(g.streams))
		g.tempWave("token:expert-in", 32, miB(1)/2, miB(4))
		g.scratchWave("scratch:all2all", 8, miB(2), miB(24))
		carry = g.carryScratch("carry:route-stats", 6, 512*1024, miB(3))
		g.tempWave("token:expert-out", 32, miB(1)/2, miB(4))
		g.complete(g.rng.Intn(g.streams))
		g.tempWave("grad:router", 8, miB(1), miB(8))
		g.endStep()
	}
	g.teardown()
}

func (g *generator) genMicro() {
	// small model, extreme small-allocation churn to stress the small pool.
	for l := 0; l < 8; l++ {
		g.allocPersistent(fmtOwner("weight:fc", l), miB(8), 0)
	}
	g.completeAll()

	var carry []*liveAlloc
	for s := 0; s < g.cfg.Steps; s++ {
		g.beginStep(s)
		if len(carry) > 0 {
			g.releaseCarry(carry)
		}
		for wave := 0; wave < 4; wave++ {
			g.tempWave("act:tiny", 40, 64*1024, miB(1))
			if wave%2 == 0 {
				g.complete(g.rng.Intn(g.streams))
			}
		}
		g.scratchWave("scratch:tiny", 16, 128*1024, miB(1))
		carry = g.carryScratch("carry:tiny-state", 8, 128*1024, miB(1)/2)
		g.endStep()
	}
	g.teardown()
}

// teardown frees every persistent allocation and drains the streams.
func (g *generator) teardown() {
	tags := make([]string, 0, len(g.persist))
	for t := range g.persist {
		tags = append(tags, t)
	}
	// deterministic order
	for i := 0; i < len(tags); i++ {
		for j := i + 1; j < len(tags); j++ {
			if tags[j] < tags[i] {
				tags[i], tags[j] = tags[j], tags[i]
			}
		}
	}
	for _, t := range tags {
		la := g.persist[t]
		seq := g.nextSeq(la.stream)
		g.emit(Op{Kind: OpFree, Owner: la.owner, Size: la.size,
			Stream: la.stream, Seq: seq, Tag: la.tag})
		if len(tags)%5 == 0 {
			g.complete(la.stream)
		}
	}
	g.completeAll()
}

func fmtOwner(base string, idx int) string {
	return fmtIndex(base, idx)
}

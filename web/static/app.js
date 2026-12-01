/* GPU caching allocator visualization */
const $ = (id) => document.getElementById(id);
const tooltip = $("tooltip");
let RESULT = null;
let frameIdx = 0;
let playTimer = null;

const GiB = 1 << 30, MiB = 1 << 20;
function human(n) {
  if (n >= GiB) return (n / GiB).toFixed(2) + " GiB";
  if (n >= MiB) return (n / MiB).toFixed(2) + " MiB";
  if (n >= 1024) return (n / 1024).toFixed(1) + " KiB";
  return n + " B";
}
function pct(x) { return (x * 100).toFixed(1) + "%"; }
function hexAddr(n) { return "0x" + n.toString(16).toUpperCase(); }
function stateColor(s) { return s === "used" ? "used" : s === "pending" ? "pending" : "free"; }

async function run(overrides = {}) {
  const body = {
    profile: $("profile").value,
    seed: parseInt($("seed").value, 10) || 42,
    steps: parseInt($("steps").value, 10) || 8,
    streams: parseInt($("streams").value, 10) || 4,
    capacity_gib: parseInt($("cap").value, 10) || 128,
    process_cap_mib: parseInt($("pcap").value, 10) || 0,
    max_cache_mib: parseInt($("mcache").value, 10) || 2048,
    ...overrides,
  };
  const resp = await fetch("/api/run", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    alert("仿真失败: " + (await resp.text()));
    return;
  }
  RESULT = await resp.json();
  frameIdx = 0;
  $("scrub").max = Math.max(0, RESULT.frames.length - 1);
  $("scrub").value = 0;
  renderAll();
}

function renderAll() {
  renderCards();
  renderSideStats();
  renderFrame();
  renderOOM();
}

function renderCards() {
  const c = RESULT.summary.cached, n = RESULT.summary.naive;
  const cards = [
    { k: "cudaMalloc 次数（缓存 / 朴素）", v: `${c.device_allocs}`, sub: `/ ${n.device_allocs}`, cls: c.device_allocs <= n.device_allocs ? "good" : "bad" },
    { k: "cudaFree 次数（缓存 / 朴素）", v: `${c.device_frees}`, sub: `/ ${n.device_frees}`, cls: "good" },
    { k: "设备调用耗时加速比", v: RESULT.summary.speedup.toFixed(1) + "×", cls: "good" },
    { k: "缓存复用命中率", v: pct(c.reuse_hit_rate), cls: c.reuse_hit_rate > 0.5 ? "good" : "warn" },
    { k: "因复用多占显存", v: human(c.cache_overhead), cls: "warn" },
    { k: "段内碎片率", v: pct(c.intra_frag), cls: c.intra_frag > 0.4 ? "bad" : c.intra_frag > 0.15 ? "warn" : "good" },
    { k: "可回收整段空闲", v: human(c.inter_segment_free), cls: "muted" },
    { k: "峰值占用（缓存 / 朴素）", v: human(c.peak_reserved), sub: `/ ${human(n.peak_reserved)}`, cls: "" },
  ];
  $("cards").innerHTML = cards.map((x) =>
    `<div class="card"><div class="k">${x.k}</div>
      <div class="v ${x.cls}">${x.v} <small>${x.sub || ""}</small></div></div>`).join("");
}

function sideHTML(s, isCached) {
  const rows = [
    ["cudaMalloc 调用", s.device_allocs],
    ["cudaFree 调用", s.device_frees],
    ["设备调用耗时", (s.device_time_ns / 1e6).toFixed(1) + " ms"],
    ["峰值占用", human(s.peak_reserved)],
    ["运行末仍持有", human(s.end_reserved)],
  ];
  if (isCached) {
    rows.push(["复用命中率", pct(s.reuse_hit_rate)]);
    rows.push(["缓存多占", human(s.cache_overhead)]);
    rows.push(["段内碎片", pct(s.intra_frag)]);
  }
  if (s.failed) rows.push(["<span class='bad'>状态</span>", "<span class='bad'>OOM 失败</span>"]);
  return `<table>${rows.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("")}</table>`;
}
function renderSideStats() {
  $("cachedStats").innerHTML = sideHTML(RESULT.summary.cached, true);
  $("naiveStats").innerHTML = sideHTML(RESULT.summary.naive, false);
}

function renderOOM() {
  const panel = $("oomPanel");
  const oom = RESULT.summary.oom;
  if (!oom) { panel.style.display = "none"; return; }
  panel.style.display = "block";
  const snap = oom.snapshot || {};
  $("oomBody").innerHTML = `
    <p class="muted">分配器 <b>${oom.allocator}</b> 在第 ${oom.step} 步（操作 #${oom.op_index}）失败。
    需求 ${human(snap.need || 0)}，已保留 ${human(snap.reserved || 0)}，
    最大连续空闲块 <b class="warn">${human(snap.max_contiguous_free || 0)}</b>，
    外部碎片率 ${pct(snap.external_frag || 0)}。</p>
    ${snap.hotspot ? `<p class="muted">碎片最多区域：段 ${hexAddr(snap.hotspot.segment_addr)}
      （${snap.hotspot.pool === 1 ? "大池" : "小池"}），${snap.hotspot.free_count} 个空闲洞，
      碎片评分 ${snap.hotspot.score.toFixed(2)}。</p>` : ""}
    <pre>${escapeHTML(oom.message)}</pre>`;
}

function renderFrame() {
  const frames = RESULT.frames;
  if (!frames || !frames.length) return;
  const f = frames[frameIdx];
  $("framePos").textContent = `${frameIdx + 1} / ${frames.length}`;
  $("opDesc").textContent = `step ${f.step} · ${f.op_desc}`;
  renderStrip(f);
  renderSegTable(f);
}

function renderStrip(f) {
  const segs = f.segments || [];
  if (!segs.length) {
    $("strip").innerHTML = `<div class="muted" style="padding:24px;text-align:center">暂无显存段</div>`;
    return;
  }
  // total reserved width normalization per segment row; each segment is its own
  // row so small and large pools both stay readable.
  $("strip").innerHTML = segs.map((seg) => {
    const poolTag = seg.pool === 1
      ? `<span class="tag-pool large">large</span>`
      : `<span class="tag-pool small">small</span>`;
    const blocks = seg.blocks.map((b) => {
      const w = (b.size / seg.size) * 100;
      return `<div class="blk ${stateColor(b.state)} ${b.arena ? "arena" : ""}"
        style="width:${w}%" data-blk='${encodeURIComponent(JSON.stringify({ b, seg }))}'></div>`;
    }).join("");
    return `<div style="display:flex;align-items:center;gap:8px;padding:4px 8px">
        <span style="width:120px;flex:none;font-variant-numeric:tabular-nums" class="muted">${hexAddr(seg.addr)}</span>
        <span style="flex:none">${poolTag}</span>
        <div class="seg-row" style="flex:1">${blocks}</div>
        <span style="width:90px;flex:none;text-align:right" class="muted">${human(seg.size)}</span>
      </div>`;
  }).join("");

  $("strip").querySelectorAll(".blk").forEach((el) => {
    el.addEventListener("mousemove", (e) => showTip(e, el.dataset.blk));
    el.addEventListener("mouseleave", () => (tooltip.style.display = "none"));
  });
}

function showTip(e, encoded) {
  const { b, seg } = JSON.parse(decodeURIComponent(encoded));
  const stateTxt = { used: "使用中", free: "空闲缓存", pending: "等待流事件" }[b.state] || b.state;
  tooltip.innerHTML = `
    <div><b>${b.owner || "(空闲块)"}</b></div>
    <div>状态：${stateTxt} ${b.arena ? "· Step Arena" : ""}</div>
    <div>地址：${hexAddr(b.addr)} · 大小：${human(b.size)}</div>
    <div>所属池：${b.pool === 1 ? "大池" : "小池"} · 流 s${b.stream}${b.seq ? " #"+b.seq : ""}</div>
    <div class="muted">所在段 ${hexAddr(seg.addr)}（${human(seg.size)}）</div>`;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(e.clientX + 14, window.innerWidth - 320) + "px";
  tooltip.style.top = Math.min(e.clientY + 14, window.innerHeight - 160) + "px";
}

function renderSegTable(f) {
  const segs = f.segments || [];
  const tbody = $("segTable").querySelector("tbody");
  let maxFreeSeg = null;
  segs.forEach((s) => { if (!maxFreeSeg || s.max_free_block > maxFreeSeg.max_free_block) maxFreeSeg = s; });
  tbody.innerHTML = segs.map((s) => {
    const fragCls = s.fragment_score > 0.4 ? "bad" : s.fragment_score > 0.15 ? "warn" : "good";
    const isMax = maxFreeSeg && s.addr === maxFreeSeg.addr && s.max_free_block > 0;
    return `<tr>
      <td>${hexAddr(s.addr)}${isMax ? ' <span class="tag-pool small">最大空闲块</span>' : ""}</td>
      <td>${s.pool === 1 ? '<span class="tag-pool large">large</span>' : '<span class="tag-pool small">small</span>'}</td>
      <td>${human(s.size)}</td>
      <td>${s.blocks.length}</td>
      <td>${s.free_count}</td>
      <td>${human(s.free_bytes)}</td>
      <td>${human(s.max_free_block)}</td>
      <td class="${fragCls}">${pct(s.fragment_score)}</td>
    </tr>`;
  }).join("");

  const hs = f.hotspot;
  $("hotspot").innerHTML = hs
    ? `🔥 碎片最多区域：段 <b>${hexAddr(hs.segment_addr)}</b>（${hs.pool === 1 ? "大池" : "小池"}），
       ${hs.free_count} 个空闲洞，空闲 ${human(hs.free_bytes)}，碎片评分 ${hs.score.toFixed(2)}。
       全局最大连续空闲块：<b class="warn">${maxFreeSeg ? human(maxFreeSeg.max_free_block) : "0 B"}</b>`
    : `当前没有碎片热点。全局最大连续空闲块：<b class="good">${maxFreeSeg ? human(maxFreeSeg.max_free_block) : "0 B"}</b>`;
}

function escapeHTML(s) {
  return (s || "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* controls */
$("run").addEventListener("click", () => run());
$("oomDemo").addEventListener("click", () => {
  // tiny cap on the micro model forces a process-cap OOM with full snapshot
  $("profile").value = "micro";
  $("pcap").value = 4;
  $("cap").value = 8;
  run({ profile: "micro", process_cap_mib: 4, capacity_gib: 8 });
});
$("scrub").addEventListener("input", (e) => {
  stopPlay();
  frameIdx = parseInt(e.target.value, 10);
  renderFrame();
});
$("play").addEventListener("click", () => {
  if (playTimer) { stopPlay(); return; }
  $("play").textContent = "⏸ 暂停";
  playTimer = setInterval(() => {
    frameIdx = (frameIdx + 1) % RESULT.frames.length;
    $("scrub").value = frameIdx;
    renderFrame();
  }, 350);
});
function stopPlay() {
  if (playTimer) { clearInterval(playTimer); playTimer = null; $("play").textContent = "▶ 播放"; }
}

run();

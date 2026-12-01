# GPU 显存缓存分配器（Go）

模拟 CUDA Caching Allocator 的显存管理：把昂贵的 `cudaMalloc / cudaFree`
调用降到最低，通过**缓存复用、大小池隔离、多流事件同步、Step Arena 整片回收**
来对抗显存碎片和反复向显卡申请/归还的延迟。显卡接口用带延迟的模拟函数代替，
训练申请/释放序列由程序按几种典型模型的规律生成，并提供网页可视化。

## 目录结构

```
device/      带延迟的模拟显卡（cudaMalloc/cudaFree 替身，含容量与统计）
allocator/   缓存分配器核心 + 朴素对照分配器 + OOM 快照
workload/    固定种子的典型模型申请序列生成器（LLM/CNN/MoE/Micro，多流交错）
sim/         序列回放、逐帧采集、双分配器对比、端到端不变量校验
web/         嵌入静态资源的 HTTP 服务与单页可视化
cmd/
  selftest/  命令行自测：跑全部模型，校验不变量，打印对比
  webserver/ 启动可视化网页
```

## 快速开始

```bash
# 运行全部自测（固定种子，四种模型，多流交错）
go run ./cmd/selftest -steps 8

# 启动可视化网页（默认 http://localhost:8080）
go run ./cmd/webserver -addr :8080

# 测试（含竞态检测）
go test ./...
go test -race ./...
```

## 七项需求的实现位置

1. **释放不还显卡、优先复用，统计命中率与多占显存**
   `allocator/cache.go`：free 的块进入 `free` 缓存，best-fit 复用；
   `Stats()` 输出 `reuse_hit_rate`（复用命中率）与 `cache_overhead`
   （因复用而多占的显存 = reserved − allocated）。

2. **小临时张量与大权重互不影响，大块不被小申请蚕食**
   以 20MiB 为界分**小池 / 大池**（`SmallMax`），分配与回收都按池隔离；
   小申请永远不会从大池块切走空间（`TestPoolSegregation`）。

3. **多执行流的事件门控复用**
   一块显存在某条流上释放后进入 `pending`，记录流号与序号；其他流必须等
   `Pump(completed)` 报告该流操作完成才能取用，**同一条流可立即复用**
   （`TestCrossStreamGating`，端到端 `sim` 测试逐条审计跨流复用从不提前）。

4. **申请失败先回收整块空闲段再重试，仍失败则报详细占用**
   `grow()` 在设备 OOM / 进程上限触发时先 `reclaimEmptySegments` 归还全空段，
   计数 `retries_after_reclaim`；真正失败返回 `OOMError`，含 Top 占用者、
   最大连续空闲块、碎片热点等完整分析（`TestOOMReclaimAndSnapshot`）。

5. **进程级显存上限，不影响同卡其他进程**
   `ProcessCap` 仅约束本进程从设备持有的总量，超出即报错；模拟设备本身容量
   独立（`TestProcessCap`）。

6. **生命周期标注 + Step Arena 整片回收**
   申请可标 `ScopeStep`，同一步的短命块登记进该 step 的 arena，`EndStep`
   一次性整片回收（`ArenaBulkFrees` 计数），常驻块不受影响（`TestStepArena`）。
   arena 以 step id 为键，支持并发安全的独立 step。

7. **OOM 自动导出显存分布快照**
   `TakeSnapshot` 标注每个段/块的归属与状态、**最大连续空闲块**和**碎片最多
   的区域**；OOM 时写入 `SnapshotDir/oom-snapshot-stepN.json`，网页同步展示。

## 关键设计

- **段（Segment）— 块（Block）两级结构**：段是向设备申请的整块，块把段
  精确平铺（tiling），任何时刻块之间无重叠、无空隙（每个操作后都校验）。
- **分裂与合并**：大块按需 `split`，相邻 free 块在事件完成后 `coalesce`。
- **碎片指标区分两类**：`intra_frag`（混合段内部的空闲洞）与
  `inter_segment_free`（全空段、可整段回收），避免把可回收空间误报成碎片。
- **缓存水位迟滞 + LRU 回收**：超过高水位才回收、降到低水位停止，避免
  归还/重申请抖动；回收按段 `LastUsed` 优先淘汰最久未用的段。
- **并发安全**：所有公开方法持互斥锁，`-race` 下多 goroutine 快照/统计并发通过。

## 与朴素做法的对比（seed=42，6 步，4 流）

| 模型 | cudaMalloc（缓存/朴素） | 设备调用加速比 | 复用命中率 |
|------|------------------------|----------------|------------|
| LLM  | 192 / 535              | ~3.4×          | 64% |
| CNN  | 37 / 545               | ~17.5×         | 93% |
| MoE  | 44 / 894               | ~21.4×         | 95% |
| Micro| 14 / 1112              | ~84.6×         | 99% |

缓存分配器用可回收的空闲段（峰值略高）换来了数量级更少的设备调用；
峰值多出的部分即网页上的「因复用多占显存 / 可回收整段空闲」。

## 网页能看到什么

- 每个显存段内每个块的归属（owner）、状态（used/free/pending）、所属池、流；
- 碎片程度（段内碎片率、碎片热点）、最大连续空闲块；
- 真实向显卡申请/归还次数、复用命中率、多占显存；
- 缓存分配器 vs 朴素做法的并排对比与时间轴回放；
- 「💥 演示 OOM」按钮用极小进程上限触发带快照的详细报错。

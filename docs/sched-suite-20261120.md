# 调度算法套件：弹性并发与内存压力主动调度（2026-11-20）

> **2026-11-24 状态更新**：`PIM_DYN_SHAPE` / `PIM_RUNTIME_MODE` / `PIM_MOE_DISPATCH` 三个回退开关已删除，动态图编译与 MoE exact_dispatch 是唯一路径；本文中的开关用法与静态路径对照为历史记录，现行口径见 `docs/switch-removal-20261124.md`。

## 做了什么

在既有「vLLM 前端调度 + PIM 被动执行」之上落了一层**策略纯函数族 + 两个挂载面**：

```
vLLM 0.14（调度权归属见 docs/scheduling-levers-20261120.md）
  │ 上报容量（可扣水位）│ scheduler_output（preempted/resumed 契约不变）
  ▼
backend/vllm_worker.py                     runtime/sched_policy.py（纯函数）
  ├ 每步选宽：fill / greedy / cost_aware    ├ fill_width / cost_aware_width（滞回）
  │   （PIM_WIDTH_POLICY/COSTS）            ├ pick_victims（三策略 + aging + 自挂即止）
  ├ 低水位：上报视图扣减（PIM_KV_WATERMARK）├ admit_request（预测性足迹 + 高水位）
  └ retain 挂起/影子恢复（PIM_KV_RETAIN）    └ footprint_blocks / parse_width_costs
                                            ▼
                              runtime/sched_sim.py（自管重放实验室）
                                同一请求流重放不同策略，步级指标对照
```

两级评测：**真实链**（`scripts/bench_policy_replay.py`，tiny Llama 全链，臂 =
env/vllm 配置，断言生成 token 与基线逐 token 相同）与**自管实验室**
（`scripts/bench_sched_sim.py` → `runtime/sched_sim.py`，不跑模型，回答策略对
时序分布的影响；token 一致性由真实链保证）。

## 增删文件与函数

| 文件 | 改动 |
| --- | --- |
| `runtime/sched_policy.py` | **新建**（176 行）：`fill_width`、`cost_aware_width`（步成本 `满波×C(w)+尾波按比例折算`，滞回上下阈值分离 0.15/0.05）、`parse_width_costs`、`VictimView` + `pick_victims`（latest / min_progress / min_remaining，`age_guard` 防饿死，`stop_at` 实现 vLLM「自挂即止」反应式语义）、`footprint_blocks` + `admit_request`（高水位预测性准入，与低水位构成无状态滞回带） |
| `runtime/sched_sim.py` | **新建**（301 行）：自管重放实验室。协议语义对齐 vLLM（准入 allocate-or-defer、增长 allocate-or-反应式抢占、挂起回等待队列头、retain 影子区=水位块）；生成数从进度推导防重放重复计数；`SimResult.log` 逐步事件审计 |
| `backend/vllm_worker.py` | 选宽策略接线（默认 `fill` 行为逐字节不变）；`PIM_KV_WATERMARK` 上报视图扣减（物理池不变，高端块号成 PIM 私有区）；`PIM_KV_RETAIN` 影子挂起/恢复（`_retain_victim`/`_restore_from_shadow`/`_drain_shadow`/`_copy_kv_blocks`，逐 DPU 按字节拷贝）；`replay_remaining` 吃掉 vLLM 的重放调度；`recomputed_tokens` 记账 |
| `runtime/executor.py` | `RequestSlot.replay_remaining` 字段（retain 恢复的重放额度），`reset` 清零 |
| `runtime/kernels.py` | **顺手修了一个既有回归**：单段 `cat` 命令（TP 列分片后本机只剩一段）此前直接进算子编译器触发契约异常，`bench_vllm_scheduling.py` 全部配置在 HEAD 上跑不起来；现按 torch 语义走镜像恒等拷贝 |
| `scripts/bench_policy_replay.py` | **新建**：真实链策略重放基准（臂 = env/llm 配置 JSON；指标步数/并发/效率/TTFT/TPOT/等待/抢占/重算/宽度分布；内置 token 一致性断言与编译缓存预热） |
| `scripts/bench_sched_sim.py` | **新建**：自管实验室四组对照（victim / 水位 / retain / 准入） |
| `scripts/policy_arms/*.json` | 实验臂预设（width3 / watermark / budget） |
| 测试 | `tests/test_sched_policy.py`（19 例）、`tests/test_sched_sim.py`（9 例）、`tests/test_preemption.py` 扩 E2E（水位/retain 四次运行）、`tests/test_kernels.py` 补单段 cat 用例；伪造 worker 的夹具同步新字段：`test_vllm_translate.py`、`test_vllm_block_table.py` |

净增删：修改 7 个文件 **+254 / −19**；新建 11 个文件共约 1,570 行（策略
176、实验室 301、两个基准脚本 388、两个测试 320、实验臂预设 79、两份
文档约 300——文档本身随修订变长，不记死数）。

## 关键决策

1. **宽度决策的收益模型不自造解析式**：`C(w)`（单波成本）由 bench_parallel
   实测折算（`step_ms(w) × w / requests`），步成本 = 满波 × C(w) + 尾波按
   `C(w) × 尾数 / w` 折算。batch8 的非单调事实（C(8) > 2·C(4)）自然落进
   argmin；tiny 配置实测曲线则选出宽 8——**曲线是部署相关的，这正是要实测
   校准的原因**。滞回（+15%/-5% 阈值分离）在曲线近平时拒绝抖动（tiny 上
   cost_aware 稳定在原宽，增益 < 15% 不动）。
2. **低水位 = 上报容量扣减**，不碰 vLLM 一行代码：vLLM 在它的视图耗尽时
   照常触发抢占/拒绝准入，物理上早 W 块；多出的高端块号同时就是 retain 的
   影子区——一个水位开两个机制。
3. **retain 不破坏恢复协议**：vLLM 仍按 RECOMPUTE 语义整段重排调度，
   worker 用 `replay_remaining` 把重放额度吃掉（不执行、不采样、返回空
   token——正是 vLLM 对 prefill 中请求的期望），KV 从影子块拷回新块号，
   `resumed_req_ids` 契约原样。
4. **victim 选择只在自管路径存在**（vLLM FCFS 下 victim = 运行队列尾，worker
   不可控，见测绘表）；三策略对照在实验室裁决，反应式路径忠实实现
   「自挂即止」（请求绝不为自己凑块抢走更早的人）。
5. **预测性准入是无状态滞回**：高水位（准入停）与低水位（触发抢占）两个
   阈值分离即是滞回带，不需要跨步状态。

## 实验结果（tiny 真实链 + 自管实验室）

### 三臂宽度（真实链，8 请求，tokens 全等）

| 臂 | 步数 | 最大并发 | 宽度分布 | 墙钟 ms |
|---|---|---|---|---|
| fill4（默认） | 10 | 4 | {1:2, 2:1, 3:2, 4:6} | 17664 |
| greedy8 | 10 | 4 | {..., 5:4} | 16383 |
| cost_aware | 10 | 1 | {1:11} | 15648 |
| fixed2 | 10 | 2 | {2:9} | 15929 |

**结论**：tiny 上 vLLM 准入把同批并发压到 ≤5，宽度排序被 GIL 噪声淹没
（墙钟差 ±5%）；cost_aware 的滞回正确拒绝 <15% 的伪增益。**用 batch8 已
发表的墙钟折算单波成本（C(w) = step_ms × w / 8：C(1)=721、C(4)=2140、
C(8)=4830ms），策略在 8 请求步上选宽 4**（cost(4)=2×2140=4280 <
cost(8)=4830）——甜点由实测曲线自动复现，无需解析式。这一条是**对已
发表数字的折算，不是本次新测**：hidden-1024 的三档复测（8 请求、2 步、
P1/P4/P8）与两轮全量回归抢 CPU，96 分钟超时被杀、无产出。趋势验证轮改用
4 层 hidden-512 的中间尺度，见下节。

### 4L 趋势验证（4 层 hidden 512，bench_parallel，8 请求 2 步）

两次测量（2026-11-23，`--repeat 1`，token 各自三/六档一致）：

**三档首轮**（`--parallel-slots 1 4 8`，h512 内核首次编译）：

| P | 每步 ms | C(w)=step×w/8 | 相对 P4 |
|---|---|---|---|
| 1 | 274063 | 34258 | 慢 54% |
| 4 | **178193** | 89097 | — |
| 8 | 210286 | 210286 | 慢 18% |

**六档复测**（`--parallel-slots 1 2 3 4 6 8`，磁盘内核缓存已热）：

| P | 每步 ms | C(w) | 相对 P4 |
|---|---|---|---|
| 1 | **148062** | 18508 | **快 15%** |
| 2 | 178280 | 44570 | 慢 3% |
| 3 | 169438 | 63539 | 慢 2% |
| 4 | **173226** | 86613 | — |
| 6 | 183506 | 137629 | 慢 6% |
| 8 | 207317 | 207317 | 慢 20% |

- **两次运行 P4/P8 高度一致**（89097 vs 86613 差 2.8%、210286 vs 207317 差
  1.4%），「P8 比 P4 慢 17–20%」在 h512 上稳定成立，与 batch8（h1024，
  3 次中位，慢 13%）同向。
- **P1 两次运行矛盾**（274063 vs 148062，差 1.85×）：首轮是 h512 内核的
  首次执行，算子编译发生在计时步内，P1 计时段被冷缓存编译污染；复测缓存
  已热。两次都无法给出可信的 P1 结论——**P1 档必须 3 次中位复测后才能进
  曲线**。P2/P3/P4 之间也非单调（P2 比 P3、P4 都慢），单次测量同样存疑。
- **因此本轮不给 cost_aware 喂 h512 曲线**：两次曲线的 argmin 一个是 4、
  一个是 1，直接驱动策略会把测量噪声当成决策。真实链 h512 轮改跑不依赖
  曲线的两臂（fill4 vs greedy8，见「真实链 h512（静态路径）」一节）；
  3 次中位的稳定曲线列入遗留。
- 三次对照里的稳定事实：tiny 单调（P8 最快）、h512 P8 比 P4 慢 17–20%、
  h1024 慢 13%——**「宽度越大越好」在 PIM 上不成立**这一点跨尺度成立。
- **暴露的设计局限**：候选宽度只取曲线上量过的档位。「扫哪几档」因此是
  需要按部署决定的输入，目前没有默认建议。

### 水位扫描 + retain（自管实验室，pool=14）

| 臂 | 步数 | TTFT均 | 抢占 | 重算token | 拷贝块 |
|---|---|---|---|---|---|
| low0（纯反应式） | 38 | 7.7 | 23 | 272 | 0 |
| low1/low2 | 40 | 7.3 | 19 | 368 | 0 |
| low4 | 42 | 7.2 | 45 | 724 | 0 |
| low6 | 60 | 5.7 | 107 | 2472 | 0 |

**结论**：轻水位（1-2）中性偏保守，重水位（≥4）纯属折腾——提前抢占
制造连锁挂起。推荐：**水位 0-2，且只在真实链证明反应式抢占伤解码时才开**。

### victim 三策略（实验室，pool=14, low_water=2）

| 臂 | TTFT均 | TTFT最大 | 最大等待 | 重算token |
|---|---|---|---|---|
| latest（vLLM 语义） | 7.3 | 16 | 7 | 368 |
| min_progress | 4.7 | 16 | 8 | 330 |
| min_remaining | **3.3** | **8** | 15 | **288** |
| latest+aging8 | 7.3 | 16 | 7 | 368 |

**结论**：`min_remaining`（挂剩余需求最小的）全面占优（TTFT 均值 -55%、
浪费 -22%，步数相同）；aging 在 latest 下是 no-op（latest 本就不挑老请求），
只在 min_* 策略下有意义。生产路径要换 victim 需请求流带 priority 或升级
vLLM（测绘表已登记）。

### RECOMPUTE vs retain（实验室，pool=14, low_water=3；真实链见测试）

| 臂 | 步数 | 抢占 | 重算token | 拷贝块 | 最大等待 |
|---|---|---|---|---|---|
| recompute | 40 | 23 | 496 | 0 | 7 |
| retain | 42 | 46 | 160 | 106 | 21 |

**结论**：retain 把重算浪费砍到 1/3，但影子占块使挂起翻倍、等待 ×3——
**交点在拷贝代价 vs 重算代价**，实验室只给出块/token 计数。真实链的
裁决在 `test_preemption.py` E2E 四臂（无抢占 / 池紧重算 / 水位重算 /
水位 retain）：四臂输出逐 token 一致，retain 臂 `recomputed_tokens == 0`、
重算臂 `> 0`、影子区用后清空；重放 harness 的 retain 臂在不触发抢占的
负载上墙钟与重算臂打平（拷贝开销未成为主导）。适合 retain 的场景：重算贵
（长 prompt 已算很多）、影子区充足（水位 ≥ victim 块数）。

**协议坑（已修，测试锁定）**：vLLM 的重放调度在 computed 顶到 num_tokens
的那一步**等着收一个采样 token**（重算路径的末行就是采这一下）。retain
吃重放额度时必须把末行真正执行一遍（走一次 decode/prefill 采样），
全吃空会让 vLLM 永远排空步——表现为生成挂死、`Running: 1` 零吞吐。

### 预测性准入（实验室，pool=20, low_water=2）

| 臂 | 步数 | TTFT均 | TPOT | 抢占 | 重算 |
|---|---|---|---|---|---|
| guard0 | 24 | 2.7 | 1.41 | 14 | 240 |
| guard2 | 32 | 6.7 | **1.00** | **0** | **0** |
| guard6 | 36 | 10.3 | 1.00 | 0 | 0 |

**结论**：**本套件里最干净的一档杠杆**——高水位 2 块的预测性准入把抢占
清零、TPOT 拉满，代价是 TTFT 均值 +4 步。推荐 guard ≈ 单请求足迹的
1/3-2/3。

### prefill 预算整形（真实链，8×28token prompt，tokens 全等）

| 臂 | 步数 | TTFT p99 | TPOT | 墙钟 ms |
|---|---|---|---|---|
| 整段（预算=图长） | 15 | 6 | 1.00 | 32052 |
| 分块预算 16 | 24 | 14 | 1.03 | 34557 |
| 分块预算 8 | 41 | 29 | 1.06 | 49983 |

**结论**：TTFT 随预算收紧单调恶化，TPOT 基本不动——批到达场景里解码
本来就没有被 prefill 挤压，Sarathi 保护无收益纯付步数。**预算整形的
价值需要交错到达的在线负载**（见不足）。

## 已实施的测试

- `tests/test_sched_policy.py` 19 例：fill 基线、甜点选择、尾波折算、
  滞回上下阈值边界、无曲线回退、曲线解析 fail-fast、victim 三策略 +
  aging + 自挂即止、预测性准入两档。
- `tests/test_sched_sim.py` 9 例：组步计数、反应式抢占浪费计数、retain
  拷贝记账、无需求不触发水位、准入推迟、预算整形、**同种子重放逐位一致**、
  不可达足迹 fail-fast。
- `tests/test_preemption.py` E2E 扩为四次运行：不抢占基线（池 8）/ 池紧重算
  （池 3）/ 水位重算（池 8 水位 5，上报 3）/ 水位 retain（同前 + retain），
  四者输出逐 token 一致；水位臂 `num_preemptions > 0` 且物理池仍有余量，
  重算臂 `recomputed_tokens > 0`，retain 臂 `recomputed_tokens == 0`、
  影子区用后清空。
- `tests/test_kernels.py` 补单段 cat 恒等拷贝一例（不进算子编译器）。
- 既有伪造 worker 的夹具同步新字段：`test_preemption.py`、
  `test_vllm_translate.py`（含 `preempted_req_ids`）、
  `test_vllm_block_table.py`。
- 全量快速回归 `pytest tests/ -q -k "not llama2_7b"`：**2383 通过、1 失败、
  11 跳过**（29 分 35 秒）。唯一失败
  `test_genesim_simulation.py::test_checked_in_qwen3_standalone_products_match_the_compiler_default`
  在本任务改动前就存在：GeneSim 入库产物 `models/qwen3_moe_pimir.ir` 生成于
  2026-11-12、带 `dynamic_dispatch`，而编译器默认在 11-19 切成了
  `exact_dispatch`（`moe_execution_default`），两边都不在本任务改动范围内
  （GeneSim 仓 git 状态干净、产物 mtime 未变）。属 MoE 工作线，错误信息
  要求重跑主链刷新 `models/`，未在本任务内处理。

### 真实链 h512（静态路径，2026-11-23）

`bench_policy_replay.py --hidden 512 --layers 4 --reqs 8 --in-len 12 --out-len 2
--arms-json scripts/policy_arms/width_4l_static.json`（动态路径被上述 reshape
缺陷挡住，改走静态；三臂：fill4 / fill4 重复 / greedy8）：

| 臂 | 步数 | 最大并发 | token | 墙钟 ms |
|---|---|---|---|---|
| static_fill4 | 9 | 3 | 一致 | 252335 |
| static_fill4_repeat | 9 | 3 | 一致 | 224117 |
| static_greedy8 | 9 | 3 | 一致 | 237765 |

- **非 tiny 尺度的正确性与确定性成立**：三臂生成 token 逐 token 一致，
  fill4 重复臂逐位一致（9 步、TTFT p99 6、零抢占全部复现）。
- **宽度臂没有分化**：同步批提交下并发被准入压到 ≤3，fill4（cap 4）与
  greedy8（cap 8）在 n≤3 时选宽相同——与 tiny 上「准入压平宽度排序」同一
  结论，跨尺度成立。墙钟差 12% 属运行间噪声（与既有的「墙钟仅同批可比」
  一致）。
- 这轮的交付价值：**harness 在非 tiny 尺度可用、静态路径全链正确**；宽度
  收益的真实链裁决需要交错到达（async）把并发抬到宽度差异能显现的水平。

## 当前不足

- 真实链的水位/retain 臂在多数 tiny 负载上不触发抢占：vLLM 准入按块
  allocate-or-defer 足够保守，且**前缀缓存开着时完成请求的块成为可驱逐
  缓存、分配永不失败**（harness 已默认关闭前缀缓存保控制变量）。已验证的
  触发形态是「pool 3 + block 16 + 12token prompt + 相同长度锁定步进」
  （即 E2E 测试的形状，`num_preemptions=1`）；生产形态的触发率要 4L 实测。
  真实链水位臂（pool 4 / wm 1）表现为纯准入整形：步数 19→25、TTFT p99
  12→18，抢占 0——与实验室「轻水位中性偏保守」一致。
- 交错到达（arrival_interval_ns）未进真实链：同步 `LLM.generate` 一次
  提交全部，到达间隔只决定顺序；TPOT 保护与在线 TTFT 需要 async 引擎，
  留作下一步。
- 宽度三臂在 tiny 上被准入上限（同批 ≤5）压平；h512 曲线单次测量不稳定
  （见「4L 趋势验证」），3 次中位的稳定曲线未测，cost_aware 在非 tiny 尺度
  的真实链裁决推迟。
- 自管实验室的 retain 语义按「影子区=水位块」建模，块粒度记账；真实
  拷贝的字节代价与重算的 kernel 代价差由真实链裁决。

### 发现的动态路径既有缺陷（非本任务引入，已交 true-dyn-graph 工作线）

harness 支持 `--hidden 512` 后**首次执行了非 tiny 尺度的动态真实链**，立即
暴露一个形状绑定缺陷（baseline 臂、宽度 1、窗口 0 的第一个 prefill 即崩，
不经过任何本任务的策略代码）：

- **症状**：`reshape 两侧元素数必须相同：7168 != 7104`（`reshape_kernel`
  → `_compiled_view` 契约检查，kernels.py:1137/1068）。
- **机制**（最小复现抓包证实）：view 字面量含 `-1` 推断维（如
  `[1, -1, 16]`），导出捕获时**未被折叠成包络值**；运行期绑定只把 T 维前缀
  14→12，`-1` 留给内核在**包络大小的缓冲** `(1, 14, 512)`（7168 元素）上
  推断：`7168 // (1×12×16) = 37`（整除截断），得到 `(1, 12, 37, 16)` = 7104
  ≠ 7168。正确目标应为 `(1, 12, 32, 16)` = 6144（按绑定后行数截取）。
- **边界**：tiny（hidden 64）没踩到是图结构差异，不是不存在；`PIM_DYN_SHAPE=1`
  在 hidden 512 的真实链目前完全跑不通。静态路径同规模正常（已实测）。
- **归属**：`runtime/shape_bind.py` 的字面量捕获/绑定属 true-dyn-graph
  工作线（其文档明确「本轮只验到 tiny 4 请求」）；本任务不代改，修复后
  真实链 h512 动态轮可补。

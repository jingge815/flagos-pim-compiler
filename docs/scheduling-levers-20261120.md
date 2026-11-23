# 调度权测绘：决策归属表（2026-11-20）

## 目的

「弹性并发 + 内存压力主动调度」的每一项算法都要落在一张明确的杠杆表上：哪层
owns 这项决策、PIM 侧能拧什么旋钮、机制是什么、怎么用最小实验验证。**禁止绕过
vLLM 调度器私改语义**——所有 PIM 侧干预都走本表登记的杠杆。

版本基线：vLLM 0.14.0 V1（`$V` = `flagOS-installed/pytorch/python/lib/python3.10/
site-packages/vllm`）。标注 `已验证` 的条目有源码行号 + 可运行实验双重背书；其余为
源码静态阅读。

## 决策归属表

| 决策 | 归属 | PIM 可控杠杆 | 机制 |
| --- | --- | --- | --- |
| 并发上限 `max_num_seqs` | vLLM（`scheduler.py:464`） | 否（引擎参数） | 启动时给定 |
| 每步 token 预算 `max_num_batched_tokens` | vLLM（`:271,:309,:582,:705`） | 否（引擎参数） | 启动时给定 |
| 分块 prefill / 混批 | vLLM（`:253-262`，无阶段之分，P+D 同步同预算） | 否；worker 必须能处理混批（已能） | `--enable-chunked-prefill` |
| 新请求准入 vs 空闲块 | vLLM（等待队列 `allocate_slots` 失败即留在 WAITING，`:618-636`） | **间接**：上报容量 | 见「容量视图」 |
| 抢占时机（何时） | vLLM（运行队列 `allocate_slots` 失败，`:352-401`） | **间接**：上报容量（水位） | 见「容量视图」 |
| 抢占 victim（挂谁） | vLLM（FCFS=运行队列尾=最新到达，`:395`；PRIORITY=最低优先级，`:367-370`） | **否**（除非请求自带 priority 或 fork） | victim 对照实验只能在自管路径做 |
| 抢占恢复方式 | vLLM 0.14 V1 只有 RECOMPUTE（`preemption_mode` 全仓 0 命中） | **是**（PIM 侧影子恢复，等价于 retain） | `PIM_KV_RETAIN`（本文档落地） |
| 每步执行宽度 | **PIM**（`execute_model` 本地决策） | **是**：`PIM_WIDTH_POLICY/COSTS` | 见「宽度策略」 |
| wave 划分 | **PIM**（`plan_wave` 纯函数） | **是**：策略函数族 | FCFS 为基线 |
| 容量能否运行期变化 | vLLM 无 resize API（`KVCacheManager`/`BlockPool` 0 命中） | **否**（引擎重启除外） | 水位在启动期定死 |
| 前缀缓存驱逐 | vLLM BlockPool 纯 LRU，refcount 受保护（`block_pool.py:313,388-402`） | 否 | 关前缀缓存则整条路径消失 |
| worker→scheduler 回传 | `ModelRunnerOutput`（采样 token + `kv_connector_output.invalid_block_ids`） | `invalid_block_ids` 语义是「外部块损坏需重算」，挪用即违约——**禁用** | — |

## 容量视图：水位杠杆（目标 2 的挂载点）

`determine_available_memory` 的返回值是 PIM 对 vLLM 的**唯一容量陈述**，链路为
`core.py:243` → `get_num_blocks`（`kv_cache_utils.py:841`，可被
`--num-gpu-blocks-override` 外部封顶）→ `cache_config.num_gpu_blocks` →
`BlockPool`（`kv_cache_coordinator.py:49-55`；1 块烧给 null，`:171-175`）。没有
运行期变更 API。

- **`PIM_KV_WATERMARK=W`**（本任务落地）：物理池照旧编译，上报数 = 物理 − W。
  vLLM 的准入与抢占都按上报视图触发，因此**在物理耗尽前 W 块就主动抢占**——
  这就是低水位主动触发，不需要碰 vLLM 任何代码；恢复协议（`resumed_req_ids`
  契约）原样保持。
- 多出的 W 个高端物理块号构成 PIM 私有区：**retain 影子区**（`PIM_KV_RETAIN=1`）。
  挂起时把 victim 的 KV 按字节拷进影子块（块号 ≥ 上报数，vLLM 永远不会分到），
  恢复时拷回它新给的块号并吃掉 vLLM 的重放调度（`replay_remaining`），
  `recomputed_tokens` 记账归零。SWAP（CPU 池）只评估不实现：影子区就是它的
  设备内版本，成本更低。
- 已验证实验：`tests/test_preemption.py::test_vllm_engine_preempts_and_matches_baseline`
  ——物理池 8 + 水位 5：抢占发生（`num_preemptions > 0`）、物理池仍有 5 块空闲、
  输出与不抢占基线逐 token 一致；retain 臂 `recomputed_tokens == 0`，
  重算臂 `> 0`。

## vLLM 0.14 侧行为要点（算法设计的相关约束）

1. **准入与抢占严格分流**（已验证，T1）：等待请求 allocate-or-defer，运行请求
   allocate-or-preempt。水位同时收窄两边——这正是「预测性准入 + 主动抢占」
   共用一个旋钮的原因。
2. **victim 不可从 worker 侧选择**（已验证，T2/T4）：FCFS 下永远是运行队列尾。
   请求自带的 priority（客户端设）+ PRIORITY 策略可改变 victim，属于请求流
   属性而非 PIM 杠杆。三策略对照（latest / min_progress / min_remaining +
   aging）在自管重放路径（harness 引擎 b）裁决，生产路径继承 vLLM 语义。
3. **抢占后恢复优先**：被抢占请求回到等待队列头（`scheduler.py:819`），且发生
   抢占的步不再准入新请求（`:462`）——resume 天然排在新到达前面。
4. **每步预算含 decode**：运行请求的 decode 各占 ≥1 token（`:302-306,:411`），
   P+D 混批无条件成立（`:253-262`）；等待请求的首次分块另受
   `long_prefill_token_threshold`（默认 4% max_model_len）钳制（`:568-570`）。
   Sarathi 式预算整形因此有**两个**vLLM 侧旋钮（预算上限 + 长首块阈值），
   目标 3 的预算层在 PIM 侧只需选参数，不需新机制。
5. **`SchedulerOutput.preempted_req_ids` 恒被填充**（`scheduler.py:770`，已验证
   T2 在线可见）——retain 的挂起钩子挂在这里。
6. **`vllm:num_preemptions` 指标**走 `Request.num_preemptions` → PREEMPTED 事件
   （`scheduler.py:814-816`，需 `log_stats`）→ `loggers.py:1106-1107`。评测
   harness 读它做抢占率。
7. **前缀缓存驱逐按 LRU 且尊重 refcount**（`block_pool.py:379-401`）；共享前缀
   只要还有活请求引用就不会被驱逐。vLLM#47802 实为「优先级不影响缓存保留」的
   feature request（0.19.0），不是 refcount 缺陷——PIM 侧不重复踩的意思是：
   不要在驱逐判断里无视引用计数，我们的影子块是纯私有块，天然不参与。
8. **`async_scheduling`**（`config/scheduler.py:133-139`，`AsyncScheduler`）会改变
   worker 时序假设（调度先于上一步输出）。PIM 后端保持关闭（0.14 对自定义
   executor 也不支持，启动即警告并禁用）。

## PIM 侧杠杆一览（本任务新增 + 既有）

| 旋钮 | 层 | 语义 |
| --- | --- | --- |
| `PIM_WIDTH_POLICY`（新） | worker 每步 | `fill`（默认=旧行为）/ `greedy`（按池深填满）/ `cost_aware`（实测曲线 + 滞回） |
| `PIM_WIDTH_COSTS`（新） | worker 每步 | `"1:100,2:55,4:30"` 宽度-单波成本曲线，bench_parallel 实测折算 |
| `PIM_KV_WATERMARK`（新） | 启动期 | 上报容量扣减 = 低水位；同时开出影子区 |
| `PIM_KV_RETAIN`（新） | worker 抢占钩子 | 影子挂起恢复，替代重算；需水位 ≥1 |
| `PIM_PARALLEL_SLOTS` / `PIM_ACT_POOL_SLOTS` | 编译期 | 默认宽 / 窗口池深（硬上限） |
| `PIM_KV_POOL_SLOTS` | 编译期 | 物理块池大小（上报口径的上游） |
| `max_num_seqs` / `max_num_batched_tokens` / `long_prefill_token_threshold` | vLLM 启动 | 准入上限 / 每步预算 / 首块钳制 |

## 已实施的验证

- 每项「新杠杆」的最小验证实验就是它的落地测试：水位/retain 见
  `test_preemption.py`（E2E 三臂：无抢占 / 水位重算 / 水位 retain，输出全一致）；
  宽度策略见 `test_sched_policy.py`（纯函数 16 例）与 `bench_policy_replay.py`
  （重放对照，token 必须与基线一致）。
- 既有超参杠杆（`max_num_seqs` 等）的验证沿 `docs/vllm-scheduling-20261102.md`
  的 6 组基准，不重复建设。

## 当前不足

- 水位在启动期定死（vLLM 无运行期 resize），「动态水位」只能通过重启或后续
  升级 vLLM 获得；目标 2 的「低水位触发」因此是静态阈值 + 步内收窄的组合。
- victim 三策略在生产路径不可选；对照结论以自管重放路径为据，迁移到 vLLM 路径
  需要请求流带 priority（客户端侧配合）或升级 vLLM。
- `bench_vllm_scheduling.py` 全部 7 组配置在 2026-11-23 复跑通过。修复单段
  cat 内核前该 bench 在 HEAD 上跑不起来——直接观察到的是 `baseline`（32 桶）
  和 harness 冒烟（16 桶）两种形状撞契约异常，其余组形状相同但未逐组
  实测。复跑后 token、步数、最大并发、每步请求构成与 2026-11-02 文档逐项
  一致。首跑时 `prefix` 解码效率一度只有 1.58（文档 1.98）、`budget40` 1.74，
  当时与 hidden-512 曲线基准并发；单独复测恢复到 **1.997 / 1.941**，与文档
  一致，且路由计数显示单段 cat 走 numpy 镜像仅 40 次（全部 concat 的 11%，
  kv_cache 命中 13824 次）——首跑的退化是测量环境的偶发，不是镜像路径的
  代价。墙钟各组漂移大（`seqs1` 2848→6737ms，`prefix` 2537→1988ms）且
  方向不一，本 bench 的墙钟只在同批内可比（2026-11-02 文档既有的结论）。

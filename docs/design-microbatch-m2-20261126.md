# M2 技术设计：genesim 真 microbatch（2026-11-26）

承接 `docs/design-multi-batch-fix-20261125.md` 第七节的 M2 预案，用户已确认立项。
上游事实：编译器侧 A 轴 M1 已落地（静态 B 合并执行、成本刀 = 合并 vs 循环差
(B-1)×权值字节）；genesim 侧仿真语义仍是一请求一前向。

## 一、目标与完成判据（照录预案，逐条可测）

1. `scheduler.execution_microbatch_size=2` 配置被接受（当前 NotImplementedError）；
2. 仿真时间线出现**合并算子事件**：一个 compute 事件服务 ≥2 个请求；
3. 与编译器成本口径对账一致：合并事件代价 = 线性项×B + 固定项一次，
   与循环 B 次之差恰为 (B-1)×固定项（对应 ir_cost 的权值字节刀）。

非目标：不改编译器；不追求最优调度策略（先做贪心同 op 合并）。

## 二、现状解剖（gene_sim_scheduler.py）

- 配置闸门 `:6879-6891`：`execution_microbatch_size != 1` 一律 NotImplementedError。
- 事件循环 `run()` 尾部：请求按 `max_inflight_requests` 准入，每请求每 forward_step
  的 op 就绪后进 `ready_ops[resource_key]` 堆。
- 派发 `dispatch_ops(:8514)`：每空闲资源弹**一个**头任务 `estimate_operator(op)`
  计代价（`vpu.execute_profile`，后端权威），推 `op_done` 事件。
- 完成处理 `op_done(:8756)`：按 `payload["request_index"]` 推进**单请求**依赖
  （internal/host 出边逐条发 transfer）。
- 每请求持有自己的 IR 实例与 op 对象（`_partition_compute_graph_with_runtime`
  按请求跑，runtime_query_tokens 随步相变），代价对 tokens 线性（pimir 单位路径：
  逐 token 线性项 + 固定项）。

## 三、方案

### 3.1 分组语义（与 M1 对齐）

microbatch 只合**同相、同形**的步：decode 步（tq=1）任意请求可并；prefill 步
只在 input_len 相等时可并。组内人数 ≤ min(m, 当前 active 数)。贪心：派发时
以队头任务为种子，在同资源就绪堆里找同 `op_id`+同 phase+同 tq 的其他请求任务
并成组。不足 m 就按实际人数跑（与执行器影子行不同——仿真不需要补影子，代价
按真实人数算）。

### 3.2 合并代价

种子 op 克隆一份，runtime tokens 乘组内人数（decode=×m、prefill=×人数），
`estimate_operator` 一次。对账不变式（profile 级断言，权重静止算子）：

    merged.memory_bytes ≈ Σ_rows memory_bytes − (B−1) × weight_bytes

`weight_bytes` 从 pimir 单位元数据取；断言失败即 ValueError（不静默）。
compute/latency 取合并 profile 的原值，不再 ×B。

### 3.3 事件模型改造

- `dispatch_ops`：弹头任务后走 `_form_microbatch(...)`（m=1 时恒单元素，零开销
  路径）；合并任务 payload 增 `members: [request_index...]`，`active_compute` 仍占
  该资源一份。
- `op_done`：对 `members` 每个请求各推进一遍依赖（出边 transfer 仍按请求逐条发，
  行激活搬运不合并）；时间线条目记 `members` 与 `microbatch_size`。
- `active_request_count`/`max_observed_inflight_requests` 语义不变（按请求计）。

### 3.4 配置与回显

- 校验：int 且 ≥1，bool 拒绝；>1 时必须 ≤ sidecar 并发块 `num_request_slots`
  （无 sidecar 则只查 int）。
- summary 落盘 `execution_microbatch_size`、`merged_op_events`（合并事件数）与
  `merged_request_op_executions`（Σ组内人数−组数，即省掉的执行次数）。

## 四、任务切分（每步先测后写）

| # | 切片 | 测试门 |
| --- | --- | --- |
| S1 | 校验放开 + sidecar 上限 | m=2 接受；m=0/-1/2.5/bool 拒；m>槽位拒绝 |
| S2 | `_form_microbatch` 分组 | decode 2 请求成组、prefill 异长不成组、m=1 不分组 |
| S3 | 合并 profile + 对账断言 | 权重静止算子断言差值恰 (B-1)×固定项；非权重算子按行求和 |
| S4 | 事件传播/时间线/依赖 | 合并事件完成推进两请求依赖；transfer 数 = 2×单请求 |
| S5 | 三臂对账端到端 | 同 trace：m=1 vs m=2 时间线断言（合并事件存在、总时降、
  省掉执行次数=Σ(B-1)）；与编译器 cost 刀对账一致 |
| S6 | summary 回显 | 三字段落盘断言 |

## 五、风险

| 风险 | 对策 |
| --- | --- |
| op 实例按请求独立，克隆跑 profile 可能污染缓存键 | 克隆走 `latency_cache_key` 之外的新键（含 microbatch 维度） |
| 时间线消费者假设单请求事件 | `members` 字段只增不改；旧字段保留单请求语义时取 `members[0]` |
| 贪心分组次序影响结果 | 只按堆序取，不找最优；文档写明这是策略不是定义 |
| prefill 同长概率低 | 允许不成组，退单请求路径——与执行器不同，不补影子 |

## 六、实施记录（2026-11-26，全部落 genesim 仓）

### 6.1 切片完成情况

| # | 内容 | 结果 |
| --- | --- | --- |
| S1 | `config_loader` 校验放开：`execution_microbatch_size` 正整数 ≥1（bool/0/2.5 拒），m=2 被接受 | 绿 |
| S1 | `_check_compiler_concurrency` 增 C5：合并宽度 > min(num_request_slots, act_pool_slots) 即 RuntimeError；v3 sidecar 无并发块静默跳过 | 绿 |
| S2 | `_form_microbatch(seed_task, heap, limit)`：贪心凑同 op_id+phase+tq 且异 request_index 的组，异形条目原样放回堆 | 绿 |
| S3 | `_get_merged_operator_with_runtime`：token 项逐行求和、constant 恰记一次；对账断言 data_bytes 与 flops 同一把刀（Σ rows − (B−1)×固定项） | 绿 |
| S4 | 派发/完成/时间线：合并事件一次占资源、一次 `change_stage_activity_count(-1)`；`members` 逐请求推进依赖与 transfer（不合并）；时间线增 `members`/`microbatch_size` | 绿 |
| S5 | e2e：双 decode 请求 m=2 全步合并（4 事件全 size=2）、m=2 总时 < m=1、prefill 异长不成组 | 绿 |
| S6 | summary 回显：`cross_request_tensor_batching`（真开关值）、`merged_op_events`、`merged_request_op_executions` | 绿 |

### 6.2 测试结果

- `pipeline_execution` 53 通过（含 6 个新用例：2 单元 + 4 e2e）；`config_loader` 40 通过；`compiler_placement` 159 通过（含 3 个新 sidecar 用例）。
- 全仓 `--test all`：除 predictor `test_collect`（4 errors）/`test_dataset`（1 failure）——修复轮已定性的存量陈旧基线问题（canonical 指纹 3780 vs 3781、schema v7/v8），其余全部通过。

### 6.3 测试抓出的实现 bug（已修）

1. **constant 记了 B+1 次**：`terms` 以 `_runtime_cost_terms(0,0)` 起始（自带 constant=1），循环又逐成员 +1。修正为零初始化求和后置 `terms["constant"] = 1`。单位测试的 84/80 断言直接抓出。
2. **flops 对账公式错**：原写 `merged.flops ≈ Σ rows`，只对无固定项算子成立；改为与 data_bytes 同一刀：`Σ rows − (B−1)×固定项`（无固定项时退化为按行求和）。
3. **`microbatch_size` 未绑定**：`dispatch_ops` 闭包引用了不存在的局部名（只有 `execution_microbatch_size`），首次 e2e 即 NameError。补 `microbatch_size = execution_microbatch_size`。

### 6.4 与设计文档的命名/口径对齐及说明

- 命名照文档：分组函数 `_form_microbatch`（初稿叫 `_collect_microbatch_members`）、summary 字段 `merged_request_op_executions`（初稿叫 `merged_saved_executions`）。
- 对账断言覆盖 flops+bytes 同一刀（文档 3.2 只写 memory_bytes 不变式；目标 3 的「线性项×B + 固定项一次」是通用口径，此处为显式化而非偏离）。
- mram 实测路径（`mram_traffic_bytes > 0`）合并事件仍取实测值原样计费、对账跳过——对账只管系数口径的权重静止算子，与 S3 门一致。
- 合并条件在文档三条件（op_id/phase/tq）之外还要求异 `request_index`：同人前后步不收进同组。

### 6.5 改动量（genesim 仓，未提交）

`+433 / -67`：`scheduler/gene_sim_scheduler.py +297/-67`（含重构共享绑定 `_bind_operator_runtime`）、`tests/sim/test_pipeline_execution.py +146`、`tests/sim/test_compiler_placement.py +40`、`tests/sim/test_config_loader.py +11/-5`、`config_loader.py +6/-5`。

### 6.6 遗留

- predictor 陈旧基线（test_collect 指纹、test_dataset schema）另轮修。
- M1 执行器影子行与 M2 仿真不补影子的口径差已按文档「策略不是定义」保留；贪心分组次序影响亦然。

# 技术设计文档：多 batch 审计 P0 修复

> 文档编号：design-multi-batch-fix-20261125
> 创建日期：2026-11-25
> 需求来源：`docs/request-multi-batch-fix-20261125.md`（已确认）
> 约定：本文档经用户确认后，实现严格按第八节任务 DAG 执行；偏差按需求文档第五节分级记录。

## 一、总览

```
G3 删空文件 ──────────────────────── 分钟级，无依赖
G5 封顶告警 ─┐
G6 summary ──┼─ 独立小修，先做（各自带单测）
G4 CLI 透传 ─┘
     │ 依赖：G4 完成后 CLI 才能扫 B
G1 sidecar 并发契约 ◄─ 需要 G4 提供扫描入口做翻转验证
     │
G2-M1 A 轴（静态 B 编译参数 → 导出形状 → 组解释器合并 GEMM → 成本公式）
     │
G7 集成测试 ◄─ 聚合 G1+G2-M1 的链路，最后收口
```

## 二、G1：sidecar 并发契约

### 2.1 写侧（编译器仓）

`genesim_bridge/placement_export.py::export_placement_to_genesim` 新增 kwarg
`concurrency: "ConcurrencyContract | None = None"`。sidecar 版本 3→4，新增顶层块
（紧随 `hw_budget` 的既有"写入→加载核对"模式，`placement_export.py:977-983`）：

```json
"concurrency": {
  "num_request_slots": <compiled.num_request_slots>,
  "num_parallel_slots": <compiled.num_parallel_slots>,
  "act_pool_slots": <window_pool，来自模板/plan 派生，不是调用方自报>,
  "kv_pool_slots": <compiled.kv_pool_slots>,
  "blocks_per_request": <由 mem_plans/kv_specs 派生>,
  "kv_slot_tokens": <compiled.kv_slot_tokens>,
  "max_seq": <compiled.prefill_seq_len + decode 包络>
}
```

数据唯一来源是 `CompiledModel`（`runtime/compile.py:40-60` 已有全部字段：
`num_request_slots/num_parallel_slots/act_stride/kv_slot_tokens/kv_pool_slots/
prefill_seq_len/mem_plans`）。调用方两处：
`scripts/export_pp_placement.py:203`（已有 `compiled` 在手，直接传）、
`scripts/run_full_pipeline.py` 的编译→导出段（同传）。

写侧规则：给了 `concurrency=None` 时 sidecar 停在 v3（行为不变）；
给了就写 v4。**不允许**调用方手填数值——接口只收 `CompiledModel`，从根上排除抄写错位。

### 2.2 读侧（genesim 仓）

`src/scheduler/gene_sim_scheduler.py::_load_compiler_placement`(:575) 的验证链
（现依次调 `_validate_compiler_placement/_validate_model_identity/_validate_entry_classes/
_validate_hw_budget/_check_placed_footprint`）追加 `_validate_concurrency(sidecar, path)`：

| 检查 | 规则 | 动作 |
| --- | --- | --- |
| C1 存在性 | `version >= 4` 且无 `concurrency` 块 | RuntimeError，指明字段与导出命令 |
| C2 兼容 | `version == 3` | `log_warn` 恰一次（"v3 无并发块，无法核对并发一致性，建议重新导出"），放行 |
| C3 并发上限 | `min(仿真请求数, effective_max_inflight) > min(concurrency.num_request_slots, concurrency.act_pool_slots)` | RuntimeError，两侧数值入错误信息 |
| C4 序列长度 | trace 单请求最大 token 数 > `concurrency.max_seq` | RuntimeError（KV 公式包络被突破） |

C3 的 `effective_max_inflight` 复用 `_effective_max_inflight_requests`(:5940) 的既有解析，
在其返回处挂钩核对，保证"配置并发"与"编译并发"只有一个真相源。
`execution_microbatch_size` 强制 1 的校验（:6793-6800）本轮不动（M2 边界）。

### 2.3 G1 判据翻转验证

复用审计 probes（`test-results/multi-batch-audit-20261125/probes/e1/real_scale_b_scan.py`
+ `compare_b_scan.py`，复制进新一轮产物根改造成回归脚本）：B∈{1,2,4} 导出 →
`sidecar_sha_equal` 必须为 false，且逐字段对账 B=4 与 B=1 的并发块差值可解释；
注入/删块/配置矛盾三组负例 → 启动即失败。

## 三、捆绑小修（G4/G5/G6/G3）

### G4 CLI 透传

- `scripts/export_pp_placement.py` argparse(:87-118) 增 `--num-request-slots
  --act-pool-slots --num-parallel-slots`，透传 `compile_llama2`(:382-389 既有同名参数)。
- `run_full_pipeline.py --max-requests`：除现有 `trace.num_requests`（:1892-1893）外，
  在编译→导出段（产 sidecar 的 B→D 步骤）将同一数值映射为 `num_request_slots`
  （上限 clamp 到 `act_pool_slots` 允许范围并在日志打印映射结果），透传 `compile_llama2`。
  实现落点按 BCD 步骤函数签名定位。

### G5 封顶告警

`runtime/compile.py:533-549` 自动定容分支：发生 `min(request_capacity, _max_slots)` 收缩时
`warnings.warn`（内容：请求槽数/所需 pool/实际封顶 pool/预算字节）。显式超订阅
（`kv_pool_slots` 显式且不足）维持现状抛 `ValueError`（:483-485）。
测试：pytest `warns` 捕获 + 重跑审计 `capacity_probe` 场景（B=4096 出告警且 1628 不变、
显式 20000 仍抛错）。

### G6 summary 回显

`genesim src/main.py:333-353` 的 summary 组装处，把 results 内存中已有的
configured/effective/max_observed_inflight 三键写盘（`gene_sim_scheduler.py:9909-9921`
的来源键为准）。测试：tiny 仿真跑一次，读 summary.json 断言三键存在且非空。

### G3 删空文件 + 文档

- 删 `tests/assert_node_matches_ref.py`；
- 编译器仓 `CLAUDE.md` 两处（目录职责表 :31、测试节 :68）改指
  `tests/test_parallel_requests.py` / `tests/test_multi_request_decode.py`
  （多请求 token 级逐字一致）与 `tests/test_executor_llama2_7b.py`（logits 容差
  max<0.2 / mean<0.02）；
- 工作区根 `CLAUDE.md` 的"验证判据是 tests/assert_node_matches_ref.py"句同步改写。

## 四、G2-M1：A 轴（静态 B 穿编译器与执行器）

### 4.1 核心决策：B 是编译期静态参数

与 `prefill_seq_len` 同待遇：`compile_llama2(..., batch_size: int = 1)`。
**不进 dynamic_shapes、不引入新符号维**——每份蓝图对应一个确定的 B，符合"编译期产静态蓝图"
的仓定位，也把 contracts/`cost_extractor` 的改动面压到最小（形状里是字面 1/2/4，不是新符号）。
T 维维持现有动态符号机制不动。

### 4.2 编译侧改动

- `runtime/compile.py:429-438` 导出：prefill 输入 `input_ids [B,T]`、
  `causal_mask [B,1,T,T]`、`position_ids [B,T]`；decode `input_ids [B,1]`、
  `position_ids [B,1]`。掩码按 batch 广播（每个请求同一因果掩码）。
- 批量导出的图里激活张量自然带 batch 维（静态字面 B），流经既有
  `TensorShardDetail.local_shape` / node.meta，不新增 contracts 字段；
  实现时按仓纪律 grep 调用方核对 3 维形状的兼容性。
- `memory/mem_planner.py` 激活区：窗口深 `act_pool_slots` 与 batch 解耦不变
  （B 个请求占用 B 个窗口，池深 ≥ B，既有约束 `parallel_slots = min(..., num_request_slots)` 
  已保证）；B > 池深时编译报错（新校验，防静默截断）。

### 4.3 执行侧改动（组解释器）

现状：`step_request`（`runtime/executor.py:174`）逐请求跑 `execute_plan`（decode 每
请求一次、T=1）；wave 只在调度层分组（`plan_wave` :295），执行不合并。

新增**组执行路径** `execute_plan_group(compiled, hal, slots, phase)`，与逐请求路径并存，
`run_one_step`/decode 循环按 wave 调用：

1. **op 同步解释**：B 份窗口计划共享同一算子序列（同一模板物化）。按算子序号逐个推进；
   每个算子位先判"可合并"，可合并则 B 窗口一次执行，不可合并则退回逐窗口执行。
   保证层间数据依赖（GEMM→norm→GEMM 交替）不被打破。
2. **可合并判定**（全部满足）：算子类 = GEMM（matmul 及 fused contraction 主算子）；
   B 个窗口该算子的输入形状一致（decode 恒 T=1 天然满足；prefill 要求同长，
   M1 仅对等长 prefill 组合并，不等长组退回逐请求）；目标 DPU 与分片一致。
   **不可合并**：paged attention（逐请求读各自 KV 块表，语义天然按请求）、采样、
   形状不齐的算子。
3. **合并执行机制**：激活窗口是统一 `act_stride` 步长的池内切片（`WindowTemplate`，
   `runtime/materialize.py` 物化）。B 窗口同形状 ⇒ 合并输入是池缓冲上的规则跨步视图
   `[B,T,K]`（`as_strided`/reshape，零拷贝），一次 GEMM 得 `[B,T,N]`，输出按跨步视图
   写回各窗口。权重只参与一次计算——这就是 A 轴收益的物理含义。
4. **数值纪律**：合并 `[B*T,K]@[K,N]` 与逐请求 `[T,K]@[K,N]` 必须逐 token 一致。
   风险：BLAS 对不同 M 的分块可能改变求和序。对策：numpy 后端 GEMM 落点保证
   按行固定序计算（现有 float16 路径已满足跨调用逐字一致，合并只改 M 维）；
   若实测不一致，退化为按 T 行分块的批量调用（仍是权重单次读取，M1 语义不破）。
   该等式就是 G2 的主验收测试。
5. **回归护栏**：B=1 时组路径退化为现有逐窗口路径的等价形式；全量回归保证
   单请求行为逐字节不变。
6. **hal_vendor**：合并命令的形状由组解释器派生，vendor 后端接口不变；
   "vendor 内核按 M=B 编 tile" 属算子编译器后续工作，本轮不动（记录为已知边界）。

### 4.4 成本侧改动

- `genesim_bridge/ir_cost.py` matmul 公式（:345-354）与 cost_extractor 的形状解析
  扩为"前缀维展平"：flops = 2·(∏前缀维)·K·N，data_bytes 权重项只计一次
  （输入/输出按元素数）。paged_attn（:356-366）不动。
- **新判据刀（替换同工异形）**：合并形态 `cost([B,T,K]×[K,N])` 与循环形态
  `B × cost([T,K]×[K,N])`——flops 相等、data_bytes 相差 `(B-1)×权重字节`。
  测试断言两形态可区分且差值恰为一个公式项。

## 五、G7：B=4 全链路集成测试

`tests/test_multi_batch_pipeline.py`（编译器仓，常规回归集，不带 slow）：

1. tiny 4 层 Llama 构造复用审计 `probes/e4/env_knob_probe.py` 的先例；
2. `compile_llama2(tiny, batch_size=4)` → `export_placement_to_genesim(concurrency=…)`
   → sidecar v4 落 tmp；
3. subprocess 调 genesim（`run.sh --config <tmp>`，同 `run_full_pipeline._genesim_sim_command`
   的双路径兜底：无 .venv 时退 `src/main.py`），配置 `trace.num_requests=4`、
   `scheduler.max_inflight_requests=4`；
4. 断言 `completed_requests == 4` 且 summary 含 G6 三字段；预算：tiny 仿真墙钟
   ≤ 3 分钟（审计 tiny 臂实测秒级，留 3× 余量）；超时判失败。
   genesim 路径经 `paths.json`/`GENESIM_ROOT` 解析，缺 venv 时显式 skip 并留原因。

## 六、验证方案（判据翻转清单）

| 审计证据 | 原判据 | 本轮翻转为 |
| --- | --- | --- |
| EB-1 preflight 四件套 | 归一化 diff 空 | B 进图后编译产物随 B 变化 |
| EB-2 sidecar 三档 sha | 全同 | 三档互不相同，并发块逐字段对账 |
| EB-3 capacity | 自动封顶静默 | 封顶必现 warning |
| EB-4 microbatch 拒绝 | 三层拒绝（保持） | 不翻（M2 边界，如实记录） |
| EB-10/EB-13 全链路测试 | 0 例 | G7 ≥1 例 |
| EB-11 同工异形 | 不可区分 | 4.4 新刀：合并 vs 循环 data_bytes 可区分 |
| S-P0-3 空文件 | 0 字节存在 | 删除 + 引用零命中 |
| S-P1-1 max-requests | 只进仿真配置 | 编译并发同步生效 |
| S-P2-1 静默封顶 | 无告警 | warning 带双侧数值 |
| S-P2-2 summary | NOT-IN-SUMMARY | 三字段落盘 |

命令级验证：编译器 `python -m pytest tests/ -q`（收尾全量）；genesim 相关 test_*.py；
B∈{1,2,4} 扫描脚本重跑（2.3 节）；G2 主等式测试（4.3-4）。

## 七、风险与边界

| 风险 | 对策 |
| --- | --- |
| 合并 GEMM 破坏逐 token 一致（BLAS 求和序） | 4.3-4 分块兜底；主等式测试把关 |
| 3 维激活形状流入既有 contracts/meta 调用方 | 实现前 grep 核对（仓纪律），逐处确认 |
| 组解释器与 lane/异步 HAL 交互引入竞争 | 合并算子单命令提交，lane 语义不变；并发回归测试 |
| run_full_pipeline BCD 段透传点比预期深 | G4 先行，落点在实现时按签名锚定并记录 |
| tiny 集成测试环境抖动（venv 缺失） | 双路径兜底 + 显式 skip 带原因 |

**M2 边界（本轮不做，验收时请示）**：genesim 真 microbatch 执行（放开
`execution_microbatch_size` 强制 1，`gene_sim_scheduler.py:6793-6800`；把 A 轴合并
形态作为事件进入仿真时间线）。完成判据预案：microbatch=2 配置被接受、仿真时间线
出现合并算子事件、与编译器 cost 口径对账一致。工作量预估：genesim 调度器事件模型
改造 + 配置校验放开 + 三臂对账，约 2–3 天。

## 八、任务 DAG

| # | 任务 | 依赖 | 产物 | 测试门 |
| --- | --- | --- | --- | --- |
| T1 | G3 删文件+文档 | 无 | 两份 CLAUDE.md 修订 | grep 零命中 |
| T2 | G5 封顶告警 | 无 | compile.py warning | warns 测试 + capacity 场景 |
| T3 | G6 summary 回显 | 无 | main.py 三键 | tiny 仿真断言 |
| T4 | G4 CLI 透传 | 无 | 两脚本 argparse+映射 | CLI 设 B=4 → 并发块=4 |
| T5 | G1 写侧 v4 | T4 | placement_export v4 | 三档 sha 互异 + 字段对账 |
| T6 | G1 读侧核对 | T5 | scheduler `_validate_concurrency` | 三负例失败 + v3 告警回归 |
| T7 | G2-M1 编译侧（静态 B 导出） | — | compile.py batch_size | 编译产物随 B 变化 |
| T8 | G2-M1 组解释器 | T7 | executor `execute_plan_group` | 主等式（合并 vs 逐请求逐字一致）+ B=1 回归 |
| T9 | G2-M1 成本公式 | T7 | ir_cost 前缀维 | 新刀测试（合并 vs 循环可区分） |
| T10 | G7 集成测试 | T5,T8 | tests/test_multi_batch_pipeline.py | completed=4 + summary 三键 |
| T11 | 全量回归 + 判据翻转清单核验 | T1-T10 | implement 文档 | 第四节清单逐条实测 |

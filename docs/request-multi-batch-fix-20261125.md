# 需求文档：多 batch 审计 P0 修复（G1–G7）

> 文档编号：request-multi-batch-fix-20261125
> 创建日期：2026-11-25
> 需求来源：审计报告 `docs/review-multi-batch-20261124-round01.md` 第四、五节 + 用户三项决策
> 流程约定：本文档经用户确认后，才进入技术设计；技术设计经确认后，才进入实现；实现严格以设计文档任务 DAG 为准。

## 一、背景

2026-11-25 的多 batch 证据级审计（round01）裁决：请求级并发的内存蓝图与仿真调度是真实的，
但存在三条 P0 断裂——

| 编号 | 一句话 |
| --- | --- |
| S-P0-1 | 编译器按并发规划的内存蓝图与 genesim 的仿真并发**静默错配**：sidecar 无并发字段，注入后被静默忽略 |
| S-P0-2 | 张量 batch 维（A 轴）结构性恒 1：图输入 `[1,T]`、算子编译 M=1、成本公式无 batch 项 |
| S-P0-3 | 仓文档宣称的逐节点对拍器 `tests/assert_node_matches_ref.py` 是 0 字节空文件 |

另有 4 条直接服务本轮验证的小缺口（S-P1-1/S-P1-2/S-P2-1/S-P2-2/S-P2-3，见 G4–G7）。
用户已拍板：**A 轴本轮立项实现**；**空对拍器删除并改文档**；**4 条小修捆绑本轮**。

## 二、范围

**做**：G1–G7（第三节），落 `flagos-pim-compiler` 与 `genesim` 两仓，全部保持未提交。
**不做**：CEVA/GML 链路任何改动；`/data/fjg/flagOS` 原环境；性能调优（性能不回归是约束不是目标）；
genesim 真 microbatch 执行模型（M2，见 G2 分期）；历史行为改判。

## 三、核心目标

### G1（修 S-P0-1）sidecar 并发契约：编译并发随产物跨仓，genesim 严格核对

**现状**：B_compile=1/2/4 导出的 sidecar sha 全同（审计 EB-2 `sidecar_sha_equal=true`）；
向 sidecar 注入并发块，genesim 静默忽略（EB-14 逐位相同）。

**目标**：
1. `export_placement_to_genesim` 产出的 sidecar 携带并发块（并发槽位、池深、块表等编译期真值），
   版本号随新字段升级；数值来自 `compile_llama2` 的编译结果，不是调用方自报。
2. genesim 加载新版本 sidecar 时：并发块缺失**报错拒绝运行**；仿真侧并发配置与编译并发宽度矛盾**报错拒绝运行**。
3. 旧版本 sidecar（存量产物）保留可运行，但加载时打印一条明确的告警（提示重新导出）。

**验收判据**（审计判据翻转）：
- 重跑 B∈{1,2,4} 扫描：sidecar sha 三档**互不相同**（`sidecar_sha_equal` 翻转为 false）；
- 并发块数值与编译内存计划逐字段一致（同一来源，非抄写）；
- 删除并发块或配置矛盾 → 启动即失败，错误信息指明字段与两侧数值；
- 旧 sidecar 回归：现有 genesim 测试全绿，日志含且仅含一次告警。

### G2（修 S-P0-2，A 轴立项）张量 batch 维穿编译器与执行器

**现状**：图输入 `[1,T]`/`[1,1]`、decode `[[0]]`；算子编译 M=1；同工异形
（B1×seq128 vs B4×seq32）成本完全相同（EB-11）；执行器波内逐请求独立执行 GEMM。

**目标（本轮 M1：编译器 + 执行器）**：
1. 图导出形状改 `[B,T]`（prefill）/`[B,1]`（decode），dynamic_shapes 含 batch 维，
   B 进编译产物（placed IR / 算子形状）。
2. 执行器：同一 wave、同一放置位置的 B 个请求，在同层同算子上**合并为单次 GEMM**
   （M=B×tokens，权重单次参与计算），不再逐请求独立调用。
3. 数值判据：合并执行与逐请求单跑 **token 级逐字一致**（float16 容差 0，同
   `test_multi_request_decode` 的断言风格）；dtype 记录进测试。
4. 成本模型：`ir_cost` 的 GEMM 项按合并后的 M=B×tokens 计费，data_bytes 能区分
   「合并一次」（权重读 1 次）与「循环 B 次」（权重读 B 次）——新判据由设计文档定义，
   替换已失效的同工异形判据。

**分期边界**：genesim 侧真 microbatch 执行（放开 `execution_microbatch_size` 强制 1，
审计 `gene_sim_scheduler.py:6793-6800`）为 **M2**，本轮不改；设计文档须给出 M2 的
完成判据与工作量估计，M1 验收时由用户决定是否同轮继续。

**验收判据**：
- B∈{2,4}：合并执行与逐请求单跑 token 级逐字一致（新增测试断言）；
- B=1 全链路行为**逐字节不变**（全量回归通过，现有对拍数值不变）；
- 编译产物（placed IR 的算子形状、ir_cost 输出）随 B 变化，且能区分合并与循环两种形态；
- 审计 EB-1 的「四件套归一化 diff 空」翻转为「随 B 变化」。

### G3（修 S-P0-3）删除空对拍器，文档改指真实判据

**现状**：`tests/assert_node_matches_ref.py` 0 字节（自初始提交 f8ac5c6 即空）；
仓 CLAUDE.md 两处（目录职责表、测试节）宣称其为对拍判据。

**目标**：
1. 删除该文件；
2. CLAUDE.md 两处引用改为指向真实承担对拍职能的测试：
   `tests/test_parallel_requests.py` / `tests/test_multi_request_decode.py`
   （多请求 token 级与单跑逐字一致）、`tests/test_executor_llama2_7b.py`
   （单请求 logits 容差 max<0.2 / mean<0.02）。

**验收判据**：文件不存在；全仓（含两份 CLAUDE.md）不再引用该文件名；
`git grep assert_node_matches_ref` 零命中。

### G4（修 S-P1-2 + S-P1-1）并发参数出 CLI，一个旋钮穿全链

**目标**：
1. `scripts/export_pp_placement.py` 新增 `--num-request-slots / --act-pool-slots /
   --num-parallel-slots`，透传 `compile_llama2`；
2. `scripts/run_full_pipeline.py --max-requests` 除写 `trace.num_requests` 外，
   同步驱动编译侧并发槽位（B 一个旋钮从图编译穿到仿真配置）。

**验收判据**：CLI 设 B=4 导出 → sidecar 并发块为 4（与 G1 联动）；
`--max-requests 4` 全链路 → 编译并发槽位=4 且 trace 请求数=4（审计 S-P1-1 翻转）。

### G5（修 S-P2-1）自动定容封顶告警

**目标**：`runtime/compile.py` 自动 KV 定容发生封顶时打 warning，
内容含「请求的并发度/所需槽数」与「实际封顶槽数」；显式超订阅路径维持现状（继续抛错）。

**验收判据**：重跑审计 `capacity_probe` 场景：B=4096 自动档出现 warning 且 plan 数值与
审计记录一致（1628）；显式 20000 档仍抛 `ValueError`。

### G6（修 S-P2-2）summary 回显并发语义

**目标**：genesim `summary.json` 落盘并发三字段：configured（配置值）、
effective（实际生效值）、max_observed（运行期峰值 inflight）。字段已存在于内存 results，
只差写出（`src/main.py`）。

**验收判据**：任一 genesim 仿真结果目录的 summary.json 含三字段且数值与运行日志一致；
16 臂横查不再出现「NOT-IN-SUMMARY」（审计 S-P2-2 翻转）。

### G7（修 S-P2-3）B=4 全链路集成测试

**目标**：新增一条「编译（tiny 模型，B=4）→ oplevel 精化 → genesim 真仿真」的集成测试，
断言 `completed_requests == 4`；可复用审计 probes 的链路逻辑，产物入 tmp 目录。

**验收判据**：该测试进入常规回归集（不带 slow 标记），在干净环境独立通过；
审计 EB-13 的「全链路 0 例」翻转为 ≥1 例。

## 四、全局验收

1. 编译器仓全量回归 `python -m pytest tests/ -q` 通过；genesim 相关 test_*.py 通过。
2. 第四节各判据逐条核验并记录实测值（判据翻转清单写进实施文档）。
3. 每步改动报告净增删行数；跨仓接口改动同步检查 `genesim/scripts/` 下的调用方脚本。
4. 全程不 commit；不产生对既有产物目录的覆写（实验产物入新一轮专有目录）。

## 五、约束

- 双仓改动保持未提交，交用户审后另行下令。
- 性能不回归：G2 合并 GEMM 不得使 B=1 路径变慢（回归护栏见 G2 验收）。
- 实现顺序：G3（分钟）→ G4/G5/G6（小时）→ G1（天级）→ G2-M1（大头），
  每步先写测试确认失败再实现；偏差分级记录（实现细节直接做并记录；
  接口/范围偏差显著标记并入待确认；不可逆动作停下来问）。

## 六、参考

- 审计报告：`docs/review-multi-batch-20261124-round01.md`（结论矩阵、证据块 EB-1–EB-14、问题清单）
- 审计产物根：`test-results/multi-batch-audit-20261125/`（B 扫描、注入探针、probes 脚本可复用）
- 既有契约先例：sidecar `hw_budget`/`moe_config` 的「写入→加载核对」往返模式
  （`genesim_bridge/placement_export.py`、`genesim src/scheduler/gene_sim_scheduler.py::_load_compiler_placement`）
- KV 公式：`memory/kv_layout.py:84-108`（`bt_slots×64 + pool_slots×1,048,576`，审计 EB-2 已验证）

## 七、留给设计文档的问题

1. sidecar 新版本号的兼容语义：旧 sidecar 告警一次的具体判定与文案；
2. G1 并发核对与 `_effective_max_inflight_requests` 的耦合点（矛盾判定的精确规则）；
3. G2 合并 GEMM 的成立条件（TP>1 时同层算子分片在不同 DPU 上，合并只在同 DPU 同算子内成立；
   KV/激活窗口布局是否需要合并形状的变体）；
4. G2 新成本判据的精确定义（替换同工异形）；
5. G7 集成测试的 tiny 模型选型与运行时长预算。

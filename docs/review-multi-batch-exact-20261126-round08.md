# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round08
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前七轮未提交修复，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。exact 数值主链、静态 B 分组、影子恢复、C1–C5 共享入口和 M2 依赖推进等既有修复仍在，但历轮成本修复没有贯通真实 PIM 后端的最终 profile。

　　共确认 3 项问题：1 项严重、1 项中、1 项低。真实 `PIMVPU` 会按完整 trace 的重复次数和单一行占比重新计算服务账，使 exact 的命中并集与 M2 的固定项节省在绑定之后再次失真；NumPy 整数还可通过编译却在 sidecar 落盘时失败。总体结论为**本轮评审不通过**：G1 已完成，G2–G5 部分完成。

## 二、修改建议

### 问题1（严重）: PIM重复计固定项，导致成本时延失真
**问题说明**：需求 G2/G3 与设计不变量要求 exact 的行项按 `k_e`、权重固定项按命中并集，M2 的固定项只计一次、线性项按物理行数计，且 timeline、summary 与资源占用同源。当前调度器只在绑定后的 `Operator.flops/data_bytes` 上对账；真实 `PIMVPU` 随后又以完整单位 trace 的 `repetitions` 计算时延，并以 `trace.memory_bytes × repetitions × moe_cost_fraction` 覆写最终 `memory_bytes`，没有继承上述固定/行项结构。**本次实际验证**：两个 decode 请求合并 GEMM 的绑定结果为 `flops=120、data_bytes=80`，但真实 `_execute_pipeline + PIMVPU` 产出单个双成员事件 `memory_bytes=144、latency=200`，与两次独立执行的合计 `144/200` 完全相同，同时 summary 却记 `merged_op_events=1、merged_request_op_executions=1`。另一反向探针中，`E=4/top_k=1/Tq=4` 的 exact prefill 专家绑定为 `64×(1-0.75^4)+8×1=51.75` 字节，后端 profile 却为 `72×4×0.25=72` 字节；共享归约对照仍为全量 `96` 字节、`fraction=1`，说明合法非专家路径不应被一并改写。
**根本原因**：运行期成本契约在 `Operator` 绑定层被折叠成总量和一个 `moe_cost_fraction`，PIM 后端只能对完整 trace 做乘法，无法区分“固定项一次/命中并集”和“行项按行数”。round01 问题 4、round03 问题 2、round04 问题 4/5 及 round05–07 的包络修复均只调整调度器绑定或对账；测试主要使用直接消费 `op.data_bytes` 的 `RuntimeCostVPU`，真实 PIM 用例又只断言整数形状和 repetitions，未核对最终 profile，因此同一根因跨七轮未闭合。受影响的是带 trace 的可合并 PIM 算子、`expert_work/expert_comm` 的 prefill/decode，以及其 timeline、`op_type_metrics`、`memory_metrics`、设备忙碌和 merged 计数；逐行算子的重复服务本就是正确语义，GPU/CPU 与共享归约也不应被套用该修复。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:466-506`（M2 绑定）、`:603-640`（exact 绑定）、`:8874-8961`（只对绑定总量对账）、`:9009-9029`（资源账采用后端 profile）；`genesim/src/vpu/vpu.py:276-345`（完整 trace 重复与单一 fraction）、`:456-531`（`execute_runtime(repetitions=...)`）、`:570-581`（重复次数）；`genesim/src/pim/pim_trace_loader.py:212-240`（真实 trace 必带 `memory_bytes`）；`genesim/tests/sim/test_pipeline_execution.py:3931-3951`（真实 PIM 用例未核对成本）、`genesim/tests/sim/test_vpu.py:394-440`（只锁定单请求重复语义）。
**修改思路**：把固定项与逐行项作为统一的运行期服务成本契约传到 PIM profile/trace 层，而不是只在调度器总量上打补丁。M2 应执行或计费为真正的 B 行批量服务，固定权重及固定周期一次、线性项按 B；exact 应分别对固定项使用命中并集、对行项使用 `k_e`，不能再用单一 fraction 缩放整份 trace。若后端尚无结构分解能力，应先为 trace/profile 建立显式固定/行项分解契约，并在调度器对最终 profile 的 flops、bytes、latency 再对账；不得仅把 `memory_bytes` 强制改回绑定值而留下时延重复。常驻测试需用真实 `PIMVPU` 假 trace 覆盖 M2 满组/不足组、exact prefill/decode、B=1、共享归约和逐行服务对照，证明最终时间线与资源账而非只证明绑定值正确。

### 问题2（中）: 整型真源未统一，导致sidecar落盘失败
**问题说明**：round07 的严格 schema 要求并发参数是非布尔正整数，v4 写字段来自 `CompiledModel`，读侧不再转型。当前编译入口却用 `numbers.Integral` 接受 NumPy 整数并原样保存，`concurrency_payload` 也原样返回，而标准 JSON 序列化和 GeneSim 读侧只支持内置 `int`。**本次实际验证**：真实 tiny `compile_llama2(act_pool_slots=2, batch_size=np.int64(2))` 编译成功；`concurrency_payload` 的 `batch_size` 类型为 `int64`，随后 `json.dumps(payload)` 抛出 `TypeError: Object of type int64 is not JSON serializable`。内置 `int` 的既有合法路径不受影响，因此不能把 NumPy 整数的晚失败误当成对所有整型的合理拒绝。
**根本原因**：round07 问题 3 只在输入校验和 v4 加载两个端点收紧类型，没有规定“接受后是否规范化”的共同契约；`Integral` 的接受集合大于下游 JSON 与读侧的接受集合，且写字段不做规范化。该根因覆盖全部七个可选/固定并发参数，而非只影响 `batch_size`；既有类型矩阵只测浮点、布尔、数字串和零，未覆盖编译器已经明确接受的 NumPy 整数，属于上一轮同类边界未闭合。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:382-390`（接受 `Integral`）、`:434-444`（原值透传）、`:692-715`（原值写入 `CompiledModel`）；`flagos-pim-compiler/genesim_bridge/placement_export.py:855-879`（原值写入并发块）、`:1214-1216`（标准 `json.dumps`）；`genesim/src/scheduler/gene_sim_scheduler.py:6256-6272`（只接受内置 `int`）；`flagos-pim-compiler/tests/test_compile_batch_size.py:139-161`（类型矩阵缺口）。
**修改思路**：为编译、sidecar 落盘和 GeneSim 加载定义同一种规范整型。可选择在校验后立刻把所有 `Integral` 规范化为内置 `int`，再让后续计算、`CompiledModel` 和 sidecar 只消费规范值；或在编译入口同样只接受内置 `int`，与读侧一致并给出参数名明确的错误。不得只在 JSON 序列化处捕获 `TypeError` 后掩盖上游类型分裂。回归应覆盖全部并发参数的 NumPy 整数路径、内置整数正例及既有非法类型矩阵，并实际完成 sidecar 写盘后由 GeneSim 读回核对。

### 问题3（低）: 现行注释停留旧语义，导致维护误导
**问题说明**：项目规范要求注释与当前实现一致，用户也要求清理失效文档和测试表述，但历史过程文档的旧口径不单独作为代码缺陷。当前仍有四处活代码/测试 docstring 描述已被本轮改动替代的行为：`run_one_step` 仍称 wave 内并发、wave 间串行，静态 B 实际已跨 wave 摊平分组；`compile_llama2` 仍称 GeneSim 读侧用 `int()` 改写；`test_group_execution` 仍称不足 batch 回逐请求，实际为影子补齐；`test_multi_batch_pipeline` 仍称 GeneSim 一请求一前向，M2 已实现物理组与张量合并。此处仅为**仅核对实现但未执行**，不作为行为测试失败。
**根本原因**：round05–07 修改分组、影子补齐和读侧 schema 时只在变更局部追加说明，没有同步模块级公开契约和既有测试说明。相同根因会使后续维护者按旧路径寻找分支、误判合法行为，也会削弱上述成本与 schema 回归测试的可读性；历史 request/design/implement/review 中的旧表述不在本问题范围内。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:477-481`；`flagos-pim-compiler/runtime/compile.py:431-433`；`flagos-pim-compiler/tests/test_group_execution.py:1-6`；`flagos-pim-compiler/tests/test_multi_batch_pipeline.py:1-7`。
**修改思路**：按当前唯一执行契约一次性清扫这些活注释：静态 B 说明跨 wave 兼容分组与影子补齐，并发参数说明读侧严格校验不转型，M2 集成测试说明物理组与逐行服务的区别。同步检索本轮新增的关键词和旧表述，区分现行 docstring 与历史过程文档，避免只修当前四处而留下同类漂移。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、`git show --name-status`、关键补丁、净 diff 和当前工作区；对本轮发现执行真实 pipeline、PIM profile 与 tiny 编译探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码和定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 已核对；**复用已有验证**覆盖 exact、静态 B HF、PP/EP 和 MoE 成本用例 | 问题 1 使 exact 专家的最终 PIM profile 脱离命中并集成本，绑定正确不能替代最终服务账正确；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、影子恢复、M2 依赖/transfer/timeline/summary；本轮核对跨 wave 分组、逐行 position/块表和真实成员推进仍在 | 问题 1 使 M2 在真实 PIM trace 上固定项与固定周期重复，merged 计数声称省次而服务账未节省 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 八字段均由 `CompiledModel`/KV specs 派生，缺字段拒绝；pipeline、predictor、autotune 共用 C3–C5 resolver，exact IR/sidecar/CompiledModel 同源已核对 | 问题 2 使编译接受的 NumPy 整数无法跨 JSON 边界；问题 1 表明成本契约也未贯穿到执行后端 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前七轮其余修复未见新的同类复发；本轮未提交、未改代码，问题均有当前实现证据、最小复现、反向对照与完整修复范围 | 问题 1 是历轮“只修绑定、未修后端”的同类未闭合，问题 2 是 round07 类型边界未覆盖已接受整型；尚无本轮修复与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先统一 exact/M2 成本结构在 PIM trace/profile 的最终执行口径，再收敛整型规范化和落盘回读；随后只重跑受影响的 PIM、microbatch、sidecar 定向测试。活注释漂移可随同一修复清理，不得以既有绑定层全绿记录替代最终服务账验证。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与前七轮 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交修复；编译器工作区 19 个跟踪文件、GeneSim 11 个跟踪文件，探针前后状态一致；未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01–07 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01–07 未提交修复 |
| M2 真实 `_execute_pipeline + PIMVPU` 假 trace 探针：两 decode 请求合并与两次独立执行对照 | 本次实际验证 | 合并绑定 `120/80`，后端调用 `repetitions=2`，双成员事件 `144/200`；独立执行合计也为 `144/200`，summary 却记一次省次，对应问题 1 | 本轮内联探针；GeneSim `3e1259a` + 当前未提交修复；项目 `.venv`，Python 3.12.3、PyYAML 6.0.3；假 trace 只提供周期/字节，执行真实调度与 PIM profile，不是硬件测试 |
| exact prefill 专家绑定与 `PIMVPU.execute_profile` 探针，共享归约反向对照 | 本次实际验证 | `E=4/top_k=1/Tq=4` 绑定 `51.75` 字节，profile 为 `72` 字节、`repetitions=4/fraction=0.25`；共享归约保持 `96` 字节、`fraction=1`，对应问题 1 并界定合法路径 | 与上一项同基线和环境；纯运行期绑定及真实 PIM profile，未跑全仿真或真硬件 |
| NumPy 整数 tiny 真编译、`concurrency_payload` 与标准 JSON 序列化探针 | 本次实际验证 | `batch_size=np.int64(2)` 编译成功并进入 payload，`json.dumps` 抛 `TypeError`，对应问题 2 | 编译器 `497d1e6` + 当前未提交修复；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False；未执行全量导出或 7B |
| 编译器 round07 修复后六组受影响定向测试 | 复用已有验证 | 六组 `20+42+16+39+30+22=169` 通过、失败 0，另 2 条按 pytest 配置 deselect；覆盖 exact、静态 B、sidecar、preemption 和调度，不覆盖本轮新探针 | `implement-multi-batch-exact-20261126.md` 4.3、7.3、8；基线 `497d1e6` + round01–07 未提交修复，本轮核对相关代码未再变化；上述 PyTorch CPU 环境 |
| GeneSim round07 修复后主链与受影响定向测试 | 复用已有验证 | 主链 `pipeline_execution=72`、`config_loader=40`、`compiler_placement=178`，另有 `18+13+17+27+16+17=108` 项定向通过，失败 0；不覆盖本轮真实 trace 成本刀 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–07 未提交修复，与本轮代码一致；项目 `uv/run.sh` 环境，Python 3.12.3、PyYAML 6.0.3 |
| 初始指定基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过，GeneSim 合计 252 通过；仅作为七轮修复前起点，不替代上述当前工作区证据，也不覆盖本轮发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；代码随后变化，因此完成度采用 round07 修复后证据 |
| exact 路由/PP/EP/compact/WAR、窗口/KV/抢占、C1–C5 入口、单段 cat、删除开关及现行注释复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；三个已删环境开关在活代码中无存活引用，单段 cat 保持镜像恒等拷贝；不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、前七轮报告与实施台账；历史文档旧口径未立项，问题 3 仅指现行 docstring |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为小型内联探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。三项立项均有当前实现与本轮最小复现或现行文本证据，不依赖未运行的长任务成立；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

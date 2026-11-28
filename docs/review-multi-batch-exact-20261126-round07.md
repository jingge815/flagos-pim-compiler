# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round07
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及六轮未提交修复，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round06 已把静态 B 包络接入 `m=1` 和逐行算子路径，但跨仓物理凑组、逐行调用计数及并发字段类型契约仍未闭合。

　　共确认 3 项问题：1 项高、2 项中。编译器与 GeneSim 会对同一批合法请求形成不同物理组，导致固定项、影子服务、事件数和时延不守恒；另有 round06 聚合计数回归及 round05 正整数校验的同类遗漏。总体结论为**本轮评审不通过**：G1、G2 已完成，G3–G5 部分完成。

## 二、修改建议

### 问题1（高）: 跨仓凑组口径分裂，导致成本与时延失真
**问题说明**：设计要求 M2 只合同资源、同 `op`、同 phase、同 `tq` 的不同请求，且仿真成本必须对应编译器实际静态 B 前向；已提交的 M2 设计进一步明确 decode 的 `tq=1` 请求可合并，prefill 才要求输入等长。当前编译器先按 FCFS 切 wave，再在 wave 内按 `(phase, len(prompt_ids))` 分组；GeneSim 则在同资源就绪堆里按 `(op_id, phase, tq)` 跨编译器 wave 凑组，两者并非同一物理执行计划。**本次实际验证**：B=2、两个 prompt 长分别为 2/3 的请求完成 prefill 后，编译器 decode 分组为 `['0']`、`['1']`，各补一个影子行；GeneSim 对相同请求却生成一个双成员 decode GEMM 事件，搬运为 80。按该算子固定项 64、行项 8 的共同成本刀，编译器两次单行包络应合计 `2×(64+2×8)=160`，仿真只计 80。另一个 B=2、prefill 长度依次为 2/3/2 的探针中，编译器产生 `[0]、[1]、[2]` 三组，GeneSim 却跨 wave 合成 `[0,2]` 与 `[1]` 两组。该问题指成本、时间线和资源账失真，不据此宣称 token 错误。
**根本原因**：round06 只把包络成本绑定从张量合并资格中解耦，没有建立跨仓共享的“物理执行组”定义；编译器的波次边界和 prompt 长度键、GeneSim 的就绪堆键各自决定成员，后续即使每组成本公式正确，也无法保证组数和每组成员正确。同一根因影响可合并与逐行算子、满组与不足组、不同 prompt 的 decode，以及兼容请求被初始 wave 隔开的 prefill；现有混合 prompt 编译器测试只核对外层 wave 数和 token，M2 测试只核对仿真自身分组，均未做跨仓组计划对账。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:332-343`（按 prompt 长度分组）、`:488-521`（先切 wave 再执行）；`flagos-pim-compiler/tests/test_group_execution.py:158-173`（混合长度用例未核对内部组计划）；`genesim/src/scheduler/gene_sim_scheduler.py:125-155`（只按 op/phase/tq 凑组）、`:8839-8857`（从就绪堆取成员）；`genesim/tests/sim/test_pipeline_execution.py:3183-3200`（分组单测无编译器波次契约）；`docs/design-microbatch-m2-20261126.md:31-37`（decode 任意请求、prefill 同长）。
**修改思路**：把“请求兼容键、波次边界、按 B 切块、影子补齐”定义为一份跨仓物理组契约，再让编译器执行与 GeneSim 派发共同遵守，不能只在某个探针中排除不同 prompt。以已定设计为基准，decode 不应把 prompt 长度当兼容条件；prefill 只按实际 `tq` 区分兼容组，同时明确是否允许跨 wave 凑组，并让两侧使用同一分波/分组顺序。可合并和逐行算子只应在成本绑定阶段分流。常驻回归需对同一 trace 逐项对比两仓组计划及成本，覆盖不同 prompt 的 decode、长度交错的 prefill、组内不同 `Tp`、满组/不足组、B=1 和 exact 显式排除，不能只断言 token 或单侧事件数。

### 问题2（中）: 逐行聚合漏计调用，导致算子计数失真
**问题说明**：`op_type_metrics.json` 的公开口径是每类算子的服务时间、计算时间和调用次数。round06 将多个逐行服务折成一个时间线事件后，公共记账仍无条件执行 `count += 1`，即使组内有多个真实成员、且没有影子行也只记一次。**本次实际验证**：B=2/m=2、两个 decode 请求、每请求两步的满组场景中，不可合并 `TEST` 算子每步都有两个真实逐行服务且影子数为零；两步应有 4 次调用，实际 `op_type_metrics.TEST` 为 `count=2.0、latency_s=0.04`，时间线则有两个双成员事件、每个时延约 0.02。即服务时延按 4 次累加，调用次数却只按 2 个聚合事件累加；同场景 GEMM 的 `count=2` 则是正确的两次张量合并调用。
**根本原因**：`_aggregate_row_services` 聚合了 profile、flops 和 data_bytes，却没有把“该事件代表多少个真实逐行调用”作为账目元数据传给公共汇总层，公共层因而把事件基数误当所有算子的调用基数。该根因影响 `m=1` 单成员包络、单行尾组、多成员满组/不足组及所有不可合并算子；round06 新测试只断言时间线成员、字节和时延，没有交叉核对 `op_type_metrics.count`，所以满组无影子场景也未能发现。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:507-547`（逐行聚合未返回服务计数）、`:8989-9001`（每事件固定增加一次）、`:10680-10687`（结果落盘）；`genesim/README.md:227-238`（调用次数口径）；`genesim/tests/sim/test_pipeline_execution.py:3403-3535`（round06 用例缺少 op_type 计数断言）。
**修改思路**：在统一派发账目中显式携带调用计数口径，由公共汇总层使用，而不是在 `TEST` 或当前探针上加特判。按现有“影子不进入真实请求计数”的定案，逐行组应累计真实成员服务数 `len(members)`，张量合并组和普通单请求事件各计一次；影子成本、时延仍可进入服务账，但不得混入 `members`、依赖、transfer、请求完成数或 merged 计数。回归需交叉核对满组无影子、不足组、`m=1`、可合并与逐行算子的 `op_type_metrics`、时间线和 merged 计数，避免为修一个字段又把聚合事件拆开。

### 问题3（中）: 并发字段静默转型，导致跨仓契约失真
**问题说明**：round05 要求 `num_parallel_slots` 只有 `None` 表示缺省，显式值必须为正整数；v4 sidecar 的并发字段也应是编译蓝图原值，非法类型不能被改写成另一份声明。当前编译器只检查 `<1`，GeneSim 加载时又对全部字段执行 `int(...)`。**本次实际验证**：真实 tiny `compile_llama2(num_parallel_slots=1.5)` 编译成功，`CompiledModel.num_parallel_slots` 与 `concurrency_payload` 均为浮点 1.5；GeneSim `_validate_concurrency_block` 接受该块并登记为整数 1。独立加载探针还确认 `batch_size=True` 被改成 1、字符串 `act_pool_slots="8"` 被改成 8。由此，非法直接 API 配置未在编译边界拒绝，跨仓加载又会静默改写类型和数值。
**根本原因**：round05 把“正整数”缩减成“与 1 可比较且不小于 1”，测试只覆盖 0、-2、None 和正整数 2；读侧则用强制转型代替 schema 校验，掩盖了写侧或产物中的类型错误。同一根因覆盖直接编译 API 和 v4 并发块全部八字段，并影响 C3–C5 所消费的宽度、包络和静态 B 真源；CLI 的 `argparse(type=int)`、worker 的环境变量整数解析及既有 0/负值拒绝不受影响，v3 的显式兼容分支也不应被误改。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:517-527`（只做大小比较）；`flagos-pim-compiler/genesim_bridge/placement_export.py:868-879`（原样导出已接受的浮点值）；`flagos-pim-compiler/tests/test_compile_batch_size.py:123-135`（缺少非整数类型负例）；`genesim/src/scheduler/gene_sim_scheduler.py:6213-6256`（v4 字段强制 `int` 转型）；`genesim/tests/sim/test_compiler_placement.py:4636-4665`（只覆盖缺块、缺字段与 v3，不覆盖字段类型）。
**修改思路**：在编译配置和 v4 加载两个信任边界统一执行严格 schema：字段必须是非布尔的整数且大于零，禁止浮点、布尔和数字字符串转型后放行；可复用现有 `hw_budget` 的正整数类型检查方式，并把同一校验应用到全部并发参数，而非只补 1.5 一个条件。写侧只导出已经通过校验的 `CompiledModel` 原值，读侧不再使用 `int(...)` 修复上游产物。补直接 API、v4 全字段类型矩阵及合法整数对照，保持现有 0/负值拒绝、C3–C5 共享入口和 v3 登记兼容边界不变。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、文件统计、关键引入/修复补丁、净 diff 与当前源码；对本轮发现执行编译分组、真实 GeneSim pipeline、tiny 编译和 v4 加载探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前实现仍有路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝和 `moe_segment_bytes` 单点偏移；**复用已有验证**中 round05 exact 18 项、MoE 成本 27 项及 PP/EP 相关 37 项通过 | 结论限合法蓝图、CPU 假后端与 tiny 用例；真硬件未验证。本轮三项问题不改变 exact 的 M2 显式排除 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**中静态 B HF、窗口/KV、抢占恢复、M2 依赖/transfer/timeline/summary 用例通过；本轮核对真实行采样、逐行 position/块表和影子 KV 共享仍在 | 问题 1 使跨仓物理组数、固定项、影子服务与时延不一致；问题 2 使逐行调用次数与服务时延口径不一致 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 原七字段及 `batch_size` 均由 `CompiledModel`/KV specs 派生，缺字段拒绝；最终 pipeline、predictor、autotune 搜索共用 C3–C5 resolver；**复用已有验证**中 placement/config 与编译器 sidecar 用例通过 | 问题 1 表明相同配置下两侧实际组计划不同源；问题 3 允许非整数配置进入产物并被加载侧改写 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前六轮其余修复未见同类复发；本轮未提交、未改代码，三项问题均有当前实现证据、最小复现、相反路径复核与完整修复范围 | round05 正整数校验遗漏非整数类型；round06 只修成本绑定，未闭合物理组计划并引入逐行计数缺口；本轮尚无修复实现与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。exact 数值主链和既有 C1–C5 入口可保留，但需先统一跨仓物理组契约，再补齐逐行调用计数与严格字段类型边界；之后只重跑受影响的分组、pipeline、sidecar 和编译参数定向测试。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与历史 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及六轮未提交修复；逐提交核对引入意图和关键修复链，并在当前 HEAD 审查最终净效果；未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前未提交修复 |
| 编译器内联分组探针与 GeneSim 真实 `_execute_pipeline`：不同 prompt decode、长度 2/3/2 prefill | 本次实际验证 | decode 场景编译器为两个单成员组，GeneSim 为一个双成员事件且 `memory_bytes=80`；prefill 场景编译器为三组，GeneSim 为 `[0,2]`、`[1]` 两组，对应问题 1 | 编译器仅替换 `_exec_group_batched` 记录真实分组，不改分组逻辑；GeneSim 使用测试的 `RuntimeCostVPU` 和真实 pipeline；当前两仓工作区，Python 3.10.20/3.12.3；未跑全仿真 |
| 真实 tiny 编译 `num_parallel_slots=1.5` 与 GeneSim v4 纯加载探针 | 本次实际验证 | 编译成功并导出浮点 1.5，加载后登记为 1；`batch_size=True`、`act_pool_slots="8"` 分别被接受为 1、8，对应问题 3 | 编译器当前工作区，NumPy/CPU tiny 编译环境，Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False；GeneSim 当前工作区，Python 3.12.3、PyYAML 6.0.3 |
| B=2/m=2 两请求两步满组真实 pipeline，读取 `op_type_metrics` 与时间线 | 本次实际验证 | 无影子的逐行 `TEST` 实际为 4 个真实成员服务，结果只有 `count=2.0` 而 `latency_s=0.04`；两个双成员事件各约 0.02，对应问题 2；GEMM 两次合并调用作反向对照 | GeneSim 当前工作区，测试 `RuntimeCostVPU` 驱动真实 `_execute_pipeline`；未跑全量测试 |
| exact、窗口/KV、调度、sidecar 同源、删除开关与前序修复的当前实现核对 | 仅核对实现但未执行 | 路由表、零命中、PP/EP、compact/WAR、`no_grad`、tiled 拒绝、单段 cat、跨 wave KV 预留、影子数据恢复、C1–C5 入口和 exact 排除未见其他新增偏差；活代码未检出已删除的三个环境开关，不据读码宣称行为测试通过 | 当前两仓源码、`git show` 引入/修复链、前六轮报告与实施台账；历史文档旧表述未立项 |
| 编译器 round05 主链、exact 与受影响定向测试 | 复用已有验证 | 主链+exact 44 通过、失败 0（310.82s）；受影响组 51+6 通过、失败 0（316.59s+46.32s）；PP/EP 相关 37 项按实施记录适用性说明复用。本轮未重复执行 | `implement-multi-batch-exact-20261126.md` 4.2、7.3、8 及 round06 报告；基线 `497d1e6` + round01–05 未提交修复，round06 未改编译器且与本轮代码一致；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False |
| GeneSim round06 主链及受影响定向测试 | 复用已有验证 | `pipeline_execution=69`、`config_loader=40`、`compiler_placement=177`，另有 main 18、autotune 13、autotune_dataset 17、MoE 成本 27、cost sidecar 16、scheduler 17 通过，失败 0；本轮未重复执行 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `3e1259a` + 当前 round01–06 未提交修复，与本轮代码一致；项目 `uv/run.sh` 环境，Python 3.12.3、PyYAML 6.0.3 |
| 初始指定基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过，GeneSim 合计 252 通过；仅作为六轮修复前起点，不替代上述当前工作区结果，也不覆盖本轮三项发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；代码随后变化，因此目标结论采用修复后证据 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后增加并执行定向回归 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为小型内联探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

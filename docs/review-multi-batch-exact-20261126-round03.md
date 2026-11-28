# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round03
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前两轮未提交修复，编译器 HEAD 为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`，GeneSim HEAD 为 `3e1259a3c550bf664c6303f8b79249369907853b`。前两轮其余修复链未见同类复发，但 round01 问题 4 的成本根因仍覆盖不全。

　　本轮确认 2 项高优先级问题：C4 用错序列长度真源，长历史 decode-only 与显式 `seq_len` 的 prefill 可越过编译包络；M2 仍允许无固定/行项结构的普通标量成本合并，未知成本被静默当成批级固定项。总体结论为**本轮评审不通过**，G3、G4、G5 尚未完成，需统一序列包络真源与 M2 成本资格后，再跑受影响定向测试复审。

## 二、修改建议

### 问题1（高）: C4序列真源错位，导致长请求越包络
**问题说明**：需求 G4 与设计 sidecar 不变量要求单请求序列超过 `max_seq` 时，C4 在所有实际执行入口失败。`Request.__post_init__` 明确允许调用方提供与 `input_tokens` 长度不同的 `seq_len` 并以它为准，pipeline 的 `step_context` 也用 `request.seq_len` 绑定 prefill/decode 历史；当前 C4 却统一按 `len(input_tokens)+output_length` 检查。**本次实际验证**：在 `max_seq=64` 下，decode-only 请求 `seq_len=100、input_tokens=[1]、output_length=1` 被 `_resolve_execution_concurrency` 接受，运行期包络为 101 而 C4 仅看到 2；显式 `seq_len=100` 的 prefill 同样被接受。相反路径中，默认 `seq_len=len(input_tokens)` 的 64-token prefill 加 1 个输出仍正确抛出 `RuntimeError`，证明现有测试只覆盖了默认 prefill。
**根本原因**：`f145066` 引入 C4 时把“输入列表长度”误当作所有请求的执行历史，未与 `Request` 和运行期绑定的统一真源对齐；round01/round02 将 C3–C5 收敛到共享 resolver 后，错误的 C4 计算也随之复用到 pipeline、predictor、autotune 搜索和最终 validation。既有负例仅构造默认 prefill，未覆盖 decode-only 的独立历史或显式 `seq_len` 的 prefill，因此共享入口齐全仍不能阻止同一语义旁路。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:6237-6243`（C4 错用 `input_tokens`）、`:3324-3365`（所有后端共用该核对）、`:7152-7181`（执行绑定使用 `seq_len`）；`genesim/src/ir/trace_ir.py:40-45`（显式 `seq_len` 优先的契约）；`genesim/src/pim/capacity.py:133-155`（容量链同样以 `seq_len` 计历史）；`genesim/tests/sim/test_compiler_placement.py:4692-4703`（仅默认 prefill 负例）。
**修改思路**：定义唯一的单请求执行包络计算，以运行期实际使用的 `request.seq_len` 为历史来源，并保持现有 `output_length` 口径，C4 不得另读 `input_tokens` 猜测；该 helper 应与 `step_context`/容量语义有交叉断言，而不是在某个后端增加 decode 特判。回归至少覆盖 decode-only 长历史、显式 `seq_len` 的 prefill、默认 prefill 的等于/超过边界和短序列合法路径，并经共享 resolver 验证 pipeline、predictor 与 autotune 都在评估前拒绝，避免只修当前探针。

### 问题2（高）: M2标量成本仍误并，导致合并账失真
**问题说明**：需求 G3 与 M2 设计要求合并成本满足“固定项一次、线性项按成员求和”，无法证明固定/行项组成的条目不得静默合并。round01 问题 4 的修复只排除了未分解的 `mram_traffic_bytes`；`_microbatch_mergeable` 对 `flops_coeffs/data_bytes_coeffs` 均为空的普通旧算子仍返回 `True`，`_bind_operator_runtime` 随后把静态 `flops/data_bytes` 原样带回，且成本对账只在 `data_bytes_coeffs` 非空时执行。**本次实际验证**：无系数 GEMM（`Tq` 形状、`flops=100、data_bytes=24`）被判定可合并；两个成员逐请求成本合计为 200/48，合并结果却为 100/24，`runtime_query_tokens=2`，即工作量元数据增加而成本没有守恒。
**根本原因**：M2 资格契约把“没有实测 MRAM 标量”误当成“成本结构已完整”，没有要求普通 `flops/data_bytes` 也具有可判定的固定/线性组成；对账又以其中一张系数表非空作为执行条件，留下双空表的绕过路径。这与 round01 问题 4 同属“未知成本组成被分别猜成行项或固定项”的根因复发，影响旧 IR/夹具中的无系数算子及其 GPU/CPU 时延、PIM `memory_bytes` 和汇总成本。现有 M2 测试还用无系数 `TEST` 算子的合并事件作正例，未区分“显式批级固定项”与“逐请求标量”，不能覆盖该缺口。反向复核表明，若标量确实声明为批级固定项，保留一次是合法行为，因此不能把所有标量简单改为按成员求和。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:96-118`（空系数仍具合并资格）、`:402-429`（无系数回退静态标量）、`:457-482`（合并复用该回退）、`:8761-8796`（对账受 `data_bytes_coeffs` 条件限制）；`genesim/tests/sim/test_pipeline_execution.py:3231-3271`（无系数正例）、`:3396-3419`（只排除实测标量）。引入合并的为 `3e1259a`，本轮属 round01 问题 4 的同类未闭合路径。
**修改思路**：把“可合并”统一约束为形状可批量且 `flops/data_bytes` 的固定/线性结构均可判定；普通无系数标量留在逐请求路径，显式 `constant/Tq` 系数（含显式零项）继续合法合并，不能用默认值猜其语义。将对账从 `data_bytes_coeffs` 条件中移出，确保任何实际合并都同时核对两类成本；补普通标量负例、显式固定项正例、显式行项求和及双空表不能绕过对账的测试，一次性覆盖旧 IR、实测标量和未来新增成本来源。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的 `git log/show/diff/status`、引入与修复补丁、当前源码及未提交净效果；对两项新发现执行最小 `uv` 探针 | 未执行 7B、CEVA/GC、真硬件；结论限定于当前可复现路径与静态核对范围 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前实现仍有路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 单点偏移；**复用已有验证**中 exact、静态 B HF、PP/EP 和 MoE 成本定向用例通过 | 结论限合法蓝图、CPU 假后端与 tiny 用例；真硬件未验证。问题 1 属通用包络边界，不改变此处的 exact 数值结论 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**中组执行、静态 B HF、KV/抢占、M2 时间线/依赖/transfer/summary 用例通过；本轮复核窗口平移、影子同值 KV、逐行 position/块表和原子快照所有权仍在位 | 问题 2 使无系数算子的 M2 成本不守恒，现有时间线计数正确不能替代成本正确性 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | sidecar v4 七字段由 `CompiledModel/kv_specs` 派生，v3 兼容边界、exact IR/sidecar/CompiledModel 核对及 C3/C5 共享入口已核对；**复用已有验证**中 placement/config 与编译器 sidecar 用例通过 | 问题 1 使 C4 对两类合法 `Request` 形态失效，共享 resolver 无法弥补长度真源错误 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01/round02 其余修复链本轮未见同类复发；两项新问题均有最小复现、相反路径复核与根因修复范围；本轮未提交、未改代码 | round01 问题 4 在普通标量路径复发，问题 1 尚无回归覆盖；本轮仅评审，不能记为修复完成 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。exact 数值主链、静态 B 与调度资源语义可保留，但必须先让 C4 与运行期序列真源一致，并把 M2 的成本资格和对账收敛到同一显式结构，之后只重跑受影响的并发与 microbatch 定向测试。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与历史 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及未提交修复；编译器已提交净 diff 为 115 文件、工作区 14 文件，GeneSim 为 15 文件、工作区 7 文件；未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01/02 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01/02 未提交修复；探针前后跟踪文件状态一致 |
| `uv run python` 内联 C4 探针：共享 resolver、decode-only/显式 prefill/默认 prefill 三路径 | 本次实际验证 | 前两者 `max_seq=64`、实际包络 101 均被接受且检查值仅为 2；默认 prefill 包络 65 正确抛出 `RuntimeError`，对应问题 1 | 本轮内联纯控制流探针；GeneSim `3e1259a` + 当前未提交修复；项目 `uv` 环境，Python 3.12.3、PyYAML 6.0.3；未加载 predictor 检查点 |
| 同一 `uv` 探针中的无系数 GEMM 合并资格与 `_get_merged_operator_with_runtime` | 本次实际验证 | `_microbatch_mergeable=True`；逐成员合计 `flops/data_bytes=200/48`，合并为 `100/24`，`runtime_query_tokens=2`，对应问题 2 | 与上一项同基线和环境；纯算子绑定探针，未跑全仿真，不将其表述为端到端时延测试 |
| 编译器 round02 修复后主链与受影响扩展测试 | 复用已有验证 | 主链 21 通过（147.89s）；扩展组 77 通过、2 跳过（359.04s），含 exact 17 项及静态 B、KV/窗口/调度回归 | `implement-multi-batch-exact-20261126.md` 4.2、7.3；基线 `497d1e6` + round01/02 未提交修复，与本轮代码状态一致；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False |
| GeneSim round02 修复后主链及专项测试 | 复用已有验证 | `compiler_placement` 167、`pipeline_execution` 57、`config_loader` 40 通过；另有 MoE 成本 22、cost sidecar 16、main 18 等受影响用例通过 | `implement-multi-batch-exact-20261126.md` 4.2、7.3；基线 `3e1259a` + round01/02 未提交修复，与本轮代码状态一致；项目 `uv/run.sh` 环境，Python 3.12.3 |
| exact PP/EP、行级内核与 preemption 等前轮专项 | 复用已有验证 | PP/EP 相关组合 37、preemption 8 通过；round02 未重复执行这些 B=1/未改文件组，实施记录说明其适用性 | 同上实施记录 4.2、8；基线 `497d1e6` + 对应轮次未提交修复；本轮确认相关实现未再变化，不重跑 |
| 初始指定基线的编译器 16 项与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过（118.44s），GeneSim 252 通过；仅作为 round01 起点证据，不替代上述修复后结果，也不覆盖本轮两项新探针 | 用户指定复用证据及 round01/02 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；因代码随后变化，本轮完成度采用修复后证据 |
| 开关清理、窗口/exact/调度实现与前序修复反假设复核 | 本次实际验证 | 活代码、脚本、策略 JSON 与测试手册中已删开关/桶路径零命中；窗口平移、影子同值 KV、compact/WAR、PP/EP、`no_grad`、单段 cat 与抢占所有权按当前代码核对，未据静态读码宣称测试通过 | 当前两仓源码、`git show` 引入/修复链、round01/02 报告；相关测试结论仅引用上列复用证据 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮新发现的常驻修复回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后增加并执行定向回归 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。两项立项均有当前代码与本轮最小复现支持，不依赖未运行的长任务成立；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

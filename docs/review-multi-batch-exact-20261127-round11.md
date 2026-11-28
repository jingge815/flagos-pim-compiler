# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round11
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前十轮记录，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`，并叠加两仓当前未提交修复；round10 的重放凭证、完整 prefill 包络与 PIM trace 身份修复仍在，但其 exact 兼容边界尚未闭合。

　　共确认 2 项问题：1 项严重、1 项低。总体结论为**本轮评审不通过**：G1 已完成，G2–G5 部分完成；无并发块的 exact 路径可被 `execution_microbatch_size` 配置放大物理服务账，现有全绿测试未覆盖该组合。

## 二、修改建议

### 问题1（严重）: 兼容回退伪造包络，导致exact成本失真
**问题说明**：设计第二节要求 exact MoE 不进入 M2 张量合并，v3/无并发块产物只保留明确的实际 T 兼容口径；只有 sidecar 明确声明编译静态 B 时，才存在按 B 补齐的物理服务。当前 `_execute_pipeline` 在无并发块时却把 `envelope_rows` 回退为 `execution_microbatch_size`，并无条件以 `envelope_rows > 1` 启用物理组；`not exact_model` 只挡住张量合并，exact 仍进入 `_aggregate_row_services` 并补首成员影子服务。**本次实际验证**：真实 `_execute_pipeline + PIMVPU` 假 trace 下，同一 exact 专家在无 sidecar 时，decode 的 `m=1/2` 分别为每步 `18/36` 字节，总搬运量 `36/72`；短 prefill（实际 Tq=4）的 `m=1/2` 分别为 `51.75/103.5` 字节。两次运行都只改变配置宽度，`cross_request_tensor_batching=False`，因此这不是合法张量合并收益，而是兼容路径凭空增加了一份影子 dispatch。
**根本原因**：round10 为修复真实静态 B exact prefill，将“物理包络”与“exact 禁止张量合并”拆开，但没有把物理包络的启用条件限定为“v4 并发块证明的编译 B”；同时沿用了 round05–07 为旧 M2 保留的“无块时包络退为配置 m”回退，使仿真配置再次成为物理执行宽度的假真源。该根因覆盖无 sidecar/v3 的 exact prefill/decode、单成员与不足组、可合并与逐行算子，并经共享 `_execute_pipeline` 影响最终执行和 autotune 的 timeline、summary、时延及资源账；合法 v4/B=2 的物理补齐则应保留，不能全局关闭 exact 包络。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:7271-7301`（配置回退与无条件包络启用）、`:8949-9052`（exact 仍进入逐行物理组）；`genesim/tests/sim/test_pipeline_execution.py:3564-3647`（exact 包络用例均有 v4/B=2 声明）、`:4030-4050`（无块用例只断言后端调用数，未核对聚合事件与影子账）、`:4269-4295`（无块 exact 对照仅覆盖 m=1）。
**修改思路**：把“旧产物是否允许张量合并”与“编译产物是否存在静态 B 物理包络”拆成两个独立条件。只有严格 v4 块且 `batch_size>1` 才能启用影子行与物理组聚合；无 sidecar/v3 的 exact 应保持逐真实请求、实际 T 的原口径，不得因 m>1 进入 `_aggregate_row_services`。旧 dense 产物若需保留 M2 兼容，也只走原有的真实成员张量合并，不得继承静态 B 影子语义；v4/B>1 的 exact 则继续物理补齐且禁止张量合并。常驻回归需覆盖无 sidecar 与显式 v3 的 exact decode/prefill 在 m=1/2 下逐字节同账，并保留 v4/B>1 在 m=1/2 下均按完整包络计费、每真实成员依赖与 transfer 各推进一次的对照，不能只检查 `cross_request_tensor_batching` 或后端调用数。

### 问题2（低）: 批处理注释未同步，导致执行口径误读
**问题说明**：项目规范要求活注释描述当前实现。当前 `compile_llama2` 仍无条件宣称 prefill 在运行期把实际长度绑进符号形状，但 B>1 已由 `_exec_group_batched` 以完整 `[B,prefill_seq_len]` 输入和 `envelope_shapes=True` 执行，只有 B=1 才按实际 T 绑定；`_exec_group_batched` 又自称接收“同阶段、同长度”的行，而 round07 后的 decode 兼容键明确不再包含 prompt 长度，不同长度请求可以同组。此处为**仅核对实现但未执行**，不作为行为测试失败。
**根本原因**：round01/07/10 分别修改了形状绑定、decode 分组与 prefill 包络，但只更新了调用入口附近的部分说明，没有同步编译公共契约与被调用helper的输入约束；既有注释清扫也没有按“实际长度绑定”“同长度”等同义表述核对当前控制流。受影响的是编译配置与批量执行两个维护入口，容易让后续修改误把 B>1 重新绑回实际 T，或误删 decode 异长同组路径；历史过程文档不在本问题范围内。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:422-425`（缺少 B=1 与 B>1 的条件区分）；`flagos-pim-compiler/runtime/executor.py:352-364`（helper 仍要求同长度，与实际 decode 分组不符）。
**修改思路**：将编译 docstring 改为 B=1 动态绑定实际 T、B>1 使用完整物理包络；将 helper 的输入契约改为按阶段及兼容键分组，明确 decode 可含不同 prompt 长度、prefill 才要求实际长度一致。同步检索现行公开 docstring 与测试手册中的“实际长度绑定”“同长度”等表述并逐一核对当前路径，历史 request/design/implement/review 保持原貌。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的逐提交日志、文件统计、关键引入/修复补丁、净 diff 与当前工作区；对兼容回退执行真实 pipeline 最小探针，并复核 round01–round10 问题清单 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 已核对；**复用已有验证**覆盖 exact、静态 B HF、PP/EP 与 MoE 成本用例 | 问题 1 使无 sidecar/v3 的 exact 可被配置增加虚假影子服务；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、重放恢复、M2 依赖/transfer/timeline/summary；本轮核对真实行采样、逐行 position/块表及跨 wave KV 预留仍在 | 问题 1 破坏旧产物 exact 的成本与资源账守恒；现有测试没有覆盖无块且 m>1 的 exact 组合 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 当前九字段均由 `CompiledModel`/KV specs 派生，C1/C2 在加载侧、C3–C5 在 pipeline/predictor/autotune 共享边界执行；**复用已有验证**覆盖严格 schema、v3 告警与 sidecar 往返 | 问题 1 表明无块兼容回退仍让配置 m 冒充编译物理宽度，exact 排除可被该配置绕过；v4 主路径未见新增旁路 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前十轮修复有当前实现与适用的复用证据；本轮未提交、未改代码，问题 1 有新探针、m=1 与合法 v4/B=2 对照，问题 2 有当前文本证据 | 问题 1 是 round10 问题 2 在无块/v3 边界的未闭合，尚无修复与常驻回归；问题 2 说明公开注释清扫仍未完整覆盖调用链 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先把物理包络的启用严格绑定到 v4 编译静态 B 证据，消除旧 exact 路径的配置放大，再补齐兼容边界回归；不得为通过新探针而关闭合法 v4/B>1 的 exact 物理补齐，也不得只修改单条成本公式。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与 round01–round10 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；两仓当前代码 `git diff --check HEAD` 无错误；历史过程文档旧表述未单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01–10 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01–10 未提交修复 |
| 两次 GeneSim 内联探针：真实 `_execute_pipeline + PIMVPU` 假 trace，exact 无 sidecar 的 decode/prefill、m=1/2 与 v4/B=2 对照 | 本次实际验证 | 无块 decode：m=1/2 每步 `18/36`、总量 `36/72`；无块短 prefill：`51.75/103.5`；首次对照中无块 m=2 与合法 v4/B=2 均为每步 `36`，对应问题 1。`m=1` 证明配置不应改账，v4/B=2 证明合法包络不能误删 | GeneSim `3e1259a` + 当前未提交修复；`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python`，本次实测 Python 3.12.3、PyYAML 6.0.3；真实调度与 PIM profile，假 trace 不是硬件测试 |
| 编译器 round10 修复后主链与定向测试 | 复用已有验证 | 主链 6、定向 `17+92+54=163`，合计 169 项通过、失败 0；覆盖重放、sidecar、静态 B、exact 与全链路，但不覆盖本轮 GeneSim 无块 m>1 组合 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6` + round01–10 修复，本轮核对涉及文件与当前实现一致且未改代码；记录环境为 `env-pytorch.sh`、Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6 |
| GeneSim round10 修复后主链与定向测试 | 复用已有验证 | 主链 `pipeline_execution=87`、`config_loader=40`、`compiler_placement=180`，定向 324 项，合计 631 项通过、失败 0；既有 exact 用例未组合“无并发块 + m>1” | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–10 修复，与本轮涉及代码一致；项目 `uv/run.sh`、`.venv` 环境 |
| 初始指定基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过，GeneSim 合计 252 通过；仅作为后续修复前起点，不替代上述 round10 当前工作区证据，也不覆盖本轮发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化，故完成度采用 round10 修复后证据 |
| exact 路由/PP/EP/compact/WAR、窗口/KV/弹性选宽、单段 cat、C1–C5 入口、删除开关及 M2 成员推进复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；三个已删环境开关在活代码中无存活引用，单段 cat 不进算子编译器，成员依赖和 transfer 逐真实请求推进；不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、前十轮报告与实施台账；问题 2 仅指现行 docstring，历史过程文档未立项 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为秒级内联探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。问题 1 已用相反配置与合法 v4 路径复核，问题 2 只有当前文本与实现证据；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

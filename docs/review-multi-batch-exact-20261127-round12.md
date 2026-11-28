# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round12
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round11 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。exact、多 batch token 与 M2 合法执行路径未发现新的偏离，round11 的无块/v3 包络修复仍在。

　　共确认 2 项问题：1 项高、1 项中。总体结论为**本轮评审不通过**：G1–G3 已完成，G4、G5 部分完成；v4 读侧没有完整重建编译包络约束，写侧又遗漏 `max_seq` 的整型规范化，导致非法配置可放行及合法编译产物无法落盘。

## 二、修改建议

### 问题1（高）: v4包络契约校验不全，导致非法配置放行
**问题说明**：需求 G4 与验收判据要求非法或错配组合在边界失败，设计要求 sidecar 数值只从编译蓝图派生且 C1–C5 在真实入口统一执行。编译器对任意 B 都以 `prefill_seq_len` 限制 prefill，并要求 `batch_size <= min(激活窗口, 块表窗口, 并行窗口)`，`blocks_per_request` 也由 `ceil(max_seq/kv_slot_tokens)` 派生。GeneSim 却只在 `batch_size>1` 时检查 prefill 上限，加载侧仅逐字段检查正整数，未核对这些跨字段不变量。**本次实际验证**：经真实 `_validate_concurrency_block + _resolve_execution_concurrency`，v4/B=1、`prefill_seq_len=4`、`max_seq=64` 的 5-token prefill 被接受；`batch_size=4` 而并行/激活窗口均为 1，以及 `max_seq=64` 而块表只覆盖 16 token，也均被接受。相同 B=1 请求在编译器 `check_prefill_length` 中明确抛出“超过 prefill 编译包络”；改为 B=2 时 GeneSim 又能拒绝，说明缺口恰在 B=1 旁路。
**根本原因**：round10 将“静态 B 才按完整包络计费”误延伸为“只有静态 B 才受编译 T_max 约束”，把 prefill 请求核对收进 `batch_size>1` 分支；同时，v4 校验沿字段清单逐项累加，始终没有把 CompiledModel/KVRegionSpec 的整体可执行不变量作为单一契约核对。该根因经共享 resolver 影响 pipeline、predictor 与 autotune 搜索，既可使 B=1 的不可执行 prefill 得到仿真结果，也可使错配 v4 启动超窗口物理组或低估块表约束；现有测试只用 B=2 覆盖 prefill 负例，默认 B=1 夹具甚至将 48-token prefill 配 `prefill_seq_len=16` 当作合法正例，未能形成判别力。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:6271-6328`（v4 只做字段级 schema）、`:6330-6415`（C4 与 B>1 限定）、`:3450-3491`（所有后端共享入口）、`:7283-7297`（物理包络启用）；`flagos-pim-compiler/runtime/executor.py:254-286`（所有 B 的 prefill 上限）；`flagos-pim-compiler/runtime/compile.py:618-627`（静态 B 几何约束）；`flagos-pim-compiler/memory/kv_layout.py:71-98`（块表派生）；`genesim/tests/sim/test_compiler_placement.py:4561-4570`、`:4761-4775`、`:5044-5061`（夹具与覆盖缺口）。
**修改思路**：建立统一的“v4 可执行包络”校验，而不是分别为三个探针加条件。加载边界应按编译侧同一公式核对派生关系，至少覆盖 `batch_size <= min(num_parallel_slots, act_pool_slots)`、`blocks_per_request == ceil(max_seq/kv_slot_tokens)`、`kv_pool_slots >= blocks_per_request`，并从编译/KV 契约生成完整校验矩阵，后续字段不得再绕过；运行前边界应对所有 v4/B 的 prefill 请求统一检查 `request.seq_len <= prefill_seq_len`，同时保持 B=1 按实际 T 计费、B>1 按物理包络计费的两个分支不变。常驻回归需经共享 resolver 覆盖 pipeline/predictor/autotune，包含 B=1 越界与边界合法值、B>1 既有负例、错配 v4、合法 v3/无块兼容对照，并修正把超长 prefill 当合法值的 B=1 测试前提。

### 问题2（中）: max_seq未规范化，导致v4导出失败
**问题说明**：round08 的根因修复要求编译入口接受的 `Integral` 在进 CompiledModel、sidecar 与 JSON 前统一转为内置 `int`，GeneSim 读侧不做转型。当前 `compile_llama2` 只对七个具名并发参数调用 `_require_positive_int`，`max_seq` 未进入该边界，经 `KVRegionSpec` 原样进入 v4 payload。**本次实际验证**：以 `max_seq=np.int64(16)`、内置整数 `prefill_seq_len` 完成真实 tiny 编译后，`KVRegionSpec.max_seq` 与 `concurrency_payload()["max_seq"]` 均为 `numpy.int64`；对 payload 调用与落盘相同的标准 `json.dumps` 抛出 `TypeError: Object of type int64 is not JSON serializable`。这不是调用方伪造 CompiledModel，而是公开编译入口实际接受的值。
**根本原因**：round08 按当时七个参数名逐项修复，没有以“所有会进入 v4 的整数来源”定义统一写侧契约；`max_seq` 走模型/KV 几何参数通道，恰好绕开并发参数清单，round10 新增 `prefill_seq_len` 时也没有触发全字段复核。同一根因影响直接 API 与后续导出主链，并会让之后新增字段再次落入同类旁路；现有 NumPy 回归只改变七个并发参数，两个测试助手都把 `max_seq/prefill_seq_len` 固定为内置 16，因此全绿结果覆盖不到此路径。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:403-458`（校验清单遗漏序列参数）、`:519-529`（`max_seq` 写入 KV specs）；`flagos-pim-compiler/memory/kv_layout.py:34`、`:49-55`、`:87`（原值保留并派生块数）；`flagos-pim-compiler/genesim_bridge/placement_export.py:855-883`（v4 原样导出）；`flagos-pim-compiler/tests/test_compile_batch_size.py:164-193`、`flagos-pim-compiler/tests/test_sidecar_concurrency.py:117-141`（回归未覆盖序列字段）。
**修改思路**：将 v4 写侧字段及其来源作为一个完整 schema 管理，在编译入口对 `max_seq/prefill_seq_len` 与既有并发参数复用同一“校验并规范化”原语，确保任何 `Integral` 在 torch.export、KV 规划、CompiledModel 和 JSON 之前已成为内置 `int`；`concurrency_payload` 应对完整块执行类型/不变量终检，防止未来新增字段再次绕过，而不是只给 `max_seq` 强转一次。回归应按全部 v4 字段逐一注入 NumPy 整型并走真实编译与 JSON 往返，同时保留内置整数正例和非整数负例。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的逐提交日志、文件触及面、关键引入/修复补丁、净 diff 与当前工作区；复核 round01–round11 问题链，并对本轮候选执行最小真实入口探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前代码仍有路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 单点偏移；**复用已有验证**覆盖 exact、静态 B HF、PP/EP 与 MoE 成本，round11 无块/v3 exact 配置放大已消除 | 真硬件未验证；本轮两项问题属通用 v4 边界，未证明 exact 数值链存在新增缺口 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 已完成 | **复用已有验证**覆盖静态 B token、窗口/KV、重放恢复、M2 依赖/transfer/timeline/summary 与最终 PIM profile；本轮核对真实行采样、逐行 position/块表、跨 wave KV 预留、逐成员完成和固定/行项成本刀仍在 | 真硬件与全量回归未执行；问题 1 的错配 v4 不属于合法执行路径 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 九字段均由 `CompiledModel`/KV specs 派生，C1/C2 在加载侧、C3–C5 在共享 resolver 执行；**复用已有验证**覆盖严格 schema、v3 兼容和主链回归 | 问题 1 使 B=1 prefill 与错配 v4 绕过边界；问题 2 使合法 `Integral` 的 `max_seq` 无法进入 JSON sidecar |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 历轮多数修复在当前实现中仍在；本轮未提交、未改代码，问题均有最小复现、相反路径复核和同类入口分析 | 问题 1 是 round10 prefill 包络修复在 B=1 与整体几何上的未闭合，问题 2 是 round08 整型修复在原七字段中的遗漏；尚无本轮修复与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。合法 exact、多 batch 与 M2 主路径未见新增回归，但跨仓验收不能只依赖这些全绿结果；应先统一 v4 可执行包络与写侧整型 schema，再只补上述边界的定向回归。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–round11 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；关键抽查 exact、compact/WAR、单段 cat、M2 与 sidecar 引入/修复补丁；两仓 `git diff --check HEAD` 均无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–11 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–11 未提交修复 |
| GeneSim B=1/B=2 prefill 对照与编译器 `check_prefill_length` 探针 | 本次实际验证 | v4/B=1、`prefill_seq_len=4` 的 5-token prefill 经共享 resolver 返回 `(128,1,1)`；B=2 对照抛出 prefill 包络错误；编译器对同一 5-token 输入抛 `ValueError` | 当前两仓工作区；GeneSim `.venv/bin/python`，编译器 `env-pytorch.sh`；均为秒级真实函数入口，不是完整仿真或硬件测试 |
| GeneSim `_validate_concurrency_block + _resolve_execution_concurrency` 整体几何探针 | 本次实际验证 | `B=4/窗口=1`、`max_seq=64/blocks×slot=16`、B=1 超 prefill 三类均为 `ACCEPT`；B=1 到达 prefill=4 的合法对照也为 `ACCEPT`，用于排除误伤边界合法路径 | 当前 GeneSim 工作区，`.venv/bin/python`；直接经过真实 v4 校验与共享 resolver，未写 sidecar 文件 |
| 编译器 tiny 真编译 + `concurrency_payload` + 标准 JSON 探针 | 本次实际验证 | `max_seq=np.int64(16)` 编译完成，KV spec/payload 均保留 `int64`，`json.dumps` 抛 `TypeError`；另一对照中 `np.int64(prefill_seq_len)` 在 `torch.export` 提前抛 `AssertionError`，未将其误记为落盘失败 | 编译器 `env-pytorch.sh`、真实 torch.export；为避免算子编译缓存，仅将 `peak_kernel_mram_bytes` 探针置 0，不改变序列字段与 KV/payload 流程 |
| 编译器 round10/round11 修复后定向与主链测试 | 复用已有验证 | round10 主链 6、定向 163，round11 触及模块组 21，均通过；覆盖 exact、静态 B、抢占、sidecar 与组执行，但不覆盖本轮 NumPy `max_seq` 组合 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6` + round01–10/11 修复，round11 编译器仅 docstring 变化，与当前适用；记录环境为 `env-pytorch.sh`、Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6 |
| GeneSim round11 修复后主链与定向测试 | 复用已有验证 | `pipeline_execution=90`、`config_loader=40`、`compiler_placement=180`，合计 310 通过；另定向 67+220 通过，覆盖无块/v3 exact、M2、成本与加载边界，但未覆盖本轮 B=1 prefill 与整体几何负例 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–11 修复，与本轮代码一致；项目 `uv/run.sh`、`.venv` 环境 |
| 用户指定的初始基线验证 | 复用已有验证 | 编译器 16 项（118.44s）与 GeneSim `53+40+159=252` 项通过；仅作为修复链起点，不替代上述当前工作区证据 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化，故不据此判定本轮问题不存在 |
| exact 路由/PP/EP/compact/WAR、窗口/KV/弹性选宽、单段 cat、M2 成员推进与资源账复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；单段 cat 仍只在多段时进入算子编译器，M2 每真实成员依赖和 transfer 各推进一次；不据读码宣称测试通过 | 当前两仓源码、关键 `git show` 与历轮报告；历史过程文档旧表述未单独立项 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；本轮新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为秒级至分钟级定向探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。问题 1 已用 B=2、合法 B=1 边界和 v4 几何对照做反向复核，问题 2 已分离 `max_seq` 与 `prefill_seq_len` 变量；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

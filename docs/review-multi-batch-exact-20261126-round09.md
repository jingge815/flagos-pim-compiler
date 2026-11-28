# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round09
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前八轮未提交修复，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round08 的 PIM 固定/行项服务契约与整型规范化仍在，但静态 B prefill 的物理序列包络没有进入跨仓契约，导致短 prefill 的合并、exact 与最终 PIM 服务账一致地漏计补齐 token。

　　共确认 2 项问题：1 项严重、1 项低。总体结论为**本轮评审不通过**：G1 已完成，G2–G5 部分完成；既有 token 对拍通过不能替代物理执行成本守恒，round08 的活注释清扫也有一处同类残留。

## 二、修改建议

### 问题1（严重）: prefill包络未跨仓，导致成本时延失真
**问题说明**：需求 G2/G3/G4 与设计的不变量要求 exact、多 batch、sidecar 和 GeneSim 使用同一物理执行语义，M2 固定项只计一次、线性项覆盖编译器实际执行的影子行，最终 timeline、summary 与资源账同源。当前编译器对静态 B prefill 构造 `[B, prefill_seq_len]` 输入并置 `envelope_shapes=True`，形状绑定环境为空，因此实际执行全部补齐 token；`num_tokens` 只限制 KV 写入行数，并不收缩计算。GeneSim 却只从 sidecar 读取 `batch_size`，合并与逐行绑定仍按请求实际 `Tq` 计算，exact 又整体关闭包络路径。**本次实际验证**：以 `B=2、实际 Tq=4、编译 T_max=16` 为例，编译器探针测得绑定形状 `(2,16)`、`num_tokens=4`、`envelope_shapes=True`、`shape_env={}`；GeneSim 对同一成本模型 `constant=64、Tq=8` 的合并绑定为 `64+8×2×4=128` 字节、`runtime_query_tokens=8`，真实 `PIMVPU` 假 trace 的最终 profile 也是 128 字节，而当前编译器物理包络对应 `64+8×2×16=320` 字节。exact 探针同样只得到单请求 `Tq=4` 的 51.75 字节和 1 个专家行，未表示静态 B 的两个包络行及补齐位置。
**根本原因**：`812f926` 引入 `[B,T_max]` 补齐，round01 为修复通信裁行又让静态 B 统一走完整包络；GeneSim `3e1259a` 及后续 round05–08 只把“行数 B”纳入成本契约，没有把“每行序列长度 T_max”纳入同一真源。sidecar v4 并发块含 `max_seq` 和 `batch_size`，却缺少可独立于 `max_seq` 配置的 `prefill_seq_len`，读侧无法恢复实际执行形状。round08 虽把固定/行项结构贯通到 PIM profile，但传给 trace 的重复次数仍来自实际 `Tq`，所以绑定层与后端会对同一个偏少工作量“自洽地对账”。同一根因影响可合并算子、逐行算子、单成员不足组、exact prefill、PIM 时延与搬运、summary 资源账；`test_physical_groups_match_compiler_prefill_plan` 还把实际 `tq=2/3` 的成本写成跨仓黄金值，未能发现该偏差。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:372-410`（完整包络输入与执行）、`flagos-pim-compiler/runtime/scheduler.py:78-88`（包络模式不绑定 T）、`flagos-pim-compiler/genesim_bridge/placement_export.py:855-879`（并发块缺 prefill 包络）；`genesim/src/scheduler/gene_sim_scheduler.py:442-506`（按实际 Tq 绑定）、`:556-601`（逐行影子复制实际形状）、`:655-695`（exact 单请求行数）、`:7260-7277`（只有 B 包络且 exact 排除）、`:8910-9040`（派发与对账）；`genesim/src/vpu/vpu.py:317-377`、`:619-630`（trace 重复次数）；`genesim/tests/sim/test_pipeline_execution.py:3552-3603`、`:3649-3685`（exact 排除与 prefill 成本黄金值）。
**修改思路**：把静态 B 的执行包络定义为完整的“批行数 × 每行 prefill 序列长度”，而不是只传 B。若保留当前编译器的完整包络执行，应由 `CompiledModel.prefill_seq_len` 派生并版本化传入 GeneSim，加载侧严格核对，合并、逐行、exact、trace repetitions、最终 profile 与资源账统一消费该值，同时保持每个真实成员的依赖和完成事件只推进一次；若设计选择只计算真实 `Tq`，则需在编译器把计算行数与通信包络解耦，不能继续用完整 `[B,T_max]` 输入执行后再按实际长度计费。两种方向需先统一设计口径，不能只在单个成本公式乘一个系数。常驻回归应覆盖 `Tq<T_max`、`Tq=T_max`、decode、B=1、dense/exact、可合并/逐行、不足组和真实 PIM profile；若扩 sidecar 字段，还需覆盖缺字段与旧版本兼容边界。

### 问题2（低）: 回退注释仍未清理，导致维护者误判
**问题说明**：项目规范要求活注释与当前实现一致，round08 问题 3 也要求一次性清理静态 B 的旧执行语义。当前 `test_group_execution.py` 模块说明仍写“行状态不齐整的组回逐请求路径”，但 `step_wave_batched` 对任意真实组都按 B 切块并补影子，静态 B 没有该逐请求回退分支。此处为**仅核对实现但未执行**，不作为行为测试失败。
**根本原因**：round08 只改写了“不足 batch 回逐请求”的直述，没有覆盖“行状态不齐整”这一同义旧表述；检索关键词不足使同一文档内的残留逃过清扫。该误导会让维护者继续寻找不存在的合法回退路径，也可能让后续测试错误假设单请求绑定可服务静态 B。
**涉及文件**：`flagos-pim-compiler/tests/test_group_execution.py:1-6`；实际唯一路径见 `flagos-pim-compiler/runtime/executor.py:289-349`。
**修改思路**：把模块说明改为所有静态 B 组都按兼容键分组、按 B 切块、影子补齐且只给真实行采样，不再声称存在逐请求回退。同步按“回退/回逐/单行/状态不齐”等语义变体清扫活代码与测试注释，历史过程文档不单独立项。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的逐提交日志、逐提交文件统计、关键引入/修复补丁、净 diff 和当前工作区；对本轮发现执行编译器绑定、GeneSim 绑定及真实 PIMVPU 假 trace 探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 已核对；**复用已有验证**覆盖 exact、静态 B HF、PP/EP 和 MoE 成本用例 | 问题 1 使静态 B exact prefill 在编译器执行补齐行、GeneSim 却按单请求实际 Tq 计费；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、影子恢复、M2 依赖/transfer/timeline/summary；本轮反向边界确认 decode 与 `Tq=T_max` 成本一致 | 问题 1 使静态 B 短 prefill 的合并与逐行服务、PIM 时延和资源账系统性偏低 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 现有八字段由 `CompiledModel`/KV specs 派生，pipeline、predictor、autotune 共用 C3–C5 resolver，round08 整型规范化仍在；**复用已有验证**覆盖 schema、sidecar 往返与配置负例 | 问题 1 表明并发块缺少 `prefill_seq_len` 这一执行真源，现有同源检查无法发现两侧物理包络不同 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前八轮修复有当前实现和适用的复用验证；本轮未提交、未改代码，问题 1 有最小复现、相反边界与完整修复范围 | 问题 1 尚无修复与常驻回归；问题 2 是 round08 注释清扫的同类残留 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先统一静态 B prefill 的计算包络与跨仓成本口径，确保合并、逐行、exact 和 PIM 最终服务账都消费同一物理形状，再补 `Tq<T_max` 的跨仓回归；不得以现有绑定层对账或 token 对拍全绿替代该验证。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status/diff --check`、当前源码与前八轮 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交修复；`diff --check` 无错误；探针前后跟踪文件清单未变，未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01–08 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01–08 未提交修复 |
| 编译器内联探针：真实 `_exec_group_batched` 绑定与 `EventScheduler._shape_env`，假 HAL 仅截获输入 | 本次实际验证 | `B=2/Tq=4/T_max=16` 测得输入 `(2,16)`、`num_tokens=4`、`envelope_shapes=True`、`shape_env={}`，对应问题 1；未执行模型内核或宣称 token 测试通过 | 编译器 `497d1e6` + 当前未提交修复；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False |
| GeneSim 合并绑定与真实 `PIMVPU.execute_profile` 假 trace 探针 | 本次实际验证 | 同场景绑定 `data_bytes=128`、trace repetitions=8、profile 约 128 字节；物理包络应为 320 字节，对应问题 1 | GeneSim `3e1259a` + 当前未提交修复；项目 `.venv`，Python 3.12.3、PyYAML 6.0.3；假 trace 只提供周期/字节，不是硬件测试 |
| exact 单请求绑定及 `Tq=T_max`、decode、B=1 动态绑定反向探针 | 本次实际验证 | exact `Tq=4` 得 51.75 字节、1 个专家行；`Tq=T_max` 得预期 320 字节、B=2 decode 得预期 80 字节；B=1 非包络绑定为 `T=4`，确认问题边界而非误判合法路径 | 与上两项同基线和环境；纯运行期绑定与形状环境检查，未跑全仿真 |
| 编译器 round08 修复后主链与定向测试 | 复用已有验证 | 主链 48 项、定向 `23+9=32` 项通过，失败 0；覆盖 exact、多请求、sidecar、静态 B 与全链路，但不覆盖本轮 `Tq<T_max` 跨仓成本探针 | `implement-multi-batch-exact-20261126.md` 4.3、7.3、8；基线 `497d1e6` + round01–08 未提交修复，本轮核对相关文件与实施清单一致；上述 PyTorch CPU 环境 |
| GeneSim round08 修复后主链与定向测试 | 复用已有验证 | 主链 `pipeline_execution=82`、`config_loader=40`、`compiler_placement=178`，定向 284 项，合计 584 项通过、失败 0；不覆盖本轮物理 prefill 包络 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–08 未提交修复，与本轮代码清单一致；项目 `uv/run.sh` 环境，Python 3.12.3、PyYAML 6.0.3 |
| 初始指定基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过，GeneSim 合计 252 通过；仅作为八轮修复前起点，不替代上述当前工作区证据 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；代码随后变化，因此完成度采用 round08 修复后证据 |
| exact 路由/PP/EP/compact/WAR、窗口/KV/抢占、C1–C5 入口、单段 cat、删除开关及活注释复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；三个已删环境开关在活代码中无存活引用，单段 cat 不进算子编译器；不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、前八轮报告与实施台账；历史文档旧口径未立项，问题 2 仅指现行测试 docstring |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为小型内联探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。两项立项均有当前实现与本轮最小复现或现行文本证据；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round14
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round13 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round13 的单行波 KV 准入和 prefill/max 几何修复仍在当前实现中，合法多 batch、sidecar 与 M2 主路径未发现新的回归。

　　共确认 1 项严重问题：部分命中的 exact 专家链仍按完整包络行数执行，和 `k_e` 执行契约及 GeneSim 计费不一致。总体结论为**本轮评审不通过**：G1、G4 已完成，G2、G3、G5 部分完成；现有 token 对拍与命令计数不能证明 exact 的实际行数正确。

## 二、修改建议

### 问题1（严重）: 专家链仍算包络行，导致exact成本失真
**问题说明**：设计第二节要求“每专家只处理自己的 `k_e` 行”，需求 G2 要求编译器与 GeneSim 的 exact 语义一致。当前计划只把专家链输入重定向到 compact 地址，专家节点的 `arg_shapes` 仍是完整 `T` 行；`moe_rows` 只被 gather/scatter 读取，通用专家 linear 及其编译内核不读取它，HAL 的 `gate` 也只区分零命中与非零命中。**本次实际验证**：真实 tiny MoE（2 层、4 专家、top_k=2、2 DPU、prefill T=4）编译并执行后，36 条非零命中专家 linear 调用的输入全部为 `M=4`，实际共计算 144 行，而与这些 linear 调用对应的 `k_e` 合计只有 96 行；其中 24 条调用明确是 `k_e=2` 却仍计算 4 行。全命中 `k_e=4` 的调用按 4 行执行是合法对照，零命中专家不进入这些调用。
**根本原因**：`cafdb35` 把“包络形状编译且缓存键不含 `k_e`”实现成了“包络形状实际计算”，却没有为专家链建立统一的有效行数执行契约。地址重定向、零命中门控和行级 gather/scatter 分别完成了局部语义，但 `k_e` 没有贯穿 gate/up/down 投影、激活与逐元素节点、相关通信和视图；gather 自身也按包络编译并用第 0 行填尾。尾行最终被 scatter 丢弃，所以 token 对拍仍然通过；既有测试又只核对路由表、命令数量、compact 地址和零命中跳过，没有统计部分命中专家链的实际执行行数。同一根因影响所有 `T>1` 且 `0<k_e<T` 的 prefill、静态 B 的扁平 prefill/decode，以及这些阶段的 PP/EP、多泳道、NumPy 与编译内核路径；B=1 decode 的非零命中恒为 `k_e=T=1`，非 MoE 与全命中路径不应被误改。GeneSim 在 `_apply_exact_dispatch_billing` 中按 `k_e` 折算 flops/data_bytes，因此会对上述实际包络执行给出偏低的时延与资源账。
**涉及文件**：`flagos-pim-compiler/runtime/exec_plan_gen.py:962-995`（只改 compact 地址并保留包络形状）、`:1143-1169`（专家命令仅有零命中 gate）；`flagos-pim-compiler/runtime/kernels.py:130-140`（NumPy linear 对完整 `x` 做矩阵乘）、`:227-276`（编译 linear 按完整 `arg_shapes` 调用）、`:937-1010`（`moe_rows` 仅用于 gather 有效前缀且尾部补第 0 行）、`:1013-1023`（scatter 才限制累加行数）；`flagos-pim-compiler/backend/hal_numpy.py:245-264`（gate 只处理零命中跳过）；`genesim/src/scheduler/gene_sim_scheduler.py:656-696`（按 `k_e` 计费）；`flagos-pim-compiler/tests/test_moe_exact_dispatch.py:163-201`、`:322-400` 与 `flagos-pim-compiler/tests/test_moe_rows_kernels.py:141-210`（缺少部分命中专家链实际行数断言）。
**修改思路**：在执行计划与 HAL 之间定义统一的“专家命令有效行数”契约，让同一 `moe_rows` 贯穿整条专家链，而不是只给 linear 增加一个特判。compact 可以继续按包络分配、内核也可以继续按包络形状共享缓存，但 gather、投影、激活/逐元素、视图与相关通信的循环上界或有效行掩码必须按运行期 `k_e` 截断，不能把补尾行当真实工作；NumPy、tasklet 与编译内核应消费同一语义，PP/EP 只处理本宿主段，多泳道和静态 B 不得串行数。常驻回归应直接统计各专家链节点的有效计算/访问行数并和 `Σk_e` 对账，覆盖部分命中、零命中、全命中、单请求 prefill、静态 B prefill/decode、多泳道与 PP/EP；保留 token 对拍作为数值检查，同时增加编译器实际行数与 GeneSim 计费行的交叉检查，不能只修改测试期望或把 GeneSim 改成包络计费来掩盖执行偏差。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、文件触及面、关键引入/修复补丁、净 diff、工作区及 round01–13 修复链；以当前真实编译执行探针确认问题 1 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主段、compact/WAR、`no_grad`、tiled 拒绝和 `moe_segment_bytes` 仍在；**本次实际验证**直接测得部分命中专家链行数偏离 | 问题 1 使 prefill 与静态 B 的实际工作和 GeneSim 的 `k_e` 成本不一致；PP/EP 与编译内核的同类影响仅有当前代码证据，未在本轮逐一执行 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、重放恢复、M2 依赖/transfer/timeline/summary 与最终 PIM profile；本轮核对 round13 默认波幸存集合仍统一 | 问题 1 不改变已测 token，但破坏静态 B exact 的实际工作与成本守恒；真硬件与全量回归未执行 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 已完成 | 当前 v4 九字段由 `CompiledModel`/KV specs 派生，写读两侧均核对 `prefill_seq_len<=max_seq`；C1/C2 在加载侧、C3–C5 经共享 resolver，exact 配置仍有唯一来源；**复用已有验证**覆盖 v3、类型/几何错配和三入口 | 真硬件未验证；本轮未发现新的配置旁路，问题 1 是执行行数与成本语义偏差而非字段来源分裂 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–13 修复仍有当前实现与适用的复用证据；本轮未提交、未改代码，问题 1 有真实入口最小复现、相反路径复核和同类入口分析 | 问题 1 尚无修复与常驻回归；历轮 exact 测试未覆盖部分命中专家链实际行数，不能据既有全绿关闭该目标 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先把 `k_e` 从路由表贯通到完整专家链和编译内核，再补实际行数与 GeneSim 成本的定向对账；单行波、v4 几何和 M2 的既有全绿结果不能覆盖本轮证实的包络执行问题。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–13 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；关键抽查 exact、compact/WAR、窗口物化、抢占、单段 cat、M2、sidecar 与开关删除的引入/修复补丁；两仓当前代码和测试的 `git diff --check HEAD` 无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–13 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–13 未提交修复；历史过程文档旧表述未单独立项 |
| 内联 Python 真实 tiny MoE `compile_llama2 + run_decode_loop + NumpyBackend`，包装实际 linear 内核记录 `k_e` 与输入 M | 本次实际验证 | 36 条非零命中专家 linear 全部 `M=4`，实际行数合计 144，而对应 `k_e` 合计 96；24 条 `k_e=2` 的调用仍执行 4 行，`k_e=4` 的全命中对照行为正确 | 当前编译器工作区，`env-pytorch.sh`；实测 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；仅将 `peak_kernel_mram_bytes` 置 0 避免算子编译缓存，不改变模型、路由、执行计划或 linear 数值路径；不写模型或探针文件 |
| 问题 1 的相反假设与同类路径复核 | 仅核对实现但未执行 | 零命中仍由 HAL 跳过，全命中 `k_e=T` 与非 MoE 不应改变；B=1 decode 非零命中恒为 1 行，不应按 prefill 结论误报。编译 linear、PP/EP、多泳道和静态 B 共用无有效行数约束的专家链，列为影响面但不宣称已逐一实测 | 当前 `exec_plan_gen.py`、`kernels.py`、`hal_numpy.py` 与 GeneSim 计费实现；既有零命中/全命中测试只作辅助，不替代本轮部分命中实测 |
| 编译器 round13 修复后定向与主链测试 | 复用已有验证 | `test_multi_request_decode=19`、七文件定向组 129、跨仓 `test_multi_batch_pipeline=2`，合计 150 项通过、失败 0；覆盖本轮核对的 KV 准入、静态 B、写侧几何与导出链，但不覆盖部分命中专家链行数 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6` + round01–13 修复，与当前代码一致；记录环境为 `env-pytorch.sh`、Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6 |
| GeneSim round13 修复后主链测试 | 复用已有验证 | `pipeline_execution=90`、`config_loader=40`、`compiler_placement=184`，合计 314 项通过、失败 0；覆盖 M2、exact 绑定/profile、无块/v3、加载与搜索边界，但没有与编译器实际专家链行数做交叉核对 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–13 修复，与当前代码一致；项目 `uv/run.sh`、`.venv` 环境 |
| exact PP/EP 历轮定向测试 | 复用已有验证 | `test_moe_ep` 等 PP/EP 组 37 项通过，支持宿主段、路由表和归约机制的既有结论；不据此宣称部分命中专家链行数正确 | 同一实施记录 R1 回归与第八节；基线 `497d1e6` + 当时轮次修复。此后 `graph/moe_exact.py`、`runtime/kernels.py` 未改，round13 仅改默认波准入与通用几何，故仅复用于未变的 PP/EP 机制 |
| 用户指定的初始基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `53+40+159=252` 项通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由/compact/WAR、窗口物化、弹性选宽、单段 cat、M2 成员推进、summary 与旧开关清理复核 | 仅核对实现但未执行 | 除问题 1 外未见新增偏差；单段 cat 只在多段时进入算子编译器，旧 `PIM_MOE_DISPATCH` 等在活配置中无存活引用；不据读码宣称测试通过 | 当前两仓源码、关键 `git show` 与历轮报告；历史过程文档旧表述未单独立项 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、编译专家内核与 PP/EP 的新增执行探针、问题 1 修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；编译内核与 PP/EP 的同类影响只作代码级范围界定，不写成实测通过 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据仅为秒级至分钟级的真实 tiny 编译执行探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。问题 1 已用全命中、零命中、B=1 decode、非 MoE 及另一执行阶段做相反假设复核；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round19
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round18 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round18 的 MoE 蓝图真源核对与并发注册表按次加载重建仍在当前实现中，exact 行数、静态 B、窗口/KV、调度和普通 M2 主路径未发现新的行为回归。

　　共确认 1 项高优先级问题。总体结论为**本轮评审不通过**：G1、G2、G3 已完成，G4、G5 部分完成；round18 的非 MoE 写侧核对仍漏掉 IR 自身的 `moe_execution` 声明，使非法语义在导出边界未被拒绝，直到 GeneSim 加载 IR 时才晚失败。

## 二、修改建议

### 问题1（高）: 非MoE声明漏核，导致非法产物晚失败
**问题说明**：需求 G4 与设计第二节要求 IR、sidecar、`CompiledModel` 的 MoE 语义同源，非 MoE 分支也不能免检；任何三方错配或已删除语义都必须在写盘前拒绝，合法非 MoE 与 v3 路径保持兼容。当前 `_resolve_exported_moe_execution` 在 `ir_is_moe=False` 时把 `ir_execution` 强制置空，后续只核对独立参数，因此非 MoE IR 自带非空 `moe_execution` 会绕过 v3/v4 写侧检查。**本次实际验证**：以现有 tiny Llama 图与最小 IR 执行真实 `export_placement_to_genesim`，非 MoE IR 分别携带 `dynamic_dispatch`、`exact_dispatch` 时，v4 和 v3 均成功返回并写出放置结果；placed IR 原样保留非法声明，sidecar 不含 `moe_config`。干净非 MoE IR 的 v3/v4 对照也正常，证明不是合法兼容路径被误判。
**根本原因**：round18 把“非 MoE 分支同样核对”实现成了“只有 MoE IR 才读取 IR 语义”，条件表达式 `str(ir.get("moe_execution", "")) if ir_is_moe else ""` 在三方核对之前丢弃了第三方证据；独立参数检查不能替代 IR 自声明检查。相同根因同时影响 `compiled` 存在的 v4 与 `compiled=None` 的 v3 直接导出入口，以及合法值 `exact_dispatch` 和 `dynamic_dispatch`/`dense_sim` 等已删除值。现有测试覆盖了“蓝图 MoE + 非 MoE IR”和“非 MoE IR + 独立参数”，没有覆盖“蓝图非 MoE + IR 自声明非空”，所以 round18 的全绿结果未能闭合该同类路径。**本次实际验证**还确认 GeneSim `ModelIR.from_dict` 会拒绝上述两种非空声明并接受空声明，因此当前后果是非法产物越过写侧、在下游晚失败，而不是已证实的静默 token 错算。
**涉及文件**：`flagos-pim-compiler/genesim_bridge/placement_export.py:948-1018`（`_resolve_exported_moe_execution`，尤其 `:963-1003`）；`flagos-pim-compiler/genesim_bridge/placement_export.py:1021-1107`（所有 v3/v4 直接导出均汇入的唯一写侧边界）；`flagos-pim-compiler/tests/test_sidecar_concurrency.py:289-383`（三方契约测试缺少非 MoE IR 自声明矩阵）；`genesim/src/ir/model_ir.py:498-517`（下游延迟拒绝位置）。
**修改思路**：在统一写侧边界无条件读取并规范化 IR 的 `moe_execution`，再按 MoE 身份统一核对蓝图、独立参数与 IR 三方：非 MoE 身份下三方有效语义都必须为空，任何非空 IR 声明（含 `exact_dispatch` 和已删除值）均在 v3/v4 写盘前指名拒绝；MoE 身份继续只接受 `exact_dispatch`。不要把合法的非 MoE 空声明、合法 exact v3 或蓝图 exact 而 IR 省略声明的兼容路径一并拒绝。常驻测试应按 v3/v4 × IR 自声明（空、`exact_dispatch`、`dynamic_dispatch`、`dense_sim`）做矩阵，并断言失败时不写 IR 或 sidecar；下游 `ModelIR` 的晚失败只能作对照，不能替代写侧负例。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、exact/窗口/KV/调度/sidecar/M2 关键引入与修复补丁、净 diff、工作区及 round01–18 问题链；以当前真实导出与下游加载探针确认本轮问题 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前 `k_e` 已贯穿专家链，整批固定项按真实路由样本计算，独立 `silu` 复用包络缓存；**复用已有验证**覆盖行数、零/全命中、静态 B、PP/EP、token、组级成本与最终 PIM profile | 结论限合法 exact 蓝图与 CPU/tiny 验证；本轮问题是非 MoE 非法产物写边界，不否定合法 exact 数值链；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 已完成 | 当前 M2 仅合同 op、同 phase、同 `group_tq` 的不同请求，完成事件逐成员推进依赖与 transfer；**复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项、timeline/summary、资源账及 v4→v3 兼容计费 | 真硬件未验证；本轮未发现新的 token、依赖推进或成本守恒偏差 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 当前 v4 九字段从 `CompiledModel`/KV specs 派生，写读两侧核对类型和四项整体几何；C1/C2 在加载侧、C3–C5 经共享 resolver 覆盖 pipeline/predictor/autotune；**复用已有验证**覆盖 v3、非法类型/几何、搜索入口及注册表重建 | 问题 1 允许非 MoE IR 的自声明错配与旧语义越过写侧，直到 GeneSim 加载才失败；真硬件未验证 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–16 的主要修复仍在当前实现中；round18 问题 2 的并发注册表修复有当前实现与适用测试；本轮未提交、未改代码，问题 1 有真实入口最小复现、合法对照、下游反向复核与同类入口分析 | round18 问题 1 在非 MoE IR 自声明路径未完全闭合，本轮尚无对应修复与常驻回归；历轮全绿测试未覆盖该矩阵，不能据此关闭 G5 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应在统一导出边界补齐非 MoE IR 的自声明核对，而不是依赖 GeneSim 晚失败；合法 exact、多 batch、普通 M2 和并发注册表重建证据继续有效，但不能用来否定本轮实测的非法产物外流。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–18 review/implement 交叉核对 | 本次实际验证 | 实际确认指定区间为 34+6 个提交，覆盖提交意图、文件触及面与关键修复链；两仓当前 `git diff --check HEAD` 均无错误，工作区代码/测试增删统计与实施记录一致 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–18 未提交修复，当前工作区 diff SHA-256=`6db2834c074551d8b315578ad8868345414b009984765c5948b8bce04eb6d145`；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–18 未提交修复，diff SHA-256=`25aad650df4bbb50cec09b3ce46e0e2a84cf9a39982933feec3fcf0e530cde6e`；历史文档旧表述未单独立项 |
| 内联 Python 复用 `annotated_tiny_llama` 与最小 IR，执行真实 `export_placement_to_genesim`；以内存拦截 `Path.write_text` 区分写出结果 | 本次实际验证 | v4 非 MoE IR + `dynamic_dispatch`：写出 v4，placed IR 保留 `dynamic_dispatch`、sidecar 无 `moe_config`；v4 + `exact_dispatch` 同样写出；v3 + `dynamic_dispatch` 同样写出。干净非 MoE v3/v4 均正常且不带 `moe_config`，证明非法声明被放行而合法路径未被误判 | 当前编译器工作区及上述 diff 基线；`env-pytorch.sh`，本次实测 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；真实导出函数与现有测试图/IR 夹具，写盘调用被拦截，未写探针文件、未跑全量测试 |
| `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python` 内联构造 `ModelIR.from_dict`，复核非 MoE IR 自声明的下游行为 | 本次实际验证 | `dynamic_dispatch` 与 `exact_dispatch` 均抛 `ValueError: 非 MoE 模型不应带 top_k/专家宽度/执行语义`；空声明正常接受。证明非法产物会在下游晚失败，不能把该下游拒绝当作写侧已闭环，也不将其夸大为 token 错算 | 当前 GeneSim 工作区及上述 diff 基线；项目 `.venv`，本次实测 Python 3.12.3、torch 2.14.1+cpu；纯内存最小 IR，未写文件、未跑完整仿真 |
| round18 修复后的编译器与 GeneSim 定向、主链测试 | 复用已有验证 | 合计 457 项通过、失败 0：编译器主链 2 + 定向 100，GeneSim 355；覆盖三方语义已有矩阵、v4 九字段、注册表生命周期、管线执行与主链，但不含本轮“非 MoE IR 自声明”负例 | `implement-multi-batch-exact-20261126.md` 4.2 R42/R43、4.3、7.3、8；基线 `497d1e6/3e1259a` + round01–18 修复。当前编译器代码 `+565/-127`、测试 `+2229/-44`，GeneSim 非 README 源码 `+794/-185`、测试 `+2322/-30`，均与记录一致，证据适用；环境同本轮实测，未重复执行 |
| round14–16 exact、窗口/KV、抢占和普通 M2 定向测试，round18 未重跑且代码未变的适用项 | 复用已有验证 | 实施记录所列 `test_moe_exact_dispatch`、`test_moe_ep`、`test_moe_rows_kernels`、组执行/多请求/抢占，以及 GeneSim exact 计费、PIM profile、普通 M2、summary/config/autotune 定向用例均通过；支持合法 exact 与多 batch 目标，不覆盖本轮非法非 MoE IR | 同一实施记录 4.2 R37–R41、7.2、8；基线 `497d1e6/3e1259a` + 相应历轮修复，最终代码/测试净增删与当前一致；编译器与 GeneSim 环境同本轮实测，未默认重跑全量回归 |
| 用户指定的循环启动前基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `pipeline_execution=53`、`config_loader=40`、`compiler_placement=159` 通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由表/compact/WAR、窗口物化、逐行 position/KV、弹性调度、单段 cat、C1–C5、旧开关清理及 round18 其余修复复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；单段 cat 只在多段时编译，旧三开关在活 Python 配置中无存活引用，并发注册表在加载与直接校验入口均先清后登记。不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、现有测试与历轮报告；相反路径复核确认合法 exact、干净非 MoE/v3、B=1、无块、全命中和普通 M2 不应被上述修复误改 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述秒级内存探针与 tiny 图导出，未重复执行修复方已跑且代码未变的测试 |

　　本轮新跑证据与复用结果已分开标注，操作过程不作为未执行命令的通过结论。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

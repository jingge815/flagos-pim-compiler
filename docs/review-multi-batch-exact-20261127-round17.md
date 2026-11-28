# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round17
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round16 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round14 的专家链有效行数、round15 的整批固定项与独立 `silu` 缓存、round16 的真实路由样本拆分均在当前实现中；窗口、KV、调度与普通 M2 主路径未发现新的行为回归。

　　共确认 1 项高优先级问题。总体结论为**本轮评审不通过**：G1、G2、G3 已完成，G4、G5 部分完成；v4 导出边界仍允许 MoE 执行语义绕开 `CompiledModel`，可生成三方错配或已删除语义的 sidecar，现有 IR/sidecar 双向核对无法发现。

## 二、修改建议

### 问题1（高）: 侧车语义失去同源，导致非法产物外流
**问题说明**：需求 G4 要求 exact dispatch 唯一化后 IR、sidecar、`CompiledModel` 同源，非法或错配组合必须在边界报错；sidecar 数值应只从编译蓝图派生，不信任调用方自报。当前 `export_placement_to_genesim` 在 MoE 分支只比较 IR 的 `moe_execution` 与独立的 `moe_execution` 参数，缺省参数又回退到 IR，从未读取或核对 `compiled.moe_execution`；传入 `compiled` 只会升级 v4 并生成并发块。**本次实际验证**：用真实 tiny Qwen 编译产物走该导出入口，合法 exact 输入正常生成 v4；将蓝图语义与 IR 错配为 `""/exact_dispatch` 仍生成 exact v4；蓝图保持 exact、IR 与独立参数均为 `dynamic_dispatch` 时也生成 dynamic v4。前一种错配中 IR 与 sidecar 字面一致，GeneSim 读侧的双向核对无法发现蓝图已不一致；后一种还使开关删除后的旧语义重新从当前写侧流出。
**根本原因**：v4 为并发块引入 `CompiledModel` 时，只把并发字段收敛到蓝图，MoE 语义仍沿用此前的“IR + 独立参数”双来源通道，没有将三方一致性纳入同一导出契约。当前 `scripts/export_pp_placement.py` 显式传入同一个对象的值，仅在调用约定正确时掩盖了缺口；直接调用导出 API、混合不同产物或未来新增调用点仍可绕过，GeneSim 读侧因看不到 `CompiledModel` 而不能补救。现有测试覆盖并发字段与 IR/sidecar 对查，但没有覆盖三方错配和已删除语义的写侧负例，因而全绿证据不能关闭该路径。
**涉及文件**：`flagos-pim-compiler/genesim_bridge/placement_export.py:1003-1051`（v4 与 MoE 语义写出）；`flagos-pim-compiler/runtime/compile.py:37-64`（蓝图语义真源）；`flagos-pim-compiler/scripts/export_pp_placement.py:235-249`（目前依赖调用方传对值）；`genesim/src/scheduler/gene_sim_scheduler.py:1554-1586`（读侧只核对 IR 与 sidecar）；`flagos-pim-compiler/tests/test_sidecar_concurrency.py:100-152`、`flagos-pim-compiler/tests/test_placement_export.py:1848-1859`（缺少三方契约负例）。
**修改思路**：在 `export_placement_to_genesim` 的统一写侧边界收敛语义来源：`compiled` 存在时以 `compiled.moe_execution or None` 为唯一编译真源，独立参数若提供则必须与其一致，IR 若声明语义也必须与蓝图一致；MoE 只接受 `exact_dispatch`，任何三方错配或旧语义都在写盘前指名拒绝，不再靠主调用点自行抄值。保留 `compiled=None` 的 v3 兼容分支和非 MoE 不写 `moe_config` 的合法路径，避免把兼容产物误判。常驻测试应覆盖蓝图/IR/参数三方错配、`dynamic_dispatch` 等已删除值、合法 exact 及非 MoE/v3 对照，证明修复作用于所有直接导出调用而非只修当前脚本。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、exact/窗口/KV/调度/sidecar/M2 关键引入与修复补丁、净 diff、工作区及 round01–16 问题链；以当前真实 tiny Qwen 导出探针确认问题 1 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前 `k_e` 已贯穿专家链，整批固定项按真实路由样本计算，独立 `silu` 复用包络缓存；**复用已有验证**覆盖行数、零/全命中、静态 B、PP/EP、token、组级成本与最终 PIM profile | 结论限合法 exact 蓝图与 CPU/tiny 验证；问题 1 是非法产物写边界，不否定合法 exact 数值链；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 已完成 | 当前 M2 仅合同 op、同 phase、同 `group_tq` 的不同请求，完成事件逐成员推进依赖与 transfer；**复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项、timeline/summary 与资源账 | 真硬件未验证；本轮未发现新的 token、依赖推进或成本守恒偏差 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 当前 v4 九字段从 `CompiledModel`/KV specs 派生，写读两侧核对类型和四项整体几何；C1/C2 在加载侧、C3–C5 经共享 resolver 覆盖 pipeline/predictor/autotune；**复用已有验证**覆盖 v3、非法类型/几何和搜索入口 | 问题 1 使 MoE 执行语义绕过蓝图三方核对，可生成错配或已删除语义的 v4；真硬件未验证 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–16 的主要修复仍在当前实现中；本轮未提交、未改代码，问题 1 有真实入口最小复现、合法对照、相反路径复核与同类入口分析 | 问题 1 尚无修复与常驻负例；历轮全绿测试未覆盖该三方契约，不能据此将 G5 关闭 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先收敛 v4 写侧的 MoE 语义真源并补三方契约负例；既有 exact 行数、token、sidecar 并发字段和普通 M2 证据继续有效，但不能用来否定本轮实测的语义产物错配。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–16 review/implement 交叉核对 | 本次实际验证 | 实际确认指定区间为 34+6 个提交，覆盖提交意图、文件触及面与关键修复链；两仓当前代码和测试的 `git diff --check HEAD` 无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–16 未提交修复，工作区 diff SHA-256=`40af6dab3363a6a945e15985559952095bfd73e3da9308ab13bcb667fb26abe5`；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–16 未提交修复，diff SHA-256=`4b7bc1531555aea6606aa102131194b80f38ca21ee8b2eadd250d971f40e1b26`；历史文档旧表述未单独立项 |
| 内联 Python 真实 tiny Qwen `compile_llama2 + export_placement_to_genesim`，比较合法 exact、蓝图/IR 错配、旧语义三条路径 | 本次实际验证 | 合法 exact 正常生成 v4；`CompiledModel=""`、IR/sidecar exact 的错配仍生成 v4；CompiledModel exact、IR/参数/sidecar dynamic 也生成 v4。证明缺口在统一写侧，而非主脚本或 GeneSim 读侧可自动拦截 | 当前编译器工作区及上述 diff 基线；`env-pytorch.sh`，Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；真实编译与导出，临时模型/IR/sidecar 已清理，未写探针文件、未跑全量测试 |
| round16 修复后的编译器与 GeneSim 定向、主链测试 | 复用已有验证 | 合计 541 项通过、失败 0：编译器主链 2 + 定向 73 + 导入检查，GeneSim 466；覆盖 exact 双行数、依赖边、普通 M2、加载与主链，但不含本轮三方语义错配负例 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6/3e1259a` + round01–16 修复，与当前代码及 diff 哈希一致；编译器环境同上，GeneSim 项目 `.venv`、Python 3.12.3、torch 2.14.1+cpu |
| 用户指定的循环启动前基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `pipeline_execution=53`、`config_loader=40`、`compiler_placement=159` 通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由表/compact/WAR、窗口物化、逐行 position/KV、弹性调度、单段 cat、C1–C5、旧开关清理及 round14–16 修复的其余复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；影子不扩大真实路由样本、独立 `silu` 部分命中退镜像、单段 cat 只在多段时编译、旧三开关在活 Python 配置中无存活引用。不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、现有测试与历轮报告；相反路径复核确认合法 exact、非 MoE/v3、B=1、无块、全命中和普通 M2 不应被本问题误改 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、问题 1 修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述分钟级真实编译/导出探针，未重复执行修复方已跑且代码未变的测试 |

　　本轮新跑证据与复用结果已分开标注，操作过程不作为未执行命令的通过结论。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

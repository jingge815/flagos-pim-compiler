# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round18
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round17 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round14–16 的 exact 行数、组级成本与缓存修复仍在当前实现中；窗口、KV、调度与普通 M2 主路径未发现新的行为回归。

　　共确认 2 项问题：1 项高、1 项中。总体结论为**本轮评审不通过**：G1、G2 已完成，G3、G4、G5 部分完成；round17 的 MoE 三方同源问题尚未修复，本轮又确认其非 MoE 反向错配与 v3 旧语义出口，并新发现连续加载产物时并发块跨产物残留。

## 二、修改建议

### 问题1（高）: 侧车语义失去同源，导致非法产物外流
**问题说明**：需求 G4 与设计第二节要求 v4 且 `compiled` 存在时以 `compiled.moe_execution or None` 为唯一编译真源，独立参数和 IR 声明必须与蓝图一致；MoE 只接受 `exact_dispatch`，三方错配或已删除语义须在写盘前拒绝，合法 v3 与非 MoE 路径保持兼容。当前 `export_placement_to_genesim` 只在 IR 专家数大于零时比较 IR 与独立 `moe_execution` 参数，缺省参数回退到 IR，从未读取 `compiled.moe_execution`；IR 为非 MoE 时则完全跳过语义核对。**本次实际验证**：以内存 IR 和蓝图执行真实导出函数，合法 v4 exact 正常返回；蓝图为空、IR 为 exact 时仍生成 exact v4；蓝图 exact、IR 与参数均为 `dynamic_dispatch` 时仍生成 dynamic v4；蓝图 exact、IR 非 MoE 时生成不带 `moe_config` 的 v4；`compiled=None` 的 dynamic IR 还生成了 dynamic v3。合法非 MoE v4 与合法 exact v3 对照均正常。
**根本原因**：v4 引入 `CompiledModel` 时只把并发字段收敛到蓝图，MoE 语义仍沿用“IR + 独立参数”双来源通道，且把非 MoE 分支误当成无需核对的捷径。`scripts/export_pp_placement.py` 显式抄入同一个对象的值，只在调用约定正确时掩盖缺口；直接导出 API、混合不同产物及 v3 写侧均可绕过，GeneSim 读侧只能比较 IR 与 sidecar，无法发现蓝图第三方错配。round17 已报告前两类 v4 错配，但当前没有对应修复和常驻负例，属于未闭合而非修后复发；本轮新增的“蓝图 MoE、IR 非 MoE”和 v3 旧语义证据说明修复不能只加在上轮探针所在的 MoE 分支。
**涉及文件**：`flagos-pim-compiler/genesim_bridge/placement_export.py:1003-1051`（版本、并发块与 MoE 语义写出）；`flagos-pim-compiler/runtime/compile.py:37-64`（蓝图语义真源）；`flagos-pim-compiler/scripts/export_pp_placement.py:235-249`（主调用点依赖手工抄值）；`genesim/src/scheduler/gene_sim_scheduler.py:1554-1586`（读侧只能做 IR/sidecar 双向核对）；`flagos-pim-compiler/tests/test_sidecar_concurrency.py:100-152`、`flagos-pim-compiler/tests/test_placement_export.py:1848-1859`（缺少三方及反向错配负例）。
**修改思路**：在 `export_placement_to_genesim` 的统一写侧边界、任何产物写盘前收敛三方语义：`compiled` 存在时以 `compiled.moe_execution or None` 为唯一蓝图值，独立参数若提供必须与其一致，IR 若声明语义也必须与蓝图一致；IR 为非 MoE 时蓝图和独立参数同样必须为空，不能省略检查。MoE 只接受 `exact_dispatch`，任何三方错配、`dense_sim`/`dynamic_dispatch` 等旧语义都指名拒绝；`compiled=None` 时保留合法 exact v3 与非 MoE 兼容，而不是保留旧语义。常驻测试应覆盖 MoE→非 MoE 与非 MoE→MoE 双向错配、v3/v4 旧语义、合法 exact、非 MoE 及 v3 对照，并断言失败前不写 IR 或 sidecar，确保所有直接导出调用都经过同一契约。

### 问题2（中）: 并发块跨产物残留，导致兼容路径错判
**问题说明**：设计要求 v3/无并发块产物保持明确兼容边界：C3–C5 不执行，静态 B 物理包络也不能启用。当前 `_validate_concurrency_block` 只在合法 v4 上给 `_compiler_concurrency` 赋值，遇到 v3 直接返回却不清空；`_load_compiler_placement` 在未配置或文件不存在时也直接返回。**本次实际验证**：同一 `GeneSimScheduler` 经真实 `_load_compiler_placement` 先加载槽宽均为 1 的合法 v4，再加载无并发块 v3，注册表仍保留完整 v4 字段；随后对两个合法请求做共享核对，被旧 C3 规则拒绝。全新调度器加载同一 v3 后注册表为 `None`，相同两个请求正常接受，证明问题在跨产物状态残留而不是 v3 本身非法。
**根本原因**：`f145066` 引入并发块登记时没有定义“每次加载重建产物状态”的生命周期，后续轮次只扩充字段和几何校验，没有处理早退路径。加载函数会被同一对象重复调用，其他编译产物登记字段也明确按“同一进程换一份产物时旧值不能残留”重建，唯独并发块缺少对称清理。残留会继续进入共享 resolver 覆盖的 pipeline/predictor/autotune 核对；**仅核对实现但未执行**还确认 `_execute_pipeline` 直接以该注册表决定 `envelope_active/prefill_envelope`，因此先加载 B>1 v4 再加载 v3/无块产物还会继承虚假静态 B 包络，而不只是误拒请求。现有 v3 测试均从全新调度器开始，无法覆盖该转换。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:846-900`（未配置、缺失文件与正式加载入口）、`:6276-6365`（v3 早退与 v4 登记）、`:6386-6452`（C3–C5 消费）、`:7315-7334`（物理包络消费）、`:951-983`（其他产物状态的重建对照）；`genesim/tests/sim/test_compiler_placement.py:4679-4691`、`:4832-4843`（仅覆盖全新对象的 v3）。
**修改思路**：把并发声明定义为当前一次加载的产物状态，而不是跨加载粘性缓存。在统一加载入口及直接校验入口的早退之前清除旧注册表，只有完整通过 v4 schema 与几何核对后才登记新值；未配置、文件缺失、v3/无块均必须得到 `None`，失败产物也不能留下上一份声明。常驻测试应覆盖 v4→v3、v4→未配置/缺失文件、B=1 与 B>1 两种前态，分别断言 C3–C5 不启用和物理包络不启用，并保留同一 v4 重载重新登记、合法 v4 及全新 v3 对照，避免把兼容产物误判或只清掉当前探针的一种返回分支。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、exact/窗口/KV/调度/sidecar/M2 关键引入与修复补丁、净 diff、工作区及 round01–17 问题链；以当前导出与连续加载探针确认两项问题 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前 `k_e` 已贯穿专家链，整批固定项按真实路由样本计算，独立 `silu` 复用包络缓存；**复用已有验证**覆盖行数、零/全命中、静态 B、PP/EP、token、组级成本与最终 PIM profile | 结论限合法 exact 蓝图与 CPU/tiny 验证；问题 1 是非法产物写边界，不否定合法 exact 数值链；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | 当前 M2 仅合同 op、同 phase、同 `group_tq` 的不同请求，完成事件逐成员推进依赖与 transfer；**复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项、timeline/summary 与资源账 | 问题 2 使连续加载的 v3/无块产物可继承 B>1 包络，兼容路径成本守恒尚未闭合；该包络后果仅核对实现，未另跑完整仿真；真硬件未验证 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 当前 v4 九字段从 `CompiledModel`/KV specs 派生，写读两侧核对类型和四项整体几何；C1/C2 在加载侧、C3–C5 经共享 resolver 覆盖 pipeline/predictor/autotune；**复用已有验证**覆盖 v3、非法类型/几何和搜索入口 | 问题 1 允许三方错配及旧语义写盘，问题 2 使无块兼容边界受上一份 v4 状态影响；真硬件未验证 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–16 的主要修复仍在当前实现中；本轮未提交、未改代码，两项发现均有当前入口最小复现、合法对照、相反路径复核与同类入口分析 | round17 问题尚无修复与常驻负例，本轮新增问题也无回归覆盖；历轮全绿测试未覆盖这些转换与三方错配，不能据此关闭 G5 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先统一导出侧的 MoE 三方语义并覆盖双向错配，再把并发块改为随每次加载重建的状态；合法 exact、常规多 batch 和普通 M2 证据继续有效，但不能用来否定本轮实测的非法产物与兼容性状态泄漏。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–17 review/implement 交叉核对 | 本次实际验证 | 实际确认指定区间为 34+6 个提交，覆盖提交意图、文件触及面与关键修复链；两仓当前 `git diff --check HEAD` 均无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–16 未提交修复，当前工作区 diff SHA-256=`f3d8ca011b1293d7ecdec40bc5532c13a4b4676ea84d51aa02ffa8c37578724f`；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–16 未提交修复，diff SHA-256=`4b7bc1531555aea6606aa102131194b80f38ca21ee8b2eadd250d971f40e1b26`；历史文档旧表述未单独立项 |
| 内联 Python 以内存 IR/蓝图执行真实 `export_placement_to_genesim`，覆盖合法 exact、双向错配、旧语义、非 MoE 与 v3 | 本次实际验证 | 合法 v4 exact、非 MoE v4、exact v3 正常；空蓝图+exact IR、exact 蓝图+dynamic IR/参数均生成 v4；exact 蓝图+非 MoE IR 生成无 `moe_config` 的 v4；dynamic v3 也可生成。证明写侧既不能发现三方错配，也不能阻止旧语义 | 当前编译器工作区及上述 diff 基线；`env-pytorch.sh`，Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；真实导出函数与返回对象，IR/蓝图使用最小内存夹具，写盘调用被拦截，未写探针文件、未跑全量测试 |
| 内联 Python 以内存 sidecar 连续调用真实 `_load_compiler_placement`，再执行共享并发核对 | 本次实际验证 | v4→v3 后 `_compiler_concurrency` 仍保留 v4 九字段，两个合法请求被旧 C3 拒绝；全新调度器加载同一 v3 后字段为 `None`，相同请求接受。相反路径证明不应全局拒绝 v3 | 当前 GeneSim 工作区及上述 diff 基线；项目 `.venv`，Python 3.12.3、torch 2.14.1+cpu，`PYTHONPATH=src`；文件读取以内存 JSON 替代，未写 sidecar、未跑完整仿真 |
| round16 修复后的编译器与 GeneSim 定向、主链测试 | 复用已有验证 | 合计 541 项通过、失败 0：编译器主链 2 + 定向 73 + 导入检查，GeneSim 466；覆盖 exact 双行数、依赖边、普通 M2、加载与主链，但不含本轮三方语义及 v4→v3 转换负例 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6/3e1259a` + round01–16 修复。当前两仓非文档净增删与记录一致，GeneSim diff 哈希相同；编译器总哈希另含 round17 `decisions.tsv` 日志，复用仅限当前读码确认未变的路径。编译器环境同本轮，GeneSim 环境同本轮实测 |
| 用户指定的循环启动前基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `pipeline_execution=53`、`config_loader=40`、`compiler_placement=159` 通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由表/compact/WAR、窗口物化、逐行 position/KV、弹性调度、单段 cat、C1–C5、旧开关清理及 round14–16 修复的其余复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；影子不扩大真实路由样本、独立 `silu` 部分命中退镜像、单段 cat 只在多段时编译、旧三开关在活 Python 配置中无存活引用。不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、现有测试与历轮报告；相反路径复核确认合法 exact、非 MoE/v3、B=1、无块、全命中和普通 M2 不应被上述修复误改 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、两项问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述秒级内存探针，未重复执行修复方已跑且代码未变的测试 |

　　本轮新跑证据与复用结果已分开标注，操作过程不作为未执行命令的通过结论。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

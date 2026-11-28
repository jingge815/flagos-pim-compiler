# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round16
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round15 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round14 的专家链有效行数修复、round15 的整批固定项修复和独立 `silu` 包络缓存修复均在当前实现中；窗口、KV、sidecar 与普通 M2 主路径未发现新的行为回归。

　　共确认 2 项问题：1 项严重、1 项中。总体结论为**本轮评审不通过**：G1、G4 已完成，G2、G3、G5 部分完成；round15 的 exact 组级成本修复把不足组影子误当独立路由样本，导致固定项、时延与资源账再次高估，且现有测试把该偏差写成了黄金值。

## 二、修改建议

### 问题1（严重）: 影子扩大命中并集，导致固定项成本高估
**问题说明**：需求 G2/G3 要求 exact 与 GeneSim 计费语义一致、成本守恒；round15 建立的契约是“固定项按组级命中并集一次、行项按组级 `k_e`，影子复制首行路由而不得再制造一份权重服务”。当前 `runtime/executor.py:377-424` 以 `replace(group[0])` 造影子，复制首行 token、位置和 KV 块表；**仅核对实现但未执行**的编译器代码链表明，影子与首行进入同一确定性前向，路由命中集相同。GeneSim 却在 `gene_sim_scheduler.py:9109-9112` 把含影子的 `group_tq` 同时传给 `_apply_exact_dispatch_billing`，后者在 `:675-697` 用它计算 `_moe_hit_fraction(group_tq)`，因此影子会额外提高固定项命中概率。**本次实际验证**：以现有 `TestPimServiceCostContract` 夹具走真实 `_execute_pipeline + PIMVPU`，`E=4/top_k=1/B=2` 时，1 真实行加 1 影子每步实测 32 字节，正确值应为 `64×0.25 + 8×(2×0.25)=20`；两个不同真实行的 32 字节是合法组级并集对照，B=1 的 18 字节和 `top_k==E` 的 80 字节也保持正确。prefill 的同类实测为 127.993571 字节，而影子复制首行路由时应为 127.358554 字节，差值来自把 16 个真实包络 token 错扩为 32 个命中样本。
**根本原因**：round15 为消除逐行固定项重复，引入整批绑定，却把“物理执行 token 数”和“产生独立真实路由的 token 数”折叠成同一个 `group_tq`。影子需要支付行工作量和 trace 重复，但其命中集是首行的子集，不能作为独立伯努利样本扩大 `1-(1-top_k/E)^Tq`。组级对账在 `:9114-9139` 又用同一个错误 `group_tq` 重算期望值，因而只能证明实现自洽，不能证明语义正确；`test_exact_group_bills_hit_union_over_physical_rows` 在 `tests/sim/test_pipeline_execution.py:4399-4423` 更将“单真实加影子”和“两真实”都断言为 32，直接固化错误假设。该根因影响 v4 静态 B>1、部分命中且不足组的 exact `expert_work/expert_comm`，覆盖 prefill/decode 及共用派发层的 PP/EP 宿主段，并传导到最终 profile、时间线和资源账；满组无影子、`top_k==E`、B=1、v3/无并发块、共享/非专家及普通非 exact M2 不应被误改。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:629-640`（命中概率）、`:657-697`（单一口径计费）、`:9096-9144`（含影子的组级绑定与同源对账）；`genesim/src/vpu/vpu.py:317-380`（最终时延与搬运消费错误比例）；`genesim/tests/sim/test_pipeline_execution.py:3687-3715`、`:4399-4423`（错误黄金值）；`flagos-pim-compiler/runtime/executor.py:377-424`（影子复制首行的真实执行前提）。
**修改思路**：在 exact 组级绑定契约中显式拆分 `physical_tq` 与 `real_route_tq`：前者含影子，用于行项 `k_e`、`runtime_query_tokens` 和 trace 重复；后者只求和真实成员，用于固定项命中并集。把这两个输入贯穿 `_apply_exact_dispatch_billing`、PIM profile 和独立对账，禁止再用一个 `tq` 同时推导两种语义；不要只对当前 decode 探针减一个影子。常驻测试应分别锚定不足组 decode=20、不足组 prefill=127.358554，并保留两真实满组=32、B=1=18、全命中=80，以及共享归约、普通 M2、v3/无块和 PP/EP 对照；修正现有错误黄金值而非删除断言。

### 问题2（中）: 旧分派残留死代码，导致接口语义漂移
**问题说明**：需求 G5 与 `CLAUDE.md` 的“删优于加、被替代旧路径直接删除”要求开关删除同时清理死代码和失效说明。当前 `runtime/exec_plan_gen.py:5` 的 `import os` 已无任何读取；`genesim/src/scheduler/gene_sim_scheduler.py:605-627` 的 `_moe_dependency_fraction` 仍保留 `tq` 形参，但 exact 唯一实现只按成本角色返回行占比，函数体不读 `tq`，三个生产调用点和测试仍被迫传值。其 docstring 还写“动态分派/命中并集”，与同函数 exact 行占比及现行唯一语义冲突；`exec_plan_gen.py:720,859,1143`、`model_ir.py:526-538` 等活注释或错误文案也保留同类旧措辞。**本次实际验证**：`git show 9ec1478^` 与 `9ec1478` 对照显示，修改前唯一 `os.environ` 用途在该提交被删，`import os` 未删，当前全文件 `os` 仅剩导入；`0cc7c08^` 与 `0cc7c08` 对照显示 dynamic 回退 `_moe_expert_fraction(role, tq)` 被删，而 helper 签名未同步调整。
**根本原因**：`9ec1478/0cc7c08` 按功能分支和环境变量名删除实现，没有以“定义—调用—测试—活注释”的完整引用链收口接口；历轮按旧符号名清扫也只能发现字面残留，不能发现已无消费者的形参和 `os` 导入。同类残留集中在 exact 唯一化后的依赖计费、路由门控和模型角色校验入口，虽不改变当前数值，却会误导后续维护者继续为不存在的 dynamic 语义传参或恢复旧口径。历史过程文档和有意保留的日期式墓碑不在本问题内。
**涉及文件**：`flagos-pim-compiler/runtime/exec_plan_gen.py:5`、`:720`、`:859`、`:1143`；`genesim/src/scheduler/gene_sim_scheduler.py:605-627`、`:5344-5356`、`:8410-8414`；`genesim/src/ir/model_ir.py:526-538`；`genesim/tests/sim/test_moe_execution_cost.py:297-347`。
**修改思路**：删除无消费者的 `os` 导入；将 `_moe_dependency_fraction` 的 `tq` 从定义、全部生产调用和测试夹具中一并移除，并把活注释与报错统一为 exact 行占比语义。清理应以当前调用图为边界：各调用点在进入 helper 前已经用 `tq/tp` 求出 `always_bytes`/形状载荷，删除 helper 的无效形参不会绕过这些必要计算；保留角色方向、共享边全量和 HOST 边测试，不把合法 exact 路径误判为旧模式。修复后只跑受影响的 `test_moe_execution_cost` 与相关加载契约定向用例，不需要全量回归。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、关键引入/修复补丁、净 diff、工作区及 round01–15 修复链；以当前 GeneSim 真实入口探针确认问题 1，以双版本 `git show` 确认问题 2 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 当前 `k_e` 已贯穿专家链，整批固定项不再逐行重复，独立 `silu` 已按包络复用缓存；**复用已有验证**覆盖行数、零/全命中、静态 B、PP/EP、token 和编译缓存；本轮实测确认不足组命中并集偏差 | 问题 1 使部分命中不足组的固定项、时延与资源账偏离真实路由；PP/EP 同类成本影响按共同派发链界定，未逐一新跑 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | 当前 M2 仅合同 op、同 phase、同 `group_tq` 的不同请求，完成事件逐成员推进依赖和 transfer；**复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项、timeline/summary 与最终 PIM profile | 问题 1 破坏静态 B exact 不足组的成本守恒；本轮未发现新的 token 分叉，真硬件未验证 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 已完成 | 当前 v4 九字段从 `CompiledModel`/KV specs 派生，写读两侧核对类型和四项整体几何；C1/C2 在加载侧、C3–C5 经共享 resolver 覆盖 pipeline/predictor/autotune，IR 与 sidecar 对查 exact 元数据；**复用已有验证**覆盖 v3、非法类型/几何和搜索入口 | 真硬件未验证；问题 1 是物理成本口径，不是字段来源或开关错配 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–15 的主要修复仍在当前实现中；本轮未提交、未改代码，两个发现均有最小证据、相反路径复核和同类入口分析 | 问题 1 是 round15 组级成本修复未拆分影子相关性的新回归，现有常驻测试需纠正；问题 2 是开关删除后接口与活注释清扫未闭合，尚无修复后定向验证 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先分离 exact 物理行与真实路由命中的成本真源，再完成 exact 唯一化后的接口清理；现有行数、token、sidecar 和普通 M2 证据继续有效，但不能用来否定本轮实测的不足组成本偏差。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–15 review/implement 交叉核对 | 本次实际验证 | 实际确认指定区间为 34+6 个提交，覆盖全部提交意图与文件触及面，并抽查 exact、compact/WAR、窗口、KV、抢占、单段 cat、M2、sidecar 和开关删除的引入/修复补丁；两仓当前 `git diff --check HEAD` 均无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–15 未提交修复，工作区 diff SHA-256=`c69ba8a78ba8dc0d166067ac107e0dc2c1925709f6c46333ef97091461a8acee`；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–15 未提交修复，diff SHA-256=`9f354fc93b0d919d12b098167217c007db5a2fd5c85b3821b15d5edcd7f49e0a`；历史文档旧表述未单独立项 |
| 内联 Python 复用 `TestPimServiceCostContract`，真实执行 `_execute_pipeline + PIMVPU`，比较 B=2 不足组/满组、B=1、prefill 与全命中 | 本次实际验证 | 不足组 decode 每步 32、正确应 20；满组 32、B=1=18、全命中=80 为合法对照；不足组 prefill 实测 127.993571、按复制路由应 127.358554。证明问题在影子命中概率，不在成员完成或普通固定项分流 | 当前 GeneSim 工作区及上述 diff 基线；项目 `.venv`，Python 3.12.3、torch 2.14.1+cpu；真实调度、exact 绑定、组级对账、最终 profile 与资源汇总，假 trace 仅提供确定单位成本；未写探针文件、未跑全量测试 |
| 问题 2 的双版本 `git show`、当前符号搜索及调用点复核 | 本次实际验证 | 证实 `os` 唯一用途已在 `9ec1478` 删除而导入残留；`_moe_dependency_fraction` 的 dynamic 消费已在 `0cc7c08` 删除而 `tq` 定义、三个生产调用和测试传参残留。未据此宣称行为测试通过 | 当前两仓源码及上述基线；只读 Git 与源码检查，未执行修复后测试；相反路径确认 `tq/tp` 的形状和载荷求值仍在调用点完成 |
| round15 修复后的编译器与 GeneSim 定向、主链测试 | 复用已有验证 | 编译器 86 项定向 +55 项执行器/多请求 +2 项跨仓端到端通过；GeneSim 450 项通过，含 `pipeline_execution=94`、`compiler_placement=184`、`config_loader=40`。支持 round14/15 既有修复仍有效，但错误黄金值不能覆盖问题 1 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6/3e1259a` + round01–15 修复，与当前代码增删统计逐项一致；编译器环境 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6，GeneSim 环境同本轮实测 |
| 用户指定的循环启动前基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `53+40+159=252` 项通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由表/compact/WAR、窗口物化、逐行 position/KV、弹性调度、单段 cat、v4 同源与旧开关清理的其余复核 | 仅核对实现但未执行 | 除本报告两项外未见新增偏差；round15 的独立 `silu` 部分命中已退镜像、全命中保持包络缓存；单段 cat 只在多段时进入算子编译器；旧三开关在活 Python 配置中无存活引用。不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、现有测试与历轮报告；编译器影子路由相同这一前提只读码确认，本轮未另跑 tiny MoE 编译探针 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、两项问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述秒级 GeneSim 定向探针，未重复执行修复方已跑且代码未变的测试 |

　　本轮新跑证据与复用结果已分开标注，操作过程不作为未执行命令的通过结论。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

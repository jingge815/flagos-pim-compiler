# 代码评审报告：删除三个回退开关，动态图与 exact_dispatch 成为唯一路径（switch-removal）

> 文档编号：review-switch-removal-20261125-round03  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-switch-removal-20261124.md  
> 关联设计文档：docs/design-switch-removal-20261124.md  
> 关联实施文档：docs/implement-switch-removal-20261124.md  
> 评审范围：flagos-pim-compiler d7819298..9ec1478（已提交）+ 工作区未提交改动（13 文件 +89/−32，含 round01/round02 修复）；genesim 40e80c15..0cc7c08（已提交）+ 工作区未提交改动（2 文件 +6/−8）  

## 一、评审概述

　　本轮为第三轮，评审对象与 round02 相同的两仓已提交区间（代码零变化）叠加工作区修复，其中相对 round02 的唯一新改动是 tests/test_opt_passes.py 机制级用例按 round02 问题 1 的修改思路升级为 float16 构图 + 机制式继承断言（+9 行）。本轮做了三层核验：其一，用回退实验逐一撤销 `_m_extent_is_symbolic` / `_slice_arg` / `_annotate` / `_widen` 四个修复点，确认新用例对每一点都会失败——round02 问题 1 的钉住缺口已闭合；其二，对 round01/round02 全部修复项做根因级复核（死赋值、语义层清扫、墓碑注释、fake 属性逐项核对在位，无孤儿导入）；其三，把残留 grep 的文件范围从代码扩展名（py/json/sh/yaml）扩展到 docs/ 之外的活文档，发现 tests/README.md 三行仍编目本次删除的机制与开关（test_prefill_buckets 整行、`PIM_MOE_DISPATCH` 排错指引两处、已删的「开关 A/B 一致」覆盖描述），属 round01 问题 2 同类根因在前两轮清扫范围之外的复发（本轮问题 1，中）。总体结论：两仓已提交区间可保持原样；工作区修复经回退实验、代码核对与 290 项用例复跑（270 编译器 + 19 genesim + 保鲜闸 1）确认有效；建议修复问题 1 后连同 implement 文档「工作区待提交清单」一并交付，round01 问题 4 的两项裁决（CLAUDE.md/README paths 口径、9 份未跟踪过程文档入库）仍待用户决定。

## 二、修改建议

### 问题1（中）: 活手册仍编目已删机制，导致排错指引失效
**问题说明**：标准是 request 验收判据「文档同步：活文档更新到当前状态」与「两仓活代码（代码/测试/脚本/策略 JSON/模板注释）对四个被删符号零残留」——tests/README.md 是 git 跟踪的测试目录活手册（无日期后缀、随测试演进维护，不属于「历史文档与 process 记录」豁免）。实际是本次删除未同步该文件三处：191 行仍整行编目已删除的 `test_prefill_buckets.py`（该文件 181 行已随 9ec1478 删除），排错项指向已删除的 `compile_llama2(prefill_seq_lens=)` 参数与 `prefill_bucket` 机制；194 行（test_architectures 行）排错项仍写「MoE 生成分叉先查 `PIM_MOE_DISPATCH` 开关与跳过集写零」；197 行（test_moe_dispatch 行）覆盖描述仍含本次删除的「开关 A/B 一致」用例行为（基线 d7819298 侧该文件 610 行的运行期分派开关 A/B 用例已删），排错项仍指向 `PIM_MOE_DISPATCH`。三处描述的机制在基线 d7819298 均真实存在（本轮 `git show d7819298` 逐行核对），本次删除后失真，即残留由本次改动引入，不是存量漂移。  
**根本原因**：与 round01 问题 2「语义层清扫按符号名 grep 只覆盖代码扩展名」同一根因的复发：清扫与两轮验证 grep 的文件范围都是 py/json/sh/yaml + docs/，tests/README.md 是 docs/ 之外的 md 活文档，落在两个范围的交集之外；switch-removal 文档「文档同步」清单（5 份活文档 + 11 份注记 + 3 处断链）同样漏列。同一根因下，凡 docs/ 与代码扩展名清单之外的活文档都可能漏扫——本轮对同类文件补扫：两仓根 README.md、genesim README.md / docs/ARCH.md / conf 均零命中，当前残留仅 tests/README.md 三行，已收敛到唯一文件。  
**涉及文件**：tests/README.md:191、194、197。  
**修改思路**：按现行机制改写三行并随待提交清单一并入库：删除 191 行 test_prefill_buckets 整行（文件与机制均已不存在）；194/197 行排错项改指向现存机制（gate 门控跳过与跳过写零在 `backend/hal_numpy.py`，跳过集为空先查 `_expert_provenance` 层域与设备路由表 k_e）；197 行覆盖描述去掉「开关 A/B 一致」并按当前 19 条用例改写。根治方式是把活文档纳入删除类改动的固定清扫范围：语义清扫的 grep 文件清单从「py/json/sh/yaml」扩展为「两仓全部 git 跟踪的活文档（tests/README.md、根 README.md、docs/ 无日期活文档如 spec-index/TODO、genesim IR.md/ARCH.md）」与代码扩展名并列成检查项，消除「换一类活文档再漏一次」的复发路径。  

## 三、核心目标完成情况

| 需求目标 | 状态 | 证据 | 缺口或外部阻塞 |
| --- | --- | --- | --- |
| 删除 PIM_DYN_SHAPE/PIM_RUNTIME_MODE，只留动态图路径 | 已完成 | 提交区间与 round01 逐行核对一致（CompiledModel 删五字段、execute_plan 统一 EventScheduler、shape_bind 两开关函数删除）；本轮复跑 test_dynamic_shape_compile 17 passed（与 moe_dispatch/moe_ep 合批 41 passed）；手搓蓝图回退 executor.py:273-292 在位（代码未变，复用 round01/02 核对） | 无 |
| 删除 PIM_MOE_DISPATCH，只留 exact_dispatch（两仓同步） | 已完成 | resolve_moe_execution 唯一解析点（exec_plan_gen.py:55 只认 EXACT_DISPATCH，未知取值直接抛，本轮代码核对；compile.py:416、export_gml.py:516/523 全走它）；本轮复跑 test_moe_dispatch 19 + test_moe_ep 5 passed、genesim moe_execution_cost 19 OK；run_full_pipeline CEVA 分支死赋值已在工作区删除（round01 问题 1，代码核对 + round02 抛错式 monkeypatch 实跑钉住） | 无 |
| 其余开关保留、死代码精简 | 部分完成 | PIM_PREFILL_SEQ_LEN/PIM_ACT_POOL_SLOTS/PIM_PARALLEL_SLOTS/PIM_WIDTH_* 等保留核对（policy_arms JSON 现存键全为保留开关）；bench_moe_dispatch.py 与 test_prefill_buckets.py 删除；round01 问题 1/2 修复逐项复核在位（死赋值、fake HAL 属性、墓碑注释统一「已于 2026-11-24 移除」、桶措辞、三模式枚举、失效示例引用），无孤儿导入（llama2_7b_model_dir/_resolve_moe_execution 均仍被主链 2873/2875 使用） | tests/README.md 三行活手册残留（问题 1） |
| 全量常规回归 0 failed、genesim 受影响目标全绿 | 已完成 | 复用 2386 passed/12 skipped/4 deselected（2026-11-24 两次跑通，round01/round02 多批抽验采信；其后 runtime/graph 核心代码零改动，工作区仅触碰脚本/测试/注释）；本轮再抽验 270 用例全绿 + genesim 19 OK + 保鲜闸 1 passed | 全量数字未按工作区状态整轮复跑（最小验证纪律） |
| 被删符号零残留 | 部分完成 | 两仓活代码（py/json/sh/yaml，含注释与报错文案）九符号与桶/开关措辞零命中（round02 全量 grep，代码未变）；「QWEN」类误匹配不存在（本轮 grep 复核）；genesim dense_sim 仅存于拒绝路径用例（test_compiler_placement.py:3587，钉住删除语义）；本轮对 docs/ 外活文档补扫 | tests/README.md:191/194/197 残留（问题 1） |
| 一致性：单点解析、同源下发、CEVA 非空即拒、计费对齐 | 已完成 | 语义值经 CompiledModel→sidecar/IR 下发，一致性核对在位（placement_export.py:958-970、export_pp_placement.py:215）；CEVA 非空即拒（ceva.py:1027，export_gml.py:516 先解析后拒、export_ceva_bundle 第一句拒绝）；本轮复跑 test_placement_export（94 passed 批次内）；genesim exact 计费代码核对（调度器 k_e 行占比 + 权重常数项×命中并集，与编译器 dispatch v2 同口径）+ 19 用例通过 | 无 |
| 两个顺带 bug 根因级修复并沉淀常驻测试 | 已完成 | 本轮回退实验（撤销任一修复点，机制级用例均失败）：_m_extent_is_symbolic 复现静态切符号行维、_slice_arg/_annotate/_widen 复现新节点缺表达式——四个回退点全被同一用例钉住；round02 问题 1 的 float16 + 机制式断言按其修改思路落地（测试内注释与实现一致） | 无 |
| genesim/models 共享产物刷新 + E 阶段仿真 | 已完成 | 保鲜闸 test_checked_in_qwen3_standalone_products_match_the_compiler_default 本轮实跑 1 passed；E 阶段 [SUCCESS] 复用文档登记（产物未变） | 无 |
| 文档同步（活文档更新、失效删除、注记统一） | 部分完成 | 11 份状态注记本轮 grep 在位（第 12 个命中为 switch-removal 自引）；spec-index 阶段范围、TODO 状态块与分桶两行标注（TODO.md:72/110）、IR.md 取值口径、vllm-integration 删除行标注逐项核对；vllm-0.31-gap / gml-expand-phases 断链全仓 grep 零命中；净行数 −1069/−227 与 diff 短统计一致（本轮重取） | tests/README.md 漏同步（问题 1） |
| 提交落两仓 HEAD、修复保持未提交 | 已完成 | 9ec1478/0cc7c08 未动；round01-03 修复以未提交状态登记在 implement 文档「工作区待提交清单」（第 28-33 行），与仓内「未经用户同意不提交」规则一致 | 两项待用户裁决（CLAUDE.md 与 README.md:230-276 的 paths 口径二选一收敛、9 份未跟踪过程文档是否入库），已登记在 implement 文档「待确认事项」 |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
| --- | --- | --- | --- |
| 回退实验 /tmp/rev3_pin_check.py（monkeypatch 逐一撤销四个修复点后跑机制级用例） | 本次实际验证 | 修复在位基线通过；撤销 _m_extent_is_symbolic → 「静态切了符号行维 dim=0」断言失败；撤销 _slice_arg → slice 缺表达式断言失败；撤销 _annotate → linear 缺表达式断言失败；撤销 _widen → _to_copy 缺表达式断言失败——四点全被钉住 | 基线 9ec1478 + 工作区（含 round02 问题 1 的 float16 修复）；pytorch env（torch 2.9.1+cpu）CPU；脚本 sys.path 指向本仓，未改仓内文件 |
| pytest tests/test_opt_passes.py -q（全文） | 本次实际验证 | 134 passed（含新机制级用例 test_tile_symbolic_rows_never_sliced_and_new_nodes_carry_exprs） | 同上 |
| pytest tests/test_dynamic_shape_compile.py + test_moe_dispatch.py + test_moe_ep.py -q | 本次实际验证 | 41 passed | 同上 |
| pytest tests/test_runtime_materialize.py + test_placement_export.py -q | 本次实际验证 | 94 passed | 同上 |
| 保鲜闸 test_checked_in_qwen3_standalone_products_match_the_compiler_default | 本次实际验证 | 1 passed | 同上；产物对应 genesim/models 六件 |
| genesim ./run.sh --test moe_execution_cost | 本次实际验证 | 19 OK | 基线 0cc7c08 + 工作区（注释修复）；genesim .venv |
| 两仓残留 grep（九符号 + 桶/开关措辞 + 断链 + docs/ 外活文档补扫） | 本次实际验证 | 代码扩展名与两仓根 README/genesim 活文档零命中；tests/README.md:191/194/197 三行残留（问题 1）；`moe_dispatch_` 为 exact dispatch v2 现役节点名前缀（exec_plan_gen.py:255）；TODO/spec-index/注记文档的命中均为删除声明本身或带注记历史文档 | 基线 9ec1478/0cc7c08 + 工作区；grep -rn 排除 test-results/.opcompiler_cache/.pytest-tmp/__pycache__ 及 request/design/implement/review 过程文档 |
| 全量常规回归（pytest tests/ -q -m "not slow"） | 复用已有验证 | 2386 passed/12 skipped/4 deselected | docs/switch-removal-20261124.md（2026-11-24 两次跑通）；round01/round02 多批抽验采信；其后 runtime/graph 核心代码零改动、工作区仅触碰脚本/测试/注释，本轮再抽验 270 用例全绿支持适用性；新增 1 条机制级用例使总数较 2386 多 1 |
| test_ceva_windows 三条边界用例、test_ceva_export::test_full_pipeline_ceva_warn | 复用已有验证 | round01 合批 80 passed（含三边界用例）/ round02 实跑 1 passed | 对应代码（gml_bridge/ceva.py、export_gml.py、run_full_pipeline.py 工作区版）自 round02 评审后未再变化（本轮工作区仅 test_opt_passes.py +9 行） |
| genesim ./run.sh --test model_ir | 复用已有验证 | OK（80 用例） | round02 实跑；genesim 代码与工作区（src/ir/model_ir.py 注释修复）自 round02 后零变化，适用性成立 |
| E 阶段独立仿真（conf/sim_qwen3_moe_pimir.yaml）、主链刷新产物 | 复用已有验证 | [SUCCESS] Simulation finished / 刷新完成 | docs/switch-removal-20261124.md；产物与相关代码未变，保鲜闸本轮转绿支持适用性 |
| test_natural_prompt_llama2_7b（手搓蓝图、无窗口模板回退） | 仅核对实现但未执行 | executor.py:273-292 模板缺失时退回窗口 0 计划在位（round01/round02 核对，本轮确认代码未变）；该用例无 slow 标记，含在复用的全量回归结论内 | 7B 用例按纪律不重跑 |
| CEVA 全流程实跑（run_ceva_pipeline.sh） | 仅核对实现但未执行 | 边界行为由 test_ceva_windows 三用例实跑钉住（复用 round01）；export_gml.py:516 先解析后拒、run_full_pipeline CEVA 分支不再解析（本轮代码核对 + round02 抛错式 monkeypatch 实跑） | CEVA 资源与共享环境约束，不实跑 |
| execute_plan 统一 EventScheduler 后 ctx 空/非空两条路径与删除前 dynamic 臂的等价性 | 复用已有验证 | round01 逐行核对等价（输入绑定/事件表语义） | runtime/executor.py 自 9ec1478 后零改动（工作区未触碰该文件） |

　　未覆盖范围及其限制：全量回归未按工作区状态整轮复跑，以本轮 290 项抽验（编译器 270 + genesim 19 + 保鲜闸 1）与 round01/02 的多批抽验旁证；7B 手搓蓝图用例、CEVA 全流程、FlagTree 编译链、E 阶段仿真未执行（后两者复用文档登记结论，产物保鲜闸本轮转绿支持适用性）。上述缺口不影响本轮结论：唯一问题（问题 1）有本次实际验证的 grep 与基线 `git show` 比对支撑；回退实验与验证脚本为评审期新建的一次性产物（/tmp），未落在仓内。总体结论：已提交区间保持原样，工作区修复有效，补齐问题 1 的 tests/README.md 三行改写后即可连同待提交清单整体交付；两项 round01 遗留裁决事项按 implement 文档「待确认事项」等用户决定。

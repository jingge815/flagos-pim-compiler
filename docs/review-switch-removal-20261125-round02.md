# 代码评审报告：删除三个回退开关，动态图与 exact_dispatch 成为唯一路径（switch-removal）

> 文档编号：review-switch-removal-20261125-round02  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-switch-removal-20261124.md  
> 关联设计文档：docs/design-switch-removal-20261124.md  
> 关联实施文档：docs/implement-switch-removal-20261124.md  
> 评审范围：flagos-pim-compiler d7819298..9ec1478（已提交）+ 工作区未提交改动（round01 修复，13 文件 +80/−32）；genesim 40e80c15..0cc7c08（已提交）+ 工作区未提交改动（2 文件 +6/−8）  

## 一、评审概述

　　本轮为第二轮，评审对象是两仓已提交的开关清理变更（与 round01 相同区间，代码零变化）叠加 round01 修复落成的未提交工作区改动。评审做了两层核验：其一，逐 hunk 读完全部未提交 diff，对 round01 四个问题逐条做根因级复核——用回退实验验证新钉住是否真的会在修复被撤销时失败、用全仓 grep 复查语义层残留是否清零、用同类路径扫描确认修复不是只对点名探针生效；其二，对已提交区间做一致性抽查（解析单点、CEVA 边界、表达式继承的同类节点创建入口、手搓蓝图回退）并复跑关键回归子集。结论：round01 问题 1、2 按根因收敛且修复范围超出点名清单（同类残留一并清扫），问题 4 按 round01 给出的「登记待裁决」选项处置完毕；问题 3 的机制级断言新增后钉住了四个回退点中的三个，唯独 `_widen` 的表达式继承未被钉住（本轮问题 1，低），原因是测试用 float32 构图使提升链整条不出现。本轮共 1 个问题（低），两仓已提交区间未发现新问题，可保持原样；工作区修复建议补齐问题 1 后随待提交清单一并交付。

## 二、修改建议

### 问题1（低）: 机制级断言未钉住 _widen 继承，导致钉住依赖引擎参数
**问题说明**：标准是 request 验收判据「顺带发现的动态图真 bug……根因级修复并沉淀常驻测试」与 round01 问题 3 的修改思路「机制级断言不依赖引擎参数」（该问题的根因正是「钉住完全依赖引擎用例的包络参数恰好越过 wram 预算」）。实际是新增用例 `test_tile_symbolic_rows_never_sliced_and_new_nodes_carry_exprs`（tests/test_opt_passes.py:1699）用 `torch.randn` 默认 float32 构图：float32 输入下 `_widen` 原样返回、图中不产生任何 `_to_copy` 提升节点，断言清单也只覆盖 slice/linear/add/cat 四类节点。回退实验（本次实际验证）证明：单独撤销 `_widen` 的表达式继承（graph/opt_passes.py:818-820）后该用例仍通过；而 float16 构图下同一回退会让 64 个激活侧 cast 节点丢失表达式（修复在位时它们全部携带，权重侧 cast 因源无表达式而不携带，属正确行为）。`_widen` 是 switch-removal 文档点名的三处修复点之一，它的钉住目前仍完全依赖引擎级用例的参数恰好触发 f16 分块——正是 round01 问题 3 要消除的依赖。  
**根本原因**：机制级断言按 round01 修复思路的字面清单（「linear/add/cat 节点均携带表达式」）构造，而不是按机制本身枚举「分块会新建哪些节点类型」；float32 样例张量让 `_widen` 所守的 float32 提升链整条不出现。同一根因下，凡按清单式处方写钉住的用例都会漏掉清单之外、但同属被修机制的节点类型；当前分块新建节点共 slice/cast/linear/add/cat 五类，其余四类已钉住或天然携带，无其它入口受影响。  
**涉及文件**：tests/test_opt_passes.py:1699-1747（新用例：float32 构图与断言清单）；graph/opt_passes.py:802-821（`_widen` 表达式继承，未被钉住）。  
**修改思路**：把该用例的样例张量改为 float16（真实动态路径 dtype，`_run`+allclose 精度足够），并把断言从清单式推广为机制式：「分块新建的所有节点中，凡源节点携带 `SHAPE_EXPR_META_KEY` 的都必须携带表达式」，一次覆盖 slice/_to_copy/linear/add/cat 五类。这样 `_m_extent_is_symbolic`、`_annotate`、`_slice_arg`、`_widen` 四个回退点全部被同一条用例钉住，不再依赖引擎参数；权重侧 cast 因源无表达式天然不触发断言，不会误判合法路径。  

## 三、核心目标完成情况

| 需求目标 | 状态 | 证据 | 缺口或外部阻塞 |
| --- | --- | --- | --- |
| 删除 PIM_DYN_SHAPE/PIM_RUNTIME_MODE，只留动态图路径 | 已完成 | 提交区间与 round01 相同（CompiledModel 删五字段、execute_plan 统一 EventScheduler、shape_bind 两开关函数删除，round01 逐行核对）；本轮复跑 test_dynamic_shape_compile 17 passed；手搓蓝图回退 executor.py:273-292 在位（本次核对实现） | 无 |
| 删除 PIM_MOE_DISPATCH，只留 exact_dispatch（两仓同步） | 已完成 | resolve_moe_execution 仍是唯一解析点（exec_plan_gen.py:55 定义，compile.py:416、export_gml.py:516/523 全走它；run_full_pipeline.py:2875 仅主链使用，CEVA 分支解析已删）；本轮复跑 test_moe_dispatch 19 passed、test_moe_exact_dispatch 与 test_runtime_scheduler 21 passed、genesim moe_execution_cost 19 OK 与 model_ir OK；genesim 侧 dense_sim 仅存于拒绝路径用例（test_compiler_placement.py:3586-3587，断言非 exact 语义被拒，属钉住删除而非残留） | 无 |
| 其余开关保留、死代码精简 | 已完成 | round01 问题 1（CEVA 死赋值）与问题 2（语义层残留）已在工作区修复：死赋值与失效注释删除、fake HAL 属性删除、墓碑注释两仓统一为「已于 2026-11-24 移除」；全仓 grep（九符号 + prefill 桶/最长 prefill/prefill 图固定长度/分桶 + vllm-0.31-gap/gml-expand-phases 断链）活代码零命中，且修复超出 round01 点名清单（bench_policy_replay.py:161、serve_pim.py 三处、vllm-backend CLI 表行、check_implement_evidence 文档示例一并清扫） | 无 |
| 全量常规回归 0 failed、genesim 受影响目标全绿 | 已完成 | 复用已有验证：2386 passed/12 skipped/4 deselected（round01 记录，基线 9ec1478/0cc7c08，其后 runtime/graph 核心代码零改动）；本轮针对工作区改动补跑 11 个子集共 300 用例全绿（见验证边界），新增用例使总数较 2386 多 1 | 全量数字未按工作区状态复跑（最小验证纪律） |
| 被删符号零残留 | 已完成 | 两仓活代码（py/json/sh/yaml，含注释与报错文案）符号级与语义级双零命中；「QWEN」类误匹配不存在；genesim「层面分桶」为 PU 分配概念与 prefill 桶无关；`moe_dispatch_L` 为 exact dispatch v2 的现役节点名前缀 | 无 |
| 一致性：单点解析、同源下发、CEVA 非空即拒、计费对齐 | 已完成 | 解析单点结构本轮代码核对（见上行证据）；CEVA 边界迁至 export_gml.py:516 自解析 + require_supported_moe_execution 非空即拒（round01 用 test_ceva_windows 三用例实跑钉住，代码未变复用）；test_ceva_export 的 monkeypatch 改为抛 AssertionError 钉住「CEVA 分支不得再解析」（比 round01 要求的删除更强，本次实跑 1 passed）；genesim 计费单一 exact 口径（k_e 行占比 + 权重常数项按命中并集），19 用例复跑通过 | 无 |
| 两个顺带 bug 根因级修复并沉淀常驻测试 | 已完成 | 回退实验（本次实际验证）：撤销 `_m_extent_is_symbolic` 用例失败（静态切符号行维）、撤销 `_annotate`/`_slice_arg` 继承用例失败（新节点缺表达式）；台账归因已修正（implement 文档第 23 行登记引擎级 + 机制级断言） | `_widen` 继承的机制级钉住缺失（问题 1，低）；引擎级钉住仍在（round01 验证的 prefix_cache/chunked 用例） |
| genesim/models 共享产物刷新 + E 阶段仿真 | 已完成 | 保鲜闸 test_checked_in_qwen3_standalone_products_match_the_compiler_default 本轮实跑 1 passed；E 阶段 [SUCCESS] 复用 round01 记录（产物与代码未变） | 无 |
| 文档同步（活文档更新、失效删除、注记统一） | 已完成 | 11 份状态注记本轮 grep 在位（第 12 个命中为 switch-removal 文档自引）；净行数 −1069/−227 与 diff 短统计一致（本轮重取）；round01 问题 2 的文档面残留（vllm-backend CLI 表行、check_implement_evidence 示例）已修 | 无 |
| 提交落两仓 HEAD、修复保持未提交 | 已完成 | 9ec1478/0cc7c08 未动；round01 修复以未提交状态登记在 implement 文档「工作区待提交清单」（第 28-33 行），与仓内「未经用户同意不提交」规则一致 | 两项待用户裁决：CLAUDE.md 与 README.md:230-276 的 paths 口径二选一收敛；9 份未跟踪过程文档是否入库（implement 文档「待确认事项」已登记） |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
| --- | --- | --- | --- |
| 回退实验 /tmp/rev2_pin_check.py（monkeypatch 模拟撤销四个修复点 + float16 变体统计 cast 节点表达式） | 本次实际验证 | 撤销 `_m_extent_is_symbolic` 用例失败（切符号行维）；撤销 `_annotate`、`_slice_arg` 继承用例均失败；撤销 `_widen` 继承用例仍通过（钉住缺口，问题 1）；f16 构图修复在位时激活侧 cast 全携带表达式，撤销后 64 个丢失 | 基线 9ec1478 + 工作区修复；pytorch env（torch 2.9.1+cpu），CPU；脚本 sys.path 指向本仓，未改仓内文件 |
| pytest 子集十批：test_opt_passes（134）、test_moe_exact_dispatch+test_runtime_scheduler（21）、test_ceva_export::test_full_pipeline_ceva_warn（1）、test_multi_request_decode（14）、test_implement_evidence（25+1 skipped）、test_dynamic_shape_compile（17）、test_moe_dispatch（19）、test_serve_pim_preflight（15）、test_vllm_capabilities+test_architectures（53）、保鲜闸（1） | 本次实际验证 | 300 passed / 1 skipped 全绿；覆盖工作区改动触及的全部模块（run_full_pipeline、serve_pim、vllm_worker 报错文案、check_implement_evidence、新机制级用例） | 同上；串行执行避免 round01 记录的并发缓存干扰；含被改文案的三个钉住文件（serve_pim_preflight、vllm_capabilities、implement_evidence）均因文案改动补跑 |
| genesim ./run.sh --test moe_execution_cost、model_ir | 本次实际验证 | 19 OK、model_ir OK | 基线 0cc7c08 + 工作区注释修复；genesim .venv |
| 两仓残留 grep（九符号 + 桶机制措辞 + 断链 + prefill 图措辞复核 + moe_dispatch 读者核对） | 本次实际验证 | 活代码零命中；`moe_dispatch` 在 backend/runtime 的唯一命中为 exact dispatch v2 节点名前缀；run_full_pipeline 删除死赋值后无孤儿导入（`llama2_7b_model_dir`/`_resolve_moe_execution` 均仍被主链 2873/2875 使用） | 基线 9ec1478/0cc7c08 + 工作区；grep -rn 排除 test-results/.opcompiler_cache/.pytest-tmp/__pycache__ |
| 全量常规回归（pytest tests/ -q -m "not slow"） | 复用已有验证 | 2386 passed/12 skipped/4 deselected（2026-11-24 两次跑通，round01 抽验支持采信） | docs/switch-removal-20261124.md；基线 9ec1478/0cc7c08；其后 runtime/graph/comm/memory 核心代码零改动，工作区仅触碰脚本/测试/注释与本轮复跑覆盖的报错文案，适用性成立 |
| test_moe_ep、test_runtime_materialize、test_placement_export、test_ceva_windows | 复用已有验证 | round01 实跑 24/40/80（与 dynamic_shape_compile、ceva_export 合批）全绿 | round01 报告；对应代码路径本轮工作区未触碰，本轮以 test_dynamic_shape_compile（17）与 test_ceva_export 单测复跑旁证 |
| E 阶段独立仿真（conf/sim_qwen3_moe_pimir.yaml） | 复用已有验证 | 文档登记 [SUCCESS] Simulation finished | docs/switch-removal-20261124.md；产物对应 genesim/models 六件，保鲜闸本轮转绿支持适用性 |
| test_natural_prompt_llama2_7b（手搓蓝图、无窗口模板回退） | 仅核对实现但未执行 | 代码路径核对：_prefill_plan/_window_plan 模板缺失时退回 compiled.prefill.plan / getattr(compiled, phase).plan（executor.py:273-292，本轮重读确认在位）；该用例无 slow 标记，含在复用的全量回归结论内 | 7B 用例按纪律不重跑 |
| CEVA 全流程实跑（run_ceva_pipeline.sh） | 仅核对实现但未执行 | 边界行为由 test_ceva_windows 三用例实跑钉住（round01，代码未变复用）；export_gml.py:516 先 resolve 再拒、run_full_pipeline CEVA 分支不再解析（本轮代码核对 + 抛错式 monkeypatch 实跑） | CEVA 资源与共享环境约束，不实跑 |

　　未覆盖范围及其限制：全量回归未按工作区状态整轮复跑，以十批定向子集（含全部被改动模块）旁证，新增 1 条用例会使总数较 2386 多 1；7B 手搓蓝图用例、CEVA 全流程、FlagTree 编译链、E 阶段仿真未执行（后两者复用文档登记结论）。上述缺口不影响本轮结论：唯一问题（问题 1）有独立的回退实验与 float16 变体统计支撑，其余核验项均有本次实际验证或代码未变的复用证据。

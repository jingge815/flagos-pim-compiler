# 代码评审报告：真动态计算图（运行期地址/数据感知 + 多 batch 调度）
> 文档编号：review-true-dyn-graph-20261120-round01  
> 创建日期：2026-11-20  
> 关联需求文档：request-true-dyn-graph-20261116（工作区未入 git）  
> 关联设计文档：design-true-dyn-graph-20261116 + 用户批准计划 /home/jgfeng/.claude/plans/woolly-spinning-otter.md（唯一基准）  
> 关联实施文档：implement-true-dyn-graph-20261120（工作区未入 git）及 docs/ 下七份过程文档  

## 一、评审概述

　　本轮评审覆盖 flagos-pim-compiler 仓 `f8b23d4..HEAD` 共 18 个提交（约 +3965/-124）与 genesim 仓 `6d24d30..HEAD` 共 2 个提交（+320/-31）；两仓工作区均无代码改动（compiler 侧仅 3 份未跟踪 docs 文档）。整体判断：五个里程碑（M1 物化 / M2 exact 转默认 / M3 混批 / M4a GeneSim / M4b 首片+EP）主体全部落地，核心对拍主张（三模式 token 逐位一致、行数守恒、路由表位级、ep=1 不变、no_grad 生产图）有真实锁定的测试，本轮新跑 307 条 pytest、genesim 259 条单测与 1 次纯 TP exact 端到端仿真全绿。发现 1 个高严重性正确性缺口（M3 多 wave 步 KV 准入仍会运行中段崩，已实测复现，直接违背该提交的宣称属性）、2 个中严重性防线缺口（tiled×exact 无显式组合拒绝；CEVA exact 防线不覆盖缺省路径且文档宣称不实）、2 个低严重性台账/文档一致性问题。前几轮已知修复（E=2 出口闭包、PP 宿主子集、跳过事件竞态、no_grad 前向闭包）经抽查均从根因层面收敛且有生产路径回归锁定，未发现只修单例的复发。

## 二、修改建议

### 问题1（高）: 多 wave 步 KV 准入中段崩，导致 M3 宣称属性失效
**问题说明**：标准是 4779d25 提交信息与 `docs/mixed-batch-wave-20261117.md` 的登记：「池耗尽收窄 wave 不再运行中段崩」「池耗尽表现为『装不下的请求晚一步』而非运行中段崩」。实际是 `run_one_step` 的收窄循环（`runtime/executor.py:398-405`）在**所有 wave 执行之前**一次性评估，每个 wave 都对照同一个执行前的 `table.kv_slots_free()` 快照；wave1 执行中真实扣块后，wave2 仍按旧计数放行，`ensure` 走到 `KVSlotPool.alloc` 抛 `RuntimeError: KV 物理槽已耗尽`。本次实际验证（/tmp/review_probe_kv_narrow2.py，tiny 4 DPU、宽 2、池 7、四请求）：第二步四路全部跨界，两 wave 各需 2 块、按快照 3 块全放行，wave1 扣 2 块后 wave2 中 c 拿到最后 1 块、d 崩在半途，步内状态残缺（a/b/c 各进 1 步、d 停滞）。  
**根本原因**：准入决策对步内会被消耗的共享容量取单点快照，缺少跨 wave 的累计预留——按快照放行的每个后续 wave 都系统性高估可用量。同一根因影响 `run_one_step` 自组 wave 的全部多 wave 场景（活跃请求数 > 宽度即触发；默认宽 4、池 8 下 5~8 请求常态进入），测试 `test_kv_pool_exhaustion_narrows_wave` 只构造单 wave（3 请求宽 3）故未拦截。外部给定 waves 与外部块号路径按文档豁免，不受此影响。  
**涉及文件**：`runtime/executor.py:398-405`（run_one_step 收窄循环；`kv_blocks_needed` 纯函数本身口径正确）；`tests/test_multi_request_decode.py`（缺多 wave 收窄用例）。  
**修改思路**：收窄循环引入累计预留 `reserved`：每个 wave 按 `kv_blocks_needed(wave) > free - reserved` 收窄、放行后 `reserved += kv_blocks_needed(最终wave)`；单请求仍装不下照旧在 `ensure` 抛（容量配置错误的既有语义不变）。同时补一条「两 wave、wave1 扣块后 wave2 装不下」的红测锁定该场景。修在唯一准入决策点，一次收敛全部自组 wave 路径。  

### 问题2（中）: tiled×exact 无显式组合拒绝，导致报错误导排障
**问题说明**：标准是评审边界要求三-3 与 implement 台账、02c87cc 提交信息的登记：「tiled×exact 为不支持组合、按 fail-fast 登记」——不支持组合应是**指名组合的显式拒绝**而非裸异常。实际是 `compile_llama2` 没有组合防线，失败发生在下游图分析：本次实际验证 `graph_tiling=True` + 缺省（现为 exact）编译报 `ValueError: 层 0 找不到 router linear（mlp.gate 权重）`——分块把 router linear 拆碎后 `_gate_linear_of` 失配，诊断信息与真实根因（组合不支持）完全无关；换分块形态还可能表现为「专家出现两个 down_proj」，报错面不可预期。fail-fast 本身存在（无误算风险），但「登记的不支持组合」只存在于文档与测试注释（`_compile_tiled` 显式钉 dynamic），不在代码路径上。  
**根本原因**：不支持组合的约束没有落在 `moe_execution` 与 `graph_tiling` 汇合的唯一编译入口，依赖 `moe_exact_topology` 图分析对畸形输入自然失败兜出。同一根因影响今后一切与 exact_dispatch 不兼容的编译开关——任何新开关都会以图分析裸异常的形态暴露。  
**涉及文件**：`runtime/compile.py`（compile_llama2，`do_tiling` 与已解析 `moe_execution` 的汇合处）；`graph/moe_exact.py:139`（当前实际报错点）。  
**修改思路**：`compile_llama2` 在 `resolve_moe_execution` 与 `graph_tiling_enabled` 之后立即校验：`exact_dispatch` 且 `do_tiling` 时抛指名组合的 ValueError（提示改 `graph_tiling=False` 或 `PIM_MOE_DISPATCH=1`），并加测试锁定错误信息。组合校验收口在编译入口，同类未来开关同点拦截。  

### 问题3（中）: CEVA exact 防线不覆盖缺省路径，导致文档宣称不实
**问题说明**：标准是 `docs/moe-exact-dispatch-20261117.md` 头注：「MoE 走 CEVA 未指定时 fail-fast 提示选 dense/dynamic，不静默切换」，以及 M4b 的「exact 三层防线」。实际是三层防线全部锚在**显式传参**上：`require_supported_moe_execution(None)` 直接放行（`gml_bridge/ceva.py:1027`）；`export_gml.py` 的 `--moe-execution` 缺省 None 且不按缺省规则解析；`run_full_pipeline.py:2792` 的 `run_ceva` 仅在 `args.moe_execution` 非空时透传，而主流程在 `:2884` 解析出的缺省值（现为 exact_dispatch）**不回填 args**。缺省语义到不了 CEVA 边界：MoE 模型走 CEVA 且用户未显式传参时，bundle 会以 `moe_execution=""` 静默产出，而非文档宣称的「fail-fast 提示」。当前 CEVA 产物仅 llama（非 MoE）故实际不可达，但 M4b 下一片接入 MoE 降级导出时会踩空。  
**根本原因**：「未指定」在主链是**已解析值**（resolve 结果）、在 CEVA 支链是 None——两侧没有共享同一份解析真源，防线检查的对象与缺省规则脱节。同一根因影响 `run_ceva` 里所有读 `args.moe_execution` 原值的分支。  
**涉及文件**：`gml_bridge/ceva.py:1027-1035`；`scripts/export_gml.py`（--moe-execution 缺省与 `_main_ceva` 拦截）；`scripts/run_full_pipeline.py:2792-2794, 2884`。  
**修改思路**：主链把解析后的 `moe_execution`（非 MoE 为空串）作为唯一真源传入 `run_ceva` 并无条件透传给导出 CLI；导出侧空串跳过、其余值（含解析出的缺省 exact）过 `require_supported_moe_execution` 防线。同步修正 moe-exact-dispatch 头注或使代码与之一致。  

### 问题4（低）: M4a 台账引用的仿真产物不可溯，导致证据断链
**问题说明**：标准是 implement 台账自述「数字均有运行证据，来源见各过程文档」。实际是 `docs/implement-true-dyn-graph-20261120.md` 称「4L 真实权重 exact×纯 TP 端到端仿真跑通（4L 22.15s 报告在案）」，本次在 `test-results/full-pipeline/`、genesim `results/` 与 `/tmp` 均未定位到该产物（现有 exact e2e 落盘产物为 tp2_pp2 与 tp2_pp4 两份，均非纯 TP）。本次实际验证补齐了断链证据：tiny-4L32E、tp2pp1 纯 TP exact 端到端仿真通过（1524 token）；tp4pp1 触及 implement 台账已登记的小形状工具链下限（E=32 < 16×tp=64，router 形状与分派模式无关，dense/dynamic 同样受限）。  
**根本原因**：台账把会话内控制台输出当作「在案」证据记录，未落到可复核的 run 目录；同类风险是其它引用控制台数字的条目（如 bench 墙钟 P1/P4/P8）同样不可复核。  
**涉及文件**：`docs/implement-true-dyn-graph-20261120.md`（M4a 状态段）。  
**修改思路**：用可追溯的 run-name 重跑 4L 真实权重纯 TP exact 仿真并把 run 目录写进台账；或将台账口径改为已落盘证据（exactpp_fix_e2e 的 tp2pp2 与本轮 review_r1_tp2pp1_exact），并如实注明 4L 真实权重纯 TP 未归档。  

### 问题5（低）: M2 文档尾注与 git 状态不一致，导致台账漂移
**问题说明**：标准是仓规「文档概述已实施的内容」、文档须与 git 一致。实际是 `docs/moe-exact-dispatch-20261117.md:213-215` 尾注写「紧凑缓冲共享化批次 +147/-53……等用户下令提交」，而 80fdde6 已在本评审区间内落库。  
**根本原因**：提交发生后未回头更新文档尾部的提交状态段；「提交与否」这类易变状态散落在多份过程文档里，天然会漂移。  
**涉及文件**：`docs/moe-exact-dispatch-20261117.md:213-215`。  
**修改思路**：尾注改为已落库的提交号（80fdde6）；建议提交状态集中维护在 implement 台账一处，过程文档不再各自记录「等用户下令提交」类状态。  

## 三、核心目标完成情况

| 目标 | 状态 | 证据 | 缺口或外部阻塞 |
|------|------|------|----------------|
| M1 窗口/地址运行期物化（RegionRef 消费、池 8 编译宽 4、静态逐字节不变） | 已完成 | `runtime/materialize.py` 消费 ShapeExpr/RegionRef；`compile.py` 动态分支窗口池深与宽度分离（宽 min(4,池,槽)）；`test_runtime_materialize` 等价锚点/越池 fail-fast/4 请求动态 wave==逐个（本次实际验证，含在 40 passed 内）；静态分支 `_windows`/定容循环逐字节不动（本次核对 + M1 批次全量回归复用） | 无 |
| M2 exact_dispatch（现默认）：dispatch v2、行级 gather/scatter_add、where 尾链退役、紧凑缓冲共享（5.4×→1.07×）、跳过事件挂流队尾、三模式逐位一致 | 已完成 | `test_moe_exact_dispatch`+`test_moe_ep` 21 passed、`test_moe_dispatch` 三模式角色对拍（本次实际验证，117 批内）；E=2 topk==E、norm_topk 两语义、路由表 scatter 执行期位级快照、WAW 链 raw 层断言、缓存有界均在测；4L 三臂探针与共享化账本（复用已有验证，过程文档记录）；默认翻转守护测试在测；「专家条目按 k_e 行收缩」按替代设计达成——本次实测 exact 计划中带专家标签的通信命令为 0 条（d2h 被「行级命令留设备 + 单条 acc 归约」整体消除，M2 文档图示已记录） | tiled×exact 缺显式组合拒绝（问题2） |
| M3 混批调度：plan_wave FCFS、外部组批直喂、容量三件套与背压、KV 感知准入 | 部分完成 | `plan_wave` 纯函数、外部 waves 先全量校验、`available_windows`/`kv_slots_free` 三件套、混批==逐个、batch8 全池无冲突（本次实际验证，40 passed 内）；bench 墙钟 P4 0.74×/P8 0.84×（复用已有验证） | **多 wave 步 KV 准入仍会运行中段崩（问题1，已实测复现）**——单 wave 收窄语义正确，多 wave（请求数>宽度）违背「不中途崩」宣称属性 |
| M4a GeneSim 接线：两仓枚举锁步、moe_exec_rows、Σk_e 行计费、真实仿真 | 已完成 | 两仓 `MOE_EXECUTION_MODES`/缺省规则锁步（本次核对）；genesim model_ir 83 + moe_execution_cost 27 + compiler_placement 149 全绿（本次实际验证）；计费拆项（Tq 项×k_e、常数项×命中并集、越界序列项抛错）与 `moe_exec_rows` 只写不读（含不序列化断言）均在测；纯 TP exact 端到端仿真本次补验通过（tp2pp1，1524 token）；exact×PP tp2pp2 e2e（复用已有验证，exactpp_fix_e2e 产物 SUCCESS） | 台账引用的「4L 真实权重纯 TP 22.15s」产物未溯得（问题4）；专家端通信按行占比折算为登记的同族近似口径（文档已注明，非缺口） |
| M4b 首片 + EP：CEVA 窗口变体静态派生、exact 三层防线、exact×EP（ep=1 不变）、exact×PP no_grad 修复 | 已完成（首片口径） | `test_ceva_windows` 9 用例 + `test_ceva_export`（本次实际验证，117 批内）；变体=实例目录+bundle 平移记录、内核逐字节共享（M0-②）；exact×EP 16 DPU/8 DPU 对拍 HF 含行数守恒与零命中跳过（本次实际验证）；ep=1 逐字节不变（测试 + verify-act-reuse 三档 PASS 复用，6c202ec 树、此后 mem_planner 无改动已核）；no_grad 生产导出链红转绿（本次实际验证）；48L EP 负结果如实登记 | CEVA 防线不覆盖缺省路径（问题3，当前 llama-only 不可达）；runner 侧多请求为用户明确搁置；CEVA token-check 4.5h 终验未排期（流程事项） |

　　总体结论：唯一基准计划中的 M1/M2/M4a/M4b 首片+EP 四个目标已按验收口径完成且证据充分（含本轮独立补验的纯 TP exact 仿真）；M3 因问题1 的多 wave 中段崩判为部分完成——该缺口不影响数值正确性（fail-fast 崩溃而非错数），但违背 4779d25 的宣称属性，建议修复后再收口 M3。两条已登记取向（真路由 trace 驱动 k_e、CEVA runner 侧）与既有边界（dynamic/dense×PP 偏移）维持原登记，不计入本轮缺陷。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| pytest tests/test_moe_exact_dispatch.py + tests/test_moe_ep.py | 本次实际验证 | 21 passed（87.96s） | HEAD=49ab6d3 工作区无代码改动；torch 2.9.1+cpu |
| pytest tests/test_runtime_materialize.py + tests/test_multi_request_decode.py | 本次实际验证 | 40 passed（175.42s） | 同上 |
| pytest tests/test_moe_dispatch.py + test_moe_rows_kernels.py + test_ceva_windows.py + test_ceva_export.py | 本次实际验证 | 117 passed（98.17s） | 同上 |
| pytest tests/test_placement_export.py + tests/test_genesim_bridge.py | 本次实际验证 | 129 passed / 2 skipped（400.38s） | 同上 |
| genesim `./run.sh --test moe_execution_cost / model_ir / compiler_placement` | 本次实际验证 | 27 / 83 / 149 全 OK | genesim HEAD=40e80c1 工作区干净；uv .venv |
| 多 wave KV 中段崩复现（/tmp/review_probe_kv_narrow2.py） | 本次实际验证 | 复现 RuntimeError，步内状态残缺 | 同 pytest 基线；构造见问题1 |
| EP 出口 host/设备归属探针（/tmp/review_probe_ep_exit.py） | 本次实际验证 | exit=host 残差加经设备 forwarder（acc view）+d2h 边读 acc_land，机制自洽 | 同上 |
| exact 专家通信命令计数探针（/tmp/review_probe_exact_comm.py） | 本次实际验证 | 带专家标签的通信命令 0 条（k_e 行收缩对象已被替代设计消除） | 同上 |
| tiled×exact 报错形态探针（/tmp/review_probe_tiled_exact.py） | 本次实际验证 | 「层 0 找不到 router linear」，无组合指名 | 同上 |
| 纯 TP exact 端到端仿真 `run_full_pipeline --backend genesim --num-dpus 2 --num-stages 1 --moe-execution exact_dispatch`（run-name review_r1_tp2pp1_exact） | 本次实际验证 | 全流程通过，仿真 1524 token | tiny-4L32E（/tmp/moe_sim/models）；约 7 分钟 |
| tp4pp1 exact 端到端（run-name review_r1_tp4pp1_exact） | 本次实际验证 | 算子编译期失败：E=32<16×tp 下限（implement 台账已登记、模式无关） | 同上环境 |
| verify-act-reuse 三档 384,950 输入 PASS | 复用已有验证 | PASS | 6c202ec 提交信息与 EP 文档；此后 mem_planner.py 无提交（git log 已核），工作区无改动，适用 |
| 4L 三臂探针/紧凑共享账本/48L plan-only 账本/tiny 多窗口 8/8 | 复用已有验证 | 文档记录通过（token 逐位、行数守恒、5.4×→1.07×、池2宽2） | moe-exact-dispatch 文档；/tmp 探针产物未逐项重跑 |
| exact×PP tp2pp2 e2e 仿真（exactpp_fix_e2e） | 复用已有验证 | e_sim_pimir.log `Simulation finished`，exact_dispatch | test-results/full-pipeline/qwen3_moe_tp2_pp2_exact_dispatch_exactpp_fix_e2e（2026-11-20 14:46-14:53） |
| 台账「4L 真实权重纯 TP exact 仿真 22.15s」 | 未跑（产物缺失） | 产物未能定位（问题4）；以 tiny tp2pp1 补验替代 | — |
| 全量回归（2385 条）与 4.5h CEVA token-check | 未跑 | 按验证纪律与边界不启动 | 各过程文档记载的定向批次结果为复用依据 |
| 提交独立可回退性 | 仅核对实现但未执行 | 18 个提交按层切分、语义独立（提交信息核对） | 未做逐提交 revert 实验 |

　　未覆盖范围及其限制：全量回归未跑，静态路径「逐字节不变」除定向测试外依赖各过程文档记载的历史批次（复用）；CEVA 真实链路（GC/仿真）本轮零执行，M4b 结论仅覆盖导出侧与契约测试；48L/4L 编译探针未重跑，账本数字沿用文档登记。上述缺口不支撑「CEVA 端到端可用」的结论——该结论本就以 M4b 首片口径与降级登记为边界。操作示例与实测结果已分开陈述，未执行的命令不计入验证通过。

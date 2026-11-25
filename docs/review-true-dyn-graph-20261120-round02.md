# 代码评审报告：真动态计算图（运行期地址/数据感知 + 多 batch 调度）
> 文档编号：review-true-dyn-graph-20261120-round02  
> 创建日期：2026-11-20  
> 关联需求文档：request-true-dyn-graph-20261116（工作区未入 git）  
> 关联设计文档：design-true-dyn-graph-20261116 + 用户批准计划 /home/jgfeng/.claude/plans/woolly-spinning-otter.md（唯一基准）  
> 关联实施文档：implement-true-dyn-graph-20261120（含第七节 round01 问题修复记录）及 docs/ 下七份过程文档  

## 一、评审概述

　　本轮为第 2 轮评审，覆盖 flagos-pim-compiler 仓 `f8b23d4..HEAD` 共 18 个提交（约 +3965/-124）叠加工作区未提交的 round01 修复（runtime/executor.py、runtime/compile.py、scripts/run_full_pipeline.py 与三份测试共 +159/-15，另有两份文档口径修订），genesim 仓 `6d24d30..HEAD` 共 2 个提交、工作区干净。工作区非零与约定中「应为零」的预期不符，内容经核对正是 round01 五个问题的修复本体（提交待用户下令，符合仓规），已全部纳入评审。整体判断：round01 的 1 高 2 中 2 低五个问题全部在根因层面修复且各有先红后绿的锁定测试，本轮对三处代码修复逐一做了反向假设复核（换路径绕过、合法路径误判两个方向）并独立重跑定向测试，未发现修复引入的新问题，也未发现前几轮修复只在单例上生效的复发；五个里程碑按各自验收口径全部完成（M4b 为计划内的首片口径）。本轮评审未发现需求、设计、代码质量、测试完备性方面的新问题。

## 二、修改建议

无。

　　以下为「无」结论的核查依据（非问题清单）。问题1（多 wave KV 准入中段崩）：`runtime/executor.py` 收窄循环引入跨 wave 累计预留 `reserved`，修在唯一自组 wave 准入点——`plan_wave` 全仓生产调用方仅 `run_one_step` 一处、bench_parallel 与 profile_execution 均经它进入（本次核对），新测 `test_kv_pool_exhaustion_narrows_wave_multiwave` 以两 wave 扣块场景锁行为（本次实际验证 10 条定向测试全绿）；外部给定 waves 与外部块号路径按 mixed-batch-wave 文档登记的契约豁免，单请求装不下照旧在 `ensure` 抛、容量配置错误语义未变。问题2（tiled×exact 无显式拒绝）：`compile_llama2` 在 `resolve_moe_execution` 与 `graph_tiling_enabled` 汇合处指名拒绝并给两条逃生口，`graph_tiling_enabled` 为纯函数、计算位置前移不改变取值（本次核对），非 MoE 与 tiled×dynamic 合法路径不受影响（参数化测试两档均验）。问题3（CEVA 防线不覆盖缺省）：`main` 的 CEVA 分支与主链共用 `_resolve_moe_execution` 同一份解析真源，`run_ceva` 签名收口后全仓无第二调用点、`run_ceva_pipeline.sh` 经 `run_full_pipeline --backend ceva` 同点覆盖（本次核对）；导出边界 `require_supported_moe_execution` 对 exact_dispatch 的指名拒绝本轮独立实跑复现；直接调 export CLI 不解析缺省的取舍已在实施台账 7.2 登记（`_load_model` 现仅能载 llama，本次核对属实，非 MoE 下缺省解析恒为空串，无静默面）。问题4、5 为文档口径修订，引用的两份仿真产物目录本轮核实仍在盘且日志含完成标记，尾注已改为已落库提交号。此外抽查了四个历史修复的根因覆盖：段偏移统一（`moe_segment_bytes` 之外无残留手写偏移算术，剩余 `t_rows * dtype_bytes` 均为段宽而非段偏移）、紧凑缓冲共享的 WAR 闭合（惰性 gather 前置交错防护抛错 + 链读者登记成环，`war_waits` 对未发射读者的静默跳过被显式防线收口）、no_grad 前向闭包（修在 `moe_exact_topology` 闭包归并判据本身）、KV 准入（见问题1），均为算法层修复而非探针补丁。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| M1 窗口/地址运行期物化（materialize 消费 RegionRef、池 8 编译宽 4、静态逐字节不变） | 已完成 | `runtime/materialize.py` 消费 ShapeExpr/RegionRef，物化==bind_plan 全窗口等价锚点与越池 fail-fast 在测；静态分支不经过物化器（round01 批次验证，本轮代码未变复用） | 无 |
| M2 MoE 精确行数分派 exact_dispatch（已转默认）：dispatch v2、行级 gather/scatter_add、where 尾链退役、紧凑缓冲共享、跳过事件挂流队尾、三模式逐位一致 | 已完成 | 三模式 token 逐位一致有 tiny 矩阵 + 4L 三臂探针与三模式角色对拍测试锁定；行数守恒、路由表 scatter 执行期位级快照、WAW 链 raw 层断言、缓存有界均在测（round01 批次验证复用）；tiled×exact 缺口已由 round01 修复闭环（本轮定向测试复验）；共享化账本 5.4×→1.07× 复用文档登记 | 无 |
| M3 混批调度：plan_wave FCFS 纯函数、外部组批直喂、容量三件套与背压、KV 感知准入 | 已完成 | round01 唯一缺口（多 wave 步中段崩）已修：收窄循环跨 wave 累计预留，新测锁两 wave 场景（本次实际验证）；混批==逐个、batch 8 全池无冲突、外部 waves/外部块号契约（round01 批次验证复用）；bench 墙钟 P4/P8 复用文档登记 | 无 |
| M4a GeneSim 接线：两仓枚举锁步、moe_exec_rows、按 Σk_e 行计费、真实仿真 | 已完成 | 两仓 `MOE_EXECUTION_MODES` 与缺省规则锁步、计费拆项与 `moe_exec_rows` 只写不读均在 genesim 单测锁定（round01 全绿复用，genesim 仓本轮零改动）；端到端仿真证据以 tiny tp2pp1 纯 TP 与 tp2pp2 两份落盘产物为准（本轮核实产物在盘） | 4L 真实权重纯 TP exact 仿真产物未归档，已如实登记为待确认 Q1（口径问题非代码缺陷，重跑约数十分钟待用户安排） |
| M4b 首片 + EP：CEVA 窗口变体静态派生、exact 三层防线、exact×EP（ep=1 逐字节不变）、exact×PP no_grad 修复 | 已完成（首片口径） | 变体=实例目录+bundle 平移记录、内核逐字节共享（round01 批次验证复用）；exact 防线缺省覆盖缺口已由 round01 修复闭环，导出边界拒绝本轮独立实跑复现；exact×EP 对拍 HF、ep=1 逐字节不变、no_grad 生产导出链均在测（round01 批次验证复用，mem_planner 未再改动、verify-act-reuse 三档 PASS 继续适用） | CEVA runner 侧多请求为用户明确搁置；token-check 4.5h 终验未排期（流程事项）；两仓未 push |

　　总体结论：对照用户批准计划的验收口径，M1、M2、M3、M4a 四个目标完成且证据链闭合；M4b 按计划的首片口径完成，剩余为已登记的后续片工作与流程事项。round01 全部五个问题修复到位、无复发、无新引入缺陷，本轮评审通过。两条已登记取向（真路由 trace 驱动 k_e、CEVA runner 侧）与既有边界（dynamic/dense×PP 偏移、dense_sim/dynamic 历史行为）维持原登记，不计入缺陷。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 定向修复测试 10 条（multiwave 收窄、tiled×exact 两档拒绝、CEVA 语义透传/缺省解析/告警措辞/token-check、tiled dynamic 回归、单 wave 收窄、外部块号豁免） | 本次实际验证 | 10 passed（47.03s） | compiler 工作区修复态（HEAD=49ab6d3 + 未提交修复）；torch 2.9.1+cpu |
| export_gml.py `--moe-execution exact_dispatch` 导出边界防线 | 本次实际验证 | 指名拒绝 ValueError（M0-① 措辞），exit=1 | 同上；`--ceva-reference xinfangzhou-resource --use-opcompiler` |
| 台账引用的两份仿真产物在盘性（tp2pp1 review_r1_tp2pp1_exact、tp2pp2 exactpp_fix_e2e） | 本次实际验证 | 两目录存在，e_sim_pimir.log 均含 Simulation finished | test-results/full-pipeline/；产物内容为 round01 评审时生成，复用其运行结论 |
| 修复方回归批次（test_multi_request_decode / moe_dispatch / moe_exact_dispatch / moe_ep / runtime_materialize / ceva_export / ceva_windows / placement_export） | 复用已有验证 | 244 passed，0 failed（432.22s） | implement 台账 7.3；基线即当前工作区修复态，此后代码未变（git status 与 diff 核对一致） |
| round01 评审批次（compiler 307 条 pytest、genesim 259 单测、纯 TP exact 端到端仿真、四个探针） | 复用已有验证 | 全绿（详见 round01 报告第四节） | round01 报告；已提交区间代码此后未变（仅三处修复文件差异，由上方两行证据覆盖） |
| verify-act-reuse 三档 384,950 输入 PASS | 复用已有验证 | PASS | 6c202ec 提交记录；本轮修复未触碰 memory/mem_planner.py（git diff HEAD 已核），适用性不变 |
| 紧凑共享 WAR 闭合、no_grad 前向闭包、段偏移统一残留、CEVA 入口收敛、`graph_tiling_enabled` 纯性 | 仅核对实现但未执行 | 实现与文档登记一致，未发现绕过面 | 本轮逐处读码（exec_plan_gen.py、graph/moe_exact.py、scripts/、gml_bridge/ceva.py）；不据此宣称测试通过 |
| 全量回归（2385 条）、CEVA 真实链路（GC/仿真/token-check）、48L/4L 编译探针、4L 真权重纯 TP 仿真重跑 | 未跑 | 按验证纪律与边界不启动 | 对应结论依赖复用证据与落盘产物；Q1 补跑待用户安排 |
| 提交独立可回退性（18 提交 + 未提交修复块） | 仅核对实现但未执行 | 已提交区间按层切分语义独立（round01 已核，未变）；修复块整体依赖被修提交、随其回退 | 未做逐提交 revert 实验 |

　　未覆盖范围及其限制：CEVA 真实链路（GC 编译、仿真、token 对拍）两轮评审均零执行，M4b 结论仅覆盖导出侧、契约测试与防线行为；静态路径「逐字节不变」依赖 round01 定向测试与各过程文档记载的历史批次；genesim 侧计费与仿真结论全部复用 round01（该仓本轮零改动）。上述缺口不支撑「CEVA 端到端可用」的结论——该结论本就以 M4b 首片口径与降级登记为边界。操作示例与实测结果已分开陈述，未执行的命令不计入验证通过。

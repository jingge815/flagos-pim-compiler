# 实施：真动态计算图（台账与当前状态）

（评审-修复循环的就地更新文档；数字以可落盘复核的运行证据为准，来源见
各过程文档与第七节。）

> 关联需求文档：request-true-dyn-graph-20261116
> 关联设计文档：design-true-dyn-graph-20261116 + 用户批准计划 woolly-spinning-otter
> 关联评审文档：review-true-dyn-graph-20261120-round01（2026-11-20）

## 提交台账（branch pengcheng，未 push；genesim 同；工作区另有 round01 修复未提交，见第七节）

| 里程碑 | 提交 | 一句话 |
| --- | --- | --- |
| M1 | 40ecbcc / 1f4c15d / 0846590 | 运行期窗口物化器（materialize==bind_plan 等价锚点）、池按 8 编译宽度 4、25 条测试 |
| M2 主体 | 04e7a7c / 87d4a1e / cafdb35 | 行级算子登记与内核、exact_dispatch 第三模式（dispatch v2/行级命令/尾链退役） |
| M2 收尾 | 3321efb / 3afc0d3 | PP 托管子集修复、跳过事件挂流队尾防归约竞态、契约对齐 |
| M3 | 2138cf4 | plan_wave FCFS + 容量查询背压 |
| 共享化 | 80fdde6 | 紧凑缓冲全专家共享（4L 激活 5.4×→1.07×；48L exact 由装不下变池 2 宽 2） |
| M0 | 3b8c8c3 | 探路结论文档（Gather 不支持；mram_offset 不烧死） |
| M4a | 27f9080 + genesim df3d7c9 | --moe-execution 全模式表；枚举锁步 + moe_exec_rows + Σk_e 计费 |
| M4b 首片 | 2d85171 | CEVA 窗口变体派生 + exact 三层防线 |
| 转默认 | 02c87cc + genesim 40e80c1 | PIM_MOE_DISPATCH 缺省 1→2 |
| 小项 | c590170 / 4779d25 | 段偏移统一；KV 感知准入 |
| EP | 6c202ec | 专家级宿主集（ep=1 逐字节不变，verify-act-reuse 三档 PASS） |
| 修复 | 49ab6d3 | no_grad 前向闭包守卫（exact×PP 生产图崩溃） |

## 各核心目标当前状态

1. **M1 窗口/地址物化：完成**。物化==bind_plan 全窗口等价锚点、越池 fail-fast
   均有测试；4L 4 请求 wave 对拍逐位一致。
2. **M2 exact_dispatch（默认）：完成**。三模式 token 逐位一致（tiny 矩阵 +
   4L 三臂探针，exact 墙钟 0.74× of static）；行数守恒；零命中零提交；
   共享化后 48L exact 池 2 宽 2（plan-only 探针）。已知边界：tiled×exact
   已在编译入口指名拒绝（round01 修复，含缺省语义）；exact×EP 以外的
   EP 组合按不支持组合 fail-fast 登记。
3. **M3 混批：完成**。混批（2 prefill+2 decode 变长）== 逐个执行；batch 8
   全池无冲突；bench 墙钟 P4 0.74×、P8 0.84×（P8<P4 的观察已登记，反证
   宽度默认 4）；KV 感知准入收窄 wave，多 wave 步按跨 wave 累计预留
   收窄（round01 修复后不再运行中段崩）。
4. **M4a GeneSim：完成（含真实仿真验证）**。已落盘端到端证据：tiny
   exact×纯 TP tp2pp1（test-results/full-pipeline/
   qwen3_moe_tp2_pp1_exact_dispatch_review_r1_tp2pp1_exact，仿真完成
   10 请求/8084 token）与 exact×PP tp2pp2（同目录
   qwen3_moe_tp2_pp2_exact_dispatch_exactpp_fix_e2e）；4L 真实权重纯 TP
   会话内曾跑通但产物未归档（见第七节问题4），如需可追溯证据待补跑。
   计费 op 级恰 ×16.000、每 VPU 与公式吻合到第三位；VPU 绑定静态导入
   sidecar（384/384 机器 diff + 改声明全跟随的因果实验）。
5. **M4b 首片 + EP：完成（首片口径）**。变体派生 + 防线落地；exact 防线
   覆盖缺省路径（round01 修复后，主链解析出的缺省 exact 也会在导出边界
   被指名拒绝，不再静默落空）；runner 侧多请求改造用户搁置；CEVA
   token-check 4.5h 终验未排期。

## 过程文档（细节与证据真源）

moe-exact-dispatch-20261117 / mixed-batch-wave-20261117 / m0-ceva-probe-20261118 /
moe-exact-genesim-20261118 / m4b-ceva-window-variants-20261118 /
moe-exact-ep-20261120 / moe-exact-pp-nograd-20261120（同目录）。

## 已知遗留与待确认

- dynamic/dense×PP tiny token 与 HF 偏移：既有行为，未查（新线索）。
- 真路由 trace 驱动 k_e：取向待用户拍板（当前为均匀期望，已论证口径）。
- 小形状工具链下限：router 累加器 64B ⇒ E≥16×tp；单 tile 全展开 ⇒ 0 循环
  pimir 被 GeneSim 拒收。补齐或文档化待定。
- verify-act-reuse 同步记录指向提交前状态；该技能在相同树内容三档全 PASS，
  下次 mem_planner 变更时自然重验。
- 两仓未 push；CEVA runner 侧搁置。

## 待确认事项（评审-修复循环写入区）

| 编号 | 事项 | 状态 | 关闭说明 |
| --- | --- | --- | --- |
| Q1 | 4L 真实权重 exact×纯 TP 端到端仿真补跑归档：会话内曾跑通（22.15s）但产物未落盘，台账已改口径为已归档的 tiny tp2pp1 与 tp2pp2 两份；若要 4L 真权重纯 TP 的可追溯证据需择机重跑（约数十分钟，超出本轮验证纪律） | 未关闭 | round01 问题4；补跑产物落 test-results/full-pipeline/ 后更新 M4a 段 |

## 七、评审问题修复记录

> 关联评审文档：review-true-dyn-graph-20261120-round01（本轮依据，仅此一份）

### 7.1 问题确认与修复清单

| 问题编号 | 严重性 | 确认结果 | 根本原因 | 修复状态 | 修复方式 | 同类问题排查 | 涉及文件 | 对应测试用例 |
|----------|--------|----------|----------|----------|----------|--------------|----------|--------------|
| 1 | 高 | 成立（/tmp/review_probe_kv_narrow2.py 亲手复现：step2 中段 RuntimeError，d 停滞） | 准入决策对步内会被消耗的共享容量取单点快照，各 wave 对照同一份步初 kv_slots_free()，缺跨 wave 累计预留 | 已修复 | 收窄循环引入 reserved 累计：每 wave 按 needed > free - reserved 收窄，放行后 reserved 累加；单请求装不下仍在 ensure 报错（容量配置错误语义不变） | run_one_step 是唯一自组 wave 准入点（bench_parallel/profile_execution 均经它），kv_blocks_needed 唯一消费点即此处；外部 waves 与外部块号路径按契约豁免（test_external_blocks_skip_narrowing 在测） | runtime/executor.py（run_one_step 收窄循环） | tests/test_multi_request_decode.py::test_kv_pool_exhaustion_narrows_wave_multiwave（先红后绿） |
| 2 | 中 | 成立（/tmp/review_probe_tiled_exact.py 亲手复现：报「层 0 找不到 router linear」误导错） | 不支持组合的约束未落在 moe_execution 与 graph_tiling 汇合的编译入口，依赖下游图分析自然失败兜出 | 已修复 | compile_llama2 在 resolve_moe_execution 与 graph_tiling_enabled 汇合处立即指名拒绝，报组合本身并给两条逃生口（graph_tiling=False / PIM_MOE_DISPATCH=1） | compile_llama2 是唯一编译入口（export_pp_placement/bench 等全经它）；今后与 exact 不兼容的开关同点拦截；tiled×dynamic 既有族回归不受影响 | runtime/compile.py（compile_llama2） | tests/test_moe_dispatch.py::test_tiled_exact_dispatch_rejected_at_compile[exact_dispatch/None]（先红后绿） |
| 3 | 中 | 成立（链路追溯：main 的 CEVA 分支不 resolve、run_ceva 仅 args 非空时透传、require_supported_moe_execution(None) 放行） | 「未指定」在主链是已解析值、在 CEVA 支链是 None，两侧无共享解析真源，防线检查对象与缺省规则脱节 | 已修复 | main 的 CEVA 分支用主链同一 _resolve_moe_execution 解析后传入 run_ceva（唯一真源，非 MoE 为空串）；run_ceva 非空无条件透传到导出 CLI，解析出的缺省 exact 在导出边界被指名拒绝 | args.moe_execution 全仓只剩两个 resolve 读取点（CEVA 分支 + genesim 主流程）；run_ceva_pipeline.sh 经 run_full_pipeline --backend ceva 同点覆盖；export CLI 直接调用侧当前只能载 llama（非 MoE），不加死代码解析 | scripts/run_full_pipeline.py（main CEVA 分支、run_ceva） | tests/test_ceva_export.py::test_run_ceva_forwards_resolved_moe_execution、::test_ceva_backend_resolves_moe_default_before_run_ceva（先红后绿）；导出边界拒绝另经 export_gml.py --moe-execution exact_dispatch 实跑确认 |
| 4 | 低 | 成立（test-results/full-pipeline 与 genesim results/ 均无 4L 真权重纯 TP exact 产物） | 台账把会话内控制台输出当「在案」证据，未落到可复核 run 目录 | 已修复（口径） | 台账改为已落盘证据：tiny tp2pp1（review_r1_tp2pp1_exact，10 请求/8084 token）与 tp2pp2（exactpp_fix_e2e），如实注明 4L 真权重纯 TP 未归档；重跑受本轮验证纪律（禁长仿真）排除，补跑列为待确认 Q1 | 同类排查：其余引用控制台数字的条目（bench 墙钟 P1/P4/P8）已在文档标注「复用已有验证」，非「在案」口径，维持 | docs/implement-true-dyn-graph-20261120.md（M4a 状态段、待确认 Q1） | 产物核对：两 run 目录 e_sim_pimir.log 均含 Simulation finished、summary.json 完整 |
| 5 | 低 | 成立（尾注写「等用户下令提交」而 80fdde6 已在本区间落库） | 提交发生后未回头更新文档尾部提交状态段；易变状态散落多份过程文档 | 已修复 | 尾注改为已落库提交号 80fdde6（4 文件 +193/-70），并声明提交状态只在实施台账维护 | 全 docs 扫「等用户下令提交」类待办态仅此一处（其余「未提交」字样均为历史时点陈述，非待办） | docs/moe-exact-dispatch-20261117.md（尾注） | 文档 diff 人工核对 |

核心目标完成度补齐：评审判 M3「部分完成」的唯一缺口即问题1，修复并回归
通过后 M3 按原验收口径收口（上方状态段已更新）；M2/M4a/M4b 的缺口列分别
对应问题2/4/3，均已闭环。runner 侧多请求与 CEVA token-check 终验维持
用户已搁置/流程事项登记，不计入本轮缺陷。

### 7.2 未修复问题与实现取舍说明

- 问题4 采评审给出的方案二（改台账口径）而非重跑 4L 真权重仿真：本轮验证
  纪律明确禁止小时级命令与仿真长跑，方案一不可执行；补跑列为 Q1 待用户
  择机安排。
- 问题3 未在 export_gml.py 导出侧加缺省解析：该 CLI 的 _load_model 现只能
  载 llama（非 MoE），缺省解析结果恒为空串，加上即死代码；防线的缺省覆盖
  由主链解析真源保证（run_full_pipeline 与 run_ceva_pipeline.sh 两个入口
  已同点覆盖）。
- moe-exact-dispatch-20261117.md 头注「MoE 走 CEVA 未指定时 fail-fast」
  经问题3 修复后与代码一致，头注本身不改。

### 7.3 回归测试结果

历轮趋势：评审 round01 基线批次 307 passed（4 批 pytest，含 genesim 侧
259 单测与 1 次纯 TP exact 端到端仿真）→ 本轮：244 passed，0 failed。

- 执行命令：`python -m pytest tests/test_multi_request_decode.py
  tests/test_moe_dispatch.py tests/test_moe_exact_dispatch.py
  tests/test_moe_ep.py tests/test_runtime_materialize.py
  tests/test_ceva_export.py tests/test_ceva_windows.py
  tests/test_placement_export.py -q`
- 执行结果：244 passed，0 failed，0 skipped（432.22s，本次实际验证）
- genesim 侧本轮无代码改动（HEAD=40e80c1 与评审验证时一致），按验证纪律
  不重复执行；mem_planner.py 未改动，verify-act-reuse 适用性不变。
- 评审探针复跑：/tmp/review_probe_kv_narrow2.py 修复后 step2 正常收窄
  （未再复现中段崩）；/tmp/review_probe_tiled_exact.py 修复后报指名组合
  的 ValueError；export_gml.py --moe-execution exact_dispatch 在导出边界
  指名拒绝（三项均本次实际验证）。

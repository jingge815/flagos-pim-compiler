# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round02
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮逐提交核对了指定 40 个提交的引入意图与修复链，并在 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b` 及当前未提交修复上检查最终净效果。round01 的 7 项修复中，静态 B 通信与组宽、M2 历史算子、实测成本分解、M2 落盘和影子块所有权修复仍有对应实现与定向证据，但问题 5 的并发核对在 predictor 搜索入口复发。

　　本轮确认 2 项高优先级问题：predictor 搜索可在 C3–C5 非法配置下先执行评估；静态 B 可越过 `num_parallel_slots` 声明的窗口上限。总体结论为**本轮评审不通过**：G3、G4、G5 尚未完成，需把执行前核对与静态 B 宽度约束收敛到统一边界，并补常驻负例后复审。

## 二、修改建议

### 问题1（高）: 预测搜索绕过核对，导致非法配置先执行
**问题说明**：需求 G4 与设计“sidecar”不变量要求 C1–C5 在实际运行入口统一执行，实施记录 R5 进一步明确 predictor、pipeline、autotune 和直调入口共用核对。当前 `_execute_simulation_backend` 已调用 `_resolve_execution_concurrency`，但 `_autotune_placement` 在 `evaluation_backend="predictor"` 时直接创建 `PredictorSimulationAdapter` 并交给搜索器，没有经过该共享入口；最终 validation 虽会核对，却发生在搜索评估之后，直接调用 `_autotune_placement` 还会返回非法配置下的最优结果。**本次实际验证**：在已加载并发块等效状态中设置请求槽/窗口上限均为 1，配置两个 inflight 请求和 `execution_microbatch_size=2`，预期 C3、C5 均在评估前失败；实际 `_autotune_placement` 正常返回，`_resolve_execution_concurrency` 调用 0 次，假 predictor 已接收两个请求并完成 1 次搜索评估。
**根本原因**：round01 问题 5 只把核对提升到 `_execute_simulation_backend`，而 autotune 搜索另有一条直接组合 predictor 适配器的路径，修复和新增测试都只覆盖独立 predictor 后端，没有按真实调用图覆盖“搜索评估”和“最终验证”两个执行阶段。同一根因影响该入口的 C3 并发、C4 序列包络和 C5 microbatch 全部核对；`_execute_pipeline(..., concurrency=...)` 还接受调用方自报的已核对三元组，若继续把它当公共参数，也会留下同类信任边界。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:3324-3399`（共享核对及独立后端入口）、`:6560-6721`（predictor 搜索直接适配器）、`:3477-3482`（最终 validation 晚于搜索）；`genesim/tests/sim/test_compiler_placement.py:4756-4781`（仅覆盖独立 predictor）。引入核对提交的后续修复未覆盖此路径，属 round01 问题 5 同类复发。
**修改思路**：把并发解析与 C3–C5 核对定义为 autotune 搜索和最终执行共用的执行前契约，在任何候选评估器创建或调用前完成；pipeline 与 predictor 搜索应通过同一预检入口，不能分别靠调用方自觉补调。同步收紧 `_execute_pipeline` 的 `concurrency` 参数边界，避免未经核对的原始三元组替代预检。新增 predictor 搜索的 C3/C4/C5 负例并断言假评估器调用次数为 0，同时保留独立 predictor、pipeline 搜索和最终 validation 的覆盖，防止只把旁路移到下一入口。

### 问题2（高）: 静态B越过窗口上限，导致并发契约失真
**问题说明**：设计“静态 B”不变量要求真实行与影子行共享 KV 但不突破各自窗口，`CompiledModel.num_parallel_slots` 定义同一步并发请求窗口数，当前执行器注释也明确“一次合并执行的窗口占用是 B”。实际 `compile_llama2` 只检查 `batch_size <= act_pool_slots`，不检查 `batch_size <= num_parallel_slots`；`_exec_group_batched` 又无条件补到 B 行并写第 `0..B-1` 份块表，静态 B 分支不再做 `max_windows` 检查。**本次实际验证**：`B=2、act_pool_slots=2、num_parallel_slots=1` 的 tiny Llama 编译成功，单个真实请求经影子补齐执行成功，实际块表窗口写入序列为 `[0, 1]`，生成 token 为 `[46]`；这证明执行宽度为 2，而声明硬上限为 1。该证据只指窗口契约与跨仓一致性被破坏，不据此宣称本探针 token 错误。
**根本原因**：静态 B、激活池深和执行波宽是三个互相约束的量，但实现把校验拆在编译早期与 wave 入口两处，round01 问题 2 的组宽修复只解决“组不得超过 B”，没有反向保证“B 不得超过最终执行窗口”。同一缺口影响 dense 与 exact、真实行与影子行、默认及外部 waves；自动池深收缩发生在现有 B 校验之后，最终 `window_pool/parallel_slots` 变小后也未再复查（该分支仅核对实现，未作为实测故障），说明缺少的是容量规划完成后的统一不变量，而非单个 if。
**涉及文件**：`runtime/compile.py:509-528`（仅查初始池深）、`:547-558`（自动收缩后未重查）；`runtime/executor.py:319-366`（影子补齐及逐行块表写入）、`:448-484`（静态 B 不执行 `max_windows` 防线）；`memory/kv_layout.py:112-124`（只按物理块表份数检查，不知声明波宽）；`tests/test_compile_batch_size.py:97-100`（只有池深负例）。
**修改思路**：在容量规划完成后建立统一的静态 B 几何校验，要求 B 不超过最终激活窗口池、块表窗口数及 `num_parallel_slots`；显式配置矛盾应在编译期指名失败，不能靠运行期截断或静默改变字面 B，自动收缩后必须再次验证。执行组的统一入口也应断言同一契约，覆盖手搓蓝图和外部 waves，而不是只恢复某一个 wave 检查。补 dense/exact 的 `B>num_parallel_slots`、自动收缩后 `B>最终池深`、外部超宽 wave 与影子行负例；合法配置继续与 B=1 参考逐 token 对拍，并断言所有窗口下标均在声明上限内。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的 `git log/show/diff/status`、round01 修复链和当前净效果；对两项新发现执行最小控制流/真实编译执行探针 | 未执行 7B、CEVA/GC、真硬件；结论限定于当前可复现路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 路由表 k_e/行号/权重、零命中、PP/EP 宿主、compact/WAR、no_grad 和 tiled 拒绝已复核；**复用已有验证**中 exact 16 项、PP/EP 相关组合 37 项、GeneSim MoE 成本 22 项及静态 B exact HF 对拍均通过 | 结论限合法蓝图、CPU 假后端和 tiny 用例；非法静态 B 宽度须由问题 2 在边界拒绝，真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**中组执行、静态 B HF、抢占、M2 时间线/依赖/transfer/成本/summary 用例通过；本轮影子所有权与 M2 资格修复仍在位 | 问题 2 破坏静态 B 窗口与资源契约；合法路径的 token 证据不能替代该缺口 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | sidecar v4 七字段由 `CompiledModel/kv_specs` 派生，v3 边界和 C1/C2 加载链已核对；**复用已有验证**中 config 40 项、placement 162 项通过 | 问题 1 使 predictor 搜索绕过 C3–C5；问题 2 使编译器执行宽度与 sidecar/C5 的硬上限不一致 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01 其余 6 项修复有实现与复用定向证据；本轮未提交、未改代码，两项问题均有最小复现和根因修复范围 | round01 问题 5 复发，问题 2 尚无常驻负例；本轮仅评审，不能记为修复完成 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。exact 数值与 M2 成本主链的既有修复可保留，但跨入口并发核对和静态 B 几何契约尚未闭合；应先完成问题 1、2 的根因修复及定向负例，再复用本报告基线做受影响范围复审。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码和历史 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及未提交修复；确认 round01 问题 5 的同类遗漏与静态 B 最终净效果，未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01 未提交修复；探针前后 `git status` 一致 |
| predictor autotune 控制流探针：并发槽/窗口=1、两请求、microbatch=2、假评估器 | 本次实际验证 | `_autotune_placement` 正常返回；共享 resolver 调用 0 次；假 predictor 收到两个请求并完成 1 次评估，而 C3/C5 应在评估前拒绝 | 本轮内联探针；GeneSim `3e1259a` + 当前未提交修复；项目 `.venv`，Python 3.12.3；无真实 predictor 检查点，结论针对核对旁路而非模型精度 |
| 静态 B=2、并行窗口=1、激活池=2 的编译与单请求影子补齐执行 | 本次实际验证 | 编译与执行均成功；块表窗口写入 `[0,1]`，实际越过声明上限 1；生成 `[46]`，不把该值解释为错误 token | 本轮内联 tiny Llama 探针；编译器 `497d1e6` + 当前未提交修复；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False；算子缓存使用已清理的临时目录 |
| 自动池深收缩探索：2 MiB、1 MiB、512 KiB 三档小容量编译 | 本次实际验证 | 三档最终池深均为 8，未触发收缩；不据此宣称自动收缩路径已实测复现 | 与上一项同基线和环境；问题 2 中自动收缩分支仅为代码时序核对，修复后仍需专门构造收缩负例 |
| 编译器 round01 修复定向测试与主链回归 | 复用已有验证 | exact 16 项、PP/EP 相关组合 37 项、preemption 8 项通过；主链 `test_group_execution/test_compile_batch_size/test_sidecar_concurrency/test_ir_cost` 18 项通过，135.27s | `implement-multi-batch-exact-20261126.md` 第 4.2、7.3 节；基线 `497d1e6` + round01 未提交修复，本轮核对相关代码未再变化；上述 PyTorch CPU 环境 |
| GeneSim round01 修复定向测试与主链回归 | 复用已有验证 | `pipeline_execution` 57、`config_loader` 40、`compiler_placement` 162 通过；另有 MoE 成本 22、cost sidecar 16、main 18 通过 | `implement-multi-batch-exact-20261126.md` 第 4.2、7.3 节；基线 `3e1259a` + round01 未提交修复，本轮核对相关代码未再变化；项目 `uv/run.sh` 环境，当前 `.venv` 为 Python 3.12.3 |
| 初始终点基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 仅作为 round01 起点证据，不替代上述修复后验证，也不用于掩盖本轮两项新探针 | 需求/设计指定复用记录与 `test-results/pytest-latest.md`；提交基线 `497d1e6/3e1259a`、当时无 round01 代码修复；因后续代码已变，本轮回填结论采用上两行修复后证据 |
| exact PP/EP 全组、调度 E2E、全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset` | 仅核对实现但未执行 | 本轮未执行，不写成验证通过；predictor 两个存量失败未归因于本范围提交 | 遵守最小验证边界；相关结论只限静态核对、复用证据与本轮定向探针 |

　　本轮没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。未覆盖的真硬件、7B、全量回归及自动池深实测收缩限制了结论外推；两项立项均不依赖这些未执行范围成立。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

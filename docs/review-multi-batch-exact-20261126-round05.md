# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round05
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前四轮未提交修复，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。exact 行路由与 PP/EP、窗口/KV、影子恢复、C1–C5 共享入口和 M2 依赖推进等既有修复仍在，但不足组包络计费、静态 B 单请求入口及非法并发参数仍有缺口。

　　共确认 3 项问题：2 项高、1 项中。round04 问题 2 只闭合了 `m>B` 的拒绝，未落实设计已经定案的 `m<B` 包络成本；`run_decode_loop` 又绕过静态 B 编排而失败。总体结论为**本轮评审不通过**，G2–G5 均为部分完成，需按统一执行包络与入口契约修复并补定向回归后复审。

## 二、修改建议

### 问题1（高）: 不足组漏计影子行，导致包络成本偏低
**问题说明**：设计文档第二节明确要求：静态 `B>1` 时，不足 `B` 人的组也按 `B` 包络计线性成本，包含编译器实际执行的影子行，固定项只计一次。当前 `_get_merged_operator_with_runtime` 只求和真实成员的 `Tq`，`dispatch_ops` 又仅对 `len(members)>1` 调用它，单行尾组直接取真实请求算子；不足组因此没有影子行成本。**本次实际验证**：纯绑定探针在 `B=2`、实际 1 行时得到 `flops/data_bytes=110/72`，按 B=2 包络应为 `120/80`；进一步以 `B=4`、3 个 decode 请求、`execution_microbatch_size=4` 跑真实 pipeline，两个 GEMM 合并事件均为 3 行，时延 1.3、`memory_bytes=88`，而 4 行包络应为 `flops=140`、时延 1.4、`data_bytes=96`。现有 `test_merge_width_capped_by_declared_batch_size` 仍明确断言单行尾组为 72，说明测试也把旧口径当成了正确行为。
**根本原因**：round04 的修复只把 `CompiledModel.batch_size` 加入 sidecar 并用它限制最大组宽，没有把同一个 B 传入运行期成本绑定；实现、测试和实施记录仍沿用旧 M2“按真实人数、不补影子”的口径。实施文档 Q3 将该事项继续列为待确认，但当前设计第二节已经写明用户定案，导致 round04 问题 2 在不足组路径未闭合。该根因同时影响多成员不足组、单成员尾组以及 M2 开启后仍需逐行执行的算子：真实 `members` 应决定依赖与 transfer，物理执行行数却应决定服务成本，当前把两者混为一个 `len(members)`。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:470-496`（只按真实成员求和）、`:8770-8826`（单行绕开合并绑定并按实际人数对账）、`:10330-10333`（回显真实合并计数）；`genesim/tests/sim/test_pipeline_execution.py:3319-3346`（不足组旧口径断言）；`docs/design-multi-batch-exact-20261126.md:22`（已定案口径）；`docs/implement-multi-batch-exact-20261126.md:155,164`（仍列待确认）；编译器实际补齐位置为 `flagos-pim-compiler/runtime/executor.py:340-398`。
**修改思路**：以 sidecar 的编译 `batch_size` 为唯一包络真源，在统一派发层分离“真实成员列表”和“物理执行行数/行项”，不要只修改当前 3 请求探针。允许 M2 的 dense 路径中，合并算子按 B 行求线性项、固定项一次；单行尾组也必须经过同一包络绑定，逐行执行的算子则按其实际执行方式计入影子服务，但影子不得进入 `members`，不得推进依赖、transfer 或请求完成计数。对账应比较“B 行包络成本”与“真实成员成本加影子成本”，并保持 timeline、summary 和资源占用口径一致。回归需覆盖 `B=2/m=2` 单行尾组、`B=4` 全是不足组、满组、单行与多行逐行算子，以及 exact MoE 继续显式排除的反向用例，防止把包络规则误套到 exact 路径。

### 问题2（高）: 单请求入口绕过批处理，导致静态B执行失败
**问题说明**：`design-multi-batch-fix-20261125.md` 第 4.3 节要求 `run_one_step` 和 decode 循环按 wave 调用组执行路径；静态 B 蓝图只有 `[B,*]` 计划，单真实请求也必须补影子行。当前 `run_decode_loop` 仍无条件调用单请求 `step_request`，后者把 `[1,T]` 输入和窗口 0 块表直接送入静态 B 计划。**本次实际验证**：同一 tiny Llama、`B=2` 编译产物和 NumPy 镜像后端下，`run_one_step` 对单真实请求正常生成 `[104]`；`run_decode_loop` 在首个 prefill 即抛出 `ValueError: scatter/broadcast 的 host_buf 元素数 4 != 条目 numel 32`。这证明蓝图本身可执行，失败来自公共入口绕过批量编排。
**根本原因**：静态 B 支持只接入 `run_one_step→step_wave_batched`，没有收敛所有公开执行入口；`run_decode_loop` 继续保留一条无 B 检查、无影子补齐的旧调用链。该入口被 exact、PP/EP 和架构测试以及调用方直接复用，dense 与 exact 的 B>1 产物都会经过相同的通信 scatter，因此不是某个 dense 探针的特例。仅在 `step_request` 增加报错只能把静默错形变成明确拒绝，仍不能满足 decode 循环应支持静态 B 的设计要求。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:174-222`（单请求绑定）、`:563-584`（`run_decode_loop` 直接调用旧入口）、`:273-399`（已有影子补齐与批量执行实现）；`docs/design-multi-batch-fix-20261125.md:131-150`（decode 循环和组执行要求）。
**修改思路**：把“按编译 B 选择单请求或补齐批量执行”的分流收敛到公共执行契约：`run_decode_loop` 在 B>1 时通过 `run_one_step`/`step_wave_batched` 驱动唯一真实行，B=1 保持原路径；底层 `step_request`/直接计划绑定入口应声明并校验其仅适用于 B=1，避免其他调用方再次绕过。不要把当前异常改成静默返回，也不要复制第二份影子行逻辑。常驻测试应在同一 B>1 产物上覆盖 `run_decode_loop` 的 prefill 与后续 decode，并与 `run_one_step` 和 B=1 参考逐 token 对拍，同时覆盖 dense 与 exact。

### 问题3（中）: 零并行槽被当作缺省，导致并发声明失真
**问题说明**：需求 G4 要求非法或错配组合在边界报错，`num_parallel_slots` 是执行窗口正整数上限，只有 `None` 表示缺省。当前 `compile_llama2` 使用 `num_parallel_slots or 4`，把显式 0 当作未配置。**本次实际验证**：tiny Llama 以 `num_parallel_slots=0、batch_size=1` 编译成功，返回的 `CompiledModel.num_parallel_slots` 为 4 而非拒绝；`concurrency_payload` 又直接复制该字段，因此 v4 sidecar 会把被改写的值当成编译真源。vLLM worker 也将该值交给同一编译入口，并在加载后回写编译结果，无法纠正这个问题。
**根本原因**：可选参数的真值判断混淆了“未提供”和“非法零值”，且编译入口缺少统一的正整数校验。该根因覆盖直接 API、`export_pp_placement.py --num-parallel-slots 0` 和 `PIM_PARALLEL_SLOTS=0` 的 worker 路径；worker 初始化后端时还使用另一次 `or` 默认值，使零值在编译前也可能改变线程池配置。负值虽会被后续 B 校验间接触发，但不能替代对 0 和其他非正整数在参数边界的明确拒绝。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:509-519`（`or 4` 默认值）；`flagos-pim-compiler/backend/vllm_worker.py:169-177,254-259,276-294`（环境解析、后端默认值和编译结果回写）；`flagos-pim-compiler/genesim_bridge/placement_export.py:868-879`（直接导出该字段）；`flagos-pim-compiler/scripts/export_pp_placement.py:108-116,150-157`（CLI 透传入口）。
**修改思路**：在编译与 worker 配置解析边界统一执行“`None` 才取默认值，显式值必须为正整数”的校验，所有 `or` 默认改为显式 `is None` 分支；CLI 与环境变量继续保持单一透传，不在下游再猜默认值。增加直接编译、CLI 和 worker 的 0/负值负例，以及 `None` 和合法正整数的对照，确保 sidecar 只导出实际接受且与请求一致的值。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、引入/修复补丁、净 diff、工作区状态和当前源码；对三项发现分别执行纯函数、真实 pipeline 与 tiny 编译/执行探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 单点偏移仍在；**复用已有验证**中 exact、静态 B HF、PP/EP 和 MoE 成本用例通过 | 问题 2 的公共入口同样服务 exact，B>1 单真实请求会在该入口失败；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**中组执行、KV 多 wave、影子数据恢复、M2 依赖/transfer/summary 用例通过；本轮核对每成员依赖与 transfer 仍逐一推进 | 问题 1 使不足组 flops/data_bytes、时延和资源成本偏离已定案包络；问题 2 阻断静态 B 单请求循环 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 原七字段及新增 `batch_size` 均由 `CompiledModel`/KV specs 派生，v3 边界和 C3/C4/C5 共享入口已核对；**复用已有验证**中 placement/config 与编译器 sidecar 用例通过 | 问题 3 让显式 0 被改写成 4，说明“来自 CompiledModel”仍不等于“与调用方合法配置一致”；问题 1 留下静态 B 与仿真成本错配 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前四轮其余修复未见同类复发；本轮未提交、未改代码，三项问题均有当前实现证据、最小复现、反向复核和根因修复范围 | round04 问题 2 的不足组部分未闭合，问题 2/3 尚无常驻回归；本轮仅评审，不能记为修复完成 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先统一静态 B 的真实成员与物理包络成本口径，再收敛公开执行入口和并发参数校验；只重跑这些改动对应的定向测试，不以既有全绿记录替代本轮负例。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与历史 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及未提交修复；确认编译器工作区 18 个跟踪文件 `+718/-59`、GeneSim 10 个跟踪文件 `+1168/-122`，与 round04 实施台账量级一致；未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前四轮未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前四轮未提交修复 |
| M2 纯绑定探针：`B=2` 下 1 行与 2 行包络对照 | 本次实际验证 | 1 行实际为 `110/72`，2 行包络为 `120/80`；共享 resolver 对 3 请求、m=2、B=2 返回 `(3,3,2)`，证明不是 C5 拦截造成的缺数 | 本轮内联探针；GeneSim `3e1259a` + 当前未提交修复；复用编译器 PyTorch 环境运行 GeneSim 源码，Python 3.10.20、torch 2.9.1+cpu、CUDA=False |
| M2 真实 pipeline：`B=4`、3 个 decode 请求、m=4，读取 GEMM 时间线 | 本次实际验证 | 两个事件的 `microbatch_size=3`、时延 1.3、`memory_bytes=88`；按 B=4 包络应为时延 1.4、flops=140、data_bytes=96；对应问题 1，不是现有 2 人满组/单行尾组用例的重复 | 本轮使用测试的 `RuntimeCostVPU` 与新场景内联驱动真实 `_execute_pipeline`；同基线和环境；未跑全仿真或全量测试 |
| 静态 B=2 单真实请求：`run_one_step` 与 `run_decode_loop` 对照 | 本次实际验证 | `run_one_step` 生成 `[104]`；`run_decode_loop` 抛 `host_buf 元素数 4 != 条目 numel 32`，对应问题 2 | 本轮 tiny 1 层 Llama、prompt 4、prefill 包络 16、4 DPU；编译器 `497d1e6` + 当前未提交修复；NumPy 镜像回退，仅屏蔽文件产出的算子编译与容量探测，未修改被测入口逻辑 |
| `num_parallel_slots=0` tiny 编译 | 本次实际验证 | 编译成功且 `CompiledModel.num_parallel_slots=4`，未在边界拒绝，对应问题 3 | 本轮 tiny 1 层 Llama 真实 `compile_llama2`；同编译器基线与 Python/PyTorch CPU 环境；仅屏蔽算子容量探测 |
| 探针环境准备与失败尝试 | 本次实际验证 | 系统 Python 缺 torch、首次 GeneSim 探针缺 ModelIR 参数、首次 NumPy 对照被不当禁用工具链阻断；这些失败均不用于证明代码缺陷，最终证据只取上述修正后探针 | 本轮实际尝试记录；未将环境或探针构造错误归为仓库回归 |
| 前序修复、死代码与相反假设复核 | 本次实际验证 | exact 排除、未来就绪任务、真实 IR 具体形状候选、开关残留、窗口/KV、compact/WAR、PP/EP、`no_grad`、单段 cat、影子恢复和 C1–C5 入口均核对；具体形状误并与未来任务提前合并未立项 | 当前两仓源码、真实 `llama2_7b(.pimir).ir/qwen3_moe_pimir.ir` 结构扫描、`git show` 与前四轮报告；仅作静态和最小结构验证，不宣称相关全组测试通过 |
| 编译器 round04 主链及受影响定向测试 | 复用已有验证 | 主链 23 通过、失败 0（176.18s）；实施记录另含 exact 23、PP/EP 相关 37、preemption 13、sidecar/CLI/placement 80 等定向结果，本轮未重复执行 | `test-results/pytest-latest.md`（16:00:45–16:03:41）与 `implement-multi-batch-exact-20261126.md` 4.2、7.3、8；基线 `497d1e6` + round04 未提交修复，当前 diff 与台账一致；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False |
| GeneSim round04 主链及受影响定向测试 | 复用已有验证 | `compiler_placement=177`、`pipeline_execution=62`、`config_loader=40`，另含 MoE 成本 27、capacity 17 等均通过；本轮未重复执行 | `implement-multi-batch-exact-20261126.md` 4.2、7.3、8；基线 `3e1259a` + round04 未提交修复，当前 diff 与台账一致；记录环境为项目 `uv/run.sh`，历史报告核对 Python 3.12.3、PyYAML 6.0.3 |
| 初始指定基线的编译器 16 项与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过（118.44s），GeneSim 合计 252 通过；仅作为四轮修复前起点，不替代上述 round04 结果，也不覆盖本轮三项发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；因代码随后变化，本轮完成度采用修复后证据 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后增加并执行定向回归 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。三项立项均有当前实现证据和本轮最小复现，不依赖未运行的长任务成立；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

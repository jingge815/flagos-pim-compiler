# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round04
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前三轮未提交修复，编译器 HEAD 为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`，GeneSim HEAD 为 `3e1259a3c550bf664c6303f8b79249369907853b`。exact 数值主链、静态 B 通信与组宽、C3–C5 共享入口及 M2 成本资格等既有修复仍在，但影子恢复、静态 B 跨仓能力和 exact 运行期派生字段仍有缺口。

　　共确认 5 项问题：1 项严重、1 项高、2 项中、1 项低。retain 恢复会在没有复制 KV 数据的情况下释放影子快照；v4 sidecar 无法区分静态 `B=1` 与 `B=2`，使 C5 可放行编译产物不支持的合并执行。总体结论为**本轮评审不通过**，G2–G5 均为部分完成，需完成根因级修复和针对性回归后复审。

## 二、修改建议

### 问题1（严重）: 影子恢复未拷数据，导致KV内容失真
**问题说明**：需求 G3 与设计调度不变量要求抢占/影子恢复不改变逐请求 token，恢复后的 KV 必须来自挂起时的快照。当前 `_drain_shadow` 把 `len(slot.blocks.slots)` 当成已经排空的快照前缀：新块表完整时不进入任何拷贝；新块表不完整时，源切片与不存在的目的切片配对，随后又把 `granted` 直接提升到 `target` 并释放快照。**本次实际验证**：`valid_len=12`、每块 4 token、影子块 `[30,31,32]` 时，完整新块表 `[20,21,22]` 得到 `copies=[]、done=True、shadow_free=[30,31,32]`；部分新块表 `[20]` 得到 `copies=[([31,32],[])]、done=True、shadow_free=[30,31,32]`。真实 `_copy_kv_blocks` 使用 `zip(src_ids,dst_ids)`，第二种空调用同样不会复制任何字节，因此两条路径都在零数据落位的情况下丢弃唯一快照。
**根本原因**：恢复进度同时缺少“已排空块数”状态和正确的源/目的区间计算，`granted` 实际表示本请求当前持有多少目的块，却被误用为已经复制多少影子块；复制后的进度又没有按实际目的块数更新。该根因同时影响 `_restore_from_shadow` 的首次恢复、`_sync_cached` 的后续逐块补齐、完整/部分块表以及未排空再抢占后的尾部复用。round01 问题 7 只修复了 `_retain_victim` 的快照所有权，新增测试也只断言块号不泄漏，没有断言 KV 字节落位，故同一恢复链的数据正确性仍未闭合。
**涉及文件**：`backend/vllm_worker.py:632-668`（首次恢复与 `_drain_shadow`）、`backend/vllm_worker.py:670-678`（`zip` 静默截断空目的切片）；`tests/test_preemption.py:196-268`（端到端用例未直接核对拷贝区间）、`tests/test_preemption.py:271-320`（新增用例仅核对块号所有权）。引入提交为 `4af00da`，本轮属于 round01 问题 7 同类修复范围未覆盖完整。
**修改思路**：把影子快照的“已恢复前缀”设为显式状态，统一计算 `shadow.blocks[drained:available]` 与真实存在的 `slot.blocks.slots[drained:available]`，每次只按成功配对并复制的目的块数推进；首次整段替换必须从影子第 0 块开始，后续追加从游标继续，全部落位后才能回池。重复抢占的原子所有权转移也要同步维护该游标和未排空尾部，不能只修某一个切片。常驻测试应给每个影子块写入不同哨兵字节，覆盖完整、部分、跨步补齐和再次抢占，并用不同 prompt 验证恢复 token 与无抢占参考一致，避免相同请求内容或块号碰巧复用造成假阳性。

### 问题2（高）: C5丢失静态B真源，导致非法合并放行
**问题说明**：需求 G4 要求编译器、sidecar 与 GeneSim 的并发配置同源，设计 M2 又要求合并成本对应编译器静态 B 成本刀。当前 v4 七字段只描述请求槽、窗口和 KV 容量，没有 `CompiledModel.batch_size` 或等价的可合并执行能力；C5 仅检查 `microbatch_size <= min(num_request_slots,act_pool_slots,num_parallel_slots)`。**本次实际验证**：两个仅 `batch_size` 分别为 1、2 的 CompiledModel 经 `concurrency_payload` 得到完全相同的七字段；把该块交给 GeneSim，两请求、`max_inflight=2`、`execution_microbatch_size=2` 的共享 resolver 实际返回 `(2,2,2)`。但编译器 `run_one_step` 在 `batch_size==1` 时只走逐请求执行，物理上不存在 M2 所模拟的一次合并前向。
**根本原因**：v4 设计把“容量允许多宽”误当成“这份编译产物实际能做多宽的张量合并”，静态 B 能力没有跨仓真源。主链进一步放大了问题：`export_pp_placement.py` 没有传 `batch_size`，`run_full_pipeline.py --max-requests` 也只映射为 `num_request_slots`，所以主产物默认仍是 B=1，却可让 GeneSim M2 合并并节省 `(B-1)×固定项`。pipeline 最终执行、pipeline/predictor 搜索的共享核对都无法弥补声明缺项；exact MoE 因显式禁用 M2 不受这一成本合并影响，但 dense M2 主链可达。
**涉及文件**：`genesim_bridge/placement_export.py:855-876`（七字段无静态 B）、`scripts/export_pp_placement.py:143-149,216-219`（未传 `batch_size`）、`scripts/run_full_pipeline.py:1661-1665,1690-1693,2951-2955`（`--max-requests` 只传请求槽）、`runtime/executor.py:486-499`（B=1 不合并）；`genesim/src/scheduler/gene_sim_scheduler.py:6149-6191,6214-6242`（加载与 C5 无 B 可查）、`:7111-7118`（非 exact 开启合并）。
**修改思路**：先回到设计明确“仿真 microbatch 与编译静态 B”的可兼容关系，包括允许宽度、影子行以及不足 B 时的包络计费口径；再以版本化 sidecar 契约从 `CompiledModel` 派生该能力，不能新增调用方自报参数。C5 必须同时核对容量和实际合并能力，主导出链要生成与所声明 M2 语义一致的编译产物；对没有该能力声明的旧 v4 产物应明确限制或登记兼容边界。回归至少覆盖 B=1/m=2 在评估前拒绝、匹配 B 的满组成本刀、不足 B 的分组计费，以及 pipeline/autotune 共用同一规则，不能只在校验函数里另猜一个上限。

### 问题3（中）: 静态B预检晚于分配，导致越界残留KV块
**问题说明**：静态 B 应与 `prefill_chunk` 一样，在任何 KV 分配或命令提交之前拒绝超过 `compiled.prefill_seq_len` 的 prompt。当前 `_exec_group_batched` 先对所有真实行和影子行执行 `blocks.ensure`，再创建 `[B,envelope]` 输入并复制 `length` 个 token，没有调用既有 `check_prefill_length`。**本次实际验证**：包络和 `max_seq` 均为 4、prompt 长 5 时，静态 B 路径先分配块 `[0,1]`，随后以张量扩维 `RuntimeError` 失败；同样输入的单请求 `prefill_chunk` 在分配前抛出明确的包络 `ValueError`，块表保持 `[]`。
**根本原因**：静态 B 新增了一套前向编排，却没有复用单请求的执行前校验，错误最终依赖下游张量形状或块表写入偶然暴露。所有经 `step_wave_batched` 的 dense/exact、默认/外部 waves 和真实/影子行都共用该顺序；合法 `length<=envelope` 路径不受影响，现有 HF 合法对拍不能覆盖这个负例。
**涉及文件**：`runtime/executor.py:323-341`（KV 分配先于校验）、`runtime/executor.py:358-370`（越界后才在输入复制失败）；对照 `runtime/executor.py:243-245,265-270`（单请求先查包络）。
**修改思路**：把逐请求执行包络与最大序列预检提取为静态 B 和单请求共用的前置契约，在构造影子行、`ensure`、写块表和提交计划之前一次性检查组内全部真实请求；不能只在张量复制处增加异常处理。回归应断言越界时错误指名包络、KV 空闲块数和请求状态完全不变、计划提交次数为 0，并保留合法短于/等于包络的 token 对拍。

### 问题4（中）: exact强度沿用旧值，导致设备选择失真
**问题说明**：`Operator.arith_intensity` 必须由本次最终执行的 `flops/data_bytes` 派生。`3e1259a` 抽取 `_bind_operator_runtime` 时把算术强度计算移到 `_apply_exact_dispatch_billing` 之前，后者随后修改 `flops` 和 `data_bytes`，却没有重算该派生字段。**本次实际验证**：`E=4/top_k=1/Tq=16`、固定字节 8000 的合法专家 GEMM 上，最终成本对应强度为 `0.4807796765`，算子保存的却是折算前 `1.6666666667`；默认阈值 1.0 下，保存值选择 GPU，而最终成本应选择 PIM。
**根本原因**：M2 重构把“形状/标量成本绑定”和“exact 二次折算”拆成两个阶段，但派生元数据仍留在第一阶段，缺少所有成本变更完成后的统一收尾。该根因影响带固定项和命中并集变化的 exact 专家算子，进而影响 `_partition_compute_graph_with_runtime` 的 PIM 阈值选择与 GPU 瓶颈日志；非 exact 和共享算子不经过这次二次折算。现有测试只核对最终 flops/data_bytes，没有核对强度。此处不据此宣称 GPU roofline 总时延错误，因为 `GPUModel.profile` 的时延仍直接使用最终 flops/data_bytes。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:389-435`（过早计算强度）、`:437-459`（返回前才做 exact 折算）、`:540-574`（修改最终成本）、`:619-625`（阈值消费该旧值）。回归由 `3e1259a` 的绑定重构引入。
**修改思路**：建立一个所有运行期算子共用的最终化步骤，在 exact、实测 MRAM 和合并成本全部写定后统一重算算术强度，单请求与 M2 不得各自维护不同顺序。测试除断言 `arith_intensity == flops/data_bytes` 外，还应保留本探针的阈值翻转例，并覆盖零字节、非 exact 和共享归约，避免把合法路径一并改写。

### 问题5（低）: 全命中漏记专家行数，导致运行字段失真
**问题说明**：`ModelIR` 明确允许 `moe_top_k == moe_num_experts`，此时每个专家在每行都命中，GeneSim 的 `moe_exec_rows` 应与编译器 `hal.moe_rows` 一样等于 `Tq`。当前 `_apply_exact_dispatch_billing` 只要 `row_share==1.0` 就提前返回，连行数字段也不写。**本次实际验证**：`E=top_k=4、Tq=6` 的专家算子得到 `moe_exec_rows=0.0`，而预期为 6；本例 `flops=60、data_bytes=20` 与全量成本一致，因此本问题只指运行期行数契约，不夸大为该例成本错误。
**根本原因**：代码用行占比是否为 1 代替成本角色判断，把“全命中的专家工作”和“本就不受门控的共享/非专家工作”合并成同一提前返回分支。该根因影响所有 `top_k=E` 的 `expert_work/expert_comm` prefill/decode；共享归约保持 `moe_exec_rows=0` 才是合法行为，不能为了修本例给所有算子填行数。
**涉及文件**：`genesim/src/ir/model_ir.py:508-519`（允许全专家命中）、`genesim/src/scheduler/gene_sim_scheduler.py:525-554`（比例与角色混用提前返回）、`:571-574`（行数只在非提前返回时写入）。
**修改思路**：先按 `moe_cost_role` 区分共享与专家，再对专家无条件写 `k_e=Tq×row_share` 和行占比，成本刀在比例为 1、命中并集为 1 时自然退化为恒等；共享/非专家单独返回。补 `top_k=E` 的 prefill/decode 行数测试，同时保留 `top_k<E` 和共享归约对照。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、引入/修复补丁、净 diff 与当前源码；对本轮发现执行 6 组内联最小探针 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝及 `moe_segment_bytes` 单点偏移仍在；**复用已有验证**中 exact、静态 B HF、PP/EP 和 MoE 成本用例通过 | 问题 4 使 exact 派生强度与最终成本不符，问题 5 使全命中行数契约失真；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**中组执行、KV 多 wave、M2 依赖/transfer/成本/timeline/summary 用例通过；本轮核对 M2 每成员完成传播仍在 | 问题 1 破坏 retain 的数据恢复，问题 2 使 M2 与编译 B 错配，问题 3 留下静态 B 越界副作用 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 七字段均从 CompiledModel/KV specs 提取，v3 边界和 C3/C4/C5 共享入口已核对；**复用已有验证**中 placement/config 与编译器 sidecar 用例通过 | 问题 2 证明七字段缺少实际静态 B 能力，现有 C5 无法识别主链 B=1/m=2 错配 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前三轮其余修复未见同类复发；本轮未提交、未改代码，5 项问题均给出最小复现、同类入口和根因修复范围 | round01 问题 7 的恢复数据面未闭合；本轮 5 项尚无修复实现与常驻回归，评审角色不修改代码 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先修复影子 KV 数据恢复，再补齐静态 B 与 M2 的版本化跨仓契约，随后收敛静态 B 预检和 exact 派生字段；只重跑这些改动对应的定向测试，不以既有全绿记录替代本轮负例。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码和历史 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及未提交修复；编译器工作区 14 个跟踪文件 `+405/-49`，GeneSim 10 个跟踪文件 `+926/-112`；未把历史过程文档旧表述单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前前三轮修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前前三轮修复 |
| `_drain_shadow` 完整与部分新块表探针 | 本次实际验证 | 完整表零拷贝即释放全部影子块；部分表用空目的切片且仍释放全部影子块，对应问题 1 | 本轮内联伪 worker 调用真实方法；编译器上述基线；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False；未跑长 E2E |
| 静态 B 与单请求的超包络 prefill 对照 | 本次实际验证 | 静态 B 失败后已分配 `[0,1]` 并抛张量 `RuntimeError`；单请求分配前抛包络 `ValueError`、块表为空，对应问题 3 | 本轮内联真实 `_exec_group_batched/prefill_chunk` 探针，仅替换计划提交与块表写入以观察前置副作用；同编译器环境 |
| `concurrency_payload` 的 B=1/B=2 对照及 GeneSim 共享 resolver | 本次实际验证 | 两份七字段完全相同且无 `batch_size`；GeneSim 对两请求、m=2 返回 `(2,2,2)`，对应问题 2 | 本轮两个独立内联纯函数探针；两仓上述基线；未启动 7B 或全仿真 |
| exact 最终成本与算术强度阈值探针 | 本次实际验证 | 保存强度 1.6666666667，最终成本强度 0.4807796765；阈值 1.0 下设备选择相反，对应问题 4 | 本轮内联 `_get_operator_with_runtime` 探针；GeneSim 上述基线；Python 3.12.3、PyYAML 6.0.3 |
| `top_k=E` 全专家命中探针 | 本次实际验证 | `Tq=6` 时 `moe_exec_rows=0.0` 而应为 6；成本值保持全量，对应问题 5 的限定结论 | 与上一项同基线和环境；纯运行期绑定，未跑全仿真 |
| M2“未来就绪成员被提前合并”的相反假设 | 仅核对实现但未执行 | 未立项：`enqueue_ready_op` 只在依赖完成事件的当前时间入堆，事件时间不倒退，真实 pipeline 堆中不存在未来就绪成员；未把独立 helper 的人工未来堆误判为实际入口缺陷 | 当前 `gene_sim_scheduler.py:7803-7944,8732-8759` 控制流核对；未另造非真实入口探针 |
| 删除开关、死代码及前序 exact/窗口/调度修复扫描 | 本次实际验证 | 活代码与脚本中的已删环境开关和旧分派路径未见存活引用；窗口平移、compact/WAR、PP/EP、`no_grad`、单段 cat 与 M2 exact 排除仍在；仅作静态核对，不宣称相关测试通过 | 当前两仓源码、`git show` 引入/修复链及前三轮报告；历史测试夹具中的旧语义样例未单独立项 |
| 编译器 round02 修复后主链与扩展测试 | 复用已有验证 | 主链 21 通过（147.89s）；扩展组 77 通过、2 跳过（359.04s），含 exact 17 项；preemption 8 通过。它们不覆盖本轮新负例 | `implement-multi-batch-exact-20261126.md` 4.2、7.3、8；基线 `497d1e6` + round01/02 未提交修复，当前编译器代码与该状态一致；上述 Python/PyTorch CPU 环境 |
| GeneSim round03 修复后主链与专项测试 | 复用已有验证 | `compiler_placement` 173、`pipeline_execution` 61、`config_loader` 40 通过；另有定向 96+155、`test_pim_capacity` 17、并发契约 24 通过。它们不覆盖本轮新负例 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `3e1259a` + round01/02/03 未提交修复，当前 GeneSim 代码与该状态一致；上述 `.venv` 环境 |
| 初始指定基线的编译器 16 项与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过（118.44s），GeneSim 合计 252 通过；仅作三轮修复前起点，不替代上述修复后证据，也不覆盖本轮发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复；因代码随后变化，本轮目标结论采用修复后证据 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。五项立项均有当前实现证据和本轮最小复现，不依赖未运行的长任务成立；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

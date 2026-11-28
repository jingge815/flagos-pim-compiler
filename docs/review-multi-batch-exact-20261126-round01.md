# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round01
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮逐提交检查了 40 个提交的引入意图与后续修复链，并在当前 HEAD 核对最终净效果。编译器 HEAD 为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`，GeneSim HEAD 为 `3e1259a3c550bf664c6303f8b79249369907853b`；两仓均无未提交代码改动，编译器仅有原先已存在的未跟踪文档。

　　共确认 7 项问题：3 项严重、2 项高、2 项中。静态 B 的通信裁剪会使 exact 多请求结果与 Hugging Face 分叉，超宽静态 B 组会直接崩溃，GeneSim M2 对历史相关 PIM 算子不可执行；此外还存在实测流量成本失真、并发核对旁路、M2 计数未落盘及影子块泄漏。总体结论为**本轮评审不通过**，G2–G4 均为部分完成，需完成根因级修复与定向回归后复审。

## 二、修改建议

### 问题1（严重）: 静态B通信错裁行，导致批次尾行分叉
**问题说明**：需求 G2/G3 与设计“静态 B”不变量要求多请求和 exact dispatch 与适用的单请求/HF 参考逐 token 一致。当前 `_exec_group_batched` 把每行查询长度 `T` 写入 `num_tokens`，`_clamped_rows` 又把它直接作为扁平通信缓冲的总行数；静态 B 的扁平激活实际有 `B×T` 行，因此后部请求的沟通段被裁掉。**本次实际验证**：tiny Qwen3 MoE、`B=2`、两个长度 4 的请求，原路径生成 `[[28,115],[0,0]]`，HF 为 `[[28,115],[43,89]]`；同一编译产物仅在此满包络探针中禁用前缀裁剪后变为 `[[28,115],[43,89]]`，与 HF 完全相等，证明裁剪是本次分叉根因而非模型或采样差异。
**根本原因**：静态 B 改造沿用了单请求动态图的“查询 token 数等于物理行数”假设，没有区分逐行查询长度与扁平通信行数。前序 M1 验证只覆盖 dense Llama 的特定通信布局，未覆盖 MoE 的扁平 `[B×T,H]` 边。该根因影响 prefill/decode 中所有经 `_emit_redistribute` 和 `clamped_entry` 的 `all_reduce/all_gather/all_to_all/scatter`；dense 图只要出现同类扁平通信边也会受影响，并非只限 exact 或某个探针。
**涉及文件**：`runtime/executor.py:322-356`（静态 B 绑定 `num_tokens=length`）；`runtime/exec_plan_gen.py:684-697`（`_clamped_rows` 直接返回 `hal.bound_num_tokens`）；`comm/lowering.py:97-127`（按该行数截断通信段）。引入静态 B 的相关提交为 `812f926`。
**修改思路**：统一运行期形状契约，将“每行查询 token 数”和“通信物理行数”拆成两个独立绑定值；由静态 B 与实际 T 派生扁平边的 `B×T`，显式 `[B,T,...]` 边仍按既有轴规则处理，注意力与动态图形状绑定继续使用查询长度。不得只在 MoE 分支绕过裁剪，也不得全局乘 B 后误改 SDPA。回归矩阵应同时覆盖 exact/dense、扁平/显式批次轴、prefill/decode，并与 B=1 单请求参考逐 token 对拍。

### 问题2（严重）: 静态B组宽未收敛，导致超宽绑定崩溃
**问题说明**：设计要求静态 B 的每次前向严格匹配编译字面 B，不足时补影子行，超出时必须拆成多个合法组。当前默认波宽只受 `num_parallel_slots` 限制，`step_wave_batched` 按阶段和 prompt 长度分组后不再按 B 切分，`_exec_group_batched` 直接把整组写入 `[B,*]` 输入。**本次实际验证**：dense tiny Llama、`B=2`、`num_parallel_slots=4`、3 个等长 prefill 请求，首次 `run_one_step` 即抛出 `IndexError: index 2 is out of bounds for dimension 0 with size 2`。
**根本原因**：`run_one_step` 的波宽契约和 `step_wave_batched` 的组宽契约都漏掉了静态 B，现有测试仅覆盖 `B=4` 且活跃请求数不超过 4 的单例。默认 FCFS、外部 `waves`、混合 prefill/decode 以及不同 prompt 长度形成的任意分组都可能超宽；仅收紧某一个默认波宽入口不能覆盖外部 waves 和组内超宽。
**涉及文件**：`runtime/executor.py:293-299`（分组后未按 B 切分）、`runtime/executor.py:313-356`（整组绑定）、`runtime/executor.py:438-466`（波宽仅按窗口池限制）。相关引入提交为 `812f926`。
**修改思路**：在静态 B 的统一分组层按 B 对每个 `(phase, length)` 组连续切块，所有默认和外部 waves 都复用同一约束；默认选宽可同时以 B 为有效上限以避免无意义超宽，但不能替代组内防线。补 `B<活跃请求数`、外部超宽 waves、混合阶段和混合长度的常驻测试，并断言每个真实请求恰好推进一步、token 与 B=1 参考一致。

### 问题3（严重）: M2误并历史算子，导致PIM执行失败
**问题说明**：M2 设计要求合并事件保持各请求依赖、传输和成本语义，不能将不同请求的 KV 历史合成一个虚构形状。当前 `_form_microbatch` 对所有算子只检查 `op_id/phase/tq/request_index`，`_get_merged_operator_with_runtime` 从浮点零累加形状项并把 `Tp` 求和。**本次实际验证**：两个 decode 请求执行 `GEMV_SCORE` 时，`m=1` 的真实 PIM 循环参数为 `[3,2]`、总时延 5；`m=2` 在首次合并执行即抛 `ValueError: PIM operator 0 (GEMV_SCORE) requires a positive concrete KV length`，合并形状实际为浮点 `(2.0,128)/(98.0,128)`。即使只把浮点强制转为整数，求和后的单一 KV 长度也不等价于两个独立历史，不能作为完整修复。
**根本原因**：M2 把“成本项可求和”误等同于“任意算子的运行期形状和 PIM trace 也可合并”，缺少算子可合并资格约束与逐成员执行签名。`terms` 以 `0.0` 初始化又使所有符号形状变成浮点，触发 PIM 的正整数检查。现有 M2 测试只用 GEMM 与自定义 `RuntimeCostVPU`，绕过真实 `PIMVPU`；同类受影响入口包括 `GEMV_SCORE/GEMV_CONTEXT/SOFTMAX/PAGED_ATTN` 及带历史维的缓存键，非单个 GEMV 探针。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:96-124`（无算子资格过滤）、`:393-416`（浮点累加并聚合 `Tp`）、`:8624-8686`（合并后交单次 profile）；`genesim/src/vpu/vpu.py:456-531`（由聚合形状计算 trace 循环）、`:643-667`（KV 长度必须为正整数）。引入提交为 `3e1259a`。
**修改思路**：先定义并实现统一的 M2 可合并算子契约，只合并具有真实批量执行语义的算子；历史相关注意力/KV 算子不得进入当前合并路径，或改为逐成员保留形状和 trace 参数后聚合成一份 profile，并确保固定项仅一次。形状维度保持整数类型，缓存键包含完整逐成员签名。用真实 `PIMVPU` 假后端覆盖 GEMV、PAGED_ATTN、SOFTMAX 和不同 `Tp`，同时核对依赖、transfer、时间线与 summary，而不是只测 GEMM 成本函数。

### 问题4（高）: 实测流量未拆项，导致成本账失真
**问题说明**：exact 计费要求行项按 `k_e`、权重固定项按命中并集；M2 要求固定项一次、线性项按成员求和。当前 `mram_traffic_bytes>0` 时先把整个 `data_bytes` 覆写为一个未拆分标量，exact 再统一乘 `k_e/Tq`，M2 则把同一标量整体保留一次并跳过对账，两条路径都绕过固定/线性分解。**本次实际验证**：`E=4/top_k=2/T=4` 的 exact 专家算子，既有系数给出固定项 64、行项系数 8，正确结构为 `64×0.875+8×2=72`，实际返回 50；同算子的双成员 M2 按成本刀应为 80，实际返回 100。只要固定项非零，实测路径就不可能与两条不变式同时成立。
**根本原因**：侧车只提供一个总 MRAM 标量，加载与执行层没有保留其固定项和逐行项的组成，后续分别采用“全按行缩放”和“全当固定项”两种相反假设。实施记录虽注明 M2 实测路径跳过对账，但这并未满足需求与设计的主不变量。该根因同时影响 exact prefill、M2 合并 GEMM 及所有带实测 MRAM 的算子，单修某一个条件分支会留下另一路径继续失真。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:361-366`（总标量覆写）、`:470-499`（exact 全量乘行占比）、`:393-416`（M2 整体保留）、`:8642-8645`（实测路径跳过对账）。exact 相关引入提交为 `df3d7c9`，M2 为 `3e1259a`。
**修改思路**：在侧车与运行期算子契约中统一携带实测固定字节和逐行字节，必要时由多形状测量分解，exact 与 M2 共用同一成本刀和对账函数。无法分解的旧实测条目在进入 exact prefill 或 M2 合并前应明确拒绝或走已证明等价的单请求路径，不得静默给出成本；保留 v3 兼容时须显式标注其不可对账边界。补固定项非零的 prefill、decode、双成员与多成员测试。

### 问题5（高）: 并发核对存在旁路，导致非法配置放行
**问题说明**：设计要求 sidecar v4 缺块/缺字段、并发超槽、序列超包络和 microbatch 超宽在所有实际运行入口失败，C1–C5 不可绕过。当前 C3–C5 只在 `_execute_pipeline` 内调用，`predictor` 分支直接评估；C5 的宽度公式又遗漏 sidecar 已有的 `num_parallel_slots`。**本次实际验证**：`num_parallel_slots=1`、其它槽位为 4 时，`microbatch_size=2` 被 C5 接受；使用假预测评估器的控制流探针中，请求数 2 超过槽位 1、最长序列 4 超过 `max_seq=1`，仍返回 `accepted_requests=2`，证明 C3/C4 未执行。
**根本原因**：并发核对绑定在具体后端实现而不是共享运行契约，且 C5 只按请求驻留容量计算，没有按单次合并执行的 wave 硬上限计算。受影响入口包括独立 predictor、autotune 选择 predictor 的验证路径，以及所有 `num_parallel_slots < min(num_request_slots, act_pool_slots)` 的 v4 配置。设计中的 C5 公式也未纳入 `num_parallel_slots`，需要同步修正设计与代码，不能只补一个测试。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:3235-3265`（predictor 旁路）、`:6053-6095`（C5 漏项）、`:6947-6983`（核对仅在 pipeline）；`genesim_bridge/placement_export.py:855-876`（sidecar 已导出 `num_parallel_slots`）；`runtime/executor.py:455-459`（执行器实际波宽上限）。相关提交为 `f145066`、`3e1259a`。
**修改思路**：把请求数、有效 inflight、max_seq 和 microbatch 的解析及 C1–C5 核对提升到所有后端共享的执行前边界，内部直调 pipeline 也保留同一验证入口，避免重复实现或漏调。C5 至少纳入 `num_parallel_slots`，并在设计中明确静态 `batch_size` 与可变 microbatch 宽度的同源规则；为 predictor、autotune validation、直接 pipeline 和不同三槽宽度组合增加负例。

### 问题6（中）: M2计数未落盘，导致结果不可核对
**问题说明**：M2 设计 S6 要求 `execution_microbatch_size`、合并开关/事件数和节省执行次数写入 `summary.json`，并与时间线和资源语义一致。当前这些值只存在于内存 `scheduler_semantics`，`save_all_results` 的白名单仍只复制三个 inflight 字段。**本次实际验证**：传入完整 M2 语义后，落盘的 `execution_microbatch_size/cross_request_tensor_batching/merged_op_events/merged_request_op_executions` 四键全部缺席。
**根本原因**：`f145066` 为 inflight 引入固定字段白名单后，`3e1259a` 只修改调度器返回值和 pipeline 测试，没有同步结果写出层与 `test_main`。所有 M2 运行（包括 exact MoE 明确禁用合并的回显）都无法仅凭 summary 复核配置和计数，现有 53 个 pipeline 用例通过不能证明落盘目标完成。
**涉及文件**：`genesim/src/main.py:29-34`、`:77-113`（白名单未含 M2）；`genesim/src/scheduler/gene_sim_scheduler.py:10176-10190`（内存字段来源）；`genesim/tests/sim/test_pipeline_execution.py:3262-3306`（只断言内存结果）。
**修改思路**：以 `scheduler_semantics` 为唯一来源，将 M2 配置、开关和两个计数字段纳入同一个 summary 映射，非调度器链路继续保持字段缺席而非填零。扩展现有 `save_all_results` 测试，并从一次真实 M2 结果交叉核对 timeline 的 `microbatch_size/members`、合并事件数和 `Σ(B-1)`。

### 问题7（中）: 影子快照被覆盖，导致预留块泄漏
**问题说明**：retain 允许影子块跨步未排空，因此同一请求在下一次完全恢复前再次被抢占是合法路径；影子块号必须始终由快照或空闲表之一持有。当前 `_retain_victim` 不检查已有快照，直接分配新块并覆盖 `_shadow[req_id]`。**本次实际验证**：第一次快照持有 `[13,12]`，第二次抢占后变为 `[11,10]`，旧块号既不在新快照也不在空闲表，`old_ids_still_tracked=False`，两块永久失去记账。该探针证明资源泄漏，不据此夸大为已发生 token 错误。
**根本原因**：快照替换没有原子所有权转移，前序修复只覆盖单次抢占到完全恢复的链路，未覆盖“未排空再抢占”。重复抢占会逐步耗尽私有影子区并退化为重算，可能进一步放大时延与资源压力；采样器和重放状态也必须与该路径一起复查，不能只把旧块号补回空闲表而忽略快照代际。
**涉及文件**：`backend/vllm_worker.py:603-614`（覆盖旧快照）、`:616-652`（跨步恢复与释放）；相关引入提交为 `4af00da`。
**修改思路**：为每个请求建立唯一的影子所有权代际，重复抢占时在“复用旧快照、合并新进度并释放旧块”与“放弃 retain 并完整走重算”之间作原子处理，任何路径都保证块号只位于一个所有者。补未排空再次抢占、影子不足、最终完全恢复及请求结束清理测试，同时核对块守恒、重算计数和逐请求 token。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | 本次实际核对 34+6 个提交的 `git log/show/diff`、当前代码与净工作区；对新发现执行 tiny/纯函数/假后端探针 | 未执行 7B、真硬件、CEVA/GC；结论限定于本轮可复现路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 零命中、路由表、PP/EP 宿主、compact/WAR、no_grad 与 tiled 拒绝已逐块核对；静态 B exact 的 A/B 探针证明禁用错误裁剪后 token 对齐 | 问题 1 破坏多请求 token；问题 4 破坏 exact 实测成本；PP/EP 全组测试本轮未重跑 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | 复用编译器 16 项与 GeneSim 53 项定向结果；新增探针覆盖超宽波、历史算子、成本刀和重复抢占 | 问题 2/3 阻断执行，问题 4/6/7 留下成本、计数和资源语义缺口 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 七字段由 `CompiledModel/kv_specs` 派生；复用 GeneSim `config_loader/compiler_placement` 40+159=199 项与编译器 4 项 sidecar 用例，合计 203 项 | 问题 5 的 predictor 旁路和 C5 漏项仍可放行；静态 B 与 microbatch 规则需补齐 |
| G5：问题根因级修复并补定向回归，不提交、不改写历史 | 未完成 | 本轮已为 7 项问题给出最小复现、同类入口和根因修复范围；未提交、未改代码 | 本轮仅评审，尚无修复实现与常驻回归，需后续轮次完成并复测 |

　　总体结论：当前实现不能按 G1–G5 验收通过。已有测试证明部分单例可用，但不能覆盖本轮新证实的跨路径缺陷；应优先修复问题 1–3，再统一成本与并发契约，最后补齐结果落盘和影子资源回归。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status` 与当前文件核对 | 本次实际验证 | 覆盖指定 40 个提交及当前净效果；HEAD 与终点一致，未提交代码差异为空 | 编译器 `497d1e6`、GeneSim `3e1259a`；编译器未跟踪文档为评审前已有内容 |
| 编译器 `test_group_execution/test_compile_batch_size/test_sidecar_concurrency/test_ir_cost` | 复用已有验证 | 16 passed，118.44s；不覆盖本轮新探针 | `test-results/pytest-latest.md`（2026-11-26 10:27–10:28）与实施记录；基线 `497d1e6`、代码未变；当前核对 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6、CUDA=False |
| GeneSim `pipeline_execution/config_loader/compiler_placement` | 复用已有验证 | 53 + 40 + 159 passed；不覆盖真实 PIM 历史算子、summary M2 和 predictor 旁路 | `design-microbatch-m2-20261126.md` 第 6.2 节及实施记录；基线 `3e1259a`、工作区干净；`run.sh` 使用项目环境，当前 `.venv` 为 Python 3.12.3、PyYAML 6.0.3 |
| 静态 B exact 两请求及满包络禁用裁剪对照 | 本次实际验证 | 原路径第二请求 `[0,0]` 对 HF `[43,89]`；禁用裁剪后两请求均与 HF 相等 | 本轮内联 tiny Qwen3 MoE 探针；`497d1e6`，上述 PyTorch CPU 环境；仅用于定位问题 1，不是修复 |
| 静态 B=2、3 请求执行 | 本次实际验证 | 首次 prefill 抛 `IndexError: index 2 ... size 2` | 本轮内联 tiny Llama 探针；`497d1e6`，`num_parallel_slots=4`；对应问题 2 |
| exact 计划地址依赖重算与反向核查 | 本次实际验证 | prefill/decode 各报 12 个 gather 差异；逐命令核对为同 DPU 后续命令/FIFO 已传递覆盖，`moe:reduce` 无差异，未据此立项 | 本轮 tiny exact 计划探针；`497d1e6`；用于排除“所有差异都是竞态”的相反误判 |
| GeneSim 真实 `PIMVPU` GEMV 微批探针 | 本次实际验证 | `m=1` 循环 `[3,2]`、总时延 5；`m=2` 因浮点聚合 KV 形状抛 `ValueError` | 本轮内联假 trace 后端，执行真实调度与 `PIMVPU`；`3e1259a`、Python 3.12.3；对应问题 3 |
| exact/M2 实测 MRAM 成本探针 | 本次实际验证 | exact 返回 50、系数结构应为 72；M2 返回 100、成本刀应为 80 | 本轮纯算子绑定探针；`3e1259a`；对应问题 4，未跑全仿真 |
| C5 与 predictor 控制流探针 | 本次实际验证 | `num_parallel_slots=1/m=2` 被接受；假预测评估器在 C3/C4 非法输入下返回接受 | 本轮纯函数与假评估器探针；`3e1259a`；未加载 predictor 检查点，结论仅指核对旁路 |
| `save_all_results` M2 落盘探针 | 本次实际验证 | 四个 M2 键在 `summary.json` 中全部缺席 | 本轮临时目录探针；`3e1259a`；对应问题 6 |
| retain 未完全恢复前再次抢占探针 | 本次实际验证 | 旧影子块 `[13,12]` 不再被快照或空闲表持有，确认泄漏；未据此宣称 token 错误 | 本轮伪 worker/块表探针；`497d1e6`；对应问题 7，未重跑 vLLM E2E |
| 删除开关与前序评审修复复核 | 本次实际验证 | 两仓 Python 活代码中已删开关及空对拍器引用零命中；EP/compact/WAR/no_grad 修复在当前实现仍在位；历史过程文档旧表述未单独立项 | 当前 HEAD 源码、`review-switch-removal-round03`、前序实施台账；仅作同类路径复核，未重跑旧全量回归 |
| exact PP/EP 全组、调度 E2E、全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset` | 仅核对实现但未执行 | 本轮未执行，不写成验证通过；predictor 两个存量失败未归因于本轮提交 | 遵守最小验证边界；相关代码结论均限于静态核对和上述定向证据 |

　　本轮没有以操作示例冒充实测结果，也没有重复执行修复方已跑且代码未变的测试。未覆盖的真硬件、7B 和全量回归限制了结论的外推范围；但 7 项问题均有当前 HEAD 的实现证据与本轮最小复现，不依赖未运行的长任务成立。

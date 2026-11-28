# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round15
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round14 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round14 的专家链 `k_e` 行数修复仍在当前实现中，窗口、KV、sidecar 与普通 M2 主路径未发现新的回归。

　　共确认 2 项问题：1 项严重、1 项中。总体结论为**本轮评审不通过**：G1、G4 已完成，G2、G3、G5 部分完成；静态 B 的 exact 物理组仍重复计算固定项，独立 `silu` 还会按运行期行数新增编译缓存，现有全绿结果未覆盖这两条路径。

## 二、修改建议

### 问题1（严重）: exact固定项重复计费，导致成本时延虚高
**问题说明**：需求 G2/G3 要求多请求 exact 与 GeneSim 计费语义一致、成本守恒；设计要求静态 B 保留完整物理包络，固定项按实际服务次数计。当前 `exact_model` 在 `:7304-7309` 全局关闭张量合并后，`:9094-9102` 把物理组内全部算子交给 `_aggregate_row_services`，后者在 `:575-600` 将每个真实成员及影子成员的最终 profile 整份相加，因此每行都重复支付固定项和命中并集。编译器实际却在 `_exec_group_batched` 中一次执行扁平 `[B,T]` 计划，dispatch 对整批路由，随后每专家每个投影只发一次 linear、只读一次权重。**本次实际验证**：在 `top_k==E` 的确定性 decode 对照中，编译器 B=2 两真实行共执行 24 条专家 linear，恰为 2 层×2 专家×2 DPU×3 投影，没有再乘请求数；全部 `k_e=2`，每个投影权重只读一次。GeneSim 对同一固定/行系数 `constant=64、Tq=8` 的 B=2 两真实行，真实 `PIMVPU` 假 trace 的每步事件却为 `memory_bytes=144、latency=200`，两步资源账 288；物理组正确结果应为固定一次加两行行项，即 `64+8×2=80`、`100×80/72=111.111…`，两步资源账 160。`cross_request_tensor_batching=False` 且两个请求都正常完成，说明问题不是 exact 排除或成员推进，而是物理服务成本重复。
**根本原因**：round10 把“exact 不进入普通 M2”误等同于“exact 的每个物理行都是一次独立 dispatch”，复用了只适用于注意力等逐行算子的 `_aggregate_row_services`，没有按真实命令粒度区分“整批一次服务”和“逐行服务”。round08 只保证单个 profile 的固定/行项公式，round14 只核对 `k_e` 行数，均未检查组级固定项所有权；round10 的 `test_exact_decode_bills_physical_envelope_without_merging` 用未标专家角色的共享 GEMM 断言 144，`test_exact_prefill_bills_envelope_rows_without_merging` 又直接断言 `2×每行成本`，把错误假设固化为黄金值。相同根因影响静态 B prefill/decode、满组与含影子的不足组、`expert_work`/`expert_comm`、`shared_reduce` 及 exact 模型中的可批处理非专家算子；PP/EP 各宿主段也按同一物理组执行。上述 prefill、共享/非专家及 PP/EP 影响面为**仅核对实现但未执行**。B=1、无 sidecar/v3 的逐请求账，以及真正逐行执行的注意力服务不应被误改。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:557-602`（逐成员及影子 profile 整份求和）、`:656-696`（每成员分别计算固定项与命中并集）、`:7304-7309`（exact 全局排除普通 M2）、`:9018-9102`（exact 物理组全部落入逐行聚合）；`genesim/src/vpu/vpu.py:317-327`（固定项在单成员 profile 内计费）；`flagos-pim-compiler/runtime/executor.py:377-424`（整组一次计划）；`flagos-pim-compiler/runtime/exec_plan_gen.py:184-240`（整批一次 dispatch）、`:962-995`、`:1143-1169`（每专家一条链）；`flagos-pim-compiler/runtime/kernels.py:137-153`（linear 权重整份读一次）；`genesim/tests/sim/test_pipeline_execution.py:3597-3713`（现行黄金值锁定重复固定项）；`flagos-pim-compiler/tests/test_moe_exact_dispatch.py:404-535`（只核行数、未核组级固定项）。
**修改思路**：先在派发契约中按算子真实执行粒度分流，而不是放开普通 M2 或给当前 144 探针加例外。对编译器一次命令服务的批处理投影、共享归约和非专家算子，建立组级成本绑定：线性项按真实成员与影子的物理行求和，固定项每组只计一次；exact 专家还需按组内命中并集计算固定项，影子复制首行不得再制造一份权重服务，不能直接复用不含组级命中语义的 `_get_merged_operator_with_runtime`。对真正逐行注意力等服务保留 `_aggregate_row_services`。PIM 最终 profile 与对账必须消费同一组级契约，不能再把已完成缩放的成员 profile 相加。常驻回归应以 `top_k==E/B=2` 的 80/111.111… 为确定性锚点，并覆盖部分/零命中、prefill/decode、满组/影子组、专家/共享/非专家、PP/EP 宿主及 B=1/v3 不变对照；同步修正 round10 的错误黄金值，而非仅删除断言。

### 问题2（中）: silu按k_e重编译，导致缓存随命中增长
**问题说明**：exact 的行级内核契约要求编译缓存按包络形状复用，运行期 `k_e` 不进缓存键。round14 的 `silu_kernel` 虽在 `:634-637` 正确截断到 `k_e`，却把截断后的数组直接交给 `_silu`；`_silu` 在 `:556-557` 用该数组形状调用 `_compiled_lut`，后者又在 `:606-628` 以这个形状生成缓存键并编译。**本次实际验证**：真实 `silu_kernel + _compiled_lut` 缓存路径配合假工具链，在同一 `(4,8)` 包络上依次执行 `k_e=2、3、2、4、4`，产生 `(2,8)、(3,8)、(4,8)` 三次编译请求和三份 LUT 缓存；相同 `k_e` 的重复执行才复用。因而不同命中行数会绕过包络缓存，而不是只执行镜像或复用同一编译内核。
**根本原因**：round14 为统一有效行数，只在一元激活入口截断实参，没有同步约束下游编译 helper 的形状来源与路由；现有 `test_compiled_cache_key_stable_across_rows` 只检查 gather，`test_exact_kernel_cache_bounded` 使用固定 prompt 重跑且当前 Qwen 专家链的 silu 已折进 linear，均覆盖不到独立 gated `aten.silu.default` 的 `k_e` 变化。相反假设复核表明：全命中 `k_e=M` 与非专家命令仍只使用包络键，fold 进 linear 的 silu 不走此函数，不应把它们误报为新增数值回归；问题限定于独立 gated silu 的编译与缓存行为。
**涉及文件**：`flagos-pim-compiler/runtime/kernels.py:550-564`（按截断形状选择 LUT）、`:599-629`（形状进缓存键并编译）、`:632-637`（独立 silu 截断入口）；`flagos-pim-compiler/tests/test_moe_rows_kernels.py:272-289`（缓存测试仅覆盖 gather）、`:514-527`（只断言截断数值与读写形状）；`flagos-pim-compiler/tests/test_moe_exact_dispatch.py:799-833`（固定输入的总缓存数检查未覆盖独立 silu 行数变化）。
**修改思路**：把“有效行数”和“编译包络形状”在所有 gated 编译 helper 中统一拆分：独立 silu 在部分命中时可直接走按 `k_e` 截断的镜像，全命中与非专家继续使用包络编译内核；若需保留部分命中的编译路径，则 ABI 必须显式接收运行期行数，而缓存键仍使用包络形状。不要只在测试里清空新增 LUT 条目来掩盖问题。常驻测试应对同一包络变化多个 `k_e`，同时覆盖独立 silu、gather、linear 与逐元素路由，断言编译请求数不随不同命中行数增长，并保留截断读写与全命中数值对照。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、关键引入/修复补丁、净 diff、工作区及 round01–14 修复链；以当前编译器与 GeneSim 真实入口探针确认两项问题 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | round14 已把 `k_e` 贯穿专家链，**复用已有验证**覆盖行数、零/全命中、静态 B、PP/EP 和 token；本轮编译器探针再次确认整批每专家投影只读一次权重 | 问题 1 使多请求 exact 固定项、时延和资源账与编译器不一致；问题 2 破坏独立 silu 的缓存契约；prefill/PP/EP 的同类成本影响仅读码界定 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项一次、逐成员依赖/transfer、timeline/summary 与最终 PIM profile；本轮两个请求完成数与 exact 排除仍正确 | 问题 1 使静态 B exact 的固定项与资源账虚高，普通 M2 全绿不能覆盖该路径；真硬件未验证 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 已完成 | 当前 v4 九字段由 `CompiledModel`/KV specs 派生，写读两侧核对整体几何；C1/C2 在加载侧、C3–C5 经共享 resolver，exact 只认 `exact_dispatch`；**复用已有验证**覆盖 v3、类型/几何错配和三入口 | 真硬件未验证；本轮未发现新的配置旁路，问题 1 是物理成本模型而非字段来源或开关错配 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round01–14 的主要修复仍在当前实现中；本轮未提交、未改代码，两个发现均有最小复现、相反路径复核和同类入口分析 | 问题 1 是 round10 exact 物理组修复未按真实服务粒度闭合的复发；问题 2 是 round14 行数修复未贯通编译缓存边界。两项均尚无修复与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先建立 exact 物理组的真实服务粒度与组级固定项契约，再收敛独立 silu 的包络缓存；现有行数、token、sidecar 和普通 M2 证据继续有效，但不能用来否定本轮实测的成本与缓存偏差。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–14 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；逐提交核查引入意图与修复链，并复核 exact、窗口/KV、调度、sidecar、M2、开关清理；两仓 `git diff --check HEAD` 均无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–14 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–13 未提交修复；历史过程文档旧表述未单独立项 |
| 内联 Python 真实 tiny MoE 静态 B=2、`top_k==E`、两真实请求 prefill+decode，包装专家链内核记录命令、`k_e` 与权重读取 | 本次实际验证 | decode 记录 24 条 linear，等于 2 层×2 专家×2 DPU×3 投影而非再乘两请求；全部 `k_e=2`，每投影权重只读一次，直接否证“每行独立 dispatch”假设 | 当前编译器工作区，`env-pytorch.sh`；Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；临时 tiny 模型目录已清理，未写探针文件或修改代码 |
| 内联 Python GeneSim `_execute_pipeline`，B=2、两真实 decode、`top_k==E`，分别使用 `RuntimeCostVPU` 与真实 `PIMVPU` 假单位 trace | 本次实际验证 | 两种后端每步均为 144；PIM 每步时延 200、两步资源账 288，而固定一次加两行应为 80、111.111…、160。`cross_request_tensor_batching=False`、`completed_requests=2`，排除配置与成员推进干扰 | 当前 GeneSim 工作区，项目 `.venv`、Python 3.12.3、torch 2.14.1+cpu；假 trace 仅提供确定单位成本，真实执行调度、exact 绑定、物理组聚合、最终 profile 与资源汇总 |
| 内联 Python 真实 `silu_kernel + _compiled_lut`，仅以假 `compile_op/load_kernel` 隔离工具链，同一包络变化 `k_e=2、3、2、4、4` | 本次实际验证 | 实际产生 `(2,8)、(3,8)、(4,8)` 三次编译请求与三份缓存；证明不同 `k_e` 进入编译键，重复同一行数才复用。未宣称执行真实算子编译器 | 当前编译器工作区，同一 PyTorch 环境；真实执行 silu 截断、LUT 键生成与缓存逻辑，未写缓存或探针文件 |
| 编译器 round14 修复后定向与主链测试 | 复用已有验证 | 合计 258 项通过、1 项存量跳过；覆盖 `k_e` 行数、零/全命中、静态 B、PP/EP、token、窗口/KV、跨仓主链与内核回归，但不覆盖组级固定项和独立 silu 缓存 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6` + round01–14 修复，与当前代码一致；记录环境为 `env-pytorch.sh`，本轮实测版本同上 |
| GeneSim round13 修复后主链测试，round14 无 GeneSim 代码变化 | 复用已有验证 | `pipeline_execution=90`、`config_loader=40`、`compiler_placement=184`，合计 314 项通过；覆盖普通 M2、exact 单请求绑定/profile、无块/v3、加载与搜索边界，但现行 exact 物理组黄金值包含问题 1 的错误假设 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–13 修复，与当前代码一致；项目 `.venv`，本轮实测版本同上 |
| 用户指定的初始基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `53+40+159=252` 项通过；仅作为修复链起点，不替代当前工作区证据，也不能覆盖本轮问题 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| 问题 1 的 prefill、影子不足组、共享/非专家及 PP/EP 影响面；问题 2 的全命中、非专家与融合 silu 反向复核；窗口/KV、弹性调度、单段 cat、旧开关清理 | 仅核对实现但未执行 | 影响范围按共同调用链界定，不写成逐项实测；B=1/v3 与真正逐行服务应保留，融合 silu 不误报。除本报告两项外未见新增偏差，不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、现有测试及历轮报告；问题 1 仅 decode 新跑，问题 2 仅独立 silu 新跑 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述秒级至分钟级定向探针，未重复执行修复方已跑且代码未变的测试 |

　　本轮新跑证据均来自当前工作区的真实入口与最小假后端，操作探针和复用结果已分开标注。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

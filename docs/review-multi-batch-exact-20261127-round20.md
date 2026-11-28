# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round20
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round19 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。round18 的并发注册表按次加载重建、round19 的非 MoE IR 自声明写侧核对仍在当前实现中；exact 行数、合法静态 B、窗口/KV、调度与普通 M2 主路径未发现新的行为回归。

　　共确认 1 项高优先级问题，总体结论为**本轮评审不通过**：G1、G2、G3 已完成，G4、G5 部分完成。round12–13 的 v4 整体几何校验仍漏掉 `num_parallel_slots` 的派生约束，使真实编译器不可能产生的静态 B 产物穿过写读两侧，并在 `microbatch=1` 时伪造影子行成本。

## 二、修改建议

### 问题1（高）: v4并行宽漏核派生关系，导致伪造静态包络
**问题说明**：需求 G4 与验收判据要求并发配置同源、错配组合在边界失败；设计要求 sidecar 数值只从编译蓝图派生，GeneSim 在加载侧重建同一可执行包络。编译器先把实际并行宽收敛为 `min(显式并行宽, act_pool_slots, num_request_slots)`，再要求 `batch_size` 不超过该实际并行宽；因此真实产物恒满足 `num_parallel_slots <= min(num_request_slots, act_pool_slots)`，并传递满足 `batch_size <= num_request_slots`。当前写侧与读侧只核对 `batch_size <= min(num_parallel_slots, act_pool_slots)` 等四项关系，未核对上述并行宽派生关系。**本次实际验证**：`num_request_slots=1、num_parallel_slots=2、act_pool_slots=2、batch_size=2` 的蓝图被真实 `concurrency_payload` 接受，GeneSim 真实加载校验与共享 C3–C5 核对也接受；同一参数经真实 tiny `compile_llama2` 则明确拒绝，因为实际并行宽先被收敛为 1。该非法 v4 在单请求、`microbatch=1` 的真实 `_execute_pipeline` 中完成执行，GEMM 两步均计 80 字节；合法 B=1 对照均为 72 字节。合法 B=2、双请求槽对照及合法单请求对照均正常，证明不是把合法静态 B 或影子行一并误判。
**根本原因**：round12 按评审列举的三条关系建立整体校验，round13 又追加 `prefill_seq_len<=max_seq`，但两侧始终按字段关系清单逐项补条件，没有从 `compile_llama2` 的实际赋值链完整重建派生约束；`num_parallel_slots` 因而被误当成可独立声明的原始值，而不是已经受请求槽与激活窗口收敛的蓝图结果。C3–C5 不能补救：`inflight=1、microbatch=1` 都在有效上限内，随后 `envelope_active` 却直接信任同一块中的原始 `batch_size=2`，使 dense 的可批算子、逐行算子及 **仅核对实现但未执行** 的 exact/prefill 路径都可消费虚假包络。同一根因覆盖 v4 直接导出、GeneSim 加载与直接校验登记点，以及登记后的 pipeline/predictor/autotune；v3/无块兼容路径不登记该状态，不受影响。现有几何测试只列四类错配，部分正例夹具还在把请求槽或激活窗口改为 1 时保留 `num_parallel_slots=4`，本身已不是真实编译产物，因而全绿结果没有判别力。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:571-575`（实际并行宽的收敛公式）、`:632-641`（静态 B 几何拒绝）；`flagos-pim-compiler/genesim_bridge/placement_export.py:855-919`（写侧完整块终检遗漏该关系），尤其 `:894-918`；`genesim/src/scheduler/gene_sim_scheduler.py:6343-6377`（读侧同款遗漏）、`:6405-6433`（C3/C5 无法识别产物级错配）、`:7332-7347`（虚假包络启用）、`:9035-9058`（包络成本消费）；`flagos-pim-compiler/tests/test_sidecar_concurrency.py:179-200` 与 `genesim/tests/sim/test_compiler_placement.py:5200-5224`（几何矩阵缺口）；`genesim/tests/sim/test_compiler_placement.py:4845-4875`、`:4940-4954`（正例夹具的派生不一致实例）。
**修改思路**：把写侧与读侧的整体不变量改为按编译赋值链定义并镜像，而不是只给本探针增加 `batch_size<=num_request_slots` 的孤立条件：补上 `num_parallel_slots <= min(num_request_slots, act_pool_slots)`，保留并交叉验证现有 `batch_size<=min(num_parallel_slots, act_pool_slots)`，由两条关系共同覆盖并行宽超请求槽、超激活窗口及静态 B 超请求槽三类非法产物；不要把默认分支的常数 4 误写成普遍上限。常驻测试应在写侧和真实加载侧覆盖这三类负例、相等边界、合法 B=1/B>1 与 v3/无块对照，并断言共享 resolver 在评估器或后端执行前拒绝。正例夹具应按同一派生关系整体生成或同步更新相关字段，负例则显式构造单项错配，避免为了保留旧的非法夹具而放宽契约，也避免测试因另一项几何错误提前通过或失败。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、关键引入与修复补丁、两仓净 diff、工作区及 round01–19 问题链；以真实编译、写侧、读侧和管线探针闭合本轮问题 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前 `k_e` 已贯穿专家链，整批固定项按真实路由样本计算，独立 `silu` 复用包络缓存；**复用已有验证**覆盖零/部分/全命中、静态 B token、PP/EP、组级成本与最终 PIM profile；round19 的语义导出修复仍在 | 结论限合法同源 exact 产物与 CPU/tiny 验证；问题 1 的非法 v4 也可影响 exact 包络，但本轮未另跑 exact 探针，该跨仓契约缺口由 G4 承接 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 已完成 | **复用已有验证**覆盖静态 B token、窗口/KV、抢占恢复、普通 M2 固定项、逐成员依赖/transfer、timeline/summary 与资源账；本轮读码确认这些路径仍在 | 合法编译产物未发现新增缺口；问题 1 的 80/72 对照来自编译器明确拒绝的伪造产物，不能据此宣称非法产物成本可信；真硬件未验证 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | 当前 v4 九字段从 `CompiledModel`/KV specs 派生，写读两侧已有类型与四项整体几何核对，C1/C2 与共享 C3–C5 入口仍在；**复用已有验证**覆盖 v3、非法类型/几何、搜索入口、注册表重建与 MoE 三方语义 | 问题 1 使不可能由真实编译器产生的并行宽/静态 B 组合越过写读两侧和共享核对，并伪造物理包络；真硬件未验证 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | round18–19 修复有当前实现、常驻测试与适用执行证据；本轮未提交、未改代码，问题 1 有真实编译反证、写读两侧复现、管线行为证据、合法对照及同类入口分析 | round12 的整体几何修复在并行宽派生关系上未闭合，本轮尚无对应修复与常驻回归；既有全绿结果含派生不一致的正例夹具，不能关闭 G5 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应在 v4 写读两侧共同补齐实际并行宽的派生关系并修正夹具生成契约，而不是仅在 C5 或当前计费分支补一个特判；合法 exact、多 batch、普通 M2 和最近两轮修复的证据继续有效，但不能抵消本轮实测的非法产物与虚假包络。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–19 review/implement 交叉核对 | 本次实际验证 | 确认指定区间为 34+6 个提交，覆盖提交意图、文件触及面与关键修复链；两仓当前 `git diff --check HEAD` 均无错误，当前代码/测试净增删与实施记录一致 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–19 未提交修复，工作区 diff SHA-256=`32aa464b20cac4629840043a813774f607cd96e9a904e09b4e63a31b67bd2083`；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–19 未提交修复，diff SHA-256=`4e1796a3f9252a11eddb532ae2593942995b8b20cd743b92a9e7792fb0a62216`；历史文档旧表述未单独立项 |
| 内联 Python 以最小 `CompiledModel` 替身执行真实 `concurrency_payload` | 本次实际验证 | 并行宽超请求槽及 B 超请求槽两种非法几何均返回 payload；合法单请求与合法双请求槽 B=2 对照也返回 payload，确认写侧缺关系且未误伤合法对照 | 当前编译器工作区及上述 diff 基线；`env-pytorch.sh`，本次实测 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；纯内存探针，未写文件 |
| 真实 tiny `compile_llama2`：`batch_size=2、num_request_slots=1、num_parallel_slots=2、act_pool_slots=2` | 本次实际验证 | 编译器抛出 `ValueError`，明确显示实际 `num_parallel_slots` 已按请求槽收敛为 1 并拒绝 B=2；证明被写读两侧接受的产物并非合法编译结果 | 当前编译器工作区及上述基线，环境同上行；只跑一个 tiny 编译负例，未跑 7B 或全量测试 |
| 真实 `_validate_concurrency_block`、共享 `_check_compiler_concurrency` 与 `_execute_pipeline` 最小两算子链 | 本次实际验证 | 非法 v4 被登记并通过 `inflight=1/microbatch=1` 核对；单请求两步 decode 完成，GEMM 每步 80 字节、成员仅真实请求；合法 B=1 对照每步 72 字节。合法 B=2/双请求槽加载对照正常 | 当前 GeneSim 工作区及上述基线；项目 `.venv`，本次实测 Python 3.12.3、torch 2.14.1+cpu，`PYTHONPATH=src`；使用现有测试的固定成本 VPU 与内存 IR，未写产物、未跑完整仿真文件 |
| round19 修复后的编译器与 GeneSim 定向、主链测试 | 复用已有验证 | 合计 114 项通过、失败 0：编译器主链 2 + 定向 84，GeneSim 28；覆盖非 MoE IR 自声明矩阵、合法 dense/exact 导出及下游纯度对照，不覆盖本轮并行宽关系 | `implement-multi-batch-exact-20261126.md` 4.2 R44、7.3、8；基线 `497d1e6/3e1259a` + round01–19 修复。当前编译器代码 `+582/-127`、测试 `+2286/-44`，GeneSim 源码 `+794/-185`（README 另计）、测试 `+2345/-30`，与记录一致；环境同本轮实测，未重复执行 |
| round14–18 exact、窗口/KV、抢占、普通 M2、MoE 三方语义和注册表生命周期定向测试 | 复用已有验证 | 实施记录所列对应测试均通过；支持合法 exact、多 batch 与最近修复，不覆盖本轮非法并行宽/B 组合 | 同一实施记录 4.2 R37–R43、7.2–7.3、8；基线 `497d1e6/3e1259a` + 相应历轮未提交修复，当前最终净增删与 round19 记录一致；编译器与 GeneSim 环境同本轮实测，未默认重跑全量回归 |
| 用户指定的循环启动前基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）及 GeneSim `pipeline_execution=53`、`config_loader=40`、`compiler_placement=159` 通过；仅作为修复链起点，不替代当前工作区证据 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化 |
| exact 路由表/compact/WAR、窗口物化、逐行 position/KV、弹性调度、单段 cat、旧开关清理及本轮未实测的 exact/prefill 非法包络影响 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；单段 cat 只在多段时编译，旧三开关在活 Python 配置中无存活引用。不据读码宣称相关测试通过，也不把 exact/prefill 的同类影响写成已实测 | 当前两仓源码、关键 `git show`、现有测试与历轮报告；相反路径复核确认合法 exact、干净非 MoE/v3、B=1、合法静态 B、无块和普通 M2 不应被建议修复误改 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 | 遵守最小验证边界；本轮只新跑上述纯内存探针、一个 tiny 编译负例和最小管线，不重复修复方已跑且代码未变的测试 |

　　本轮新跑证据与复用结果已分开标注，操作过程不作为未执行命令的通过结论。评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

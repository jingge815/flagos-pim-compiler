# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261127-round13
> 创建日期：2026-11-27
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交、两仓未提交修复及 round01–round12 问题清单，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。exact、M2 与合法静态 B 数值路径未发现新的偏离，round10–12 的 prefill 包络、无块/v3 计费和整型规范化修复仍然有效。

　　共确认 2 项问题：1 项严重、1 项高。总体结论为**本轮评审不通过**：G1、G2 已完成，G3–G5 部分完成；单行波仍可越过前波 KV 预留并在执行中段失败，直接编译与 v4 双侧也未统一 `prefill_seq_len` 和 `max_seq` 的包络关系。

## 二、修改建议

### 问题1（严重）: 单行波绕过KV预留，导致执行中段失败
**问题说明**：需求 G3 与设计的多 wave 不变量要求后波准入看到前波 KV 预留，池耗尽时推迟本步装不下的请求，而不是执行中段崩溃。`run_one_step` 只在 `len(wave)>1` 时按 `free-reserved` 弹出请求，波内剩一个请求后无论余量是否足够都保留，并无条件累加 `reserved`，因此后续单行波可在余量为 0 时继续放行。**本次实际验证**：真实 `run_one_step + KVSlotPool` 下，B=1、波宽 1、两个 prefill 请求、池 1 块时第二请求抛 `RuntimeError: KV 物理槽已耗尽`；B=2、波宽 2、三个请求、池 1 块时，首波缩为 `r0`，后一波 `r2` 仍被放行，摊平后实际准入 `['r0','r2']` 并在第二请求分配时抛同一错误。decode 跨块边界用例得到同样结果；单请求或池容量充足的对照均通过，B=2 两请求池 1 块时也能正常只执行首请求，说明缺口特指后续单行波而非所有收窄路径。
**根本原因**：`7d8debc` 给跨波累计预留时保留了旧单波逻辑中“最后一个请求必须进入 `ensure`”的条件，没有区分“请求自身超过总容量”与“请求本身可运行、但前波预留使其本步应推迟”。round07 的静态 B 跨 wave 摊平只改变物理编组，仍消费这份过度放行的波集合，因此 B=1 与静态 B、prefill 与 decode 都受同一根因影响。既有 `test_kv_pool_exhaustion_narrows_wave_multiwave` 只覆盖后波缩到一行后不再需要新块，或仍可从多行波弹出另一请求的情形，没有覆盖多个单行波连续争用最后一块 KV；外部给定 waves 按既有契约本就不走这套收窄，不应被本次修复误伤。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:457-469`（逐请求 KV 需求）、`:501-521`（单行波跳过容量判断并累加预留）、`:522-537`（B=1 执行与静态 B 摊平入口）；`flagos-pim-compiler/tests/test_multi_request_decode.py:355-450`（现有收窄测试未覆盖单行正需求后波）。
**修改思路**：将默认 waves 的准入收敛为一个统一的容量规划步骤，对包括单行波在内的每个候选波都按 `free-reserved` 判定；只有请求自身在任何空闲池状态下都不可运行时才保留原来的容量错误，因前波预留导致暂时不足的请求应整波推迟且不计入 `reserved`。静态 B 摊平与 B=1 必须消费同一份过滤后的幸存集合，外部 waves 的“原样执行”契约保持不变。常驻回归应覆盖 B=1 多单行波、静态 B 后序单行波的 prefill 和 decode 跨块场景，并补单请求、容量充足、释放后追平及逐 token 对照，不能只给当前两个数值探针加条件。

### 问题2（高）: prefill包络越过max_seq，导致执行晚失败
**问题说明**：需求 G4 要求非法或错配组合在边界失败，设计要求 sidecar 数值从编译蓝图派生且 GeneSim 重建同一执行约束。vLLM worker 已明确拒绝 `prefill_seq_len>max_seq`，公开 `compile_llama2` 却没有同一检查，sidecar 写侧和 GeneSim 读侧也未核对这个派生关系。**本次实际验证**：真实 tiny 编译以 `prefill_seq_len=16、max_seq=4、kv_slot_tokens=4` 成功，`concurrency_payload` 与 GeneSim 加载/共享核对均接受；同一产物的 5-token prefill 先通过 `check_prefill_length`，随后在 `write_block_table` 抛“块表长 2 超过块表项数 1”。这不是伪造 sidecar：失败产物直接来自公开编译入口，直到执行前块表写入才暴露配置矛盾。
**根本原因**：prefill 前向包络与单请求 KV 包络没有统一的可执行几何契约，worker、直接编译 API、sidecar 写侧和 GeneSim 读侧各自维护部分条件。round12 增加了字段类型与三条整体不变量，却遗漏 `prefill_seq_len<=max_seq`，因此真实编译产物可以带着两侧都不识别的错配跨仓；现有序列参数测试只覆盖类型规范化，v4 几何测试也没有这组关系。该根因影响直接 API、`export_pp_placement`/`run_full_pipeline` 导出链和 GeneSim 加载后的 pipeline/predictor/autotune 共享入口；vLLM worker 已有检查，v3/无并发块是明确的兼容边界，二者不应被误改。GeneSim 的 C4 会拒绝超过 `max_seq` 的具体请求，但这不能替代直接编译入口的提前失败，也不能证明该 v4 产物本身合法。
**涉及文件**：`flagos-pim-compiler/runtime/compile.py:462-464`（序列参数仅规范化）、`:482-496`（关系未查即导出图）；`flagos-pim-compiler/backend/vllm_worker.py:186-191`（worker 已有对照防线）；`flagos-pim-compiler/genesim_bridge/placement_export.py:894-913`（写侧缺 prefill/max 关系）；`genesim/src/scheduler/gene_sim_scheduler.py:6326-6354`（读侧同款缺口）、`:6411-6441`（运行前共享核对）；`flagos-pim-compiler/runtime/executor.py:281-286`、`flagos-pim-compiler/memory/kv_layout.py:112-126`（晚失败路径）；`flagos-pim-compiler/tests/test_compile_batch_size.py:198-237`、`genesim/tests/sim/test_compiler_placement.py:5105-5126`（边界覆盖缺口）。
**修改思路**：将 prefill 前向包络与 KV 序列包络纳入同一份可执行几何不变量，而不是只在当前探针入口加条件：按 worker 已有契约，在直接编译 API 的图导出与 KV 规划前拒绝 `prefill_seq_len>max_seq`；sidecar 写侧终检和 GeneSim 加载侧镜像同一关系，防止手工或旧工具链产物绕过，并继续由共享 resolver 覆盖三个执行入口。常驻回归须覆盖真实 tiny 编译与执行前失败、写读两侧及 pipeline/predictor/autotune，同时用 `prefill=max` 和 `prefill<max` 的合法编译/分块 prefill 做反向对照，保留 v3/无块兼容行为，避免只修 GeneSim 读侧而让直接编译产物继续晚失败。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的日志、逐提交文件触及面、关键引入/修复补丁、净 diff、工作区和 round01–12 问题链；对本轮候选执行真实入口最小探针与合法对照 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 已完成 | 当前代码仍有路由表 `k_e`/行号/权重、零命中跳过、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 单点偏移；**复用已有验证**覆盖 exact、静态 B HF、PP/EP、无块/v3 与最终 PIM profile，round12 后相关实现未再变化 | 真硬件未验证；本轮问题 2 属通用编译/v4 几何边界，未证明合法 exact 数值链存在新增缺口 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、M2 依赖/transfer/timeline/summary、包络与资源账；本轮核对同相同形异请求分组、固定项一次及逐成员推进仍在 | 问题 1 使默认多 wave 在前波执行后发生 KV 耗尽，破坏请求推进与调度语义；真硬件与全量回归未执行 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 九字段仍由 `CompiledModel`/KV specs 派生，C1/C2 在加载侧、C3–C5 在共享 resolver；**复用已有验证**覆盖严格 schema、v3 兼容和主链回归 | 问题 2 使 `prefill_seq_len>max_seq` 产物穿透直接编译、写侧和读侧，并在执行前块表写入时晚失败 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 历轮多数修复在当前实现中仍在；本轮未提交、未改代码，两个发现均有最小复现、相反路径复核和同类入口分析 | 问题 1 是 `7d8debc` 跨波预留只修多行波的单行遗漏；问题 2 是 round12 整体几何修复的关系枚举未闭合，尚无本轮修复与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。合法 exact 与 M2 主路径未见新增回归，但必须先统一默认波的 KV 准入和编译/v4 的 prefill/max 包络，再只补上述路径的定向回归；已有全绿结果不能覆盖本轮构造的单行波与跨包络配置。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码及 round01–12 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；关键抽查 exact、compact/WAR、窗口物化、单段 cat、M2、抢占与 sidecar 引入/修复补丁；两仓 `git diff --check HEAD` 均无错误 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + round01–12 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + round01–12 未提交修复 |
| 内联 Python 真实 `run_one_step + KVSlotPool` prefill 探针，仅将真正算子执行替换为等价 `ensure` | 本次实际验证 | B=1、两个单行波、池 1 块在第二请求耗尽；B=2、三请求、池 1 块时后续单行波仍准入 `['r0','r2']` 并耗尽；单请求、容量充足及 B=2 两请求正常收窄对照通过 | 当前编译器工作区，`env-pytorch.sh`；秒级真实准入与 KV 分配，不执行完整模型、不写文件 |
| 同类 decode 跨块边界探针 | 本次实际验证 | B=1 两请求池 1 块、B=2 三请求池 1 块均在后续请求抛 KV 耗尽；B=1 单请求与 B=2 三请求池 3 块对照通过 | 同上；请求置为已完成 prefill 且 `valid_len=16`，只替换算子执行，真实走 `kv_blocks_needed` 与 KV 池 |
| 真实 tiny `compile_llama2 + concurrency_payload + prefill_chunk` 探针 | 本次实际验证 | `prefill_seq_len=16/max_seq=4` 编译与 payload 均接受；5-token prefill 在块表写入处抛 `ValueError` | 当前编译器工作区，`env-pytorch.sh`、真实 torch.export；为避免算子编译缓存，仅将 `peak_kernel_mram_bytes` 探针置 0，不改变序列、KV、payload 或执行前块表流程 |
| GeneSim 真实 `_validate_concurrency_block + _check_compiler_concurrency` 独立边界探针 | 本次实际验证 | `prefill_seq_len=16/max_seq=4` 的产物接受；`prefill_seq_len=max_seq=4` 合法对照也接受；请求本身为合法 4-token prefill，未把 C4 对超长请求的另行拒绝误记为本缺口 | 当前 GeneSim 工作区，`.venv/bin/python`；直接走 v4 加载与共享核对，不写 sidecar 文件、不跑完整仿真 |
| 显式自管 `kv_pool_slots=blocks_per_request=1` 反向假设探针 | 本次实际验证 | `prefill_seq_len=max_seq=4` 的真实 tiny 编译与 payload 均接受；自管 KV 布局和 GeneSim 同样接受。自动定容/vLLM 的 null 块要求不能外推成所有自管执行的严格大于约束，因此该候选**未立项** | 当前两仓工作区，编译器 `env-pytorch.sh`、真实 torch.export，GeneSim `.venv/bin/python`；仅用于排除误报，不作为问题证据 |
| 编译器 round12 修复后定向与主链测试 | 复用已有验证 | 主链 78 项与定向 20 项通过，覆盖跨仓端到端、导出、CLI、序列参数规范化与写侧几何；不包含本轮 `prefill>max` 关系负例 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；基线 `497d1e6` + round01–12 修复，与当前代码一致；记录环境为 `env-pytorch.sh`、Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6 |
| GeneSim round12 修复后主链测试 | 复用已有验证 | `pipeline_execution=90`、`config_loader=40`、`compiler_placement=184`，合计 314 通过；覆盖 exact、M2、无块/v3、包络、加载与搜索边界，但未覆盖本轮 `prefill>max` 关系负例 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–12 修复，与当前代码一致；项目 `uv/run.sh`、`.venv` 环境 |
| 用户指定的初始基线验证 | 复用已有验证 | 编译器 16 个相关 pytest（118.44s）与 GeneSim `53+40+159=252` 项通过；仅作为修复链起点，不替代上述当前工作区证据 | 用户指定证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复，代码随后变化，故不据此判定本轮问题不存在 |
| exact 路由/PP/EP/compact/WAR、窗口物化、弹性选宽、单段 cat、M2 成员推进与旧开关清理复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；单段 cat 只在多段时进入算子编译器，旧 `PIM_MOE_DISPATCH` 等仅剩负例或历史证据检查；不据读码宣称测试通过 | 当前两仓源码、关键 `git show` 与历轮报告；历史过程文档旧表述未单独立项 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；本轮新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为秒级至分钟级定向探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。两个发现均已用合法容量/边界、另一执行阶段及兼容路径做反向复核；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

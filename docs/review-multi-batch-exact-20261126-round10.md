# 代码评审报告：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：review-multi-batch-exact-20261126-round10
> 创建日期：2026-11-26
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 评审范围：flagos-pim-compiler `f8b23d4..497d1e6`（34 个提交）+ `git diff HEAD`；genesim `6d24d30..3e1259a`（6 个提交）+ `git diff HEAD`

## 一、评审概述

　　本轮按提交链与当前净效果复核了指定 40 个提交及前九轮记录，HEAD 分别为 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac`、`3e1259a3c550bf664c6303f8b79249369907853b`。两仓工作区变更统计仍与 round08 实施台账一致，round09 的 prefill 包络问题与注释残留均未闭合；本轮另确认抢占回退和 PIM 缓存两条独立缺陷路径。

　　共确认 4 项问题：3 项严重、1 项低。总体结论为**本轮评审不通过**：G1 已完成，G2–G5 部分完成；现有 token 对拍和成本对账全绿不能覆盖影子耗尽后的恢复、短 prefill 的物理包络，以及同形异单位 trace 的缓存复用。

## 二、修改建议

### 问题1（严重）: 影子放弃后仍跳重算，导致KV缺失与错算
**问题说明**：需求 G3 要求抢占/影子恢复不得改变 token，当前 `_retain_victim` 的注释也明确承诺“装不下时放弃 retain，恢复走重算”。实际在“恢复重放尚未结束 → 再次抢占 → 影子区不足”的路径上，函数释放旧快照后直接返回，却保留 `slot.valid_len` 和 `replay_remaining`；随后 `_sync_cached` 因 `not slot.replay_remaining` 为假而不调用 `slot.reset`，把没有快照的新块继续当作已恢复 KV。**本次实际验证**：构造 prompt=12、已生成 1 token、3 块请求，旧影子已部分恢复且 `replay_remaining=8`，令空闲影子块为 0；放弃 retain 后恢复仍为 `valid_len=12、replay_remaining=8、recomputed_tokens=0`，下一分块 `_step(scheduled=4)` 直接吞掉额度、返回 `(None, None)`，插桩的 `_prefill_step/_decode_step` 均未被调用，`replay_remaining` 仅减为 4。普通无重放重算对照会复位到 `valid_len=0`、`recomputed_tokens=12` 并调用 `prefill(4)`；影子充足对照则保留快照并正常跳过该段计算，说明不能把合法 retain 路径一并改成重算。
**根本原因**：重放状态只由 `replay_remaining` 表示，没有与“当前是否仍持有可恢复快照”建立同一生命周期。round01 修了块号所有权，round04 修了拷贝游标和数据落位，但影子放弃这个分支没有同步完成“保留恢复”到“必须重算”的状态迁移，既有 `test_repreempt_when_shadow_exhausted_releases_old_snapshot` 又只断言块号回池，没有继续恢复和执行。同一根因影响 prefill/decode 的重放中再抢占，以及完整排空后仍在重放、再次抢占却无法新建快照的路径；后果包括读取未恢复 KV、token 分叉或 vLLM 等待采样而停滞。
**涉及文件**：`flagos-pim-compiler/backend/vllm_worker.py:530-541`（重放吞 token）、`:591-616`（无快照恢复仍跳过重算）、`:618-646`（影子不足直接返回）；`flagos-pim-compiler/tests/test_preemption.py:496-515`（只覆盖块号守恒）。
**修改思路**：把 retain 结果和重放有效性作为一个状态契约统一维护，不能用单独整数推断 KV 可用性。对 `resumed=True` 且没有可用快照的恢复，必须无条件按 `computed` 走 `slot.reset` 并重算；只有仍在合法 retain 恢复链上的请求才允许跳过重算，完整排空后连续重放且未发生新抢占的合法路径应保持不变。影子不足、放弃旧快照等所有退出点应原子地使旧重放凭证失效，而不是只释放块号。常驻回归需覆盖 prefill/decode 的“部分恢复→再抢占→影子耗尽→再次恢复”全链，断言 token 与不抢占基线一致、重算计数增加且末行采样不为空；同时保留影子充足零重算和完整排空后连续重放不复位的对照。

### 问题2（严重）: prefill包络未跨仓，导致成本时延失真
**问题说明**：设计第二节已明确静态 B prefill 保留编译器 `[B,prefill_seq_len]` 完整包络，GeneSim 的合并、逐行、exact、PIM trace repetitions、最终 profile 和资源账统一按 `B×prefill_seq_len` 计费。当前编译器确实构造完整输入并以 `envelope_shapes=True` 执行，但 sidecar v4 仍只传 `batch_size`，GeneSim 按实际 `Tq` 绑定，exact 又被整体排除在包络外。**复用已有验证**（round09，当前相关代码与其记录逐行一致）：`B=2、实际 Tq=4、T_max=16` 时，编译器输入为 `(2,16)`、`num_tokens=4`、`shape_env={}`；同一成本模型 `constant=64、Tq=8` 的 GeneSim 合并绑定与真实 PIM 假 trace 均为 `64+8×2×4=128` 字节，而物理包络应为 `64+8×2×16=320` 字节。exact 仍只得到单请求实际 `Tq=4` 的 51.75 字节。
**根本原因**：`812f926` 引入完整序列补齐，后续修复只把“批行数 B”纳入跨仓契约，没有把“每行 prefill 长度 T_max”作为同一物理包络传递；round06 又把“禁止 exact 跨请求张量合并”和“静态 B 物理包络执行”混为同一个排除条件。round09 报告后没有对应代码修复，实施记录仍停在 round08，因此该问题属于未闭合而非已修复后复发。受影响入口包括 dense/exact、可合并/逐行、单成员与不足组、PIM 时延与搬运、timeline/summary 和资源账；本轮**仅核对实现但未执行**还确认 `dependency_transfer_bytes` 同样按实际 `tq/tp` 计算，跨资源激活传输没有完整包络来源。
**涉及文件**：`flagos-pim-compiler/runtime/executor.py:372-410`；`flagos-pim-compiler/genesim_bridge/placement_export.py:855-879`；`genesim/src/scheduler/gene_sim_scheduler.py:442-506`（合并绑定）、`:556-601`（逐行影子）、`:655-695`（exact）、`:7253-7278`（包络排除）、`:8272-8346`（传输按实际形状）；`genesim/src/vpu/vpu.py:619-630`（trace 重复次数）；`genesim/tests/sim/test_pipeline_execution.py:3552-3603`、`:3649-3685`（仍以实际 Tq 为黄金值）。
**修改思路**：以 `(batch_size, prefill_seq_len)` 作为不可分割的静态 B prefill 物理包络，从 `CompiledModel.prefill_seq_len` 派生并纳入 v4 严格 schema，缺字段必须失败；v3 只能保留明确登记的实际 T 兼容口径，不能冒充已知静态 B 包络。将包络统一贯穿物理组绑定、逐行影子、exact prefill、依赖传输、trace repetitions、缓存键、最终 profile 对账与资源汇总，同时把“物理补齐”与“exact 禁止跨请求张量合并”拆成两个独立条件，不得为补成本而放开 exact M2。常驻回归应覆盖 `Tq<T_max`、`Tq=T_max`、decode、B=1、dense/exact、可合并/逐行、不足组和真实 PIM profile，并核对每个真实成员的依赖与 transfer 仍各推进一次、影子只进物理成本不伪造请求完成。

### 问题3（严重）: 缓存键缺trace身份，导致PIM账目错复用
**问题说明**：需求 G2/G3 要求最终 PIM profile、timeline、summary 与资源账按当前算子的真实 trace 计费，round08 的缓存修复也应消除错误复用。当前 fallback 键只有 core、算子类型、输入/输出形状、两个成本比例和 `data_bytes_coeffs`，没有 `op_id` 或 trace 身份，也没有显式的运行期重复单位；同形同成本但 `metadata.pimir.tokens` 不同的合法算子会命中同一键。**本次实际验证**：复用真实 `_execute_pipeline + PIMVPU` 与 `TestPimServiceCostContract` 假后端，构造两个相继 GEMM，`Tq=2`、单位成本均为 `constant=64、Tq=8`。tokens 为 `(1,2)` 时后端只执行 op0，op1 直接复用 op0 的 80 字节/111.11 时延，未执行自身应得的 72 字节/100；反向 `(2,1)` 时两者又都为 72，op1 应为 80。相同 `(1,1)` 对照两者均为 80，证明合法缓存复用不应被禁用。
**根本原因**：round08 只在既有键上追加 exact/M2 比例，没有完整枚举 PIM profile 所依赖的后端输入；`latency_cache` 命中后连当前算子的 `execute_profile` 都不调用。随后的 `_reconcile_pim_service_profile` 又直接使用缓存条目里的 `trace_tokens/trace_repetitions/trace_unit_*`，因此会用“错误 trace 的原料”做出自洽对账，无法发现拿错算子。该根因影响同形同成本但 trace token 单位、分块或内容不同的所有 fallback PIM 算子，结果随执行顺序变化；dense、exact、M2 和逐行服务均可能受影响。现有 `test_latency_cache_separates_contract_scales` 只覆盖专家/共享比例不同的一种碰撞。
**涉及文件**：`genesim/src/scheduler/gene_sim_scheduler.py:509-553`（对账消费缓存原料）、`:8114-8156`（键缺 trace 身份）、`:8158-8270`（命中后跳过当前后端）；`genesim/src/vpu/vpu.py:286-327`（服务因子依赖 trace 单位）、`:605-630`（每算子 tokens 与重复次数）；`genesim/tests/sim/test_pipeline_execution.py:4195-4227`（仅覆盖成本比例碰撞）。
**修改思路**：把缓存键定义为完整 PIM profile 签名，至少纳入稳定的 `op_id` 或等价 trace 内容身份，并覆盖 `runtime_query_tokens`、trace token 单位及分块等所有会改变结果的输入；不能用全局关闭缓存代替修复，因为同单位同形同成本复用是合法且有价值的。缓存条目应携带可核对身份，命中时不得拿一个算子的 trace 原料去对账另一个算子。常驻测试需双向覆盖 `(1,2)`、`(2,1)`，保留 `(1,1)` 命中对照，并补不同分块/trace 内容与既有专家/共享、M2、exact 路径，验证后端实际调用、timeline、summary 和资源账同时正确。

### 问题4（低）: 回退注释仍未清理，导致维护者误判
**问题说明**：项目规范要求活注释与当前实现一致，round08 问题 3 和 round09 问题 2 均已指出同类残留。当前 `test_group_execution.py` 模块说明仍写“行状态不齐整的组回逐请求路径”，但 `step_wave_batched` 对真实组按兼容键拆分、按 B 切块并补影子，静态 B 没有该逐请求回退分支。此处为**仅核对实现但未执行**，不作为行为测试失败。
**根本原因**：round08 只改写了“不足 batch 回逐请求”的直述，round09 后该同义表述仍未删除，说明清理没有按“回退/回逐/状态不齐”等语义变体覆盖现行代码与测试说明。该残留会误导维护者寻找不存在的合法回退，并可能让后续测试错误假设单请求绑定可服务静态 B；历史过程文档旧口径不在本问题范围内。
**涉及文件**：`flagos-pim-compiler/tests/test_group_execution.py:1-6`；实际唯一执行路径见 `flagos-pim-compiler/runtime/executor.py:289-349`。
**修改思路**：把模块说明改为所有静态 B 组都按兼容键分组、按 B 切块、影子补齐且只给真实行采样，不再声称存在逐请求回退。按“回退/回逐/单行/状态不齐”等变体清扫活代码与测试注释，并保留历史 request/design/implement/review 的过程原貌。

## 三、核心目标完成情况
| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| G1：逐提交理解意图，在 HEAD 验证最终行为并发现缺陷 | 已完成 | **本次实际验证**核对 34+6 个提交的逐提交日志、文件统计、关键引入/修复补丁、净 diff 和当前工作区；对抢占与缓存新发现执行最小真实入口探针，对 round09 未闭合项复核当前代码 | 未执行 7B、CEVA/GC、真硬件；结论限当前代码、CPU 假后端与定向路径 |
| G2：exact 在单请求、多请求、PP、EP 与 GeneSim 计费中语义一致 | 部分完成 | 路由表 `k_e`/行号/权重、零命中、PP/EP 宿主归约、compact/WAR、`no_grad`、tiled 拒绝与 `moe_segment_bytes` 已核对；**复用已有验证**覆盖 exact、静态 B HF、PP/EP 和 MoE 成本用例 | 问题 2 使静态 B exact prefill 不按完整物理包络计费；问题 3 可使 exact 最终 profile 错取其他 trace；真硬件未验证 |
| G3：多 batch、静态 B、调度与 M2 不改 token，成本守恒且计数可解释 | 部分完成 | **复用已有验证**覆盖静态 B token、窗口/KV、M2 依赖/transfer/timeline/summary；本轮影子充足与同单位缓存对照用于界定合法路径 | 问题 1 可在影子耗尽后吞 token 或读失配 KV；问题 2/3 破坏成本、时延和资源账守恒 |
| G4：编译器、sidecar、GeneSim 配置同源，非法组合在边界报错 | 部分完成 | v4 现有八字段由 `CompiledModel`/KV specs 派生，pipeline、predictor、autotune 共用 C3–C5 resolver，round08 整型规范化仍在；**复用已有验证**覆盖 schema、sidecar 往返和配置负例 | 问题 2 表明并发块缺 `prefill_seq_len`，现有同源检查无法发现两侧物理包络不同；v3 兼容边界需在修复时明确保持 |
| G5：确认根因级修复并补定向回归，不提交、不改写历史 | 部分完成 | 前八轮修复有实现和适用的复用证据；本轮未提交、未改代码，问题 1/3 有新探针与相反对照，问题 2/4 核对为 round09 未闭合项 | 问题 1 是历轮“只修块号/拷贝、未修回退状态”的同类未闭合，问题 3 是 round08“只修比例碰撞”的同类未闭合；本轮问题尚无修复与常驻回归 |

　　总体结论：当前实现不能按 G1–G5 整体验收通过。应先闭合抢占回退状态机，再统一静态 B prefill 的跨仓物理包络，并把 PIM 缓存键提升为完整 profile 签名；三项都需补常驻回归和反向合法路径对照，不能继续依赖既有 token 对拍、绑定层对账或单例缓存测试替代。

## 四、验证边界
| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 两仓 `git log/show/diff/status`、当前源码与 round01–09 review/implement 交叉核对 | 本次实际验证 | 覆盖指定 40 个提交及当前未提交改动；两仓 `git diff HEAD --check` 无错误；变更统计与 round08 台账一致，未见 round09 代码修复；历史过程文档旧表述未单独立项 | 编译器 `497d1e605c8573c20f33a65f6bc34ea27f7dc6ac` + 当前 round01–08 未提交修复；GeneSim `3e1259a3c550bf664c6303f8b79249369907853b` + 当前 round01–08 未提交修复 |
| 编译器内联状态探针：`_retain_victim → _sync_cached → _step`，影子不足/充足及普通重算对照 | 本次实际验证 | 影子不足后恢复仍 `valid_len=12/replay=8/recomputed=0`，下一 4-token 分块未调用 prefill/decode 而直接吞掉额度，对应问题 1；普通重算会复位并调用 `prefill(4)`，影子充足能建立并恢复快照，未误拒合法 retain | 编译器 `497d1e6` + 当前未提交修复；`env-pytorch.sh`，Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6；真实 worker 状态迁移与插桩调用观察，无真硬件 |
| GeneSim 双 GEMM 真实 `_execute_pipeline + PIMVPU` 假 trace 探针：tokens `(1,2)`、`(2,1)`、`(1,1)` | 本次实际验证 | `(1,2)` 两事件均 80，op1 应为 72；`(2,1)` 两事件均 72，op1 应为 80；两方向均只执行首个后端 trace 且对账未报错。`(1,1)` 两事件均 80，合法缓存对照成立，对应问题 3 | GeneSim `3e1259a` + 当前未提交修复；项目 `uv/.venv`，Python 3.12.3、PyYAML 6.0.3；真实调度与 PIM profile，假 trace 不是硬件测试 |
| round09 编译器包络绑定、GeneSim 合并/exact 绑定及真实 PIM 假 trace 探针 | 复用已有验证 | `B=2/Tq=4/T_max=16` 时编译器执行 `(2,16)`，GeneSim 合并与 profile 为 128 而物理包络为 320；exact 仍按单请求实际 Tq=4 得 51.75，对应问题 2 | `review-multi-batch-exact-20261126-round09.md` 验证边界；基线 `497d1e6/3e1259a` + round01–08 未提交修复。本轮逐行核对相关代码未变，环境同上述 PyTorch CPU 与 GeneSim `.venv` |
| 编译器 round08 修复后主链与定向测试；round05 preemption 定向组 | 复用已有验证 | round08 主链 48、定向 `23+9=32` 通过；`test_preemption` 13 项通过。它们不覆盖本轮影子耗尽后继续恢复、短 prefill 跨仓包络及同义注释缺口 | `implement-multi-batch-exact-20261126.md` 4.2、4.3、7.3、8；round08 基线 `497d1e6` + round01–08 修复。`vllm_worker.py` 自 round05 后未再改，preemption 证据仍适用；上述 PyTorch CPU 环境 |
| GeneSim round08 修复后主链与定向测试 | 复用已有验证 | 主链 `pipeline_execution=82`、`config_loader=40`、`compiler_placement=178`，定向 284 项，合计 584 项通过、失败 0；不覆盖本轮异单位 trace 缓存碰撞与物理 prefill 包络 | 同一实施记录 4.2、4.3、7.3、8；基线 `3e1259a` + round01–08 修复，与本轮相关代码一致；项目 `uv/run.sh` 环境 |
| 初始指定基线的编译器 16 项（118.44s）与 GeneSim 53+40+159 项 | 复用已有验证 | 编译器 16 通过，GeneSim 合计 252 通过；仅作为后续修复前起点，不替代当前工作区证据，也不覆盖本轮新发现 | 用户指定复用证据、设计文档第三节与 round01 报告；提交基线 `497d1e6/3e1259a`、当时无后续修复。代码随后变化，完成度采用 round08 修复后证据 |
| exact 路由/PP/EP/compact/WAR、窗口/KV/单段 cat、C1–C5 入口、删除开关及 M2 成员推进复核 | 仅核对实现但未执行 | 除本报告问题外未见新增偏差；三个已删环境开关在活代码中无存活引用，单段 cat 不进算子编译器，成员依赖和 transfer 逐真实请求推进；不据读码宣称相关测试通过 | 当前两仓源码、关键 `git show`、前九轮报告与实施台账；历史文档旧口径未立项，问题 4 仅指现行测试 docstring |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor `test_collect/test_dataset`、本轮问题修复后的常驻回归 | 仅核对实现但未执行 | 本轮均未执行；predictor 两个存量失败未归因于本范围提交；新发现尚待修复后补定向测试 | 遵守最小验证边界；未执行命令不写成验证通过，结论不外推到真硬件或全量回归 |

　　本轮新跑证据均为分钟级内联探针，没有重复执行修复方已跑且代码未变的测试，也没有以操作示例冒充实测结果。四项立项均有当前实现及本轮最小复现、适用的上一轮复现或现行文本证据；评审期间未修改两仓代码、测试或历史评审文件，唯一新增交付物为本报告。

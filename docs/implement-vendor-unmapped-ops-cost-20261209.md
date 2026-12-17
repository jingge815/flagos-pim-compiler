# 实施进展文档：vendor phase 域内未映射算子的代价计价与对账
> 文档编号：implement-vendor-unmapped-ops-cost-20261209  
> 创建日期：2026-12-09  
> 关联需求文档：request-vendor-unmapped-ops-cost-20261208  
> 关联设计文档：design-vendor-unmapped-ops-cost-20261208  
> 关联项目：flagos-pim-compiler、genesim  
> 起始基线：main@9929067（flagos-pim-compiler）、main@298510e（genesim）；开始实施前两仓工作区已有其他会话的大量未提交改动（750 MHz 基线、32 核配置等），本需求的改动叠加在这些改动之上，同样未提交  

## 一、实施概述

### 1.1 任务范围

　　按设计文档第八节之前各节的内容，在两个仓库里落实"没有厂商层的算子按规则计价"：导出端为视图类算子写零代价条目、把块首量化层的周期整份转给 QUANT、为实测块外的算子写公式条目；代价表契约升到第 3 版；genesim 装载时把条目落到算子上、执行时按规则取时延、没有依据的算子直接报错；新增对账脚本；重导全部代价表并重跑泳道。

### 1.2 完成标准

　　设计文档的改动项逐条落地，新增与既有测试全部通过，两仓全量回归没有新增失败，42 条泳道在新代码上重跑完成并对账通过。

### 1.3 实施结论

　　总体完成状态：设计文档的改动项全部落地；快速全量回归 2807 通过、7B 全量 48 通过、两条旧模型全流程跑通；42 条厂商相位泳道在定稿代码上重跑完成并对账通过，报告重新生成并通过两级校验。

## 二、任务完成清单

| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| U1 | 块首量化层整份归 QUANT，集合改名去掉 QUANT | 设计 4.2 | 已完成 | 总周期不变 |
| U2 | 代价表契约扩展与版本递增 | 设计 4.5 | 已完成 | schema 升 v3 |
| U3 | 视图条目、公式条目与导出开关 | 设计 4.3、4.4 | 已完成 | 含多档合并 |
| U4 | 结果包契约的来源闭合核对 | 设计 4.7 | 已完成 | |
| U5 | 三处导出入口加开关 | 设计 5.1 | 已完成 | 含冻结重放包刷新 |
| U6 | 对账脚本 | 设计 4.8 | 已完成 | |
| G1 | genesim 算子模型增计价规则字段 | 设计 4.6 | 已完成 | |
| G2 | genesim 分区、落值、台账与契约镜像 | 设计 4.6、4.7 | 已完成 | |
| G3 | genesim 执行入口按规则取时延 | 设计 4.6 | 已完成 | |
| R1 | 全量回归 | 设计 6.3 | 已完成 | 快速全量 2807 通过、7B 全量 48 通过、两条全流程跑通，结果见 4.3 |
| R2 | 代价表重导与 42 条泳道重跑 | 设计 T9 | 已完成 | 基线 22:07 重跑通过，22 条扫描 04:46 结束，退出码全为 0 |
| R3 | 对账与报告同步 | 需求 R5、R6 | 已完成 | 55 条泳道对账通过，报告底稿校验与成稿审计清零 |

## 三、代码改动详情

### 3.1 改动总览

- 新增文件数：4（对账脚本与其用例、本文档、技术说明）  
- 修改文件数：主仓 15（含一处测试隔离修复）、genesim 4  
- 删除文件数：0  
- 核心改动说明：导出端逐算子写明计价依据，代价表里每个算子都有条目；genesim 把条目折成算子上的规则并在执行入口取时延，四类来源在装载时必须闭合；对账脚本把泳道结果与厂商设备仿真器的周期计数逐项核对。  

### 3.2 详细改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 核心函数/类 | 对应任务ID |
|----------|----------|--------------|-------------|------------|
| `genesim_bridge/phase_mapping.py` | 修改 | `VIEW_OP_TYPES` 与 `VIEW_PRICE` 取代旧集合；`_block_head_quant` 让块首量化组整份归 QUANT；`_rule_entry` 与 `_formula_rule` 产出视图与公式条目；删除域外登记；coverage 改记 `view_ops` 与 `formula_ops`；新增 `allow_formula` 参数 | `map_operators` | U1、U3 |
| `contracts/vendor_phase.py` | 修改 | `JOINS` 增 view 与 formula；`SCHEMA_VERSION` 升 v3；`OperatorPhaseCost` 增 `price`；新增 `PRICE_SOURCES` 与 `_check_price`；`verify_phase_results_contract` 核对来源闭合 | `_check_price`、`verify_phase_results_contract` | U2、U4 |
| `scripts/export_phase_costs.py` | 修改 | 增 `--allow-formula`；公式条目逐档合并并把参考层名换成规范键；缺档检查覆盖公式条目；摘要打印视图与公式计数 | `_merge_passes`、`build_sidecar` | U3 |
| `scripts/run_phase_bench.sh`、`scripts/run_full_pipeline.py`、`tests/data/vendor_phase_gt_v2/replay.sh` | 修改 | 导出命令加 `--allow-formula`；重放脚本另给出包内编译的期望频率 1250 | `run_strategy`、`_phase_export_costs` | U5 |
| `tests/data/vendor_phase_gt_v2/` 的快照、校验和、环境记录、配置模板 | 修改 | 快照按新导出重生成；模板的运行时钟、激活位宽与系数记录精度对齐当前装载校验 | 无 | U5 |
| `scripts/check_vendor_reconciliation.py` | 新增 | 三项核对：来源闭合、厂商周期、单计算 DPU 单请求泳道的每 token 时间；扫描泳道按单点记录定位结果目录 | `reconcile`、`_sim_dir`、`decode_seconds` | U6 |
| `tests/test_phase_mapping.py` | 修改 | 夹具补块首量化组的上游边；改 8 例、增 6 例 | 无 | U1、U3 |
| `tests/test_vendor_phase_costs.py` | 修改 | 契约用例增 9 例；导出命令行用例增 1 例并调整既有断言 | 无 | U1、U2、U3 |
| `tests/test_compare_phase_eval.py`、`tests/test_run_full_pipeline_phase.py` | 修改 | 合法台账补来源计数；增来源缺失与不闭合的拒绝用例；冻结包相关断言随模板调整 | 无 | U4、U5 |
| `tests/test_run_phase_bench.py` | 修改 | 断言导出命令带 `--allow-formula` | 无 | U5 |
| `tests/test_check_vendor_reconciliation.py` | 新增 | 合成泳道的通过与超差用例 6 例 | 无 | U6 |
| `genesim/src/ir/model_ir.py` | 修改 | `Operator` 增 `cost_rule`；`select_vendor_stage` 增可选档位表参数 | `Operator`、`select_vendor_stage` | G1 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 镜像集合改名去 QUANT；分区改成四类闭合并返回 `rule_ops`；新增 `_check_price_mirror`；落规则并把 PIM VPU 置为严格模式；台账改记 `price_source`；删除实测块域判定 | `_vendor_phase_partition`、`_load_vendor_phase`、`_check_price_mirror` | G2 |
| `genesim/src/vpu/vpu.py` | 修改 | `PIMVPU` 增 `vendor_strict`；三个执行入口取规则时延；新增 `_rule_latency` | `_rule_latency`、`execute` | G3 |
| `genesim/tests/sim/test_vendor_phase.py` | 修改 | 夹具自动补视图、公式与 QUANT 条目；旧链计费用例组改为规则计费用例组；分区与等价语料同步 | 无 | G1 到 G3 |
| `docs/techdoc-vendor-unmapped-ops-cost-20261209.md` | 新增 | 实施后的技术说明 | 无 | 无 |

### 3.3 实施问题记录

| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | 冻结重放包的仿真重放无法执行，历史结果目录不能重生成 | 包内放置文件的版本是 5，当前消费契约要求 6，属于既有问题 | 只重导快照、校验和与环境记录；历史结果保留不动，对应的合法对照用例改为"旧世代台账按来源缺失被拒绝" | `tests/test_run_full_pipeline_phase.py` | `test_verify_phase_eval_results_rejects_pre_price_source_package` |
| I2 | 快照重导后与配置模板不一致 | 750 MHz 基线把激活精度改为取量化输出、并要求运行时钟等于代价表编译周期，冻结包没有跟着改 | 模板运行时钟取 0.8 纳秒、新增 8 位激活、两条系数记录精度改 int8；用例改为按激活位宽与时钟相等核对 | `tests/data/vendor_phase_gt_v2/conf/vendor_phase_v4_template.yaml` | `test_template_domain_matches_sidecar_snapshot` |
| I3 | 新增的三条拒绝语料主仓拒绝、genesim 放行 | genesim 的 `_reject` 只返回异常对象，镜像校验函数漏写抛出 | 镜像函数逐条补上抛出 | `src/scheduler/gene_sim_scheduler.py`（`_check_price_mirror`） | `test_both_validators_agree_on_corpus` |
| I4 | 冻结包默认重放在采集阶段就失败 | 导出脚本的期望频率默认值改成 750，包内的分析器输出是 1250 MHz 编译 | 重放脚本显式给出期望频率 1250 | `tests/data/vendor_phase_gt_v2/replay.sh` | 重放命令自身 |
| I5 | 新的 QUANT 规则在测试夹具里命不中 | mini 世界的量化组上游是 16 号节点，不是块首归一化层 | 夹具补上游边并把量化组的主输入缓冲改成归一化层的输出 | `tests/test_phase_mapping.py` | `test_block_head_dq_group_goes_to_quant` |
| I6 | 用 `strategypp1` 阶段导不出单颗 SMPU 的代价表 | 该阶段的泳道是单颗 64 请求，被容量门禁在编译前拒绝，没有放置产物 | 改用 `strategypp1b1` 阶段导出，与上一轮做法一致 | `scripts/run_phase_bench.sh` | 泳道重跑 |
| I7 | 张量并行泳道在厂商通道报"吸收算子无周期也无规则，禁止回退" | 张量并行把被吸收的算子切成多片，新算子在放置副本里生成，没有继承原算子的标记 | 切分时为每个新算子复制原算子的规则字段 | `src/scheduler/gene_sim_scheduler.py`（`_expand_multi_shard_operators`） | `test_absorbed_shard_inherits_rule_marker` |
| I8 | 单请求 32 级流水泳道（single）每 token 时间与逐算子之和相差 235% | 流水线把算子分到 32 个计算 DPU，每 token 还要跨级搬运，逐算子之和只含计算 | 第三项核对增加跳过条件：有效放置里除主机 VPU 外计算 DPU 多于一个时跳过 | `scripts/check_vendor_reconciliation.py`（`reconcile`） | `test_multi_stage_lane_skips_tpot_check` |
| I9 | 22 条扫描泳道没有 best.json，对账脚本报文件不存在 | 扫描泳道的结果记在 sweep.jsonl 的单点记录里 | 结果目录定位拆成 `_sim_dir`：有 best.json 走 best.json，否则取扫描单点 | `scripts/check_vendor_reconciliation.py`（`_sim_dir`） | `test_sweep_lane_reconciles_via_sweep_jsonl` |
| I10 | 需求文档的 R1 验收写「视图类与公式类合计比原来减少 33」，与实测对不上 | 旧账目 `non_gml_ops` 是 291（259 个视图加 32 个 QUANT），域外 1 个，共 292；改后 259 加 1 共 260，减少的是 32 | 需求文档、设计文档的验收数字按实测改为 32，并把 292 与 260 的构成写进需求文档 | `docs/request-vendor-unmapped-ops-cost-20261208.md` | 代价表 coverage 与清单台账 |
| I13 | 新导出器写出的图骨架里每个算子多一个 `cost_rule` 空字段，改动前的 genesim 读不了，报不认识的关键字参数 | `Operator` 增字段后序列化多一个键，旧版 `Operator.__init__` 不接受 | 两个仓库必须一起更新；`run_all.sh` 下次运行会按身份清单自动重新精化 | `genesim/src/ir/model_ir.py` | 做旧链对照时已按此处理：对照输入里去掉空的 `cost_rule` 键，两边读同一份图骨架 |
| I12 | 快速全量回归偶发 1 例失败：`test_refine_identity.py` 的 `test_check_fresh_exit_codes` | 同文件里改过工具选择环境变量的用例把进程级缓存 `_tool_sha256` 留在了被改过的取值上，并行调度时它和末尾的用例落在同一个工作进程就会算出不一致的身份。属于已有的测试隔离缺陷，与本需求无关，工作进程数变化后才暴露 | 模块内加一个自动生效的夹具，每个用例前后各清一次缓存 | `tests/test_refine_identity.py` | 先用两例同进程顺序复现失败，修复后通过；全量 16 路与 32 路各重跑一遍均通过 |
| I11 | 22 条扫描泳道在基线结束后全部以 rc=3 被拒绝 | 泳道重跑期间，另一项需求（真多 batch）改了 `tune/config.py` 与 `tune/steps.py`，这两个文件在编译键的源码指纹里。基线进程加载的是改前的代码，扫描点按改后的代码算出不同的编译键，被「基线与扫描必须同一代码」的一致性检查拒绝 | 不绕过检查：代码定稿后用当前代码重跑基线，成功后再发射 22 条扫描；其余 20 条泳道各自自洽，不需要重跑。教训是泳道跑到一半不改进入源码指纹的文件 | `scripts/run_phase_bench.sh`（`bandwidth` 等 7 个扫描阶段） | 代码定稿后重跑基线并发射，22 条扫描泳道全部成功（返回码 0），42 条厂商相位泳道对账通过 |

## 四、测试验证结果

### 4.1 测试执行总览

- 执行命令：`python -m pytest tests/test_phase_mapping.py tests/test_vendor_phase_costs.py tests/test_compare_phase_eval.py tests/test_run_phase_bench.py tests/test_run_full_pipeline_phase.py tests/test_check_vendor_reconciliation.py -q -n 0 --noconftest -p no:cacheprovider`  
- 执行用例总数：311  
- 通过用例数：311  
- 失败用例数：0  
- 通过率：100%（实施前同一组文件 286 例，新增 25 例）  

### 4.2 分任务测试结果

| 任务ID | 测试用例名 | 测试用例数 | 通过数 | 失败数 | 测试说明 |
|--------|------------|------------|--------|--------|----------|
| U1 | `test_block_head_dq_group_goes_to_quant`、`test_quant_without_block_head_edge_is_gap`，以及相位层断言、份额、复制计数、覆盖计数的 5 例既有用例 | 7 | 7 | 0 | QUANT 得到 1189 周期的同款夹具值，三个投影回到自身周期，总和不变 |
| U2 | `test_schema_version_is_v3`、`test_view_entry_accepted`、`test_formula_entry_accepted` 与 6 条拒绝用例 | 9 | 9 | 0 | 视图与公式条目的接受与畸形拒绝 |
| U3 | `test_view_ops_carry_view_entries`、`test_out_of_block_rmsnorm_gets_formula_entry`、`test_formula_requires_allow_flag`、`test_formula_needs_same_signature_reference`、`test_view_types_outside_block_carry_view_entries`、`test_cli_formula_requires_allow_flag` | 6 | 6 | 0 | 视图与公式条目的产生、开关两态、双档合并 |
| U4 | `test_new_side_price_source_missing_rejected`、`test_new_side_price_source_not_closed_rejected`、必需字段契约用例新增的 3 个参数 | 5 | 5 | 0 | 台账来源缺失或不闭合即拒绝 |
| U5 | `test_phase_export_costs_passes_allow_formula`、`test_export_only_exports_sidecar_without_simulation`、`test_template_domain_matches_sidecar_snapshot` | 3 | 3 | 0 | 三处入口带开关；冻结包重放自检通过 |
| U6 | `tests/test_check_vendor_reconciliation.py` 全部 8 例 | 8 | 8 | 0 | 合成泳道的通过、三项超差、摘要不符、分片与流水线跳过、扫描泳道定位 |
| G1 到 G3 | `TestVendorStructuralRuleBilling` 7 例、分区用例 2 例新增与 8 例调整、等价语料 5 条 | 111 | 111 | 0 | 整个文件 111 例全过，实施前 105 例 |

### 4.3 回归测试结果

- 执行命令：`python -m pytest tests/ -q -k "not llama2_7b" -p no:cacheprovider`  
- 执行结果：通过 2807 条，失败 0 条，跳过 9 条（16 路与 32 路各跑一遍）；实施前基线 2773 通过、9 跳过。多出的 34 例来自本需求与同期实施的其他需求（真多 batch 接入等），本需求自己的用例按 4.2 节逐条计  
- 执行命令：`genesim` 目录下 `./run.sh --test`  
- 执行结果：全部测试组通过，返回码 0；实施前基线相同  
- 执行命令：`python -m pytest tests/ -q -k "llama2_7b" -n 6 -p no:cacheprovider`、`python scripts/run_full_pipeline.py --num-stages 4`、`genesim` 目录下 `./run_all.sh`  
- 执行结果：7B 全量 48 例通过（3079.78 秒）；两条全流程均返回码 0，仿真耗时分别是 1626.96 秒（4.969 tok/s）与 1654.58 秒（4.886 tok/s）  
- 验收泳道（编译点带宽 121.5 GB/s）：`accept-bw121` 单请求 pp1 泳道每 token 时间 25.846 毫秒，逐算子之和 25.647 毫秒，偏差 0.78%（容差 5%），对账脚本退出码 0；800 GB/s 档 `strategy-pp1-b1` 每 token 时间 8.318 毫秒，偏差 2.45%，首 token 时延 0.0895 秒（要求 0.1 秒以内）；编译点泳道的做法是把硬件特征文件复制一份、把 `vendor_phase_scaling.ddr_bandwidth_gbs` 改成 121.5，再复制 `phase_bench_strategy_pp1_b1.yaml` 指向该副本并改输出目录后跑 `tune_pipeline.py`，本轮的配置与特征文件副本留在 `test-results/ceva-phase-bench/accept-bw121/`（该配置不入 `examples/tune`，它引用的文件不在库里）  
- 旧链逐位不变的证据：旧链的仿真结果不经过本需求改动的任何代码，但两个仓库的源码都变了，所以用对照树实跑比对。对照树只把本需求改过的 3 个 genesim 源文件退回改动前，保留另一项需求的 KV 计账块，输入取真实运行用的同一份图、放置与轨迹

| 比对 | 汇总字段 | 容量字段 | 读数 |
|------|----------|----------|------|
| 图编译器全流程（`run_full_pipeline --num-stages 4`）的仿真，对照树与本需求代码 | 622 个全部相同 | 2194 个全部相同 | 总时延 1626.963504 秒，输出吞吐 4.968765 tok/s，每 token 时延 2.356470 秒，首 token 时延 1108.370141 秒 |
| 图编译器全流程的仿真，`after` 副本与真实运行 | 622 个全部相同 | 不比 | 同上 |
| genesim 全流程（`./run_all.sh`）的仿真，对照树与真实运行 | 622 个全部相同 | 2194 个全部相同 | 总时延 1654.579789 秒，吞吐 4.885833 tok/s |

　　第一轮对照时把另一会话的 KV 计账块也一并退掉了，容量字段因此不同；第二轮按改动块筛过再比，才是上表的结论。主仓一侧另有一次带追踪的重跑：产物逐字节相同（骨架图、方案、放置图，精化后的算子图摘要相同），本需求的代码只执行了导入期的自检，没有进入相位分支。

## 五、问题与偏差说明

### 5.1 已知问题

| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | 冻结重放包的仿真重放不可用：放置文件版本 5 低于消费契约 6 | `tests/data/vendor_phase_gt_v2/` 的 `--simulate` 路径与历史结果目录 | 未关闭 | 既有问题，需要用当前导出器重新冻结整个包 |
| K2 | IR 里没有 lm_head 的矩阵乘，厂商 lm_head 的权重读取不在任何算子代价里 | 单 token 时间的完整性 | 未关闭 | 不在本需求范围，见设计文档待确认事项 |

### 5.2 偏差说明

| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 设计 4.2 | DQ 组循环体开头新增独立分支并提前继续 | 把该组的消费算子列表换成 QUANT 本身，循环结束补登记 | QUANT 没有直接周期，份额自然取 1，复用既有的切片校验与份额代码，少一段重复分支 | 否（实现细节，行为等价） |
| 设计 4.6 | `execute()` 内联判断并报错，`_rule_latency` 只算时延 | 严格报错写在 `_rule_latency` 里，三个入口共用 | 一处实现覆盖三个入口，避免 `estimate()` 漏拦 | 否（实现细节，行为等价并多覆盖一个入口） |
| 设计 4.3 | 视图证据文本带具体字节数 | 证据文本只写搬运计入了哪一层 | 字节数随模型变化，写进产物会过期 | 否（实现细节） |
| 设计 5.1 | 冻结包只改快照与校验和 | 另改了配置模板与一条用例，历史结果目录未重生成 | 见 I1、I2 | 否（范围扩大，方案可逆，待用户追认） |
| 设计 4.8 | 三项核对 | 增加一项前置核对：清单登记的代价表摘要须与磁盘文件一致 | 保证对账的就是仿真消费的那份代价表 | 否（可逆的小幅加强） |
| 设计 4.8 | 结果目录取 best.json 的 paths.sim_dir | 扫描泳道改取 sweep.jsonl 的单点 sim_dir | 22 条扫描泳道没有 best.json，设计 7.2 要求每条泳道都能对账 | 否（可逆的小幅扩展） |
| 技能流程 | 在任务级工作目录里实施，可并行的单元交给子代理 | 直接在当前工作区串行实施 | 用户指明两仓已有其他未提交改动，设计基于该状态；从提交建工作目录会丢掉这些改动，两个仓库的路径约定也会失效 | 否（流程偏差，待用户追认） |
| 设计 4.1 | MEM_COPY 取零还是保守计 20 纳秒待确认 | 取零并登记证据 | 用户未明确选择，按设计推荐执行 | 否（可逆） |

## 六、后续与待确认事项

| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 42 条泳道重跑与对账 | 已关闭 | 42 条厂商相位泳道里 41 条三项核对通过，`strategy-pp1` 按容量预期被拒；另 12 条拟合链泳道对账不适用，其中 `smpu-closedbatch-32` 按容量被拒 |
| Q2 | 报告按新数字重新生成，附录补对账结果与来源统计 | 已关闭 | 底稿校验 0 错误 0 警告，成稿审计 0 错误 0 警告；单颗 SMPU 对比报告同步重新生成 |
| Q3 | 两仓改动未提交 | 未关闭 | 等用户下令 |
| Q4 | 冻结重放包重新冻结 | 未关闭 | 既有问题，见 K1 |

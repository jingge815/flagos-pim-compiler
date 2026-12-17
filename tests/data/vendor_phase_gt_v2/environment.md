# vendor phase 双档冻结基准：环境记录（生成于 2026-11-28，round05 问题8）

单档 GT 已随评测证据归档到仓库外（evidence-archive/20261205）；本包自 2026-12-05
起作为测试夹具位于 `tests/data/vendor_phase_gt_v2/`（含 replay-results/），是当前终态
（schema v2 双档 sidecar + v4 形状匹配负载）的最小重放单元，第三人在新鲜
检出上即可复现当前结论。

## 数据来源（只读区，未做任何写入）

| 资产 | 来源 | 说明 |
| --- | --- | --- |
| bundle/ | /data/fjg/ceva/bundles/ours_20261126 | 我方 gml bundle（decode+prompt+lm_head 全图）；精简副本只保留 decode/prompt block_0 两个图条目与身份字段 |
| raw_profilers/（decode 档） | /data/fjg/ceva/env/gc_w13/python/raw_profilers/profile_relay2gml_graph_26-11-072249_4115628_129527279253312.json | 厂商 GC+L2A 对 decode 图（Tq=1、kv_slots=1024）编译运行的 profile JSON（M1，422 层） |
| logs/（decode 档） | /data/fjg/ceva/env/gc_w13/python/logs/cdnn_net_logger_26_07_22_43_130915/main.log | 同次运行日志（M3） |
| raw_profilers/（prefill 档） | /data/fjg/ceva/env/gc_w13/python/raw_profilers/profile_relay2gml_graph_28-11-091904_4022773_133633322034496.json | 厂商 GC+L2A 对 prompt 图（Tq=1024）编译运行的 profile JSON（M1，422 层） |
| logs/（prefill 档） | /data/fjg/ceva/env/gc_w13/python/logs/cdnn_net_logger_28_09_18_00_458925/main.log | 同次运行日志（M3） |
| snapshot/llama2_7b_vendor_phase.json | genesim/models/llama2_7b_vendor_phase.json | v2 双档 sidecar（844 层；结构化引用、形状身份、逐算子 pimir 绑定） |
| inputs/llama2_7b_pimir.ir | genesim/models/llama2_7b_pimir.ir | 重放消费的精化 IR（sha256 003b0f8f96cc…，与 v4 run_manifest 一致） |
| inputs/llama2_7b_tp16_pp4_placement.json | genesim/models/llama2_7b_tp16_pp4_placement.json | 重放消费的放置 sidecar（sha256 4a87c76b2193…，含逐算子 pimir 摘要） |
| traces/vendor_shape_matched_v4.json | genesim/traces/vendor_shape_matched_v4.json | v4 形状匹配负载（2 prefill Tq=1024 + 2 decode-only，8 步 decode） |
| conf/vendor_phase_v4_template.yaml | 模板整体结构源自 v4 run_manifest 的 resolved_config；链路段自 round06 起由当前 `conf/ceva_64core_4e.yaml` 重新生成 | 生效配置模板：`@GT@`/`@OUT@` 占位符由 replay.sh 展开；vendor_phase_file、双档设备系数、trace/IR/放置路径全部指向包内。round05 曾整体复制 v4 清单（五条链路缺 `is_full_duplex` 被补成全双工，16.290/126.830/1.105 即该口径），round06 起链路语义与当前基础 conf 消费者级等价（半双工，12.938/159.689/1.391） |

## 确定性前提

- M3 首部声明 `PYTHONHASHSEED: 0`（采集器证据链校验强制检查），两档同款。
- 同一组输入重跑 `scripts/export_phase_costs.py --self-check` 与快照逐字节一致
  （2026-11-28 实测，含 round05 形状签名映射器）。
- 硬件配置快照（两档 M1 configuration 相同）：frequency=1250、engine_count=4、
  L1 1MB、L2 8MB、DDR 162 B/cycle、weight_bit_count=8（异频/异规格被契约拒绝）。
- 设备对齐系数（conf 模板）：decode 0.56442、prefill 2.84636；round11 起为带标定身份的记录，round12 起身份闭合升级（绑定标定形状 Tq=1/1024、4×8k 硬件、结构化负载口径、M1 内容摘要=包内两档 profile 的 sha256 与设备计数证据文件 /data/fjg/ceva/runs/merged_ceva_20261115/run/performance_counters.txt——装载层与 sidecar 活跃档位逐项核对，analyzer_cycles 等于该档 phase 总量、device_cycles 可由证据文件重算，数值不变）。证据文件在厂商工作区（只读区），重放机须可读该路径，否则须显式置空系数。

## 关键数值（当前口径）

- sidecar：844 层（decode 422 + prefill 422）、映射 204（block_0）、复制 6324、
  absorbed 32、non-gml 291、gaps 0、out_of_domain 1。
- 仿真（`--simulate` 重放，退出码 0，round06 半双工模板）：total_time_s =
  12.938、全词元吞吐 159.689 tokens/s（processed_tokens=2066，其中 prefill
  词元 2050）、输出词元吞吐 1.391 tokens/s（模型预测口径，
  `result_maturity=model_prediction`）。旧 16.290/126.830/1.105 是全双工
  历史口径：round05 的 conf 模板复制了 v4 历史清单，五条链路缺
  `is_full_duplex` 键被 `CommLink.from_dict` 补成全双工；round06 起模板
  链路改由当前 4e 基础 conf 重新生成（消费者级等价有测试钉住）。
- 当前 phase 域只有 v4 单点，六类扫描矩阵与上百 tokens/s 互证仍是数据缺口
  （见 implement-phase-op-eval Q10），本包只证明该单点可重放。

## 边界

- 精简 bundle 不再进厂商脚本（run_all.sh/compile_gml.py 拒绝消费它，仅采集器读取）。
- 原包 bundle.json 摘要见 SHA256SUMS 末行，供外部核对原包身份。
- `--simulate` 的重放输出目录可配置（缺省仓库根 test-results/replay/ 下，不进版本库），
  不依赖 /tmp 或 genesim/models、genesim/traces 的被忽略文件。

## 快照版本记录

- 2026-11-28（round05）：首建。schema v2 双档 + 形状签名映射器（round05
  问题3）下的重导快照；重放要求 sidecar 与快照逐字节一致。
- 2026-11-28（round06）：conf 模板链路段由当前 4e 基础 conf 重新生成
  （半双工），`--simulate` 基线更新为 12.938/159.689/1.391。
- 2026-11-28（round07）：映射形状证据升级为全部输入+输出缓冲比对
  （真实数据零行为变化，重放仍逐字节一致）；环境记录模板来源行按
  round06 实际生成口径订正。
- 2026-11-28（round08）：映射侧统一形状身份验证器（直接 join/RoPE 份额
  归属/复制锚定共用，新增输入数量对厂商图入边数核对、rope/mask 常量表
  边豁免）与 genesim 装载端覆盖完整分区；两者对真实数据零行为变化，
  重放仍逐字节一致（本轮同时补记 round07 改文后未更新的本文件摘要）。
- 2026-11-29（round11）：conf 模板设备系数升级为带标定身份记录（round11 问题2，与 4e 基础 conf 同源同值、数值不变），SHA256SUMS 同步；映射侧 DQ 证据链闭合（缺 gml original_shape/M1 主输出证据即 gaps）对合法数据零行为变化。
- 2026-11-29（round12）：conf 模板设备系数身份闭合升级（round12 问题2：m1_sha256 绑定包内两档 profile 摘要、workload 结构化、device_counters 绑定厂商工作区证据文件，数值不变），SHA256SUMS 同步；导出 CLI 重放分支补上非空 gaps 门禁（合法快照零行为变化）。
- 2026-11-29（round14）：conf 模板 parameter_sources 全部 38 条与当前 4e 基础 conf 逐字对齐（round14 问题6：五条拟合系数的样本数 6018/6018 订正为 calib_report 实际值 6020/6016，comm_config.links 证据文本与两条 device_factor 状态行同步当前口径），链路段/设备系数记录/周期表数值不变，SHA256SUMS 同步。
- 2026-12-05：包从 test-results/ 迁至 tests/data/vendor_phase_gt_v2/ 作为测试夹具随代码提交（replay-results/ 一并入库）；replay.sh 仓库根推导改向上三层、缺省输出目录移到仓库根 test-results/replay/；SHA256SUMS 同步两行。快照 sidecar 的 provenance 中 7 处包路径随迁移由 test-results/ 改为 tests/data/，已按新位置重导并同步 SHA256SUMS；映射与代价数值逐项不变（844 层、204 映射、6324 复制、gaps 0）。
- 2026-12-09（vendor-unmapped-ops-cost）：schema 升 v3 后重导快照（QUANT 整份接收块首量化层：映射 205、复制 6355；259 个视图类算子带 view 条目；末尾 RMSNORM 带公式条目，由 `--allow-formula` 放行；gaps 0）。激活精度改取 DQ 的 `output_buffer_dtype`（int8）。conf 模板同步当前装载校验：运行时钟取 sidecar 编译周期 0.8 ns、新增 `ceva.activation_bits: 8`、两条设备系数记录的形状精度改 int8（系数数值不变）。replay.sh 显式给出 `--expected-frequency-mhz 1250`（包内 M1 是 1250 MHz 编译）。replay-results/ 仍是 2026-12-05 的历史产物：其放置 sidecar 是 schema v5，低于当前消费契约 v6，`--simulate` 暂不能重放；它的台账没有 price_source，结果包契约按来源缺失拒绝。SHA256SUMS 同步四行（快照、模板、replay.sh、本文件）。

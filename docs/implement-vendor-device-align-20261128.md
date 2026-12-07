# 实施文档：vendor phase 通道设备对齐修复（P1–P4）

> 文档编号：implement-vendor-device-align-20261128
> 创建日期：2026-11-28
> 关联文档：request/design/implement/techdoc-phase-op-eval-2026112*
> 关联仓库：genesim（fjg-dev，未提交）、flagos-pim-compiler（main，未提交）；FlagTree 零改动
> 触发：对新链路（vendor phase sidecar）用 CEVA 已有数据做的离线对账发现四项偏差，本文记录定位与修复

## 一、对账发现（全部用既有数据，零 CEVA 运行）

对账基线：`test-results/vendor_phase_gt/compare/new_chain/`（phase-op-eval 收尾产物）、
`models/llama2_7b_vendor_phase.json`、M1 分析器 profile（gc_w13 26-11 decode / 28-11 prompt）、
设备级 `merged_ceva_20261115/run/performance_counters.txt`（我方 bundle 的设备仿真，判定 PASS）。

| 编号 | 发现 | 证据 |
| --- | --- | --- |
| P1 | 291 个 non_gml 结构算子走旧链路启发式，40.3s（每遍历 ~26ms）与整个实测模型计算量等重；QUANT 与已并入消费算子黑盒的 DQ 相位语义重复 | 60 分片 PU busy 26.65s vs 预测 27.72s（精确生效）；4 leader 多出 40.3s 全部来自这批算子；设备侧 422 层无这些 op_type、激活不出 L2（bytes_to_DDR=16KB/pass） |
| P2 | L2A 分析器逐层串行和 vs 设备实测：decode 高 1.77×、prefill 低 2.85× | 设备十步 decode 均值 18,846,471.6 cyc vs 分析和 33,390,656；prompt 971,130,435 vs 341,183,104 |
| P3 | prefill 执行按 decode 档计费（黑盒固定值不随 Tq 缩放） | 设备 prompt 74.7M cyc/token vs decode 18.8M/token；sidecar 仅有 decode 档（bundle 只编了 decode 图） |
| P4 | 端到端被通信/编排模型主导；DPU 间链路参数无设备级数据 | comm 队列等待聚合 28,379s、efficiency 0.24%；设备参考是单设备仿真（无 DPU 间通信）；调度循环排查无缺陷（阻塞复查完备、pair 占端口仅 ~12s） |

## 二、修复内容

### P1 结构性算子归零（genesim）
`GeneSimScheduler._VENDOR_ZERO_BILL_OP_TYPES = {SPLIT, MEM_COPY, QUANT, RESHAPE, TRANSPOSE, CONCAT, GATHER}`；
vendor 通道生效时 `_zero_bill_structural_ops` 给未覆盖白名单算子落零值 decode 档（走查表路径返回 0，
TP 折算继承仍为零）；图域外真算子（op6850 RMSNORM）保持旧链路；台账计 `zero_billed_structural_ops`。

### P2 设备对齐系数（genesim）
`scheduler.vendor_device_factors`（stage→乘子，可为 >1，非法值拒绝，空表=不校正）：decode 0.56442、
prefill 2.84636，落值时乘在 engine/dma 上（与 TP 折算可交换）；conf + parameter_sources
（origin=ceva_measured，证据指 performance_counters.txt）+ contracts/profiles 镜像。

### P3 prefill 补档（两仓）
厂商编译 `prompt/model_layers_0_prompt_v2`（ours_20261126 同源 bundle，1783s 成功）→ prompt 图 seq=1024，
分析器 10,661,972 cyc/块；`export_phase_costs.py` 支持重复 `--profile-json/--main-log` 多档合并
（vendor_phases 按 `<stage>/层名` 隔离、operators 合并 stages、coverage.stages_present、
provenance.staged_profiles；单档路径逐字节不变，GT 重放仍通过）；genesim `vendor_stage(query_tokens)`
按运行时首输入首维选档（Tq>1→prefill，decode 兜底；IR 中仅有的 32 个静态首维算子全是已归零的 SPLIT）。

### P4 通信/编排（实测校准 + 登记边界）
两动作：(1) HOST↔PIM 链路带宽 64→**32 GB/s**——原始需求"和厂商对齐关键信息"第 2 条客户实测
"Host 访问 PIM 实测带宽仅三十多 GB/s"，旧值 64 GB/s 为无依据假设；parameter_sources origin 改
customer 并镜像 contracts。(2) DPU 间直连参数（128 GB/s、100ns relay）无设备级数据可校准——登记
对账结论与厂商咨询优先级；算子级对齐后（P2+P3），端到端残余差距即部署开销，量化见下。

## 三、验证结果（test-results/vendor_fix_validation/，P1+P2+P3 全生效）

| 指标 | 旧链路 | 修复前新链路 | 修复后 | 预测/设备参考 |
| --- | --- | --- | --- | --- |
| total_time_s | 813.2 | 130.1 | **54.1** | — |
| tokens/s | 9.9 | 62.1 | **149.3** | — |
| TPOT 均值 | — | 286ms | **74.8ms** | 设备单流 15.1ms（差值=多 DPU 部署开销，P4 域） |
| PIM busy 聚合 | 5591 | 80.85 | **31.65** | 预测 30.6+旧链路残留≈31.6 ✓ |
| decode 每遍历 PIM 工作 | — | 26.71ms | **15.077ms** | 设备实测均值 15.077ms（构造性一致） |

台账：cost_source=vendor_phase、gaps=0、stage_fallbacks=0、zero_billed=289、device_factors 双档生效、
执行图 11236 算子中 10657 携带 vendor 字段（10368 实测 + 289 归零）。
守恒链：sidecar Σengine decode=33,390,656=32×M1、prefill=341,183,104=32×M1_prompt，逐值精确。

## 四、测试

genesim 受影响面 739 passed（test_vendor_phase 50 例含新增 12：结构性归零 5 + 设备系数 3 + 档位选择 4）；
pim-compiler 快速回归 2298 passed（含新增 test_cli_merges_two_stages）；GT 冻结重放逐字节一致。

## 五、链路校准后的 v2 端到端（vendor_fix_validation_v2/）

HOST↔PIM 32 GB/s（客户实测）生效后：total 79.8s、101.4 tok/s、TPOT 88.4ms、TTFT 59.5s、
communication_time 68.9→102.1s；**PIM busy 31.65s 与 v1 逐位相同**——证明算子计费域与通信域
彻底解耦（链路校准不污染已对齐的算子代价）。多 DPU 部署的真实代价高于 64 GB/s 假设口径，
v1（64 GB/s 假设）与 v2（32 GB/s 实测）构成端到端区间的两个边界档。

## 六、遗留

- P4 的 DPU 间参数校准需多 DPU 设备数据（列厂商咨询最高优先级）；单设备参考下 TPOT 残余 5× 差距即该域
- prompt 图档位为 seq=1024 固定形状，超长 prompt 的分块执行语义未单独验证
- prefill 系数（2.85>1）说明分析器对大张量偏乐观，厂商确认前按设备比值执行

## 七、round03 修订（2026-11-28，评审 review-phase-op-eval-20261128-round03）

本文 P1–P4 四项修复经 round03 评审后有四点被判定超出设计或口径错误，已按根因修正（详见 implement-phase-op-eval-20261125.md 第 7.1 节 round03 各行）：

- **P1 结构性归零已撤销**：按类型白名单清零（289 个算子）被判定为「没有独立层≠零成本」，恢复设计 4.2 的旧链路计费+台账单列；逐类厂商归属证据（Q8）确认前不再清零。本文第三节「zero_billed=289」与「PIM busy 31.65s」相关数字随之废止。
- **P3 双档合并的引用契约已补齐**：vendor_layers 与 vendor_phases 同用 `<stage>/<层名>` 规范键、schema 校验引用闭合与异频拒绝、真实 sidecar 已重导（68,096 条引用 0 悬空）；主入口（run_full_pipeline）round03 起默认编 decode+prompt 双图。
- **P4 带宽单位已修正**：32 GB/s 误填进 Gbit/s 字段（实际生效 4 GB/s），4e/1e 画像与 conf 统一改为 256.0 Gbit/s；v2 的 101.354 tokens/s 因该错误废止。
- **当前口径复测 v3**：双档 sidecar+256 Gbit/s 链路+结构算子旧链路计费下 total 71.880s、全词元 112.466 tokens/s、stage_fallbacks=0（见 implement-phase-op-eval 4.3.5；v1/v2 仅作演进记录）。

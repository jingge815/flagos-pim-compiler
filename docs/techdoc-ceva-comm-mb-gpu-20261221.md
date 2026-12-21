# 技术文档：CEVA 通信代价纠正与单颗 SMPU 真多 batch 评测
> 文档编号：techdoc-ceva-comm-mb-gpu-20261221  
> 创建日期：2026-12-21  
> 关联文档：request-ceva-comm-mb-gpu-20261218、design-ceva-comm-mb-gpu-20261218、implement-ceva-comm-mb-gpu-20261218、review-ceva-comm-mb-gpu-20261219-round01 至 round03、review-ceva-comm-mb-gpu-20261220-round04 至 round06、comm-accounting-fix-20261218、vendor-closed-batch-20261218、gpu-vs-ceva-llama2-7b-perf-diff-20261220、proofread-ceva-comm-mb-gpu-20261220  
> 关联项目：flagos-pim-compiler、genesim、CEVA 评测技能  
> 代码基线：flagos-pim-compiler main@c48ac62（含未提交改动）；genesim fjg-dev@8330790（含未提交改动）  
> 核心目标：纠正 CEVA 模拟器的通信代价模型并按新账本重跑报告，同时补齐单颗 SMPU 厂商链真多 batch 评测并固化到技能与交付文档。  

## 一、概述
### 1.1 背景与问题
　　本需求的核心目标是纠正 CEVA 模拟器的通信计费，使 CEVA 执行单元 SMPU 的账本按甲方给定拓扑与真实传输关系计价，并补齐单颗 SMPU 厂商链真多 batch 评测；SMPU 在模拟器里也称为 DPU。真多 batch 指把 G 条等长请求合成一组同步解码，组大小为 G；同一根 DIMM 上的 SMPU 之间也一律经主机中转，DIMM 是含 16 颗 SMPU 的板条，由两台各含 8 颗 SMPU 的 PIM 设备组成。现有 12-16 版报告中的 103.4 倍结论来自层间 hidden 重复计费、RoPE 即旋转位置编码的 cos 与 sin 常量表每次重传以及设备内直连假设，单颗报告没有真多 batch 数据，报告数字也缺少统一聚合来源。本需求要求不改变查表链路 12 档数值与单颗 8 GB 容量门禁的检查标准，按先单测、再小图、再基线、最后全部相关泳道的顺序重跑，泳道是一条固定配置的完整评测任务，并在 20261220 版报告中给出 G=2、4、8、16 的厂商链读数与最优组，把做法固化到两个技能。

### 1.2 方案摘要
　　围绕核心目标，总体采用“先纠正通信模型并建立账本闭合，再以唯一聚合入口重跑出数，最后按标准帧轴 G 行图补齐厂商链真多 batch”的技术路线。host_relay 指 SMPU 之间一律经主机中转的拓扑，设备端口半双工指同一时刻只能发送或接收、收发共用一个端口资源；标准帧轴批量把组大小 G 放在帧轴首维，厂商链的代价取自厂商工具编译与分析输出，拟合链的代价取自算子编译器产物加拟合表。图编译器负责 RoPE 边跳过、集合边方向字节与生产算子映射，模拟器负责主机中转、端口半双工记账与厂商档位形状门，泳道脚本按声明来源准备代价表，聚合脚本统一产出报告记录，报告与技能从同一聚合产物取数。最终基线总时延由 130.01 秒降到 60.87 秒，通信免费下界为 1.257 秒，单颗厂商链 G=16 解码聚合 249.4 与 193.2 tok/s，为单请求 120.23 tok/s 的 2.07 与 1.61 倍。

### 1.3 完成情况
　　各需求的实现位置与验证情况见表 1。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | 传输路径全部经主机中转 | 已完成 | `../genesim/src/scheduler/gene_sim_scheduler.py:11349` | `../genesim/tests/sim/test_port_ledger.py`、小图共 66 项 |
| R2 | RoPE 表不再跨 SMPU 传输 | 已完成 | `genesim_bridge/placement_export.py:96` | `tests/test_comm_small_graph.py`、单请求台账 |
| R3 | 集合边按方向补全 | 已完成 | `genesim_bridge/placement_export.py:572` | `tests/test_placement_export.py`、tp2c 手推 |
| R4 | 链路计算方法沿用并登记 | 已完成 | `tests/test_hardware_profile.py:744` | 来源一致性用例、报告附录参数表 |
| R5 | 通信单测与小图验证 | 已完成 | `scripts/check_comm_small_graph.py:628` | 小图共 66 项、两仓定向回归 |
| R6 | 性能泳道重跑 | 已完成 | `scripts/run_phase_bench.sh:46` | 聚合审计、基线闭合检查 |
| R7 | 单颗 SMPU 真多 batch | 已完成 | `scripts/derive_closed_batch_vendor_table.py:117` | 八条泳道、`tests/test_derive_closed_batch_vendor_table.py` |
| R8 | 两份报告换日期更新 | 已完成 | `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` | 机械校验、四轮校对记录 |
| R9 | 两个技能更新 | 已完成 | `~/.claude/skills/ceva-perf-ana/SKILL.md` | 技能校验脚本、旧值搜索 |

　　需求共 9 项，已完成 9 项，部分完成 0 项，未完成 0 项。复用已有验证的主链定向测试本仓 493 通过、模拟器仓 801 通过，小图对账 66 项全部通过；本次实际验证两份 20261220 报告机械校验均为 0 错误 0 警告或 0 FATAL 0 WARN。当前遗留边界见表 11，评审问题已全部闭环，详见第六节与第八节。

## 二、总体流程
### 2.1 总体流程图
　　本需求以通信计费纠正为主线，再以重跑结果驱动报告与技能更新。首先，输入模型 IR，即模拟器使用的算子级中间表示，以及请求轨迹、硬件档案与厂商代价表，并完成 host_relay 中转、RoPE 边跳过与集合边补全。然后，通过两仓单测、小图共 66 项对账与基线和通信免费的账本闭合确认计费正确。其次，按泳道声明来源准备代价表并重跑多 DPU 泳道，由唯一聚合入口生成报告记录。最后，在单颗 SMPU 上导出、编译与分析 G 行解码图，派生每档代价表并跑八条合批泳道，最终生成 20261220 报告与 GPU 对照报告。完整路径如图 1 所示，其中“通信计费纠正”和“单颗厂商链合批”是本次新增或改造的核心节点。

```mermaid
flowchart LR
  A["输入<br/>IR、轨迹、硬件档案"] --> B["通信计费纠正<br/>host_relay、端口台账、RoPE 跳过"]
  B --> C["门禁验证<br/>两仓单测、小图共 66 项、账本闭合"]
  C --> D["重跑与聚合<br/>多 DPU 泳道、aggregate.json"]
  D --> E["单颗厂商链合批<br/>G 行图编译分析、派生代价表"]
  E --> F["交付产物<br/>20261220 报告、GPU 对照、两技能"]
  G["约束<br/>8 GB 容量门、精确形状"] -.-> C
```

<p align="center">图 1　总体处理流程</p>  

### 2.2 模块关系
　　各模块的职责、改动类型与依赖关系见表 2。图编译器把硬件档案与 IR 转成带集合边的放置产物，模拟器消费该产物并输出通信与性能记录，泳道与聚合脚本把记录收口为报告数据。

<p align="center">表 2　模块关系</p>  

| 模块或目录 | 职责 | 改动类型 | 依赖模块 |
|------------|------|----------|----------|
| `contracts/` | 参数档案、槽位与形状真源 | 修改 | 无 |
| `genesim_bridge/` | 放置导出、RoPE 与集合边处理 | 修改 | `contracts/`、IR |
| `gml_bridge/` | 标准帧轴 G 行图导出 | 修改 | `contracts/` |
| `graph/` | 图改写与 KV DMA 分析 | 修改 | `gml_bridge/` |
| `../genesim/src/` | 调度、端口记账与厂商档位 | 修改 | 放置产物 |
| `scripts/`、`tests/` | 泳道编排、派生、聚合与验证 | 新增或修改 | 两仓与厂商工具 |

## 三、核心原理
### 3.1 关键机制
　　为了达成通信计费可复算、报告数字可追溯与真多 batch 可比较三个目标，系统必须同时满足路径计费符合真实拓扑、单泳道数值只有一个派生入口、厂商链读数的请求形状与失败条件可复现。现有实现分别在设备内直连与重复集合边、人工抄写与分歧聚合公式、以及缺少批量档位上存在不足。总体采用账本建模、唯一聚合与标准帧轴批量三条路线，分别通过以下机制解决。

　　**通信计费与端口台账**旨在让每份跨 SMPU 张量只按真实拓扑付费。现有实现把设备内传输按不存在的直连链路计价，又给完整副本的每个参与者补上传边，层间 hidden 因此被重复计费，RoPE 常量表也按每次 forward 整张传输。本轮把拓扑统一为 host_relay，一次交接拆成源上传与目的下载两段，按 12 档查表带宽加 100 纳秒中转开销计价，并把每台 PIM 设备的收发端口建成半双工共享资源；导出阶段按结构身份跳过 RoPE 表边并补齐集合边方向字节，模拟器按消费算子补边并写入端口台账。实现位于 `../genesim/src/scheduler/gene_sim_scheduler.py:11349` 的 `link_resource_keys()` 与 `genesim_bridge/placement_export.py:572` 的 `_collective_entry()`；单请求总字节 88,851,708 与基线 5,686,509,312 均与手推相等。

　　**唯一聚合与账本闭合**旨在让报告数字只来自一个可审计入口。旧实现把解码阶段聚合吞吐写成组大小除以平均 TPOT，即每个后续生成 token 的平均耗时，只在单组时成立，报告脚本又在聚合产物之外自行计算；泳道脚本只看文件是否存在，重跑可能复用错误来源的代价表。本轮由 `lane_report()` 统一校验源字段与各组 decode_tokens，按各组解码 token 数之和除以总时延减平均 TTFT，即从输入送入到返回第一个 token 的等待时延，计算聚合值，并让统一聚合产物 aggregate.json 写入全部报告列、容量拒绝与失败原因；泳道脚本按声明来源核对新鲜度并原子写入代价表，报告登记聚合 JSON 摘要。实现位于 `scripts/aggregate_ceva_bench.py:132` 与 `scripts/run_phase_bench.sh:240`；矩阵表中 pp8 解码聚合 554.6、pp4 为 441.6 tok/s，与报告正文一致。

　　**单颗厂商链真多 batch**旨在同一输入输出形状下比较 G 条请求合成一组后的吞吐。旧厂商档只有 1 行解码与 256 行预填充，无法表达组大小；高度合批又被厂商的 DQ 转置对齐与 RoPE 最小 tile 约束拒绝。本轮采用标准帧轴批量，帧轴首维为 G，头数保持 nh，缓存形状为 G×nh×S×hd；按标准帧轴导出层 0 解码图，经厂商整图 GC 编译与 L2A 分析得到 G 行原始表，其中 GC 是整图编译器、L2A 是周期分析器，再由派生脚本把预填充周期逐算子乘 G、解码按层复制，形成每档代价表。八条泳道分别用 0.576 与 0.747 设备系数跑 G=2、4、8、16，解码聚合最优均为 G=16，为单请求 120.23 tok/s 的 2.07 与 1.61 倍。实现位于 `gml_bridge/ceva.py:389` 的 `batched_decode_spec()` 与 `scripts/derive_closed_batch_vendor_table.py:117` 的 `derive_table()`。

### 3.2 设计取舍
　　设计过程中的主要取舍见表 3。取舍来自甲方拓扑确认、厂商工具约束与评审中确认的失真原因。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 拓扑路径 | host_relay 主机中转 | 设备内直连 | 甲方 12-18 确认 SMPU 间无直连 |
| RoPE 表处理 | 导出阶段跳过边 | 本地重算 | 厂商将 cos/sin 作为层输入 |
| 合批几何 | 标准帧轴批量 | 高度轴折进头平面 | 厂商 DQ 与 RoPE tile 约束拒绝 |
| 预填充 G 档 | 由底表线性合成 | 补编 G×256 大图 | 线性只影响 TTFT 与端到端 |
| 解码聚合公式 | 各组 token 和除解码时长 | 组大小除平均 TPOT | 多组泳道后者失真 |
| 输出头范围 | 不计入厂商相位代价 | 计入并编译输出头图 | 模拟器 IR 无输出投影消费路径 |
| 最优组大小 | G=16 严格最大 | 以 G=8 作为平台代表 | 两系数最大均在 G=16，G=8 作内存参考 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：拓扑按甲方 2026-12-18 消息，SMPU 之间均经主机中转；不满足时：需按新拓扑重跑。  
- 前提：查表链路采用查表邮政模型，即单次时延等于固定启动延迟加传输量除以查表带宽，沿用 12 档数值、500 ns 启动与 100 ns 中转；不满足时：需按新锚点重跑。  
- 前提：G 档解码系数沿用单行标定 0.576 与 0.747，未做设备仿真；不满足时：约 30% 不确定度需重标。  
- 前提：输出头不计入厂商相位代价，G 行只导出解码层 0 图；不满足时：需新增输出投影 IR。  
- 前提：单颗 8 GB 容量门禁按权重、算子分块暂存区与 KV 激活合计检查，G=32 外推约 8.93 GB 不补编；不满足时：需先解决容量。  

## 四、关键问题与解决方案
　　本次问题集中在通信账本、厂商工具契约、汇报数据链与批量几何四类。通信账本问题直接决定所有多 DPU 数字是否可信，厂商工具与批量几何问题决定单颗真多 batch 能否产出，汇报数据链问题决定结果能否复算。以下按核心目标阻塞程度选取七项，逐项说明来源、技术手段、原理、实现位置与验证证据。

### 4.1 层间 hidden 重复计费与直连假设
　　该问题来自需求 R1 与 R3 以及设计 4.2 至 4.4。为了让同一份层间 hidden 只付一次费，必须让传输方向与真实拓扑一致；旧实现把设备内传输按不存在的直连链路计价，又给完整副本的每个参与者补一份上传，同一份张量于是出现三份字节。本轮用 host_relay 把中转拆成源上传与目的下载两段，跨设备传输只记源端口上传与目的端口下载，同设备交换两条腿记在同一设备端口，并让集合边按方向携带 src_bytes 与 dst_bytes。实现位于 `../genesim/src/scheduler/gene_sim_scheduler.py:11349` 的 `link_resource_keys()` 与同文件 9146 行的 `_attach_collective_edges()`；小图共 66 项对账通过，单请求总字节 88,851,708、基线 5,686,509,312 与四台设备端口字节均与手推相等。

### 4.2 RoPE 常量表不再跨 SMPU 传输
　　该问题来自需求 R2 与设计 4.3。RoPE 的 cos 与 sin 是与请求无关的常量表，旧导出让 DPU 0 每层给 31 颗 DPU 各发一张整表，单请求因此多出 62 条边、共 5,063,168 字节。本轮在导出阶段用厂商 RoPE 结构匹配识别表源节点，按结构身份跳过这些集合边，并在放置产物中登记 skipped_rope_edges 供小图门禁核对，同时检查主机来源的 scatter 边均为常量边。实现位于 `genesim_bridge/placement_export.py:96` 的 `_rope_table_names()` 与 151 行的 `_skipped_rope_identity()`；单请求旧台账 93,914,876 减去 5,063,168 等于 88,851,708，小图负向用例通过。

### 4.3 分片聚合补边与生产算子契约
　　该问题在 round01 至 round05 五轮评审中反复出现。多源到多目的与分片聚合需要把补出的边准确挂到真实生产算子与目的消费算子；旧实现按层内类型猜测生产算子，按目的 VPU 判断是否已有搬运边，装载器与调度器又各写一份 TP 组判定。本轮建立显式 FX 节点到 IR 生产算子映射，分片来源必须对应完整同层 TP 组的多分片 GEMM 或 MLP 激活，并删除激活定位的全层回退；补边判重改为源在源集合、目的等于本次消费算子编号且规范系数键相同，目的端点按真实后继算子选取。实现位于 `genesim_bridge/placement_export.py:484` 的 `_producer_op_id()`、`../genesim/src/config_loader.py:609` 的 `collective_edge_errors()` 与 `../genesim/src/scheduler/gene_sim_scheduler.py:9342` 的 `_already_covered()`；tp2c 静态依赖求值与台账 104,530,001,664 字节差值为 0。

### 4.4 共享代价表与长窗口新鲜度
　　该问题来自 round04 与 round05 的高优先级评审项。重跑脚本需要在多条泳道并发时复用代价表，又要保证表内容与当前图包、分析输出一致；旧脚本只按文件是否存在跳过导出，按修改时间选缓存，还把普通策略的新鲜度统一拿去和 256 行窗口分析输出比较，导致 prompt512 与 prompt2048 的合法长窗口表会被误判过期并被 256 行窗口输入覆盖。本轮由 `strategy_params()` 为每条泳道声明图包、解码与预填充分析输出来源，`sidecar_fresh()` 与重导分支只消费声明，并行发射前串行准备共享表，EXPORT_ONLY 强制按声明来源重导，所有代价表统一经同目录临时文件加 os.replace 原子写盘。实现位于 `scripts/run_phase_bench.sh:46` 的 `strategy_params()`、同文件 240 行的 `sidecar_fresh()` 与 `contracts/vendor_phase.py:91` 的 `write_sidecar_atomic()`；长窗口三类回归用例通过，79 条必需任务为 75 成功、3 条容量拒绝、1 条中断归档。

### 4.5 唯一聚合与报告数值链
　　该问题来自 round04 与 round05 的汇总字段契约族。报告需要按统一公式从落盘产物取数；旧收割脚本把组大小除以平均 TPOT 当作整条泳道的解码聚合吞吐，在 64 请求拆成多组时与报告定义相差数十倍，聚合 JSON 又缺少吞吐列与无 best.json 的拒绝项，单颗报告的证据索引还指向原始摘要与临时脚本。本轮把单泳道读取、源字段校验与派生收进 `lane_report()`，按各组 decode_tokens 之和除以总时延减平均 TTFT 计算解码聚合，aggregate.json 写入全部报告列与拒绝原因，matrix.md 与两份 20261220 报告的对应数字一致。实现位于 `scripts/aggregate_ceva_bench.py:132` 与 `scripts/harvest_phase_results.py:94`；单颗报告与瓶颈报告均登记 aggregate.json 的 SHA-256，报告校验规则 C24 与 C25 即统一公式与聚合来源检查均通过。

### 4.6 标准帧轴 G 行图与厂商链出档
　　该问题来自需求 R7、设计 4.8 与实施问题 I8、I9。要在同一输入输出形状下测真多 batch，厂商编译与分析必须接受 G 帧、nh 头的解码图；高度合批被 DQ 转置 16 对齐与 RoPE 最小 tile 32 约束拒绝，旧平面布局还让分析器按帧数重复累计注意力头。本轮采用标准帧轴批量，帧轴首维为 G、头数保持 nh、缓存形状为 G×nh×S×hd，激活与掩码按帧轴写入，算子条目与逐头记录 group_attention_data_num 保持一致；四档 G 图通过整图 GC 编译与 L2A 分析，原始表 gaps=0，再由派生脚本按层复制解码周期并对预填充逐算子乘 G。实现位于 `gml_bridge/ceva.py:389` 的 `batched_decode_spec()` 与 `scripts/derive_closed_batch_vendor_table.py:117` 的 `derive_table()`；G=16 解码聚合 249.4 与 193.2 tok/s，输出头不计入厂商相位代价并在代码与报告披露。

### 4.7 报告来源登记与旧值门禁
　　该问题来自 round04 问题 8 与问题 10、round05 问题 3。两份报告需要同一套数据源与假设披露；旧流程把通信免费重跑值与旧字面量相同误判为旧值残留，硬件链路来源在档案、报告与技能四处写法不一致，单颗报告又缺少统一公式与聚合来源检查。本轮把旧值清单改为失真值禁用加通信免费来源判据，要求报告给出新原始值 16,288.88457 tok/s 与聚合 JSON 摘要；链路数据源在四份档案、报告 2.3 节与附录参数表、两份技能基准统一写入厂商单 SMPU 实测与 UPMEM 论文跨架构参考；三份报告补充线性合成、未做设备仿真、约 30% 不确定度与输出头范围。验证见 `tests/test_hardware_profile.py:744` 与两份报告校验脚本，四轮校对记录在 `docs/proofread-ceva-comm-mb-gpu-20261220.md`。

## 五、改动说明
### 5.1 改动总览
　　本次代码、配置与测试改动分布在图编译器、模拟器、泳道与报告脚本。按代码、配置与测试范围统计，本次新增 13 个文件、修改 56 个文件、删除 1 个文件。按当前工作区未提交改动相对 HEAD 的 `git diff --stat` 统计，本仓 38 个已跟踪文件变动为增加 5298 行、删除 599 行，其中含 1 个删除的直连对照配置与 docs/decisions.tsv；模拟器仓 20 个已跟踪文件变动为增加 2071 行、删除 478 行。文档与报告产物见文档头部的关联文档。

### 5.2 文件改动清单
　　代码与配置改动见表 4，测试改动见表 5。清单与两仓 `git diff --stat` 及未跟踪代码、配置、测试文件一致。

<p align="center">表 4　代码与配置改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `contracts/compile_slots.py` | 修改 | 合批帧轴槽位与缓存平面数 | R7 |
| `contracts/hardware_profile.py` | 修改 | 测试形状显式开关与来源校验 | R4、R5 |
| `contracts/profiles/ceva_128core_4e.json` | 修改 | host_relay 拓扑与链路来源 | R1、R4 |
| `contracts/profiles/ceva_32core_4e.json` | 修改 | host_relay 拓扑与链路来源 | R1、R4 |
| `contracts/profiles/ceva_64core_1e.json` | 修改 | host_relay 拓扑与链路来源 | R1、R4 |
| `contracts/profiles/ceva_64core_4e.json` | 修改 | host_relay 拓扑与链路来源 | R1、R4 |
| `contracts/vendor_phase.py` | 修改 | 原子写与合批形状校验 | R7、R6 |
| examples/tune/phase_sweep_relaydirect.yaml（已删除） | 删除 | 删除直连对照泳道 | R1、R6 |
| `genesim_bridge/phase_mapping.py` | 修改 | 帧轴批量形状与阶段映射 | R7 |
| `genesim_bridge/placement_export.py` | 修改 | RoPE跳过、集合边与生产映射 | R1、R2、R3 |
| `genesim_bridge/refine_profile.py` | 修改 | 放置产物版本升至8 | R3 |
| `genesim_bridge/vendor_phase_costs.py` | 修改 | 帧轴查询形状提取 | R7 |
| `gml_bridge/ceva.py` | 修改 | 标准帧轴G行图与输出头拒绝 | R7 |
| `gml_bridge/export.py` | 修改 | IO与DQ帧轴形状还原 | R7 |
| `gml_bridge/from_fx.py` | 修改 | 帧轴激活、缓存与DQ改写 | R7 |
| `graph/kv_dma_pass.py` | 修改 | K/V追踪穿过reshape | R7 |
| `graph/split_heads.py` | 修改 | 掩码节点改厂商识别名 | R7 |
| `scripts/aggregate_ceva_bench.py` | 修改 | 唯一lane_report与拒绝项入JSON | R6、R8 |
| `scripts/export_gml.py` | 修改 | G行导出参数与帮助文本 | R7 |
| `scripts/export_phase_costs.py` | 修改 | 改用共用原子写 | R3、R6 |
| `scripts/export_pp_placement.py` | 修改 | 显式核映射共享校验 | R5 |
| `scripts/harvest_phase_results.py` | 修改 | 闭合检查、审计与tp2c手推 | R6 |
| `scripts/run_full_pipeline.py` | 修改 | 派生表新鲜度按来源核对 | R7 |
| `scripts/run_phase_bench.sh` | 修改 | 按来源准备表与重跑任务表 | R5、R6、R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch2.yaml` | 新增 | G=2 合批基准泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch2_f747.yaml` | 新增 | G=2 合批0.747敏感性泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch4.yaml` | 新增 | G=4 合批基准泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch4_f747.yaml` | 新增 | G=4 合批0.747敏感性泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch8.yaml` | 新增 | G=8 合批基准泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch8_f747.yaml` | 新增 | G=8 合批0.747敏感性泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch16.yaml` | 新增 | G=16 合批基准泳道 | R7 |
| `examples/tune/phase_bench_smpu_vclosedbatch16_f747.yaml` | 新增 | G=16 合批0.747敏感性泳道 | R7 |
| `scripts/check_comm_small_graph.py` | 新增 | 三配置小图独立对账门禁 | R2、R5 |
| `scripts/derive_closed_batch_vendor_table.py` | 新增 | G行解码与预填充派生表 | R7 |
| `../genesim/conf/ceva_128core_1e.yaml` | 修改 | host_relay 镜像配置与来源 | R1、R4 |
| `../genesim/conf/ceva_128core_4e.yaml` | 修改 | host_relay 镜像配置与来源 | R1、R4 |
| `../genesim/conf/ceva_64core_1e.yaml` | 修改 | host_relay 镜像配置与来源 | R1、R4 |
| `../genesim/conf/ceva_64core_4e.yaml` | 修改 | host_relay 镜像配置与来源 | R1、R4 |
| `../genesim/conf/ceva_single_core_4e.yaml` | 修改 | 单核配置注明仅限校准 | R4 |
| `../genesim/src/config_loader.py` | 修改 | 集合边版本8与TP组校验 | R3、R5 |
| `../genesim/src/predictor/dataset.py` | 修改 | 预测特征镜像端口资源键 | R1 |
| `../genesim/src/run_manifest.py` | 修改 | 放置产物版本升至8 | R3 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 端口台账、补边、形状与系数 | R1、R3、R4、R7 |

<p align="center">表 5　测试改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `tests/test_aggregate_ceva_bench.py` | 修改 | 聚合字段与收割摘要用例 | R6 |
| `tests/test_ceva_export.py` | 修改 | G行导出、帧轴与输出头拒绝用例 | R7 |
| `tests/test_cost_batch.py` | 修改 | 合批槽位几何用例 | R7 |
| `tests/test_device_factor_records.py` | 修改 | 泳道配置来源记录用例 | R7 |
| `tests/test_export_pp_placement_budget.py` | 修改 | 显式映射与预算门禁用例 | R5 |
| `tests/test_hardware_profile.py` | 修改 | 档案来源与测试形状开关用例 | R4、R5 |
| `tests/test_harvest_phase_results.py` | 修改 | 审计、闭合与聚合字段用例 | R6 |
| `tests/test_phase_mapping.py` | 修改 | 帧轴形状域映射用例 | R7 |
| `tests/test_placement_export.py` | 修改 | RoPE、集合边与生产算子映射用例 | R1、R2、R3 |
| `tests/test_run_full_pipeline_phase.py` | 修改 | 派生表新鲜度门禁用例 | R7 |
| `tests/test_run_phase_bench.py` | 修改 | 代价表来源、重导与任务用例 | R5、R6、R7 |
| `tests/test_tune_steps.py` | 修改 | 配置版本适配用例 | R3 |
| `tests/test_vendor_phase_costs.py` | 修改 | 帧轴阶段形状提取用例 | R7 |
| `tests/test_comm_small_graph.py` | 新增 | 小图共66项对账与负向用例 | R5 |
| `tests/test_derive_closed_batch_vendor_table.py` | 新增 | G行派生、来源与QUANT用例 | R7 |
| `../genesim/tests/sim/test_closed_batch.py` | 修改 | 合批形状门与版本夹具 | R7 |
| `../genesim/tests/sim/test_collective_edges.py` | 修改 | 版本8、消费算子补边与TP组 | R3、R5 |
| `../genesim/tests/sim/test_compiler_placement.py` | 修改 | 版本8夹具与展开期望 | R3 |
| `../genesim/tests/sim/test_config_loader.py` | 修改 | 拓扑、测试开关与TP组校验 | R1、R4 |
| `../genesim/tests/sim/test_main.py` | 修改 | 版本8夹具 | R3 |
| `../genesim/tests/sim/test_pipeline_execution.py` | 修改 | 流水线集合边夹具 | R3 |
| `../genesim/tests/sim/test_refine_profile.py` | 修改 | 版本8夹具 | R3 |
| `../genesim/tests/sim/test_run_manifest.py` | 修改 | 版本8夹具 | R3 |
| `../genesim/tests/sim/test_scheduler.py` | 修改 | 版本8与端口台账夹具 | R1、R3 |
| `../genesim/tests/sim/test_tune_placement_audit.py` | 修改 | 版本8夹具 | R3 |
| `../genesim/tests/sim/test_vendor_phase.py` | 修改 | 形状门、沿用系数与来源校验 | R4、R7 |
| `../genesim/tests/sim/test_port_ledger.py` | 新增 | 端口键、合法腿与争用8例 | R1 |

### 5.3 核心函数清单
　　理解本次改动所需的核心函数见表 6。表中行号均为当前工作区实际定义位置，调用方按主调用链列出。

<p align="center">表 6　核心函数清单</p>  

| 函数或类 | 位置 | 改动类型 | 作用 | 调用方 |
|----------|------|----------|------|--------|
| `link_resource_keys()` | `../genesim/src/scheduler/gene_sim_scheduler.py:11349` | 修改 | 返回链路键、资源键与端口腿 | 传输调度 |
| `_attach_collective_edges()` | `../genesim/src/scheduler/gene_sim_scheduler.py:9146` | 修改 | 按方向补集合边与分片聚合 | 放置后建图 |
| `_producer_op_id()` | `genesim_bridge/placement_export.py:484` | 修改 | 定位集合边生产算子 | `_build_producer_op_map()` |
| `_rope_table_names()` | `genesim_bridge/placement_export.py:96` | 新增 | 按结构识别 RoPE 表节点 | `export_placement_to_genesim()` |
| `lane_report()` | `scripts/aggregate_ceva_bench.py:132` | 新增 | 校验源字段并派生报告记录 | `lane_summary_record()` |
| `strategy_params()` | `scripts/run_phase_bench.sh:46` | 新增 | 声明每泳道来源与路径 | `prepare_strategy_lane()` |
| `sidecar_fresh()` | `scripts/run_phase_bench.sh:240` | 新增 | 按声明来源核对代价表摘要 | `prepare_strategy_lane()` |
| `write_sidecar_atomic()` | `contracts/vendor_phase.py:91` | 新增 | 原子写出代价表 JSON | 两个导出脚本 |
| `batched_decode_spec()` | `gml_bridge/ceva.py:389` | 修改 | 构造标准帧轴 G 行解码契约 | `export_ceva_bundle()` |
| `derive_table()` | `scripts/derive_closed_batch_vendor_table.py:117` | 新增 | 派生 G 行解码与线性预填充表 | `main()` |

### 5.4 数据结构与接口变更
　　为了在厂商图层格式 GML 的帧轴表达组大小 G 而保持头数不变，需要把查询行数与批量维分开。原 `CompileSlots` 只有 tokens 与 heads，无法同时表达每帧 1 个查询行、G 帧与 G×nh 缓存平面。因此新增 `batch_rows` 字段，并让 `attention_planes`、`kv_cache_elems` 与 `kv_new_elems` 按该字段派生，定义位于 `contracts/compile_slots.py:19` 至 61 行。

```python
@dataclass(frozen=True)
class CompileSlots:
    tokens: int = 1          # decode 为 1，prefill 为整段 prompt 长度
    batch_rows: int = 1      # 合批解码的组大小 G
    ...
    @property
    def attention_planes(self) -> int:
        return self.heads * self.batch_rows
```

　　默认 `batch_rows=1` 与改动前行为等价，单请求与预填充调用方无需改动，G 行导出与合批配置传入对应组大小。

　　为了让集合边能够按方向分摊字节并定位真实生产算子，需要在放置产物中记录源算子编号、每个源 DPU 的上传字节与每个目的 DPU 的下载字节；原集合边只有总字节与参与者并集，无法区分分片聚合中的分片字节与完整副本字节。版本 8 的集合边记录如下，同时放置产物补充算子条目 `layer`、跳过 RoPE 边身份与导出阶段记录的 `producer_op_map`，这些字段在 `genesim_bridge/placement_export.py:572` 的 `_collective_entry()` 写出，并由 `../genesim/src/config_loader.py:609` 的 `collective_edge_errors()` 校验。

```json
{
  "version": 8,
  "type": "all_gather",
  "src_op_id": 215,
  "src_dpu_ids": [0],
  "dst_dpu_ids": [1],
  "src_bytes": [8192],
  "dst_bytes": [8192],
  "nbytes": 8192,
  "seq_len": 256
}
```

　　版本号在 `genesim_bridge/refine_profile.py` 与 `../genesim/src/run_manifest.py:23` 同步升为 8，带集合边的旧版本产物在装载入口被拒绝，调用方需重新导出。

　　为了让中转路由与物理端口争用共用一份定义，`link_resource_keys()` 的返回值由两项增为三项，分别在逻辑排队、物理资源占用与端口台账三处使用。新增第三项 `port_legs` 为空表示传输不经过 PIM 端口；台账顶层新增 `ports` 与 `skipped_downloads`，前者记录每个端口的上下行字节与忙碌时间，后者记录无后继算子而未下载的目的计数。

```python
def link_resource_keys(src_vpu_id, dst_vpu_id):
    return (
        logical_key,     # 逻辑队列键
        resource_keys,   # 需同时占用的物理资源键
        port_legs,       # [(端口键, "upload" 或 "download"), ...]
    )
```

　　台账只增加新键，原有 `links` 与总量字段含义不变；现有消费方无需改动，新增的报告与审计脚本按新键闭合校验。

## 六、验证
### 6.1 验证环境
　　代码基线为 flagos-pim-compiler main@c48ac62 与 genesim fjg-dev@8330790，均含当前未提交改动；运行环境为 Linux，Python 3.10.20，torch 2.9.1，transformers 4.57.6，报告校验脚本与 PyTorch 环境共用解释器。

### 6.2 验证命令与结果
　　验证按分层方法组织。首先用两仓定向回归确认通信导出、集合边、厂商档位与泳道脚本未被改动破坏；然后用三配置小图对账独立重算字节与端口忙碌时间，确认账本与手推一致；最后用报告校验脚本检查成稿的数值来源、假设披露与形式规范。由于本轮评审边界禁止重跑全量 pytest，当前工作区只记录定向验证与历史全量记录，不把历史数字写成当前结果。各项命令与证据状态见表 7。

<p align="center">表 7　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 本仓主链定向 | `python -m pytest tests/test_placement_export.py tests/test_export_pp_placement_budget.py tests/test_hardware_profile.py tests/test_ceva_export.py tests/test_phase_mapping.py tests/test_vendor_phase_costs.py tests/test_comm_small_graph.py tests/test_derive_closed_batch_vendor_table.py tests/test_harvest_phase_results.py tests/test_run_phase_bench.py -q -n 0 --noconftest -p no:cacheprovider` | 493 通过、1 取消选择、0 失败 | 通过 | 复用已有验证；implement §4.3，round05 修复后工作区 |
| 模拟器仓主链定向 | `cd ../genesim && python -m pytest tests/sim/test_collective_edges.py tests/sim/test_port_ledger.py tests/sim/test_compiler_placement.py tests/sim/test_closed_batch.py tests/sim/test_run_manifest.py tests/sim/test_config_loader.py tests/sim/test_vendor_phase.py -q -n 0 -p no:cacheprovider` | 801 通过、0 失败 | 通过 | 复用已有验证；implement §4.3，同一工作区 |
| 小图独立对账 | `python scripts/check_comm_small_graph.py` | 三种配置 66 项全部通过 | 通过 | 复用已有验证；round06 评审与实现记录 |
| 聚合审计 | `python scripts/harvest_phase_results.py --audit` | 79 条任务 75 成功、3 容量拒绝、1 缺失；tp2c 聚合 32.3012 | 通过 | 复用已有验证；round06 评审记录，产物为当前 aggregate.json |
| 瓶颈报告校验 | `python3 ~/.claude/skills/ceva-perf-ana/scripts/check_docx.py "docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx"` | 块 224，表格 27，错误 0，警告 0 | 通过 | 本次实际验证；同工作区文档 |
| 单颗报告校验 | `python3 ~/.claude/skills/ceva-single-dpu-perf/scripts/check_report_docx.py "docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261220.docx" --date 2026-12-20` | FATAL 0，WARN 0 | 通过 | 本次实际验证；含 C24 公式与 C25 聚合来源检查 |
| 全量回归 | `python -m pytest tests/ -q -p no:cacheprovider` | 未执行 | 未执行 | 按评审边界未重跑；历史 3009 通过、11 跳过为 round04 前记录 |

　　本机未安装 `mmdc`，图 1 的 Mermaid 语法已写入并通过静态检查，未做本地实际渲染验证。

　　复现命令如下，按顺序在仓库根目录执行。

```bash
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -m pytest tests/test_placement_export.py tests/test_export_pp_placement_budget.py tests/test_hardware_profile.py tests/test_ceva_export.py tests/test_phase_mapping.py tests/test_vendor_phase_costs.py tests/test_comm_small_graph.py tests/test_derive_closed_batch_vendor_table.py tests/test_harvest_phase_results.py tests/test_run_phase_bench.py -q -n 0 --noconftest -p no:cacheprovider
cd ../genesim && python -m pytest tests/sim/test_collective_edges.py tests/sim/test_port_ledger.py tests/sim/test_compiler_placement.py tests/sim/test_closed_batch.py tests/sim/test_run_manifest.py tests/sim/test_config_loader.py tests/sim/test_vendor_phase.py -q -n 0 -p no:cacheprovider
cd ..
python scripts/check_comm_small_graph.py
python3 ~/.claude/skills/ceva-perf-ana/scripts/check_docx.py "docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx"
python3 ~/.claude/skills/ceva-single-dpu-perf/scripts/check_report_docx.py "docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261220.docx" --date 2026-12-20
```

### 6.3 验收标准对照
　　逐条对照需求文档验收标准的结果见表 8。

<p align="center">表 8　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| R1 中转计费与小图字节 | 小图共 66 项、单请求与基线手推 | 满足 | 88,851,708 字节与 5,686,509,312 字节 |
| R2 RoPE 边不导出 | 小图负向用例、台账差值 | 满足 | 62 条边共少 5,063,168 字节 |
| R3 方向字节与分片聚合 | tp2c 静态求值和装载补边 | 满足 | 104,530,001,664 字节差值 0 |
| R4 链路登记与数值不变 | 四份档案、报告与技能一致性用例 | 满足 | `test_link_source_description_consistent_across_profiles_and_skills` |
| R5 单测、小图与 7B 账本 | 两仓定向回归与小图脚本 | 满足 | 本仓 493 通过、模拟器仓 801 通过、小图共 66 项 |
| R6 重跑与聚合闭合 | 基线闭合检查、聚合审计 | 满足 | 60.87 秒、1.257 秒、79 条任务状态明确 |
| R7 四档 G 行泳道与最优组 | 八条泳道、两系数对比 | 满足 | G=16 为 249.4 与 193.2 tok/s、容量合规 |
| R8 两份报告与旧值清零 | 机械校验与四轮校对 | 满足 | 两份 20261220 报告 0 错误、四轮记录齐全 |
| R9 两个技能更新 | 技能文件与校验脚本检查 | 满足 | 模板指向 20261220、旧值清单与检查规则更新 |

### 6.4 评审情况
　　本需求共进行 6 轮评审，形成 35 条报告项，含跨轮重复项。其中严重 0 条、高 6 条、中 23 条、低 6 条，现有问题均已修复并闭环。各轮核心问题与最终状态见表 9。

<p align="center">表 9　评审问题与修复状态</p>  

| 评审轮次 | 核心问题 | 修复状态 | 最终证据 |
|----------|----------|----------|----------|
| 第 1 轮 | 预填充系数漏挂、并行依赖与分片生产端等 9 项 | 已修复并闭环 | implement 第 7.1 节、ceva 导出与泳道用例 |
| 第 2 轮 | 分片生产端契约、沿用系数校验等 6 项 | 已修复并闭环 | 同层 TP 组与系数来源核对用例 |
| 第 3 轮 | 小图门禁、合批包身份等 5 项 | 已修复并闭环 | 小图共 66 项、生成摘要含行数用例 |
| 第 4 轮 | 共享代价表、汇总公式、旧值门禁等 10 项 | 已修复并闭环 | 聚合唯一入口、来源判据与 20261220 报告 |
| 第 5 轮 | 长窗口表新鲜度、激活定位、单颗来源等 5 项 | 已修复并闭环 | 长窗口三类回归、C24/C25、单颗重生 |
| 第 6 轮 | 复核前轮修复与最终交付物 | 无问题通过 | 严重 0、高 0、中 0、低 0 |

　　当前未修复 0 条；重复语义族已按最终结果核对，最近一轮评审未发现新问题。

## 七、与设计的差异
　　本节记录最终实现与设计文档的出入及原因。逐条对照设计功能点的结果见表 10，差异均已登记在实施文档偏差说明或待确认事项中。

<p align="center">表 10　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 阶段一、二 | 每需求建独立任务 worktree | 直接在现有工作区实施 | 起始基线已有未提交改动 | 否 |
| 4.8 | 高度轴折进头平面合批 | 标准帧轴批量 G、nh 头 | 厂商 DQ 与 RoPE tile 约束拒绝 | 是，用户 12-19 指示 |
| 4.8 | 解码层与 lm_head 两图编译 | 只导出解码层 0 图 | 模拟器 IR 无输出投影消费路径 | 是，Q14 复核 |
| 4.9 | 按完整标定记录消费系数 | 增加 calibration_source 沿用来源 | R7 裁决不跑设备仿真 | 否 |
| 4.5 | tp16_pp2 覆盖 64 颗核 | 按 num_dpus×replicas 断言 32 颗 | 参数档案与配置实际为 32 核 | 是，Q12 修订 |
| 4.4、5.2 | 只新增集合边三字段与算子 layer | 另登记 producer_op_map 与 skipped_rope_edges | 评审要求显式映射与门禁身份 | 是，Q11、Q13、Q16 |
| R8、R9 | 16288.9 字面旧值清零 | 改为来源判据并禁用失真旧值 | 重跑显示值与旧值同数值冲突 | 是，Q15 复核 |
| 4.7 | 报告列由 harvest 产出 | 聚合器 lane_report 唯一产出 | 统一源字段校验与报告取数 | 否 |
| 4.2、4.9 | 泳道按任务名依赖与文件存在跳过 | 按声明来源准备并原子写表 | 避免长窗口表被覆盖与半截读 | 否 |

## 八、当前遗留问题
　　本节汇总尚未关闭的限制、已知边界与未执行验证项，逐条状态见表 11。所有评审问题已修复闭环，下表不含未处理的阻塞缺陷。

<p align="center">表 11　当前遗留问题</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | 冷缓存编译耗时随组大小平方增长 | 冷缓存取证等待 | implement §5.1 K5 | 未修复，仅记录 |
| L2 | G 档系数沿用单行标定，未做设备仿真 | 绝对值约 30% 不确定度 | implement §5.1 K7 | 已披露并规避 |
| L3 | G=8 与 G=16 解码聚合差距小于 0.5% | 最优组平台边界 | implement §5.1 K8 | 已规避，取 G=16 并附 G=8 |
| L4 | G=32 按 KV 外推约 8.93 GB 超单颗 8 GB | 更高组容量不可行 | implement §5.1 K9 | 已规避，不补编 |
| L5 | 跨设备两端端口按整段时延计忙 | 端口忙时为保守上界 | design §9 Q3、implement §6 Q3 | 已记录默认近似 |
| L6 | 当前工作区未重跑全量 pytest | 回归覆盖仅限定向与小图 | implement §4.3、本次 §6.2 | 未执行，历史记录见 §6.2 |

## 九、术语表
　　本文术语汇总见表 12。

<p align="center">表 12　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| SMPU | CEVA 的一颗执行单元，模拟器里也称为 DPU | 1.1 |
| PIM 设备 | 含 8 颗 SMPU 的器件，共用一对主机端口 | 1.1 |
| DIMM | 含 16 颗 SMPU，即 2 台 PIM 设备 | 1.1 |
| host_relay | SMPU 之间经主机中转，不允许设备内直连 | 1.2 |
| 真多 batch 与组大小 G | G 条等长请求合成一组同步解码 | 1.1 |
| 厂商链与拟合链 | 厂商工具输出与算子编译拟合表两条代价来源 | 1.2 |
| 查表邮政模型 | 时延等于固定启动延迟加传输量除以查表带宽 | 3.3 |
| RoPE | 旋转位置编码，使用 cos 与 sin 两张常量表 | 1.1 |
| 端口半双工 | 同一时刻只能发送或接收，共用一个端口资源 | 1.2 |
| 泳道 | 一条固定配置的完整评测任务 | 1.1 |
| aggregate.json | 保存全部报告列、拒绝项与失败原因的聚合产物 | 3.1 |
| 容量门禁 | 单颗 8 GB 的权重、暂存区与 KV 激活上限检查 | 1.1 |
| 算子分块暂存区 | 算子编译器回传的算子执行期临时内存占用 | 3.3 |
| IR | 模拟器使用的算子级中间表示 | 2.1 |
| TPOT | 每个后续生成 token 的平均耗时 | 3.1 |
| TTFT | 从输入送入到返回第一个 token 的等待时延 | 3.1 |
| GC 与 L2A | 厂商整图编译器与周期分析器 | 3.1 |
| GML | 厂商工具链使用的图层格式 | 5.4 |
| KV 缓存 | 注意力机制保存历史键值的缓存区 | 3.3 |

# 技术设计文档：CEVA 架构特性全链路对齐与 Llama-2-7B 推理性能瓶颈分析

> 文档编号：design-ceva-perf-bottleneck-20261121  
> 创建日期：2026-11-21  
> 关联需求文档：request-ceva-perf-bottleneck-20261121（docs/request-ceva-perf-bottleneck-20261121.md）  
> 关联项目：flagos-pim-compiler、genesim、FlagTree（本期零代码改动）

## 一、设计概述

### 1.1 需求背景回顾

　　需求文档指出：全链路（图编译 → 算子编译 → genesim）已按 `contracts/profiles/ceva_64core_4e.json` 统一 64 核配置，但画像 30 项参数来源中 29 项为 `assumption`，时钟（0.63 ns）与访存斜率（读约 12.7 GB/s）与甲方产品口径（750 MHz、NPU 访问 DDR 约 0.8 TB/s）差距数量级，基线聚合吞吐 5.546 tok/s 不可信；甲方要求把 genesim 评估模型拟合到 CEVA 特性、把机器形状改为 DIMM 即设备的 8 设备×8 簇并全链路同步，然后以饱和并发负载系统扫描带宽、时钟、DDR4/DDR5 档位、PP/TP 切分与通信敏感性，最终以「聚合吞吐上百 tokens/s」为目标反推硬件设计条件，产出 techdoc 规范的性能瓶颈分析报告。

### 1.2 设计目标

　　对应需求 R1–R5：把猜测参数升级为可溯源拟合值并写回画像（留出集阈值中位数 ≤30%、P90 ≤50%）；扩展 CEVA 机器形状契约支持 8×8×1 并贯通三仓同步；冻结饱和基准负载并执行六类扫描；完成百 tokens/s 反推互证；按 techdoc 规范成文。

### 1.3 设计范围

- 包含范围(1句话)：genesim/图编译器两侧的契约与画像改动、真机观测提取与拟合、基准与扫描实验、反推与报告。
- 不包含范围(1句话)：INT8 量化编译链路、数值对拍改动、跨服务器扩展、新算子与通用融合、真机仿真器成体系扫参。

## 二、现状基线

　　为支撑「参数可信 + 拓扑正确 + 实验可复现」，现有代码已具备画像同源机制、校准门禁、扫描基建与真机标定数据，但四处单设备硬契约阻断 8×8 形状，拟合数据与抽象原语的关联链路尚未打通。核心事实如下。

**画像同源机制（已具备）**：`HardwareProfile`（`contracts/hardware_profile.py:82-113`）是全链路唯一硬件真源，`genesim_overrides()`（:206-248）把画像翻译成 genesim 配置覆盖，`to_pim_hardware_config()`（:164-183）派生算子编译预算（MRAM=cluster_memory_bytes、WRAM、dma_align、compiler_target），`to_hw_budget()`（:185-193）派生图编译内存预算；`_COMPILE_FIELDS`（:32-37）划定编译键，**时钟/周期/链路不在编译键内**——拟合参数更新不触发重编，只影响仿真计时。导出入口 `scripts/export_pp_placement.py` 的 `apply_profile_defaults`（:60-69）从画像推导 `--num-dpus/--mram-bytes/--sys-reserve-bytes` 缺省；`scripts/run_full_pipeline.py:843-845` 同样按画像总核数取默认；`scripts/refine_ir_with_flagtree.py` 经 `resolve_hardware`（`genesim_bridge/refine_profile.py:362-386`）核对画像与放置契约并把六元组（`_PIM_BUDGET_ATTRS` :20-27）下发 FlagTree 测量。

**四处单设备硬契约（本设计要动的核心）**：genesim 侧三处——`src/config_loader.py:163` 把 `system.num_pim_devices` 限定为 `(1,)`、`:323` 的 `CEVA_CORE_COUNTS=(1,64,128)` 只认簇数；`scripts/export_fixed_pu_mapping.py:263-283` 的一对一分支拒绝 `num_devices != 1` 与簇数不在白名单；`src/scheduler/gene_sim_scheduler.py:3106` 的「用满全部核」门禁以 `clusters_per_device in CEVA_CORE_COUNTS` 为判据（8 簇时门禁静默失效）。图编译器侧一处——`contracts/hardware_profile.py:509-549` 的 `_validate_ceva` 强制单设备 + 64/128 簇 + 每簇 1 TensorPU + `local_memory_bytes == cluster_memory_bytes`。

**跨设备通信选路（已支持，无需改代码）**：`NodeTopology.transfer`（`genesim/src/node/node.py:77-178`）对同节点跨 PIM 设备的传输走 `_transfer_between_pim_devices`（:187-200）——优先选择不带 `intra/inter_cluster_only` 标记的普通 PIM→PIM 链路，没有时**自动 HOST 中转**（`comm_lib.py:313-323`，两段链路 + `host_relay_overhead_ns`）且不报错；`PIM_Inter_Cluster`（inter_cluster_only）只被同设备跨簇分支（node.py:156）选中，跨设备路径显式过滤它。簇的全局身份已是 `(pim_device_id, cluster_id)` 二元组（`vpu/factory.py:272-294`），`dpu_to_cluster` 的 pair 解析（`gene_sim_scheduler.py:2942-2973`）与范围校验（`run_manifest.py:576-585`）均按二元组；一对一映射生成 `divmod(dpu_id, clusters_per_device)`（genesim `export_fixed_pu_mapping.py:293-295`、pim-compiler `tune/steps.py:1096-1111`）在 8 设备×8 簇下自动产出 (0,0)..(7,7)。

**参数假设现状（拟合对象）**：画像 `clock_period_ns=0.63`、`LOADN/LOADN_PER_BYTE=12/0.125`、`STOREN/STOREN_PER_BYTE=10/0.1`、`MAC=1`、链路 HOST↔PIM 64 Gbps、`PIM_Inter_Cluster` 128 Gbps、`cpu_model` 全部 `origin=assumption`；甲方产品口径为 750 MHz（1.3333 ns）与「NPU 访问 DDR 约 0.8 TB/s」（若按每核解读折每字节周期约 9.375e-4、与现值 0.125 相差约 133 倍；但该带宽口径存疑，见下节与 §九-1）。

**校准机制（已具备）**：`scripts/calibrate_profile.py` 消费 `observations.jsonl`（字段 `sample_id/dataset_id/source/phase/kind/shape/dtype/predicted/observed/target/unit/features{operator,transfer_count,total_bytes}`，DMA 类样本单位必须为 cycle，`tune/calibration.py:51-73,1089-1126`）；拟合方法为 DMA 加权最小二乘（写回 `LOADN/LOADN_PER_BYTE/STOREN/STOREN_PER_BYTE`，MRAM_READ/MRAM_WRITE 分方向）与过原点最小二乘缩放（写回任一既有 cycle_costs 原语、`cpu_model.base_latency_us`、`links.{name}.latency_base_ns`，genesim `ceva_validation.py:546-776`）；`passed` 状态要求训练/留出兼容、阈值全满足、真实流水仿真绑定等条件（`tune/calibration.py:211-328`），写回仅更新 `cycle_costs/cpu_model/links/parameter_sources` 并把 origin 升级为 `fitted`（:567-614）。

**扫描基建（已具备）**：`scripts/tune_sweep.py` 支持 19 个硬件字段（`tune/config.py:47-55`，含 `clock_period_ns/cycle_costs/zone_cycle_factors/links/cpu_model`；`bytes_per_element` 被刻意排除）并以 `compile_profile_sha256` 差异自动区分重编/只重仿真（`tune/sweep.py:229`），输出 `sweep.jsonl/sensitivity.json/pareto.csv/report.md`；`scripts/tune_pipeline.py` 的 `space.strategy{num_dpus,num_stages}` 覆盖切分维度（TP=num_dpus/num_stages）；`examples/tune/hardware_sweep.yaml` 是现成模板。

**真机标定数据（已存在，关键发现，本轮已逐文件实测）**：拟合主数据源是 `/home/jgfeng/ceva/gmls-device-1024/392111_E2E_Llama2_GMLs/GMLs`（软链至 `/data/xym_data/ceva_data/HW-D0/release-new/gmls-device-1024/...`，即 `paths.json` 的 `ceva_reference_dir`）各图 `l2a_output/tvmgen_default_nprm_main_0/json_outputs/` 下的 `analyzer_tiles*` 文件——共 195 个、覆盖 66 张图（prompt 33、decode 32、lm_head 1）；`/home/jgfeng/ceva/392111_E2E_Llama2_GMLs` 树只有 1 张 decode 图、不是真源，且文件名含空格（如 `analyzer_tiles 03 11_39_22_485689 03.json`），遍历须按通配处理。结构为 `analyzer_sequences[] → Sub_Sequence_N（number_of_task）→ Task_N`，每任务实测字段：`Task_Name`（如 `RMSNorm_params_25`）、`task_op_type`（数值码）、`task_input/output/weights/bias/aux_byte_count`、`task_total_input/output_dma_L1_L2_cycles`（片上 L1↔L2 口径）、`task_total_weights_dma_L1_L2_external_cycles`（外部读口径）、`task_total_write_data_dma_external_overhead_cycles`（外部写仅 overhead 口径，非 overhead 外部写周期字段缺失）、`task_total_processing_cycles`、`task_engine_mac_count`，序列/子序列层另有同名汇总字段——**读方向「外部周期对字节」与计算「周期对 MAC 数」可直接拟合，写方向有口径缺口（§九）**。`/data/fjg/ceva/runs/ours_e2e_single_baseline_20261118/run/performance_counters.txt` 给阶段级周期（prompt 1,028,315,650、decode 每步 19,588,543~20,826,264、lm_head 约 261K~347K、argmax 约 64.2K、full_execution 1,234,494,102，本轮已核对），`ddr_output/*_map.ini` 给每层 bin 尺寸。相反，`CycleEstimation.csv`（1229 万行、109 种单元名）只有单元级周期无字节数、Task ID 无 join 表，**不能直接支撑字节斜率拟合**，仅作单元级交叉参考。基线数字本轮已从 `genesim/results/summary.json` 复核：总时延 1457.726 s、吞吐 5.5456 tok/s、平均逐词元 0.2326 s、平均首词元 654.55 s、`result_maturity=model_prediction`。规格佐证：`NPM_SP100.tdf` 记录 4 engine、32K INT8 MAC、8K FP16/BF16 MAC、2 条 engine read DMA；NeuProM Brief（非 NDA）佐证每引擎 256~8K INT8 MAC 网格、System DMA 与 L1/L2 两级共享存储，其 NPM16K 宣传口径为 1.1 GHz、与产品 750 MHz 属不同配置；仿真平台频率证据 `392111_E2E_Llama2_package/vbu_ctp_apps/python/naive_runner/cnnha_upd_b.cfg:15` `frequencyOfNPM=1250`，与产品 750 MHz 属不同口径（见 §八）。

**CEVA 引擎与外部带宽证据（本轮补齐，cnnha 配置与架构规格亲核）**：`cnnha_upd_b.cfg` 记录仿真平台引擎配置——`bytesInCycleExternalMemoryRead/Write=32`（外部读写各 32 B/cycle，1250 MHz 下即 40 GB/s）、`l2MemSize=536870912`（512 MiB L2）、`dataMemSize=1 MiB`、`weightsMemSize=256 KiB`、`multipliers=4096`、`useDoubleBufferForL1Weights=1`/`useDoubleBufferForL2Weights=1`、`maxOutstanding=64`、`maxBurstSize=11`（即 2048 B 突发）。架构规格 V1.6.6 记录产品能力——外部 AXI 端到端**上限 512 BPC**、每条 SysDMA 32 BPC（256/512 bit）、最多 8 条、L2MSS DMA 走 L2M/DDR、L1MSS DMA0-7 走 L1↔L2、DDR→L2 BPC 已从 256 提至 512。由此得到口径推论：0.8 TB/s@750 MHz 折 1066 B/cycle，**超出单 NPM 512 BPC 规格上限**，与「每 DIMM 16 个 PIM × 约 50 GB/s」的 DIMM 侧聚合口径吻合（50 GB/s@750 MHz 折 64 B/cycle，在规格内）——带宽档位与反推必须区分「每核有效、每核规格上限、DIMM 聚合」三层口径（0.8T 归属列 §九）。analyzer 大任务实测进一步约束拟合语义：`mlp_gate_proj` 任务权重 22,544,384 B、`task_engine_mac_count=721,420,288`、`task_total_processing_cycles=22,016`——即 **32,768 MAC/cycle（INT8 网格满利用，与 TDF 32K INT8 MAC 一致）**；权重外部周期 151,304 折 **148.8 B/cycle，远超 32 BPC 外部读**，证明 analyzer 的 `external` 口径含 L2 命中（L2 权重双缓冲 + 4 组 L2 权重缓冲），拟合斜率的语义是「有效权重供给带宽」而非纯 DDR 带宽；且该任务 `processing_and_dma=156,880 < processing+weights_dma=173,320`，双缓冲重叠存在——genesim 逐条串行累加的模型与真机重叠行为有结构性口径差，需在报告边界声明。另注意厂商 E2E 图为量化口径（gate_proj 权重 22,544,384 B ≈ 45,358,080 元素 × 0.5 B，量化打包；KV 为 int8），与本仓 FP16 流水线不同：DMA 斜率按「每字节」拟合可跨口径迁移，计算单价必须按 MAC 网格归一化后迁移（见 4.4）。还需澄清拟合观测的来源链：`analyzer_tiles*` 的生产者是厂商 L2A 分析器（Python 模型，其 `vbu_L2_analyzer_python_sim` 配置为外部 32 BPC、双缓冲、`hw_cfg/37016/*` 三份配置均 `multipliers=8192`@1250 MHz），`CycleEstimation.csv` 的生产者才是 TCS 仿真器——两者是不同来源，拟合锚点取前者、用后者做单元级交叉核对（4.3）。

**CEVA 特性→全链路参数映射矩阵（本轮补齐，R1/R2 的对齐基准）**：把已核实的 CEVA 硬件特性逐字段对到三仓消费点，未对齐项即本设计动作，如表 1 所示。

　　表 1　CEVA 特性与画像/编译字段的对齐状态

| 字段（消费点） | 现值 | CEVA 证据（来源） | 本设计动作 |
| --- | --- | --- | --- |
| `clock_period_ns`（genesim 计时） | 0.63 假设 | 产品 750 MHz=1.3333 ns（甲方）；L2A/TCS 平台 1250 MHz=0.8 ns（cnnha）；VPU 域疑 500 MHz（target 名 `vpu500`，未证实） | 分析画像取 1.3333（origin=customer），平台口径入报告（§九-10/12） |
| `LOADN/STOREN_PER_BYTE` | 0.125/0.1 假设 | 外部读写 32 BPC（cnnha）→ 纯 DDR 下界 0.03125 cycles/B；有效供给拟合值（analyzer 实测 148.8 BPC，含 L2） | 拟合写回（4.3/4.4） |
| `multipliers`（放置粗估峰值） | 4 假设 | **8192**（L2A `hw_cfg/37016/*` 三份配置一致，即 FP16 MAC 网格；INT8 32K 见 TDF） | **改为 8192**（FP16 口径，origin=ceva_measured；4.4） |
| `wram_bytes_per_dpu`（算子编译分块预算） | 65536 假设 | CEVA L1：`dataMemSize` 1 MiB + `weightsMemSize` 256 KiB（cnnha，引擎级） | 概念映射待确认（§九-13），确认前保留并声明 |
| `dma_align` | 64 假设 | 架构规格对齐值曾更新；`busWidth` 256 bit=32 B | 口径待确认（§九-13） |
| `max_bulk_transfer_bytes` | 16320（trace 14 位立即数上限） | `maxBurstSize=11` → 2048 B 突发（cnnha） | 拟合 `transfer_count` 与突发分解保持同口径（4.3），值本身不先验修改 |
| `num_tasklets`（FlagTree `TritonPIMTypeConverter` 布局并行度） | `export_pp_placement.py:55` 硬编码 `NUM_TASKLETS=4`；tune 搜 [4,8] | CEVA 无 tasklet 概念，物理锚待定（候选：引擎权重共享数、QMAN/BMAN 组） | **导出侧参数化**（4.4、5.1），锚定列 §九-14 |
| `cluster_memory_bytes`/`local_memory_bytes` | 8e9 | 甲方 8 GB（进制待确认）；TDF DDR 3983 MB 属 GC 画像口径 | 保持 + 待确认 |
| `engines_per_core` | 4 | TDF `Number Of Engines=4` | 已 ceva_measured，不动 |
| `tile_size`/`chunk_size`/`mac_width` | 32/16/8 | analyzer `Number_of_tiles_per_dimension` 佐证 | 拟合校验，不先验修改 |
| `links`（HOST↔PIM、跨簇） | 64/128 Gbps 假设 | SensPro `Multi-Core Communication Interface=8`（TDF，核间接口数）；HOST 带宽参考 UPMEM | 待确认（§九-2/4） |
| `bytes_per_element` | 2 | 厂商图量化口径（权重约 0.5 B/元素、KV int8） | FP16 流水线保持 2，报告声明口径差 |
| `contracts/gml_hw_constants.py`（GML 功能单元常量） | 已对齐厂商参考 | NMU/FPSU/KANTOR/Pooling/ACT/VPU 单元族（与 CycleEstimation 单元名同族） | 不改；作提取器映射表的交叉锚（4.3） |

**FlagTree 下发链（零改动依据）**：算子编译预算经 `PIMHardwareConfig`（`contracts/op_contract.py:49-58`）→ `opcompiler_bridge/pipeline.py:75-82,131-155` 写入模块属性 `pim.wram-bytes/mram-bytes/dma-align` → `TileToBudget.cpp:1530-1544` 读取；`opcompiler_bridge/` 全目录 grep `clock_period_ns|cycle_costs` 零命中，时钟与周期表只经 `genesim_overrides()` 进仿真。

**基准负载能力（已具备）**：genesim `scripts/trace_generator.py --fixed` 支持任意并发同时到达（`trace_ir.py:465-505` 共享 `fixed_arrival_time_ns`），64 并发×输入 128×输出 256 可一条命令生成。

## 三、总体设计

### 3.1 总体设计概述

　　要解决的问题有三个：其一，机器形状从 1×64 改为 8×8 而不破坏「正式机器必须用满全部核」的防呆体系；其二，代价模型参数从假设升级为有真机证据的拟合值并保证只影响仿真、不扰动编译产物；其三，把六类扫描与反推组织成可复现、可追溯的实验流水。当前不足是四处单设备契约阻断 8×8、观测数据与抽象原语之间没有提取管道、扫描配置未按基准负载组织。技术路线是「契约白名单 + 配置级拓扑 + 观测提取器 + 既有扫描/校准基建复用」。

　　按 architect 纪律，三个关键决策均比较了至少两套候选形态：

| 决策点 | 候选 | 结论与理由 |
| --- | --- | --- |
| 机器形状契约 | A. `(设备数,簇数)` 形状白名单 `((1,1),(1,64),(1,128),(8,8),(4,16))`；B. 只校验总核数 ∈{1,64,128}；C. 保持 1×64 把 DIMM 建为簇分组 | 选 A。B 会让 2×32 等非物理形状静默通过，重蹈「静默少用核」 bug；C 违背已确认的「DIMM=设备、通信分层」需求，跨 DIMM 通信无法与 DIMM 内区分 |
| 跨 DIMM 通信 | A. 纯配置：画像 links 增加可选的无标记 `PIM_to_PIM` 直连链路，不配则自动 HOST 中转；B. 改 `node.py` 增加设备感知链路选择器 | 选 A。现有路由语义（无标记链路优先、否则 HOST 中转）精确覆盖需求，B 属投机抽象 |
| 拟合数据管道 | A. 新增提取器消费 analyzer_tiles*.json 生成 observations.jsonl；B. 解析 CycleEstimation.csv 并补 Task ID join；C. 人工挑点手改数值 | 选 A。analyzer 每任务周期+字节齐备；B 缺 join 表需改仿真器；C 绕过校准门禁、无证据链，正是 R1 禁止的 |

　　关键子问题与方法：对于契约扩展，采用形状白名单并把用满判据改为按总核数；对于参数拟合，采用「提取器 → calibrate_profile.py 拟合 → 阈值门禁写回」复用既有链；对于拓扑，采用配置级双链路（DIMM 内跨簇 + 跨 DIMM 可选直连/HOST 中转）；对于实验，采用冻结固定轨迹 + tune_sweep/tune_pipeline 两类既有入口执行扫描；对于结论，采用反推公式与扫描点互证。总体流程如图 1 所示。

```mermaid
flowchart TB
  subgraph M1["契约与拓扑（修改）"]
    A["形状白名单<br/>genesim config_loader/scheduler/export<br/>pim-compiler _validate_ceva"] --> B["画像 8×8 化 + 双链路<br/>ceva_64core_4e/1e.json"]
  end
  subgraph M2["拟合（新增+复用）"]
    C["提取器 extract_ceva_observations<br/>analyzer_tiles*.json"] --> D["calibrate_profile.py<br/>阈值门禁写回"]
    D --> B
  end
  subgraph M3["实验（复用）"]
    E["固定轨迹冻结<br/>64 并发 in128 out256"] --> F["tune_sweep 六类扫描<br/>tune_pipeline 切分枚举"]
    B --> F
  end
  subgraph M4["结论（新增）"]
    F --> G["反推公式 + 扫描互证"]
    G --> H["techdoc 性能瓶颈分析报告"]
  end
```

　　图 1　总体框架（M1/M2 可并行推进，汇合于画像落盘；M3 依赖拟合完成后的画像；M4 消费 M3 落盘数据）

### 3.2 与现有逻辑的衔接

　　接入全部发生在既有流程的既有阶段，数据流为「画像 → 契约放行 → 导出 → 精化 → 仿真/扫描 → 拟合回写」。首先改两侧契约（genesim `config_loader.py:153-193`、`export_fixed_pu_mapping.py:243-298`、`gene_sim_scheduler.py:3102-3114`；pim-compiler `hardware_profile.py:509-549`），使 8×8 形状合法；随后画像 JSON 改为 `num_pim_devices=8, clusters_per_device=8` 并更新链路与时钟，genesim 侧 `conf/ceva_64core_4e.yaml`、`conf/ceva_64core_1e.yaml` 同步同值。产物链自动跟随：`export_fixed_pu_mapping.py --num-dpus 64` 的 `divmod` 生成 (0,0)..(7,7)，`export_pp_placement.py` 与 `run_full_pipeline.py` 的默认值随画像推导，`refine_ir_with_flagtree.py --profile --placement` 的契约核对（`refine_profile.py:143-207`）逐项比对 mram/wram/dma_align/`compile_profile_sha256`。拟合回写只改画像 `cycle_costs/links/cpu_model/parameter_sources`，不触发重编（§二）。扫描经 `examples/tune/` 新配置消费同一固定轨迹。调用示例如下。

```bash
# 8×8 映射生成（genesim 仓）
python scripts/export_fixed_pu_mapping.py --num-stages 4 --num-dpus 64 \
    --out models/llama2_7b_tp16_pp4_plan.json
# 观测提取与拟合（pim-compiler 仓）
python scripts/extract_ceva_observations.py \
    --analyzer-root /home/jgfeng/ceva/gmls-device-1024/392111_E2E_Llama2_GMLs/GMLs \
    --profile contracts/profiles/ceva_64core_4e.json \
    --out test-results/ceva-calib/observations.jsonl
python scripts/calibrate_profile.py --samples test-results/ceva-calib/observations.jsonl \
    --training-dataset calib --validation-dataset heldout \
    --profile contracts/profiles/ceva_64core_4e.json \
    --thresholds examples/tune/ceva_thresholds.json \
    --simulation-summary <最优候选 results/summary.json> \
    --profile-out /tmp/profile_fitted.json --out /tmp/calib_report.json
```

### 3.3 模块划分与职责边界

　　涉及四个改动面：genesim 契约层（形状白名单与用满门禁）、pim-compiler 画像层（`_validate_ceva`、画像 JSON、提取器、扫描配置）、genesim 运行入口（conf 同步与 `run_all.sh` 参数化）、实验与报告层（无代码，配置与流程）。职责边界：形状白名单常量在两仓各定义一份（无共享包），运行时由 `refine_profile.verify_placement_contract` 交叉核对画像与放置一致性，漂移即报错；拟合只发生在 `calibrate_profile.py` 一个入口，提取器只做数据形态转换不做任何拟合；扫描只通过 `tune_sweep.py/tune_pipeline.py` 既有入口，不新增并行评估路径；报告数字的唯一来源是扫描落盘的 `results/summary.json` 族文件。

## 四、模块详细设计

　　整体按数据流拆为十个功能点：4.1–4.2 完成契约与拓扑（R2），4.3–4.4 完成拟合与画像（R1），4.5–4.8 组织实验（R3），4.9–4.10 形成结论与报告（R4/R5）。

### 4.1 CEVA 机器形状契约扩展为多设备白名单

　　为使 8 设备×8 簇成为合法的正式机器形状，同时保住「正式机器必须用满全部核」的防呆体系，需要把四处单设备硬约束改为形状组合白名单。现状是 genesim 三处（`config_loader.py:163` 限设备数为 1、`:323` 簇数白名单、`gene_sim_scheduler.py:3106` 用满判据只看簇数、`export_fixed_pu_mapping.py:263-283` 导出端拒绝多设备）与 pim-compiler 一处（`hardware_profile.py:509-549`）都写死单设备。方法是引入 `CEVA_MACHINE_SHAPES = ((1,1),(1,64),(1,128),(8,8),(4,16))`（两仓同定义），设备数与簇数改为组合校验，用满判据改为按总核数 `num_devices × clusters_per_device`；`divmod` 生成逻辑天然兼容 8×8 无需改动。该功能点对应需求 R2。

```python
# 原有（genesim/src/config_loader.py:161-167）
for path, allowed in (
    ("system.num_gpus", (0,)),
    ("system.num_pim_devices", (1,)),          # 设备数写死 1
    ("pim.clusters_per_device", CEVA_CORE_COUNTS),
    ...

# 目标（组合校验，同一错误串入 ceva_resource_count_errors）
CEVA_MACHINE_SHAPES = ((1, 1), (1, 64), (1, 128), (8, 8), (4, 16))
if (num_pim_devices, clusters_per_device) not in CEVA_MACHINE_SHAPES:
    errors.append(f"CEVA 形状 (设备×簇) 必须是 "
                  f"{'/'.join(f'{d}x{c}' for d, c in CEVA_MACHINE_SHAPES)}")
```

```python
# 原有（gene_sim_scheduler.py:3106-3108）
if clusters_per_device in CEVA_CORE_COUNTS:
    expected_cores = num_devices * clusters_per_device

# 目标（正式形状按总核数判用满，8 簇不再静默跳过门禁）
if (num_devices, clusters_per_device) in CEVA_MACHINE_SHAPES:
    expected_cores = num_devices * clusters_per_device
```

　　`export_fixed_pu_mapping.py:263-283` 的两条拒绝（`num_devices != 1`、`clusters_per_device not in CEVA_CORE_COUNTS`）合并为同一条形状白名单拒绝；pim-compiler `_validate_ceva` 同步放行白名单形状并保留「每簇 1 TensorPU、local_memory_bytes==cluster_memory_bytes、必备 HOST↔PIM 链路对」等既有约束。非 CEVA（generic/UPMEM）路径零改动；`(1,64)/(1,128)` 保留在白名单内，现有 `ceva_64core_*.yaml`、`ceva_128core_*.yaml` 与既有测试不受影响。

### 4.2 跨 DIMM 通信链路建模

　　为让通信瓶颈分析能区分「DIMM 内跨簇」与「跨 DIMM」两个层级，需要在画像 links 中显式表达两类链路。现状是 `conf/ceva_64core_4e.yaml` 只有一条 `PIM_Inter_Cluster`（128 Gbps、inter_cluster_only），1 设备下它承担全部跨簇流量；改 8 设备后跨设备流量会被 `node.py:187-200` 自动降级为 HOST 中转（两段 64 Gbps + 100 ns），仅有 debug 日志、无告警——语义正确但完全隐式。方法是在画像中保留 `PIM_Inter_Cluster` 表达 DIMM 内跨簇，并新增一条无标记 `PIM_to_PIM` 链路表达跨 DIMM 直连；甲方拓扑未确认前（需求待确认 5），默认**不配**直连链路、跨 DIMM 走 HOST 中转，并在 `parameter_sources.comm_config.links` 的 evidence 里写明「跨 DIMM 默认 HOST 中转，直连为扫描维度」；链路敏感性扫描同时覆盖「配/不配直连」两种形态。链路命名、带宽与延迟初值列入待确认，初值沿用现值并标 assumption。另需注意 `_validate_ceva` 要求 `inter_cluster_communication=direct` 的画像必含 (PIM,PIM) 链路对（`hardware_profile.py:545-549`），现 `PIM_Inter_Cluster` 已满足该契约，新增跨 DIMM 直连链路同为 (PIM,PIM) 域、与之兼容。该功能点对应需求 R2，配置落点 `contracts/profiles/ceva_64core_{4e,1e}.json` 与 genesim 两个 conf 的 `comm_config.links` 段，无路由代码改动（§二已证）。

### 4.3 真机观测样本提取器

　　为把 analyzer 数据接入既有校准链路，需要新增一个纯数据形态转换脚本 `scripts/extract_ceva_observations.py`。现状不存在任何从参考树提取观测的代码，而 `calibrate_profile.py` 只认 `observations.jsonl`（schema 见 §二，DMA 样本单位必须为 cycle）。方法是遍历 `gmls-device-1024` 参考树的 195 个 `analyzer_tiles*` 文件（文件名含空格，glob 通配处理；层级 `analyzer_sequences → Sub_Sequence_N → Task_N`，每任务含 `Engine_0..N` 与 `Tile_0..N` 子结构），按任务生成三类样本：DMA 读（`kind=dma`、`features.operator=MRAM_READ`、`observed=task_total_weights_dma_L1_L2_external_cycles`、`total_bytes=task_weights_byte_count+bias+aux`、`unit=cycle`——只用外部口径字段，片上 `L1_L2` 周期不入 DMA 样本）；DMA 写（`operator=MRAM_WRITE`——外部写只有 overhead 口径，首轮以 `task_total_output_dma_L1_L2_cycles` 对 `task_output_byte_count` 近似并在 `features` 标注 `scope=L1_L2_approx`，口径缺口列 §九）；计算（`kind=compute`、`target` 与 `artifact_phase` 由 `Task_Name` 语义名优先映射（矩阵类→`MAC`，`RMSNorm_*` 等按名字归入对应 cycle_costs 键），`task_op_type` 数值码做交叉校验，映射目标必须是画像 `cycle_costs` 既有键（写回契约 `_scale_fields` 取 `artifact_phase.upper()`），`observed=task_total_processing_cycles`、工作量口径用 `task_engine_mac_count` 换算为 `mac_count/mac_width` 个抽象单元）。两个拟合契约必须在提取侧满足：其一，`fit_dma_operator`（`genesim/scripts/calibrate.py:146-220`）拟合 `cycles = transfer_count×base + total_bytes×per_byte` 且做 **rank=2 强校验，两特征必须独立变化**——`transfer_count` 若取任务数或 `ceil(bytes/突发长)` 会与 `total_bytes` 共线导致拟合直接失败，因此 `transfer_count` 从任务的 `Tile` 结构与 `requested_l2_weights_buffers_per_engine` 推导真实搬运次数，并同时生成任务级与子序列/序列聚合级两层样本制造独立变化；若仍触发 rank 不足，回退两阶段拟合（大字节样本过原点拟斜率、小字节样本固定斜率拟基值），回退事件写入拟合报告。其二，`with_fields`/`build_profile` 对 `cycle_costs` 是**整字典替换**（`hardware_profile.py:302-336` 的 `data.update`），扫描与派生画像传入的 `cycle_costs` 必须是完整字典而非部分键。另加阶段级锚点样本（`performance_counters.txt` 的 decode 每步周期 × `ddr_output` 每层 bin 尺寸，粗粒度交叉核对）。`predicted` 字段一律由当前画像公式计算（`pim_trace_loader.py:496-508` 的 `base + data_bytes×per_byte×zone`，计算为原语单价×工作量），供加权拟合与误差统计复用。训练/留出划分按图（层）奇偶：偶数层图 `dataset_id=calib`、奇数层图 `dataset_id=heldout`（33 张 prompt 图与 32 张 decode 图天然分层，两侧 prefill/decode 均有覆盖）；`source=ceva_simulator`、`phase` 按图目录名 `prompt/decode` 填写。`Task_Name` 与 `task_op_type` 到抽象原语的映射表是该脚本的内嵌常量，并与 `contracts/gml_hw_constants.py` 的功能单元族（NMU/FPSU/KANTOR/Pooling/ACT/VPU）及 CycleEstimation 的 109 种单元名做三方交叉锚定，映射关系在拟合报告中逐条列出以便核对；另抽取若干大任务同时比对 L2A 分析器与 TCS 仿真器两源周期，验证「拟合锚点取 L2A、单元级交叉核对取 TCS」的来源链假设。该功能点对应需求 R1。

### 4.4 画像拟合校准与双画像落盘

　　为把拟合结果落成可信画像，需要先手工更新规格类参数、再跑校准写回周期类参数，最后按 MAC 网格归一化派生分析画像。现状是时钟、链路、主机模型全部 assumption 且无任何写回记录。方法是：第一步规格更新——`ceva_64core_4e.json` 的 `clock_period_ns` 改为 `1.3333333333`（750 MHz，origin=customer）、形状改 8×8、链路按 4.2；第二步跑 §3.2 的提取与校准命令（`passed` 需要 `--package/--artifacts/--scope` 齐备并绑定真实流水仿真 summary，缺省只出 `report_only`），`thresholds.json` 取 `{"median":0.30,"p90":0.50}`（分组继承全局兜底），`passed` 后 `--profile-out` 写回 `LOADN/LOADN_PER_BYTE/STOREN/STOREN_PER_BYTE`、被覆盖原语的 cycle_costs 与 `parameter_sources`（origin 升级 `fitted`，evidence 记 analyzer 文件与样本数）——**写回后的 4e 画像保持拟合原值，作为校准证据链基准（analyzer 图是 INT8 网格口径）**；第三步新增 `contracts/profiles/ceva_64core_1e.json`（1 engine 产品分析画像）：以拟合后 4e 画像为基线，计算原语单价统一 ×4（依据 TDF「32K INT8 MAC / 8K FP16/BF16 MAC」，拟合单价对应 INT8 网格、本仓 FP16 流水线用 8K FP16 网格；例如按实测 721,420,288 MAC/22,016 cycles 折算，INT8 网格每 8-MAC 抽象单元约 2.44e-4 cycles，FP16 主线即约 9.77e-4）、DMA 斜率原值保留（每字节口径可跨精度迁移）、改 `ceva.engines_per_core=1` 与 `target_name`，`parameter_sources` 记录网格换算依据；同步说明拟合斜率语义是「有效权重供给带宽（含 L2 命中）」，与 cnnha 外部 32 BPC、规格 512 BPC、0.8T 三层口径的对照作为发现写入报告，不硬改拟合值凑数。genesim 侧 `conf/ceva_64core_1e.yaml` 现为空放置（`compiler_placement_file: ""`），需用 1e 画像重生成 `tp16_pp4` 放置后填充。规格更新一步还包含两个同步修复：`multipliers` 从占位值 4 改为 8192（L2A `hw_cfg` 三份配置一致的 FP16 MAC 网格值，origin=ceva_measured——该值进入放置粗估峰值与效率分母，现值 4 属数量级错误）；`export_pp_placement.py:55` 硬编码的 `NUM_TASKLETS=4` 参数化为 `--num-tasklets`（缺省仍 4 保持现行为），值沿既有 sidecar 契约（`pim.num-tasklets`）流动，CEVA 物理锚定（引擎共享数/QMAN 组）列 §九-14，锚定后经 tune `space.op` 搜索确认。该功能点对应需求 R1（写回机制全部复用 `tune/calibration.py`）。

### 4.5 饱和并发基准负载冻结

　　为使所有扫描点可比，需要一条冻结的固定轨迹。现状是默认合成轨迹（10 请求、种子 0）并发低且受排队影响。方法是在 genesim 仓生成两条轨迹并纳入版本管理（`traces/` 下、报告记录 sha256）：饱和基准 `traces/ceva_bench_64r_in128_out256.json`（`trace_generator.py --fixed --num_requests 64 --input_len 128 --output_len 256 --is_prefill true --fixed_arrival_time_ns 0`，64 请求同时到达形成饱和排队，`max_inflight_requests` 默认 128 足以容纳）；单请求轨迹 `traces/ceva_bench_1r_in128_out256.json`（同参数 `--num_requests 1`）用于报告 TPOT 附线。`run_all.sh` 增加 `GENESIM_TRACE` 环境变量（缺省仍为现合成轨迹路径），扫描配置显式引用冻结轨迹路径。该功能点对应需求 R3。

### 4.6 硬件参数扫描矩阵与带宽档位换算

　　为覆盖需求点名的带宽、时钟、DDR4/DDR5 三个维度，需要把档位换算成 `tune_sweep.py` 可消费的字段值，且档位必须锚定在实测证据上。带宽维度按「每核」定义并设三层锚点：cnnha 外部读 32 BPC（纯 DDR 口径下界，750 MHz 下 24 GB/s）、0.8T÷16 PIM 的 DIMM 聚合折核（50 GB/s，口径待确认）、拟合有效供给值（analyzer 实测约 148.8 BPC，750 MHz 下约 112 GB/s，以实际拟合为准）、规格上限 512 BPC（384 GB/s）。具体新增四个扫描配置（`examples/tune/`，均指向冻结轨迹与 1e 分析画像、`core_policy: fixed_dpus`；扫 `cycle_costs` 时取值必须是**完整字典**——`with_fields` 整字典替换，见 4.3）：`ceva_sweep_bandwidth.yaml` 扫 `LOADN_PER_BYTE/STOREN_PER_BYTE`，每核档位 {24, 50, 112, 200, 384} GB/s（`per_byte = 750e6/带宽`，即 {3.125e-2, 1.5e-2, 6.7e-3, 3.75e-3, 1.953e-3} cycles/B，112 档以实际拟合值替换），报告换算聚合口径（×64）并同时给出需求原始聚合档 {0.1~1.6} TB/s 的折核对照（÷64 即 1.56~25 GB/s，位于最劣端）；`ceva_sweep_clock.yaml` 扫 `clock_period_ns` 档 {500,600,750,900,1000} MHz → {2.0,1.6667,1.3333,1.1111,1.0} ns，并做两种耦合模式各一轮——等比模式（周期表不变，带宽随时钟线性缩放）与恒定带宽模式（`per_byte` 随时钟同比放大、带宽 GB/s 不变），两轮差异即为「内存随主频等比扩频 vs 内存独立」的敏感性，报告需分别作图；`ceva_sweep_ddr.yaml` 扫 DDR 档位折算值——DDR 档位表按 DIMM/内存侧聚合解读（每核 16 通道口径：DDR4-2666→340.8 GB/s、DDR4-3200→409.6、DDR5-4800→614.4、DDR5-5600→716.8、DDR5-6400→819.2，换算 `per_byte=750e6/带宽`），**超过 512 BPC 单核上限的档位（614.4/716.8/819.2 GB/s）标注为仅聚合口径有意义**，单核有效档位按上限截断到 384 GB/s 另列；`ceva_sweep_comm.yaml` 扫 `links` 字段（跨 DIMM 链路带宽 ×{0.5,1,2}、`latency_base_ns` ×{0.5,1,2}、`inter_cluster_communication: [direct, host_relay]`、配/不配 `PIM_to_PIM` 直连）。每个扫描点落盘完整 `results/` 与 `sweep.jsonl/sensitivity.json/pareto.csv/report.md`，汇总脚本（报告阶段一次性，非新基建）按 `communication_time_s` 占比、本地访存占比、链路排队占比、主机编排占比分解首要瓶颈。该功能点对应需求 R3，全部复用 `tune_sweep.py`。

### 4.7 切分策略扫描

　　为回答 PP/TP 并行与切分的影响，需要枚举 64 核下全部合法切分组合。方法是在 `examples/tune/ceva_bench_strategy.yaml` 中以 `space.strategy` 枚举 `num_stages ∈ {2,4,8,16,32}`（对应 tp32_pp2/tp16_pp4/tp8_pp8/tp4_pp16/tp2_pp32；`num_dpus` 固定 64 满足用满门禁，约束依据：stages 整除层数 32、TP≤头数 32 且整除 heads/kv_heads/intermediate/vocab），`space.op/optimization/hardware` 关闭，`placement.enabled: false`（CEVA 一对一映射必须关），用 `tune_pipeline.py` 逐候选真实编译+仿真并按 `total_time_s` 排序。该功能点对应需求 R3。

### 4.8 INT8 敏感性对照

　　为给出 INT8 对达成目标的贡献档位而不动数值链路，需要一组口径明确、锚定在拟合证据上的成本缩放对照。现状 `bytes_per_element` 被排除在 sweep 白名单外（`tune/config.py:44-46`），且该参数不作用于 PIM MLIR 轨迹的实际字节（轨迹字节从编译产物计算），直接扫它会产出静默错误数字。方法是新增单点扫描配置 `examples/tune/ceva_sweep_int8sens.yaml`，以 1e 分析画像为基线做两个方向的换算（换算依据见 4.4 的网格归一化：拟合单价对应 INT8 网格、分析画像为 FP16 主线 ×4）：INT8 敏感档 = 计算原语单价除以 4（回到拟合的 INT8 网格单价）且 `LOADN_PER_BYTE/STOREN_PER_BYTE` 减半（权重/KV/激活 int8 对 fp16 的字节减半等效），`multipliers` ×4 同步（效率指标分母口径）；`cycle_costs` 取值给完整字典。扫描点 `parameter_sources` 自动降级 assumption，报告中明确标注「成本缩放敏感性，非量化链路实测」，并引用 analyzer 实测（INT8 网格 32,768 MAC/cycle、量化打包字节）作为缩放系数的证据来源。解析 roofline（每词元权重字节减半、算力 4 倍）在报告反推章节给出公式口径互证。该功能点对应需求 R3（INT8 对照档）。

### 4.9 百 tokens/s 目标反推与互证

　　为回答「硬件设计要满足什么条件」，需要一个与扫描数据互证的量化框架。方法是落一个纯计算脚本 `scripts/tokens_target_roofline.py`（只读画像与扫描落盘 JSON，输出 markdown 片段供报告引用）：按「每步必需字节（全模型权重一次读出 + 当前序列长度 KV 读出，FP16/INT8 两档）÷ 目标步长时间 ≤ 可用聚合带宽」反推最小带宽与最小核数，带宽条件按三层口径分别给出——每核有效供给（拟合值）、每核规格上限（512 BPC，750 MHz 下 384 GB/s，作为单核物理约束）、DIMM 聚合（0.8T 假设口径），并核对所求带宽是否超出 512 BPC（超出即说明单核不可达、必须靠核数摊）；按「每步浮点量 ÷ 每核 FP16 12.3 TFLOPS（8K MAC×750 MHz）/INT8 49 TOPS（32K MAC×750 MHz）」反推算力条件；按「TP 归约每步字节 × 目标步频」反推链路条件。互证规则：结论必须落在扫描覆盖区间内，与至少一个扫描点方向一致，不外推。该功能点对应需求 R4。

### 4.10 性能瓶颈分析报告生成

　　为交付最终报告，需要按 techdoc 技能的交付流程组织全部素材。方法是：报告输入为冻结轨迹 sha256、拟合报告（`/tmp/calib_report.json` 定稿归档）、全部扫描目录（`sweep.jsonl`/`sensitivity.json`/`report.md`/各点 `results/summary.json`）、反推脚本输出；写作走 `/home/jgfeng/.claude/skills/techdoc` 技能（通用模式），输出 `docs/techdoc-ceva-perf-bottleneck-<日期>.md`，五部分结构（评测目标/评测方法及命令/评测性能数据/瓶颈分析实验数据或作图/结论与软硬件建议）与格式约束（段落式、章节总起段、段首两个全角空格、总体框架流程图前置引导段、图表带标题与连续标号、杜绝中英文混排）按需求 R5 执行；报告中的每个性能数字在成文后与落盘 JSON 逐项复核一轮（校对清单：数字出处路径、扫描点身份、画像版本）。该功能点对应需求 R5。

## 五、改动汇总

　　涉及两个代码仓库（genesim 契约层与运行入口、pim-compiler 画像层与工具脚本）加一个纯配置面（`examples/tune/`、画像与 conf JSON/YAML），FlagTree 零代码改动。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
|----------|----------|--------------|----------|--------|
| genesim/src/config_loader.py:153-193,323 | 修改 | 形状白名单 `CEVA_MACHINE_SHAPES` 替换设备数 `(1,)` 与簇数白名单两处判据 | CEVA 校验层；非 CEVA 不变 | P0 |
| genesim/src/scheduler/gene_sim_scheduler.py:3102-3114 | 修改 | 用满判据改为形状白名单内按总核数 | 放置校验 | P0 |
| genesim/scripts/export_fixed_pu_mapping.py:243-298 | 修改 | 一对一分支的两条单设备拒绝合并为形状白名单拒绝 | 映射导出 | P0 |
| genesim/conf/ceva_64core_4e.yaml、ceva_64core_1e.yaml | 修改 | 8×8 形状、双链路、750 MHz、拟合值同步；1e 填充放置路径 | 直接运行入口 | P0 |
| genesim/run_all.sh | 修改 | `GENESIM_PROFILE/GENESIM_PLACEMENT/GENESIM_TRACE` 环境变量化（缺省现值） | 一键入口 | P1 |
| genesim/traces/ceva_bench_*.json | 新增 | 冻结基准轨迹两条 | 扫描与报告 | P0 |
| pim-compiler/contracts/hardware_profile.py:509-549 | 修改 | `_validate_ceva` 放行形状白名单 | 画像校验 | P0 |
| pim-compiler/contracts/profiles/ceva_64core_4e.json | 修改 | 8×8、750 MHz、双链路、`multipliers=8192`、拟合写回 | 全链路 | P0 |
| pim-compiler/contracts/profiles/ceva_64core_1e.json | 新增 | 1 engine 产品分析画像 | 分析口径 | P0 |
| pim-compiler/scripts/extract_ceva_observations.py | 新增 | analyzer→observations.jsonl 提取器（含单元→原语映射表，与 gml_hw_constants 单元族交叉锚） | 拟合输入 | P0 |
| pim-compiler/scripts/export_pp_placement.py:55,198 | 修改 | `NUM_TASKLETS` 硬编码参数化为 `--num-tasklets`（缺省 4 保持现行为） | 导出链 | P1 |
| pim-compiler/scripts/tokens_target_roofline.py | 新增 | 目标反推纯计算脚本 | 报告结论 | P1 |
| pim-compiler/examples/tune/ceva_sweep_{bandwidth,clock,ddr,comm,int8sens}.yaml、ceva_bench_strategy.yaml、ceva_thresholds.json | 新增 | 六类扫描配置与阈值文件 | 实验 | P0 |
| pim-compiler/tests/test_hardware_profile.py 等 | 修改/新增 | 见 §7.1 | 测试 | P0 |

### 5.2 新增/修改的数据结构

　　`CEVA_MACHINE_SHAPES: tuple[tuple[int,int], ...] = ((1,1),(1,64),(1,128),(8,8),(4,16))` 在两仓各一份（genesim `config_loader.py`、pim-compiler `hardware_profile.py`），语义为「正式 CEVA 机器的合法 (设备数, 每设备簇数) 组合，总核数为机器身份」；`(1,64)/(1,128)` 保留使既有配置与测试等价于改动前行为。画像 JSON 无 schema 变更，仅值更新与 links 追加可选 `PIM_to_PIM` 项。观测样本完全复用 `CalibrationSample` schema，不新增结构。

### 5.3 接口变更

　　无函数签名变更。行为变化两处：`export_fixed_pu_mapping.py` 接受白名单内多设备形状（原为直接拒绝）；`ceva_resource_count_errors` 的错误文案从单设备口径改为形状组合口径。`run_all.sh` 新增三个环境变量，缺省值等价于改动前行为。下游调用方（`run_full_pipeline.py`、`refine_profile.py`、tune 链）零改动。

## 六、实施计划

### 6.1 阶段划分与依赖

　　M1 契约与拓扑（本设计 4.1/4.2，约 3 天）：两仓白名单扩展、画像 8×8 化与双链路、conf 同步、`run_all.sh` 参数化。M2 拟合（4.3/4.4，约 4 天，与 M1 并行启动）：提取器开发与单测、规格参数手工更新、校准跑通与写回、1e 画像落盘。汇合点：M1+M2 完成后跑一次端到端联合验证（`run_full_pipeline.py --num-stages 4` 与 `./run_all.sh`，L2 级）。M3 实验（4.5–4.8，约 5 天）：轨迹冻结、六个扫描配置编写与执行、数据落盘归档。M4 结论与报告（4.9/4.10，约 3 天）：反推脚本、互证、techdoc 成文与数字校对。

### 6.2 任务拆分与并行化分析

　　任务单元与依赖 DAG 如下（→ 表示依赖）：T1 genesim 契约扩展〔config_loader+scheduler+export_fixed_pu_mapping，三文件同仓同语义，单任务串行〕；T2 pim-compiler `_validate_ceva` 扩展 + 画像 8×8 化 + conf 同步〔与 T1 共享白名单常量语义，设计定死后可并行，但 T2 的画像 JSON 与 T5 的写回同文件〕；T3 `run_all.sh` 参数化〔独立，依赖 T2 的画像路径存在〕；T4 提取器开发+单测〔完全独立，可最早开始〕；T5 规格更新+校准执行+写回〔依赖 T4；与 T2 在画像文件上串行，合并顺序 T2→T5〕；T6 1e 画像+1e 放置重生成〔依赖 T5〕；T7 轨迹冻结〔独立〕；T8 扫描配置编写〔依赖 T6、T7〕；T9 扫描执行〔依赖 T8；仿真独占机器资源，各扫描串行执行〕；T10 反推脚本+互证〔依赖 T9 数据〕；T11 报告〔依赖 T10〕。共享可变状态检测：T2 与 T5 共写 `ceva_64core_4e.json` 必须串行；T1 三文件共改一个白名单常量语义必须单任务；其余单元无共享写文件。合并点回归级别：T1+T2 合并跑 L0（`python -m pytest tests/ -q -k "not llama2_7b"` + genesim `./run.sh --test sim`）；T5 后跑 L2（`run_full_pipeline.py --num-stages 4` + `./run_all.sh`）；T8 后跑 L1（`python -m pytest tests/ -q -k "llama2_7b"`，因策略扫描触发多组合编译）；T9/T10/T11 无代码合并，以数据完整性检查代替。

### 6.3 每阶段的回归门槛

　　M1 门：L0 全绿 + 8×8 映射端到端生成（`export_fixed_pu_mapping.py --num-dpus 64` 产出 64 项 (0,0)..(7,7)）+ genesim `--dry-run` 结构检查通过 + 既有 1×64/1×128 配置行为不变（`ceva_128core_4e.yaml` dry-run 仍过）。M2 门：拟合报告生成且留出集阈值判定通过（或如实 `report_only` 并在报告声明）；画像 `parameter_sources` 的 assumption 项数下降且每处升级有 evidence；`compile_profile_sha256` 拟合前后不变（证明确实只影响仿真）。M3 门：每维度 ≥3 个有效点、每点有 `sim_key/run_manifest`、sweep.jsonl 状态全 success。M4 门：报告五部分齐备、抽样数字与落盘 JSON 一致、结论不超出扫描覆盖区间。

## 七、验证与测试方案

　　验证分四层：单元测试（秒级，契约与纯函数）、集成验证（dry-run 与产物链）、端到端（L1/L2 命令）、判据核对（数据与报告一致性）。

### 7.1 单元测试清单

| 测试文件 | 用例 | 步骤与预期 |
| --- | --- | --- |
| genesim tests/sim/test_config*.py（新增） | 形状白名单正反 | 构造 (8,8) 配置过校验；(2,32)、(8,16) 报「必须是 1x1/1x64/1x128/8x8/4x16」错误串 |
| genesim tests/sim/test_export_fixed_pu_mapping.py（扩展） | 8×8 一对一 | `--num-dpus 64` + 8×8 配置产 64 项映射，`dpu_to_cluster == [divmod(i,8) for i in range(64)]`；非白名单形状退出码非 0 |
| genesim tests/sim/test_compiler_placement.py（扩展） | 用满判据总核数化 | 8×8 配置下 sidecar 只映射 32 DPU 时报「必须用满全部 64 核」；1×64 旧行为不回归 |
| genesim 新增 conf 一致性测试 | conf↔画像同源 | 断言 `conf/ceva_64core_4e.yaml` 的形状/时钟/周期表/links 关键值 == 画像 `genesim_overrides()` 投影 |
| pim-compiler tests/test_hardware_profile.py（扩展） | `_validate_ceva` 放行 | 8×8 画像通过；(2,32) 拒；`generic.json`（8×8×16 非 CEVA）不受影响 |
| pim-compiler tests/test_extract_ceva_observations.py（新增） | 提取器 | 构造最小 analyzer fixture：断言 DMA 样本 `unit=cycle`、features 三元组齐全、`predicted` 等于画像公式值、奇偶层分属 calib/heldout、prefill/decode 双侧有样本；`transfer_count` 与 `total_bytes` 在样本集内独立变化（秩=2），人为构造共线 fixture 时断言触发两阶段回退并在报告登记；无 `task_op_type` 可识别映射时该任务被跳过并计数 |
| pim-compiler tests/test_hardware_profile.py（扩展二） | 网格归一化派生 | 以拟合假画像（MAC=2.44e-4）派生 1e 分析画像，断言计算原语单价 = 拟合值×4、DMA 斜率不变；`with_fields(cycle_costs=部分字典)` 断言被完整字典语义覆盖或报错 |
| pim-compiler tests/test_export_pp_placement_budget.py（扩展） | tasklets 参数化 | `--num-tasklets` 缺省仍为 4（现行为不变），显式传值时 sidecar 的 `pim.num-tasklets` 跟随；画像 `multipliers` 断言更新为 8192 后 `genesim_overrides` 投影一致 |
| pim-compiler tests/test_tokens_target_roofline.py（新增） | 反推公式 | 手推算例：给定权重字节、目标 100 tok/s、并发 64，断言最小带宽/核数输出与手算一致 |

### 7.2 集成验证

　　genesim `uv run python src/main.py --config conf/ceva_64core_4e.yaml --dry-run` 通过；`export_fixed_pu_mapping.py → export_pp_placement.py --measure-kernel-tiles → refine_ir_with_flagtree.py --ir-level pimir --profile --placement` 产物链在 8×8 下跑通且 sidecar 的 `dpu_to_cluster` 为 64 项二元组；`./run.sh`（conf/ceva_64core_4e.yaml）日志出现 65 available / 65 used resources；`./run_all.sh --force` 一键链在参数化后缺省行为与现状一致（除画像更新带来的预期数值变化）；`tune_pipeline.py --config examples/tune/ceva_bench_strategy.yaml --dry-run` 枚举出 5 个合法组合。

### 7.3 验收标准

　　逐项对应需求：R1 以拟合报告 + 留出集阈值 + `parameter_sources` 升级记录验收（不达标时 `report_only` + 声明为有效兜底路径）；R2 以 dry-run、8×8 映射、用满校验、conf↔画像一致性测试、`compile_profile_sha256` 前后比对验收；R3 以六类扫描落盘数据（每维度 ≥3 点、可复现命令、`sim_key` 可追溯）验收；R4 以反推脚本输出 + 扫描互证点验收；R5 以 techdoc 生成、五部分齐备、数字与 JSON 一致验收。回归命令引用 CLAUDE.md 原文：`python -m pytest tests/ -q -k "not llama2_7b"`、`python -m pytest tests/ -q -k "llama2_7b"`、`python scripts/run_full_pipeline.py --num-stages 4`、genesim `./run.sh --test` 与 `./run_all.sh`。

## 八、对需求文档的修正记录

1. 　　需求 R1「DMA 基值与每字节斜率按日志中不同字节数传输的周期做线性拟合（CycleEstimation.csv）」→ 实测修正：CycleEstimation.csv 只有单元级周期、无传输字节，Task ID 无 join 表；拟合数据源改为 L2A 分析器 analyzer_tiles* 逐任务数据（真源为 gmls-device-1024 参考树，195 文件覆盖 66 图，每任务字节与分口径周期齐备；本设计初稿误记 567 文件与错误路径，校对轮已逐文件复核），CycleEstimation.csv 仅作单元级交叉参考。依据：§二真机标定数据实测。  
2. 　　需求待确认 6（时钟域）部分解决：仿真平台 `cnnha` 配置 `frequencyOfNPM=1250` MHz 与产品 750 MHz 并存；拟合样本以周期为单位（`unit=cycle`），不受频率影响；分析画像按甲方 750 MHz 口径，与真机墙钟秒级对拍时需按 1250 MHz 换算，报告中单列说明。  
3. 　　需求背景称「genesim 侧已有 ceva_64core_1e.yaml」→ 实测其 `compiler_placement_file` 为空且 cycle_costs 与 4e 完全相同，1e 分析口径需本设计 4.4 的画像+放置重生成后才可运行。  
4. 　　需求 R3 的 INT8 对照实现方式修正：`bytes_per_element` 不在 sweep 白名单且不作用于 PIM MLIR 轨迹字节，直接扫描会产出静默错误数字；改为 4.8 的成本缩放单点扫描 + 报告解析口径，并在结果中标注敏感性属性。  
5. 　　初稿 INT8 缩放「MAC ×0.25」为手工口径 → 实测 32,768 MAC/cycle（INT8 网格满利用）后改为网格归一化：拟合单价即 INT8 口径、FP16 主线 ×4、INT8 敏感档回用拟合值（4.4/4.8）。  
6. 　　初稿带宽档位按聚合 {0.1~1.6} TB/s 定义 → 实测规格上限 512 BPC、cnnha 外部 32 BPC 后改为每核口径 + 三层锚点，0.8T 折 1066 B/cycle 超单核上限、倾向 DIMM 聚合口径（4.6、§九-1）。  
7. 　　初稿未区分 analyzer `external` 口径的 L2 命中 → 实测 148.8 B/cycle（≫32 BPC）与双缓冲重叠后，拟合斜率语义改为「有效权重供给带宽」，串行累加模型与真机重叠的口径差列入报告边界（§二、4.4）。  
8. 　　初稿 `transfer_count` 取任务数 → `fit_dma_operator` 的 rank=2 强校验会因与 `total_bytes` 共线直接失败，改为 Tile/权重缓冲推导真实搬运次数 + 双层样本 + 两阶段回退（4.3）。  
9. 　　画像 `multipliers=4` 属数量级错误 → 实测修正：L2A 分析器 `hw_cfg/37016/` 三份配置均 `multipliers=8192`（FP16 MAC 网格），规格更新一步改为 8192（4.4、表 1）。  
10. 　　拟合观测来源澄清：`analyzer_tiles*` 由 L2A 分析器（Python 模型，外部 32 BPC、双缓冲、multipliers=8192）产生而非 TCS 仿真器，`CycleEstimation.csv` 才是 TCS 产物；设计按「拟合锚点取 L2A、单元级交叉核对取 TCS」并加大任务两源抽样比对（§二、4.3）。  
11. 　　`export_pp_placement.py:55` 硬编码 `NUM_TASKLETS=4` 与「画像同源」原则冲突 → 参数化为 CLI 参数并沿 sidecar 契约流动，CEVA 物理锚定列待确认（4.4、表 1、§九-14）。  

## 九、待确认事项

1. 　　0.8 TB/s 的确切口径（每核聚合还是整机、单向还是读写合计、是否含刷新/纠错损耗）：影响带宽档位锚点与 R4 反推结论的分母。本轮新证据：折 1066 B/cycle 超出架构规格单 NPM 512 BPC 上限，与「每 DIMM 16 PIM × 约 50 GB/s」聚合假设吻合，倾向聚合口径但须甲方确认。  
2. 　　跨 DIMM 互连拓扑（直连链路还是 HOST 中转、带宽与基础延迟）：未确认前按 4.2 的 HOST 中转默认假设执行。  
3. 　　单核 8 GB 的十进制/二进制口径：画像现按 8,000,000,000 B 假设，影响容量结论。  
4. 　　HOST 访问 DDR 参考 UPMEM 线性读写带宽的取值与 64 核放大口径：影响 HOST↔PIM 链路初值。  
5. 　　1e 产品与 4e 仿真平台的 DMA 通道/成本差异（TDF 记录 4e 目标有 2 条 engine read DMA）：1e 画像沿用 4e 拟合值的等价性未证实，需甲方确认或后续 1e 平台实测。  
6. 　　候选形态落选理由登记：形状契约 B（只校验总核数）防呆弱、C（保持 1×64）违背已确认拓扑口径；跨 DIMM 通信候选 B（改路由代码）属投机抽象；拟合管道候选 B（解析 CycleEstimation.csv）缺 join 表、C（人工手改）无证据链——均不采用，如需复议以此为起点。  
7. 　　提取器的单元→抽象原语映射表（`Task_Name`/`task_op_type` 映射到哪些 cycle_costs 键）需在拟合报告评审时由技术负责人确认，映射错误会系统性偏移计算类拟合；compute 样本的 `artifact_phase` 必须为画像既有键（写回契约），映射与相位对齐一并评审。  
8. 　　饱和基准负载参数（64 并发、输入 128、输出 256、同时到达）冻结前是否需甲方认可。  
9. 　　分析器写方向外部 DMA 周期只有 overhead 口径（`task_total_write_data_dma_external_overhead_cycles`），STOREN/STOREN_PER_BYTE 拟合以 L1_L2 输出口径近似（4.3 的 `scope=L1_L2_approx` 标注）是否可接受，或需补跑真机定向微基准覆盖，需技术负责人定夺。  
10. 　　产品 750 MHz（甲方口径）、NeuProM Brief 的 NPM16K 宣传 1.1 GHz、仿真平台 1250 MHz（`cnnha_upd_b.cfg:15`）三方并存；拟合按周期数不受影响，但报告的秒级结论与真机墙钟对拍时需按 1250 MHz 换算并单列说明。  
11. 　　analyzer 的 `external` 口径含 L2 命中（实测权重供给 148.8 B/cycle ≫ 外部 32 BPC），拟合斜率作「纯 DDR 带宽」解读的边界需在报告声明；若甲方要求纯 DDR 口径拟合，需按 `l2MemSize=512 MiB` 命中率折算或补定向微基准。  
12. 　　genesim 单时钟抽象（`clock_period_ns` 全局一个）与真机多时钟域（NPM 引擎、SensPro VPU/控制器、DMA）的差异：本轮按引擎域统一处理，域间差异若甲方给出分域参数再拆分。  
13. 　　画像 `wram_bytes_per_dpu`（现 64 KB）到 CEVA 存储层的映射未确认：cnnha 引擎级 L1 有 `dataMemSize` 1 MiB 与 `weightsMemSize` 256 KiB（另有双缓冲占用），若「WRAM=引擎 L1 数据存储」成立则现值差 16 倍、直接影响算子编译分块预算；`dma_align` 的口径（32 B 总线宽 / 64 / 2048 突发）同项确认。  
14. 　　`num_tasklets` 在 CEVA 语境的物理锚（引擎权重共享数、QMAN/BMAN 组数、或恒为 1）未确认；锚定前保持缺省 4 并声明。  
15. 　　L2A 分析器模型与 TCS 仿真器的一致性假设（拟合锚点来自前者）：若两源抽样比对偏差超拟合阈值，需改用 TCS 侧定向测量或声明来源边界。    

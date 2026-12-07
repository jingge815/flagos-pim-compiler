# 技术文档：CEVA 架构特性全链路对齐与 Llama-2-7B 推理性能瓶颈分析

> 文档编号：techdoc-ceva-perf-bottleneck-20261205  
> 创建日期：2026-12-05  
> 修订：2026-12-07（评测产物改为整体不入库：`.gitignore` 的交付白名单与 `scripts/aggregate_ceva_bench.py` 的 `--check-delivery` 已删除，复现命令同步去掉该参数，证据归档到仓外；文中交付检查与交付可见性的表述是 12-05 当时的状态，现行做法见 docs/ceva-bench-evidence-policy-20261207.md）  
> 关联文档：request-ceva-perf-bottleneck-20261121、design-ceva-perf-bottleneck-20261121、implement-ceva-perf-bottleneck-20261121、implement-vendor-device-align-20261128、implement-phase-bench-20261129、implement-phase-bw-model-20261201、review-phase-op-eval-20261128-round06 至 review-phase-op-eval-20261205-round23（两需求合并评审，本需求面向的问题见 7.4）、techdoc-ceva-perf-bottleneck-20261202（性能瓶颈分析报告，本文第五章数据的详细版）、techdoc-ceva-perf-bottleneck-20261123 与 20261130（历史版本，原样保留）  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、flagOS-installers/FlagTree（算子编译器，本期零改动）  
> 代码基线：flagos-pim-compiler main@1ec124f、genesim fjg-dev@e7c2020，两仓均含未提交改动，且与 phase-op-eval 需求的改动叠加在同一工作区；FlagTree develop@a53187033 零改动  
> 核心目标：把 genesim 代价模型的硬件参数从工程假设升级为有证据的拟合值，把 64 核机器形状修正为贴合 DIMM 拓扑的多设备契约并贯通三仓同步，在统一的饱和并发负载上系统扫描带宽、时钟、DDR 代际、通信链路与切分策略，回答"聚合吞吐达到上百词元每秒需要什么软硬件条件"  

## 一、概述

### 1.1 背景与问题

　　本需求的核心目标是让 genesim 的评估模型拟合 CEVA 芯片的真实特性，并在此基础上给出 Llama-2-7B 推理的性能瓶颈分析与上百词元每秒的硬件设计条件。现有基础是图编译、算子编译到 genesim 仿真的全链路已经打通，`contracts/profiles/ceva_64core_4e.json` 这份硬件档案是跨仓同步的唯一真源，扫描基建 `scripts/tune_sweep.py` 也已存在。关键差距在于档案里 30 项参数来源有 29 项只是工程假设，时钟按约 1587 MHz 假设而真实芯片是 750 MHz，反推的单核访存带宽与厂商标称相差约 63 倍；机器形状是 1 设备乘 64 簇，与一条 DIMM 内存条即一个设备的物理拓扑不符；更从未按本目标系统执行过扫描。本需求要求在不改数值正确性链路、不做 INT8 量化编译改造的前提下，完成参数拟合、契约同步、六类扫描、目标反推与报告成文。

### 1.2 方案摘要

　　围绕上述目标，总体采用"先让参数可信，再让拓扑正确，最后用受控实验回答问题"的路线。图编译器主仓用真机分析器日志提取观测样本，经既有校准工具拟合后写回硬件档案，并把机器形状扩展为多设备白名单，由同一档案派生出拟合用的 4 Engine 档与分析用的 1 Engine 档；genesim 消费同一契约，按总核数判定资源用满，并把 Host 与 DPU 之间的链路改为按传输尺寸查表的邮政模型；调优与扫描基建把 phase 域代价接入泳道配置，22 条泳道并行跑完六类扫描与策略对照。最终交付一份经 roofline 反推（按每词元必需访存量反推硬件下限）与扫描互证的瓶颈分析报告，结论是通信链路是首要瓶颈，访存、DDR 代际与时钟在当前链路条件下全部被掩盖。

### 1.3 完成情况

　　需求文档的五条功能需求逐条对照见表 1。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | 代价模型按 CEVA 特性拟合升级 | 已完成 | `scripts/extract_ceva_observations.py:179` 的 `extract_observations()` | `tests/test_extract_ceva_observations.py` |
| R2 | 多设备拓扑契约与全链路配置同步 | 已完成 | `contracts/hardware_profile.py:32` 的 `CEVA_MACHINE_SHAPES` | `tests/test_hardware_profile.py` |
| R3 | 六类扫描实验矩阵与性能数据 | 已完成 | `scripts/run_phase_bench.sh:78` 的 `STAGE_TASKS` | `scripts/aggregate_ceva_bench.py` 交付检查 |
| R4 | 上百词元每秒的硬件条件反推 | 已完成 | `scripts/tokens_target_roofline.py:72` 的 `roofline_analysis()` | `tests/test_tokens_target_roofline.py` |
| R5 | 性能瓶颈分析报告成文 | 已完成 | `docs/techdoc-ceva-perf-bottleneck-20261202.md` | 五轮审核与数字逐项核对 |

　　需求共 5 项，全部已完成。本次实际验证（2026-12-05）主仓快速回归 2589 条通过、0 失败，硬件档案与调优六个测试文件 373 条通过，phase 域 30 个评测点的交付检查通过。当前遗留问题 9 条，详见第九章。

## 二、总体流程

### 2.1 总体流程图

　　本需求要回答的问题是"上百词元每秒需要什么软硬件条件"，而这个问题的答案只有在参数可信、拓扑正确的前提下才有意义。现有链路的参数是假设值，机器形状与物理拓扑不符，因此总体流程以两项前置改造为主线。首先，真机日志观测提取把厂商 L2A 分析器留下的 195 个逐任务数据文件整理成"周期对字节"的观测样本，经拟合校准后写回硬件档案。与此同时，机器形状契约把 1 设备乘 64 簇扩展为包含 8 设备乘 8 簇在内的白名单，两仓按同一契约判定，并由同一档案派生双档。然后，在冻结的饱和负载上执行六类扫描与策略对照，每个扫描点对应一条独立泳道。其次，聚合与交付检查逐点审计证据完整性。最后，roofline 反推与扫描互证给出硬件条件并汇入报告。如图 1 所示，"拟合校准与写回"与"六类扫描与策略泳道"是本需求区别于既有链路的两个关键环节，去掉任一个，报告的数字要么不可信，要么不存在。

```mermaid
flowchart LR
  A["真机日志观测提取<br/>逐任务周期与字节样本"] --> B["拟合校准与写回<br/>4e 与 1e 双硬件档案"]
  C["机器形状契约<br/>8 设备乘 8 簇白名单"] --> B
  B --> D["冻结饱和负载<br/>64 请求，输入补齐 256"]
  D --> E["六类扫描与策略泳道<br/>22 泳道并行"]
  E --> F["聚合与交付检查<br/>逐点证据审计"]
  F --> G["roofline 反推与互证<br/>上百词元每秒的条件"]
  G --> H["性能瓶颈分析报告"]
```

<p align="center">图 1　性能瓶颈评测总体框架</p>  

### 2.2 模块关系

　　本需求涉及两个改动仓库、一个零改动仓库与只读的厂商资料目录，各模块的职责与依赖见表 2。

<p align="center">表 2　模块关系</p>  

| 模块 | 职责 | 改动类型 | 依赖的模块 |
|------|------|----------|------------|
| `contracts/hardware_profile.py` | 形状白名单、链路查表字段、黑盒换算字段 | 修改 | 无 |
| `contracts/profiles/ceva_64core_4e.json` 与 `contracts/profiles/ceva_64core_1e.json` | 双档硬件档案，跨仓同步唯一真源 | 新增与修改 | hardware_profile |
| `scripts/extract_ceva_observations.py` | 真机日志到观测样本 | 新增 | 硬件档案 |
| `scripts/calibrate_profile.py` | 既有拟合工具，训练集与留出集门禁 | 既有复用 | 观测样本 |
| genesim 的 `genesim/src/config_loader.py` 与调度器 | 形状白名单消费、总核数判定、查表链路 | 修改 | 契约 |
| `genesim/src/backend/comm_lib.py` | 链路查表邮政模型 | 修改 | 硬件档案 |
| `tune/` 与 `examples/tune/` | 扫描配置、phase 域代价接线、泳道并行 | 修改与新增 | tune_sweep |
| `scripts/aggregate_ceva_bench.py` 等 | 聚合、交付检查、收割、反推 | 新增 | 泳道产物 |
| FlagTree | 编译预算继续从同一档案下发 | 零改动 | 无 |

## 三、核心原理

### 3.1 关键机制

　　为了让报告里的每个数字都建立在证据上，需要同时保证三件事。一是代价模型的参数必须来自真机数据或厂商规格，而不是猜测。二是机器形状与资源判定必须符合"一条 DIMM 就是一个设备"的物理拓扑，并且在图编译器、算子编译器与仿真器三处一致。三是硬件档位扫描必须作用在正确的位置，即作用在 Engine 内部的黑盒时延上，而不是改了扫描点的时钟却没改代价。原有实现三者皆缺，参数几乎全是假设，genesim 把设备数硬编码为 1，扫描从未在 phase 域执行过。总体采用"观测提取加门禁写回、多设备形状契约、参数化换算加查表链路"三项机制解决。

　　**真机观测提取与门禁写回**旨在让代价模型的每个参数都能追溯到分析器数据或规格条目。`scripts/extract_ceva_observations.py` 的 `extract_observations()` 负责把厂商 L2A 分析器的 195 个逐任务文件整理成观测样本，共 65 张图、12036 条样本。它把分析器里的单元名映射到 genesim 的抽象原语，按阶段分派计算类样本，并做特征秩检查。随后由既有工具 `scripts/calibrate_profile.py` 做训练集与留出集分离的线性拟合，只有留出集绝对相对误差的中位数不超过 30%、第九十百分位数不超过 50% 时才允许写回档案。本轮四组阈值全部通过，decode 与 prefill 的 DMA 拟合误差分别为 17.9% 与 18.1%，计算类为 0%。写回后 4e 档案的 39 项参数来源中工程假设从 29 项降到 21 项，新增 6 项拟合值、6 项厂商编译输出与 4 项真机实测。

　　**多设备形状契约与双档案同步**旨在让机器形状贴合 DIMM 拓扑并在三仓一致。`contracts/hardware_profile.py:32` 与 `genesim/src/config_loader.py:587` 定义同一份白名单 `CEVA_MACHINE_SHAPES`，允许 1 乘 64、8 乘 8、4 乘 16、1 乘 128 等组合，以总核数作为机器身份；`_validate_ceva()`（`contracts/hardware_profile.py:559`）与 genesim 的 `ceva_resource_count_errors()`（`genesim/src/config_loader.py:402`）各自校验。放置映射改为设备与簇的二元组，由 `genesim/scripts/export_fixed_pu_mapping.py:223` 的 `build_mapping()` 产出 8 乘 8 一对一映射；调度器的 `_validate_ceva_dpu_mapping()`（`genesim/src/scheduler/gene_sim_scheduler.py:4316`）按白名单内的总核数判定资源是否用满。在此基础上由同一参数源派生两份档案，拟合用 4e 档与真机日志同一标准，分析用 1e 档对应量产的单 Engine 32K 规格，切换只换档案文件，`genesim/run_all.sh` 用 `GENESIM_PROFILE` 环境变量贯通到最终仿真。

　　**参数化换算与查表链路**旨在让硬件档位扫描作用在正确的位置。厂商 phase 黑盒时延按编译点固定，不随扫描点的时钟变化，因此 `contracts/hardware_profile.py:128` 新增可选字段 `vendor_phase_scaling`，经 `genesim_overrides()` 下发到 `scheduler.vendor_phase_scaling`；genesim 的 `_vendor_phase_metrics()`（`genesim/src/vpu/vpu.py:600`）把黑盒时延按物理分量分解，计算分量随 Engine 时钟缩放、DMA 分量随 DDR 带宽缩放，两个分量的锚点都是 sidecar 自带的编译点，在编译点换算严格恒等。链路方面，`genesim/src/backend/comm_lib.py:169` 的 `CommLink` 新增 `bandwidth_table` 锚点表，`latency()` 按"启动延迟加传输量除以查表带宽"的邮政模型计费，锚点间做对数线性插值，两端饱和；档案里 Host 到 DPU 的 12 档锚点由厂商提供的单 DPU 点对点实测曲线拟合，峰值 0.27 GB/s。

## 四、关键问题与解决方案

　　按"阻碍核心目标达成的根因"归类，实施与合并评审确认的关键问题可分为三类。第一类是契约扩展引发的两仓语义漂移，包括调优预检与单设备残留。第二类是真机数据与模型假设的结构性冲突，包括写方向的并行搬运与计算类样本的利用率差异。第三类是实验执行层面，包括并行长跑的内存事故、轨迹身份竞态与厂商分析器拒绝特定档位。以下逐项展开。

### 4.1 形状白名单与调优预检的语义漂移

　　本问题来源于实施记录 I1。为了让白名单契约生效后既有调优链路仍然可用，预检与候选派生必须用同一套合法性判据。其原因是调优预检对硬件字段逐个独立验证，而候选层按多字段联合覆盖后再派生，形状类契约只有联合取值才有合法性，于是 8 乘 8 基档案上单扫簇数就组不出合法形状，一个既有用例随即失败。本文把 `tune/config.py:642` 的 `_validate_hardware_fields()` 改为按字段的笛卡尔积联合验证，与候选派生走同一路径。由 `tests/test_tune_config.py` 的 `test_legal_128core_candidate_survives_base_profile_precheck` 验证。

### 4.2 真机写方向数据与串行模型结构性不符

　　本问题来源于实施记录 I2 与 I3。为了让拟合通过留出集门禁，样本必须与拟合公式的假设一致。其原因是真机上 tile 大于 1 的写由多引擎并行分担，同一 2048 字节下 16 次搬运只需 8 个周期而 1 次搬运要 70 个周期，与"基值乘次数加斜率乘字节、系数非负"的串行模型结构性矛盾，首轮拟合写方向出现负基值被拒。计算类也有同类问题，注意力批矩阵乘的利用率随阶段相差 4 倍，周期表的全局字段无法同时拟合两个阶段。本文对写方向只取 tile 为 1 的串行簇拟合，并行写计数进摘要；计算类映射表按阶段分派，prefill 的批矩阵乘归入 MAC、decode 归入注意力专用原语，MAC 只收计算饱和的样本，访存受限样本剔除并计数。实现位于 `scripts/extract_ceva_observations.py:72` 的 `_match_task()` 与第 69 行的饱和阈值常量。由 `test_dma_samples_follow_the_sample_contract` 与 `test_compute_samples_use_mapped_primitives` 验证。

### 4.3 多设备资源清点的单设备残留

　　本问题来源于实施记录 I4、I5 与 I6。为了让 8 设备形状端到端跑通，所有按"单设备"假设写下的判定都要改成本设备形状下的语义。端到端仿真报"要求 8 个 ClusterPU 实际创建 64 个"，原因是 `genesim/src/main.py:59` 的 `_ceva_resource_error()` 按每设备簇数作期望且簇编号跨设备碰撞。1e 档基线调优报参数来源不一致，原因是配置深合并让 1e 档多出的一条来源条目在档案覆盖后存活。1e 单请求基线报回退标志为空，原因是多设备触发后端身份聚合分支，其回退重算按 DIMM 语义处理。本文把清点期望改为总核数并按设备与簇二元组统计簇集合，1e 档案补上与配置逐字对齐的条目，聚合分支对轨迹核心保持回退为空。分别由 `test_multi_device_shape_counts_total_cores`、基线重跑与 `test_ceva_trace_cores_keep_null_fallback_when_aggregated` 验证。

### 4.4 1e 档案计算单价的无据翻倍

　　本问题来源于合并评审 round06 问题 4。为了让 1e 档分析数据代表当前档案，计算单价必须有可辩护的推导。其原因是初版按 TDF 规格的"32K INT8 对 8K FP16"网格把 1e 档计算单价统一乘 4，评审判定该推导混用了 INT8 与 FP16 两种网格。按任务给定的固定硬件基准，1 个 32K 量产 Engine 与临时的 4 个 8K Engine 同频同精度总算力一致，单价应与 4e 拟合值相同。本文删除乘 4 折算，把 1e 档 MAC 类三键改为与 4e 同精度一致，roofline 的三层带宽命名按域改为核内、外部接口与每核有效供给。旧域 30 个扫描点的绝对值因此不再代表当前档案，已在报告中标注为历史数据。该偏差经 round06 任务基准确认。

### 4.5 目标反推的核数翻倍与互证证据契约

　　本问题来源于合并评审 round11 到 round13。为了让"上百词元每秒需要多少核"的结论可信，反推公式与互证输入都必须有证据约束。其原因是反推脚本曾把 FP16 工作量再折成 2 倍 INT8 操作数，5000 词元每秒的算例得出 FP16 需 6 核而 INT8 需 2 核，翻倍没有依据；互证输入由多份手工合并的文件拼成，缺 sim_key 与清单身份的成功点也会进入覆盖区间。本文让 `roofline_analysis()`（`scripts/tokens_target_roofline.py:72`）按同单位直除，核数均为 1；聚合入口的 `write_roofline_input()`（`scripts/aggregate_ceva_bench.py:284`）只从带宽泳道生成互证输入，`sweep_row_evidence_problems()`（同文件 243 行）按名称声明 request_trace、model_ir、placement_sidecar 三个必要负载输入，每个都要有路径与合法摘要，`_selected_attempt()`（同文件 46 行）按记录声明的身份选中运行目录，多目录未声明即报不可判定。消费端对任一无效行非零退出。由 `tests/test_tokens_target_roofline.py` 与 `tests/test_aggregate_ceva_bench.py` 验证。

### 4.6 22 泳道并行长跑的内存与身份事故

　　本问题来源于实施记录 implement-phase-bw-model。为了让 22 条泳道并行跑完十小时级的矩阵，长跑必须在 503 GB 内存的服务器上稳定发射。两次整机崩溃都发生在发射后约两分钟，根因有三。22 个进程同时加载 7B 模型做编译，峰值撞上内存墙；编译产物落盘后权重缓存不释放，11 小时钉住约 308 GB；调度器修复新增的已完成算子集合单调增长，每个进程约 17 GB。本文让 `scripts/run_phase_sweeps_parallel.sh` 分批发射，每 6 条一批、批间等待 90 秒；`tune/steps.py:1075` 的 `_real_compile()` 在产物落盘后清空 `_MODEL_CACHE` 并回收内存；调度器把扁平集合改为按步登记与入队登记两个有界结构。实测编译期峰值从约 350 GB 降到 19.5 GB，22 泳道错峰峰值约 117 GB。另有三起执行事故一并修复，基线启动后同步配置文件导致 22 泳道因运行身份变化全部被拒，教训是长跑期间冻结一切配置与源码；三个脚本丢失执行位；等待脚本的 `pgrep` 匹配到自身命令行永不退出。张量并行对照泳道首轮因调度器组派发缺陷崩溃，修复后重跑出数，调度器修复本身记录在 phase-op-eval 需求的技术文档中。

### 4.7 厂商分析器拒绝 prefill 128 档

　　本问题来源于实施记录 implement-phase-bench 第一节。为了让冻结基准的输入 128 词元有对应的编译档位，需要厂商分析器接受该形状。其原因是厂商 L1A 分析器对 prefill 等于 128 的图退出码 1 且无错误详情，厂商脚本自身的错误处理路径还有一个未定义变量把真实原因掩盖；同一管线下 prefill 等于 256 编译成功，decode 图在 128 窗口也成功，说明拒绝是该形状特有的约束。本文把基准负载定为"输入 128 词元按固定形状编译图补齐到 256 执行"，prefill 工作量因此翻倍，并在报告中声明；该约束与厂商错误处理问题一并列入厂商咨询清单。prefill 256 档的设备对齐系数 3.0738 由 `scripts/derive_prefill256_factor.py` 从设备级仿真计数推导并回填配置。

## 五、性能评测结果与瓶颈结论

　　前三章说明了数据怎样变得可信，本章给出 R3 与 R4 的交付内容，即六类扫描的实测数据与由此得出的瓶颈结论。评测对象是 CEVA 生产架构上的 Llama-2-7B 推理，全部数据为模型预测，仿真黑盒经设备级校准，不是整机实测。完整数据表、复现命令与硬件参数核对表见 `docs/techdoc-ceva-perf-bottleneck-20261202.md`，本文数字已与落盘的各泳道结果文件逐项核对一致。

### 5.1 评测条件

　　评测的硬件与负载条件如下。生产架构按厂商要求固定为图编译层无张量并行，单个 DPU 内只有一个 Engine，张量并行由厂商编译器在 Engine 内部固化，图编译器只能做流水并行，因此基线形态是 32 DPU 乘 32 级纯流水，每 DPU 一层。负载是形状匹配的冻结轨迹，64 个请求同时到达，输入 128 词元补齐到 256 执行，输出 64 词元，另有单请求轨迹报告逐词元时延。输出取 64 词元是为压缩单点仿真时长，它使绝对逐词元时延较输出 256 词元低约 3.7%，六类扫描的相对灵敏度不受影响。链路条件是查表邮政模型，Host 到 DPU 的峰值 0.27 GB/s、DPU 到 Host 峰值 0.12 GB/s，启动延迟 500 纳秒未标定；片内数据访问带宽按厂商量产要求在运行时折算到 800 GB/s。六类扫描各自只动一个维度，档位设置见表 3。

<p align="center">表 3　六类扫描维度与档位设置</p>  

| 扫描维度 | 泳道与档位 | 作用机制 | 档位来源 |
|----------|-----------|----------|----------|
| 片内带宽 | bw24、bw50、bw100 | DDR 供给 24、50、100 GB/s | 覆盖编译点以下的低供给段 |
| DDR 代际 | DDR4-2666 与 3200，DDR5-4800、5600、6400 | 折算 340.8 到 819.2 GB/s | 每核 16 通道 JEDEC 峰值折算 |
| 时钟等比 | clks500、clks750、clks1000 | 主频降档且带宽随频率等比 | 每周期字节数不变假设 |
| 时钟恒定 | clkc500、clkc750、clkc1000 | 主频降档、带宽保持 800 GB/s | 内存不随 NPU 时钟扩频 |
| Host 链路 | hostbw64、128、512、1024 | 查表整表乘 0.25 到 4 | 带宽随尺寸敏感阶梯 |
| 通信强度 | commh05、commh2、commfree | 整表乘 0.5、乘 2、近零时延免费 | 首要瓶颈验证对照 |
| 跨簇路由 | relaydirect | 与基线同配置复跑 | 运行身份恒等对照 |

### 5.2 基线与通信链路维度

　　基线在 64 请求饱和负载下的主数据见表 4，单请求作为无争用参照并列。饱和基线总时延 128.50 秒，全词元吞吐 159.4 词元每秒、输出词元 31.9 词元每秒，平均逐词元时延 1827.9 毫秒，平均首词元时延 12.49 秒，通信服务累计 276.9 秒，流水利用率 9.4%。单请求总时延只有 3.02 秒、逐词元时延 27.3 毫秒。两者对照说明饱和负载下近 1.8 秒的逐词元时延不是引擎供给不足，而是 64 路请求在慢速链路下的并发争用。

<p align="center">表 4　基线与单请求主数据</p>  

| 指标 | 饱和基线，64 请求 | 单请求 |
|------|-------------------|--------|
| 总时延，秒 | 128.50 | 3.02 |
| 全词元吞吐，词元每秒 | 159.4 | 106.0 |
| 输出词元吞吐，词元每秒 | 31.9 | 21.2 |
| 平均逐词元时延，毫秒 | 1827.9 | 27.3 |
| 平均首词元时延，秒 | 12.49 | 1.30 |
| 通信服务累计，秒 | 276.9 | 4.3 |
| 访存服务累计，秒 | 31.8 | 0.5 |
| 流水利用率 | 9.4% | 6.4% |

　　通信是当前条件下的首要瓶颈，证据按强度排列见表 5。最硬的证据是通信免费对照，把全部链路改为带宽近无限、时延近零后总时延从 128.50 秒降到 7.82 秒，缩短 93.9%，全词元吞吐升到 2620.3 词元每秒，流水利用率从 9.4% 升到 52.2%。其次是 Host 链路带宽阶梯，查表锚点整表缩放 0.25 到 4 倍的总时延为 514.78、258.47、65.25、34.07 秒，带宽每减半总时延约翻倍。再次是通信强度对照，整表乘 0.5 与乘 2 的结果与阶梯中对应档位逐位一致，说明本负载的通信流量全部落在 Host 与 DPU 之间的链路上。

<p align="center">表 5　通信链路维度扫描</p>  

| 变体 | 总时延，秒 | 全词元吞吐 | 输出词元吞吐 | 逐词元时延，毫秒 | 时延变化 |
|------|-----------|-----------|-------------|-----------------|----------|
| hostbw64，乘 0.25 | 514.78 | 39.8 | 8.0 | 7281.4 | +300.6% |
| hostbw128 与 commh05，乘 0.5 | 258.47 | 79.2 | 15.8 | 3593.4 | +101.1% |
| 基线，乘 1 | 128.50 | 159.4 | 31.9 | 1827.9 | 无 |
| hostbw512 与 commh2，乘 2 | 65.25 | 313.8 | 62.8 | 903.5 | -49.2% |
| hostbw1024，乘 4 | 34.07 | 601.2 | 120.2 | 464.8 | -73.5% |
| commfree，近零时延 | 7.82 | 2620.3 | 524.1 | 72.3 | -93.9% |

　　对表 5 的解读有三点。机制上，查表链路下一次约 8 KB 的级间激活接力走 0.072 GB/s 的档位，单次传输约 113 微秒，每个解码步 31 次接力构成逐词元时延的主体。形态上，带宽阶梯近似线性于倍率的倒数，但即使带宽放大 4 倍，总时延仍距通信免费下界四倍有余，说明小尺寸低带宽段与启动延迟构成结构性成本，单纯提带宽无法根除。目标上，输出词元要达到上百词元每秒，基线差距约 3 倍，链路乘 4 档的 120.2 刚好越过。

### 5.3 访存与时钟维度

　　访存与时钟两个维度呈现一致的钝化，所有档位的总时延与基线差异都在正负 0.4% 以内，见表 6。这不是引擎对这些维度不敏感，而是通信串行化把它们完全掩盖。带宽档把片内 DDR 供给从 24 GB/s 提到 100 GB/s 时访存服务累计从 504.1 秒降到 134.0 秒，引擎确实变快了，但墙钟只从 128.99 秒变到 128.51 秒；时钟等比档把主频降到 500 MHz 时访存服务升到 59.2 秒，墙钟同样不动。这一钝化本身就是通信主导的直接证据，也是"先修通信、再谈其他"这一优化排序的实验依据。

<p align="center">表 6　访存与时钟维度扫描</p>  

| 维度 | 档位 | 访存服务累计，秒 | 总时延，秒 | 与基线差 |
|------|------|-----------------|-----------|----------|
| 片内带宽 | bw24 | 504.1 | 128.99 | +0.4% |
| 片内带宽 | bw50 | 250.9 | 128.52 | +0.0% |
| 片内带宽 | bw100 | 134.0 | 128.51 | +0.0% |
| DDR 代际 | DDR4-2666 | 51.4 | 128.50 | +0.0% |
| DDR 代际 | DDR5-6400 | 31.4 | 128.50 | +0.0% |
| 时钟等比 | clks500，320 GB/s | 59.2 | 128.50 | +0.0% |
| 时钟恒定 | clkc500 | 37.3 | 128.50 | +0.0% |
| 跨簇路由 | relaydirect | 31.8 | 128.50 | 逐位一致 |

　　上表只列出各维度的端点档位，DDR 代际其余三档与时钟其余四档的总时延同样为 128.50 秒。时钟两种耦合模式在当前条件下不可区分，区别只在访存服务累计。relaydirect 泳道与基线逐位一致是因为二者配置本就相同，它的价值是验证运行身份与结果复现的确定性。旧链路条件下带宽扫描曾呈现 24 GB/s 档吞吐跌 20% 的物理单调段，当前被通信完全覆盖，带宽供给底线与 DDR 代际选择的结论应等通信缓解后复核。

### 5.4 策略维度

　　流水深度是通信条件下唯一呈现强敏感性的策略变量，结果见表 7。1 级即 1 个 DPU，机器规模与流水深度同构。基线 pp32 总时延 128.50 秒，pp16 降到 86.69 秒，pp8 降到 70.22 秒，pp4 回升为 74.62 秒，pp2 被容量门禁拒绝。曲线呈 U 形，已扫区间内最优在 pp8。方向与旧链路条件完全相反，原因是每个解码步的级间接力次数等于流水深度减一，慢速链路下浅流水直接砍掉近半到四分之三的接力成本，但接力收益在 pp8 之后被每 DPU 串行层数的排队成本反超。

<p align="center">表 7　策略维度，除单请求行外均为 64 请求饱和负载</p>  

| 形态 | DPU 数 | 每 DPU 层数 | 总时延，秒 | 全词元吞吐 | 时延变化 |
|------|--------|------------|-----------|-----------|----------|
| pp32，基线 | 32 | 1 | 128.50 | 159.4 | 无 |
| pp16 | 16 | 2 | 86.69 | 236.2 | -32.5% |
| pp8 | 8 | 4 | 70.22 | 291.7 | -45.4% |
| pp4 | 4 | 8 | 74.62 | 274.4 | -41.9% |
| pp2 | 2 | 16 | 容量不可行 | 无 | 无 |
| tp2c，图级张量并行对照 | 64 | 0.5 | 689.82 | 29.7 | +436.8% |

　　浅流水的代价在首词元时延上，随深度变浅单调恶化，pp32 为 12.49 秒，pp8 为 18.53 秒，pp4 升到 44.93 秒，浅流水以首词元时延换聚合吞吐。图级张量并行对照劣化 5.4 倍，通信服务时间升到 1234.4 秒，与生产架构禁用图级张量并行的厂商要求互证。

### 5.5 目标反推与硬件设计条件

　　百词元每秒目标的容量条件经 roofline 反推与扫描互证核对，结论是容量远非约束。反推按 FP16 计算，每步必需字节为权重 13.48 GB 加 KV 12.88 GB，64 并发下目标步长 640 毫秒，必需聚合带宽 41.2 GB/s，折合每核 0.64 GB/s；三层带宽域的最小核数均为 1，算力条件 1.3 TFLOPS 对每核 FP16 12.288 TFLOPS 余量充足。互证采用通信阶梯的实测覆盖区间 39.8 到 2620.3 词元每秒，目标 100 落在区间内，说明该目标在已扫硬件档位可达；带宽类泳道内部的覆盖区间只有 158.8 到 159.4 词元每秒，引擎自身的档位不改变吞吐，恰是通信主导的另一佐证。

　　因此上百词元每秒的差距不在算力与访存容量，而在链路成本。实测达标路径是把 Host 与 DPU 之间链路的整表带宽提高 4 倍，hostbw1024 档实测输出词元 120.2 词元每秒，对应大包饱和带宽从 0.27 与 0.12 GB/s 提升到约 1.1 与 0.5 GB/s，达标边界在 2 倍与 4 倍之间。给硬件设计的量化建议收敛为三件事。第一优先确认查表锚点与真实链路的一致性，这决定瓶颈结构的判断。第二以大包饱和带宽不低于 1 GB/s、8 KB 档有效带宽不低于 0.3 GB/s 作为链路设计目标，配合软件合并传输。第三片内 DDR 供给维持百 GB/s 量级底线即可，时钟维持现状。若链路改造受限，软件浅流水加多副本是保底路径，pp8 已实测收回 45.4%，多副本收益依赖每 DPU 独立端口的链路假设，需双副本实测确认。

### 5.6 数据边界

　　本章数据有五项边界需要声明。输出 64 词元使绝对逐词元时延偏低约 4%，已用输出 256 词元的单点复核。全词元吞吐按补齐窗口计，数值约为输出词元的 5 倍，两种统计标准分开陈述。输入补齐到 256 使 prefill 工作量翻倍。跨簇路由按直连假设运行，厂商拓扑未确认，本轮无中转模式数据点。查表锚点来自厂商提供的单 DPU 点对点实测曲线，属跨架构参考，与旧线性公式的结论完全相反，两版数字不可直比。

## 六、改动说明

### 6.1 改动总览

　　本次新增源码与脚本 12 个文件共 1772 行，新增 1e 产品档案 1 份、扫描与基准配置 64 份、测试 4 个文件；修改主仓的 `contracts/hardware_profile.py`、4e 硬件档案、`tune/` 三个模块、`gml_bridge/ceva.py`、`scripts/export_gml.py`、`scripts/export_pp_placement.py` 与 5 个既有测试，genesim 侧修改配置装载、调度器、链路库、主入口、vpu、放置映射脚本、两份 conf 与 `genesim/run_all.sh`；FlagTree 零改动。主仓 `git diff --stat` 为 19 个文件 +1385/-124，genesim 为 25 个文件 +4986/-314，两组数字混含 phase-op-eval 需求的改动，本需求的净改动集中在硬件档案、调优模块、链路库与扫描脚本。所有改动保持未提交。

### 6.2 文件改动清单

　　本需求的全部改动文件见表 8。两仓工作区同时叠加着 phase-op-eval 需求的改动，其中 `contracts/hardware_profile.py`、两份硬件档案、`tune/` 三个模块、`gml_bridge/ceva.py`、`scripts/run_full_pipeline.py`、genesim 的 `genesim/src/config_loader.py`、调度器、`genesim/src/vpu/vpu.py` 与两份 conf 属于两个需求共用的文件，表中只登记本需求涉及的改动内容。

<p align="center">表 8　文件改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `contracts/hardware_profile.py` | 修改 | 形状白名单、链路查表字段、黑盒换算字段 | R2 R3 |
| `contracts/profiles/ceva_64core_4e.json` | 修改 | 8 乘 8 形状、拟合写回、查表链路、换算档 | R1 R2 R3 |
| `contracts/profiles/ceva_64core_1e.json` | 新增 | 1 Engine 产品分析档案 | R2 |
| `scripts/extract_ceva_observations.py` | 新增 | 分析器日志到观测样本的提取器 | R1 |
| `scripts/tokens_target_roofline.py` | 新增 | 百词元每秒目标反推与扫描互证 | R4 |
| `scripts/aggregate_ceva_bench.py` | 新增 | 聚合、互证输入生成、交付检查 | R3 R4 |
| `scripts/harvest_phase_results.py` | 新增 | 按泳道收割汇总矩阵 | R3 |
| `scripts/derive_prefill256_factor.py` 与 `scripts/apply_prefill256_factor.py` | 新增 | prefill 256 档设备系数推导与回填 | R3 |
| `scripts/run_ceva_bench.sh`、`scripts/run_ceva_sweeps_parallel.sh` | 新增 | 旧链路扫描一键驱动 | R3 |
| `scripts/run_phase_bench.sh`、`scripts/run_phase_bench_chain.sh`、`scripts/run_phase_sweeps_parallel.sh` | 新增 | phase 域扫描分派、一键链、分批发射 | R3 |
| `scripts/mem_probe_sample.sh` | 新增 | 进程树内存采样看护 | R3 |
| `scripts/export_pp_placement.py` | 修改 | 任务槽数参数化 | R2 |
| `tune/config.py`、`tune/steps.py`、`tune/sweep.py` | 修改 | 联合预检、phase 域接线、缓存释放、选中目录 | R2 R3 |
| `gml_bridge/ceva.py`、`scripts/export_gml.py` | 修改 | 异窗口档位配对与编译窗口参数 | R3 |
| `examples/tune/ceva_*.yaml` | 新增 | 旧链路基线、策略与六类扫描配置 | R3 |
| `examples/tune/phase_*.yaml` | 新增 | phase 域基线、策略与六类扫描配置 | R3 |
| `genesim/src/config_loader.py` | 修改 | 形状白名单、查表字段校验、换算键校验 | R2 R3 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 总核数用满判定、编译点带宽锚点落值 | R2 R3 |
| `genesim/src/backend/comm_lib.py` | 修改 | 查表邮政模型与链路表契约 | R3 |
| `genesim/src/main.py` | 修改 | 资源清点按总核数与二元组 | R2 |
| `genesim/scripts/export_fixed_pu_mapping.py` | 修改 | 形状白名单拒绝与 8 乘 8 映射 | R2 |
| `genesim/conf/ceva_64core_4e.yaml` 与 `genesim/conf/ceva_64core_1e.yaml` | 修改 | 8 乘 8、750 MHz、查表链路、换算档、设备系数 | R1 R2 R3 |
| `genesim/run_all.sh` | 修改 | 档案、放置、轨迹三变量参数化 | R2 |
| `tests/test_extract_ceva_observations.py` | 新增 | 样本契约、公式、秩检查 | R1 |
| `tests/test_tokens_target_roofline.py` | 新增 | 手推算例与 CLI 严格性 | R4 |
| `tests/test_aggregate_ceva_bench.py` | 新增 | 证据契约、身份选中、交付可见性 | R3 R4 |
| `tests/test_run_ceva_bench.py` | 新增 | 阶段分派与策略点到泳道唯一映射 | R3 |
| `tests/test_hardware_profile.py` 等 5 个 | 修改 | 白名单正反、联合预检、换算字段、查表断言 | R1 R2 R3 |
| `genesim/tests/sim/test_comm_lib.py` 等 5 个 | 修改 | 查表钉住、形状白名单、总核数、多设备 | R2 R3 |
| 评测产物，仓外归档不入库 | 新增 | 基线、22 泳道与策略泳道的落盘产物 | R3 |

### 6.3 核心函数清单

　　理解本次改动所需的核心函数见表 9。

<p align="center">表 9　核心函数清单</p>  

| 函数或类 | 位置 | 改动类型 | 作用 | 调用方 |
|----------|------|----------|------|--------|
| `extract_observations()` | `scripts/extract_ceva_observations.py:179` | 新增 | 分析器日志到观测样本 | 命令行 `main()` |
| `_validate_hardware_fields()` | `tune/config.py:642` | 修改 | 硬件字段笛卡尔积联合预检 | 配置装载 |
| `roofline_analysis()` | `scripts/tokens_target_roofline.py:72` | 新增 | 目标反推与扫描互证 | 命令行 `main()` |
| `check_delivery()` | `scripts/aggregate_ceva_bench.py:385` | 新增 | 必需产物在盘且不被忽略 | `main()` 的 `--check-delivery` |
| `write_roofline_input()` | `scripts/aggregate_ceva_bench.py:284` | 新增 | 从带宽泳道生成互证输入 | `main()` |
| `_real_compile()` | `tune/steps.py:1075` | 修改 | 编译后释放模型缓存 | 候选构建 |
| `CommLink` | `genesim/src/backend/comm_lib.py:169` | 修改 | 查表邮政模型链路 | 调度器通信计费 |
| `_validate_ceva_dpu_mapping()` | `genesim/src/scheduler/gene_sim_scheduler.py:4316` | 修改 | 一对一映射与总核数用满 | 放置装载 |
| `ceva_resource_count_errors()` | `genesim/src/config_loader.py:402` | 修改 | 形状白名单与资源清点 | 配置校验与 `genesim/src/main.py` |
| `build_profile()` | `contracts/hardware_profile.py:331` | 修改 | 档案装载与锚点归一化 | `load_profile()` |

### 6.4 数据结构与接口变更

　　为了让链路带宽随传输尺寸变化，需要在链路结构里承载一组锚点，并让硬件档案能把它下发到 genesim。已有结构里链路只有一个峰值带宽标量，小包与大包同价，与厂商实测曲线不符，因此新增以下字段。

　　**`CommLink.bandwidth_table`**（`genesim/src/backend/comm_lib.py:180`）是链路上新增的锚点表，每项是传输尺寸与对应带宽，非空时按查表替代峰值公式。主仓的 `LinkSpec`（`contracts/hardware_profile.py:44`）有同名字段并经 `genesim_overrides()` 下发。

```python
bandwidth_table: Optional[List[Tuple[float, float]]] = None
# [(size_bytes, gbps)]；非 None 时 latency() 按 α + s/B(s) 计费
```

　　默认 None 等价于改动前的峰值公式，commfree 等泳道仍走旧公式；调用方无需改动，`from_dict` 负责解析。

　　**`HardwareProfile.vendor_phase_scaling`**（`contracts/hardware_profile.py:128`）是档案上新增的可选换算档，记录运行时的 Engine 频率与 DDR 带宽，未设置时 `to_json` 不输出该键，既有档案内容摘要逐字节不变。

```python
vendor_phase_scaling: Mapping[str, float] | None = None
# {frequency_mhz?, ddr_bandwidth_gbs?}，至少一项；None 表示不换算
```

　　默认 None 等价于固定黑盒；设置后经 `genesim_overrides()` 下发 `scheduler.vendor_phase_scaling`，genesim 的 `genesim/src/config_loader.py:745` 默认空映射，第 2529 行起校验键集与正有限数。

## 七、验证

### 7.1 验证环境

　　代码基线为 flagos-pim-compiler main@1ec124f 与 genesim fjg-dev@e7c2020，均含未提交改动。运行环境为 Linux、python 3.10.20、torch 2.9.1，主仓经 `paths.json` 指向的环境脚本激活，genesim 使用自身 `.venv`。仿真主机为 112 核、503 GB 内存的服务器，无可用 GPU。

### 7.2 验证命令与结果

　　为了验证"参数可信、拓扑正确、数据可追溯"，本文采用四层组合。首先通过既有回归确认形状契约与链路改造没有破坏原有功能；然后围绕观测提取、反推公式、聚合证据契约与交付检查运行针对性测试；其次通过交付检查核对 30 个评测点的必需产物在盘且不被忽略；最后通过拟合报告的留出集判定与端到端全流程确认整体行为。各验证项的命令与证据状态见表 10。

<p align="center">表 10　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 硬件档案与调优六文件 | `python -m pytest tests/test_hardware_profile.py tests/test_tune_config.py tests/test_tune_sweep.py tests/test_export_pp_placement_budget.py tests/test_tune_steps.py tests/test_ceva_export.py -q` | 373 通过 | 通过 | 本次实际验证（2026-12-05，28.62 秒） |
| 主仓快速回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 2589 通过，9 跳过，0 失败 | 通过 | 本次实际验证（2026-12-05，177.87 秒）；含观测提取 7 例与反推 20 余例 |
| genesim 受影响面八文件 | `.venv/bin/python -m unittest tests.sim.test_run_manifest tests.sim.test_scheduler tests.sim.test_vendor_phase tests.sim.test_config_loader tests.sim.test_main tests.sim.test_model_ir tests.sim.test_cost_sidecar tests.sim.test_compiler_placement` | 820 通过，0 失败 | 通过 | 本次实际验证（2026-12-05，51.8 秒）；含查表钉住、形状白名单、总核数 |
| phase 域交付检查 | `python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench --check-delivery` | 退出码 0，30 个评测点全部通过 | 通过 | 本次实际验证（2026-12-05，清理前）；8 条调优泳道加 22 条扫描泳道；产物随后归档仓外 |
| 性能数字核对 | 逐泳道读取结果文件与收割矩阵比对 | 基线、单请求、pp8、commfree、hostbw64 等 11 条泳道逐项一致 | 通过 | 本次实际核对（2026-12-05） |
| 拟合留出集判定 | `scripts/calibrate_profile.py` 的校准报告，已归档 | 四组阈值全过，最差组中位数 18.1% | 通过 | 复用已有验证（实施文档 T5，产物已归档仓外） |
| genesim 全量回归 | `cd genesim && ./run_all.sh` 与全套单测 1751 例 | 通过 | 通过 | 复用已有验证（implement-phase-bw-model round21 订正，2026-12-04） |
| 7B 全量回归 | `python -m pytest tests/ -q -k "llama2_7b"` | 47 通过 | 通过 | 复用已有验证（实施文档 4.3，2026-11-21） |
| 全流程端到端 | `python scripts/run_full_pipeline.py --num-stages 4` | 通过，total_time_s 813.157 | 通过 | 复用已有验证（实施文档 4.3，拟合后 4e 档案，10 请求默认轨迹） |
| 六类扫描矩阵 | `setsid nohup scripts/run_phase_bench_chain.sh` 与 `scripts/run_phase_bench.sh single strategy tp2contrast` | 基线加 22 泳道与策略泳道全部成功 | 通过 | 复用已有验证（2026-12-01 执行，产物已归档仓外） |

　　复现命令按执行顺序列出，小时级命令只在收尾各跑一次。评测产物不随仓库保存，已归档到 `/data2/jgfeng_data2/ywci/evidence-archive/20261205/`；下列命令重跑后会在仓库的 test-results 目录下重新生成产物。

```bash
# 环境激活，每个新 shell 执行一次
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"

# 秒级到分钟级
python -m pytest tests/test_hardware_profile.py tests/test_tune_config.py tests/test_tune_sweep.py tests/test_export_pp_placement_budget.py tests/test_tune_steps.py tests/test_ceva_export.py -q
python -m pytest tests/ -q -k "not llama2_7b"
cd /data2/jgfeng_data2/ywci/genesim && .venv/bin/python -m unittest tests.sim.test_run_manifest tests.sim.test_scheduler tests.sim.test_vendor_phase tests.sim.test_config_loader tests.sim.test_main tests.sim.test_model_ir tests.sim.test_cost_sidecar tests.sim.test_compiler_placement
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler
python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench

# 小时级，各跑一次；长跑以 setsid 脱离会话
setsid nohup scripts/run_phase_bench_chain.sh > /tmp/phase_chain.log 2>&1 &
scripts/run_phase_bench.sh single
scripts/run_phase_bench.sh strategy
scripts/run_phase_bench.sh tp2contrast

# 汇总、聚合与反推
python3 scripts/harvest_phase_results.py -o test-results/ceva-phase-bench/matrix.md
python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench
python scripts/tokens_target_roofline.py --model-config <模型目录>/config.json \
    --profile contracts/profiles/ceva_64core_4e.json --per-core-bandwidth-gbs 202.5 \
    --sweep-jsonl test-results/ceva-phase-bench/roofline_sweep_input.jsonl \
    --out test-results/ceva-phase-bench/roofline.md
```

### 7.3 验收标准对照

　　逐条对照需求文档第五节的验收标准，结果见表 11。

<p align="center">表 11　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| 回归判据，三条命令零失败 | 快速回归、7B 全量、genesim 全量 | 满足 | 表 10 对应三行 |
| 快速端到端，新档案下全流程跑通且产物身份指向拟合档案 | `scripts/run_full_pipeline.py --num-stages 4` 与 `genesim/run_all.sh` | 满足 | 实施文档 4.3 |
| R1 拟合报告、留出集判定、来源升级 | 阈值全过，来源从 29 项假设降到 21 项 | 满足 | 表 10 拟合判定行 |
| R2 dry-run 通过、8 乘 8 映射、用满校验、双档案切换 | 形状白名单测试与映射脚本 | 满足 | 表 10 六文件与八文件行 |
| R3 每维度不少于三点且可追溯 | 22 泳道加基线，逐点 sim_key | 满足 | 表 10 交付检查行 |
| R4 反推公式、扫描互证、FP16 与 INT8 双档 | 归档的反推报告两档齐备 | 满足 | 5.5 节 |
| R5 五部分齐备，图表规范，数字核对 | 报告五轮审核 | 满足 | `techdoc-ceva-perf-bottleneck-20261202.md` |
| 不回归判据，数值对拍与 UPMEM 校准不变 | 快速回归全绿 | 满足 | 表 10 快速回归行 |

### 7.4 评审情况

　　本需求自 round06 起与 phase-op-eval 需求合并评审，到 round23 共 18 轮，面向本需求的问题共 21 条，全部修复。各轮核心问题及最终状态见表 12。

<p align="center">表 12　评审问题与修复状态</p>  

| 轮次 | 核心问题 | 修复状态 | 最终证据 |
|------|----------|----------|----------|
| 6 | 1e 单价无据翻倍、泳道接线缺身份、证据链漂移 | 已修复 | 4.4；扫描点契约携带 sidecar 摘要 |
| 7 | 示例配置注释缺换算说明、报告通信占比混用 | 已修复 | 8 份 YAML 注释补全 |
| 8 | 链路配对缺项、时钟分档命令空跑 | 已修复 | 配对层 6 例、分派桩 5 例 |
| 9 | 报告演进节点计数错误 | 已修复 | 节点计数订正 |
| 10 | 拟合样本数、1e 配置头、证据角色 | 已修复 | 样本数 6020 与 6016 订正 |
| 11 | INT8 核数翻倍、互证输入未交付 | 已修复 | 4.5；FP16 与 INT8 均为 1 核 |
| 12 | 互证输入缺证据门禁 | 已修复 | 缺 sim_key 行剔除 |
| 13 | 互证负载身份只核轨迹、结果定位靠目录排序 | 已修复 | 三必要输入与声明身份 |
| 14 | 逐点原始证据不可交付、命令块切仓 | 已修复 | 交付可见文件 39 到 245 |
| 15 | 命令块环境生命周期 | 已修复 | 轨迹重生成摘要一致 |
| 16、17 | 策略报告复现链收口到泳道清单 | 已修复 | 聚合配置删除，静态测试钉住 |

　　当前未修复 0 条评审问题。round18 到 round23 的问题全部面向 phase-op-eval，本需求文件零改动。

## 八、与设计的差异

　　本节记录最终实现与设计文档的出入及原因。差异多来自真机数据的实际形态、评审订正与用户裁决，逐条对照的结果见表 13。

<p align="center">表 13　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 技能流程 | 任务级 worktree 隔离实施 | 主工作树直接实施 | 三仓绝对路径耦合，可追溯性优先 | 否，记录待追认 |
| design 4.4 | 校准报告通过才写回档案 | 阈值全过但报告保持只读，按阈值证据手工写回 | 真机无主机与通信类样本（D1） | 否，记录待追认 |
| design 4.3 | 写方向全部任务入样本 | 只取 tile 为 1 的串行簇 | 并行写与串行模型不可同拟（D2） | 否 |
| design 4.3 | 按名字尽量覆盖计算原语 | 只收矩阵三族，其余跳过计数 | 缺可辩护的工作量标准（D3） | 否 |
| design 4.3 | 秩不足时两阶段回退拟合 | 只做秩检查，未实现回退拟合器 | 真实数据满秩，无触发场景（D4） | 否 |
| design 4.6 | 时钟两种耦合模式各扫一轮 | 旧域合并为 25 点网格，phase 域为两条泳道 | 扫描基建只支持笛卡尔积（D6） | 否 |
| design 8、4.5 | 并发窗口按现状 128 执行 | 配置实际为 1，同步改为 128 | 设计对现状记述有误（D7） | 否 |
| design 4.4 | 1e 档计算单价乘 4 | 与 4e 同精度一致 | 混用 INT8 与 FP16 网格 | 是（round06） |
| 需求 R3 | 基线 tp16_pp4、输出 256 词元 | tp 等于 1 纯流水、输出 64 词元、输入补齐 256 | 用户裁决、厂商拒绝 128 档、压缩时长 | 是（2026-11-29 与 12-01） |
| 需求 R3 | 旧链路 30 点六类扫描 | phase 域 22 泳道重跑，旧域数据声明不可迁移 | Q10 裁决，代价来源切换 | 是（2026-11-29） |
| design 4.2 | 跨设备链路按拓扑确认落地 | 无直连、跨设备经 HOST 中转，Host 链路改查表 | 用户确认与 12-01 指令 | 是（2026-11-23 与 12-01） |
| design 4.7 | 策略枚举经单配置 5 候选 | 四条策略泳道加基线复用 | 避免两份易漂移名单 | 否，评审驱动 |

## 九、当前遗留问题

　　本节汇总当前尚未关闭的问题、影响与来源，逐条状态见表 14。

<p align="center">表 14　当前遗留问题</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | 拟合报告保持只读，写回依据待追认 | 档案参数的正式性 | implement Q1 与 D1 | 待追认 |
| L2 | 8 GB 进制、750 MHz 时钟域边界、写方向外部周期字段未确认 | 容量结论与写方向拟合 | request 第八节、implement Q3 | 部分关闭 |
| L3 | 计算映射只收矩阵三族，其余族跳过 25698 个任务 | 非矩阵算子的拟合覆盖 | implement Q4 | 待评审 |
| L4 | 查表锚点为跨架构参考，启动延迟 500 纳秒未标定 | 瓶颈结构判断的适用性 | 报告附录 A | 待厂商确认 |
| L5 | 参数化换算为模型外推，非逐档厂商编译实测 | 时钟与带宽档位的绝对值 | implement-phase-bench 第五节 | 已声明 |
| L6 | INT8 敏感档未做，需匹配精度的编译数据 | 精度维度的敏感性 | implement-phase-bench 第五节 | 未执行 |
| L7 | 800 GB/s 折算为一阶线性估算 | 换算后总时延低于设备实测 | implement-phase-bw-model 当前不足 | 已声明 |
| L8 | 双副本净收益、传输合并泳道、并发与时延中间点未实测 | 软件建议的最终收益 | 报告第五章 | 待排期 |
| L9 | 旧域 30 个扫描点属 4 倍单价时代，绝对值失效 | 历史数据解读 | implement K1 | 已规避 |

## 十、术语表

　　本文术语汇总见表 15。

<p align="center">表 15　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| 硬件档案 | 描述 CEVA 硬件参数的一份 JSON 配置，即 `contracts/profiles/` 下的 profile | 1.1 |
| L2A 分析器 | 厂商的二级分析器，对每个 phase 做确定性硬件建模并落盘逐任务数据 | 1.1 |
| phase 子算子 | 厂商编译器把一张图拆成的细粒度执行单元 | 1.2 |
| 黑盒时延 | 不拆解 Engine 内部过程、直接取厂商实测总周期的时延 | 1.2 |
| sidecar | 与主产物配套交付的辅助数据文件，这里指厂商 phase 代价表 | 3.1 |
| DIMM | 内存条，一条即一个设备，上面有 8 或 16 个 PIM 核 | 1.1 |
| DPU | 一颗 PIM 核，对应一个 CEVA 设备 | 2.1 |
| Engine | DPU 内部的计算引擎，临时版每 DPU 4 个，量产 1 个 | 1.2 |
| 机器形状 | 设备数、每设备簇数、每簇核数的三元组 | 2.1 |
| 留出集 | 拟合时不参与训练、只用来检验误差的一部分样本 | 3.1 |
| 泳道 | 一个扫描点对应的一次独立评测运行，输出目录与日志互不共享 | 1.2 |
| 邮政模型 | 传输时延等于启动延迟加传输量除以带宽的计费方式，带宽随尺寸查表 | 1.2 |
| 查表锚点 | 若干个传输尺寸与对应带宽的对照点，锚点间插值 | 3.1 |
| roofline 反推 | 按每词元必需访问的字节量与计算量反推硬件下限的方法 | 1.2 |
| 流水并行 | 把模型按层切到多个 DPU 上依次处理，文中简称 PP | 1.2 |
| 张量并行 | 把一个算子的权重切到多个 DPU 上并行计算，文中简称 TP | 5.1 |
| 饱和负载 | 64 个请求同时到达的并发基准，用来测聚合吞吐 | 1.2 |
| 全词元与输出词元 | 前者按补齐后的窗口计吞吐，后者只计生成的词元 | 5.1 |
| 逐词元时延 | 平均每生成一个词元花的时间，即 TPOT | 1.3 |
| 首词元时延 | 从请求到达到第一个词元生成的时间，即 TTFT | 5.2 |
| 交付检查 | 核对每个评测点的必需产物在盘且不被版本控制忽略 | 1.3 |

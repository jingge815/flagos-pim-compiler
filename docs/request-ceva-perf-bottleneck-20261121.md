# 需求文档：CEVA 架构特性全链路对齐与 Llama-2-7B 推理性能瓶颈分析

> 文档编号：request-ceva-perf-bottleneck-20261121  
> 创建日期：2026-11-21  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、FlagTree（算子编译器）

## 一、需求背景与目标

　　存算一体编译框架已经走通「图编译 → 算子编译 → genesim 仿真」全链路，并以 `contracts/profiles/ceva_64core_4e.json` 为唯一硬件真源实现了 64 核配置的跨仓同步（见 docs/unify-ceva-64core-20261120.md）。但该画像的 30 项 `parameter_sources` 中有 29 项标记为 `assumption`、仅 1 项来自 CEVA 目标规格实测：时钟按 0.63 ns（约 1587 MHz）假设而真实 NPU 为 750 MHz，访存读斜率反推带宽仅约 12.7 GB/s 每核而甲方标称 NPU 访问 DDR 带宽约 0.8 TB/s，链路与主机模型同样没有测量依据。因此现有仿真数字（64 核 tp16_pp4 基线：平均逐词元时延 0.233 s、聚合吞吐 5.546 tok/s）建立在猜测参数之上，既不能代表 CEVA 真实特性，也无法支撑硬件设计决策。

　　与此同时，甲方给出了明确的 CEVA 产品口径：每个 NPU 为一个 PIM 核，最终产品是 1 个 32K INT8 MAC 的 engine（当前真机仿真器用 4 个 8K engine），750 MHz 时钟，约 50 INT8 TOPS（200 INT4 TOPS）算力，NPU 访问 DDR 带宽约 0.8 TB/s，单核 local memory 8 GB，一台服务器 64 核，DIMM 条即设备（每条 8 或 16 个 PIM）。真机仿真器（目标 `m32k_vpu500_dtcm64_8m_1024k_4e`）已可成功运行，其 L2A 分析器在参考树（`/home/jgfeng/ceva/gmls-device-1024/392111_E2E_Llama2_GMLs/GMLs`）留下 195 个逐任务「周期+字节+MAC 计数」数据文件（覆盖 66 张图），加上阶段级周期日志（`performance_counters.txt`）与逐单元周期日志（`CycleEstimation.csv` 约 1229 万行，无字节关联、仅作交叉参考），为参数拟合提供了真实锚点。

　　本需求的核心思路是：先用真机日志与目标规格把 genesim 代价模型参数从猜测升级为有证据的拟合值，再把 64 核机器形状从现在的「1 设备 × 64 簇」修正为贴合 DIMM 物理拓扑的「8 设备 × 8 簇」并贯通全链路同步，然后在统一的饱和并发基准负载上执行带宽、时钟、DDR4/DDR5 档位、PP/TP 切分与通信链路的系统性扫描，最后以「聚合吞吐达到上百 tokens/s」为目标反推硬件设计条件，形成一份可复现、可审计的性能瓶颈分析报告。经与需求方确认的关键口径为：性能目标取多请求聚合吞吐（另附单请求逐词元时延），精度按 FP16 主线加 INT8 敏感性双口径，核数映射改为 8 设备 × 8 簇 × 1，标定数据先用已有真机日志、缺口再定向补跑，拟合验收阈值取留出集绝对相对误差中位数不超过 30%、第九十百分位数不超过 50%，基线画像采用「拟合用 4 engine、分析用 1 engine」双画像。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按「参数拟合 → 配置同步 → 实验与数据 → 目标反推 → 报告成文」的顺序组织，前者是后者的输入：没有可信的代价模型参数，扫描数据无从取信；没有拓扑契约的同步修正，通信瓶颈分析就分不出 DIMM 内与跨 DIMM 层级；没有完整的实验矩阵，百 tokens/s 的硬件条件只能停留在纸面推导。

**R1（P0）genesim 代价模型按 CEVA 硬件特性拟合升级**

　　代价模型的计时参数决定所有性能数字的绝对量级，因此必须首先把猜测值替换为有证据的拟合值。现状是 `contracts/profiles/ceva_64core_4e.json` 中 `pim.clock_period_ns=0.63`、`LOADN/LOADN_PER_BYTE=12/0.125`、`STOREN/STOREN_PER_BYTE=10/0.1`、`MAC=1`、链路 64/128 Gbps、`cpu_model` 全部为占位假设（该文件 `parameter_sources` 一节逐项标注了 `origin=assumption`），由此反推的单核读峰值带宽约 12.7 GB/s，与甲方标称的 0.8 TB/s 相差约 63 倍，时钟假设也与 750 MHz 不符。本功能要求以两处真源为锚点完成拟合：一是目标规格与资料（`/data/fjg/flagOS/xinfangzhou-resource/NPM_SP100.tdf` 已确认 4 engine、32K INT8 MAC、8K FP16/BF16 MAC、2 条 engine read DMA；NeuProM Brief 佐证每引擎 256~8K INT8 MAC 网格、System DMA 与 L1/L2 两级共享存储，以及 Ceva-NeuPro-M 系列文档），二是厂商 L2A 分析器的逐任务数据（`gmls-device-1024` 参考树下 195 个 `analyzer_tiles*` 文件覆盖 66 张图，层级为 `analyzer_sequences → Sub_Sequence_N → Task_N`，每任务给出 `task_weights/input/output_byte_count` 字节数与 `task_total_weights_dma_L1_L2_external_cycles`（外部读）等分口径周期，可直接做「周期对字节」的线性拟合；写方向外部周期只有 overhead 口径，属口径缺口、按第八节待确认处理）。拟合动作包括：`clock_period_ns` 按 750 MHz 换算为约 1.3333 ns 并同步换算全部周期类参数的时间尺度；DMA 读方向基值与每字节斜率按分析器任务级「外部读周期对权重字节」拟合，并核对反推带宽相对 0.8 TB/s 的差距作为发现写入报告；计算原语按 `task_total_processing_cycles` 对 `task_engine_mac_count` 拟合；链路带宽、基础延迟与主机模型按甲方口径或 UPMEM 线性读写参考设定。拟合必须走既有工具链：训练集与留出集分离，通过 `scripts/calibrate_profile.py` 执行，留出集绝对相对误差中位数不超过 30%、第九十百分位数不超过 50% 才允许以 `--profile-out` 写回画像并把对应 `parameter_sources` 的 `origin` 从 `assumption` 升级为 `ceva_measured` 或 `fitted` 且附证据描述；日志覆盖不到的参数保留原值与 `assumption` 标记，并在最终报告中逐项声明。本文以「拟合报告生成、留出集阈值判定通过、画像 `parameter_sources` 中 `assumption` 项数显著下降且每处升级可溯源到分析器数据或规格条目」作为验收判据。

**R2（P0）8 设备×8 簇拓扑契约与全链路硬件配置同步**

　　通信瓶颈是本次分析的核心问题之一，而通信建模的粒度取决于资源层级抽象。现状与目标口径存在一处实测矛盾：现画像与配置是 1 设备 × 64 簇 × 1（跨核通信全部走同一条 `PIM_Inter_Cluster` 链路），而需求方明确 DIMM 条即设备、每条 8 或 16 个 PIM，一台服务器 64 核应建模为 8 设备 × 8 簇 × 1；同时 genesim 侧存在契约级硬约束——`genesim/src/config_loader.py:163` 把 `system.num_pim_devices` 限定为 1，`CEVA_CORE_COUNTS=(1,64,128)`（`config_loader.py:323`）只校验 `clusters_per_device`，「核数用满」门禁也以 `clusters_per_device` 为判据（`genesim/src/scheduler/gene_sim_scheduler.py:3106`），因此 8×8×1 不是改配置就能生效的，必须扩展正式机器形状契约（例如允许 (设备数, 每设备簇数) 组合 (1,64)、(8,8)、(4,16)、(1,128)，以总核数作为机器身份），并把用满校验改为按总核数判定。在此之上，本功能要求完成全链路同步：`dpu_to_cluster` 采用 (设备, 簇) 二元组（现有格式已支持，见 `gene_sim_scheduler.py:3085` 的范围校验），由 `scripts/export_fixed_pu_mapping.py` 与 `genesim_bridge/placement_export.py` 生成 8×8 映射；DIMM 内跨簇与跨 DIMM 通信配置为不同链路（跨设备走设备间直连链路或 HOST 中转，按甲方拓扑确认结果落地）；建立「拟合用 `ceva_64core_4e`（与真机日志同口径）+ 分析用 1 engine 产品画像」的双画像，两者由同一参数源派生、切换只改画像文件；`scripts/export_pp_placement.py`、`scripts/run_full_pipeline.py`、`scripts/refine_ir_with_flagtree.py` 的默认值随画像自动推导；`genesim/run_all.sh` 当前写死的 `PROFILE=ceva_64core_4e.json` 与 `tp16_pp4` 放置改为可随画像与策略参数化；FlagTree 侧 WRAM、DMA 对齐等编译预算继续从同一画像经 `PIMHardwareConfig`/`FLAGTREE_PIM_*` 下发。本文以「`--dry-run` 结构检查通过、`export_fixed_pu_mapping.py --num-dpus 64` 产出 8×8 一对一映射且 scheduler 核数校验通过、修改画像任一字段后从图编译产物到 genesim `run_manifest` 可追到同源值（如 `compile_profile_sha256` 变化）、4e/1e 双画像切换无需改代码」作为验收判据。

**R3（P0）性能瓶颈分析实验矩阵与性能数据**

　　有了可信参数与正确拓扑之后，需要用受控实验回答「通信瓶颈影响有多大、访存瓶颈（DDR4/DDR5 参数、时钟频率）影响有多大、PP/TP 并行与切分影响多大」。现状是扫描基建已存在但从未按本目标系统执行：`scripts/tune_sweep.py` 配合 `examples/tune/hardware_sweep.yaml` 支持逐字段扫描（自动区分重编与只重仿真）并输出 `sweep.jsonl`、`sensitivity.json`、`pareto.csv`、`report.md`，而基线数据只有当前假设参数下 10 请求合成轨迹的一组（平均逐词元时延 0.233 s、聚合吞吐 5.546 tok/s）。本功能要求首先固定饱和并发基准负载：64 个并发请求、输入 128 词元、输出 256 词元、固定到达时刻，用 `./run.sh --trace --fixed` 或等效参数生成并冻结轨迹（种子入报告），另附单请求负载单独报告逐词元时延；然后在固定其余变量的前提下执行六类扫描：内存带宽档位（如 0.1/0.2/0.4/0.8/1.6 TB/s）、时钟频率（如 500/600/750/900/1000 MHz，经 `clock_period_ns` 换算）、DDR4/DDR5 典型档位（按第六节规格表折算每核聚合带宽）、PP/TP 切分组合（tp8_pp8、tp16_pp4、tp32_pp2 等满足整除约束的合法组合）、通信链路敏感性（链路带宽与基础延迟各上下调整约两倍，并设关闭通信计费的对照点）、以及 INT8 敏感性（`bytes_per_element=1` 并按 INT8 算力口径折算的对照档）。每个扫描点须落盘完整结果（`summary.json`、`communication_metrics.json`、`memory_metrics.json`、`pim_capacity_metrics.json`），汇总时分解通信服务时间占比、本地访存占比、链路排队占比与主机编排占比，用于定位首要瓶颈。本文以「每个维度不少于三个有效数据点、每个点有可复现命令与 `sim_key`/`run_manifest` 可追溯、汇总表中数字与落盘 JSON 一致（报告校对环节逐项核对）」作为验收判据。

**R4（P0）上百 tokens/s 聚合吞吐目标的硬件条件反推**

　　甲方的核心目标是聚合吞吐达到上百 tokens/s，即相对当前基线（5.546 tok/s）提升约 18 倍以上，报告必须回答「硬件设计要满足什么条件」。本功能要求从目标反推与正向验证两个方向闭合：反推方向按每词元解码必需访问的字节量（全模型权重一次读出加 KV 增量，按 FP16 与 INT8 两档字节口径）除以目标步长时间，得到必需的聚合访存带宽，再结合每核 0.8 TB/s 上限得出最小核数；同理按每步浮点量与每核 FP16 约 12.3 TFLOPS（8K FP16 MAC × 750 MHz）、INT8 约 49 TOPS（32K INT8 MAC × 750 MHz，与甲方「约 50 INT8 TOPS」一致）得出算力条件，按 TP 归约每步传输字节数乘目标步频得出链路条件。正向验证方向用 R3 的扫描数据核对反推结论：在扫描覆盖范围内找到满足或不满足 100 tok/s 的实测点，不外推超过扫描覆盖的区间。结论须明确到「多少核、多大聚合带宽、什么链路规格、什么精度口径下可达标，当前规格的差距在哪一项」，并给出软件侧配套建议（最优切分组合、通信优化方向、批量与调度建议）。本文以「反推公式与假设在报告中完整列出、结论与至少一个扫描数据点互证、FP16 与 INT8 两档结论齐备」作为验收判据。

**R5（P0）性能瓶颈分析报告成文**

　　所有分析最终汇聚为一份交付报告，且需求方对写作形式有明确约束。本功能要求使用 `/home/jgfeng/.claude/skills/techdoc` 技能撰写报告，输出到 `docs/` 目录，内容必须包含五部分：评测目标、评测方法及命令、评测性能数据、性能瓶颈分析实验数据或作图、结论（为满足上百 tokens/s 目标的软硬件设计建议）。写作形式为：以段落式描述为主，仅在逻辑性强的步骤处用标题；每章节开头有一段总起；段内句子之间保持因果、转折或递进关系；每个自然段开头空两个全角空格；报告须有一张性能瓶颈分析总体框架流程图，图前有一段引导文字并按「如图所示」引出；所有图表有标题和全文连续的标号；用词准确，杜绝中英文混合（英文专有名词除外）。报告中的性能数据必须与 R3 落盘的源数据逐项核对（结合源码与数据复查，不凭印象抄录）。本文以「报告由 techdoc 技能生成、五部分齐备、图表编号与引导规范符合、抽样核对性能数字与落盘 JSON 一致」作为验收判据。

### 2.2 核心流程

　　执行顺序上，首先完成 R1 的参数拟合与 R2 的契约同步：R1 以真机日志为输入产出拟合后的 4e 画像，R2 扩展机器形状契约并建立 8×8×1 与 1e 产品画像，两者互不阻塞可并行推进，但汇合点是一次「拟合参数 + 新拓扑」的联合端到端验证（`run_full_pipeline.py` 与 `./run_all.sh`）。随后在此基础上冻结基准负载并执行 R3 的六类扫描，扫描全部基于同一画像与同一轨迹以保证可比性；R4 在扫描数据齐备后做目标反推与互证；最后由 R5 汇总成文。每一步的输入输出都通过既有契约衔接：拟合结果写回画像的 `parameter_sources`，画像经 `compile_profile_sha256` 进入编译产物身份，仿真结果经 `run_manifest` 与 `sim_key` 落盘可追溯，报告引用这些证据链完成校对。

### 2.3 边界定义

　　本需求包含：genesim 代价模型参数的拟合与画像升级、CEVA 机器形状契约扩展与三仓配置同步、基准负载与六类瓶颈扫描、百 tokens/s 硬件条件结论、性能瓶颈分析报告。不包含：全链路 INT8 量化的编译与数值对拍改造（INT8 仅作为代价模型口径的敏感性对照档，量化实施建议只写进报告结论）；数值正确性链路的任何改动（numpy 假后端与 PyTorch 逐元素对拍保持现状）；跨服务器多机扩展（只考虑单服务器 64 核）；新算子支持与通用融合框架（沿用既有 GEMM/GEMV/激活融合路径）；以及在真机仿真器上成体系的扫参（补跑仅限已有日志覆盖不到的关键原语定向微基准）。`result_maturity` 力争随拟合通过升级，但不作为硬性验收项——证据链不足时以 `model_prediction` 成熟度交付并在报告中声明边界。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　本需求横跨三个仓库，改动集中在「画像与契约、导出与编译入口、校验与调度、扫描与报告」四类位置，逐文件影响如下表所示，其中契约扩展（config_loader 与画像结构）是其余改动的公共前置。

| 仓库 | 文件 | 现状与影响 |
| --- | --- | --- |
| flagos-pim-compiler | `contracts/profiles/ceva_64core_4e.json` 及新增画像 | 30 项参数来源中 29 项假设；本轮拟合写回并新增 8×8×1 与 1 engine 画像 |
| flagos-pim-compiler | `contracts/hardware_profile.py:83,130,147` | `HardwareProfile` 及总核数、DPU 校验；需支持多设备形状下的推导与校验 |
| flagos-pim-compiler | `scripts/export_pp_placement.py`、`scripts/run_full_pipeline.py`、`scripts/refine_ir_with_flagtree.py` | 默认值已从画像推导；需跟随新画像与拓扑参数化 |
| flagos-pim-compiler | `genesim_bridge/placement_export.py` | `dpu_to_cluster` 生成处；需产出 (设备, 簇) 二元组的 8×8 映射 |
| flagos-pim-compiler | `scripts/calibrate_profile.py`、`scripts/tune_sweep.py` | 拟合门禁与硬件扫描入口；按阈值与扫描矩阵配置使用，预计小改 |
| genesim | `src/config_loader.py:163,323` | `num_pim_devices` 硬约束为 1、核数白名单；契约扩展的核心改动点 |
| genesim | `src/scheduler/gene_sim_scheduler.py:3054-3114` | CEVA 一对一映射与用满校验；判据从每设备簇数改为总核数 |
| genesim | `src/node/node.py`、`src/backend/comm_lib.py` | 通信选路与 HOST 中转；跨设备链路路由按新拓扑核对 |
| genesim | `conf/ceva_64core_*.yaml`、`run_all.sh`、`run.sh` | 场景配置与一键脚本；`run_all.sh` 写死的画像与放置改为参数化 |
| FlagTree | `lib/Dialect/TritonPIM/Transforms/TileToBudget.cpp`（WRAM/DMA 预算入口） | 算子编译侧预算继续从画像同源下发；预计无代码改动，仅核对同步生效 |

2. **潜在技术风险与应对建议**

　　第一，0.8 TB/s 的口径未确认（每核聚合还是整 机共享、单向还是读写合计、是否扣除刷新与纠错开销），不同理解会使带宽档位整体平移，直接改变百 tokens/s 结论。应对：在甲方确认前按「每核聚合单向带宽」假设执行并显著声明，把它同时列为扫描维度使结论对口径不敏感。第二，真机日志单元名（如 `Sys_DMA4-queue0`）与 genesim 抽象原语（LOADN/STOREN 等）之间需要建立映射，映射错误会造成拟合系统性偏移。应对：先取若干已知字节数的传输人工核对周期量级，再批量拟合。第三，8×8 契约改动触及 genesim 正式校验层，回归面较大。应对：门禁按总核数语义扩展并补正反用例，跑全量回归。第四，拟合可能达不到 30%/50% 阈值。应对：允许以 `report_only` 交付误差分布，画像保持 `assumption` 并声明，分析照常进行但结论成熟度如实标注。第五，FP16 口径下百 tokens/s 可能被证明不可达。应对：这本身是有价值的结论，报告如实给出「FP16 差多少、INT8 或多大带宽可补齐」的条件边界。

## 四、非功能需求

　　可复现性方面，基准负载、扫描矩阵与全部评测命令必须原文写入报告（含环境激活、种子、参数），任何第三方按命令重跑应得到一致结果；仿真本身的确定性由既有严格复跑机制保证。可审计性方面，每个性能数字必须能追溯到落盘的 `summary.json` 与 `run_manifest`，每个拟合参数必须能追溯到 `parameter_sources` 的证据条目，报告中不出现无出处的数字。兼容性方面，非 CEVA 链路（GPT2、UPMEM 校准、通用 PIM 放置搜索）的行为不得因契约扩展而改变，以现有回归测试全绿为准；同时代码改动遵守仓库「最小实现、先搜索再写」约束，扫描与拟合优先复用 `tune_sweep.py`、`calibrate_profile.py` 等既有入口而非新增并行路径。

## 五、验收标准

1. **回归判据**

　　所有代码改动以仓库既有验证命令为准：图编译器快速回归 `python -m pytest tests/ -q -k "not llama2_7b"`，7B 全量另开一轮 `python -m pytest tests/ -q -k "llama2_7b"`，genesim 侧 `./run.sh --test`；基线为当前 main 分支全绿状态，通过条件为新增改动后上述命令零失败。

2. **快速端到端验收**

　　完整链路验证执行 `python scripts/run_full_pipeline.py --num-stages 4`（图编译 → 算子编译 → genesim），genesim 侧性能仿真主用 `./run_all.sh`（已合并原五步：模型 IR、请求轨迹、TTIR/PIMIR 成本精化、仿真）；通过条件为两种入口在新画像下完整跑通且产物身份（放置 sidecar、`compile_profile_sha256`、`run_manifest`）指向本轮拟合后的画像。

3. **逐项验收条件**

　　对应第 2.1 节编号：R1 以拟合报告、留出集阈值判定与画像 `parameter_sources` 升级记录验收；R2 以 `--dry-run` 通过、8×8 一对一映射生成、scheduler 核数校验通过、双画像切换生效验收；R3 以六类扫描维度的有效数据点、可复现命令与落盘结果一致性验收；R4 以反推公式、扫描互证点与 FP16/INT8 双档结论验收；R5 以 techdoc 技能生成、五部分齐备、格式规范与数字校对验收。

4. **性能判据**

　　性能数据以 genesim 流水仿真的 `total_time_s`、`throughput_tokens_per_s`、`average_mean_tpot_s` 及 `communication_metrics`、`memory_metrics` 分项为准，比较边界固定为同一画像、同一轨迹、同一放置策略下的相对差异；拟合误差按「预填充/解码 × 计算/DMA/主机/通信」分组统计留出集绝对相对误差的中位数与第九十百分位数；结果成熟度如实标注 `model_prediction`，仅在证据链完整时升级。

5. **不回归判据**

　　既有 CEVA 64 核 tp16_pp4 链路在参数更新前后的行为变化必须全部可由画像差异解释；数值对拍链路（numpy 假后端与 PyTorch 逐元素对齐）结果不得变化；UPMEM 校准配置与通用 PIM 搜索语义不得变化。仅替换配置数值而不执行拟合与扫描、或报告数字无法追溯到落盘 JSON 的，均属无效验收。

## 六、调研补充信息

　　CEVA 产品规格以甲方资料为准：`/data/fjg/flagOS/xinfangzhou-resource/` 下的 `NPM_SP100.tdf`（已核实 4 engine、32K INT8 MAC、8K FP16/BF16 MAC、2 条 engine read DMA、Core Memory Bandwidth 128；其 `DDR Size=3983 MB` 属 GC 硬件画像口径、不构成仿真装载上限——单核实跑装载约 8.9 GiB 成功，见 docs/design-multi-ceva-cascade-20261114.md 修正记录）、`NeuProM Brief.pdf`（非 NDA：每引擎 NMU 为 256~8K INT8 MAC 网格、另含 32K INT4 与 4K FP16 MAC、System DMA、L1/L2 两级共享存储；其 NPM16K 宣传口径为 1.1 GHz/8M L2，与产品 750 MHz 属不同配置，佐证时钟须以甲方确认为准）、`Ceva-NeuPro-M_High_Level_ArchSpec_V1.6.6.GA.pdf` 及 VBU 系列；单 CEVA 资料在 `/home/jgfeng/ceva`（只读）。真机运行证据在 `/data/fjg/ceva` 与 `/data/fjg/ceva/runs`：`ours_e2e_single_baseline_20261118/run/performance_counters.txt` 给出阶段级周期（prompt 1,028,315,650、decode 每步 19,588,543~20,826,264、full_execution 1,234,494,102，本轮已核对），拟合主数据源是 `gmls-device-1024` 参考树的 analyzer 逐任务数据（见 R1），`CycleEstimation.csv` 只有单元级周期、无传输字节与任务关联，仅作交叉参考。HOST 访问 DDR 带宽参考 UPMEM 线性读写带宽，本仓 `genesim/tools/upmem_checker` 已有校准口径（读斜率约 709.85 MB/s、写斜率约 716.44 MB/s，单 DPU 口径，见 docs/cost-model-config-20261105.md 表 3），放大到 64 核的聚合口径待甲方确认。DDR 档位换算依据 JEDEC 公开速率定义：单通道峰值带宽等于速率乘以 8 字节总线宽度，未计总线效率与刷新损耗，典型档位与每核 16 通道折算如下表，通道数假设需甲方认可。

　　表 1　DDR 典型档位与折算带宽（来源：JEDEC 速率定义；前提：峰值理论带宽，未含效率因子）

| DDR 档位 | 单通道带宽（GB/s） | 16 通道折算（GB/s） | 32 通道折算（GB/s） |
| --- | --- | --- | --- |
| DDR4-2666 | 21.3 | 340.8 | 681.6 |
| DDR4-3200 | 25.6 | 409.6 | 819.2 |
| DDR5-4800 | 38.4 | 614.4 | 1228.8 |
| DDR5-5600 | 44.8 | 716.8 | 1433.6 |
| DDR5-6400 | 51.2 | 819.2 | 1638.4 |

　　由表 1 可见，甲方标称的约 0.8 TB/s 与「DDR5-6400 × 16 通道」或「DDR4-3200 × 32 通道」量级吻合，可作为带宽档位扫描与 0.1 至 1.6 TB/s 纯带宽扫描的锚点。

## 七、本轮实测对既有结论的修正

1. 　　原始需求描述称代价模型三层抽象「设置就是 8,1,1 或 16,1,1」，与现网实现不符：实测 `genesim/src/config_loader.py:163` 将 `system.num_pim_devices` 硬约束为 1，现画像为 1 设备 × 64 簇 × 1。经与需求方确认，正式口径改为 8 设备 × 8 簇 × 1，作为契约扩展实施。  
2. 　　「当前特定参数数值是猜测的」经实测属实且程度更甚：画像 `parameter_sources` 共 30 项，其中 29 项 `origin=assumption`、仅 `ceva.engines_per_core` 为 `ceva_measured`；时钟、DMA 斜率、链路、主机模型全部无证据。  
3. 　　TDF 记录的 `DDR Size=3983MB` 与「单核 local memory 8 GB」并存，且 3983 MB 属 GC 硬件画像口径、不构成仿真装载上限（单核实跑装载约 8.9 GiB 成功，依据 docs/design-multi-ceva-cascade-20261114.md 修正记录）；画像须区分仿真平台口径（拟合用）与产品口径（分析用），容量结论以甲方 8 GB 产品口径为准并保留进制待确认。  
4. 　　原始描述所列真机 log（`/data/fjg/ceva` 的 `CycleEstimation.csv`）经实测不能直接支撑字节斜率拟合：该文件只有单元级起止周期（109 种单元名）、无传输字节数，Task ID 与图任务无关联表；可支撑拟合的是 L2A 分析器 `analyzer_tiles*` 逐任务数据（195 文件、66 图、含字节与分口径周期），两者角色据此区分——分析器数据拟合、单元日志交叉参考。  

## 八、待确认事项

1. 　　单核 8 GB 的十进制/二进制口径（画像现按 8,000,000,000 字节假设），影响容量结论与切分可行性。  
2. 　　0.8 TB/s 的确切口径：每核还是整机聚合、单向还是读写合计、是否扣除刷新与纠错开销。  
3. 　　HOST 访问 DDR 参考 UPMEM 线性读写带宽的具体取值，以及放大到 64 核时按每核独立还是共享链路聚合。  
4. 　　DDR 通道数与位宽假设（表 1 按 16 或 32 通道折算），以及是否需要指定具体 DDR 代次与型号清单。  
5. 　　跨 DIMM 互连拓扑：设备间是直连链路还是经 HOST 中转，链路带宽与基础延迟的甲方口径。  
6. 　　750 MHz 时钟域的边界：NPU 引擎、DMA 与主机链路是否同频，不同域需在画像中分别标注。  
7. 　　饱和并发基准负载参数（64 并发、输入 128、输出 256、固定到达）是否需甲方认可后冻结。  
8. 　　分析器写方向外部 DMA 周期只有 overhead 口径（`task_total_write_data_dma_external_overhead_cycles`），非 overhead 的外部写周期字段缺失：STOREN/STOREN_PER_BYTE 的拟合口径需评审定夺（以 L1_L2 输出口径近似并标注，或补跑真机定向微基准覆盖）。  
9. 　　compute 类样本的 `operator/artifact_phase` 必须与 PIM MLIR 相位原语逐项对齐（校准写回契约要求 `artifact_phase` 为画像 `cycle_costs` 既有键），`Task_Name` 语义名与 `task_op_type` 数值码到抽象原语的映射表需技术负责人评审。  

## 九、附原始需求描述

背景：
当前已经实现了存算一体编译框架，走通了从图编译->算子编译->genesim流程。

核心目标：
1.genesim评估模型拟合pim架构ceva特性；
2.针对ceva架构特性，新增或调整从图编译->算子编译->genesim全链路硬件特性相关的配置以及同步；
3.对ceva架构特性，提升llama27b推理性能，进行性能瓶颈分析，尤其是通信瓶颈影响有多大？还有访存瓶颈，例如：ddr4,ddr5相关参数，时钟频率等硬件参数，以及pp,tp并行，切分等对推理性能的影响。给性能瓶颈分析报告。需要有性能数据，例如：不同内存带宽下推理性能，不同时钟频率下推理性能，不同ddr4，不同ddr5等相关参数下的推理性能；
4.核心目标是为了达到上百tokens/s，硬件设计方面需要满足什么条件，这些都需要写入到性能瓶颈分析报告中。
5.性能瓶颈分析报告需要包括的内容：评测目标，评测方法及命令，评测性能数据，以及性能瓶颈分析实验数据或者作图，结论（为满足上百/tokens目标，软硬件设计有什么建议），编写这个文档需要用/home/jgfeng/.claude/skills/techdoc skills来写。

思路：
相关仓库：
 /data2/jgfeng_data2/ywci/flagos-pim-compiler 图编译器                                                                                  
/data2/jgfeng_data2/ywci/genesim  模拟器                                                                                              
/data2/jgfeng_data2/ywci/flagOS-installers/FlagTree  算子编译器

考核指标：
1.针对ceva架构特性，新增或调整genesim评估模型相关参数数值或计算公式（当前特定参数数值是猜测的，可能需要调整，需要根据ceva硬件特性来）；
2.针对ceva架构特性，新增或调整从图编译->算子编译->genesim全链路硬件特性相关的配置以及同步；
3.对ceva架构特性，提升llama27b推理性能，进行性能瓶颈分析，尤其是通信瓶颈影响有多大？还有访存瓶颈，例如：ddr4,ddr5相关参数，时钟频率等硬件参数，以及pp,tp并行，切分等对推理性能的影响。给性能瓶颈分析报告。需要有性能数据，例如：不同内存带宽下推理性能，不同时钟频率下推理性能，不同ddr4，不同ddr5等相关参数下的推理性能；
4.甲方的核心目标是为了达到上百tokens/s，硬件设计方面需要满足什么条件，这些都需要写入到性能瓶颈分析报告中。
5.性能瓶颈分析报告需要包括的内容：评测目标，评测方法及命令，评测性能数据，以及性能瓶颈分析实验数据或者作图，结论（为满足上百/tokens目标，软硬件设计有什么建议），编写这个文档需要用/home/jgfeng/.claude/skills/techdoc skills来写。
性能瓶颈分析报告写作形式：
1）尽量段落式描述，除非里面具有较强逻辑的标题，例如：步骤；
2）每章节开头有1段总起段落描述。每段之间有逻辑，每段中各个句子注意逻辑关系；
3）每个自然段开头空两个字；
4）要有性能瓶颈分析总体的框架流程图，注意图表前面要有1段话描述，然后如图/表所示；
5）图表要有标题和标号；
6）用词准确，杜绝中英文混合，除非英文专有名词。

我们采用ceva的硬件特性信息(ceva硬件特性重点参考下面这个)：
1.每个NPU（算1个pim核心）最终产品是1个32K 的engine（目前模拟器用的是4个8K的 engine，算一个pim核心，也就是1个ceva），750 MHz时钟。每个NPU的算力大概50 INT8 TOPS（200 INT4 TOPS）。NPU访问DDR的带宽大概0.8T。HOST访问DDR的带宽可以参考UPMEM的线性读写带宽；
2./data/fjg/flagOS/xinfangzhou-resource/NPM_SP100.tdf  /data/fjg/flagOS/xinfangzhou-resource/NeuProM Brief.pdf ,/data/fjg/flagOS/xinfangzhou-resource/VBU* /data/fjg/flagOS/xinfangzhou-resource/Ceva-NeuPro-M*
3. 在一台服务器上，PIM颗粒就是设备本身，虽然每一dimm 条上可能会有8个PIM 或16个PIM。对于host来说，这个就是8个或16个PIM核设备。如果每个PIM上只放单个运算核，代价模型的三层仿真抽象设置就是8，1，1或16，1，1
4.单核心local memory是8 GB. 嗯，所以要基本上那个就假定就是一个服务器上面儿有64个核，这样儿，就是每个是8 GB
5.当前的ceva硬件仿真器：现在用的硬件仿真器的配置是 m32k_vpu500_dtcm64_8m_1024k_4e （实际产品的最终型号是1 engine）
6./home/jgfeng/ceva，这是单ceva相关资料，里面资料不要动，尽可以阅读。
7.当前可成功运行ceva硬件仿真器，输出性能或log信息如下，或许有参考价值：/data/fjg/ceva，/data/fjg/ceva/runs

相关genesim模型：
 /data/fjg/flagOS/flagos-pim-compiler/docs/Genesim使用手册.md
 /data/fjg/flagOS/flagos-pim-compiler/docs/tune-user-guide-20261113.md
 /data/fjg/flagOS/flagos-pim-compiler/docs/cost-model-config-20261105.md

注意点：
1.确保ceva特性同时影响图编译、算子编译、genesim，不能只影响另一端，确保完全生效；
2.确保genesim cost评估模型可有效拟合ceva特性；
3.genesim推理仿真实验准确，符合客观实际规律；
4.编写性能瓶颈分析报告仔细校对，尤其是里面的性能数据，要结合着源码和数据来看。

验证命令：
# 快速回归，约 16 秒，232 个用例
python -m pytest tests/ -q -k "not llama2_7b" （平时迭代用这个。）

# 7B 全量，另开一轮
python -m pytest tests/ -q -k "llama2_7b"

完整一轮 genesim->图编译/算子编译->genesim
python scripts/run_full_pipeline.py --num-stages 4

genesim：
 ./run.sh --test

下面5步都改为了：
./run_all.sh （性能仿真主要用这个）

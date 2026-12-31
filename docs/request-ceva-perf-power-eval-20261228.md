# 需求文档：CEVA性能评测一键化与genesim推理功耗参数

> 文档编号：request-ceva-perf-power-eval-20261228  
> 创建日期：2026-12-28  
> 关联项目：flagos-pim-compiler、genesim、FlagTree  
> 关联依据：docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx  

**速览**
　　现在有两件事要做。第一，把之前手工串联的一套性能评测过程收成一个命令，运行时指定一个文件夹，日志、原始数据、汇总结果和报告所需材料都放进这个文件夹，换一个目录也能重复得到同样结果。第二，让推理模拟程序在仿真结束后给出最多五个有公开依据的功耗或能耗数字，并说明每个数字来自哪份计数、哪条公式和哪份资料。完成后，评测过程可一键复现，产物不散落在仓库各处，新增数字可逐项追溯且不改变原有性能结果。

## 一、需求背景与目标

　　项目已初步搭起存算一体编译框架；存算一体，也就是把计算放到存储阵列内部完成的技术，英文缩写为 PIM。这条链路先从图编译开始，图编译由仓库 `flagos-pim-compiler` 承担；`flagos-pim-compiler` 是图编译器，也就是把模型计算图拆成可执行计划并安排代价统计的程序。随后由仓库 `flagOS-installers/FlagTree` 完成算子编译；`FlagTree` 是算子编译器，也就是把单个算子编译成底层可执行形式的程序。最后交给仓库 `genesim` 做推理仿真；`genesim` 是模拟器，也就是按配置估算推理时延与资源占用的程序。已有测试与 20261220 版报告记录了这条路径已经跑通，其中 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 是本次自动化评测的依据文档。本次需求阶段只做只读核对与测试收集，未重跑整条 7B 全流程。

　　该报告包含 27 张表，编号覆盖表 1 至表 21 以及 1b、8b、12b、15b、15c、15d 六张补充表，附录 B 给出复现命令，附录 C 表 21 登记 E1 到 E74 条数据来源，正文数字主要取自 `test-results/ceva-phase-bench/aggregate.json` 的 `lane` 字段。报告评测使用 phase 域，即消费厂商按模型阶段给出的周期与访存数据的成本计算路径。这次核对发现，报告评测链路并不是单一入口：`scripts/run_phase_bench.sh` 负责泳道调度，`scripts/tune_pipeline.py` 与 `scripts/tune_sweep.py` 负责单条泳道，`scripts/harvest_phase_results.py` 与 `scripts/aggregate_ceva_bench.py` 负责汇总，容量、DIMM 估算与 roofline 分别由 `scripts/phase_capacity_table.py`、`scripts/dimm_roofline_sweep.py`、`scripts/tokens_target_roofline.py` 生成，其中 DIMM 即内存条模块，roofline 即按访存带宽与算力上限估算性能的方法。仓库里的结果根目录在 `scripts/bench_model.sh:19` 固定为 `test-results/ceva-phase-bench`，`scripts/run_phase_bench.sh:25` 直接取这个根目录，90 份 `examples/tune/phase_*.yaml` 又把 `output.dir` 写死到 `../../test-results/ceva-phase-bench/<泳道>`，泳道即一条独立配置的评测运行，例如 `examples/tune/phase_bench_baseline.yaml:124-125`；并行日志只落在 `${PHASE_ROOT}/_logs/$STAGE`，见 `scripts/run_phase_bench.sh:601` 与 `680`。20261220 报告对应的启动、收数和排版脚本则放在仓外任务目录 `tmp/ceva-perf-ana-llama2-7b-phasebench-20261220/` 的 `final_launch.sh`、`collect_results.py`、`build_report.py` 中，尚未成为仓库内可重复调用的一键入口。

　　另一方面，`genesim` 目前没有功耗或能耗输出。对 `genesim` 的 `src/`、`scripts/`、`conf/`、`tests/` 与 `run_all.sh` 搜索 `power`、`energy`、`功耗`、`能耗`、`joule`、`watt` 只命中外部依赖 DRAMsim3 的配置文件 `src/external/DRAMsim3/configs/` 中的功耗配置段，以及 `src/pim/interleaving_mapper.py:235` 一处 power-of-two 注释，DRAMsim3 即一个外部内存仿真组件，这些配置段没有接入摘要或结果文件；`docs/request-ir-cost-20261012.md:83` 也记录过三个仓库没有能耗数据。不过 `genesim` 已能记录可用于功耗建模的活动量：`src/scheduler/gene_sim_scheduler.py:14710` 汇总 `efficiency_metrics`，其中 `compute` 给出 `total_useful_flops`，`memory` 给出字节与时长，`communication` 给出链路传输时长与排队时间；`src/scheduler/gene_sim_scheduler.py:15423` 与 `15457` 分别组装 `communication_metrics` 与 `memory_metrics`；`src/scheduler/gene_sim_scheduler.py:14994` 到 `15059` 按请求记录 `zone_bytes`、`dma_bytes`、`decode_tokens` 与权重搬运量；`pim_traces/` 中的 `.pim_trace` 保存逐算子指令轨迹，`src/pim/pim_trace_loader.py` 负责读取这些轨迹；硬件配置里已有 `clock_period_ns: 1.3333333333`、`multipliers: 8192`、`ceva.engines_per_core: 4` 与 `ceva.int8_macs_per_engine: 8192`，见 `genesim/conf/ceva_64core_4e.yaml:114-116` 与 `271-275`，对应 750 MHz 时钟。可用活动量足以支撑基于公开能量系数的自底向上估算，但电压、工艺节点、温度、漏电流与各类操作的能量系数目前都不在 `genesim` 中，必须外置为带来源的配置并显式说明假设。

### 核心目标

　　本节逐字保留原始需求的目标表述，后续所有功能点只做细化，不扩大也不缩小这两条目标的范围。  
> 1.将docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx中相关自动化评测脚本的输出，能够log日志以及评测数据或者产物可统一输出到特定文件夹中，一键自动化评测以及输出；  
> 2.在genesim模拟器上可输出AI推理仿真所需要的功耗参数，不超过5个，功耗指标是业界公认的，同时评测方法，提取方法，计算方法科学合理。  

　　这两条目标可以细化为五类约束。其一，依据文档是 20261220 报告本身，需要先还原报告中每一章、每一张表对应的脚本、命令、输入、输出文件与指标字段，再据此设计一键入口，不得凭二手转述拼凑链路。其二，一键入口必须由调用方指定输出文件夹，相关日志、原始数据、中间产物、最终评测数据与报告生成所需文件都落在该文件夹内，并附可核对的清单文件。其三，发布出来的功耗与能耗主指标总数不超过 5 个，每个指标都要有业界公认的定义、明确量纲、可复核公式和一手来源，并且能从 `genesim` 现有或可提取的活动量推导；功耗模型的动态与静态部分必须分开建模，参数与假设必须外置且可追溯。其四，一键评测与功耗输出不得改变既有性能评测公式、既有报告数字和既有测试行为，不改动 20261220 文档本身，不把大体积评测产物提交进仓库。其五，验证要包含可执行的回归命令、一键评测的重复复现核对，以及功耗公式的手算用例、独立重算与公开数据量级对照。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按“先还原报告链路并建立一键入口，再约束输出目录与清单，再补健壮性与兼容性，最后完成功耗指标选择、模型、输出与验证”的顺序组织。前四项对应第一条目标，后四项对应第二条目标，二者共享同一套产物归集与可追溯思路。

**R1 报告评测链路核对矩阵与一键入口**

　　本功能点优先级为 P0。当前 20261220 报告已经有可复用的脚本与命令，但执行顺序依赖附录 B 的人工串联：容量核算由 `scripts/phase_capacity_table.py` 完成，泳道由 `scripts/run_phase_bench.sh` 调用 `scripts/tune_pipeline.py` 与 `scripts/tune_sweep.py` 完成，汇总由 `scripts/harvest_phase_results.py` 与 `scripts/aggregate_ceva_bench.py` 完成，DIMM 估算与 roofline 分别由 `scripts/dimm_roofline_sweep.py` 与 `scripts/tokens_target_roofline.py` 完成，静态输入还要经过 `scripts/export_gml.py` 导出 GML，即厂商使用的图描述文件格式，再经过 `scripts/export_phase_costs.py`、`scripts/derive_prefill256_factor.py`、`scripts/apply_prefill256_factor.py` 与 `scripts/check_comm_small_graph.py`，其中 sidecar 即随主产物一起保存的辅助数据文件。这些脚本各自有参数，但没有一个仓库内入口按报告顺序一次跑完并把产物收进同一目录。本需求要求先直接解析 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 的正文、27 张表、附录 B 命令与附录 C 表 21，建立“报告章节或表格、脚本、命令、输入、输出文件、指标字段”的核对矩阵，矩阵要逐表、逐命令落到实际文件名与字段名；随后在 `flagos-pim-compiler` 提供单命令入口，约定入口脚本为 `scripts/run_ceva_perf_eval.sh`，至少支持用 `--output-dir` 指定输出文件夹，按矩阵驱动报告链路的实际脚本，并保留已有脚本的单独调用能力。本文采用核对矩阵完整性检查与空目录实跑来验收：一键入口执行后，矩阵中登记的报告数据与产物都能在指定目录内找到或由 manifest 指向，manifest 即记录命令、输入、校验和与退出状态的清单文件，日志包含每个阶段的命令行、退出码与耗时。表 1 给出核对矩阵的骨架，完整到每一张表与每一条命令的矩阵由设计和实施文档补全并接受本项验收。

表 1　报告位置与自动化链路核对矩阵骨架
| 报告位置 | 脚本 | 关键命令 | 输入 | 输出文件与指标字段 |
|---|---|---|---|---|
| 2.1 至 2.4 表 1 至表 3、附录 A 表 20 | `contracts/profiles/ceva_64core_4e.json`、`genesim/conf/ceva_64core_4e.yaml`、`contracts/hardware_profile.py` | 无独立入口，由各脚本读取 | 硬件参数文件、厂商 sidecar、模型配置 | `clock_period_ns`、`ceva.int8_macs_per_engine`、`links.*.bandwidth_table`、`vendor_device_factors`、`parameter_sources` |
| 第三章 表 4 至表 6 | `scripts/phase_capacity_table.py` | `python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 --residency --pad 256 --out <输出>` | 硬件参数文件、模型配置、放置数据 | `capacity_w4_b*.md`、`capacity_fp16_b64.md`、`capacity_32c_kv8.md`；权重、算子分块暂存区、KV 即键值缓存与激活、合计、8 GB 门禁字段 |
| 4.1 至 4.8 表 7 至表 18 | `scripts/run_phase_bench.sh`、`scripts/tune_pipeline.py`、`scripts/tune_sweep.py`、`genesim/src/main.py` | `scripts/run_phase_bench.sh <阶段>`；`python scripts/tune_pipeline.py --config <yaml>`；`python scripts/tune_sweep.py --config <yaml> --best <best.json>` | `examples/tune/phase_bench_*.yaml`、`phase_sweep_*.yaml`、`genesim/traces/phase_bench_*.json`、`genesim/models/llama2_7b_vendor_phase_*.json` | 泳道目录下的 `best.json`、`sweep.jsonl`、`rounds.jsonl`、`effective_config.yaml`、`sim/<sim_key>/attempt-*/results/` 中的 `summary.json`、`batch_metrics.json`、`communication_metrics.json`、`memory_metrics.json`、`efficiency_metrics.json`、`run_manifest.json`、`sim.log`；字段 `total_time_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s`、`average_mean_tpot_s`、`average_ttft_s`、`pipeline_utilization`、`communication_time_s`、`memory_service_time_s`、`pim_capacity_max_resident_bytes` |
| 4.4 表 11 | `scripts/dimm_roofline_sweep.py` | `python scripts/dimm_roofline_sweep.py --model-config <config.json> --out <输出>` | 模型配置、硬件参数文件 | `dimm_roofline.md`；TTFT 即首 token 时延、TPOT 即逐 token 平均时延、输出 tok/s 字段 |
| 4.3 与 4.9 的 roofline 互证 | `scripts/tokens_target_roofline.py` | `python scripts/tokens_target_roofline.py --model-config <config.json> --profile <profile> --sweep-jsonl <jsonl> --out <输出>` | 模型配置、硬件参数文件、`roofline_sweep_input.jsonl` | `roofline.md`；目标反推与所需带宽字段 |
| 4.1 至 4.8 汇总 | `scripts/harvest_phase_results.py`、`scripts/aggregate_ceva_bench.py` | `python scripts/harvest_phase_results.py -o <matrix.md> --root <根目录>`；`python scripts/aggregate_ceva_bench.py --root <根目录>` | 各泳道产物目录 | `matrix.md`、`aggregate.json`、`roofline_sweep_input.jsonl`；`aggregate.json` 的 `lane` 字段含 `total_time_s`、`throughput_output_tokens_per_s`、`decode_aggregate_tokens_per_s`、`capacity_bytes`、`communication_time_s`、`memory_service_time_s`、`pipeline_utilization` |
| 第五章 表 19 | `scripts/harvest_phase_results.py`、`scripts/aggregate_ceva_bench.py`、`scripts/dimm_roofline_sweep.py` | 同上汇总与估算命令 | `aggregate.json`、各泳道 `summary.json`、`dimm_roofline.md` | 七类维度敏感度汇总；相对基线的变化区间与关键响应 |
| 附录 B 静态输入与门禁 | 厂商工作区 `run_all.sh`、`scripts/compile_gml.py`、`scripts/export_gml.py`、`scripts/export_phase_costs.py`、`scripts/derive_prefill256_factor.py`、`scripts/apply_prefill256_factor.py`、`scripts/check_comm_small_graph.py` | 附录 B 第 1 至 5 步命令 | 厂商图包、分析器 `profile` 与 `main.log`、模型 IR、放置文件、轨迹 | sidecar JSON、`device_factor_decode.json`、`device_factor_prefill.json`、回填后的泳道配置、小图核对日志；系数与门禁判据 |
| 附录 C 表 21 证据索引 | 任务目录 `collect_results.py`、`build_report.py` | `python collect_results.py`；`python build_report.py` | 各泳道选中结果 | `results.json`、`draft_final.md`、表 21 的 E1 至 E74 路径与证据类别 |

**R2 统一输出目录与机器可读清单**

　　本功能点优先级为 P0。现有各步骤虽然分别支持部分输出参数，例如 `scripts/tune_pipeline.py:70` 的 `--output-dir`、`scripts/tune_sweep.py:36` 的 `--output-dir`、`scripts/aggregate_ceva_bench.py:525` 的 `--out`、`scripts/harvest_phase_results.py:586` 的 `--root`、`scripts/run_full_pipeline.py:3337` 的 `--log-dir`，以及 `scripts/phase_capacity_table.py:56`、`scripts/dimm_roofline_sweep.py:103`、`scripts/tokens_target_roofline.py:276` 的 `--out`，但默认位置仍分散在 `test-results/ceva-phase-bench`、`test-results/ceva-bench`、`test-results/full-pipeline`、`genesim/results`、`genesim/pim_traces`、`genesim/traces`、`genesim/models` 与厂商工作区的 `runs/`；`scripts/run_phase_bench.sh` 的串行分支只把日志打到标准输出，只有并行分支在 `scripts/run_phase_bench.sh:601` 写 `_logs`。本需求要求一键入口把全部实际产生的日志、标准输出与标准错误、原始数据、中间产物、最终汇总以及报告生成所需文件统一写入调用方指定的文件夹，目录结构必须稳定且由机器可读的 `manifest.json` 完整列出。清单至少记录调用命令、生效配置及其校验和、三个仓库的提交与分支及工作区状态、工具链与 Python 版本、环境变量摘要、开始与结束时间、随机种子、每个阶段退出码、每个输出文件的相对路径与 SHA-256，以及只读外部输入的来源路径与校验和；还要登记无法完全复现的字段，例如随机 attempt 目录名与时间戳。写入必须先写临时文件再原子替换，清单与状态在全部步骤结束后最后落盘，失败时保留已有日志并在清单中写入失败阶段与退出码。本文采用空目录实跑、清单逐项核对与失败注入验收：输出目录外不得出现一键入口新产生的未声明文件，清单能覆盖目录内全部文件且校验和可复算，中断或失败后不会留下被当作成功结果的半成品。

**R3 自动化健壮性与可复现**

　　本功能点优先级为 P1。报告链路的部分步骤依赖厂商工作区与既有冻结输入，例如 `genesim/models/llama2_7b_vendor_phase_*.json`、`genesim/traces/phase_bench_*.json` 与 `scripts/run_phase_bench.sh` 中引用的 `SP_DECODE_PROFILE` 等厂商分析器文件；这些输入在干净检出的仓库中未必齐全，而且部分配置携带绝对路径，例如 `genesim/conf/ceva_64core_4e.yaml` 的 `vendor_device_factors.device_counters.path` 指向 `/data2/...`。一键入口必须在启动前做预检，路径从 `paths.json`、环境变量或参数解析，不新增个人绝对路径；缺少必要脚本、模型、轨迹或 sidecar 时立即以非零退出码失败并输出可操作的缺失项说明，不得静默复用旧结果或补造数据。对已存在的冻结静态输入，允许显式声明复用并在清单中登记路径与校验和；对报告链路中的每一步，必须捕获返回码与日志，任何非零返回都使整体失败。支持按需覆盖与原子写入，输出目录非空时默认拒绝覆盖，除非调用方明确允许；重复在同一配置下运行两次，核心性能与功耗指标必须一致，若存在不可复现字段必须在清单中声明并说明比较时如何处理。还应提供一个用于测试的轻量入口模式，通过减少扫描档位或复用声明过的静态输入来实际执行链路，不得用导入检查或伪造数值替代真实执行。本文采用缺失输入失败用例、两次独立目录复跑比较与中断恢复用例验收，核心字段按既有聚合字段定义比对。

**R4 兼容既有流程与性能统计定义不变**

　　本功能点优先级为 P0。20261220 报告的性能数字来自既有聚合脚本，聚合即把各泳道结果按统一公式汇总成一份机器可读数据：`scripts/aggregate_ceva_bench.py:190-191` 用 `batch_metrics.json` 的 `decode_tokens` 之和除以 `total_time_s` 减 `average_ttft_s` 得到 `decode_aggregate_tokens_per_s`，并把 `pim_capacity_max_resident_bytes` 记为 `capacity_bytes`；当前 `test-results/ceva-phase-bench/aggregate.json` 的 SHA-256 与报告附录 C 登记的 `26af3fdbf4b5ae8d17f0776c6b38529972581c41912e75e8bee511af99de9dd3` 一致，基线 `lane` 字段为 `total_time_s` 60.868489 秒、`throughput_tokens_per_s` 336.463089、`throughput_output_tokens_per_s` 67.292618。新入口必须复用这些既有脚本与公式，不得另写一套派生计算；既有脚本的默认调用方式、默认输出位置与现有测试不得改变；旧入口继续可用，新增参数只在显式传入时生效。不修改 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx`，也不把 `test-results/` 或大体积日志与数据提交进仓库；不改写 git 历史，不执行 commit、push 或 merge。FlagTree 默认不改动，只有在设计文档证明不修改就无法满足核心目标时才允许改动并说明理由。本文采用既有回归命令、聚合结果逐字段比对与文档校验和核对验收，并检查改动范围不包含 20261220 文档与 FlagTree 的未声明修改。

**R5 功耗指标选择与定义**

　　本功能点优先级为 P0。当前 `genesim` 没有功耗或能耗输出，而现有活动量足以作为输入：`efficiency_metrics.json` 的 `compute.total_useful_flops`、`memory.total_memory_bytes`、`communication` 的时长与排队时间，`memory_metrics.json` 的 `total_memory_bytes` 与 `total_memory_service_time_s`，`communication_metrics.json` 的 `total_bytes`、`links`、`ports`，`batch_metrics.json` 的 `zone_bytes`、`dma_bytes`、`weight_bytes`、`decode_tokens`，以及 `pim_traces/` 中可解析的逐算子指令轨迹。本需求要求先系统列出 AI 推理与 PIM 架构常见功耗与能耗候选，候选须覆盖计算、访存、数据搬运、动态功耗，即电路翻转消耗的功率，静态功耗，即漏电流产生的功率，与系统级能效六个维度，再从中保留不超过 5 个对外主指标；每个主指标必须有清晰定义、明确单位与统计对象，说明统计对象是每次推理、每 token，即模型处理或生成的词元，每层还是每算子，并给出计算公式、提取点与适用范围，彼此不得重复。表 2 给出本需求的默认候选主指标集合，共 5 个；动态功耗由平均功耗减静态功耗得到，并在明细中拆成计算、访存、通信三项，作为追溯材料不另列为对外主指标。指标定义与系数必须引用一手来源，包括标准、厂商手册、公开论文或官方技术报告，不得引用博客或二手摘要；表 2 中的来源均为可核查的一手文献，设计与实施阶段还须把具体页码、版本、取值与不确定度写入系数配置。本文采用字段数量、单位量纲、公式手算、来源可追溯与两两不重复检查验收。

表 2　默认候选对外功耗与能耗指标
| 主指标 | 公式与单位 | 统计对象 | 一手来源与适用前提 |
|---|---|---|---|
| 平均推理功耗 `P_avg` | `P_avg = E_total / T_window`，单位 W | 本次仿真推理窗口内被建模的全部组件，含 PIM 计算、片内访存、链路传输与主机编排，排除未建模的板级电源与散热 | 采用 MLPerf Inference 与 MLPerf Power 对系统平均功耗的定义并改为模拟组件边界，MLPerf Inference 是 MLCommons 维护的机器学习推理基准规范，MLPerf Power 是同一组织发布的功耗测量方法；Tschand 等，MLPerf Power，arXiv:2410.12032，2025 年修订版；模拟值不得称为整机墙测功耗 |
| 静态功耗 `P_static` | `P_static = Σ_i V_i × I_leak_i`，单位 W；DRAM 类组件按 `V × IPP/IDD/IDDQ` 组合计算 | 建模器件在给定频率、电压、工艺节点与温度下的漏电功耗，按执行窗口计入 | CMOS 静态功耗公式见 Rabaey 等，Digital Integrated Circuits，第 2 版，2003，CMOS 即互补金属氧化物半导体电路；DRAM 即动态随机访问存储器，其电流与电源状态定义见 JEDEC JESD79-5 DDR5 SDRAM 标准，JEDEC 即固态技术协会；电压、工艺与温度假设必须外置 |
| 每 token 能耗 `E_token` | `E_token = E_total / N_tokens`，单位 J/token；`N_tokens` 为输入与输出 token 数之和 | 本次仿真处理的全部 token；若改按输出 token 计须显式声明并单列 | Wilhelm、Wittkopp、Kao，Beyond Test-Time Compute Strategies: Advocating Energy-per-Token in LLM Inference，EuroMLSys 2025，DOI 10.1145/3721146.3721953 |
| 每请求能耗 `E_req` | `E_req = E_total / N_completed_requests`，单位 J/request；closed batch 即真多 batch，把多条等长请求合成一个执行单元，按单个请求计数 | 本次仿真完成的请求数，包含预填充与解码 | MLPerf Inference 的 Energy Per Stream 与 MLPerf Power 的 energy per inference 定义，Tschand 等，arXiv:2410.12032；仅适用于同一批次与同一统计边界内比较 |
| 有效能效比 `η` | `η = Ops_useful / E_total`，单位 FLOP/J；1 TOPS/W 等于 1e12 FLOP/J | 被建模系统在本次仿真中的有效运算量与总能量之比，按实际负载计 | Green500 以 GFlop/s/W 度量能效，见 top500.org/lists/green500/，Green500 即按能效排名的超级计算机榜单；TOPS/W 为加速器领域通用写法；必须使用经核对的 `Ops_useful`，不得直接使用未经核对的峰值算力字段 |

　　上述单位中，J/token 即每个词元消耗的焦耳数，TOPS/W 即每瓦每秒能完成的万亿次运算数，FLOP/J 即每焦耳完成的浮点运算数；有效能效比即每焦耳能量完成的有效运算量。

**R6 自底向上功耗模型与系数配置外置**

　　本功能点优先级为 P0。候选指标确定后，功耗数值不能由性能时延直接乘一个常数拍脑袋得到，而要按活动量自底向上计算。模型必须区分动态功耗与静态功耗：动态部分按活动量分为计算、片内访存、通信传输三类，分别从 `genesim` 的算符与轨迹活动量、`memory_metrics.json` 的字节量、`communication_metrics.json` 的链路字节与忙碌时间、`batch_metrics.json` 的 `zone_bytes` 与 `dma_bytes` 提取；静态部分按建模器件数量、时钟、电压、工艺节点与温度计算，并与动态部分相加得到平均功耗。计算既要覆盖 PIM 存内计算的 MAC，即乘加运算，与向量操作，也要覆盖权重、KV，即键值缓存，与激活三类数据搬运以及 Host，即主机端，与 PIM 之间的通信，不能只算计算或只算访存。测量或提取、计算、报告三层必须解耦：提取层负责把原始计数与轨迹变成标准化活动量，计算层只做带量纲的公式运算，报告层负责格式化的日志、JSON 与说明文本；任何能量系数、电压、工艺节点、温度、频率缩放规则都放在带版本号、单位、取值范围、来源引用与假设说明的配置文件中，不得以魔法数散落在代码里。对 `genesim` 中尚未提供的量，例如读写方向拆分或漏电电流，必须明确标注为缺失，能由现有 `pim_trace` 指令计数补充的就从轨迹提取并写清提取方式，不能凭经验补数字。具体提取点选择、按周期计价与按活动量计价的取舍、是否输出逐层或逐算子明细、敏感性扫描范围等可由下游原型实验比较确定，设计或实施文档必须列出候选方案、验证方法与推荐依据。本文采用手算可核对的合成用例、量纲与单位测试、系数来源字段检查以及动态与静态分项守恒检查验收，所有假设必须显式列出并输出敏感性结果。

**R7 功耗输出与逐数追溯**

　　本功能点优先级为 P0。模型落地后，`genesim/run_all.sh` 必须能输出新增的功耗与能耗数值；输出要求同时提供机器可读结果与人类可读日志或报告，日志至少打印 5 个对外主指标及其单位，结果文件保留每个主指标的计算公式、输入活动量字段与数值、使用的系数标识与来源引用、适用假设与不确定度。每个数值都要能定位到“原始计数或轨迹字段、计算公式、系数与出处”四要素，建议在结果目录中同时写出机器可读的功耗结果 JSON 与可读的功耗报告，并在证据索引中逐数登记；不得只写一个汇总数字而没有中间量。新增输出不得破坏既有 `summary.json` 字段的语义与测试预期，既有性能输出保持不变，功耗结果可以单独文件落盘并在摘要日志中打印。一键评测入口如执行到 `genesim` 仿真，应把结果目录中的功耗产物一并纳入输出文件夹与清单，但不得修改既有报告的性能数字。本文采用以下判据验收：默认配置执行 `genesim/run_all.sh` 后标准输出可见 5 个指标数值，结果目录内有对应的机器可读文件与可读报告，随机抽取一个数值可以按索引回溯到原始字段、公式、系数与文献来源，且已有性能字段与测试结果不变。

**R8 功耗验证、独立重算与不确定性**

　　本功能点优先级为 P1。功耗模型涉及外部系数与硬件假设，单靠代码自测不足以证明结果合理，因此必须提供超越开发者自述的客观证据。第一类证据是自动化单元测试，覆盖公式手算用例、边界条件、单位换算与错误输入，包括缺失字段、负值、非有限数、单位不一致与系数版本缺失等情形，手算期望值要写入测试。第二类证据是独立重算路径，从原始日志或 `pim_traces/` 的指令统计与 `communication_metrics.json`、`memory_metrics.json`、`batch_metrics.json` 的原始计数出发，用另一段校验脚本重算关键功耗与能耗指标，并与正式输出逐项比较；误差超出声明容差时必须解释来源。第三类证据是与公开 PIM 或加速器芯片数据、公开文献区间做数量级对照，引用一手来源并说明模型条件不对齐之处，只作量级合理性检查而不是假装同条件实测。第四类证据是关键假设的敏感性分析，至少覆盖频率、电压、工艺节点、温度、静态与动态比例以及主要能量系数，报告变化范围与模型局限。第五类证据是在干净环境或新建输出目录中完整复跑一键评测，核对清单、校验和、产物完整性与核心指标复现性。本文采用新增测试纳入 `genesim/run.sh --test` 与 `flagos-pim-compiler` 测试、独立重算脚本比对、公开数据对照记录与敏感性报告验收，禁止以导入检查、语法编译或伪造数值代替真实测试。

### 2.2 核心流程

　　第一条流程面向性能评测。执行者先从 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 解析出章节、表格、附录命令与证据索引，得到脚本与字段的核对矩阵；随后执行一键入口并显式传入输出文件夹。入口先做环境与输入预检，记录命令、配置、仓库提交、工具链与环境变量，接着按依赖顺序完成静态输入准备或复用校验、容量核算、泳道调度与扫描、聚合与互证，最后生成清单与校验和。每一步的标准输出与标准错误都落盘到输出文件夹，任何一步返回非零退出码都终止后续步骤并把失败阶段写入清单，已有日志保留。完成后，调用方只需在指定文件夹内即可看到全部日志、原始数据、中间产物、最终数据与报告生成所需文件，换一个空目录用同一配置重跑，核心指标与既有聚合结果一致。

　　第二条流程面向功耗输出。`genesim` 在完成现有仿真并写出 `summary.json`、`stage_metrics.json`、`memory_metrics.json`、`communication_metrics.json`、`batch_metrics.json` 与 `efficiency_metrics.json` 之后，提取层从这些结果和 `pim_traces/` 读取活动量并做字段完整性校验；计算层读取带版本和来源的能量系数配置，分别计算动态功耗分项与静态功耗，再聚合成 5 个主指标；报告层把数值、公式、系数引用与假设写入机器可读结果和可读日志。`genesim/run_all.sh` 走完模型 IR 生成、请求轨迹、FlagTree 成本精化与仿真后直接打印并落盘这些指标，不需要调用方再手工运行额外脚本。功耗结果随结果目录一起被一键评测入口收集到指定输出文件夹，但既不参与改写原有性能指标，也不写入 20261220 报告的数字字段。

### 2.3 边界定义

　　本需求包含的范围是：针对 20261220 报告的 Llama 2 7B 评测链路提供仓库内一键入口与统一输出文件夹，完成报告章节表格到脚本、命令、输入、输出、字段的核对矩阵；在 `genesim` 中新增不超过 5 个对外功耗与能耗主指标，并为这些指标建立基于现有活动量、外部系数与公开来源的自底向上模型、配置、输出与验证。范围之外的内容包括：不修改 20261220 报告 docx 本身，不重新生成或改写既有报告数字；不改变既有性能指标公式、默认输出位置与既有测试行为；不把功耗指标扩展到 5 个主指标之外，不把内部明细当作对外主指标列报；不实现通用的功耗建模框架、通用插件系统或与本需求无关的 Qwen3 等其他模型适配；不建立热学、面积、成本或板级电源完整模型，只做当前需求必需的组件级估算；不修改 FlagTree，除非设计明确证明必要并说明理由；不提交大体积日志或评测数据，`test-results/` 保持不入库；不执行 commit、push、merge 或历史改写；不编造实验数据、系数取值或文献来源。对于无法从现有活动量推导且没有可靠一手来源的指标，宁可缩小到可支撑的指标并在待确认事项说明，也不输出没有依据的数值。

## 三、技术约束与依赖

1. **代码改动影响范围**  
　　在 `flagos-pim-compiler` 方面，主要改动落在新增的一键入口脚本与其测试，以及为输出目录重定向所做的参数透传。需要重点核对的现有文件包括：`scripts/bench_model.sh` 的 `bench_root()` 在第 19 行固定结果根目录；`scripts/run_phase_bench.sh` 在第 25 行取 `PHASE_ROOT`，第 28 至 35 行的 `lane_dir()` 用配置 `output.dir` 的末段拼根目录，第 601 与 680 行只在并行分支写日志；`scripts/tune_pipeline.py` 第 70 行已有 `--output-dir`，第 104、133、155 行分别写 `responses.jsonl`、`best.json`、`summary.md`；`scripts/tune_sweep.py` 第 36 行有 `--output-dir`；`scripts/harvest_phase_results.py` 第 29 行默认根目录与第 586 行 `--root`；`scripts/aggregate_ceva_bench.py` 第 524 至 525 行 `--root` 与 `--out`；`scripts/run_full_pipeline.py` 第 3337 行 `--log-dir` 与第 3433、3507 行的默认日志目录；三个输出脚本的 `--out` 参数。`examples/tune/` 下 90 份 `phase_*.yaml` 的 `output.dir` 不应被批量改写，否则会改变旧入口的默认行为；新增入口应通过既有参数覆盖或等价重定向实现，并补充 `tests/test_run_phase_bench.py`、`tests/test_aggregate_ceva_bench.py`、`tests/test_harvest_phase_results.py` 等对应测试。  
　　在 `genesim` 方面，主要改动落在新增功耗提取与计算模块、配置加载与校验、`src/main.py` 的结果落盘与摘要打印、以及 `run_all.sh` 的输出。需要核对的现有文件包括：`src/main.py` 第 180 行 `save_all_results()`、第 441 行写 `summary.json`、第 465 至 470 行写各 JSON 结果、第 1031 行读取 `output.results_dir` 并调用落盘；`src/scheduler/gene_sim_scheduler.py` 的 `efficiency_metrics` 组装在第 14710 行，`processed_tokens` 在第 14852 行，`zone_bytes` 与 `dma_bytes` 在第 14994 至 15000 行，`total_time_s` 与 token 字段在第 15195 至 15212 行，`communication_metrics` 与 `memory_metrics` 在第 15423 与 15457 行；`src/vpu/vpu.py:560-574` 的 `peak_flops_per_s()`；`src/config_loader.py:222-287` 的场景配置输出目录覆盖；`run_all.sh` 第 136、214、253 行三步流程；`conf/ceva_*.yaml` 与 `tests/sim/`、`tests/predictor/`。  
　　在 `flagOS-installers/FlagTree` 方面，本需求默认不改动，仅作为算子编译依赖被调用；若设计阶段发现必须修改，需在设计文档写明不修改就无法满足核心目标的证据与影响范围。`docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx`、`test-results/` 与既有报告证据只读或只作为输入，不在本次改动范围内。

2. **潜在技术风险与应对建议**  
　　第一项风险是既有脚本的硬编码输出路径与 90 份泳道配置可能导致重定向不完整，或为支持新入口而改变旧入口默认行为。应对方式是优先复用 `--output-dir`、`--root`、`--out`、`--log-dir` 与场景配置的 `results_dir`、`pim_traces_dir`，必要时只在新增入口中传参或生成临时生效配置，并为默认路径行为补回归断言。第二项风险是外部步骤的输出散落，例如厂商工作区把运行结果写到其 `runs/`，`genesim` 默认把结果写到 `results/`、轨迹写到 `pim_traces/` 与 `traces/`，串行调度只打印标准输出。应对方式是一键入口统一捕获标准输出与标准错误，显式把可配置的输出目录指向目标文件夹，对无法重定向的外部产物在运行前声明并在结束后复制或登记其路径与校验和，清单中不得出现未登记的目录外产物。第三项风险是干净环境缺少冻结输入、厂商许可证或 `.venv`，导致自动流程不可运行。应对方式是预检并快速失败，支持显式复用已校验的静态输入，禁止静默回退或生成假数据。第四项风险是功耗模型缺乏电压、工艺节点、温度、漏电与能量系数，且现有 `efficiency_metrics.compute.total_peak_flops_per_s` 用 `PIMVPU.peak_flops_per_s()` 的 MAC 周期成本与 `multipliers` 折算，按当前配置得到每秒约 5.03e16 次运算，即约 50,331 TFLOPS 每 VPU，VPU 即 `genesim` 中的单个虚拟处理单元，而与 `contracts/profiles/ceva_64core_4e.json` 中每 SMPU，即模拟器里的单颗计算单元，49.152 TOPS 的声明相差约 1024 倍，其中 TOPS 即每秒万亿次运算，不能直接把该字段当作硬件算力峰值。应对方式是把硬件常量与能量系数全部放进带来源的版本化配置，能效比使用经过校验的有效运算量，并在设计阶段明确峰值算力的计算方式与敏感性。第五项风险是结果不可复现，例如 `attempt-<随机串>` 目录、时间戳、绝对路径与随机种子不同。应对方式是清单声明不可复现字段，核心指标比较忽略路径与时间，保留随机种子与环境摘要，必要时在输出中做路径归一化。

## 四、非功能需求

　　可复现性要求同一配置、同一输入下重复运行得到一致的性能与功耗核心指标，随机种子与不可复现字段在清单中显式登记。可审计性要求每个评测数字与功耗数字都能追溯到落盘文件、字段、公式、系数与来源，清单和校验和可复算，证据索引与报告表格字段一一对应。兼容性要求既有脚本的默认行为、默认输出位置、既有测试与 20261220 报告数字不被破坏，新增参数不改变旧调用的语义。健壮性要求缺少输入、外部命令失败、磁盘写入失败或中断时保留日志、返回非零退出码并避免半成品被误认作成功。可维护性要求遵守仓库现有代码量约束，先搜索再写、最小实现、不预造通用框架、单文件优先、删优于加，不复制已有逻辑；新增逻辑与现有模块边界一致，注释简洁通俗。性能与资源方面，迭代阶段只运行快速回归与定向新增测试，不反复运行耗时很长的全量 7B 测试、完整一键评测与完整 `run_all.sh`；大体积产物只写入用户指定输出目录且不入库。

## 五、验收标准

1. **回归判据**  
　　回归以项目实际维护的分层验证命令为准，每个 `flagos-pim-compiler` 的 shell 先激活环境并补 `PATH`，即先执行 `source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"`，再执行 `export PATH="$HOME/.local/bin:$PATH"`。迭代阶段只跑快速回归与新增特性测试；收尾阶段再跑 7B 全量测试和端到端全流程。需要特别说明的是，原始需求写的“快速回归，约 16 秒，232 个用例”与当前代码实测不符：在当前 `main@28c275c` 上，`python -m pytest tests/ --collect-only -q -k "not llama2_7b"` 从 3343 个用例中选中 3280 个，`-k "llama2_7b"` 选中 49 个，另有 14 个由默认 `pytest.ini` 标记排除；同仓历史需求文档 `docs/request-qwen3-32b-20261208.md` 也记录过不同版本的实测数字。因此回归判据以命令实际收集与运行结果为准，不把 232 或 16 秒当作必须复现的硬数字，但仍必须保持命令原文可执行且新增失败为零。新增特性必须有独立的定向测试，新增功耗参数测试必须纳入 `genesim/run.sh --test` 的测试集，不得只跑旧测试。

2. **快速端到端验收**  
　　在一个新建的空测试目录中执行一键自动化评测入口，并显式传入输出文件夹，例如按 R1 约定的入口命令加上 `--output-dir <空目录>`；入口必须真实执行报告链路中可用的阶段而非伪造数据。执行结束后，输出文件夹内应完整包含日志、原始数据、中间产物、最终评测数据与报告生成所需文件，`manifest.json` 中的文件列表与 SHA-256 校验和逐项核对通过，输出目录外仓库内不得产生未声明的非忽略文件。换另一个空目录用同一配置再执行一次，核心性能指标与既有聚合字段逐项一致；对不可复现字段按清单声明的规则比较。再用缺失必要输入或失败注入测试，确认入口返回非零退出码、保留失败日志并在清单中记录失败阶段。

3. **逐项验收条件**  
　　R1 要求核对矩阵覆盖 20261220 报告全部 27 张表与附录 B 的全部命令，一键入口能驱动报告链路并产出全部登记文件；R2 要求输出目录完整、目录结构稳定、`manifest.json` 覆盖全部文件并含命令、配置、仓库状态、工具链、环境摘要、时间、种子、退出码与校验和；R3 要求预检、失败保留、覆盖控制、原子写入与两次复跑一致；R4 要求既有脚本默认行为不变、聚合字段与 20261220 报告数字一致、20261220 docx 校验和不变、FlagTree 无未声明改动；R5 要求对外功耗主指标不超过 5 个、覆盖动态与静态建模、每个指标有定义、单位、统计对象、公式、提取点、来源与适用范围；R6 要求提取、计算、报告三层解耦，系数与假设外置且带版本和出处，动态与静态分项守恒，手算用例通过；R7 要求 `genesim/run_all.sh` 默认输出可见 5 个指标数值，并提供机器可读结果与可读报告，每个数值可追溯四要素；R8 要求新增单元测试、独立重算路径、公开数据量级对照、敏感性分析与干净目录复跑证据齐备。

4. **性能判据**  
　　一键评测不改变既有性能统计定义：在同一套冻结输入与配置下，输出 `aggregate.json` 的核心 `lane` 字段必须与既有结果一致，基线已知值为 `total_time_s` 60.868489 秒、`throughput_tokens_per_s` 336.463089、`throughput_output_tokens_per_s` 67.292618、`communication_time_s` 78.540672、`memory_service_time_s` 21.082871、`pipeline_utilization` 0.0557948，通信免费档总时延为 1.257 秒量级；若因环境或输入差异出现偏差，必须保留差异证据并说明原因，不得用新公式悄悄覆盖旧结果。功耗方面，5 个主指标的量纲必须自洽，手算合成用例与实现逐位或按声明容差一致，独立重算路径与正式输出的误差不得超过设计文档声明的容差，与公开 PIM 或加速器数据的数量级对照必须给出引用来源、条件差异与偏差原因，敏感性分析至少覆盖频率、电压、工艺节点、温度与主要能量系数。

5. **不回归判据**  
　　以下情形视为验收不通过：任何既有测试新增失败；默认命令的输出位置、字段语义或 20261220 报告既有数字被改变；`docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 被修改；未声明修改 `flagOS-installers/FlagTree`；`test-results/` 或大体积日志、数据进入版本库；输出目录外散落一键评测产生的未声明文件；一键入口失败却返回零退出码或留下可被误读为成功的半成品清单；功耗主指标超过 5 个、来源缺失或无法核查、单位或统计对象不明、用导入检查或伪造数值代替真实测试、只跑旧测试而没有新增功耗测试。只跑快速回归而未在收尾阶段执行 7B 全量与端到端命令的交付同样不视为完成。

6. **验证命令清单**  
　　以下命令按仓库归类，迭代阶段只执行标注为迭代的命令以及新增特性定向测试，标注为收尾的命令只在全部实现完成后执行，禁止在迭代中反复运行长时间全量命令。

　　`flagos-pim-compiler` 的每个 shell 先执行环境激活与 `PATH` 设置，以下所有该仓命令块均默认在各自 shell 内先执行这段激活命令：

```bash
cd /data/fjg/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
export PATH="$HOME/.local/bin:$PATH"
```

　　迭代期快速回归，约 16 秒、232 个用例的原始描述已与当前实测不符，当前命令实际收集 3280 个用例，耗时以实际为准；本命令适合频繁执行：

```bash
python -m pytest tests/ -q -k "not llama2_7b"
```

　　新增特性定向测试，迭代阶段每次改动后执行，测试文件名按设计新增，至少覆盖一键入口、输出目录重定向、聚合字段一致性与功耗参数：

```bash
python -m pytest tests/<新增定向测试文件> -q
```

　　收尾全量 7B 测试，只在所有实现完成后执行：

```bash
python -m pytest tests/ -q -k "llama2_7b"
```

　　收尾端到端全流程，耗时较长，只在全部实现完成后执行：

```bash
python scripts/run_full_pipeline.py --num-stages 4
```

　　一键自动化性能评测脚本，在新建的测试目录作为输出目录的场景中执行并显式指定该输出文件夹，核对日志、评测数据与产物全部落在该文件夹内，重复执行与既有聚合统计定义一致；完整报告矩阵运行耗时较长，只在收尾或需要完整复现时执行，迭代阶段使用 R3 的轻量入口模式；入口脚本按 R1 约定为 `scripts/run_ceva_perf_eval.sh`，参数名固定为 `--output-dir`：

```bash
cd /data/fjg/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
export PATH="$HOME/.local/bin:$PATH"
bash scripts/run_ceva_perf_eval.sh --output-dir <测试输出文件夹>
```

　　`genesim` 的全量单元测试，新增功耗参数测试必须纳入其中；迭代阶段可只跑新增功耗定向测试，收尾阶段执行全量：

```bash
cd /data/fjg/flagOS/genesim
./run.sh --test
```

　　`genesim` 一键全流程，输出中必须能读到新增功耗参数数值，收尾阶段执行；本文实测到该脚本由模型 IR 与 trace、FlagTree 两级精化、仿真三组步骤组成，第 254 行调用 `./run.sh --config`：

```bash
cd /data/fjg/flagOS/genesim
./run_all.sh
```

## 六、调研补充信息

　　围绕“业界公认的功耗与能耗指标”查证了一手来源，并据此给出适用前提与限制。MLPerf Inference 与 MLPerf Power 是 MLCommons 维护的推理与功耗基准规范，MLCommons 即制定 MLPerf 基准的行业组织，它们把性能运行窗口内的平均系统功耗记为 System Power，即系统平均功耗，把单流或多流场景的每次推理能耗记为 Energy Per Stream，即每次推理能耗，测量边界是整机墙插交流功率；模拟器只能覆盖被建模组件，因此本需求借用其指标定义但必须改名为模拟组件平均功耗，并在报告中声明边界。MLPerf Power 的方法与 60 个系统 1,841 条测量见 Tschand 等发表于 arXiv:2410.12032v2 的论文，MLCommons 的功率测量文档 docs.mlcommons.org/inference/power/ 说明了 SPEC PTDaemon 的测量装置与量程要求，SPEC PTDaemon 即 SPEC 组织维护的功率测量仪控制程序，适用前提是实际硬件测量，不能把模拟结果当作墙测值。LLM 推理领域已有 Energy-per-Token 的定义与公式，见 Wilhelm、Wittkopp、Kao 在 EuroMLSys 2025 会议发表的论文，DOI 为 10.1145/3721146.3721953，其公式把输入与输出 token 都计入分母，与实际测量边界有关，因此本需求要求把分母统计对象写成可配置字段并明确声明。Green500 以 GFlop/s 每瓦排名，见 top500.org/lists/green500/，本需求借用其“有效工作量除以能量”的能效思想，并注明 Green500 的测量对象是 HPL 基准与实际整机功率，其中 HPL 基准即高性能计算常用的线性代数基准，和本需求的模拟负载不可直接比较。CMOS 动态功耗与静态功耗的公式采用 Rabaey、Chandrakasan、Nikolic 的 Digital Integrated Circuits 第 2 版，Prentice Hall，2003，动态功耗与翻转活动、电容、电压平方和频率相关，静态功耗为电压乘漏电流；能量系数可参考 Horowitz 在 ISSCC 2014 会议发表的论文，DOI 为 10.1109/ISSCC.2014.6757323，其 45 nm 0.9 V 表中的算子与存储访问能量只能作为写明工艺与电压假设的文献系数，不能当作当前 CEVA 工艺的实测值。DRAM 侧可参考 JEDEC，即固态技术协会，发布的 JESD79-5 DDR5 SDRAM 标准，公开修订版为 JESD79-5D_v1.41，2025 年 11 月，以 JEDEC 官方标准文本为准，其中 IDD、IPP 与 IDDQ 的定义和电源状态可作为电流法功耗计算依据，具体器件数值应结合厂商数据手册，不能脱离具体型号；PIM 侧可参考 Gómez-Luna 等的 Benchmarking a New Paradigm: An Experimental Analysis of a Real Processing-in-Memory Architecture，IEEE Access 2022，DOI 10.1109/ACCESS.2022.3174101，UPMEM 即一种商用存算一体内存芯片，但 UPMEM 与 CEVA 的架构、频率、位宽与负载不同，只能用于物理合理性检查。以上来源为候选依据，最终系数必须由设计阶段核对原文页码或数据手册条目后写入配置，禁止转引博客或二手摘要。

## 七、本轮实测对既有结论的修正

1. 原结论称“快速回归，约 16 秒，232 个用例”。实测在当前 `flagos-pim-compiler` 基线 `main@28c275c` 上执行 `python -m pytest tests/ --collect-only -q -k "not llama2_7b"`，结果为 3343 个用例中选中 3280 个、排除 63 个；另执行 `-k "llama2_7b"` 选中 49 个，默认 `pytest.ini` 还排除 14 个 `slow` 与 `qwen3_32b` 标记用例。当前命令的耗时未在需求阶段运行，仅收集阶段实测约 4.4 秒；同仓 `docs/request-qwen3-32b-20261208.md` 记录过 2741 个选中、2732 通过、9 跳过、185.78 秒的实测。原数字不再代表当前基线，验收以实际命令收集与运行结果为准。  
2. 原描述称“下面 5 步都改为了 `./run_all.sh`”。实测 `genesim/run_all.sh` 头部注释与脚本把流程分为三组步骤，分别是第 136 行的模型 IR 与 trace 生成、第 214 行的 FlagTree ttir 与 pimir 两级成本精化、第 254 行调用 `./run.sh --config` 的仿真步骤；脚本中未出现“5 步”字样。三组步骤覆盖了先前的多步流程，本需求按 `./run_all.sh` 是唯一一键入口继续，同时把原先五步的准确含义列为待确认事项。  
3. 原断言称“当前 genesim 没有功耗参数”。实测成立：在 `genesim` 的 `src/`、`scripts/`、`conf/`、`tests/`、`run.sh` 与 `run_all.sh` 搜索 `power`、`energy`、`功耗`、`能耗`、`joule`、`watt`，未发现功耗模型、输出字段或测试，除 `src/pim/interleaving_mapper.py:235` 一处 power-of-two 注释外，只有外部依赖 `src/external/DRAMsim3/configs/` 的功耗配置段与 `src/external/DRAMsim3/README.md` 的说明；这些配置没有被接入 `genesim` 的结果输出。`docs/request-ir-cost-20261012.md:83` 也记录过三仓无能耗数据。该断言成立，但需注明 `DRAMsim3` 外部配置文件存在功耗参数，只是未接入。  
4. 现有 `genesim` 的 `efficiency_metrics.compute.total_peak_flops_per_s` 不能直接当作硬件 TOPS 峰值使用。实测 `src/vpu/vpu.py:560-574` 的 `peak_flops_per_s()` 用 `pim.pim_trace_cycle_costs.MAC` 的倒数与 `multipliers` 计算，当前 `conf/ceva_64core_4e.yaml` 的 `clock_period_ns: 1.3333333333`、`multipliers: 8192` 与 MAC 单价 `0.000244140625` 得到每 VPU 每秒约 5.03e16 次运算，即约 50,331 TFLOPS，而 `contracts/profiles/ceva_64core_4e.json` 的 `ceva.int8_macs_per_engine: 8192`、`ceva.engines_per_core: 4` 与 750 MHz 折算为每 SMPU 49.152 TOPS，两者相差约 1024 倍。功耗模型在计算能效比或 MFU，即模型算力利用率，实际有效算力占峰值的比例，之前必须先统一峰值算力定义；本需求不要求修改既有性能字段，但要求新功耗计算不得未加核对地引用该字段。  
5. 20261220 报告的既有性能数字与现有产物核对成立：`test-results/ceva-phase-bench/aggregate.json` 的 SHA-256 实测为 `26af3fdbf4b5ae8d17f0776c6b38529972581c41912e75e8bee511af99de9dd3`，与报告附录 C 登记值一致；基线 `lane` 字段实测为 `total_time_s` 60.86848944202832、`throughput_tokens_per_s` 336.46308932153363、`throughput_output_tokens_per_s` 67.29261786430672、`communication_time_s` 78.54067230071438、`memory_service_time_s` 21.08287127047161、`pipeline_utilization` 0.05579482842894077，与报告正文一致。  

## 八、待确认事项

1. 默认输出目录位置、命名、保留策略与覆盖策略属于产品偏好。可选方案是要求每次显式传入 `--output-dir` 且非空目录默认拒绝覆盖，或者提供默认目录并允许追加时间戳；本需求按前者继续，即不指定输出目录时直接报错，不把结果写进仓库默认位置。影响是调用方必须显式给出目录，但可避免污染仓库与误覆盖。  
2. 对外 5 个功耗与能耗主指标的具体选择与统计对象需要拍板。本需求默认采用表 2 的 5 个指标，并把每 token 能耗的分母设为输入与输出 token 数之和；可选方案是改为只按输出 token 计，或把每请求能耗替换为动态功耗主指标。影响是同一份仿真会得到不同数值定义，必须在配置和输出中固定一种并全链一致。  
3. 目标工艺节点、电压、温度、漏电流与 PIM 存内计算能量系数没有原始给定值。可选方案是以公开文献的 45 nm 0.9 V 等假设值作为默认并做敏感性分析，还是要求由用户提供厂商工艺与电压参数后再启用绝对功耗数值。影响是绝对功耗的量级与可信度；本需求按“系数必须来自一手来源、假设显式外置、未确认项标注为假设并做敏感性分析”的保守解释继续，不编造厂商数据。  
4. 一键入口的默认执行范围需要拍板。20261220 报告链路包含厂商工作区编译与设备仿真步骤，需要许可证和大量时间，而干净环境未必具备这些条件。可选方案是默认跑完整链路、默认只跑可复用静态输入的评测阶段、或要求显式传入范围参数；本需求按“默认执行报告评测阶段并允许显式声明复用已校验静态输入，缺少依赖时快速失败”的保守解释继续。影响是单次运行时间与可运行环境。  
5. 原先“下面 5 步”所指的是哪五步需要确认，实测 `genesim/run_all.sh` 只有三组步骤；本需求以 `./run_all.sh` 为唯一一键入口，不重复实现已被它覆盖的步骤。  
6. `genesim` 外部依赖 DRAMsim3 自带功耗统计，但尚未接入 `summary.json`。是否需要在本次需求中启用并纳入功耗模型，或只使用其既有时间与访存活动量、继续由新增模型计算，需要拍板；本需求默认不启用 DRAMsim3 功耗输出，避免引入未验证的新耦合。  
7. 配置文件与部分厂商输入存在绝对路径，例如 `genesim/conf/ceva_64core_4e.yaml` 的 `vendor_device_factors.device_counters.path` 与厂商工作区分析器路径。是否允许在一键入口中通过环境变量覆盖并在清单中登记原始路径，还是要求把这些路径改为相对路径或打包进输出目录，需要拍板；本需求暂按不新增硬编码路径、通过参数或环境变量覆盖并登记来源与校验和的方式继续。  
8. 功耗主指标之外的内部明细是否允许在结果 JSON 中输出并计入文档篇幅。本需求按“对外主指标不超过 5 个，内部明细不列为对外主指标”的保守解释继续；若用户要求严格到内部字段也计入 5 个，需要重新收窄明细范围。  
9. 功耗结果是否需要进入既有 `aggregate_ceva_bench.py` 的聚合输出或报告数字。本需求默认只在 `genesim` 结果目录与一键输出目录中提供功耗产物，不修改既有聚合字段和 20261220 报告数字；若需要合并进报告，需要另行确认统计定义与展示位置。  

## 九、附原始需求描述

原始需求描述：  

背景：  
已初步完成存算一体编译框架，走通图编译->算子编译->genesim llama2 7b的推理流程。  

目标：  
1.将docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx中相关自动化评测脚本的输出，能够log日志以及评测数据或者产物可统一输出到特定文件夹中，一键自动化评测以及输出；  
2.在genesim模拟器上可输出AI推理仿真所需要的功耗参数，不超过5个，功耗指标是业界公认的，同时评测方法，提取方法，计算方法科学合理。  

1.相关代码仓库：  
/data/fjg/flagOS/flagos-pim-compiler  图编译器  
/data/fjg/flagOS/genesim  模拟器  
/data/fjg/flagOS/flagOS-installers/FlagTree  算子编译器  

2.思路  
1.当前genesim没有功耗参数，需要先确定AI推理PIM架构所需要的主流哪些功耗参数，然后再结合genesim模拟器查看应该怎么得到这些功耗参数，最后提取数据以及公式，再输出中能够体现功耗相关参数数值；  
2.实现CEVA的模拟器性能瓶颈分析报告-20261220，那应该有个自动化评测脚本，并且能够指定log以及相关性能数据输出位置，关键在于自动化，以及输出指定文件夹。  

验证：  
1.genesim输出：./run_all.sh，可输出新增的功耗参数；  
2.输出一键自动化性能评测脚本，可指定特定输出文件夹位置，所有相关log以及性能评测数据都在这个文件夹中；  
3.基本的功能验证要通过，例如：  
```
# 快速回归，约 16 秒，232 个用例  
python -m pytest tests/ -q -k "not llama2_7b"  

# 7B 全量，另开一轮  
python -m pytest tests/ -q -k "llama2_7b"  
python scripts/run_full_pipeline.py --num-stages 4  

genesim：  
 ./run.sh --test  

下面5步都改为了：  
./run_all.sh  
```

通常迭代只需要保证基础的功能测试：python -m pytest tests/ -q -k "not llama2_7b"以及新增特性测试。所有都完成后再进行其他迭代测试。  

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |
|---|---|---|
| 存算一体 PIM | 把计算放到存储阵列内部完成的技术 | 一 |
| 图编译器 | 把模型计算图拆成可执行计划并安排代价统计的程序 | 一 |
| 算子编译器 | 把单个算子编译成底层可执行形式的程序 | 一 |
| 模拟器 | 按配置估算推理时延与资源占用的程序 | 一 |
| 泳道 | 一条独立配置的评测运行 | 一 |
| phase 域 | 消费厂商按模型阶段给出的周期与访存数据的成本计算路径 | 一 |
| DIMM | 内存条模块 | 一 |
| roofline | 按访存带宽与算力上限估算性能的方法 | 一 |
| DRAM | 动态随机访问存储器 | 二 |
| DRAMsim3 | 一个外部内存仿真组件 | 一 |
| sidecar | 随主产物一起保存的辅助数据文件 | 二 |
| manifest | 记录命令、输入、校验和与退出状态的清单文件 | 二 |
| GML | 厂商使用的图描述文件格式 | 二 |
| 聚合 | 把各泳道结果按统一公式汇总成一份机器可读数据 | 二 |
| SMPU | 模拟器里的单颗计算单元 | 三 |
| VPU | 模拟器中的单个虚拟处理单元 | 三 |
| TOPS | 每秒万亿次运算 | 三 |
| token | 模型处理或生成的词元 | 二 |
| KV | 键值缓存，即模型推理时缓存的键和值张量 | 二 |
| MAC | 乘加运算 | 二 |
| Host | 主机端，负责编排与中转的处理器 | 二 |
| TTFT TPOT | 首 token 时延与逐 token 平均时延 | 二 |
| 真多 batch closed batch | 把多条等长请求合成一个执行单元一起执行的方式 | 二 |
| 动态功耗 | 电路翻转消耗的功率 | 二 |
| 静态功耗 | 漏电流产生的功率 | 二 |
| 能效比 | 每焦耳能量完成的有效运算数 | 二 |
| TOPS/W | 每瓦每秒能完成多少万亿次运算 | 二 |
| J/token | 每个词元消耗的焦耳数 | 二 |
| FLOP/J | 每焦耳完成的浮点运算数 | 二 |
| MLPerf | MLCommons 维护的推理与功耗基准规范 | 二 |
| MLCommons | 制定 MLPerf 基准的行业组织 | 二 |
| Green500 | 按能效排名的超级计算机榜单 | 二 |
| CMOS | 互补金属氧化物半导体电路 | 二 |
| JEDEC | 固态技术协会 | 二 |
| UPMEM | 一种商用存算一体内存芯片 | 六 |
| HPL | 高性能计算常用的线性代数基准 | 六 |
| SPEC PTDaemon | SPEC 组织维护的功率测量仪控制程序 | 六 |
| MFU | 模型算力利用率，实际有效算力占峰值的比例 | 七 |

# 技术设计文档：CEVA性能评测一键化与genesim推理功耗参数
> 文档编号：design-ceva-perf-power-eval-20261228  
> 创建日期：2026-12-28  
> 关联需求文档：docs/request-ceva-perf-power-eval-20261228.md  
> 关联项目：flagos-pim-compiler、genesim、FlagTree  

**速览**
　　这次把两件事一起做成可复用的工程能力。第一，把 20261220 报告里分散在多个脚本里的性能评测过程收拢成一个命令，调用时指定一个文件夹，日志、容量表、每条评测泳道的产物、汇总数据和报告所需材料都放进该文件夹，并附一份带校验和的清单，换空目录重跑结果一致。第二，让推理模拟程序在仿真结束后按真实活动量和公开能量系数算出五个功耗或能耗数字，写进结果目录并打印到日志，每个数字都能追到计数、公式、系数和文献，且不改变原有性能数字和测试行为。

## 一、设计概述
### 1.1 需求背景回顾
　　项目已打通图编译、算子编译到 genesim 仿真的链路，20261220 报告 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 记录了 Llama 2 7B 在 CEVA 模拟器上的性能瓶颈分析。报告评测链路由 `scripts/run_phase_bench.sh` 调度泳道，`scripts/tune_pipeline.py` 与 `scripts/tune_sweep.py` 执行单条泳道，`scripts/harvest_phase_results.py` 与 `scripts/aggregate_ceva_bench.py` 汇总，容量、DIMM 估算与 roofline 分别由 `scripts/phase_capacity_table.py`、`scripts/dimm_roofline_sweep.py`、`scripts/tokens_target_roofline.py` 生成。现状是这些输出默认散落在仓库的 `test-results/ceva-phase-bench`、`genesim/results`、`genesim/pim_traces` 和厂商工作区，缺少仓库内的一键入口；同时 genesim 的 `src`、`conf` 与 `scripts` 没有功耗或能耗计算与输出，只有外部依赖 `src/external/DRAMsim3/configs/` 中存在未接入的功耗配置段。
### 1.2 设计目标
　　在 `flagos-pim-compiler` 提供 `scripts/run_ceva_perf_eval.sh`，以 `--output-dir` 指定唯一输出文件夹，按 20261220 报告的脚本链路真实执行评测并把全部日志、数据与产物收进该文件夹，附带可校验的 `manifest.json`，同时保持既有脚本默认调用方式、默认输出位置和报告数字不变。在 `genesim` 新增以活动量和公开能量系数为基础的自底向上功耗模型，对外输出 5 个业界公认的功耗与能效主指标，随 `./run_all.sh` 自动落盘并打印，每个数值可追溯原始计数、公式、系数与来源。

#### 核心目标
　　核心目标来自需求文档第 22 至 23 行原文，逐条覆盖如下，后续功能点只做细化，不扩大也不缩小范围。  
1. 将 20261220 报告相关自动化评测脚本的输出日志、评测数据与产物统一输出到指定文件夹，实现一键自动化评测与输出。覆盖方式为 4.1、4.2 与 4.5 节：`scripts/run_ceva_perf_eval.sh --output-dir` 读取由 docx 核对的矩阵并驱动既有脚本，环境变量与新增参数把泳道和汇总输出重定向到指定目录，`manifest.json` 记录全部文件、命令、退出码与校验和。  
2. 在 genesim 上输出 AI 推理仿真所需功耗参数，不超过 5 个，指标业界公认，评测、提取与计算方法科学合理。覆盖方式为 4.3、4.4、4.5 与 4.6 节：固定 5 个主指标，给出定义、单位、统计对象、公式、提取点、系数配置与一手来源，并提供独立重算、手算用例、敏感性分析与公开数据量级对照。  

### 1.3 设计范围
- 包含范围：`flagos-pim-compiler` 的 CEVA Llama 2 7B 一键评测入口、输出重定向、清单与核对矩阵；`genesim` 的功耗活动量提取、功耗计算、系数配置、结果输出、摘要打印与验证脚本。  
- 不包含范围：不修改 20261220 报告 docx 和既有报告数字；不改变既有性能公式、默认输出位置和既有测试行为；不把功耗主指标扩展到 5 个之外；不实现通用功耗框架或 Qwen3 等模型适配；不改 FlagTree；不提交 `test-results/` 或大体积产物；不执行 commit、push、merge 或历史改写。  

## 二、现状基线
　　为解决“评测输出分散、无法一键复现”以及“仿真器没有功耗输出”两个问题，先核实两个仓库已有能力和空缺。`flagos-pim-compiler` 已有报告链路的全部执行脚本和单点参数，但结果根目录写死、泳道配置写死输出位置、串行调度只把日志打到标准输出，且仓外报告任务目录 `tmp/ceva-perf-ana-llama2-7b-phasebench-20261220/` 在本仓不存在，仓库内没有总入口。`genesim` 已有算符 FLOP 统计、访存与通信字节、批次分项、逐算子 `.pim_trace` 与硬件参数，但没有功耗模型、没有电压、工艺、温度与漏电系数，也没有任何功耗输出文件。核心代码如下所示。

　　在评测链路方面，关键入口与固定路径如下：`scripts/bench_model.sh:16` 的 `bench_root()` 在 19 行把 phase 根目录固定为 `test-results/ceva-phase-bench`；`scripts/run_phase_bench.sh:25` 直接取 `PHASE_ROOT=$(bench_root phase)`，28 至 32 行的 `lane_dir()` 从配置 `output.dir` 取末段拼到 `PHASE_ROOT`；40 至 41 行与 47 至 49 行对默认模型调用 `tune_pipeline.py`、`tune_sweep.py` 时不传 `--output-dir`；601 行与 680 行只在并行分支把日志写到 `${PHASE_ROOT}/_logs/$STAGE`。`scripts/aggregate_ceva_bench.py:524` 与 525 行提供 `--root`、`--out`，但 `write_roofline_input()`（466 行）在 478 行默认把 `roofline_sweep_input.jsonl` 写进传入的 `root`；`scripts/tune_pipeline.py:70` 与 `scripts/tune_sweep.py:36` 已有 `--output-dir`；`scripts/harvest_phase_results.py:585` 与 586 行已有 `-o` 与 `--root`；`scripts/phase_capacity_table.py:56`、`scripts/dimm_roofline_sweep.py:103`、`scripts/tokens_target_roofline.py:276` 已有 `--out`。`tune/steps.py:732` 的 `build_sim()` 把每次仿真的 `results_dir`、`pim_traces_dir` 指向 `sim_dir` 下，见 744、745 与 753、754 行；`run_simulation()`（881 行）在 888 行已把 GeneSim 子进程的标准输出与标准错误写入 `sim_dir/sim.log`（`attempt-*/sim.log`，位于泳道目录内）。`conf/ceva_64core_4e.yaml` 没有 `output.log_file` 段，GeneSim 日志只输出到标准错误，当前配置不能产生仓内 `results/genesim.log`，因此无需也不修改 `tune/steps.py`。`examples/tune/phase_*.yaml` 实测 93 份，其中报告泳道为主体的配置把 `output.dir` 固定到 `../../test-results/ceva-phase-bench/<泳道>`，例如 `examples/tune/phase_bench_baseline.yaml:124-125`。`scripts/run_full_pipeline.py:3337` 有 `--log-dir`，3433 与 3507 行给出默认 `test-results/full-pipeline` 或带模型名的日志目录；该脚本属于编译全流程回归，不进入本次一键评测入口。

　　在仿真结果结构方面，`src/main.py:180` 的 `save_all_results()` 在 441 行写 `summary.json`，在 455 至 472 行写 `stage_metrics.json`、`communication_metrics.json`、`memory_metrics.json`、`efficiency_metrics.json`、`batch_metrics.json` 等，`main()` 在 1031 行读取 `output.results_dir` 并调用落盘。`src/scheduler/gene_sim_scheduler.py` 在 14058 至 14061 行汇总 `total_peak_flops_per_s`、`total_useful_flops` 与 `system_mfu`，在 14710 行组装 `efficiency_metrics`，在 15101 行组装 `batch_metrics`，其中 14994 至 15000 行按组记录 `zone_bytes` 与 `dma_bytes`，在 15209 至 15212 行给出 `prompt_tokens`、`generated_tokens`、`processed_tokens`，在 15423 行与 15457 行分别组装 `communication_metrics` 与 `memory_metrics`（实测 `memory_metrics.total_memory_bytes` 由 `memory_cumulative_bytes` 累计，包含落在 CPU 编排核上的主机算子 `memory_bytes`：默认运行 408,778,059,325 B，`strategy-32c-tp16_pp2` 与 `strategy-tp2-contrast` 分别有 1,093,625,152,044 B 与 8,136,885,343,646 B，占各自总量 37.5% 与 91.8%，而 PIM 轨迹与相位链不覆盖这些字节）；`src/vpu/vpu.py:560` 的 `peak_flops_per_s()` 用 `pim.pim_trace_cycle_costs.MAC` 倒数与 `multipliers` 计算，当前配置得到每 VPU 约 5.03e16 FLOP/s，与每 SMPU 49.152 TOPS 的公开折算相差约 1024 倍，因此功耗模型不读取该峰值字段。`src/pim/pim_trace_loader.py:175` 的 `get_opcode_histogram()` 只统计静态指令条数，415 行的 `estimate_cycle_breakdown()` 调用 483 行的 `_eval_block_breakdown()` 按循环展开计周期与访存字节，尚未区分读写方向；`src/pim/pimir_trace.py:1692` 的 `phase_cycle_breakdown()` 供静态形状相位轨迹使用，同样只汇总 `memory_bytes`。`src/scheduler/gene_sim_scheduler.py:6604` 的 `_prepare_pim_traces()` 把逐算子轨迹写到 `output.pim_traces_dir`。实测结果还表明两套设备计数的口径不同：`efficiency_metrics.compute.devices` 在基线、pp4 与单颗泳道中都列出工厂创建的全部 64 个 PIM VPU（仅 `useful_flops > 0` 的条目分别为 32、4、1 个），而 `pu_metrics` 只收录实际执行任务且 `busy_time_s > 0` 的 PIM 张量核，对应条目数同为 32、4、1，键 `PIM_TENSOR:<node>:<device>:<cluster>:<tensor>` 中的设备编号去重后为 4、1、1 台；因此静态功耗的器件数与设备数必须取 `pu_metrics` 的活跃条目，不能按 `efficiency_metrics.compute.devices` 的全部条目或 `system.num_pim_devices` 的 8 台计算，否则会把未放置的核计入单颗与 pp4 泳道，静态功耗高估 2 至 16 倍且跨策略不可比。硬件参数见 `conf/ceva_64core_4e.yaml`：114 行 `multipliers: 8192`、116 行 `clock_period_ns: 1.3333333333`（750 MHz）、271 行 `engines_per_core: 4`、275 行 `int8_macs_per_engine: 8192`、277 行 `on_die_bandwidth_gbs: 800.0`、246 至 250 行 `cpu_model`、269 至 280 行 `ceva` 段；这些字段足以提供器件数量、时钟与带宽，但缺电压、工艺节点、温度、漏电与能量系数。

　　在报告结构方面，`docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx` 含 190 个段落、27 张表，附录 B 位于段落 122 至 185，列出 0 至 10 步复现命令，附录 C 表 21 位于第 27 张表，登记 E1 至 E74 共 74 条证据。现有 `test-results/ceva-phase-bench/aggregate.json` 为基线性能数字来源，其 `baseline.lane` 的 `total_time_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s` 等字段与报告一致。

## 三、总体设计
### 3.1 总体设计概述
　　本次要解决的问题有两个：让报告链路可一键复现且所有产物可归集，让仿真器输出可追溯的功耗指标。当前不足是缺少总编排与清单、若干脚本写死输出位置、仿真结果里没有功耗数据与系数。技术路线是“复用既有脚本 + 参数化重定向 + 薄入口编排”，以及“活动量提取、纯公式计算、报告输出三层解耦 + 外置版本化系数配置”，并由核对矩阵驱动与约束。

　　写具体设计前，先比较两类入口形态与两类功耗落点，见表 1。  
表 1　候选形态比较

| 维度 | 候选 A | 候选 B | 比较结论 |
|---|---|---|---|
| 一键评测入口 | `scripts/run_ceva_perf_eval.sh` 薄包装，调用新增 `scripts/ceva_perf_eval.py` 编排器 | 纯 Bash 脚本直接编排并对 manifest 拼接 JSON | 选 A：清单、SHA-256、仓库状态、原子替换、失败注入与矩阵校验放 Python 更可靠且可用 pytest 直接测；B 难维护，落选 |
| 编排脚本边界 | 新编排器驱动容量、泳道、汇总脚本，`run_phase_bench.sh` 只加输出覆盖环境变量 | 把容量、汇总、roofline 全部并入 `run_phase_bench.sh` | 选前者：保留各脚本独立调用能力，改动面小；后者把泳道调度与报告汇总耦合，落选 |
| 功耗模型落点 | 新增 `src/power_model.py` 用一个文件承担提取、计算、报告三层，`src/main.py` 调用 | 把计算内联进 `gene_sim_scheduler.py`，或只做仓外后处理脚本 | 选前者：可单测、可读配置、随 `run_all.sh` 自动输出；内联使调度器承担功耗规则，仓外脚本无法满足 `run_all.sh` 自动输出，均落选 |
| 功耗活动量来源 | 复用现有结果 JSON，并让调度器在启用功耗时记录按算子类型活动量与轨迹读写字节 | 只解析 `pim_traces` 反推执行次数 | 选前者：`pim_traces` 只是模板且 vendor phase 路径不执行轨迹，无法反推执行次数；前者与仿真真实执行一一对应，落选理由同前 |

　　对子问题 1“输出怎么归集”，采用环境变量与新增参数把 `run_phase_bench.sh` 的结果根目录和每条泳道的 `--output-dir` 指向 `--output-dir` 指定的文件夹，汇总与 roofline 输出显式传入目标路径，入口捕获每个阶段标准输出与标准错误到日志，并统一生成 `manifest.json`。对子问题 2“失败怎么办”，入口在运行前做脚本与输入预检，缺脚本、缺模型配置、缺轨迹或缺 sidecar 时快速失败并列出缺失项；每个阶段记录命令、耗时和退出码，非零即终止并写出失败清单。对子问题 3“旧行为怎么不变”，所有新增环境变量未设置时 `bench_root()` 仍返回原路径、`run_phase_bench.sh` 的调用命令行保持原样、`aggregate_ceva_bench.py` 不传新参数时行为不变；旧 `test-results/ceva-phase-bench/aggregate.json` 的统计公式完全复用。对子问题 4“功耗指标怎么选”，按公开基准定义固定 5 个主指标，统计对象与单位见表 4，内部动态分项只作追溯。对子问题 5“功耗怎么算”，从现有 `efficiency_metrics`、`memory_metrics`、`communication_metrics`、`batch_metrics`、`power_activity` 与 `pim_traces` 提取活动量，乘以系数配置文件中的带来源系数得到分项能量，再与静态功耗按窗口相加得到主指标。对子问题 6“怎么证明合理”，提供手算单测、独立重算脚本、敏感性分析、公开数据量级对照和两次复跑核对。

　　整体数据流为：入口读取核对矩阵与参数 → 预检并记录仓库、环境与只读输入 → 重定向执行既有脚本 → 生成聚合与 roofline 产物 → 扫描输出目录写 manifest。在仿真数据流方面，调度器执行结束后返回既有结果与新增 `power_activity` → `save_all_results()` 写原结果与 `power_activity.json` → `power_model` 提取活动量、读取系数、计算 5 个主指标、写 `power_metrics.json` 与 `power_report.md` → 摘要打印到终端与日志。

### 3.2 与现有逻辑的衔接
　　一键入口对接的现有流程入口是 `scripts/run_phase_bench.sh`（阶段分派与并行调度，文件第 488 至 528 行为阶段到任务映射）、`scripts/tune_pipeline.py:89` 的 `main()`、`scripts/tune_sweep.py:54` 的 `main()`、`scripts/harvest_phase_results.py:583` 的 `main()`、`scripts/aggregate_ceva_bench.py:522` 的 `main()`、`scripts/phase_capacity_table.py:39` 的 `main()`、`scripts/dimm_roofline_sweep.py:100` 的 `main()`、`scripts/tokens_target_roofline.py:245` 的 `main()` 与 `scripts/check_comm_small_graph.py:665` 的 `main()`。入口不重写这些脚本的算法，只负责按依赖顺序传参、传环境变量、捕获日志与收口清单；其中 `scripts/run_phase_bench.sh` 利用 `scripts/bench_model.sh:16` 的 `bench_root()` 新增的 `CEVA_PHASE_ROOT` 覆盖，把泳道根目录与并行日志 `_logs` 放到输出文件夹。

　　在仿真接入方面， `src/main.py:924` 的 `main()`：在 `save_all_results(results, output_dir)` 之后、`print_summary(...)` 之前调用功耗模块，只有当配置存在 `power.enabled: true` 时才调用功耗模块，加载系数或计算失败即打印原因并以非零退出；`format_summary()` 在 859 行增加可选参数 `power_metrics=None`，未传时仍返回与 `tests/sim/test_main.py` 期望逐字相同的旧文本。调度器的接入点是 `_execute_pipeline()`（10765 行）中 13243 行统计 `useful_flops_by_vpu` 的位置，在 `power.enabled` 为真时顺带累计按算子类型活动量，并在 12252 行的 `estimate_operator()` 透传 `PIMVPU.execute_profile()` 新增的读写字节字段。调用示例（节选）如下：
```bash
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-20261228 \
    --mode full --static-mode reuse --jobs 18
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light \
    --mode light --reuse-results test-results/ceva-phase-bench
cd /data/fjg/flagOS/genesim && ./run_all.sh
```

### 3.3 模块划分与职责边界
　　`flagos-pim-compiler` 仓库包含四个职责：脚本参数透传层（`scripts/bench_model.sh`、`scripts/run_phase_bench.sh`、`scripts/aggregate_ceva_bench.py`）只增加输出位置覆盖能力；核对矩阵模块（`scripts/ceva_perf_eval_matrix.py`）保存 27 张表、附录 B 命令与表 21 证据的映射数据，并提供解析 docx 的校验函数；编排器（`scripts/ceva_perf_eval.py`）负责预检、阶段执行、日志、清单与失败处理；入口脚本（`scripts/run_ceva_perf_eval.sh`）负责激活环境、设置 PATH 并调用编排器。`genesim` 仓库包含三个职责：轨迹方向统计在 `src/pim/pim_trace_loader.py`、`src/pim/pimir_trace.py` 与 `src/vpu/vpu.py`，执行期活动量累计在 `src/scheduler/gene_sim_scheduler.py`，功耗提取计算报告在 `src/power_model.py`，系数文件在 `conf/power_model_45nm_0p9v.yaml`，输出接入在 `src/main.py`，独立校验在 `scripts/verify_power_model.py`。容易重叠的职责按以下边界划分：输出重定向只由已有脚本的参数/环境变量完成，编排器不复制 `run_phase_bench.sh` 的阶段表；功耗活动量只在调度器执行算子时累计一次，`power_model` 不再从 `pim_traces` 重推执行次数，轨迹只提供读写字节方向拆分与核对；`aggregate_ceva_bench.py` 仍只产出既有性能聚合，不合并功耗字段；FlagTree 不作改动，因为功耗模型和评测自动化只消费其既有编译产物，修改它不能解决任何核心目标。

## 四、模块详细设计
　　本章涉及两个仓库的模块。在 `flagos-pim-compiler` 方面，`scripts/ceva_perf_eval_matrix.py` 提供报告链路映射，`scripts/run_ceva_perf_eval.sh` 调用 `scripts/ceva_perf_eval.py` 按矩阵驱动既有脚本，既有脚本通过新增环境变量与可选参数把输出重定向到指定目录。在 `genesim` 方面，`src/scheduler/gene_sim_scheduler.py` 在启用功耗时累计执行活动量，`src/pim/pim_trace_loader.py`、`src/pim/pimir_trace.py` 与 `src/vpu/vpu.py` 提供轨迹读写方向统计，`src/power_model.py` 读取活动量与 `conf/power_model_45nm_0p9v.yaml` 计算并输出，`src/main.py` 负责接入与打印，`scripts/verify_power_model.py` 做独立重算。模块关系上，调度器依赖轨迹解析与配置开关，功耗模块依赖调度器输出的活动量与系数配置，独立校验脚本只依赖落盘文件与公开接口。本章按功能点展开如下。

### 4.1 报告链路核对矩阵与一键评测入口
　　为解决报告评测流程只能按附录 B 人工串联的问题，需要把报告中的表格、命令、脚本、输入、输出与字段固化到机器可检查的矩阵，并由仓库内单一入口驱动。对应需求 R1。矩阵数据保存在新增文件 `scripts/ceva_perf_eval_matrix.py`，其中 `REPORT_MATRIX` 按表号登记报告位置、脚本与关键命令、输入文件、输出文件与指标字段，`APPENDIX_B_STAGES` 登记附录 B 第 0 至 10 步命令与执行方式，`EVIDENCE_RULES` 登记表 21 的 E1 至 E74 各自指向的产物和字段或“历史外部证据”标记。同文件提供 `check_report_matrix(docx_path)`，用 `python-docx` 读取 docx 的表格标题段落、附录 B 命令段落与第 27 张表，返回缺失或不一致清单；测试中该函数必须返回空列表。`REPORT_MATRIX` 另登记附录 B 静态输入层的上游脚本：主仓 `scripts/export_gml.py`（导出 GML 包）与厂商工作区 `scripts/compile_gml.py`（GC 与 L2A 编译，位于 `paths.json` 的 `ceva_workspace/scripts/` 而非本仓 `scripts/`），登记其输入、输出与 `bundle.json` 的 `generation_digest` 字段；附录 B 第 1 步直接消费厂商工作区冻结的 `bundles/ours_20261126`、`bundles/ours_in256_20261129` 等图包，入口不重复导出，只在预检核对图包清单与来源，缺失时提示先用这两步重建。附录 B 第 2 步的 `EXPORT_ONLY=1` 由 `run_phase_bench.sh` 的 `prepare_strategy_lane()` 内部按策略调用 `scripts/export_phase_costs.py`（参数 `--bundle`、`--profile-json`、`--main-log`、`--ir`、`--placement`、`--out`、`--allow-formula`），或对 `vc*` 派生组任务调用 `scripts/derive_closed_batch_vendor_table.py`（参数 `--base`、`--decode`、`--ir`、`--placement`、`--bundle`、`--group`、`--out`），矩阵在阶段 2 登记这两个内部命令与参数。完整矩阵的内容见表 2 与表 3，命令行中的 `<out>` 指 `--output-dir`，`<root>` 指 `<out>/ceva-phase-bench`，`<cfg>` 指 `../flagOS-installed/model-inference/models/Llama-2-7b-hf/config.json`。表 2 把表 1 与表 1b 分列登记，27 个表号一一有行。

表 2　报告表格到脚本、输入、输出与字段的核对矩阵

| 报告位置 | 生成脚本与关键命令 | 输入 | 输出文件 | 指标字段 |
|---|---|---|---|---|
| 表 1 | 读取静态硬件参数与定义，无独立命令 | `contracts/profiles/ceva_64core_4e.json`、`genesim/conf/ceva_64core_4e.yaml` | 由 manifest 登记只读输入 | `clock_period_ns`、`ceva.int8_macs_per_engine`、`ceva.engines_per_core`、`links.*.bandwidth_table`、`scheduler.vendor_device_factors`、`ceva.parameter_sources` |
| 表 1b | 吞吐指标定义，无独立命令；由 `summary.json` 与 `aggregate.json` 字段核对（端到端整次吞吐另按轨迹输出长度与 TTFT/TPOT 计算） | 同表 1 与各泳道 `summary.json`、`aggregate.json` | 由 manifest 登记只读输入与聚合产物 | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s` |
| 表 2 | `scripts/run_phase_bench.sh` 的 `STAGE_TASKS`（488 至 528 行） | `examples/tune/phase_*.yaml` | 各泳道目录 | 测试项、粒度、量化、负载与章节由配置及阶段表确定 |
| 表 3 | `scripts/run_phase_bench.sh` 各扫描阶段与 `phase_sweep_*.yaml` | 泳道配置文件 | 各 `sweep-*` 目录 | `space.*`、`sweep.*`、链路扫描档位 |
| 表 4 | `python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 --residency --pad 256 --out <root>/capacity_w4_b64.md` | 硬件参数文件、模型配置、放置数据 | `capacity_w4_b64.md` 等 | 四项式公式、权重、算子分块暂存区、KV 与激活、合计、8 GB 门禁 |
| 表 5 | 同 `phase_capacity_table.py` 命令 | `<cfg>`、硬件参数文件 | `capacity_w4_b64.md` 与模型配置 | 参数量、层数、查询头与 KV 头、INT8 KV KiB/token |
| 表 6 | 同命令，另跑 `batch 32 16 1 128`、`--profile contracts/profiles/ceva_64core_1e.json` 得 `capacity_fp16_b64.md`、`--num-dpus 32 --num-stages 2 4 8 --residency --profile contracts/profiles/ceva_32core_4e.json` 得 `capacity_32c_kv8.md` | 硬件参数文件、模型配置 | `capacity_w4_b32.md`、`capacity_w4_b16.md`、`capacity_w4_b1.md`、`capacity_w4_b128.md`、`capacity_fp16_b64.md`、`capacity_32c_kv8.md` | 每 SMPU 层数、权重、算子分块暂存区、KV 与激活、FP16 对照、合计、8 GB 门禁 |
| 表 7 | `bash scripts/run_phase_bench.sh baseline`、`single` | `phase_bench_baseline.yaml`、`phase_bench_single.yaml`、冻结轨迹与 sidecar | `baseline/`、`single/` 下 `best.json`、`sim/*/attempt-*/results/summary.json`、`aggregate.json` 的 `lane` | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s`、`communication_time_s`、`memory_service_time_s`、`pipeline_utilization` |
| 表 8 | `bash scripts/run_phase_bench.sh all` 中的策略泳道（`strategypp32`、`strategypp16`、`strategypp1b1` 阶段） | `phase_bench_baseline.yaml`、`phase_bench_strategy_pp16.yaml`、`phase_bench_strategy_pp1_b1.yaml`、冻结轨迹与 sidecar | `aggregate.json` 的 `baseline`、`strategy-pp16`、`strategy-pp1-b1` | `throughput_output_tokens_per_s`、容量门禁（取自 `capacity_w4_b1/b16/b32/b64.md`）与状态 |
| 表 8b | `bash scripts/run_phase_bench.sh baseline`、`strategy`、`strategypp4`、`strategypp2`、`strategypp1b32`、`strategypp1b16`（策略泳道） | `phase_bench_baseline.yaml`、`phase_bench_strategy_pp16.yaml`、`phase_bench_strategy_pp8.yaml`、`phase_bench_strategy_pp4.yaml`、`phase_bench_strategy_pp2.yaml`、`phase_bench_strategy_pp1_b32.yaml`、`phase_bench_strategy_pp1_b16.yaml` | `aggregate.json` 的 `baseline`、`strategy-pp16`、`strategy-pp8`、`strategy-pp4`、`strategy-pp2`、`strategy-pp1-b32`、`strategy-pp1-b16` | `total_time_s`、`throughput_output_tokens_per_s` |
| 表 9 | `bash scripts/run_phase_bench.sh comm`、`commfree`、`hostbw` | `phase_sweep_commh05.yaml`、`phase_sweep_commh2.yaml`、`phase_sweep_commfree.yaml`、`phase_sweep_hostbw*.yaml` | `aggregate.json` 的 `sweep-*` | `total_time_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s`、`average_mean_tpot_s`（Δ时延由 `total_time_s` 计算） |
| 表 10 | `bash scripts/run_phase_bench.sh bandwidth`、`ddr`、`clockscaled`、`clockconst` | `phase_sweep_bw*.yaml`、`phase_sweep_ddr*.yaml`、`phase_sweep_clks*.yaml`、`phase_sweep_clkc*.yaml` | `aggregate.json` 的 `sweep-*` | `memory_service_time_s`、`total_time_s`（与基线差由 `total_time_s` 计算） |
| 表 11 | `python scripts/dimm_roofline_sweep.py --model-config <cfg> --out <root>/dimm_roofline.md` | `<cfg>`（脚本内置三组硬件档位常量） | `dimm_roofline.md` | `TTFT ms`、`TPOT ms`、`输出tok/s`、`解码受限资源` |
| 表 12 | `bash scripts/run_phase_bench.sh baseline`、`single`、`strategy`、`strategypp4`、`strategypp2`、`strategypp1`、`strategypp1b16`、`strategypp1b32`、`strategypp1b1`、`tp2contrast` | 策略配置、冻结轨迹、sidecar | `aggregate.json` 的 `baseline`、`single`、`strategy-pp16`、`strategy-pp8`、`strategy-pp4`、`strategy-pp2`、`strategy-pp1-b32`、`strategy-pp1-b16`、`single-smpu-out128`、`strategy-tp2-contrast`（`strategy-pp1` 为容量拒绝记录） | `total_time_s`、`throughput_tokens_per_s`（Δ时延由 `total_time_s` 计算） |
| 表 12b | `bash scripts/run_phase_bench.sh baseline`、`strategy`、`strategypp4`、`strategypp2`、`strategypp1b32` | 同表 12 策略配置 | `aggregate.json` 的 `baseline`、`strategy-pp16`、`strategy-pp8`、`strategy-pp4`、`strategy-pp2`、`strategy-pp1-b32` | `total_time_s`、`throughput_output_tokens_per_s`、`throughput_tokens_per_s` |
| 表 13 | `bash scripts/run_phase_bench.sh strategy32c` | `phase_bench_32c_tp16_pp2.yaml`、`phase_bench_32c_tp8_pp4.yaml`、`phase_bench_32c_tp4_pp8.yaml` | `aggregate.json` 的 `strategy-32c-*` | `total_time_s`、`throughput_tokens_per_s`、`throughput_output_tokens_per_s`、`average_mean_tpot_s` |
| 表 14 | `bash scripts/run_phase_bench.sh baseline`、`single`、`batch` | `phase_bench_baseline.yaml`、`phase_bench_single.yaml`、`phase_bench_batch2.yaml` 至 `phase_bench_batch128.yaml` | `aggregate.json` 的 `baseline`（B=64）、`single`（B=1）、`batch-*` | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_output_tokens_per_s`、`throughput_tokens_per_s` |
| 表 15 | `bash scripts/run_phase_bench.sh closedbatch` | `phase_bench_fitted64.yaml`、`phase_bench_closedbatch2/4/8/16/32.yaml` | `aggregate.json` 的 `fitted-64`、`closedbatch-*`、`batch_metrics.json` | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_output_tokens_per_s`、`weight_bytes_per_decode_token` |
| 表 15b | `closedbatch` 与单颗 SMPU 拟合泳道 | 同表 15 与 `phase_bench_smpu_fitted_b1.yaml`、`phase_bench_smpu_closedbatch2/4/8/16/32.yaml` | `aggregate.json` 的 `fitted-64`、`closedbatch-*`、`smpu-fitted-b1`、`smpu-closedbatch-*` | `throughput_output_tokens_per_s`、`decode_aggregate_tokens_per_s`（相对组 1 比值由两者计算） |
| 表 15c | `bash scripts/run_phase_bench.sh pp2closedbatch` 与 `closedbatch` | `phase_bench_pp2_closedbatch4.yaml`、`phase_bench_closedbatch4.yaml` | `aggregate.json` 的 `pp2-closedbatch-4`、`closedbatch-4` | `total_time_s`、`average_ttft_s`、`throughput_output_tokens_per_s`、`decode_aggregate_tokens_per_s` |
| 表 15d | `bash scripts/run_phase_bench.sh closedbatch` 与 `python scripts/tune_pipeline.py --config examples/tune/phase_bench_closedbatch4_out256.yaml --output-dir <root>/closedbatch-4-out256` | `phase_bench_closedbatch4.yaml`、`phase_bench_closedbatch4_out256.yaml` | `aggregate.json` 的 `closedbatch-4` 与 `<root>/closedbatch-4-out256/best.json`、`sim/*/results/summary.json` | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_output_tokens_per_s`、`decode_aggregate_tokens_per_s` |
| 表 16 | `bash scripts/run_phase_bench.sh closedbatch` | `phase_bench_smpu_fitted_b1.yaml`、`phase_bench_smpu_closedbatch2/4/8/16/32.yaml` | `aggregate.json` 的 `smpu-fitted-b1`、`smpu-closedbatch-*` 与 `batch_metrics.json` | `total_time_s`、`average_ttft_s`、`average_mean_tpot_s`、`throughput_output_tokens_per_s`、`weight_bytes_per_decode_token` |
| 表 17 | `baseline`、`strategypp16`、`strategypp1b1` 泳道 | `phase_bench_baseline.yaml`、`phase_bench_strategy_pp16.yaml`、`phase_bench_strategy_pp1_b1.yaml`、冻结轨迹与 sidecar | `aggregate.json` 的 `baseline`、`strategy-pp16`、`strategy-pp1-b1` | `throughput_output_tokens_per_s`、`average_ttft_s`、`average_mean_tpot_s` |
| 表 18 | `bash scripts/run_phase_bench.sh promptshapes`、`singlesmpu` | `phase_bench_prompt_in*.yaml`、`phase_bench_1r_in*.json` 轨迹 | `aggregate.json` 的 `single-smpu-out128`、`prompt-in64-out256`、`prompt-in256-out64`、`prompt-in512-out32`、`prompt-in2048-out64` | `average_ttft_s`、`average_mean_tpot_s`、`throughput_output_tokens_per_s`、`pim_capacity_max_resident_bytes`（解码 tok/s 由 1000/TPOT 计算） |
| 表 19 | `python scripts/harvest_phase_results.py --root <root> -o <root>/matrix.md` 与 `aggregate_ceva_bench.py` | 各泳道 `summary.json`、`aggregate.json` | `matrix.md`、`aggregate.json` | 相对基线的 `total_time_s`、`average_mean_tpot_s` 差值及各维度读数 |
| 表 20 | 读取 `contracts/profiles/ceva_64core_4e.json`、`genesim/conf/ceva_64core_4e.yaml`、sidecar 的 `provenance` | 三处参数文件 | 由 manifest 登记只读输入 | `origin`、`evidence`、`unit`、`scope`、`parameter_sources` |
| 表 21 | `aggregate_ceva_bench.py`、`harvest_phase_results.py`、`tokens_target_roofline.py --out <root>/roofline.md` | `aggregate.json`、各泳道 `summary.json`、`run_manifest.json`、`roofline_sweep_input.jsonl`、sidecar | `aggregate.json`、`matrix.md`、`roofline_sweep_input.jsonl`、`roofline.md`、manifest 的 `evidence_index` | E1 至 E74 的产物路径与字段，逐条登记 `status` 为 `present`、`reused_external` 或 `historical_external` |

　　附录 B 的每条命令都登记到 `APPENDIX_B_STAGES`，默认复用模式只执行其中的评测阶段与校验步骤，涉及厂商工作区与改仓库配置的命令放在 `--static-mode regenerate` 下，见表 3。执行顺序按依赖而不是按附录 B 行号盲排：原报告步骤 5 的 `all` 已包含 prompt 五档，而五条轨迹在步骤 6 才生成，因此 `regenerate` 模式先执行附录 B 步骤 1 至 3 的静态输入准备与步骤 6 的四条轨迹生成，再执行步骤 4 容量、步骤 5 泳道与其余评测、步骤 7 至 10 汇总；`reuse` 模式只做只读校验并跳过 1 至 3 与轨迹生成。  
表 3　附录 B 命令到入口阶段的映射

| 附录 B 步骤 | 原命令要点 | 入口处理 | 产物落点 |
|---|---|---|---|
| 0 | `source paths.json` 的 `pytorch_env_script` | `run_ceva_perf_eval.sh` 先执行环境激活并设置 PATH | 环境摘要写入 manifest |
| 1 | 厂商工作区 `run_all.sh -n t7_750_dev`、`run_all_cache.sh -n t7_750_dev_kv1024`；上游图包由主仓 `scripts/export_gml.py` 与厂商工作区 `scripts/compile_gml.py` 产生 | 仅 `--static-mode regenerate` 执行，命令原样调用，缺厂商工作区或许可证立即失败；先核对图包 `bundle.json` 的 `generation_digest`，缺图包时提示先用 `export_gml.py`、`compile_gml.py` 重建 | 把报告引用的 `run/performance_counters.txt`、运行日志、M1/profile 与配置复制到 `<out>/static/<run>/`；其余厂商工作区 `runs/` 产物逐项登记 `external_outputs` 路径、角色与校验和 |
| 2 | `for stage ... EXPORT_ONLY=1 scripts/run_phase_bench.sh $stage`，内部按策略调用 `scripts/export_phase_costs.py --bundle --profile-json --main-log --ir --placement --out --allow-formula`，或对 `vc*` 派生组调用 `scripts/derive_closed_batch_vendor_table.py --base --decode --ir --placement --bundle --group --out` | 仅 regenerate 执行；复用模式由 `CEVA_STATIC_STRICT=1` 禁止重新导出，sidecar 存在且可读即按冻结输入使用，由 genesim 装载时按放置 sidecar 的 `pimir_sha256_by_op` 校验同源 | 新 sidecar 登记为声明外部输出并复制到 `<out>/static/models/` |
| 3 | `derive_prefill256_factor.py` 两次、`apply_prefill256_factor.py` 两次 | regenerate 执行，记录 JSON 写入 `<root>/device_factor_decode.json` 与 `device_factor_prefill.json`；`apply_prefill256_factor.py` 会原地重写仓库 `examples/tune/phase_bench_*.yaml` 与 `phase_sweep_*.yaml`，运行前把这些文件路径预声明进 `external_outputs`，运行后登记新 SHA-256 并把回填后的配置完整快照到 `<out>/static/tune/`，清单的 `output_containment` 检查只放行这些已声明的改动 | `<root>/device_factor_*.json`、`<out>/static/tune/`、manifest `external_outputs` |
| 4 | 五次 `phase_capacity_table.py --residency`、`capacity_fp16_b64.md`、`capacity_32c_kv8.md` | 全模式执行 | `<root>/capacity_*.md` |
| 5 | `check_comm_small_graph.py --work-dir <root>/smallgraph`、`env JOBS=18 scripts/run_phase_bench.sh all`、`strategypp1`、`pp2closedbatch`、`smpuvclosedbatch`、`tune_pipeline.py --config phase_bench_closedbatch4_out256.yaml --output-dir <root>/closedbatch-4-out256` | 静态输入准备完成后按序执行；小图门禁先跑，失败即停并不发射其余泳道；`strategypp1` 允许容量拒绝退出码，但要求该阶段日志、manifest 与该泳道 `rounds.jsonl`/`responses.jsonl` 的 `failure` 字段记录容量超限原因（实测 tune_pipeline 标准输出只打印“没有成功候选”，具体原因取自 `rounds.jsonl`/`responses.jsonl`）；`JOBS` 取 `--jobs`；`--allow-overwrite` 允许重入时先清理目标泳道的旧 `responses.jsonl` | `<root>/smallgraph/`、各泳道、`_logs/`、`closedbatch-4-out256/`；`all` 已覆盖 prompt 五档，入口校验产物齐全后不重复执行 `promptshapes`，仅在 `--lanes` 显式指定时单独调用该阶段 |
| 6 | `genesim/scripts/trace_generator.py --fixed ...` 四条轨迹与 `run_phase_bench.sh promptshapes` | 预检动态读取报告泳道配置的全部 `model.trace.path`（含五档 prompt 轨迹、基线/并发/closedbatch 轨迹）逐一核对，缺失即列出全部缺失路径并快速失败，不静默补造；`--static-mode regenerate` 时在步骤 5 的 `all` 阶段之前生成四条 prompt 轨迹（64/256、256/64、512/32、2048/64）并写入 genesim/traces、登记 `external_outputs` 且复制到 `<out>/traces/`，其余冻结轨迹（含 128/128 档）仍需调用方提供、缺失同样快速失败并提示来源；`promptshapes` 仅在 `--lanes` 显式指定时单独调用 | `<out>/traces/` 与 manifest `external_outputs` |
| 7 | `dimm_roofline_sweep.py --model-config <cfg> --out ...` | 全模式与轻量模式执行 | `<root>/dimm_roofline.md` |
| 8 | `harvest_phase_results.py -o <root>/matrix.md --root ...` | 全模式与轻量模式执行 | `<root>/matrix.md` |
| 9 | `aggregate_ceva_bench.py --root ... [--out ...]` | 全模式与轻量模式执行，新增 `--roofline-out` 显式指定互证输入 | `<root>/aggregate.json`、`<root>/roofline_sweep_input.jsonl` |
| 10 | `tokens_target_roofline.py --model-config <cfg> --profile contracts/profiles/ceva_64core_4e.json --per-core-bandwidth-gbs 121.5 --linear-bits 4 --lm-head-bits 8 --activation-bits 8 --kv-bits 8 --sweep-jsonl ... --out <root>/roofline.md` | 全模式与轻量模式执行 | `<root>/roofline.md` |

　　入口脚本 `scripts/run_ceva_perf_eval.sh` 只做环境准备与转发：用脚本自身路径解析主仓根目录 `REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"`，再 `source "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["pytorch_env_script"])' "$REPO_ROOT/paths.json")"`，`export PATH="$HOME/.local/bin:$PATH"`，最后 `exec python "$REPO_ROOT/scripts/ceva_perf_eval.py" "$@"`；脚本不改变调用方工作目录，`--output-dir` 与 `--reuse-results` 的相对路径按调用方当前目录解析为绝对路径后写入清单。参数定义为 `--output-dir DIR`（必填，缺省直接非零退出）、`--mode full|light`（默认 `full`）、`--static-mode auto|reuse|regenerate`（默认 `auto`，`auto` 在各冻结输入均可校验时按 `reuse` 执行并在清单记为 `reuse`，否则失败并提示可用 `regenerate`）、`--reuse-results DIR`（仅 `light` 必填）、`--allow-overwrite`（默认拒绝非空输出目录）、`--jobs N`（默认 1）、`--lanes STAGE[,STAGE...]`（可选，用于缩小全模式阶段集合，缺省为全部报告阶段）。输出目录结构固定为 `manifest.json`、`logs/NN_<stage>.log`、`ceva-phase-bench/`（容量表、泳道、`_logs/`、`matrix.md`、`aggregate.json`、`roofline_sweep_input.jsonl`、`dimm_roofline.md`、`roofline.md`）、`inputs/declared_external_outputs.json`（仅需外部输出时在运行前写入）、以及 regenerate 或显式声明外部输出时的 `static/` 与 `traces/`。

　　启动前预检动态读取报告泳道配置的 `model.trace.path`、`simulation.vendor_phase_file` 与矩阵登记的脚本/模型/软硬件参数路径，逐项核对存在性和可解析性，并把只读输入来源与 SHA-256 登记为 `external_inputs`；冻结输入（轨迹、sidecar、模型配置）缺失时一次性列出缺失项并快速失败，不静默复用旧结果或补造数据。`regenerate` 只自动生成附录 B 步骤 6 的四条 prompt 轨迹，其余冻结轨迹（含 128/128 档）与所有 sidecar 仍需调用方提供或由厂商步骤生成，缺失时同样快速失败并打印可操作来源说明。

　　轻量模式 `--mode light --reuse-results DIR` 通过复用声明过的泳道结果真实执行收口链路：预检按报告泳道逐条核对，成功泳道检查 `best.json` 或 `sweep.jsonl` 与选中 attempt 的 `summary.json`、`batch_metrics.json`、`communication_metrics.json`、`memory_metrics.json`、`pim_capacity_metrics.json`、`run_manifest.json` 存在且可解析；对没有 `best.json` 也没有成功 attempt 的容量拒绝泳道（现有 `test-results/ceva-phase-bench` 中的 `strategy-pp1`、`smpu-closedbatch-8-out256`、`smpu-fitted-b1-out256`），接受 `rounds.jsonl` 或 `responses.jsonl` 最后一条为失败且原因含“超过单个 TensorPU 容量”，登记为 `capacity_rejected` 外部输入（与 `aggregate_ceva_bench.py` 的分类一致），不要求 `best.json` 与 `summary.json`；对报告正文与表格未引用、但 `pp2closedbatch` 阶段配置包含且现有目录因中断归档缺失的 `pp2-fitted-64-out256`，登记为 `missing_external_input`（不要求成功读数，不进入成功汇总，不判失败；其余报告正文或表格引用的泳道缺失仍按缺失输入失败）；把 `DIR` 中的 7 份 `capacity_*.md` 复制到 `<root>/` 并逐份登记来源路径与 SHA-256；真实执行 `check_comm_small_graph.py --work-dir <root>/smallgraph`（门禁失败即停止后续汇总）、`harvest_phase_results.py --root DIR -o <root>/matrix.md`、`aggregate_ceva_bench.py --root DIR --out <root>/aggregate.json --roofline-out <root>/roofline_sweep_input.jsonl`、`dimm_roofline_sweep.py`、`tokens_target_roofline.py`；再把 `DIR` 中泳道产物（含已存在的 `results/power_metrics.json`、`results/power_report.md`）登记为 `external_inputs`，不复制大体积目录。这样轻量模式仍真实执行五个收口脚本，不导入检查、不伪造数值。

　　清单文件 `manifest.json` 由编排器在全部阶段结束后先写同目录临时文件再 `os.replace` 原子落盘，字段如下：`schema_version`、`invocation`（完整 argv、mode、output_dir、model、static_mode、jobs、seed=0）、`environment`（Python、torch、git、uv 与 FlagTree 版本摘要、`pytorch_env_script` 路径与 SHA-256、筛选后的环境变量与总数）、`repositories`（`flagos-pim-compiler`、`genesim`、`flagOS-installers/FlagTree` 的路径、分支、提交、`git status --porcelain` 摘要，非 git 目录记 `null` 与原因）、`configs`（使用的硬件参数、配置 yaml、模型配置、`power_model_45nm_0p9v.yaml` 系数文件及 SHA-256）、`timestamps`（UTC 开始与结束时间、总耗时）、`stages`（名称、报告表号、argv、cwd、开始与结束时间、耗时、退出码、日志相对路径、`expected_status` 与 `status`，每个 `logs/NN_<stage>.log` 首部写 argv 与 cwd、尾部写退出码与耗时）、`files`（输出目录内除 `manifest.json` 外全部普通文件的相对路径、大小、SHA-256、来源 `generated`/`preexisting`）、`external_inputs`（只读输入的来源路径、角色与 SHA-256）、`external_outputs`（预先声明在输出目录外的文件路径、生成或原地修改原因，运行后登记实际 SHA-256，regenerate 的仓库 yaml 修改也在其中）、`evidence_index`（E1 至 E74 对应的产物相对路径、字段或外部路径及状态）、`non_reproducible_fields`（`attempt-<随机串>` 目录名、时间戳、绝对路径、`run_id`、`elapsed_s` 五类，比较策略为忽略 attempt 段、时间戳与运行随机名并对路径做相对化）、`result`（`status` 为 `success` 或 `failed`、`failed_stage`、`failed_exit_code`、`message`）。除已在 `expected_status` 声明为 `capacity_rejected` 的 `strategypp1` 泳道外，任一阶段非零退出码时不再执行后续阶段，编排器保留已写日志，最后仍原子写出 `status: failed` 与失败阶段、退出码的清单并返回非零；只有全部阶段成功且成功清单写出后才返回 0。运行前后各执行一次三个仓库的 `git status --porcelain`（输出目录位于仓库内时排除输出目录自身路径），若输出目录外出现未在 `external_outputs` 声明的变化，清单记失败阶段为 `output_containment` 并返回非零。

### 4.2 输出重定向与既有脚本兼容
　　为解决 `run_phase_bench.sh` 与多条泳道默认写死仓库结果目录、串行分支日志丢失、汇总互证输入只能写回扫描根目录的问题，需要在三个既有脚本点做最小参数透传，并为原有默认调用保留完全相同的参数与输出位置。对应需求 R2、R4。

　　先看 `scripts/bench_model.sh:16` 的 `bench_root()`：现状无论从哪里调用都返回 `test-results/ceva-phase-bench`。目标是在环境变量 `CEVA_PHASE_ROOT` 非空且请求 `phase` 时返回该路径，未设置时保持原值。
```bash
# 原有
bench_root() {
    local name="ceva-bench"
    [[ "$1" == "phase" ]] && name="ceva-phase-bench"
    local root="test-results/$name"
    [[ "$MODEL" == "qwen3-32b" ]] && root="${root}-qwen3-32b"
    echo "$root"
}

# 目标
bench_root() {
    if [[ "$1" == "phase" && -n "${CEVA_PHASE_ROOT:-}" ]]; then
        echo "$CEVA_PHASE_ROOT"
        return 0
    fi
    local name="ceva-bench"
    [[ "$1" == "phase" ]] && name="ceva-phase-bench"
    local root="test-results/$name"
    [[ "$MODEL" == "qwen3-32b" ]] && root="${root}-qwen3-32b"
    echo "$root"
}
```
　　差异只在 `CEVA_PHASE_ROOT` 非空的分支：入口把该变量指向 `<out>/ceva-phase-bench` 后，`run_phase_bench.sh:25` 的 `PHASE_ROOT`、`lane_dir()`、`_logs` 与策略泳道 `SP_ROOT` 全部随之改到输出目录；未设置时返回原字符串。对应的 `scripts/run_phase_bench.sh` 在 `run_tune()`、`run_sweep()` 与 `run_strategy()` 的默认模型分支中，当 `CEVA_PHASE_ROOT` 非空时追加 `--output-dir "$dir"`（`run_tune()` 与 `run_sweep()` 用 `lane_dir()` 求 `<root>/<泳道>`，`run_strategy()` 用已算出的 `SP_ROOT`；Qwen 分支已有该参数，不重复追加），未设置时不追加，因此既有默认命令行与仓库 `test-results/` 行为不变。`prepare_strategy_lane()` 也需按同一口径改动：regenerate 模式在 `CEVA_PHASE_ROOT` 非空时给首遍 `tune_pipeline.py --config ...` 追加 `--output-dir "$root"`，让编译缓存落在输出目录，后续 `declared_attempt "$root"` 才能定位放置产物，否则缓存会写回仓库 `test-results/` 且导出找不到放置。复用模式下新输出根目录尚无 `cache/compile/.../attempt-*`，`sidecar_fresh()` 又依赖厂商工作区图包与分析器文件，而干净环境未必具备这两者；因此 `CEVA_STATIC_STRICT=1` 时改为只要目标 sidecar 文件存在且为可解析的 `vendor-phase-v3` JSON 即跳过重导与 `sidecar_fresh()` 检查，按冻结输入使用；sidecar 缺失、不可读或结构非法才直接失败并打印路径，禁止把新 sidecar 写到 `genesim/models/`。防错配由仿真装载端的 `_validate_vendor_opcompiler_identity()` 按本次新编译放置的 `pimir_sha256_by_op` 逐算子双射核对，身份不符即非零退出。`tune/steps.py:888` 的 `run_simulation()` 已把 GeneSim 子进程的标准输出与标准错误写入 `sim_dir/sim.log`（`attempt-*/sim.log`，随泳道进入输出目录）；`conf/ceva_64core_4e.yaml` 无 `output.log_file` 段，GeneSim 日志只上标准错误，不写仓库内日志文件，因此 `tune/steps.py` 不需要改动。

　　在汇总脚本方面，`scripts/aggregate_ceva_bench.py:522` 的 `main()` 增加可选参数 `--roofline-out PATH`：原有调用不传时，`write_roofline_input(root)` 仍把互证输入写到 `root/roofline_sweep_input.jsonl`；传入时改用该路径，便于轻量模式把互证输入写到输出目录而不是只读扫描根目录。`scripts/harvest_phase_results.py`、`scripts/tokens_target_roofline.py`、`scripts/phase_capacity_table.py`、`scripts/dimm_roofline_sweep.py` 已有 `--root`/`-o`/`--out` 参数，无需改动；`scripts/tune_pipeline.py` 与 `scripts/tune_sweep.py` 已有 `--output-dir`，无需改动。为说明 `--roofline-out` 的兼容性，关键代码对比如下：
```python
# 原有
parser.add_argument("--root", default="test-results/ceva-bench")
parser.add_argument("--out", default=None, ...)
...
sweep_input = write_roofline_input(root)

# 目标
parser.add_argument("--root", default="test-results/ceva-bench")
parser.add_argument("--out", default=None, ...)
parser.add_argument("--roofline-out", default=None,
                    help="互证输入输出路径，缺省 <root>/roofline_sweep_input.jsonl")
...
roofline_out = Path(args.roofline_out) if args.roofline_out else None
sweep_input = write_roofline_input(root, roofline_out)
```
　　差异只在新增可选参数与把它传给 `write_roofline_input()` 的第二个参数：不传时 `out` 为 `None`，仍写到扫描根目录；传入时改写到指定文件，扫描根目录不被写入。`scripts/run_full_pipeline.py` 的 `--log-dir` 保持现状，不在入口中使用。既有测试中 `tests/test_run_phase_bench.py`、`tests/test_aggregate_ceva_bench.py`、`tests/test_harvest_phase_results.py` 的默认调用断言保持不变，并新增覆盖新参数的用例。20261220 docx 作为只读输入记录 SHA-256，入口任何阶段都不写入它；`test-results/` 保持不入库。

### 4.3 功耗指标选择与定义
　　为解决“没有功耗参数”且“外部指标需少而公认”的问题，先按计算、访存、数据搬运、动态功耗、静态功耗与系统级能效六个维度系统列出候选，再收敛到 5 个对外主指标。对应需求 R5。计算维度候选为每 MAC 能耗与每层计算能耗，访存维度候选为片内每字节读写能耗与访存功耗，数据搬运维度候选为链路每字节能耗、通信功耗与主机编排放置开销，动态功耗候选为窗口平均动态功耗与分项动态功耗，静态功耗候选为漏电功率，系统级能效候选为每 token 能耗、每请求能耗、有效能效比、峰值算力利用率与每算子能耗；这些候选的原始活动量均来自 genesim 现有计数或轨迹，最终固定表 4 的 5 个对外主指标，动态功耗不单列为主指标，而由 `P_dyn = P_avg - P_static` 计算并在明细中拆成计算、访存、通信三项，其中主机编排作为通信项子项；随 `op_type` 聚合的明细保留在 `power_metrics.json` 的 `compute_detail`、`memory_detail` 与三项动态分项中，不逐层展开也不计入对外主指标数。明细粒度比较三种候选：只输出主指标、按 `op_type` 与 zone 聚合明细（本设计选）、逐层或逐算子明细；验证方法是用同一仿真结果比较 JSON 体积、计算耗时与按 R7 四要素回溯所需字段，推荐按 `op_type` 与 zone 聚合，因为逐层需要额外维护 `op_id` 到层的映射且体积随层数放大，逐算子不增加主指标可追溯性。5 个主指标的公式、单位、统计对象、提取点与来源见表 4，来源均取自需求文档调研确认的一手文献或标准。

表 4　对外 5 个功耗与能耗主指标

| 主指标 | 公式与单位 | 统计对象 | 提取点与系数 | 一手来源与适用范围 |
|---|---|---|---|---|
| 平均推理功耗 `P_avg` | `P_avg = E_total / T_window`，单位 W | 本次仿真推理窗口 `summary.total_time_s` 内被建模的全部组件，含 PIM 计算、片内访存、链路传输与主机编排，不含板级电源与散热 | `E_total` 由本模型分项求和；`T_window` 取 `summary.total_time_s` | 借用 MLPerf Inference 与 MLPerf Power 的系统平均功耗定义并改为模拟组件边界，Tschand 等，MLPerf Power，arXiv:2410.12032v2，2025；模拟值不称整机墙测功耗 |
| 静态功耗 `P_static` | `P_static = temperature_factor × voltage_static_factor × static_count_factor × Σ_i count_i × V_i × I_i`，单位 W；PIM 核心按 `V × I_leak`，DRAM 器件按 `V_dd × IDDQ + V_pp × IPP`（VDD 与 VPP 两条电源轨分开） | 被建模且实际放置执行的 SMPU 计算单元与对应的 PIM DRAM 器件，以及主机 CPU 在给定电压、工艺节点与温度下的漏电功耗 | SMPU 数量取 `pu_metrics` 中 `busy_time_s > 0` 的 PIM 张量核条目数，PIM 设备数取这些条目资源键 `PIM_TENSOR:<node>:<device>:<cluster>:<tensor>` 的去重设备数（基线 pp32 为 32 核与 4 台、pp4 为 4 核与 1 台、单颗为 1 核与 1 台），主机 CPU 数取配置 `system.num_cpus`；不按 `efficiency_metrics.compute.devices` 的全部 64 条目或 `system.num_pim_devices` 的 8 台计算；电压与电流系数取自 `conf/power_model_45nm_0p9v.yaml` | CMOS 静态功耗公式见 Rabaey 等，Digital Integrated Circuits 第 2 版，2003；DRAM 电流与电源状态定义见 JEDEC JESD79-5D_v1.41，2025-11；缺厂商漏电数值时按假设标注并做敏感性分析 |
| 每 token 能耗 `E_token` | `E_token = E_total / N_tokens`，单位 J/token；默认 `N_tokens = valid_prompt_tokens + generated_tokens`（有效输入 token 加输出 token），分母口径由配置 `token_denominator_policy` 选择，可选 `valid_input_plus_output`（默认）或 `processed_tokens` | 本次仿真处理的全部输入与输出 token；默认按有效输入与输出计，若改为 `processed_tokens`（含向补齐窗口对齐的执行行）须在配置与结果中显式声明 | `E_total` 同 `P_avg`；`valid_prompt_tokens` 取 `request_metrics[*].valid_prompt_length` 之和，`generated_tokens` 取 `batch_metrics.groups[*].generated_tokens` 之和；同时校验 `processed_tokens == prompt_tokens_processed + generated_tokens` 且在 window 中记录 `valid_prompt_tokens`、`prompt_tokens_processed` 与 `generated_tokens`；分母必须为正 | Wilhelm、Wittkopp、Kao，Beyond Test-Time Compute Strategies: Advocating Energy-per-Token in LLM Inference，EuroMLSys 2025，DOI 10.1145/3721146.3721953；分母统计对象写入配置与结果 |
| 每请求能耗 `E_req` | `E_req = E_total / N_completed_requests`，单位 J/request；closed batch 按每个请求计数 | 本次仿真完成的请求数，包含预填充与解码 | `N_completed_requests` 取 `summary.completed_requests` | MLPerf Inference 的 Energy Per Stream 与 MLPerf Power 的 energy per inference 定义，Tschand 等，arXiv:2410.12032v2；仅在同一批次与同一统计边界内比较 |
| 有效能效比 `η` | `η = Ops_useful / E_total`，单位 FLOP/J；另以 `η / 1e12` 给出 TOPS/W | 被建模系统在本次仿真中的有效运算量与总能量之比 | `Ops_useful` 取 `efficiency_metrics.compute.total_useful_flops` 并做非负有限检查；`E_total` 同上；不读取 `total_peak_flops_per_s` | Green500 以 GFlop/s/W 度量能效，top500.org/lists/green500/；TOPS/W 为加速器领域通用写法；必须使用经核对的 `Ops_useful`，不得直接使用 1024 倍偏差的峰值字段 |

　　5 个指标彼此不重复：`P_avg` 与 `P_static` 都是功率（W），前者为窗口平均总功耗、后者为漏电分量；`E_token`、`E_req` 是能量按 token 与请求归一化；`η` 是工作量按能量归一化。动态功耗由 `P_dyn = P_avg - P_static = E_dyn / T_window` 得到，明细拆为计算 `compute_j`、访存 `memory_j`、通信 `communication_j` 三项，其中 `communication_j = link_j + host_orchestration_j`，主机编排计入通信项内且不另列主指标，三项之和等于 `E_dyn`。若输入活动量缺字段则主指标不输出并直接报错，不静默降级。

### 4.4 功耗活动量提取与自底向上计算
　　抽取计价口径前先比较两条候选路径：按周期计价与按活动量计价。按周期计价只覆盖 PIM 本地的 `pim_trace_cycle_costs` 周期，既不包含链路传输、跨设备搬运与主机编排，也要把周期除以频率并乘电压平方才能变成功率，遇到 vendor phase 黑盒路径没有指令轨迹时更无法展开，且会与访存/通信分项重复计费；按活动量计价直接把有效 FLOP 数、片内读写字节、链路字节与忙碌时间、主机服务时长作为标准化活动量，分别乘带单位的公开能量系数，再与静态漏电按窗口相加，覆盖全部建模组件且每项可回溯到结果字段。因此本设计采用按活动量计价，按周期口径仅保留为原理说明与独立核对参照，不进入主公式。对应需求 R6。数据提取层由 `src/power_model.py` 的 `extract_activity(results, config, pim_traces_dir=None)` 负责，输入是调度器进程内交给 `main()` 的结果字典 `results`（`save_all_results()` 只把其中一部分写入 `summary.json`，`request_metrics`、`batch_metrics`、`pu_metrics`、`efficiency_metrics`、`memory_metrics`、`communication_metrics` 另写独立 JSON，`prompt_tokens` 与 `generated_tokens` 只在 `results` 顶层而不在 `summary.json`）、配置对象与 `pim_traces` 目录（只登记来源路径，不重复解析轨迹），统一做字段存在性、非负、有限值与守恒校验：从 `results` 顶层取 `total_time_s`、`processed_tokens`、`completed_requests`；从 `batch_metrics.groups[*].generated_tokens` 之和取 `generated_tokens`，从 `request_metrics[*].valid_prompt_length` 之和取 `valid_prompt_tokens`，校验 `results.prompt_tokens + generated_tokens == processed_tokens`（`results.prompt_tokens` 为补齐执行行口径），并按系数配置的 `token_denominator_policy` 得到 `tokens_denominator`（默认 `valid_prompt_tokens + generated_tokens`，可选 `processed_tokens`），时间、请求数与分母必须为正；从 `efficiency_metrics.compute.total_useful_flops` 取 `ops_useful`；从 `memory_metrics.total_memory_bytes` 减去 `host_orchestration_metrics.memory_bytes` 得到 PIM 访存字节 `pim_memory_bytes`（校验两者非负且 `total >= host - 容差`，主机 CPU 的 `memory_bytes` 实测可占总量的 0.93% 至 91.8%，其访存已由主机活跃功耗覆盖，不得再计入 PIM 访存能量），并把 `batch_metrics.groups[*].zone_bytes` 聚合为 weight、kv、activation 三桶且校验 `Σzone_bytes` 与 `Σdma_bytes` 相对误差不超过 1e-6；主机 CPU 算子没有 `zone_bytes`、调度器统一把它们归入 activation，因此 PIM 分桶取 `activation_pim = activation - host_memory_bytes`（校验非负，容差 1e-6），weight 与 kv 不变，三者之和与 `pim_memory_bytes` 相对误差不超过 1e-6；vendor phase 路径若 `zone_bytes` 全归 activation 则在结果中注明沿用调度器现有记账；从 `communication_metrics.total_bytes`、`total_transfer_time_s`、`total_queue_wait_time_s`、`links`、`ports` 取通信字节与忙碌时间，其中 `link_busy_time_s = Σ links[*].busy_time_s`（与 `total_transfer_time_s` 在 1e-6 相对误差内一致），`port_busy_time_s = Σ ports[*].busy_time_s` 单列作为端口半双工排队核对量，不把端口忙时当链路忙时；从 `host_orchestration_metrics` 取 `service_time_s` 与 `memory_bytes`（后者用于从总访存字节中扣除主机部分并登记核对，不另行计价，避免与主机服务时长重复）；从 `pu_metrics` 中 `busy_time_s > 0` 的 `PIM_TENSOR:<node>:<device>:<cluster>:<tensor>` 条目取活跃 PIM VPU 数与去重设备数，主机 CPU 数取 `config.get("system.num_cpus")`，频率取 `1000 / config.get("pim.clock_period_ns")` 并与系数文件 `frequency_mhz` 核对一致；从新增的 `power_activity` 取按 `op_type` 的 `executions`、`flops`、`data_bytes` 以及读写方向累计。缺失字段、负值、非有限数、分母非正、`zone` 字节不守恒均抛 `ValueError` 并指明字段名。读写方向拆分来自 `src/pim/pim_trace_loader.py` 新增的 `PIMTrace.estimate_activity_breakdown()`，它把 `LOADN`/`STOREN` 与 `LOAD`/`STORE` 的字节按嵌套循环展开累计为 `read_bytes` 与 `write_bytes`；静态形状相位路径由 `src/pim/pimir_trace.py` 的 `phase_cycle_breakdown()` 同步返回 `read_bytes`（各步 `in_bytes`）与 `write_bytes`（各步 `out_bytes` 与 `activation_bytes`），使非 vendor 泳道（含 fitted/closedbatch 的相位链）也能给出方向拆分，并在提取层核对 PIM 读写字节之和 `read_bytes + write_bytes == pim_memory_bytes`（相对误差 1e-6）。在 vendor phase 路径不执行轨迹时该拆分不可得，调度器只在 PIM 算子上累计方向字节：某 PIM 算子 `memory_bytes > 0` 且缺读写字面时，若该算子 `vendor_phase_cycles` 非空（vendor 分支条件）记全局 `memory_direction_split = "missing_vendor_phase"`，否则视为非 vendor 分支丢字段直接报错；主机 CPU 算子不参与方向拆分管账。存在非 vendor 缺字段或同一运行既缺方向又有可核对拆分时禁止混合，统一报错或按 vendor 缺失记 `null`；提取层在 `missing_vendor_phase` 时置 `memory_read_bytes`/`memory_write_bytes` 为 `null` 并改用统一访存能量系数 `pim_memory_bytes × e_sram_read_j_per_byte`，不凭经验补方向数据。漏电电流同样在缺失厂商值时标注为假设。

　　计算层由 `compute_power(activity, coefficients)` 负责，只做带量纲公式运算，不读文件、不写日志也不改配置。计算能量按算子类型分组，配置 `op_type_classes` 把 Llama 2 7B 的 `op_type` 映射为四类：`mac` 含 `GEMM`、`GEMV_SCORE`、`GEMV_CONTEXT`，按 2 FLOP 折算 1 次 MAC，`E_mac = (flops / 2) × mac_int8_j_per_mac`（GEMV_SCORE 的 `2*head_dim-1` 也按该式折算，误差不超过 0.4%，列为模型假设）；`vector_arith` 含 `VECTOR_ADD`、`VECTOR_MUL`、`ELEMENTWISE_ADD`、`ELEMENTWISE_MUL`、`QUANT`、`ROPE`、`MASK`、`RMSNORM`、`NORM`，`E_va = flops × vector_arith_int8_j_per_flop`；`vector_nonlinear` 含 `SOFTMAX`、`SILU`、`GELU`、`VECTOR_EXP`、`VECTOR_DIV`、`VECTOR_MAX`、`LUT`，`E_vn = flops × vector_nonlinear_int8_j_per_flop`；`data_move_only` 含 `MEM_COPY`、`RESHAPE`、`TRANSPOSE`、`CONCAT`、`SPLIT`、`GATHER`、`MODEL_INPUT`、`MODEL_OUTPUT`、`HOST`、`ALL_REDUCE`、`COLLECTIVE_RELAY`，计算能量记 0，其字节已进入访存项与通信项。未登记的 `op_type` 直接报错。访存能量为 `E_mem_raw = read_bytes × e_sram_read_j_per_byte + write_bytes × e_sram_write_j_per_byte`（PIM 读写字节），方向拆分为缺失时使用 `pim_memory_bytes × e_sram_read_j_per_byte`；按三个 PIM zone 字节比例给出 `weight_j`、`kv_j`、`activation_j` 追溯明细，三项之和等于 `E_mem`。通信能量为 `E_comm_raw = total_bytes × e_link_j_per_byte`，并输出 `link_busy_time_s`、`port_busy_time_s`、`link_effective_power_w = E_comm / link_busy_time_s` 作为核对量（`link_busy_time_s` 为 0 时 `link_effective_power_w` 记 `null`）。主机编排能量为 `E_host_raw = host_service_time_s × p_host_active_w`，并入动态通信项的子项。电压与工艺缩放统一在分项能量之后施加：`voltage_dynamic_factor = (voltage_v / voltage_ref_v) ** 2`、`voltage_static_factor = voltage_v / voltage_ref_v`、`process_dynamic_factor = (process_node_nm / process_node_ref_nm) ** 1`、`static_count_factor = (process_node_ref_nm / process_node_nm) ** 2`、`temperature_factor = 2 ** ((temperature_c - temperature_ref_c) / temperature_doubling_c)`；`E_compute = E_compute_raw × voltage_dynamic_factor × process_dynamic_factor`，`E_mem = E_mem_raw × voltage_dynamic_factor × process_dynamic_factor`，`E_comm = E_comm_raw × voltage_dynamic_factor × process_dynamic_factor`，`E_host = E_host_raw × voltage_dynamic_factor`（主机 CPU 不乘 PIM 工艺节点因子，列为假设）。静态功耗按 `P_static = temperature_factor × voltage_static_factor × static_count_factor × Σ_i count_i × V_i × I_i` 计算，其中 `count_i` 分别取自 `activity.pim_vpu_count`、`activity.pim_device_count` 与 `activity.host_cpu_count`；PIM 核心、PIM DRAM 与主机 CPU 三类器件的 `V_i` 与 `I_i` 全部来自系数配置，DRAM 的 `V_i × I_i` 按 `V_dd × IDDQ + V_pp × IPP` 计算（VDD 与 VPP 两条电源轨分别乘对应电流）。动态能量 `E_dyn = E_compute + E_mem + (E_comm + E_host)`，三项动态分项为 `compute_j = E_compute`、`memory_j = E_mem`、`communication_j = E_comm + E_host`（明细中 `communication_detail.link_j = E_comm`、`communication_detail.host_orchestration_j = E_host`）；静态能量 `E_static = P_static × T_window`，`E_total = E_static + E_dyn`，最后按表 4 公式得到 5 个主指标并校验 `E_total == E_static + E_dyn`、`E_dyn == compute_j + memory_j + communication_j`、`E_total == E_static + E_compute + E_mem + E_comm + E_host`、`P_avg == P_static + E_dyn / T_window`，容差 1e-9。`compute_power()` 同时调用 `compute_sensitivity(activity, coefficients)` 填充结果中的敏感性明细，敏感性计算复用同一套内部纯计算函数而不递归调用 `compute_power()`。

　　系数配置外置到新增文件 `conf/power_model_45nm_0p9v.yaml`，带 `schema_version: 1`、`coefficient_set_id`；`parameters` 中登记 `process_node_nm`、`process_node_ref_nm`、`voltage_v`、`voltage_ref_v`、`temperature_c`、`temperature_ref_c`、`temperature_doubling_c`、`frequency_mhz`、`token_denominator_policy` 等参数，`coefficients` 中登记每个能量系数，`scaling_rules`、`static_components`、`op_type_classes`、`sensitivity_axes` 分节登记缩放规则、器件、算子分类与敏感性轴；每个参数、系数与缩放规则的条目都含 `value`、`unit`、`range`、`origin`、`source`（`citation` 与 `locator`）与 `assumption` 字段。缺 `schema_version`、缺单位、缺来源字段、值超出 `range` 或单位不符合期望时 `load_coefficients()` 抛 `ValueError`。具体系数与来源见表 5，所有 `origin: assumption` 的取值必须在结果中作为假设列出并进入敏感性分析；实施时按来源条目核对原文页码/表号后填写，不能用博客或二手摘要替代。

表 5　默认系数配置与来源

| 系数或参数 | 默认值 | 单位 | 来源与性质 |
|---|---|---|---|
| `parameters` 工艺、电压、温度、频率与 token 分母口径 | `process_node_nm=45`、`process_node_ref_nm=45`、`voltage_v=0.9`、`voltage_ref_v=0.9`、`temperature_c=25`、`temperature_ref_c=25`、`temperature_doubling_c=10`、`frequency_mhz=750`、`token_denominator_policy=valid_input_plus_output`（可选 `processed_tokens`） | nm、V、摄氏度、MHz、枚举 | 45 nm 0.9 V 取自 Horowitz 参考条件，参考节点与参考电压取 45 nm 与 0.9 V 作为缩放基准（默认倍率 1），750 MHz 与 `conf/ceva_64core_4e.yaml` 的 `clock_period_ns=1.3333333333` 同源，默认温度与参考温度按室温 25 摄氏度设为工程假设并在结果中显式列出；token 分母默认按有效输入加输出计，`processed_tokens` 选项含补齐执行行 |
| `mac_int8_j_per_mac` | 2.3e-13 | J/MAC | 同上，8-bit int mult 0.2 pJ 加 8-bit int add 0.03 pJ 作为一次 MAC（乘加）的 45 nm 0.9 V 参考，列为假设，敏感性范围 1.5e-13 至 3.0e-13 |
| `vector_arith_int8_j_per_flop` | 3.0e-14 | J/FLOP | 同上，8-bit int add 0.03 pJ |
| `vector_nonlinear_int8_j_per_flop` | 2.0e-13 | J/FLOP | 同上，以 8-bit int mult 0.2 pJ 作非线性操作代理，列为假设并做敏感性分析 |
| `e_sram_read_j_per_byte` | 1.25e-12 | J/byte | 同上，32-bit SRAM read 5 pJ，按 4 字节一次访问折算 |
| `e_sram_write_j_per_byte` | 1.25e-12 | J/byte | 同上，写方向缺独立一手条目，保守沿用 32-bit SRAM read 5 pJ 作代理，列为假设 |
| `e_link_j_per_byte` | 1.6e-10 | J/byte | 同上，32-bit DRAM read 640 pJ 按 20 pJ/bit 折算；跨 SMPU 链路全经主机中转，按主机内存访问能量作上界代理，列为假设并用范围 1e-11 至 1.6e-10 做敏感性分析 |
| `p_host_active_w` | 5.0 | W | 缺目标主机实测功耗，工程假设，列入待确认，敏感性范围 1 至 20 W |
| `pim_core.leakage_current_a` 与 `pim_core.supply_v` | 0.05 与 0.9 | A 与 V | 缺 CEVA 漏电实测，按 45 nm 0.9 V 每颗 SMPU 的工程假设，列为假设，敏感性范围 0.01 至 0.2 A；供电电压为默认假设，待厂商确认 |
| `pim_dram.vdd_v` 与 `vpp_v` | 1.1 与 1.8 | V | DDR5 标称 VDD 与 VPP 电源轨，JEDEC JESD79-5D_v1.41，2025-11 |
| `pim_dram.iddq_ma` 与 `ipp_ma` | 20.0 与 40.0 | mA | JESD79-5D 定义 IDDQ（VDD 轨静态电流）与 IPP（VPP 轨电流），具体器件数值缺厂商数据手册，按工程假设，敏感性范围 5 至 200 mA |
| `host_cpu.supply_v` 与 `host_cpu.leakage_current_a` | 0.9 与 1.0 | V 与 A | 缺主机型号漏电数据，按 0.9 V 工程假设，敏感性范围 0.1 至 5 A，待确认 |
| `scaling_rules` | 电压：动态能量乘 `(V/V_ref)^2`、静态功耗乘 `(V/V_ref)^1`，其中 `V=voltage_v`、`V_ref=voltage_ref_v`；频率：时间窗口乘 `1/m`（`m=axis_frequency/frequency_mhz`）、动态能量不变、静态功耗乘 1；温度：静态功耗乘 `2^((T-T_ref)/temperature_doubling_c)`；工艺：PIM 动态能量（计算、访存、链路）乘 `(node/node_ref)^1`、静态功耗乘 `(node_ref/node)^2`，其中 `node=process_node_nm`、`node_ref=process_node_ref_nm`；主机编排能量只乘电压因子 | 无量纲 | 电压与动态功耗关系见 Rabaey 第 2 版，频率对单次操作能量的关系按 `E = C V^2`；温度与工艺缩放规则列为假设并做敏感性分析 |

　　轨迹方向拆分需要的现有轨迹解析在 `src/pim/pim_trace_loader.py` 的 `_eval_block_breakdown()`（483 行）中扩展：原有只累加 `total`、`memory` 与 `memory_bytes`，目标是在同一递归循环展开过程中按 `LOADN` 与带非零地址的 `LOAD` 累加 `read_bytes`、按 `STOREN` 与 `STORE` 累加 `write_bytes`，原方法为内部方法，同步更新 `estimate_cycle_breakdown()`、`estimate_total_cycles()` 与递归内层调用的解包点；`estimate_cycle_breakdown()` 的返回字典同步增加 `read_bytes`、`write_bytes`，并新增公开方法 `estimate_activity_breakdown(pu_config=None, strict=False)`，在 strict 模式下与 `estimate_cycle_breakdown()` 一样先调用 `_require_cycle_cost_coverage(pu_config)`，返回包含 `read_bytes`、`write_bytes`、`memory_bytes` 的字典。静态形状相位路径同样扩展：`src/pim/pimir_trace.py:1692` 的 `phase_cycle_breakdown()` 把各步 `in_bytes` 累计为 `read_bytes`、把 `out_bytes` 与 `activation_bytes` 累计为 `write_bytes` 并写入返回字典，使 fitted/closedbatch 相位链与运行时轨迹都能提供方向拆分。`src/vpu/vpu.py:387` 的 `PIMVPU.execute_profile()` 在静态相位与运行时轨迹两个非 vendor 分支透传这两个字段；运行时轨迹分支和 `memory_bytes` 一样按同一 `repetitions` 乘数放大 `read_bytes` 与 `write_bytes`，`_profile_result()` 增加可选透传。`src/scheduler/gene_sim_scheduler.py:12252` 的 `estimate_operator()` 在结果字典中允许并复制它们，执行循环在 `power.enabled` 为真时只对 PIM 算子（`isinstance(vpu, PIMVPU)`）累加 `memory_read_bytes`、`memory_write_bytes`，并用 `direction_split_complete` 标记 `memory_bytes > 0` 的 PIM 算子是否都带方向字段；主机 CPU 算子不参与方向拆分管账；PIM 算子缺方向字段且 `op.vendor_phase_cycles` 非空时写 `memory_direction_split: "missing_vendor_phase"` 并置读写字节约 `null`，非 vendor 分支缺字段（如静态相位或运行时轨迹漏字段）直接报错。调度器在 13243 行累计 `useful_flops_by_vpu` 的同一循环中，按 `op.op_type` 累计 `executions`、`flops`、`data_bytes`，在结果字典新增可选键 `power_activity`；配置未启用 `power` 时不累计也不写该键，原有测试与结果字段集合保持不变。关键代码对比如下：
```python
# 原有（_eval_block_breakdown 返回四元组，仅累计访存总量）
total, memory, memory_bytes, _ = self._eval_block_breakdown(0, costs)

# 目标（返回值增加读写拆分，新增活动量方法返回标准化字典）
total, memory, read_bytes, write_bytes, memory_bytes, _ = \
    self._eval_block_breakdown(0, costs)
...
def estimate_activity_breakdown(self, pu_config=None, strict=False) -> Dict[str, float]:
    if strict:
        self._require_cycle_cost_coverage(pu_config)
    costs = resolve_cycle_costs(pu_config, strict=strict)
    total, memory, read_bytes, write_bytes, memory_bytes, _ = \
        self._eval_block_breakdown(0, costs)
    return {"total_cycles": float(total), "memory_cycles": float(memory),
            "read_bytes": float(read_bytes), "write_bytes": float(write_bytes),
            "memory_bytes": float(memory_bytes)}
```
　　差异在于递归展开循环时同时把 `LOAD`/`LOADN` 与 `STORE`/`STOREN` 的字节分别记入 `read_bytes` 与 `write_bytes`，`memory_bytes` 仍为两者之和，原有周期定义不变；`estimate_cycle_breakdown()` 同步返回这两个字段，原有调用方只读其他键不受影响。调度器的累计在原有 `useful_flops` 统计旁增加活动量字典，方向字节只对 PIM 算子累计，主机 CPU 算子不参与方向拆分管账，PIM 算子按 `vendor_phase_cycles` 区分 vendor 缺失与非 vendor 丢字段，关键代码对比如下：
```python
# 原有
useful_flops = float(op.flops)
useful_flops_by_vpu[op.vpu_id] = useful_flops_by_vpu.get(op.vpu_id, 0.0) + useful_flops

# 目标
useful_flops = float(op.flops)
useful_flops_by_vpu[op.vpu_id] = useful_flops_by_vpu.get(op.vpu_id, 0.0) + useful_flops
if power_enabled:
    entry = op_type_activity.setdefault(
        op.op_type, {"executions": 0, "flops": 0.0, "data_bytes": 0.0})
    entry["executions"] += 1
    entry["flops"] += useful_flops
    entry["data_bytes"] += float(op.data_bytes)
if power_enabled and isinstance(self.vpu_map[op.vpu_id], PIMVPU):
    if "memory_read_bytes" in profile:
        memory_read_bytes += float(profile["memory_read_bytes"])
        memory_write_bytes += float(profile["memory_write_bytes"])
    elif float(profile["memory_bytes"]) > 0.0:
        if getattr(op, "vendor_phase_cycles", None):
            vendor_direction_missing = True
        else:
            raise ValueError(
                f"op{op.op_id}({op.op_type}) 缺读写方向字节，非 vendor 分支不得丢字段")
```
　　差异在于只有配置启用 `power.enabled` 时才写入 `op_type_activity`、`memory_read_bytes`、`memory_write_bytes` 与方向完整性标记并随结果落到 `power_activity.json`；方向字面只统计 PIM 算子，`vendor_direction_missing` 对应 `memory_direction_split: "missing_vendor_phase"`，其余非 vendor 缺字段直接报错；未启用时结果字典不出现 `power_activity`，既有性能字段与测试断言不变。

### 4.5 功耗结果落盘、摘要输出与一键入口收集
　　为解决“新增数值必须可见、可读、可追溯，且不破坏既有结果和性能数字”的问题，需要把计算结果写到结果目录、打印到终端与可读报告，并在既有结果文件之外保持字段集合不变。对应需求 R7。`src/power_model.py` 的报告层提供 `write_power_outputs(output_dir, power_result, coefficients)`：先写同目录临时文件再原子替换生成 `power_metrics.json` 与 `power_report.md`。`power_metrics.json` 包含 `schema_version`、`model_id`、`coefficient_file`（路径、SHA-256、`schema_version`、`process_node_nm`、`process_node_ref_nm`、`voltage_v`、`voltage_ref_v`、`temperature_c`、`frequency_mhz`、`token_denominator_policy`）、`window`（`total_time_s`、`valid_prompt_tokens`、`prompt_tokens_processed`、`generated_tokens`、`tokens_denominator`、`token_denominator_policy`、`requests`、分母统计口径与边界说明；默认 `tokens_denominator = valid_prompt_tokens + generated_tokens`，`prompt_tokens_processed` 记含补齐执行行的 prompt 数并与 `throughput_tokens_per_s` 同口径；策略为 `processed_tokens` 时分母取 `processed_tokens`）、`main_metrics`（恰好 5 个键 `P_avg`、`P_static`、`E_token`、`E_req`、`eta`，每项含 `value`、`unit`、`formula`、`statistical_object`、`sources`、`activity_fields`、`coefficient_ids`、`assumptions`、`uncertainty`，其中 `uncertainty` 取逐系数单独把 `range` 下界或上界代入（其余系数取默认值）所得该指标的最小与最大值）、`energy_breakdown`（`total_j`、`static_j`、`dynamic_j`，`dynamic` 下 `compute_j`、`memory_j`、`communication_j` 与 `communication_detail` 的 `link_j`、`host_orchestration_j`、`link_busy_time_s`、`port_busy_time_s`、`link_effective_power_w`，以及 `compute_detail`、`memory_detail`）、`activity`（全部输入字段、活跃 PIM VPU 与设备数、主机 CPU 数、`memory_total_bytes`/`host_memory_bytes`/`pim_memory_bytes`、PIM zone 分桶与来源文件）、`assumptions`、`missing_inputs`、`sensitivity` 与 `evidence_index`（逐数登记原始字段、公式、系数标识与引用）。`power_report.md` 用可读表格列出 5 个主指标、分项能量、活动量与系数来源、假设与敏感性摘要。`src/main.py:180` 的 `save_all_results()` 在结果字典含 `power_activity` 时新增写出 `power_activity.json`；`main()` 在 `save_all_results()` 之后按 `config.get("power.enabled")` 读取 `power.coefficients_file`（`resolve_coefficient_path(config, __file__)` 把相对路径解析到 genesim 仓库根，绝对路径原样使用），并调用提取、计算与报告写入，失败时打印原因并以非零退出。`src/main.py:859` 的 `format_summary()` 新增可选参数 `power_metrics`，传入时在摘要末尾追加 5 行“名称、数值、单位”文本，由 `print_summary()` 同时打印到终端，配置了 `output.log_file` 时也写入日志；`format_summary()` 未传 `power_metrics` 时保持旧输出逐字不变。主入口接入的关键代码对比如下：
```python
# 原有（main 尾部）
output_dir = Path(config.get("output.results_dir", "results"))
save_all_results(results, output_dir)
print_summary(results, model_ir=scheduler.model_ir, trace=scheduler.trace,
              config=config, vpus=vpus)

# 目标（main 尾部）
output_dir = Path(config.get("output.results_dir", "results"))
save_all_results(results, output_dir)
power_metrics = None
if config.get("power.enabled", False):
    try:
        coefficients = power_model.load_coefficients(
            power_model.resolve_coefficient_path(config, __file__))
        activity = power_model.extract_activity(
            results, config, config.get("output.pim_traces_dir", "pim_traces"))
        power_result = power_model.compute_power(activity, coefficients)
        power_model.write_power_outputs(output_dir, power_result, coefficients)
        power_metrics = power_result
    except (OSError, ValueError, KeyError) as exc:
        log_err(f"功耗计算失败：{exc}")
        return 1
print_summary(results, model_ir=scheduler.model_ir, trace=scheduler.trace,
              config=config, vpus=vpus, power_metrics=power_metrics)
```
　　差异在于配置启用功耗时在原有落盘之后追加系数加载、活动量提取、计算、原子写文件，并把结果传给摘要打印；未启用时不执行这段逻辑，`print_summary()` 行为与原来一致；任何功耗步骤失败时捕获异常并打印原因，返回非零退出码。`conf/ceva_64core_4e.yaml` 新增段：
```yaml
power:
  enabled: true
  coefficients_file: "conf/power_model_45nm_0p9v.yaml"
```
　　`power.coefficients_file` 相对路径按 genesim 仓库根解析，`write_scenario_conf()` 生成的场景配置与 `tune` 候选配置都会保留该段。`./run_all.sh` 末步运行 `./run.sh --config "$SCENARIO_CONF"` 时自动输出并在 `results/power_metrics.json`、`results/power_report.md` 落盘，终端标准输出与 `results/power_report.md` 中可读到 5 个指标数值（当前 CEVA 基础配置没有 `output.log_file`，不生成 `results/genesim.log`）。一键评测入口执行 `run_phase_bench.sh` 泳道时，每条泳道的仿真结果位于 `attempt-*/results/`，功耗文件随结果留在输出文件夹内并由 manifest 收录，不进入 `aggregate_ceva_bench.py` 的既有聚合字段。

### 4.6 独立重算、错误处理与敏感性验证
　　单靠实现代码自测不足以证明功耗数值合理，需要独立于正式计算的校验路径、错误输入测试、敏感性分析与公开量级对照。对应需求 R8。新增 `genesim/scripts/verify_power_model.py`（用法 `python scripts/verify_power_model.py <results_dir> --coefficients <yaml> [--rel-tol 1e-9] [--abs-tol 1e-12]`，`--coefficients` 缺省为 `conf/power_model_45nm_0p9v.yaml`，不一致时非零退出并打印差异表），它不导入 `src/power_model.py`，直接从结果目录读取 `summary.json`、`efficiency_metrics.json`、`memory_metrics.json`、`communication_metrics.json`、`batch_metrics.json`、`request_metrics.json`、`pu_metrics.json`、`power_activity.json`、`run_manifest.json`、`power_metrics.json` 与系数文件，按表 4 与表 5 的公式独立重算 5 个主指标与分项能量：活跃 PIM VPU 数与设备数用 `pu_metrics.json` 中 `busy_time_s > 0` 的 `PIM_TENSOR` 条目及其设备字段重算，`valid_prompt_tokens` 用 `request_metrics.json` 的 `valid_prompt_length` 求和、`generated_tokens` 用 `batch_metrics.json` 的 `groups[*].generated_tokens` 求和并按系数配置的 `token_denominator_policy` 独立求分母（`summary.json` 不含 `prompt_tokens`/`generated_tokens` 字段，`prompt_tokens_processed` 用 `summary.processed_tokens - generated_tokens` 核对），独立重算 `pim_memory_bytes = memory_metrics.total_memory_bytes - summary.host_orchestration_memory_bytes` 与 PIM zone 分桶（weight、kv 取 `batch_metrics.groups[*].zone_bytes` 之和，activation 再减 `host_orchestration_memory_bytes` 并校验非负），主机编排服务时长取 `summary.host_orchestration_service_time_s`，主机 CPU 数用 `run_manifest.json` 的 `resolved_config.system.num_cpus`，系数文件 SHA-256 与 `power_metrics.json` 登记值核对，再与 `power_metrics.json` 逐项比较，容差声明为相对误差 1e-9、绝对误差 1e-12。若 `power_activity.json` 标注方向拆分可用，则对 `pim_traces/` 的每条 `.pim_trace` 用 `pim_trace_loader` 公开接口重算 `read_bytes + write_bytes == memory_bytes`，并与 `power_activity.json` 聚合核对 `memory_read_bytes + memory_write_bytes == pim_memory_bytes`（相对误差 1e-6）；若标注 `missing_vendor_phase` 则核对读写字节约为 `null` 且访存能量按 `pim_memory_bytes` 的统一系数重算；无法从结果反推执行次数的部分明确标注为逐轨迹守恒核对；误差超限返回非零并打印差异表。敏感性分析由 `compute_sensitivity(activity, coefficients)` 完成，固定输出以下轴：频率倍率 0.5、0.75、1.0、1.25、1.5，电压倍率 0.9、0.95、1.0、1.05、1.1，温度 25、55、85 摄氏度，工艺节点 45、28、16 nm，静态缩放 0、0.5、1、2（对 `P_static` 乘该倍率，用于观察静态与动态占比），以及每个系数的 `range` 下界与上界。缩放口径与表 5 一致：频率倍率 `m=f/frequency_mhz` 把时间窗口改为 `T_window / m`、动态能量按活动量不变、静态能量随窗口同比例变化，依据 Rabaey 的 `E = C V^2` 与单次操作能量不随时钟变化；电压倍率 `v`（基准为 1.0）把动态能量乘 `v^2`、静态功耗乘 `v^1`；温度按 `2^((T-T_ref)/temperature_doubling_c)` 缩放；工艺节点 45、28、16 nm 以 `process_node_ref_nm=45` 为基准，PIM 动态能量（计算、访存、链路）按 `(node/node_ref)^1`、静态功耗按 `(node_ref/node)^2` 缩放，主机编排能量只按电压因子缩放。每个点给出 5 个主指标值与相对基线的百分比变化，写入 `power_metrics.json.sensitivity` 与 `power_report.md`；主指标的 `uncertainty` 区间取逐系数单独把 `range` 下界或上界代入（其余系数取默认值）所得该指标的最小与最大值，与敏感性明细使用同一批纯计算函数；独立重算超差时必须在实施记录说明原因。公开数据量级对照记录在实施阶段生成的 `genesim/docs/power-model-20261228.md`，引用 UPMEM 的 IEEE Access 2022 论文（Gómez-Luna 等，DOI 10.1109/ACCESS.2022.3174101）与 Green500、MLPerf Power 一手资料，逐项列出本模型的 `P_avg`、`P_static`、`E_token`、`E_req`、`eta` 计算值与来源可提供的公开量级区间，说明 UPMEM 与 CEVA 在架构、频率、位宽与负载上的条件差异，只做量级合理性检查，不冒充同条件实测。

## 五、改动汇总
　　本次改动涉及两个代码仓库，`flagos-pim-compiler` 修改 3 个既有脚本与 3 个测试文件，新增一键入口、编排器与核对矩阵 3 个脚本和 1 个测试文件；`genesim` 新增功耗模型、系数文件、验证脚本与测试，修改配置与配置校验、轨迹解析（指令轨迹与相位链）、VPU 剖析、调度器、主入口与 6 个测试文件；`flagOS-installers/FlagTree` 不修改。全部新增与修改均不改变既有默认调用的输出位置与性能字段含义，文件级改动清单见表 6。
### 5.1 文件级改动清单
表 6　文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
|---|---|---|---|---|
| `flagos-pim-compiler/scripts/bench_model.sh` | 修改 | `bench_root()` 支持 `CEVA_PHASE_ROOT` 覆盖 `phase` 根目录，未设置时行为不变 | 所有 phase 域泳道脚本 | P0 R2 R4 |
| `flagos-pim-compiler/scripts/run_phase_bench.sh` | 修改 | 覆盖根目录时向 `tune_pipeline.py`（含 `prepare_strategy_lane()` 首遍）、`tune_sweep.py`、策略泳道传 `--output-dir`；`CEVA_STATIC_STRICT=1` 时已有可读 sidecar 即按冻结输入跳过重导，缺失才失败 | 泳道调度、并行日志、策略导出 | P0 R2 R4 |
| `flagos-pim-compiler/scripts/aggregate_ceva_bench.py` | 修改 | `main()` 增加可选 `--roofline-out`，传给 `write_roofline_input()` | 聚合互证输入输出路径 | P1 R3 R4 |
| `flagos-pim-compiler/scripts/ceva_perf_eval_matrix.py` | 新增 | 保存 27 表矩阵、附录 B 阶段表、E1 至 E74 规则与 docx 校验函数 | 核对矩阵与测试 | P0 R1 |
| `flagos-pim-compiler/scripts/ceva_perf_eval.py` | 新增 | 预检、阶段执行、输出重定向环境、日志、manifest、轻量模式与失败处理 | 一键评测入口核心 | P0 R1 R2 R3 R4 |
| `flagos-pim-compiler/scripts/run_ceva_perf_eval.sh` | 新增 | 激活环境、设置 PATH、转发参数到编排器 | 一键评测命令入口 | P0 R1 |
| `flagos-pim-compiler/tests/test_run_ceva_perf_eval.py` | 新增 | 矩阵完整性、入口参数、输出归集、清单校验、重复执行与失败注入测试 | 新特性定向测试 | P0 R1 R2 R3 R4 |
| `flagos-pim-compiler/tests/test_run_phase_bench.py` | 修改 | 增补 `CEVA_PHASE_ROOT` 重定向与默认行为不变用例 | 泳道重定向测试 | P0 R2 R4 |
| `flagos-pim-compiler/tests/test_aggregate_ceva_bench.py` | 修改 | 增补 `--roofline-out` 用例与默认回退用例 | 互证输入路径测试 | P1 R3 R4 |
| `flagos-pim-compiler/tests/test_harvest_phase_results.py` | 修改 | 增补外部 `--root` 加 `-o <out>` 的产物路径与读数一致性用例 | 轻量模式汇总测试 | P1 R3 |
| `genesim/conf/power_model_45nm_0p9v.yaml` | 新增 | 带版本、单位、范围、来源与假设的系数配置、算子分类与敏感性轴 | 功耗模型配置输入 | P0 R5 R6 R8 |
| `genesim/conf/ceva_64core_4e.yaml` | 修改 | 新增 `power.enabled` 与 `power.coefficients_file` 段 | CEVA 默认仿真 | P0 R6 R7 |
| `genesim/src/config_loader.py` | 修改 | 校验 `power` 段结构，`enabled` 为真时要求非空字符串 `coefficients_file` | 配置装载 | P0 R6 |
| `genesim/src/power_model.py` | 新增 | 系数装载校验、活动量提取、功耗计算、敏感性、JSON 与报告输出 | 功耗计算核心 | P0 R5 R6 R7 R8 |
| `genesim/src/pim/pim_trace_loader.py` | 修改 | `_eval_block_breakdown()` 增加读写字节累计，`estimate_cycle_breakdown()` 返回读写字段，新增 `estimate_activity_breakdown()` | 轨迹解析与读写拆分 | P0 R6 |
| `genesim/src/pim/pimir_trace.py` | 修改 | `phase_cycle_breakdown()` 返回 `read_bytes`（各步 `in_bytes`）与 `write_bytes`（各步 `out_bytes` 与 `activation_bytes`） | 静态相位链方向统计 | P0 R6 |
| `genesim/src/vpu/vpu.py` | 修改 | `PIMVPU.execute_profile()` 在静态相位与运行时轨迹两分支透传读写字节，运行时分支按 `repetitions` 放大 | 算子执行剖面 | P0 R6 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 启用功耗时累计按算子类型活动量与读写字节，结果带可选 `power_activity` | 仿真执行与结果组装 | P0 R6 R7 |
| `genesim/src/main.py` | 修改 | 写 `power_activity.json`，调用功耗模块写结果与报告，摘要打印 5 个指标 | 仿真落盘与摘要 | P0 R7 |
| `genesim/scripts/verify_power_model.py` | 新增 | 独立重算 5 个主指标与分项并比较差异（含 PIM/主机访存口径与命令行接口） | 功耗验证 | P1 R8 |
| `genesim/tests/sim/test_power_model.py` | 新增 | 手算、单位、守恒、系数校验、主机内存扣除、错误输入、敏感性、输出文件与摘要测试 | 新增功耗定向测试 | P0 R5 R6 R7 R8 |
| `genesim/tests/sim/test_verify_power_model.py` | 新增 | 独立重算一致性与篡改检测测试 | 独立重算测试 | P1 R8 |
| `genesim/tests/sim/test_pipeline_execution.py` | 修改 | 增补启用与关闭 `power` 时调度结果的 `power_activity` 键集合、主机算子不计方向与累计值用例 | 调度活动量测试 | P0 R6 |
| `genesim/tests/sim/test_pim_trace_loader.py` | 修改 | 增补循环展开读写字节、部署位宽折算、`estimate_cycle_breakdown()` 与 `estimate_activity_breakdown()` 新字段用例 | 轨迹方向统计测试 | P0 R6 |
| `genesim/tests/sim/test_pimir_trace.py` | 修改 | 增补 `phase_cycle_breakdown()` 读写字节累计与总量守恒用例 | 相位链方向统计测试 | P0 R6 |
| `genesim/tests/sim/test_config_loader.py` | 修改 | 增补 `power` 段合法与非法结构用例 | 配置校验测试 | P0 R6 |
| `genesim/tests/sim/test_vpu.py` | 修改 | 增补 `execute_profile()` 静态相位/运行时轨迹读写字节透传、`repetitions` 放大与 vendor 分支缺方向字段用例 | VPU 剖面测试 | P0 R6 |
| `genesim/tests/sim/test_main.py` | 修改 | 增补带功耗摘要输出与 `power_activity.json` 落盘用例 | 摘要与落盘测试 | P0 R7 |
| `genesim/docs/power-model-20261228.md` | 新增 | 记录系数来源核对、敏感性结果与公开数据量级对照 | 验证证据 | P1 R8 |

### 5.2 新增或修改的数据结构
　　`src/power_model.py` 定义四个冻结数据类，字段与语义如下：`PowerCoefficients` 含 `schema_version: int`、`coefficient_set_id: str`、`parameters: Mapping[str, Coefficient]`（工艺、电压、温度、频率与 token 分母口径等参数记录，保留单位、范围、来源与假设字段）、`process_node_nm: float`、`process_node_ref_nm: float`、`voltage_v: float`、`voltage_ref_v: float`、`temperature_c: float`、`temperature_ref_c: float`、`temperature_doubling_c: float`、`frequency_mhz: float`、`token_denominator_policy: str`（上述标量为从 `parameters` 取值的访问属性）、`coefficients: Mapping[str, Coefficient]`、`scaling: Mapping[str, Coefficient]`（每条缩放规则一条带元数据的记录，值为指数）、`op_type_classes: Mapping[str, str]`、`static_components: Mapping[str, Mapping[str, str]]`（组件到系数 id 的引用，如 `pim_dram.vdd_v` 指向 `coefficients` 中的条目）、`sensitivity_axes: Mapping[str, list[float]]`、`source_path: Path`、`sha256: str`；`Coefficient` 含 `value: float`、`unit: str`、`value_range: tuple[float, float]`、`origin: str`、`citation: str`、`locator: str`、`assumption: str`；`MetricResult` 含 `value: float`、`unit: str`、`formula: str`、`statistical_object: str`、`sources: list[str]`、`activity_fields: list[str]`、`coefficient_ids: list[str]`、`assumptions: list[str]`、`uncertainty: tuple[float, float]`。`PowerActivity` 含 `total_time_s`、`processed_tokens`、`valid_prompt_tokens`、`generated_tokens`、`tokens_denominator`、`token_denominator_policy`、`completed_requests`、`ops_useful_flops`、`memory_total_bytes`（`memory_metrics.total_memory_bytes` 原值，含主机字节）、`host_memory_bytes`（`host_orchestration_metrics.memory_bytes`）、`pim_memory_bytes`（`memory_total_bytes - host_memory_bytes`）、`memory_read_bytes: Optional[float]`、`memory_write_bytes: Optional[float]`、`memory_direction_split: str`（`complete` 或 `missing_vendor_phase`）、`memory_zone_bytes: Mapping[str, float]`（PIM 的 weight/kv/activation 分桶，activation 已扣主机字节）、`communication_total_bytes`、`communication_transfer_time_s`、`communication_queue_wait_time_s`、`link_busy_time_s`、`port_busy_time_s`、`host_orchestration_service_time_s`、`op_type_activity: Mapping[str, Mapping[str, float]]`、`pim_vpu_count: int`（`pu_metrics` 活跃 PIM 张量核数）、`pim_device_count: int`（活跃设备去重数）、`host_cpu_count: int`（配置 `system.num_cpus`）、`frequency_mhz: float`。`PowerResult` 含 `main_metrics: Mapping[str, MetricResult]`（固定 5 键）、`energy_breakdown: Mapping[str, Any]`、`activity: PowerActivity`、`coefficients: PowerCoefficients`、`assumptions: list[str]`、`missing_inputs: list[str]`、`sensitivity: list[dict]`。`power_activity.json` 为调度器结果中 `power_activity` 的原样落盘，含 `op_type_activity`、`memory_read_bytes`、`memory_write_bytes`、`memory_direction_split` 与方向完整性标记（仅 PIM 算子参与累计；vendor 路径缺方向时读写字节约为 `null` 并标明 `missing_vendor_phase`）。配置 `power.enabled` 默认不存在即 `False`，等价于改动前不计算不写文件不打印；`--mode` 默认 `full`；`--static-mode` 默认 `auto` 且未指定时若冻结输入全部通过校验按 `reuse` 执行，等价于既有报告链路输入可用时的默认复用，否则失败而非静默重跑；`--allow-overwrite` 默认 `False`；`manifest.json` 的 `files` 默认枚举目录内除自身外所有常规文件并标记来源，保证清单覆盖完整。
### 5.3 接口变更
　　新增命令行 `scripts/run_ceva_perf_eval.sh --output-dir DIR [--mode full|light] [--static-mode auto|reuse|regenerate] [--reuse-results DIR] [--allow-overwrite] [--jobs N] [--lanes STAGE,...]`，旧脚本调用方式全部保留。新增环境变量 `CEVA_PHASE_ROOT` 与 `CEVA_STATIC_STRICT`，仅在显式设置时生效。`scripts/aggregate_ceva_bench.py` 新增可选 `--roofline-out`，缺省为 `<root>/roofline_sweep_input.jsonl`，与旧行为一致。`genesim/src/main.py` 的 `format_summary()` 与 `print_summary()` 新增可选关键字参数 `power_metrics=None`，旧调用不变；`save_all_results()` 签名不变，仅在结果含 `power_activity` 时多写一个文件。`PIMVPU.execute_profile()` 返回字典新增可选 `memory_read_bytes`、`memory_write_bytes`（静态相位与运行时轨迹分支均透传，后者与 `memory_bytes` 同乘 `repetitions`；vendor 分支不提供这两个键、由调度器按 `vendor_phase_cycles` 识别），旧消费方忽略未识别键；`estimate_cycle_breakdown()` 与 `pimir_trace.phase_cycle_breakdown()` 的返回字典分别新增这两个字段。`PIMTrace` 新增 `estimate_activity_breakdown()`，`_eval_block_breakdown()` 为内部方法，改动返回元组会增加内部调用点同步；`estimate_activity_breakdown()` 在 strict 模式下先执行 `_require_cycle_cost_coverage()`。`src/power_model.py` 暴露 `load_coefficients(path) -> PowerCoefficients`、`resolve_coefficient_path(config, caller_file) -> Path`、`extract_activity(results, config, pim_traces_dir=None) -> PowerActivity`、`compute_power(activity, coefficients) -> PowerResult`、`compute_sensitivity(activity, coefficients) -> list[dict]`、`write_power_outputs(output_dir, result, coefficients) -> tuple[Path, Path]` 与 `format_power_lines(result) -> list[str]`。`genesim/scripts/verify_power_model.py` 新增命令行 `python scripts/verify_power_model.py <results_dir> --coefficients <yaml> [--rel-tol 1e-9] [--abs-tol 1e-12]`，缺省系数文件为 `conf/power_model_45nm_0p9v.yaml`。编排器在调用泳道阶段时显式设置 `CEVA_PHASE_ROOT` 与复用模式下的 `CEVA_STATIC_STRICT=1`，并把这两个变量与 `JOBS`、`DISPATCH_GAP` 摘要写入 manifest；未设置时各脚本保持旧行为。

## 六、实施计划
### 6.1 阶段划分与依赖
　　实施分四段：第一段完成 `flagos-pim-compiler` 的输出重定向与聚合参数（任务 T1、T2），同时可并行完成 `genesim` 配置与轨迹解析（T5、T6）；第二段完成两个仓库的核心模块（T3 编排器与矩阵、T7 调度活动量、T8 功耗模型与主入口），各自依赖本仓前序任务；第三段完成独立验证脚本与测试（T4、T9），并更新验证记录（T10）；第四段执行收尾全量回归与 `./run_all.sh` 验收（T11）。每个阶段先跑新增定向测试，通过后再进入下一阶段。
### 6.2 任务拆分与并行化分析
　　任务单元、依赖与合并顺序分别见表 7 与表 8。
表 7　任务单元清单与依赖

| 单元 | 仓库 | 文件与改动点 | 依赖 | 共享串行约束 |
|---|---|---|---|---|
| T1 | flagos | `scripts/bench_model.sh` 的 `bench_root()`、`scripts/run_phase_bench.sh` 的输出参数透传、`tests/test_run_phase_bench.py` | 无 | 单独写 `bench_model.sh`、`run_phase_bench.sh` |
| T2 | flagos | `scripts/aggregate_ceva_bench.py` 的 `main()` 与 `write_roofline_input()`、`tests/test_aggregate_ceva_bench.py` | 无 | 单独写 `aggregate_ceva_bench.py` |
| T3 | flagos | 新增 `scripts/ceva_perf_eval_matrix.py`、`scripts/ceva_perf_eval.py`、`scripts/run_ceva_perf_eval.sh` | T1、T2 | 新文件互不重叠 |
| T4 | flagos | 新增 `tests/test_run_ceva_perf_eval.py`、修改 `tests/test_harvest_phase_results.py` | T3 | 单独写测试文件 |
| T5 | genesim | 新增 `conf/power_model_45nm_0p9v.yaml`、`conf/ceva_64core_4e.yaml` 的 `power` 段、`src/config_loader.py` 校验、`tests/sim/test_config_loader.py` | 无 | 单独写配置与 config_loader |
| T6 | genesim | `src/pim/pim_trace_loader.py`、`src/pim/pimir_trace.py`、`src/vpu/vpu.py`、`tests/sim/test_pim_trace_loader.py`、`tests/sim/test_pimir_trace.py`、`tests/sim/test_vpu.py` | 无 | 单独写轨迹解析、相位链与 vpu.py |
| T7 | genesim | `src/scheduler/gene_sim_scheduler.py` 的 `power_activity` 累计、`tests/sim/test_pipeline_execution.py` 或新增调度用例 | T5、T6 | 单独写 scheduler |
| T8 | genesim | 新增 `src/power_model.py`、`src/main.py` 接入、`tests/sim/test_power_model.py`、`tests/sim/test_main.py` | T5、T7 | 单独写 power_model 与 main.py |
| T9 | genesim | 新增 `scripts/verify_power_model.py`、`tests/sim/test_verify_power_model.py`、`docs/power-model-20261228.md` | T8 | 单独写验证脚本与文档 |
| T10 | 两仓 | 定向测试补全与 `tests/` 收集检查 | T4、T9 | 只改测试 |
| T11 | 两仓 | 收尾全量回归、端到端与 `./run_all.sh` 验收 | T10 | 只读运行 |

　　依赖有向无环图可写为：T1→T3，T2→T3，T3→T4，T5→T7，T6→T7，T5→T8，T7→T8，T8→T9，T4→T10，T9→T10，T10→T11；其中 T1、T2、T5、T6 四个单元无依赖可并行。共享可变状态检测结论：T1 写 `bench_model.sh` 与 `run_phase_bench.sh`，T2 写 `aggregate_ceva_bench.py`，两者文件不同；T5 与 T6 在 genesim 写不同文件；T6 写 `vpu.py` 与 `pimir_trace.py` 而 T7 不写这两个文件，T7 依赖 T6 的字段接口；T8 写 `src/main.py` 与新建 `src/power_model.py`，与 T7 的 `gene_sim_scheduler.py` 不同文件。唯一接口共享点是 T6→T7 的 `execute_profile()` 可选字段与 T5→T7/T8 的 `power.enabled` 配置与系数文件，因此 T7、T8 必须等对应接口单元完成后串行合并；其余可并行后按 DAG 拓扑序合并。

表 8　合并顺序与回归级别

| 合并点 | 合并内容 | 回归级别 |
|---|---|---|
| M1 | T1、T2 分别合并后各跑对应定向测试 | L0 |
| M2 | T5、T6 合并后跑 `tests/sim/test_config_loader.py`、`tests/sim/test_pim_trace_loader.py`、`tests/sim/test_vpu.py` 定向测试 | L0 |
| M3 | T7、T8 合并后跑 `tests/sim/test_power_model.py`、`tests/sim/test_main.py` 与现有调度测试 | L0 |
| M4 | T3、T4 合并后跑 `tests/test_run_ceva_perf_eval.py` 与 flagos 快速回归 | L1 |
| M5 | T9、T10 合并后跑 genesim `./run.sh --test` 与 flagos 快速回归 | L1 |
| M6 | T11 全部完成后执行 7B 全量、端到端、一键轻量与全量验收 | L1 加收尾 |

### 6.3 每阶段的回归门槛
　　L0 门槛为每个单元新增或修改的定向测试全部通过，且没有改动业务代码路径外的文件；L1 门槛为 `flagos-pim-compiler` 的 `python -m pytest tests/ -q -k "not llama2_7b"` 零失败、`genesim` 的 `./run.sh --test` 零失败、一键轻量模式在空目录复跑两次且 `aggregate.json` 的基线核心 `lane` 字段与既有值一致。收尾门槛在 L1 基础上执行 `python -m pytest tests/ -q -k "llama2_7b"`、`python scripts/run_full_pipeline.py --num-stages 4`、`genesim ./run_all.sh`，并确认 20261220 docx 校验和不变、FlagTree 无改动、`test-results/` 未入库。

## 七、验证与测试方案
　　验证分四层：单元测试覆盖矩阵解析、输出重定向参数、清单、功耗公式手算与错误输入；集成验证覆盖一键轻量模式在空目录的运行、日志与文件归集、两次复跑与既有聚合一致、失败注入；兼容验证覆盖旧脚本默认调用与既有测试；端到端验证覆盖 `genesim` 的 `./run_all.sh` 输出 5 个功耗数值与收尾长跑命令。迭代阶段只执行定向测试与快速回归，全部实现完成后才执行收尾全量命令。
### 7.1 单元测试清单
　　各模块单元测试用例与预期结果见表 9。
表 9　单元测试清单

| 测试文件 | 用例名与操作步骤 | 预期结果 |
|---|---|---|
| `tests/test_run_ceva_perf_eval.py` | `test_report_matrix_covers_all_tables_and_commands`：调用 `check_report_matrix(docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx)` | 返回空列表；27 张表号、附录 B 每条命令、E1 至 E74 全部有映射；矩阵中脚本路径存在 |
| 同上 | `test_output_dir_required_and_nonempty_rejected`：不带 `--output-dir` 与对非空目录不带 `--allow-overwrite` 分别执行入口 | 均非零退出并打印明确提示，不产生新文件 |
| 同上 | `test_light_mode_collects_all_artifacts`：用临时替身仓库与桩 `python`、一个含最小成功泳道、容量拒绝泳道、缺失登记泳道与容量表的 `--reuse-results` 目录，执行 `--mode light --reuse-results ... --output-dir <tmp>` | 退出码 0；`logs/`、`ceva-phase-bench/matrix.md`、`aggregate.json`、`roofline_sweep_input.jsonl`、`dimm_roofline.md`、`roofline.md`、7 份容量表与 `manifest.json` 均在输出目录；manifest `files` 覆盖目录内除自身外全部文件且 SHA-256 可复算；容量拒绝泳道不进成功汇总且登记为 `capacity_rejected` 外部输入，缺失的 `pp2-fitted-64-out256` 登记为 `missing_external_input` |
| 同上 | `test_failure_injection_records_failed_stage`：让桩 `python` 在汇总阶段返回非零 | 入口非零退出；失败前日志保留；`manifest.json` 的 `result.status` 为 `failed` 且 `failed_stage`、`failed_exit_code` 正确；无成功清单 |
| 同上 | `test_missing_static_input_fails_fast`：把 `paths.json` 指向缺少 sidecar 或轨迹的路径运行预检 | 非零退出，错误列出缺失文件，`stages` 为空 |
| 同上 | `test_two_runs_have_identical_core_lane_fields`：同一替身目录分别输出到两个空目录，按 manifest `non_reproducible_fields` 规则比较 `aggregate.json` 的 `lane` 字段 | 核心字段逐项相等，输出目录时间戳与 attempt 名差异被规则忽略 |
| `tests/test_run_phase_bench.py` | `test_phase_root_override_redirects_lanes_and_logs`：设置 `CEVA_PHASE_ROOT=<tmp>/root` 运行桩 `python` | 调用参数包含 `--output-dir <tmp>/root/<泳道>`，并行日志写到 `<tmp>/root/_logs/...`；不设置环境变量时调用参数与原来逐项相同 |
| 同上 | `test_static_strict_reuses_sidecar_and_regenerate_redirects_compile`：分别在复用与 regenerate 场景运行桩 `python` | `CEVA_STATIC_STRICT=1` 时已有可读 sidecar 不触发首遍 tune/导出且不写 `genesim/models/`；缺失 sidecar 时非零退出并列出路径；regenerate 时首遍 tune 收到 `--output-dir <tmp>/root/<泳道>` |
| `tests/test_aggregate_ceva_bench.py` | `test_roofline_out_override` 与 `test_default_roofline_location`：分别传与不传 `--roofline-out` | 传入时文件写到指定外部路径且根目录不新增；不传时仍写到 `<root>/roofline_sweep_input.jsonl` |
| `tests/test_harvest_phase_results.py` | `test_external_root_with_output_file`：`--root` 指向外部临时根、`-o` 指向输出目录 | 输出文件生成在指定路径，表格字段与既有收割定义一致 |
| `genesim/tests/sim/test_power_model.py` | `test_hand_computed_metrics`：用固定活动量与系数构造合成案例手算 5 个主指标 | 逐位或按 1e-9 容差等于手算值，单位分别为 W、W、J/token、J/request、FLOP/J |
| 同上 | `test_dynamic_static_conservation`：对合成结果检查分项与总量守恒 | `E_total == E_static + E_dyn`、`E_dyn == compute_j + memory_j + communication_j`、`E_total == E_static + E_compute + E_mem + E_comm + E_host`、`P_avg == P_static + E_dyn / T` 在 1e-9 内成立；`main_metrics` 恰好 5 个键 |
| 同上 | `test_static_power_uses_active_placements`：构造含 64 个创建 VPU 但仅 32 个活跃 PIM 核（覆盖 4 台设备）的合成结果，另构造 1 核 1 台的单颗结果 | `pim_vpu_count`、`pim_device_count` 分别取 `pu_metrics` 活跃条目与去重设备数，`P_static` 只按活跃核与活跃设备计，不随工厂创建的 64 个 VPU 变化 |
| 同上 | `test_host_memory_excluded_from_pim_memory`：构造 `memory_metrics.total_memory_bytes` 含主机 CPU 字节、`host_orchestration.memory_bytes > 0` 且 activation zone 含主机字节的合成结果，分别覆盖方向拆分可用与 vendor 缺失两分支 | `pim_memory_bytes == total - host`；方向拆分可用时 `read_bytes + write_bytes == pim_memory_bytes`；缺失时按 `pim_memory_bytes` 统一系数计费；`memory_detail` 三项之和等于 `E_mem`，主机字节不进入 PIM 访存能量 |
| 同上 | `test_error_inputs_rejected`：分别删去 `total_time_s`、把字节改为负值、把 FLOP 改为 `nan`、把系数单位改为 `"J"`、删去 `schema_version`、把 `token_denominator_policy` 改为未知值或把分母改为非正数后执行计算或装载 | 每种情形都抛 `ValueError`，消息含出错字段名或系数名，不输出数值 |
| 同上 | `test_real_coefficient_file_schema`：装载 `conf/power_model_45nm_0p9v.yaml` | `schema_version == 1`，`parameters`、`coefficients`、`scaling` 每条记录都有非空单位、范围、来源引用与位置（`static_components` 引用的系数 id 均存在），包含 `mac_int8_j_per_mac`、`host_cpu.supply_v`、`voltage_ref_v`、`process_node_ref_nm` 与 `token_denominator_policy`，算子类别覆盖 Llama 2 7B 全部 `op_type` |
| 同上 | `test_sensitivity_axes_cover_required_parameters`：调用 `compute_sensitivity()` | 输出包含频率、电压、温度、工艺节点、静态缩放与各系数上下界；仅含有限值；基线点与主结果一致 |
| 同上 | `test_power_outputs_written_atomically_and_summary_lines`：调用 `write_power_outputs()` 与 `format_summary(..., power_metrics=...)` | 目录出现 `power_metrics.json` 与 `power_report.md`，无残留临时文件；重复写内容一致；摘要含 5 个名称、数值和单位；未传参数时旧摘要文本不变 |
| `genesim/tests/sim/test_pim_trace_loader.py` | `test_activity_breakdown_splits_read_and_write_bytes`：构造含循环的 LOADN、STOREN、LOAD、STORE 轨迹 | `read_bytes + write_bytes == memory_bytes`，循环倍数生效，部署位宽折算后字节与手算一致；`estimate_cycle_breakdown()` 与 `estimate_activity_breakdown()` 同时返回这两个字段，strict 模式缺周期表项时抛 `ValueError` |
| `genesim/tests/sim/test_pimir_trace.py` | `test_phase_cycle_breakdown_splits_read_and_write_bytes`：构造含多相位搬运与写回的相位程序 | `read_bytes` 等于各步 `in_bytes` 之和，`write_bytes` 等于 `out_bytes` 与 `activation_bytes` 之和，`read_bytes + write_bytes == memory_bytes` |
| `genesim/tests/sim/test_vpu.py` | `test_execute_profile_propagates_direction_bytes`：分别用静态相位轨迹、运行时轨迹（含 `repetitions` 放大）与 vendor 相位构造 `PIMVPU.execute_profile()` | 两个非 vendor 分支返回 `read_bytes`/`write_bytes` 且运行时分支与 `memory_bytes` 同乘 `repetitions`；vendor 分支保留 `memory_bytes` 且不伪造方向字段；原有 `memory_bytes`/时延断言不变 |
| `genesim/tests/sim/test_pipeline_execution.py` | `test_power_activity_records_pim_only_and_marks_vendor_missing`：构造含 PIM 算子与主机 CPU 算子的流水仿真，分别覆盖 `power.enabled` 开/关、方向完整、vendor PIM 缺方向与非 vendor PIM 缺方向 | 关闭时不出现 `power_activity` 键；开启时主机 CPU 算子的 `memory_bytes > 0` 不触发非 vendor 缺字段错误，PIM 读写字节按算子累计；vendor 缺方向记 `missing_vendor_phase` 且读写字节约为 `null`；非 vendor PIM 缺方向抛 `ValueError` |
| `genesim/tests/sim/test_main.py` | `test_power_activity_file_written_only_when_present` 与 `test_power_summary_included` | 有 `power_activity` 时写出 `power_activity.json`；无该键时不新增文件；带功耗摘要时出现 5 行指标 |
| `genesim/tests/sim/test_config_loader.py` | `test_power_section_validation`：合法与非法 `power` 段各一组 | 合法配置通过；`enabled` 非布尔、缺 `coefficients_file` 或路径为空时被拒绝 |
| `genesim/tests/sim/test_verify_power_model.py` | `test_independent_recompute_matches` 与 `test_tamper_detected`：生成含 `pu_metrics.json`、`request_metrics.json`、`memory_metrics.json`（含主机字节）等输入文件的完整合成结果目录，按 CLI `python scripts/verify_power_model.py <dir> --coefficients <yaml>` 运行验证脚本，再篡改 `power_metrics.json` 中一个值重跑 | 首次退出 0 且差异为零（独立重算按 PIM 访存字节）；篡改后非零退出并列出差异项 |
### 7.2 集成验证
　　迭代期集成在新建临时目录执行一键轻量模式两次：第一次 `bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light1 --mode light --reuse-results test-results/ceva-phase-bench`，第二次换 `/tmp/ceva-perf-eval-light2`（两个目录必须不存在或为空）；核对两个输出目录的 `manifest.json` 文件清单与 SHA-256 可复算、日志包含各阶段命令行与退出码、`aggregate.json` 的基线 `lane` 字段与既有 `test-results/ceva-phase-bench/aggregate.json` 中 `total_time_s` 60.868489、`throughput_tokens_per_s` 336.463089、`throughput_output_tokens_per_s` 67.292618 等一致，容量拒绝的三条泳道按 `capacity_rejected` 登记且不要求成功读数，现有目录中缺失的 `pp2-fitted-64-out256` 按 `missing_external_input` 登记且不计入成功汇总；若复用目录中含泳道 `power_metrics.json`，同时核对两次输出读取到的 5 个功耗主指标一致（忽略时间戳与 attempt 目录名），并把它们的路径与 SHA-256 记入 `external_inputs`；输出目录外 `git status --porcelain` 无新增或修改；再以缺失输入与失败注入各跑一次确认非零退出与失败清单。`genesim` 迭代期执行 `./run.sh --test power_model`、`./run.sh --test verify_power_model`、`./run.sh --test main` 与 `./run.sh --test vpu`，新增测试文件按现有 `tests/sim/` 习惯写为可直接运行的 `unittest` 文件（末尾 `if __name__ == "__main__": unittest.main()`），以便 `./run.sh --test` 与单文件目标都能真正执行；全部通过后收尾执行 `./run.sh --test`、`./run_all.sh` 与 `uv run python scripts/verify_power_model.py results --coefficients conf/power_model_45nm_0p9v.yaml`；收尾核对 `./run_all.sh` 的标准输出含 `P_avg`、`P_static`、`E_token`、`E_req`、`eta` 五行与单位，`results/power_metrics.json` 与 `results/power_report.md` 存在，随机抽取一个数值可按 `evidence_index` 回溯到活动量字段、公式、系数与文献来源；收尾的新建空目录全量运行完成后，把其 `aggregate.json` 的基线 `lane` 核心字段与既有 `test-results/ceva-phase-bench/aggregate.json` 逐项比较，作为 R8 完整复跑证据。
### 7.3 验收标准
　　对应需求逐项验收：R1 通过矩阵测试与轻量模式完整产物核对；R2 通过 manifest 覆盖全部文件与校验和复算、输出目录外无未声明文件；R3 通过缺失输入快速失败、非空目录拒绝、失败注入与两次复跑一致；R4 通过旧脚本默认调用测试、快速回归、7B 全量、端到端与 20261220 docx 校验和不变，且 `git diff --name-only` 不包含 FlagTree 与 docx；R5 通过主指标恰好 5 个、公式与单位手算检查；R6 通过动态静态分项守恒、系数来源字段与非有限/负值测试；R7 通过 `./run_all.sh` 输出 5 个数值、结果文件与可读报告齐备、既有性能字段不变；R8 通过独立重算、敏感性覆盖全部要求轴、公开数据量级对照记录与干净目录复跑证据。执行的命令清单如下，每个 flagos-pim-compiler 的 shell 先执行环境激活与 PATH 设置：
```bash
cd /data/fjg/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
export PATH="$HOME/.local/bin:$PATH"
# 迭代期定向测试
python -m pytest tests/test_run_ceva_perf_eval.py tests/test_run_phase_bench.py tests/test_aggregate_ceva_bench.py tests/test_harvest_phase_results.py -q
# 迭代期快速回归
python -m pytest tests/ -q -k "not llama2_7b"
# 一键轻量评测两次
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light1 --mode light --reuse-results test-results/ceva-phase-bench
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light2 --mode light --reuse-results test-results/ceva-phase-bench
# 一键全量评测，收尾或需要完整复现时在空测试目录执行
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-full
# 收尾全量与端到端
python -m pytest tests/ -q -k "llama2_7b"
python scripts/run_full_pipeline.py --num-stages 4
cd /data/fjg/flagOS/genesim
./run.sh --test
./run_all.sh
uv run python scripts/verify_power_model.py results --coefficients conf/power_model_45nm_0p9v.yaml
```
　　迭代期禁止反复运行 `llama2_7b` 全量、`run_full_pipeline.py` 与完整 `run_all.sh`；新增功耗测试必须纳入 `./run.sh --test` 自动发现的 `tests/sim/test_*.py`，且按现有 `tests/sim/` 独立 unittest 形式可直接用 `uv run python tests/sim/test_*.py` 运行；不得用导入检查、语法编译或伪造数值替代真实测试。完整 `--mode full` 收尾运行必须在新建空目录执行，并在完成后核对 `aggregate.json` 基线核心字段与既有值一致；长跑按 `setsid nohup` 脱离会话启动，入口持续把各阶段标准输出与错误写入 `logs/` 与 `_logs/`，中断时保留已写日志并返回非零。

## 八、对需求文档的修正记录
　　需求原文称 20261220 报告对应的启动、收数和排版脚本在仓外任务目录 `tmp/ceva-perf-ana-llama2-7b-phasebench-20261220/` 的 `final_launch.sh`、`collect_results.py`、`build_report.py`，实测本仓没有 `tmp/` 目录，三份脚本不存在；修正为一键入口只驱动仓库内已有脚本与新增编排器，报告排版脚本不进入入口，表 21 的 `tmp/...` 证据在 `evidence_index` 登记为历史外部证据。需求原文称 `examples/tune/` 下 90 份 `phase_*.yaml`，实测 `ls examples/tune/phase_*.yaml` 为 93 份，其中含 25 份 `phase_sweep_*.yaml`、2 份 `qwen3` 配置、2 份 `phase_smoke_*.yaml` 与 1 份 `phase_probe_8r.yaml`；修正为矩阵与预检按实际文件动态读取 `model.trace.path` 与 `simulation.vendor_phase_file`，不写死数量，报告泳道配置共 88 份。需求原文称 20261220 docx 有 27 张表，实测 `python-docx` 解析段落 190 个、表格 27 张、表 21 共 74 条 E 编号，与需求一致，无需修正。需求原文称 `scripts/aggregate_ceva_bench.py:525` 的 `--out` 与默认根目录在 `test-results/ceva-bench`，实测 524 行 `--root` 默认 `test-results/ceva-bench`、525 行 `--out` 缺省为 `<root>/aggregate.json`，报告链路调用时显式传 `--root test-results/ceva-phase-bench`；矩阵按实际参数写。需求原文称 `examples/tune/phase_bench_baseline.yaml:124-125` 固定 `output.dir`，实测成立。需求原文称快速回归约 16 秒、232 个用例，实测当前基线 `main@28c275c` 上 `python -m pytest tests/ --collect-only -q -k "not llama2_7b"` 选中 3280 个、`-k "llama2_7b"` 选中 49 个，本设计按实际命令收集与运行结果验收，不写死 232 或 16 秒。需求表 1 写 `scripts/compile_gml.py`，实测该脚本位于厂商工作区 `ceva_workspace/scripts/compile_gml.py`，本仓 `scripts/` 只有 `export_gml.py`，矩阵按实际位置登记。需求原文称“下面 5 步都改为了 `./run_all.sh`”，实测 `run_all.sh` 只有三组步骤（第 136、214、253 行，第 254 行调用 `./run.sh --config`），本设计以 `./run_all.sh` 为唯一入口并在待确认事项保留释义。
需求附录 B 步骤 5 的 `all` 阶段已包含 prompt 五档，而步骤 6 才生成四条 prompt 轨迹，按附录 B 行号顺序执行会缺轨迹失败；本设计在 `--static-mode regenerate` 下把步骤 6 的轨迹生成提前到步骤 5 之前，表 3 按依赖登记执行顺序。需求链路中 `test-results/ceva-phase-bench` 实际缺少中断归档的 `pp2-fitted-64-out256`（`comm-accounting-fix-20261218.md` 记为缺失），报告正文与表格未引用该泳道，轻量模式把它登记为 `missing_external_input`，不因该历史缺口阻断复用验收；`conf/ceva_64core_4e.yaml` 没有 `output.log_file` 段，不能声称默认生成仓库内 `results/genesim.log`，日志归集改以 `attempt-*/sim.log`、入口 `logs/` 与 `results/power_report.md` 为准。

## 九、待确认事项
　　以下事项不阻塞本设计推进，按要求采用最接近核心目标的保守解释继续，需要用户或厂商后续拍板。  
1. 默认输出目录行为：本设计要求每次显式传 `--output-dir`，非空目录默认拒绝覆盖；未按需求待确认 1 的备选方案提供默认带时间戳目录。  
2. 5 个主指标选择：本设计固定采用表 4 的 5 个指标，`E_token` 分母为输入与输出 token 数之和；若改为只按输出 token 计或把动态功耗单列为主指标，需要同步修改表 4、系数配置与输出字段。  
3. 漏电、链路、主机功耗与工艺缩放系数：目标工艺节点、电压、温度、漏电流与 PIM 存内计算系数没有厂商给定值，默认按表 5 的公开文献值或工程假设并在结果中显式列出、做敏感性分析；厂商提供数据后替换配置值即可，不修改代码。  
4. 一键入口默认执行范围：默认 `full` 模式在冻结静态输入齐全时复用 sidecar 与轨迹，执行全部报告评测阶段，缺少依赖快速失败；需要重编厂商静态输入时显式传 `--static-mode regenerate` 并提供厂商工作区与许可证。默认是否改为只跑轻量模式需要用户确认。  
5. 原先“下面 5 步”的含义：需求文档实测 `genesim/run_all.sh` 只有三组步骤（136 行、214 行、253 行），本设计以 `./run_all.sh` 为唯一仿真一键入口，不重复实现步骤。  
6. DRAMsim3 功耗输出：需求默认不启用 DRAMsim3 自带功耗统计，本设计只读取 genesim 结果文件与轨迹，不接入 DRAMsim3 功耗配置段。  
7. 配置与厂商输入的绝对路径：例如 `genesim/conf/ceva_64core_4e.yaml` 的 `vendor_device_factors.device_counters.path` 指向外部路径，本设计不新增硬编码路径，复用既有路径并在 manifest 登记来源与校验和；若要求打包进输出目录或改相对路径需另行确认。  
8. 内部明细范围：`power_metrics.json` 输出动态分项、算子类别、zone 与敏感性等追溯明细，但不列为对外主指标；若要求内部字段也计入 5 个限制，需要收窄明细。  
9. 功耗产物是否进入报告与聚合：本设计只在 genesim 结果目录与一键输出目录提供功耗产物，不修改 `aggregate_ceva_bench.py` 的性能聚合字段与 20261220 报告数字；如需纳入报告需另行定义展示位置。  
10. 落选方案记录：候选 B 纯 Bash 入口因清单与原子写入难测试落选；扩展 `run_phase_bench.sh` 为总入口因耦合泳道与汇总职责落选；功耗计算内联调度器因不可单测且职责膨胀落选；仅解析 `pim_traces` 推算功耗因 vendor phase 路径不执行轨迹、无法反推执行次数落选。  

## 十、术语表
| 术语 | 白话解释 | 首次出现章节 |
|---|---|---|
| 泳道 | 一条独立配置的评测运行 | 一 |
| phase 域 | 消费厂商按模型阶段给出的周期与访存数据的成本计算路径 | 一 |
| sidecar 文件 | 随主产物一起保存的辅助数据文件，本项目指厂商逐相位周期表与设备系数表 | 一 |
| 硬件参数文件 | 本项目 `contracts/profiles/` 下描述 CEVA 时钟、算力、链路与容量的 JSON 文件 | 二 |
| 轨迹 | genesim 中逐算子编译出的 `.pim_trace` 指令序列或请求输入序列 | 二 |
| 算子分块暂存区 | 编译器为算子分块预留的片上缓冲，报告中对应 `kernel_mram_bytes` | 二 |
| KV 缓存 | 模型推理时缓存的键和值张量 | 二 |
| roofline | 按访存带宽与算力上限估算性能的方法 | 一 |
| DIMM | 内存条模块 | 一 |
| manifest | 记录命令、输入、退出状态与校验和的机器可读清单文件 | 一 |
| 核对矩阵 | 报告表格、命令、脚本、输入、输出与字段的逐项对照表 | 一 |
| 动态功耗 | 电路翻转消耗的功率，本设计按计算、访存、通信分项计算 | 1.1 |
| 静态功耗 | 漏电流产生的功率，按电压乘漏电流计算 | 1.1 |
| PIM | 存算一体，把计算放到存储阵列内部完成的技术 | 速览 |
| SMPU | 模拟器里的单颗计算单元，对应一个 TensorPU 调度核 | 二 |
| VPU | 模拟器中的单个虚拟处理单元 | 二 |
| TOPS | 每秒万亿次运算 | 二 |
| token | 模型处理或生成的词元 | 一 |
| MAC | 乘加运算，本设计按一次乘法与一次加法计 | 4.4 |
| 能效比 | 每焦耳能量完成的有效运算数 | 4.3 |
| J/token | 每个词元消耗的焦耳数 | 4.3 |
| FLOP/J | 每焦耳完成的浮点运算数 | 4.3 |
| TOPS/W | 每瓦每秒能完成的万亿次运算数 | 4.3 |
| MLPerf | MLCommons 维护的推理与功耗基准规范 | 4.3 |
| Green500 | 按能效排名的超级计算机榜单 | 4.3 |
| CMOS | 互补金属氧化物半导体电路 | 4.3 |
| JEDEC | 固态技术协会 | 4.3 |
| DRAM | 动态随机访问存储器 | 4.3 |
| UPMEM | 一种商用存算一体内存芯片，仅用于量级对照 | 4.6 |
| closed batch | 把多条等长请求合成一个执行单元一起执行的方式 | 4.3 |
| 独立重算 | 用不导入正式模型代码的另一段脚本从原始结果重新计算并比对 | 4.6 |

### 自评审记录
　　第一轮自评审按需求 R1 至 R8 逐条核对：R1 见 4.1 表 2 与表 3，27 张表与附录 B 全部步骤有落点；R2 见 4.1 输出目录结构与 manifest 字段、4.2 重定向；R3 见 4.1 预检、覆盖策略、轻量模式与失败处理；R4 见 4.2 兼容性与 7.3 不回归命令；R5 见 4.3 表 4；R6 见 4.4 提取公式与表 5 系数；R7 见 4.5 输出与摘要；R8 见 4.6 独立重算、敏感性与公开数据对照。  
　　第二轮自评审按技能模板与可读性规范核对：固定章节一至十齐全，1.2 下含“核心目标”小节且逐条覆盖；总体设计给出至少两套候选形态比较并记录落选理由；六节给出任务拆分、依赖 DAG、共享可变状态检测、合并顺序与回归级别；代码引用均为真实路径与函数，新路径明确标注新增；行为改动给出原有与目标代码对比与前后说明；全文无直角引号与禁用词，段落首行使用两个全角空格，文档末尾维护本小节。  
　　已知限制：需求文档中 20261220 报告的排版脚本不在仓库，本次只能登记历史外部证据；表 5 中标注为假设的漏电、链路与主机功耗系数必须由厂商或用户后续替换，本设计按公开文献与工程假设给出可运行默认值并强制敏感性分析；公开数据量级对照需要在实施阶段按 `genesim/docs/power-model-20261228.md` 记录实际计算值与来源页码。
- 第 1 轮（20261228）：发现 12 个问题（静态功耗误按工厂创建的 64 个 PIM VPU 与 8 台设备计数、静态相位路径缺读写方向拆分、复用模式 prepare_strategy_lane 因新目录无 attempt 与 sidecar_fresh 依赖厂商工作区而失败且 regenerate 首遍 tune 未传 --output-dir、regenerate 原地改仓库 yaml 未在 manifest 外部输出声明、轻量模式预检不兼容现有三条容量拒绝泳道、表 3 轨迹生成条件与 auto 语义冲突、核对矩阵漏登 export_gml/compile_gml/export_phase_costs 上游脚本、链路与端口忙碌时间口径混用、动态能量三项与四项守恒式矛盾、敏感性与静态公式缺工艺节点方向与默认参数、R5/R6 六维候选与按周期/按活动量取舍说明不足、E_token 补齐行口径与分母正数校验/独立重算输入缺 pu_metrics.json 及接口与测试细节未同步），已修复
- 第 2 轮（20261228）：发现 11 个问题（功耗缩放公式缺参考参数与动态电压项且敏感性电压倍率口径与表 5 矛盾、表 5 漏 mac 与 host_cpu 系数且 DRAM 公式未区分 VDD/VPP 电源轨、E_token 分母与可配置口径及 results/summary 字段来源不符且独立重算缺 request_metrics、CEVA_SIM_LOG_REDIRECT 与 genesim.log 前提不成立并多余修改 tune/steps、表 2 表 8/表 17 错引 dimm_roofline 且表 15c 过宽与表 12 漏 strategypp1、轻量模式未兼容缺失的 pp2-fitted-64-out256、regenerate 轨迹生成晚于含 prompt 的 all 阶段、轨迹预检仅覆盖五档 prompt 且 regenerate 无法补冻结基线轨迹、strategypp1 容量拒绝日志要求不可达、manifest 非可复现字段计数与日志首尾记录及 expected_status 异常处理缺失、PIMTrace 命名/链路零除/明细粒度候选比较等细节不同步），已修复
- 第 3 轮（20261228）：发现 8 个问题（memory_metrics.total_memory_bytes 含主机 CPU 编排内存而提取层按总字节做读写守恒与 vendor 回退会失败或重复计价、方向拆分未排除主机 CPU 算子且缺 vendor 路径判定、main 接入片段 output.pim_traces_dir 缺默认值抛 KeyError 且 extract_activity 输入口径有误、PowerCoefficients 丢弃参数与静态器件元数据且缺 MetricResult 定义、表 2 多张报告的指标字段与泳道配置错配（含表 14 漏 single/baseline、表 12 漏 baseline/single、表 15c 多 pp2-fitted-64、表 15d 漏 closedbatch-4）、verify_power_model 缺命令行与独立重算口径、VPU 透传与活动量方法缺测试及 strict 覆盖检查、表 3 漏登推导脚本且任务编号跳号与 manifest 表述错误），已修复

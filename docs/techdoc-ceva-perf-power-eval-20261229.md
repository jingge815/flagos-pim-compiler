# 技术文档：CEVA 性能评测一键化与 genesim 推理功耗参数
> 文档编号：techdoc-ceva-perf-power-eval-20261229  
> 创建日期：2026-12-29  
> 关联文档：request-ceva-perf-power-eval-20261228、design-ceva-perf-power-eval-20261228、implement-ceva-perf-power-eval-20261228、review-ceva-perf-power-eval-20261228-round01、review-ceva-perf-power-eval-20261229-round02、review-ceva-perf-power-eval-20261229-round03、review-ceva-perf-power-eval-20261229-round04  
> 关联项目：flagos-pim-compiler、genesim、FlagTree  
> 代码基线：flagos-pim-compiler main@28c275c 含未提交改动、genesim fjg-dev@1d7f9ba 含未提交改动、FlagTree develop@a53187033 工作区干净  
> 核心目标：把 20261220 报告评测链路收为一键命令并统一落盘到指定文件夹，同时让 genesim 输出不超过 5 个可追溯的功耗与能耗指标。  

## 一、概述
　　本章交代需求背景、总体方案与完成情况，并给出核心目标完成度矩阵。两条核心目标分别对应报告评测的一键化与模拟器功耗参数的输出，前者落在图编译器，后者落在模拟器，二者共享同一套产物归集与逐数追溯思路。

### 1.1 背景与问题
　　本需求的核心目标有两条，一是把 20261220 版 CEVA 模拟器性能瓶颈分析报告用到的自动化评测脚本收成一个命令，运行时指定一个输出文件夹，全部日志、原始数据与评测产物都落在这个文件夹内；二是让存算一体模拟器 genesim 在推理仿真结束后输出不超过 5 个有公开依据的功耗与能耗指标。存算一体，即把计算放到存储阵列内部完成的技术，英文缩写为 PIM。现有基础是报告链路脚本已经齐全，但结果根目录固定在仓库的 test-results 目录，泳道即一条独立配置的评测运行，其配置与日志散落在仓库和厂商工作区，缺少可重复的一键入口；genesim 能记录 FLOP、访存与通信活动量，却没有功耗模型、能量系数与输出。因此本次要在不改变既有性能统计定义、默认调用行为与 FlagTree 的前提下补齐这两块能力。

### 1.2 方案摘要
　　围绕上述目标，总体采用核对矩阵驱动加参数化重定向实现一键评测，采用按活动量计价的三层功耗模型实现指标输出。图编译器方面，核对矩阵模块把报告表格、命令、脚本、输入、输出与字段逐项对照并固化为可核对数据，覆盖 27 张表、附录 B 命令与附录 C 第 21 张表证据；`scripts/ceva_perf_eval.py` 负责预检，即启动前核对脚本、输入与配置是否齐全，也负责阶段编排、日志捕获与清单生成，既有脚本只增加输出位置覆盖参数与环境变量。模拟器方面，调度器在启用功耗时记录按算子类型活动量与读写方向字节，`../genesim/src/power_model.py` 从仿真结果提取活动量、读取外置系数配置并计算 5 个主指标，`../genesim/src/main.py` 在落盘后调用并打印。最终一条命令即可把评测日志、数据与产物收进指定文件夹，genesim 的 run_all.sh 可直接看到 5 个可追溯数值，既有性能数字与测试行为保持不变。

### 1.3 完成情况
　　各需求的实现位置与验证情况见表 1。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | 报告链路矩阵与一键入口 | 部分完成 | `scripts/ceva_perf_eval_matrix.py:1026`、`scripts/ceva_perf_eval.py:1664` | 矩阵自检 0 问题；预检探针 6 模式 0 问题；完整 79 泳道未执行 |
| R2 | 统一输出目录与机器可读清单 | 已完成 | `scripts/ceva_perf_eval.py:704`、`scripts/ceva_perf_eval.py:1548` | 轻量两次各 575 文件；`test_light_mode_collects_all_artifacts` |
| R3 | 自动化健壮性与可复现 | 已完成 | `scripts/ceva_perf_eval.py:1000`、`scripts/ceva_perf_eval.py:1909` | `test_failure_injection_records_failed_stage`、`test_missing_static_input_fails_fast` |
| R4 | 兼容既有流程与性能定义 | 已完成 | `scripts/bench_model.sh:16`、`scripts/aggregate_ceva_bench.py:527` | 快速回归 3309 通过；7B 全量 49 通过 |
| R5 | 功耗指标选择与定义 | 已完成 | `../genesim/src/power_model.py:1319`、`../genesim/conf/power_model_45nm_0p9v.yaml:1` | `test_real_coefficient_file_schema`、`test_hand_computed_metrics` |
| R6 | 自底向上模型与外置系数 | 已完成 | `../genesim/src/power_model.py:422`、`../genesim/src/scheduler/gene_sim_scheduler.py:13268` | `test_dynamic_static_conservation`、`test_host_memory_excluded_from_pim_memory` |
| R7 | 功耗输出与逐数追溯 | 已完成 | `../genesim/src/main.py:1045`、`../genesim/src/power_model.py:1659` | run_all.sh 日志 5 行；`test_power_outputs_written_atomically_and_summary_lines` |
| R8 | 功耗验证、重算与不确定性 | 已完成 | `../genesim/scripts/verify_power_model.py:489`、`../genesim/docs/power-model-20261228.md:1` | `test_independent_recompute_matches`；独立重算差异 0 |

　　需求共 8 项，已完成 7 项，部分完成 1 项，未完成 0 项。复用的快速回归为 3309 通过、9 跳过、0 失败，7B 全量为 49 通过、0 失败，模拟器全量测试套件与新增功耗用例通过；轻量模式，即复用已有泳道结果并真实执行收尾脚本的入口模式，两次新目录各产出 575 个文件与 810 条外部输入；本次实际验证的独立重算，即不导入正式功耗模型代码、从结果文件重新计算并比对，差异为 0。当前遗留问题 9 条，详见第八节。

### 1.4 核心目标完成度
　　依据需求文档补充要求，核心目标及配套的实施思路、评测链路、验证要求与迭代纪律共 6 条，其状态、证据与未完成项见表 2。状态依据四轮评审结论与实施文档记录，证据状态按本次实际验证、复用已有验证与仅核对实现但未执行三类标注，括号内的状态说明对应 6.2 的验证项与来源。

<p align="center">表 2　核心目标完成度矩阵</p>  

| 目标条目 | 状态 | 证据 | 缺口或外部阻塞 |
|----------|------|------|----------------|
| 1 统一落盘指定文件夹并提供一键评测 | 部分完成 | round04 轻量两次各 5 阶段、575 文件、810 外部输入，清单 SHA-256 本次实际验证（只读复核）一致；聚合哈希与既有结果一致；预检探针 6 模式 0 问题（复用已有验证） | 完整 79 泳道未执行（Q2）；真实厂商重导需许可证与长时编译（K1） |
| 2 genesim 输出不超过 5 个业界公认功耗参数，含来源、单位与公式 | 已完成 | 5 个主指标；系数配置 9 参数、15 系数与 4 缩放规则均带单位、范围、来源与假设；独立重算差异 0（本次实际验证）；敏感性 54 个区间点与系数模式用例（复用已有验证） | 工艺、电压、温度、漏电流与主机功耗为公开文献或工程假设，待厂商确认（Q1） |
| 3 实施思路为先定主流指标、再定数据来源与公式、最后提取并在输出中体现 | 已完成 | 设计 §4.3 按六个维度收敛到 5 个主指标；§4.4 按活动量计价并分离动态与静态；落盘后计算并打印；活动量与来源标记实时记录（仅核对实现，运行结果见 6.2 复用验证） | 厂商相位路径的功耗计算只有单元测试覆盖，受控全模式唯一泳道因容量被拒 |
| 4 一键脚本对应 20261220 报告链路，可指定日志与性能数据输出位置 | 部分完成 | 矩阵覆盖 27 张表、附录 B 11 步与 E1 至 E74，`check_report_matrix()` 本次实际验证 0 问题；轻量模式真实执行 5 个收尾脚本并写入指定目录（复用已有验证） | 完整 79 泳道链路未实跑；真实重导未实跑（K1）；报告排版脚本不在本仓 |
| 5 验证要求，含 run_all.sh 输出功耗、一键脚本指定输出目录、快速回归、run.sh --test、7B 全量、run_full_pipeline 与 run_all.sh | 部分完成 | round04 快速回归 3309 通过、模拟器全量套件通过、轻量两次成功；round04 定向 104 与 149 条、主流程 214 与 170 条通过；7B 全量 49 通过、端到端与 run_all.sh 复用 round02 | 完整 79 泳道一键验收未执行；7B 全量、端到端与 run_all.sh 未在最终基线重跑 |
| 6 迭代纪律，含不改 FlagTree 与报告 docx、test-results 不入库、不 commit | 已完成 | FlagTree 工作区干净且 HEAD 为 a53187033；20261220 docx SHA-256 为 052cad7a…… 且未修改；test-results/ 被 .gitignore 忽略；两仓 HEAD 仍为 28c275c 与 1d7f9ba（本次实际验证） | 无 |

　　两条核心目标中，功耗指标目标、实施思路与迭代纪律已完成；一键评测目标的代码、矩阵与轻量、受控子集验证已完成，完整 79 泳道全量与真实厂商重导属于外部条件受限项，详见第八节。

## 二、总体流程
　　本章说明两条链路的执行顺序与模块分工。总体主路径从报告、冻结轨迹与代价表出发，经矩阵核对与一键编排落到统一输出文件夹，模拟器仿真与功耗模型作为泳道阶段内的支路，其产物同样被清单收录。

### 2.1 总体流程图
　　本需求的核心目标是让报告评测可一键复现并让功耗指标可追溯。现有脚本只能按附录 B 人工串联，输出路径固定在仓库内，模拟器也没有功耗输出。因此总体流程以核对矩阵与一键编排为关键环节：首先，报告解析与矩阵登记把 27 张表和附录 B 命令固化为核对数据，`check_report_matrix()` 在预检阶段校验报告结构。然后，预检核对脚本、硬件参数文件、冻结输入与配置内引用，冻结输入即提前生成并作为只读输入使用的轨迹与代价表，sidecar 即随主产物保存的辅助数据文件。其次，编排器通过环境变量与输出参数把容量、泳道、汇总与 roofline 阶段的实际产物写入指定目录，roofline 即按访存带宽与算力上限估算性能的方法，每个阶段的标准输出与标准错误写入日志。最后，扫描输出目录生成 manifest，即记录命令、输入、退出码与校验和的清单文件，同时确认输出目录外没有未声明改动。如图 1 所示，去掉矩阵核对、一键重定向或统一清单任一节点，一键评测与可追溯目标都不再成立。

```mermaid
flowchart LR
  A["报告与冻结输入<br/>27 张表、附录 B、轨迹与 sidecar"] --> B["核对矩阵与预检<br/>表号、字段、只读输入校验"]
  B --> C["一键编排与重定向<br/>输出目录、阶段执行、日志捕获"]
  C --> D["报告链路阶段<br/>容量、泳道、汇总与 roofline"]
  D --> E["统一输出文件夹<br/>日志、数据、产物与 manifest"]
  C -.-> F["genesim 仿真<br/>活动量、结果与批次计数"]
  F --> G["功耗模型三层<br/>提取、计算、报告"]
  G --> H["功耗产物<br/>5 个主指标、系数来源、敏感性"]
  H -.-> E
```

<p align="center">图 1　总体流程</p>  

　　如图 1 所示，实线表示主流程，虚线表示泳道内调用仿真以及功耗产物被清单收录的关系，阶段执行细节见第三节与第五节。

### 2.2 模块关系
　　各模块的职责、改动类型与依赖关系见表 3。三个仓库中 FlagTree 仅作为算子编译依赖被调用，本次未改动。

<p align="center">表 3　模块关系</p>  

| 模块或文件 | 职责 | 改动类型 | 依赖的模块 |
|------------|------|----------|------------|
| `scripts/ceva_perf_eval_matrix.py` | 报告矩阵与 docx 校验 | 新增 | 无 |
| `scripts/run_ceva_perf_eval.sh` | 环境激活与参数转发 | 新增 | `scripts/ceva_perf_eval.py` |
| `scripts/ceva_perf_eval.py` | 预检、编排、日志与清单 | 新增 | 矩阵、既有脚本、泳道脚本 |
| `scripts/bench_model.sh` | 根目录覆盖与环境判据 | 修改 | 环境变量 |
| `scripts/run_phase_bench.sh` | 输出透传、严格复用与规划模式 | 修改 | `scripts/bench_model.sh`、调优脚本 |
| `scripts/aggregate_ceva_bench.py` | 互证输入输出路径参数 | 修改 | `write_roofline_input()` |
| `genesim_bridge/paths.py` | 模型目录与 IR 身份解析 | 修改 | 站点路径表 |
| `tune/_genesim.py` | 模型作用域桥接 | 修改 | `../genesim/src/config_loader.py` |
| `tune/steps.py` | 调优配置按模型写归属 | 修改 | `apply_power_model_scope()` |
| `scripts/run_full_pipeline.py` | 全流程配置按模型写归属 | 修改 | `apply_power_model_scope()` |
| `../genesim/src/power_model.py` | 提取、计算、报告与守卫 | 新增 | 系数配置、结果 JSON |
| `../genesim/src/config_loader.py` | 功耗段校验与模型作用域 | 修改 | 系数配置声明 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 活动量累计与来源标记 | 修改 | `../genesim/src/vpu/vpu.py` |
| `../genesim/src/main.py` | 落盘、调用功耗与摘要打印 | 修改 | `../genesim/src/power_model.py` |
| `../genesim/scripts/verify_power_model.py` | 不导入模型的独立重算 | 新增 | 结果 JSON、系数配置 |
| FlagTree | 算子编译依赖 | 未改动 | 无 |

## 三、核心原理
　　本章说明两个核心目标所依赖的关键机制与设计取舍。为了同时达成一键评测与可追溯功耗，需要保证评测链路可核对、输出可归集、清单可校验，并且功耗数值可回溯到活动量、公式、系数与文献。现有基础是报告链路脚本齐全，但缺少统一入口与清单，结果路径分散且写死；模拟器有 FLOP、访存、通信与批次计数，但缺少功耗模型、能量系数与输出结构。因此总体采用核对矩阵驱动的薄入口编排与参数化重定向，以及按活动量计价的三层功耗模型，分别由三个关键机制实现。

### 3.1 关键机制
　　**核对矩阵驱动的一键编排与输出重定向**旨在让报告链路既能按原脚本执行，又能把全部产物收进指定目录。矩阵模块 `scripts/ceva_perf_eval_matrix.py:13` 的 REPORT_MATRIX 登记 27 张表的脚本、命令、输入、输出与指标字段，`scripts/ceva_perf_eval_matrix.py:441` 的 _REPORT_TABLE_SPECS 登记每张表的列标题、行数与首行关键单元格，`scripts/ceva_perf_eval_matrix.py:586` 的 APPENDIX_B_STAGES 登记附录 B 步骤 0 至 10，`scripts/ceva_perf_eval_matrix.py:851` 的 REPORT_LANES 列出 79 条报告泳道，`scripts/ceva_perf_eval_matrix.py:996` 的 EVIDENCE_RULES 登记 E1 至 E74；`check_report_matrix()` 用 python-docx 解析报告，按正文顺序核对表号、列标题、行数、首行单元格、附录命令关键词与证据编号及路径。入口 `scripts/run_ceva_perf_eval.sh:1` 只激活 `paths.json` 指定的环境并转发参数，编排器 `Evaluator.run()`（`scripts/ceva_perf_eval.py:1940`）依次做覆盖控制、预检、报告矩阵校验、重导声明、阶段执行、产物核对、包含性检查与清单写入。重定向不复制既有脚本逻辑：`bench_root()`（`scripts/bench_model.sh:16`）在 CEVA_PHASE_ROOT 非空时返回该目录，`bench_needs_output_dir()`（`scripts/bench_model.sh:81`）统一判断是否追加输出目录参数，`scripts/run_phase_bench.sh` 只在需要时向调优与扫描脚本追加输出目录参数，`scripts/aggregate_ceva_bench.py:527` 新增 `--roofline-out`。旧命令未设置新变量时参数与输出位置保持原样，设置后所有阶段产物都写入同一输出目录。

　　**统一清单、失败保留与包含性检查**旨在让输出文件夹本身成为可审计的交付物。编排器在每个阶段把命令行、工作目录、标准输出与标准错误写入 logs 目录下的编号日志，阶段记录包含报告表号、退出码、耗时与预期状态；全部结束后扫描输出目录，生成含相对路径、大小与 SHA-256 的 files 列表，同时登记 invocation、environment、repositories、configs、timestamps、stages、external_inputs、external_outputs、evidence_index、non_reproducible_fields 与 result。清单由 `Evaluator._manifest()`（`scripts/ceva_perf_eval.py:704`）生成，先写同目录临时文件再经 os.replace 原子落盘；任一阶段非零退出即停止后续阶段，保留已有日志并写出 status 为 failed 的清单后返回非零。运行前后各取一次三个仓库的 git status，`_containment_violations()`（`scripts/ceva_perf_eval.py:1909`）比对运行前后仓库状态，包含性检查即这一比对，若输出目录外出现未在 external_outputs 声明的变化，清单把失败阶段记为 output_containment。轻量模式复用已声明的泳道结果并真实执行五个收尾脚本，全模式按矩阵执行容量、小图门禁、泳道、汇总与 roofline 阶段，汇总脚本对各泳道结果做聚合，即按既有统一公式合成机器可读数据。

　　**按活动量计价的功耗模型与模型作用域**旨在让仿真器输出少而有据的功耗指标。模型把提取、计算、报告三层分开：`extract_activity()`（`../genesim/src/power_model.py:422`）从调度器结果校验并抽取时间、token，即模型处理或生成的词元、请求、有效 FLOP、扣除主机访存后的 PIM 字节、三区字节、通信字节与忙碌时间、主机编排时长、活跃 PIM 核与设备数、主机 CPU 数以及按算子类型的执行次数与 FLOP。`compute_power()`（`../genesim/src/power_model.py:1319`）先按系数配置计算原始能量，把乘加类算子折算为 MAC，即乘加运算，再施加电压平方、工艺与温度缩放，并分别处理动态功耗，即电路翻转消耗的功率，和静态功耗，即漏电流产生的功率，静态部分按活跃 PIM 核、活跃 PIM 设备与主机 CPU 的电压乘漏电求和，最终得到 P_avg、P_static、E_token、E_req 与 eta 五个主指标并校验动静态分项守恒。五个主指标分别借用 MLPerf Inference 与 MLPerf Power 的系统平均功耗与每次推理能耗定义，MLPerf 是 MLCommons 维护的机器学习推理与功耗基准规范；静态功耗公式来自 Rabaey 等的 CMOS 静态功耗公式，CMOS 即互补金属氧化物半导体电路，DRAM，即动态随机访问存储器，其电流定义参考 JEDEC 即固态技术协会的 DDR5 标准，DDR5 即第五代双倍速率内存标准；每 token 能耗借用 EuroMLSys 2025 的 Energy-per-Token 定义；eta 为有效能效比，即每焦耳能量完成的有效运算量，单位 FLOP/J 即每焦耳完成的浮点运算数，借鉴 Green500 按能效排名的超级计算机榜单所用思想，并折合 TOPS/W 即每瓦每秒万亿次运算。系数全部外置在 `../genesim/conf/power_model_45nm_0p9v.yaml:1`，每条带版本、单位、范围、来源引用、位置与假设说明，装载时逐项校验，并对关键系数与假设做敏感性分析，即把取值在给定范围内变化以观察主指标变化。模型再按 model_name 限定适用模型，这一规则称为模型作用域，即系数声明的适用模型与场景实际模型一致时才输出功耗，场景层与运行时各核对一次。这样每个数值都能沿 evidence_index 回溯到活动量字段、公式、系数与文献，同时不改变既有性能字段。

### 3.2 设计取舍
　　设计过程中的主要取舍见表 4，取舍依据来自设计文档的候选比较与四轮评审的修改意见。

<p align="center">表 4　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 一键入口形态 | Python 编排器加薄 shell 入口 | 纯 Bash 编排并拼接 JSON | 清单与原子写放 Python 更可靠 |
| 报告链路边界 | 编排器驱动既有脚本并加输出覆盖 | 并入泳道调度脚本 | 保留各脚本独立调用能力 |
| 功耗模型落点 | 单文件模型由主入口调用 | 内联调度器或仓外后处理 | 可单测、可读配置并随 run_all.sh 输出 |
| 活动量来源 | 复用结果并由调度器累计活动量 | 只解析轨迹反推执行次数 | 厂商相位路径不执行轨迹 |
| 计价方式 | 按活动量乘外置能量系数 | 按周期除以频率乘电压平方 | 覆盖访存、链路与主机且不重复计费 |
| 明细粒度 | 按算子类型与 zone 聚合明细 | 逐层或逐算子明细 | 体积可控且满足逐数追溯 |
| 静态器件计数 | 取活跃 PIM 核与去重设备 | 取工厂创建的全部核或设备总数 | 未放置的核会高估静态功耗 |
| 范围外模型处理 | 场景层关闭功耗并加运行时守卫 | 用 llama2 系数为其他模型输出 | 需求边界只覆盖 llama2-7b 报告链路 |
| 模型身份判据 | 目录登记、config.json 元数据与 IR 标识共用入口 | 仅比对站点目录登记 | 覆盖未登记目录与仅 IR 配置 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：入口显式传入输出目录且目录为空或允许覆盖；不满足时入口非零退出。  
- 前提：复用模式的冻结轨迹与 sidecar 已存在且可解析；不满足时预检快速失败。  
- 前提：重导模式，即重新生成静态代价表与设备系数的入口模式，需要厂商工作区、图包与许可证；不满足时预检失败或命令非零退出。  
- 前提：功耗模型仅适用于 llama2-7b 的 CEVA PIM 场景，其他模型场景不输出功耗。  
- 边界：工艺、电压、温度、漏电流与主机功耗为公开文献或工程假设，需厂商数据替换。  
- 边界：只统计 20261220 报告链路与 5 个对外主指标，不含板级电源、散热与热学建模。  
- 边界：不改 20261220 报告、既有聚合公式与 FlagTree，不提交 test-results 或大体积产物。  
- 边界：完整 79 泳道全量与真实厂商重导需要小时级运行或厂商许可证，本次未执行。  

## 四、关键问题与解决方案
　　本次问题集中在报告链路的阶段编排与输出归集、预检与依赖派生、证据登记与功耗活动量定义、模型归属以及验收证据与测试真实度五类。前三类直接影响一键评测能否在指定目录内产出可审计结果，后两类影响功耗数值的归属、测试可信度与结论的准确性。以下按对核心目标的影响程度选取八项，逐项说明来源、原有不足、技术手段、实现原理、代码位置与验证证据。

### 4.1 导出阶段开关与重导产物归集
　　本问题来自 review-ceva-perf-power-eval-20261228-round01 问题 1、review-ceva-perf-power-eval-20261229-round02 问题 1 与 round03 问题 3。导出阶段设计要求只重导代价表、不跑仿真，重导产物与外部改动必须预先声明。最初编排器调用 `scripts/run_phase_bench.sh` 时只注入 CEVA_PHASE_ROOT，漏传 EXPORT_ONLY=1，外部输出又按运行前磁盘现状枚举，后续轮次还发现回填配置未快照、厂商运行日志与 profile 未进入清单、`all` 阶段会改写 6 份未声明代价表。修复后导出阶段统一经 `_lane_env()`（`scripts/ceva_perf_eval.py:1548`）注入 EXPORT_ONLY=1 与 CEVA_STATIC_STRICT=1；重导代价表由 `_derive_regenerate_sidecars()`（`scripts/ceva_perf_eval.py:1466`）对 EXPORT_STAGES 与实际执行阶段规划取并集派生，默认全量列出 16 份并自动补入 promptshapes 与 smpuvclosedbatch 两个只增策略任务的导出阶段；厂商运行产物按 `VENDOR_RUN_COPY_RULES`（`scripts/ceva_perf_eval.py:78`）经 `_collect_vendor_run_artifacts()`（`scripts/ceva_perf_eval.py:1623`）复制到 static 目录并逐项登记角色与校验和，回填配置经 `_snapshot_regenerate_tune_configs()`（`scripts/ceva_perf_eval.py:1657`）快照到 static/tune。实现由 `test_full_mode_regenerate_default_declares_all_stage_sidecars` 与 round04 声明探针验证，探针列出 10 个导出阶段、16 份代价表、65 份回填配置与 85 条外部输出且问题数 0。

### 4.2 预检从执行阶段与配置派生
　　本问题来自 round01 问题 2、round02 问题 2 与 round03 问题 2。设计要求在启动前核对矩阵登记的脚本、模型、轨迹与 sidecar，缺项快速失败。最初脚本清单、阶段参数与配置引用各自维护，导致实际会调用的 `scripts/tune_sweep.py`、容量阶段使用的两份额外硬件参数文件、配置内 device_counters.path 与 79 份报告泳道配置陆续漏检，后续又漏掉阶段任务表引用的 pp2-fitted-64-out256 配置与模型约束。修复后 `_stage_config_entries()`（`scripts/ceva_perf_eval.py:921`）对实际执行的阶段调用 `scripts/run_phase_bench.sh` 的 CEVA_LIST_CONFIGS 只读规划并严格解析 `tune_config`、`sweep_config`、`strategy_config` 三类行，与 79 份报告泳道配置取并集；`_preflight_inputs()`（`scripts/ceva_perf_eval.py:1000`）统一核对基础配置的 power 段、三份硬件参数文件、全部配置的轨迹、sidecar、硬件参数与设备计数摘要，`_preflight_regenerate_inputs()`（`scripts/ceva_perf_eval.py:1229`）按 CEVA_LIST_INPUTS 规划核对厂商分析器 profile、main.log 与派生底表；规划命令的非零错误原文并入预检问题。实现由缺项用例与 round04 真实仓库预检探针验证，reuse、regenerate、受控子集与 light 六种模式均为 0 问题，strategypp64 被预检拒绝。

### 4.3 受限泳道依赖闭包与互证判据
　　本问题来自 round02 问题 3。受限泳道，即用 `--lanes` 只跑部分阶段的方式，设计允许用它缩小全模式阶段集合，但最初只把阶段名逐条交给调度脚本，扫描阶段缺少 baseline 下的 best 文件时必然失败，空互证输入仍会传 `--sweep-jsonl` 而被 roofline 脚本拒绝。修复后 `_resolve_lanes()`（`scripts/ceva_perf_eval.py:1192`）经由 `_stage_task_map()` 与 `_sweep_dependent_stages()` 从 `scripts/run_phase_bench.sh:528` 的 STAGE_TASKS 派生阶段依赖，对扫描阶段自动补入并先执行 baseline，未知阶段在预检拒绝；`_roofline_needs_sweep_jsonl()`（`scripts/ceva_perf_eval.py:1876`）只在选中扫描阶段且互证输入文件非空时声明该参数。实现由 `test_lane_subset_dependencies_and_unknown_stage`、`test_sweep_and_roofline_real_contracts_reject_missing_inputs` 与真实仓库探针验证，探针显示 `--lanes bandwidth` 解析为 baseline 与 bandwidth 两个阶段。

### 4.4 证据登记状态失真与路径固化
　　本问题来自 round01 问题 4。报告附录 C 第 21 张表的 E1 至 E74 需要逐条登记产物路径与状态，证据索引即把这些条目映射到产物路径与状态的数据。最初实现把全部条目初始化为历史外部证据，按命令行开关推断状态，并把 E43 的随机尝试目录写死，尝试目录即运行产生的 attempt 加随机串目录、名称不可复现，此处固化的是 attempt-055a705c，导致本次应生成而未找到的产物被误标为历史证据，全新运行也不可能命中 E43。修复后 `scripts/ceva_perf_eval_matrix.py:996` 的 EVIDENCE_RULES 为每条规则增加 kind 属性，其中本次生成 61 条、外部输入 3 条、历史外部 10 条；`_evidence_index()`（`scripts/ceva_perf_eval.py:638`）按命中的输出目录或复用目录给出 present、reused_external、historical_external 与 missing 四种状态，E43 改为按 cache/compile/*/attempt-*/placement.json 通配匹配。本次实际只读复核 round04 轻量清单，证据状态为 present 57 条、reused_external 7 条、historical_external 10 条、missing 0 条，`test_evidence_index_marks_missing_report_artifact` 用例通过。

### 4.5 功耗活动量扣除、方向拆分与来源标注
　　本问题来自 round01 问题 5 与设计 §4.4。仿真结果的总访存字节包含主机 CPU 编排产生的字节，若直接用于 PIM 访存能量会重复计价；早期实现也没有读写方向拆分，厂商相位表缺 zone_bytes 时调度器把整算子归入激活却无标注。修复后提取层用 memory_metrics 的总字节减去 host_orchestration_metrics.memory_bytes 得到 PIM 访存字节，并按同一扣除校验 weight、kv、activation 三桶；`PIMTrace.estimate_activity_breakdown()`（`../genesim/src/pim/pim_trace_loader.py:442`）与 `phase_cycle_breakdown()`（`../genesim/src/pim/pimir_trace.py:1692`）提供读写方向字节，`PIMVPU.execute_profile()`（`../genesim/src/vpu/vpu.py:387`）透传两个非 vendor 分支并保持 vendor 分支不伪造方向，厂商相位路径缺方向时按统一读系数计费；调度器在 `../genesim/src/scheduler/gene_sim_scheduler.py:13268` 累计按算子类型活动量与方向字节，并对缺 zone_bytes 的 PIM 算子置 zone_bytes_fallback（`:13290`），`power_activity` 在 `:15562` 汇总并写出 zone_bytes_source，提取层据此在 missing_inputs 与报告中注明 activation_fallback。实现位于 `../genesim/src/power_model.py:1377` 的缺失说明，由手算、主机扣除、方向拆分与厂商标记用例验证。

### 4.6 模型归属作用域与身份归一
　　本问题来自 round02 问题 4、round03 问题 1 与问题 4、round04 问题 1。需求边界只覆盖 20261220 报告的 llama2-7b 链路，但 power.enabled 写在共享基础配置上，Qwen3-32B、未登记模型目录与仅 IR 配置经场景生成后会继承错误模型名或输出归类为 llama2_7b 的功耗结果；第 3 轮修复还曾让无功耗配置也解析 GeneSim 源码，导致既有 A、B 用例在并行测试下失败。修复后模型身份解析收敛到 `genesim_bridge/paths.py:220` 的 `model_name_for()`，按站点目录登记、config.json 结构元数据与 IR 的 model_id 识别；`../genesim/src/config_loader.py:252` 的 `apply_power_model_scope()` 对非空身份无条件写入 model.name，身份未知时关闭功耗并清除继承名称，启用功耗时再按系数配置声明的 model_name 决定开关；精化 IR 的 model_id 经 `../genesim/src/config_loader.py:242` 的 `_model_name_of_ir_id()` 归一到已登记模型名；`tune/_genesim.py:70` 的桥接只在既无 model 也无 power 段时短路，无功耗配置按同一规则写入或清除名称且不解析 GeneSim 源码，启用功耗时委托统一实现，`_ensure_genesim_path()`（`tune/_genesim.py:13`）随 GENESIM_ROOT 切换重建源码路径；运行时由 `model_scope_allows()`（`../genesim/src/power_model.py:401`）在 `../genesim/src/main.py:1051` 再次核对。实现由 round04 TestModelSwitch 170 条与整文件 214 条通过、以及模型作用域与根目录切换用例验证。

### 4.7 验收结论与全量范围
　　本问题来自 round01 问题 3 与各轮核心目标复核。实施初期在完整全量一键评测未执行的情况下把总体结论写成全部完成，全模式也没有自动化用例，导致重导缺陷与预检漏项漏过评审。修复后实施文档把结论改为部分完成并关联 Q2，新增全模式重用与重导桩序列用例、受限泳道用例，并在新空目录完成受控全模式 13 阶段实跑；后续轮次在最终代码基线上补充轻量两次新目录重放、真实仓库预检探针与默认全量重导声明探针。完整 79 泳道仍受小时级耗时限制未执行，验收范围保留在第八节 L2；第 1 轮受控全模式产物生成于 round02 至 round04 修改之前，只作历史参考，不作为当前基线证据。实现与记录见 `docs/implement-ceva-perf-power-eval-20261228.md` 第 7.1 与 7.3 节，以及 `tests/test_run_ceva_perf_eval.py` 的 24 条用例。

### 4.8 测试桩契约与规划解析严格化
　　本问题来自 round04 问题 3，并与 round04 问题 2 的死代码清理同属测试真实度与代码量约束。第 3 轮为少量改动测试桩，让桩输出使用简化的 config 类型并在解析器开白名单，解析器对未知类型与非制表符行静默跳过，真实脚本输出格式一旦漂移单测仍然通过。修复后测试桩按 `tune_config`、`sweep_config`、`strategy_config` 输出，`_stage_config_entries()`（`scripts/ceva_perf_eval.py:921`）与 `_preflight_regenerate_inputs()`（`scripts/ceva_perf_eval.py:1229`）删除旧白名单与静默跳过，对缺制表符、除 strategy_sidecar 外的未知类型与空路径返回预检问题；测试文件同步删除已失效的 cache_clear 兼容分支，直接依赖模块变量与临时 GENESIM_ROOT。实现由 `test_stage_config_entries_parses_real_script_planning`、`test_stage_config_plan_reports_unknown_and_malformed_lines` 与 `test_regenerate_input_plan_reports_unknown_and_malformed_lines` 验证，真实脚本规划测试校验全部行类型与路径存在。

## 五、改动说明
　　本章汇总两个仓库的代码、配置、测试与接口改动。改动遵循先搜索再写、最小实现与单文件优先的约束，既有默认调用方式与结果字段保持兼容。

### 5.1 改动总览
　　本次代码、配置与测试改动分布在图编译器与模拟器两个仓库，FlagTree 未做改动。统计范围限定为两仓工作区相对各自 HEAD 的未提交代码、配置与测试文件，不含 docs 下的需求、设计、实施、评审与验证文档：`flagos-pim-compiler` 修改 13 个已跟踪文件、新增 4 个代码与测试文件，合计新增 5,370 行、删除 8 行；`genesim` 修改 18 个已跟踪文件、新增 5 个代码、配置与测试文件，合计新增 4,435 行、删除 11 行，另新增验证文档 `../genesim/docs/power-model-20261228.md` 90 行。两仓合计改动 40 个文件，新增 9,805 行、删除 19 行，核心改动集中在图编译器的一键入口与核对矩阵，以及模拟器的功耗模型、系数配置与主入口接入。

### 5.2 文件改动清单
　　图编译器代码与配置改动见表 5，模拟器代码与配置改动见表 6，测试改动见表 7。清单与两仓 `git diff --stat` 及未跟踪代码、配置与测试文件一致。

<p align="center">表 5　图编译器代码与配置改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `scripts/bench_model.sh` | 修改 | 根目录环境覆盖与追加输出目录判据 | R2、R4 |
| `scripts/run_phase_bench.sh` | 修改 | 输出透传、严格复用与三类只读规划模式 | R1、R2、R3 |
| `scripts/aggregate_ceva_bench.py` | 修改 | 新增互证输入输出参数 | R2、R4 |
| `scripts/run_full_pipeline.py` | 修改 | 全流程配置按模型写归属 | R5、R7 |
| `genesim_bridge/paths.py` | 修改 | 目录登记、结构元数据与 IR 身份解析 | R5、R7 |
| `tune/_genesim.py` | 修改 | 模型作用域桥接与源码路径切换 | R5、R7 |
| `tune/steps.py` | 修改 | 调优候选配置按模型写归属 | R5、R7 |
| `scripts/ceva_perf_eval_matrix.py` | 新增 | 核对矩阵、阶段表、证据规则与 docx 校验 | R1、R4 |
| `scripts/ceva_perf_eval.py` | 新增 | 预检、编排、日志、清单与包含性检查 | R1、R2、R3、R4 |
| `scripts/run_ceva_perf_eval.sh` | 新增 | 环境激活与参数转发入口 | R1 |

<p align="center">表 6　模拟器代码与配置改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `../genesim/conf/power_model_45nm_0p9v.yaml` | 新增 | 版本化系数、来源、假设与敏感性轴 | R5、R6、R8 |
| `../genesim/conf/ceva_64core_4e.yaml` | 修改 | 新增功耗段与模型名 | R5、R7 |
| `../genesim/conf/ceva_64core_1e.yaml` | 修改 | 同步模型名 | R5、R7 |
| `../genesim/conf/ceva_128core_4e.yaml` | 修改 | 同步模型名 | R5、R7 |
| `../genesim/conf/ceva_128core_1e.yaml` | 修改 | 同步模型名 | R5、R7 |
| `../genesim/conf/ceva_single_core_4e.yaml` | 修改 | 同步模型名 | R5、R7 |
| `../genesim/run_all.sh` | 修改 | 场景配置传入实际模型名 | R5、R7 |
| `../genesim/src/config_loader.py` | 修改 | 功耗段校验、模型作用域与 IR 标识归一 | R5、R7 |
| `../genesim/src/main.py` | 修改 | 活动量落盘、计算调用、归属守卫与摘要 | R7 |
| `../genesim/src/pim/pim_trace_loader.py` | 修改 | 指令轨迹读写方向拆分与活动量接口 | R6 |
| `../genesim/src/pim/pimir_trace.py` | 修改 | 相位链读写方向拆分 | R6 |
| `../genesim/src/vpu/vpu.py` | 修改 | 执行剖面透传读写方向字节 | R6 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 活动量累计与区间来源标记 | R6、R7 |
| `../genesim/src/power_model.py` | 新增 | 提取、计算、报告与运行时守卫 | R5、R6、R7、R8 |
| `../genesim/scripts/verify_power_model.py` | 新增 | 不导入模型的独立重算校验 | R8 |
| `../genesim/docs/power-model-20261228.md` | 新增 | 系数来源、敏感性与公开量级对照 | R8 |

<p align="center">表 7　测试改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `tests/test_run_ceva_perf_eval.py` | 新增 | 一键入口矩阵、预检、清单与失败用例 24 条 | R1、R2、R3、R4 |
| `tests/test_run_phase_bench.py` | 修改 | 根目录透传、严格复用与 Qwen 参数用例 | R2、R4 |
| `tests/test_aggregate_ceva_bench.py` | 修改 | 互证输入输出参数用例 | R2、R4 |
| `tests/test_harvest_phase_results.py` | 修改 | 外部根目录与指定输出文件用例 | R2 |
| `tests/test_tune_steps.py` | 修改 | 调优配置模型作用域与根目录切换用例 | R5、R7 |
| `tests/test_pipeline_workspace.py` | 修改 | 全流程配置模型作用域与无源码解析用例 | R5、R7 |
| `tests/test_genesim_simulation.py` | 修改 | 场景配置显式传入模型名 | R5、R7 |
| `../genesim/tests/sim/test_power_model.py` | 新增 | 手算、守恒、来源、归属与输出用例 10 条 | R5、R6、R7、R8 |
| `../genesim/tests/sim/test_verify_power_model.py` | 新增 | 独立重算一致与篡改检测用例 2 条 | R8 |
| `../genesim/tests/sim/test_config_loader.py` | 修改 | 功耗段与模型作用域用例 10 条 | R5、R7 |
| `../genesim/tests/sim/test_main.py` | 修改 | 摘要与活动量落盘用例 2 条 | R7 |
| `../genesim/tests/sim/test_pipeline_execution.py` | 修改 | 活动量、主机算子与来源标记用例 | R6、R7 |
| `../genesim/tests/sim/test_pim_trace_loader.py` | 修改 | 轨迹读写拆分与严格模式用例 | R6 |
| `../genesim/tests/sim/test_pimir_trace.py` | 修改 | 相位链读写字节守恒用例 | R6 |
| `../genesim/tests/sim/test_vpu.py` | 修改 | 剖面方向字节透传用例 | R6 |

### 5.3 核心函数清单
　　理解本次改动所需的核心函数见表 8，行号均为最终工作区的定义位置。

<p align="center">表 8　核心函数清单</p>  

| 函数或类 | 位置 | 改动类型 | 作用 | 调用方 |
|----------|------|----------|------|--------|
| `check_report_matrix()` | `scripts/ceva_perf_eval_matrix.py:1026` | 新增 | 解析 docx 核对 27 表与附录 B | 入口预检与测试 |
| `Evaluator.run()` | `scripts/ceva_perf_eval.py:1940` | 新增 | 入口主流程与结果判定 | `main()` |
| `Evaluator._preflight_inputs()` | `scripts/ceva_perf_eval.py:1000` | 新增 | 派生并核对只读输入与配置 | `_preflight_full()` |
| `Evaluator._resolve_lanes()` | `scripts/ceva_perf_eval.py:1192` | 新增 | 受限泳道依赖闭包与校验 | `_preflight_full()` |
| `Evaluator._stage_full()` | `scripts/ceva_perf_eval.py:1664` | 新增 | 全模式阶段编排与执行 | `run()` |
| `Evaluator._stage_light()` | `scripts/ceva_perf_eval.py:1562` | 新增 | 轻量模式真实执行收尾脚本 | `run()` |
| `extract_activity()` | `../genesim/src/power_model.py:422` | 新增 | 提取并校验标准化活动量 | `main()` |
| `compute_power()` | `../genesim/src/power_model.py:1319` | 新增 | 计算 5 个主指标与敏感性 | `main()` |
| `write_power_outputs()` | `../genesim/src/power_model.py:1659` | 新增 | 原子写指标 JSON 与可读报告 | `main()` |
| `apply_power_model_scope()` | `../genesim/src/config_loader.py:252` | 新增 | 写入模型名并关闭不匹配功耗 | 场景配置与调优 |

### 5.4 数据结构与接口变更
　　为了把功耗计算的输入、系数元数据与指标定义统一承载，同时保持既有仿真结果字段集合不变，需要新增一组结构化数据。既有仿真结果只有性能计数，缺少电压、工艺、温度、系数来源与方向拆分信息，无法支撑逐数追溯。因此在 `../genesim/src/power_model.py:71` 至 187 行新增五个冻结数据类，并在调度器结果中按需附加 power_activity 键。

```python
@dataclass(frozen=True)
class Coefficient:
    value: Any
    unit: str
    value_range: Tuple[Any, ...]
    origin: str
    citation: str
    locator: str
    assumption: str

@dataclass(frozen=True)
class PowerActivity:
    total_time_s: float
    processed_tokens: float
    valid_prompt_tokens: float
    generated_tokens: float
    tokens_denominator: float
    token_denominator_policy: str
    completed_requests: float
    ops_useful_flops: float
    memory_total_bytes: float
    host_memory_bytes: float
    pim_memory_bytes: float
    memory_read_bytes: Optional[float]
    memory_write_bytes: Optional[float]
    memory_direction_split: str
    memory_zone_bytes: Mapping[str, float]
    zone_bytes_source: str
    communication_total_bytes: float
    link_busy_time_s: float
    port_busy_time_s: float
    host_orchestration_service_time_s: float
    op_type_activity: Mapping[str, Mapping[str, float]]
    pim_vpu_count: int
    pim_device_count: int
    host_cpu_count: int
    frequency_mhz: float
    pim_traces_dir: Optional[str] = None
```

　　这些字段由既有结果与系数配置填充，power.enabled 未配置时调度器不写 power_activity，结果文件集合与改动前一致；Coefficient.value 放宽为通用类型，是为了同时承载数值系数与 token 分母策略枚举；PowerActivity 的 zone_bytes_source 与 pim_traces_dir 分别承载区间来源标记与轨迹来源路径。调度器与主入口的接口通过可选键和可选参数扩展，`../genesim/src/scheduler/gene_sim_scheduler.py:15562` 在启用功耗时返回 power_activity，`../genesim/src/main.py:180` 的 `save_all_results()` 仅在结果含该键时写出 power_activity.json，`format_summary()` 与 `print_summary()` 新增可选参数 power_metrics=None，未传时旧摘要逐字不变。主入口的关键行如下：

```python
power_metrics = None
if config.get("power.enabled", False):
    try:
        import power_model

        coefficients = power_model.load_coefficients(
            power_model.resolve_coefficient_path(config, __file__))
        if not power_model.model_scope_allows(coefficients, config):
            log_warn(
                f"功耗模型仅适用于模型 {coefficients.model_name}，"
                f"当前场景模型 {config.get('model.name')!r}，跳过功耗输出")
        else:
            activity = power_model.extract_activity(
                results, config,
                config.get("output.pim_traces_dir", "pim_traces"))
            power_result = power_model.compute_power(activity, coefficients)
            power_model.write_power_outputs(
                output_dir, power_result, coefficients)
            power_metrics = power_result
    except (OSError, ValueError, KeyError) as exc:
        log_err(f"功耗计算失败：{exc}")
        return 1
```

　　命令行与配置接口方面，新增入口 `scripts/run_ceva_perf_eval.sh` 接受 --output-dir、--mode full 或 light、--static-mode auto 或 reuse 或 regenerate、--reuse-results、--allow-overwrite、--jobs 与 --lanes；新增环境变量 CEVA_PHASE_ROOT、CEVA_STATIC_STRICT、CEVA_LIST_SIDECARS、CEVA_LIST_INPUTS 与 CEVA_LIST_CONFIGS，仅在显式设置时生效，旧脚本调用方式全部保留。`../genesim/conf/ceva_64core_4e.yaml:483` 新增的配置段与 `../genesim/conf/ceva_64core_4e.yaml:263` 的模型名如下：

```yaml
model:
  name: "llama2-7b"

power:
  enabled: true
  coefficients_file: "conf/power_model_45nm_0p9v.yaml"
```

　　power 段缺省不存在等价于关闭，coefficients_file 的相对路径按 genesim 仓库根解析；Qwen3 等非 llama2-7b 场景与身份未知场景在生成场景配置时关闭该开关并写入或清除模型名，运行时仍按系数声明的 model_name 再核对一次。`scripts/aggregate_ceva_bench.py` 新增可选参数 `--roofline-out`，未传时仍写回扫描根目录，旧行为不变。

## 六、验证
　　本章说明验证环境、命令、结果、验收对照与四轮评审的闭环情况。验证沿用实施文档记录的命令，区分本次实际验证、复用已有验证与仅核对实现但未执行三类证据；复用证据记录来源、代码基线与环境，并核对是否适用于最终工作区。

### 6.1 验证环境
　　代码基线：flagos-pim-compiler main@28c275c、genesim fjg-dev@1d7f9ba、FlagTree develop@a53187033，前两仓含本次未提交改动，FlagTree 工作区干净。  
　　运行环境：Linux 7.0.0-44-generic；图编译器使用 `paths.json` 指定的 Python 3.10.20 环境，torch 2.9.1+cpu、transformers 4.57.6；模拟器使用 uv 虚拟环境 Python 3.12.3。20261220 报告 docx 的 SHA-256 为 052cad7a8a497f0cb27f0bf530db72884d9e9ebe55bb62188081f56d3c37144f。验证记录时间为 2026-12-28 19:21 至 2026-12-29 03:49（北京时间），本次技术文档核对时间为 2026-12-29 03:50 之后。

### 6.2 验证命令与结果
　　为了验证两条核心目标，本文采用分层验证方法。首先以既有快速回归、7B 全量回归与模拟器全量测试确认原有功能未受影响；然后围绕新增特性核对定向测试与独立重算；其次用真实目录的轻量模式两次重放与清单复算确认产物归集、校验和与复现性；最后用受控全模式、真实预检探针、重导声明探针与约束核对确认全模式编排与边界条件。两仓代码的最后修改时间为 03:41 至 03:43，round04 的快速回归、模拟器全量测试与轻量重放日志完成于 03:47 至 03:49，均晚于代码修改，因此相关日志可复用；代码未变的长跑命令沿用 round02 日志并在表中写明适用性；本文另对最终工作区的矩阵自检、独立重算、轻量输出清单与仓库约束做了本次实际验证。功能与单元验证见表 9，产物、端到端与约束验证见表 10。

<p align="center">表 9　功能与单元验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 本需求定向测试 | `python -m pytest tests/test_run_ceva_perf_eval.py tests/test_pipeline_workspace.py tests/test_batch_sweep_report.py -q` 与 `python -m pytest tests/test_tune_steps.py -q` | 104 通过（10.18s）、149 通过（28.66s） | 通过 | 复用已有验证；implement §4.3 与 §7.3；round04 基线含未提交改动；pytorch 环境 |
| 主流程阶段回归 | `python -m pytest tests/test_run_full_pipeline_phase.py -q` 与 `-k TestModelSwitch` | 214 通过（7.04s）、170 通过（7.18s） | 通过 | 复用已有验证；implement §4.3；覆盖 round03 问题 1 的顺序依赖回归；pytorch 环境 |
| 快速回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 3309 通过、9 跳过、0 失败（200.20s） | 通过 | 复用已有验证；`test-results/round04-quick.log` 记录 03:46:00 至 03:49:21，晚于代码最后修改 03:43:05；pytorch 环境 |
| 7B 全量 | `python -m pytest tests/ -q -k "llama2_7b"` | 49 通过、0 失败（1531.49s） | 通过 | 复用已有验证；`test-results/round02-llama2-7b.log` 记录 01:33 至 01:59；后续改动只涉及模型作用域、路径解析与规划解析，评审 round04 复核默认 llama2-7b 行为与功耗计算不变，之后未重跑 |
| 模拟器全量测试 | genesim 目录执行 `./run.sh --test` | 退出 0；55 个 simulator 与 7 个 predictor 测试文件通过；49 条 upmem_checker 用例通过 | 通过 | 复用已有验证；`test-results/round04-genesim-run-sh-test.log` 记录 03:46:00 至 03:47:00，晚于 genesim 源码最后修改 03:41:44；uv 环境 |
| 模拟器受影响测试 | `uv run python tests/sim/test_config_loader.py` | 160 通过（11.81s）；评审 round04 另跑 5 个受影响文件 260 条通过 | 通过 | 复用已有验证；implement §4.3 与 review round04 §四；uv 环境 |
| 端到端全流程 | `python scripts/run_full_pipeline.py --num-stages 4` | 退出 0；total_time_s 2030.456；tokens/s 3.981；5 指标齐全 | 通过 | 复用已有验证；`test-results/round02-run-full-pipeline.log` 与 `test-results/full-pipeline/work/results/power_metrics.json`（02:36）；基线说明同 7B 全量；未重跑 |
| 模拟器一键流程 | 在 genesim 根目录执行 ../genesim/run_all.sh | 退出 0；仿真 3422 秒；打印 5 行指标；三份功耗文件落盘 | 通过 | 复用已有验证；`test-results/round02-genesim-run-all.log`（02:30）；后续改动不涉及功耗公式，评审 round04 以当前源码重算 5 指标逐位一致；未重跑 |
| 独立重算 | `uv run python scripts/verify_power_model.py results --coefficients conf/power_model_45nm_0p9v.yaml` | 差异 0，校验通过；18,338 条轨迹逐轨迹核对；容差 rel 1e-9、abs 1e-12 | 通过 | 本次实际验证（本次会话在 genesim 目录执行，退出码 0）；与 `test-results/round02-verify-power.log` 一致；最终工作区；uv 环境 |

<p align="center">表 10　产物、端到端与约束验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 一键轻量模式两次 | `bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-round04-light1 --mode light --reuse-results test-results/ceva-phase-bench`（第二次改 light2） | 两次退出码 0；各 5 阶段、575 文件、810 条外部输入 | 通过 | 复用已有验证；`test-results/round04-light.log` 记录 03:46 至 03:48，晚于代码最后修改 03:43:05；输出目录 /tmp/ceva-perf-eval-round04-light1 与 light2 |
| 轻量输出只读复核 | Python 逐文件比对 manifest 与磁盘并比较聚合文件 | 575 文件一一对应且 SHA-256 一致；两份聚合哈希均为 26af3fd……，与既有结果一致；证据状态 present 57、reused_external 7、historical_external 10、missing 0 | 通过 | 本次实际验证（只读复核 round04 两次输出） |
| 真实仓库预检探针 | 调用 Evaluator._resolve_paths() 与 _preflight_full()/light 覆盖 6 种模式 | reuse、regenerate、受限子集与 light 均 0 问题；strategypp64 被拒绝；bandwidth 解析为 baseline 与 bandwidth | 通过 | 复用已有验证；review round04 §四；round04 基线；只读规划不写仓库 |
| 默认全量重导声明探针 | 调用 `_declared_outputs_for_regenerate()` | 0 问题；10 个导出阶段；16 份代价表、65 份回填配置、85 条外部输出；前后 git 状态一致 | 通过 | 复用已有验证；review round04 §四；round04 基线 |
| 报告矩阵自检 | 调用 `check_report_matrix()` 解析 20261220 报告 | 返回空清单；27 表、附录 B 11 步、E1 至 E74 齐全；docx 摘要 052cad7a…… | 通过 | 本次实际验证（本次会话在 flagos-pim-compiler 目录执行，返回 0 问题） |
| 受控全模式 13 阶段 | `bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-round01-full --mode full --static-mode reuse --lanes strategypp1` | 当前基线未执行 | 未执行 | 仅核对实现但未执行；历史产物生成于 12-29 00:49 至 00:50，早于 round02 至 round04 改动，review round03 判定不能作为当前基线证据；相关路径由桩用例与探针覆盖 |
| 完整 79 泳道全量 | `bash scripts/run_ceva_perf_eval.sh --output-dir <空目录>` | 未执行 | 未执行 | 仅核对实现但未执行；79 条泳道为小时级耗时，验收范围见第八节 L2 |
| 约束与纪律核对 | git 状态、HEAD、docx SHA-256 与 .gitignore 检查 | FlagTree 干净且 HEAD 为 a53187033；docx 摘要 052cad7a…… 未变；两仓 HEAD 为 28c275c 与 1d7f9ba；test-results/ 被忽略 | 通过 | 本次实际验证（本次会话检查三仓工作区与 .gitignore） |

　　复用的 run_all.sh 记录输出 P_avg 4.59552 W、P_static 4.532 W、E_token 1.14898 J/token、E_req 928.832 J/request 与 eta 1.88668e+09 FLOP/J，FLOP/J 即每焦耳完成的浮点运算数，折合 0.00188668 TOPS/W，即每瓦每秒万亿次运算；端到端全流程产物记录 P_avg 4.79908 W、P_static 4.532 W、E_token 1.20538 J/token、E_req 974.432 J/request 与 eta 1.47529e+10 FLOP/J，均写有 model_id 与系数配置摘要。独立重算与正式输出逐项差异为 0；轻量输出两份聚合文件的基线 lane 字段，即 baseline.lane 下的 total_time_s、throughput_tokens_per_s、throughput_output_tokens_per_s、communication_time_s、memory_service_time_s 与 pipeline_utilization，与既有结果逐项一致，既有基线聚合文件 SHA-256 为 26af3fdbf4b5ae8d17f0776c6b38529972581c41912e75e8bee511af99de9dd3，与需求文档登记值一致。操作示例与实测结果分开记录，表中未标本次实际验证的条目均未在本轮重新执行。本机未安装 mmdc，图 1 的 Mermaid 语法已做静态检查，未做本地实际渲染验证。

　　复现命令示例如下，按顺序在两个仓库根目录执行；一键入口的输出目录需指向空目录，若目录非空须显式追加 --allow-overwrite。

```bash
cd /data/fjg/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
export PATH="$HOME/.local/bin:$PATH"
python -m pytest tests/test_run_ceva_perf_eval.py tests/test_pipeline_workspace.py tests/test_batch_sweep_report.py -q
python -m pytest tests/test_tune_steps.py -q
python -m pytest tests/test_run_full_pipeline_phase.py -q
python -m pytest tests/ -q -k "not llama2_7b"
python -m pytest tests/ -q -k "llama2_7b"
python scripts/run_full_pipeline.py --num-stages 4
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light1 --mode light --reuse-results test-results/ceva-phase-bench
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-light2 --mode light --reuse-results test-results/ceva-phase-bench
# 完整 79 泳道，收尾或需要完整复现时在空目录执行，本次未执行
bash scripts/run_ceva_perf_eval.sh --output-dir /tmp/ceva-perf-eval-full
cd /data/fjg/flagOS/genesim
uv run python tests/sim/test_config_loader.py
./run.sh --test
./run_all.sh
uv run python scripts/verify_power_model.py results --coefficients conf/power_model_45nm_0p9v.yaml
```

### 6.3 验收标准对照
　　逐条对照需求文档验收标准的结果见表 11。

<p align="center">表 11　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| 回归判据 | 快速回归、7B 全量、模拟器全量测试 | 满足 | 表 9：3309 通过、49 通过、全部套件通过 |
| 快速端到端验收 | 轻量模式两次空目录、清单校验与失败注入 | 部分满足 | 表 10：575 文件校验和一致、两份聚合相同；完整 79 泳道未执行 |
| R1 报告矩阵与一键入口 | 矩阵自检、轻量模式与预检探针 | 部分满足 | 表 9 与表 10：27 表、11 步、74 证据；预检 6 模式 0 问题；全量未执行 |
| R2 统一输出目录与清单 | 轻量两次、manifest 文件与校验和复算 | 满足 | 575 文件一致、810 外部输入、包含性检查通过 |
| R3 健壮性与可复现 | 缺失输入、失败注入、覆盖控制与两次复跑用例 | 满足 | 24 条入口用例、两份聚合相同 |
| R4 兼容既有流程与公式 | 快速回归、7B 全量、基线字段比对、docx 校验和 | 满足 | 3309 通过、49 通过、基线 6 字段一致、docx 未变 |
| R5 功耗指标选择与定义 | 5 主指标定义、来源与手算用例 | 满足 | 表 9：指标 JSON 与系数配置模式用例 |
| R6 自底向上模型与系数外置 | 活动量提取、动态静态守恒与系数校验 | 满足 | 守恒用例、15 项系数带来源与范围 |
| R7 功耗输出与逐数追溯 | run_all.sh 输出、结果文件与摘要测试 | 满足 | 表 9：5 行指标、三份文件落盘 |
| R8 验证与不确定性 | 独立重算、敏感性、公开对照与干净目录重放 | 满足 | 差异 0、54 个区间点、验证文档、轻量两次 |
| 性能判据 | 基线 lane 字段、手算与独立重算、公开量级对照 | 满足 | 表 10：6 个基线字段一致；差异 0 |
| 不回归判据 | 三仓状态、docx、FlagTree、test-results 与新增测试 | 满足 | 表 10：FlagTree 干净、docx 未改、新增测试通过 |

### 6.4 评审情况
　　本需求共进行 4 轮评审，形成 19 条问题项（含跨轮重复项）。其中高优先级 2 条，中优先级 14 条，低优先级 3 条，严重问题 0 条。第 1 轮 8 条，第 2 轮 4 条，第 3 轮 4 条含 1 条高优先级并因此不通过，第 4 轮 3 条。跨轮重复问题按最终结果合并记录，各轮核心问题及最终状态见表 12。

<p align="center">表 12　评审问题与修复状态</p>  

| 评审轮次 | 核心问题 | 修复状态 | 最终证据 |
|----------|----------|----------|----------|
| 第 1 轮 | 导出阶段缺导出开关与输出声明、预检漏输入、全量验收无据、证据索引失真、厂商分桶缺标注、死代码、Qwen 重复参数、非 CEVA 启用晚报错 | 已修复并闭环；问题 1 与问题 2 的变体在后续轮次按根因收口 | implement §7.1 第 1 轮各行；round04 预检与重导探针；轻量两次重放 |
| 第 2 轮 | 重导静态产物归集不全、附加硬件参数与设备计数漏检、受限泳道缺 baseline 依赖、功耗归属波及 Qwen3 | 已修复并闭环；预检与阶段编排变体在 round03 收口 | implement §7.1 第 2 轮；round04 预检探针与受限泳道用例 |
| 第 3 轮 | 无功耗配置解析模拟器源码导致顺序依赖失败、阶段派生配置未入预检、重导后续泳道改写 6 份代价表、未登记模型目录回退 llama2 归属 | 问题 1 至 3 已修复并闭环；问题 4 的残留变体在 round04 问题 1 修复 | round04 实跑 TestModelSwitch 170 通过、整文件 214 通过；round04 声明探针 16 份代价表；6 种预检探针 0 问题 |
| 第 4 轮 | 无 power 段配置保留错模型名与 IR 标识未归一、测试残留缓存清理分支、测试桩与真实规划输出契约脱节 | 已修复；round04 之后无新一轮复评 | implement §7.1 第 4 轮；round04 快速回归 3309 通过、模拟器全量套件通过、轻量两次重放；新增用例通过 |

　　评审报告项当前未修复 0 条。第 4 轮的修复结果由实施文档第 7.1 节与 round04 基线的回归日志佐证，未进行第五轮复评；完整 79 泳道验收范围与真实厂商重导属于外部条件与待确认事项，列在第八节，不计入未修复评审缺陷。

## 七、与设计的差异
　　本节记录最终实现与设计文档的出入及原因。实现中的主要偏差已登记在实施文档偏差说明中，逐条对照见表 13。

<p align="center">表 13　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design §5.2 | Coefficient.value 为浮点 | 接受数值或字符串，装载时分别校验 | 同时承载数值系数与枚举策略 | 否 |
| design §5.2 | PowerActivity 未列轨迹与来源字段 | 增加 pim_traces_dir 与 zone_bytes_source | 登记来源并标注厂商缺省记账 | 否，按评审 round01 与 round04 |
| design §4.5 | 明细在 dynamic 下 | 同时在 energy_breakdown 顶层提供引用 | 兼顾不同消费方的寻址位置 | 否 |
| design §4.1 | regenerate 复制厂商运行产物到 static | 按规则表复制并登记，批量目录显式排除 | 约 30 万文件与 90 GB 无法逐文件哈希 | 否，按评审 round02 问题 1 |
| design §4.1 | external_outputs 登记路径、原因与校验和 | 增加 role 与 static_copy，声明只含实际写出文件 | 满足角色与校验和要求并消除空声明 | 否，按评审 round02 问题 1 |
| design §4.5 | 功耗开关在共享基础配置 | 基础配置保留开关，系数声明 model_name，场景层与运行时核对 | 范围边界只覆盖 llama2-7b | 否，按评审 round02 问题 4 |
| design §5.3 | 泳道脚本只有执行接口 | 新增只读规划模式环境变量，场景配置新增模型参数 | 让预检与声明从脚本命名规则派生 | 否 |
| design §4.1 | --lanes 直接缩小阶段集合 | 从阶段表派生依赖闭包并自动补 baseline | 扫描阶段缺 baseline 必然失败 | 否，按评审 round02 问题 3 |
| design §4.6 | 独立重算读结果目录下轨迹 | 优先结果目录，缺失回退上级轨迹目录与记录路径 | run_all.sh 轨迹目录在仓库根 | 否 |
| design §7.3 | 收尾执行完整全量一键评测 | 轻量两次、受控全模式与桩序列，全量列 Q2 | 完整 79 泳道为小时级耗时 | 否 |
| design §4.1 | 证据索引三值状态 | 增加 kind 属性与 missing 四值状态 | 区分本次生成缺失与历史外部证据 | 否，按评审 round01 问题 4 |
| design §4.4 | PowerActivity 未列区间来源字段 | 新增 zone_bytes_source 来源标记 | 标注厂商相位路径缺省归桶 | 否，按评审 round01 问题 5 |
| design §4.1 | 重导静态准备执行步骤 2 固定导出阶段 | 与实际执行阶段并集，补 promptshapes 与 smpuvclosedbatch | 覆盖后续泳道会改写的 6 份代价表 | 否，按评审 round03 问题 3 |
| design §4.2 | 模型身份按站点目录登记判定 | 目录登记、config.json 元数据与 IR 标识共用入口 | 覆盖未登记目录与仅 IR 配置 | 否，按评审 round03 问题 4 |
| design §5.3 | 场景模型作用域仅在含 power 段时处理 | 无 model 且无 power 段才短路，其余写名或清名 | 保持无源码解析不变量并写入归属 | 否，按评审 round04 问题 1 |
| design §4.4 | 精化 IR 的 model_id 直接作模型名 | 按已登记映射归一，未登记按未知关闭功耗 | 两仓标识归一规则一致 | 否，按评审 round04 问题 1 |

## 八、当前遗留问题
　　本节汇总当前尚未关闭的外部条件、假设与验证边界，逐条状态见表 14。评审确认的问题已全部修复，表中各项来自实施文档的已知问题与待确认事项、评审验证边界以及本次验证未执行项。

<p align="center">表 14　当前遗留问题</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | 工艺、电压、温度、漏电流与主机功耗系数为公开文献或工程假设 | 绝对功耗量级与不确定度 | implement §6 Q1；review round04 核心目标 2 | 待确认 |
| L2 | 完整 79 泳道全量一键评测未执行，验收范围待确认 | 核心目标 1、4、5 的全量路径实证 | implement §6 Q2；review round04 核心目标 1、4 | 未关闭 |
| L3 | 真实厂商工作区重导未执行，需许可证与长时编译 | 重导模式的真实编译与导出路径 | implement §5.1 K1；review round04 核心目标 1、4 | 未关闭 |
| L4 | 厂商工作区批量目录未逐文件登记或打包 | external_outputs 登记边界 | implement §6 Q4 与 §7.2 | 待确认 |
| L5 | 厂商相位路径功耗计算只有单元测试覆盖 | 厂商相位泳道的功耗产物 | review round02 核心目标 3；design §7.2 | 未验证 |
| L6 | 7B 全量、端到端全流程与模拟器一键流程未在最终基线重跑 | 长跑证据在当前基线的时效 | 6.2 验证项；implement §4.3 | 未重跑 |
| L7 | 第 4 轮修复结果未经第五轮复评 | 评审闭环完整性 | 6.4；review round04 | 待确认 |
| L8 | 原“下面 5 步”的释义未确认，以 run_all.sh 为唯一入口 | 文档说明与流程释义 | implement §6 Q3；request §八 | 待确认 |
| L9 | 历史缺失泳道 pp2-fitted-64-out256 在复用目录中不存在，登记为 missing_external_input | 轻量模式外部输入完整性 | design §八；轻量模式清单 | 已规避 |

## 九、术语表
　　本文术语汇总见表 15。

<p align="center">表 15　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| PIM | 存算一体，把计算放到存储阵列内部完成的技术 | 1.1 |
| 泳道 | 一条独立配置的评测运行 | 1.1 |
| 核对矩阵 | 报告表格、命令、脚本、输入、输出与字段的对照数据 | 1.2 |
| 预检 | 入口启动前核对脚本、输入与配置是否齐全的步骤 | 1.2 |
| 轻量模式 | 复用已有泳道结果并真实执行收尾脚本的入口模式 | 1.3 |
| 独立重算 | 不导入正式功耗模型代码，从结果文件重新计算并比对 | 1.3 |
| 冻结输入 | 提前生成并作为只读输入使用的轨迹与代价表 | 2.1 |
| sidecar | 随主产物保存的辅助数据文件 | 2.1 |
| roofline | 按访存带宽与算力上限估算性能的方法 | 2.1 |
| manifest | 记录命令、输入、退出码与校验和的清单文件 | 2.1 |
| 聚合 | 把各泳道结果按统一公式汇总成机器可读数据 | 3.1 |
| 包含性检查 | 运行前后比对仓库状态，确认输出目录外没有未声明改动 | 3.1 |
| 动态功耗 | 电路翻转消耗的功率，本模型拆为计算、访存、通信三项 | 3.1 |
| 静态功耗 | 漏电流产生的功率，按电压乘漏电电流计算 | 3.1 |
| 能效比 | 每焦耳能量完成的有效运算量，单位为 FLOP/J | 3.1 |
| token | 模型处理或生成的词元 | 3.1 |
| MAC | 乘加运算，本模型按一次乘法加一次加法折算 | 3.1 |
| 敏感性分析 | 把系数与假设在取值范围内变化，观察主指标变化 | 3.1 |
| 模型作用域 | 系数声明的适用模型与场景实际模型一致时才输出功耗 | 3.1 |
| MLPerf | MLCommons 维护的机器学习推理与功耗基准规范 | 3.1 |
| Green500 | 按能效排名的超级计算机榜单 | 3.1 |
| JEDEC | 固态技术协会，发布 DDR5 等存储器标准 | 3.1 |
| 重导模式 | 重新生成静态代价表与设备系数的入口模式 | 3.3 |
| 受限泳道 | 用 --lanes 只跑全模式部分阶段的方式 | 4.3 |
| 证据索引 | 把附录 C 第 21 张表的 E1 至 E74 映射到产物路径与状态的数据 | 4.4 |
| 尝试目录 | 运行产生的 attempt 加随机串目录，名称不可复现 | 4.4 |
| 厂商相位路径 | 读取厂商按模型阶段给出的周期与访存代价表的仿真分支 | 4.4 |
| 测试桩 | 在测试中代替真实脚本的替身脚本 | 4.8 |
| 基线 lane 字段 | 聚合结果 baseline.lane 下的六个核心性能字段 | 6.2 |
| FLOP/J | 每焦耳完成的浮点运算数 | 3.1 |
| TOPS/W | 每瓦每秒能完成的万亿次运算数 | 3.1 |
| UPMEM | 一种商用存算一体内存芯片，此处指其校验器测试套件 | 6.2 |
| host_orchestration | 主机端编排产生的服务时长、访存字节与统计字段 | 3.1 |

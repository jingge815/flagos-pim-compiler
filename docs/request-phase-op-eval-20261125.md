# 需求文档：genesim 评估粒度从 pimmlir 算子级切换到厂商 phase 级算子——端到端链路落地

> 文档编号：request-phase-op-eval-20261125
> 创建日期：2026-11-25
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、flagOS-installers/FlagTree（算子编译器）、/data/fjg/ceva（CEVA 仿真工作区，只读分析）

## 一、需求背景与目标

　　大模型推理→图编译→算子编译→genesim 全流程已经初步打通：`scripts/run_full_pipeline.py:794-795` 已有 `--backend genesim|ceva` 链路开关，CEVA 分支经 `scripts/run_ceva_pipeline.sh` 串到厂商 GC；genesim 侧则通过 `genesim_bridge/cost_extractor.py:576-746` 回填的 `flops_coeffs/data_bytes_coeffs` 符号成本、`conf/ceva_64core_4e.yaml:88-123` 的 `pim.pim_trace_cycle_costs` 周期单价表、以及逐算子 `.pimir.mlir` 指令轨迹，把每个算子的代价**推算**出来（`src/pim/pimir_trace.py:1668-1789` 的 `phase_cycle_breakdown` 按周期表单价乘相位字节数求和）。也就是说，现有评估的代价全部来自我方 pimmlir 推算，没有使用厂商 gml 编译后、`prepare_out` 内不同 phase 层级的子算子实测代价，评估精度因此受限于推算模型的假设。

　　厂商侧素材已经齐备且证据链自洽。GS 编译器逐 phase 时序落在 `/data/fjg/ceva/env/gc_w4/python/raw_profilers/profile_relay2gml_graph_29-10-070032_146132_137819537872192.json`（下称 M1）：顶层为 1 个 `L2_Sequence_0`（54 个 `L2_Task_*` 字典）加 20 个汇总键（`number_of_task=536`、`model_total_processing_and_dma_cycles=10661972`、`cost` 等），每个任务内的 `Layers_view_of_L2_Task` 含 422 个原始算子的逐层 cycle 与字节数；同次运行 `logs/cdnn_net_logger_29_06_59_35_266538/main.log` 首行记录了 `PYTHONHASHSEED: 0`、完整命令行与线程 ID `137819537872192`，与 JSON 文件名后缀逐段吻合。`prepare_out/txt_files`（下称 M2）实测为 424 个文件 = 422 张层参数卡 + `gml_version.txt` + `l2a_version.txt`，与 `net.ini` `[layers]` 的 422 行一一对应。此前本仓曾有自研 prepare_out 生成链，git 考古时间线完整：2026-09-19 `74b9788` 引入 `orchestrator/` 与 `--orchestrate`（先只落 net.ini 清单），2026-09-21 `098f004` 成型（+8489 行，`layer_fields.py` 1660 行完成 23 类层参数卡渲染、`scripts/diff_prepare_out.py` 对拍器），2026-10-29 设计决策废止，2026-11-04 `1226e96`（"support ceva Simulator"）一次删除 14 个文件（orchestrator/ 9 个、diff_prepare_out.py、4 个专用测试），原因是它重复了厂商后端职责（厂商在 `-u 16` 模式下由 `nprm_backend/utils/build_utils.py:858` 自己生成 net.ini）；删除前完整版本在 `1226e96^ = bf5b8a5`，可经 `git show bf5b8a5:orchestrator/<file>` 找回，删除前对拍状态（424/424 文件、域集合 422/422 与参考一致）记录在 `docs/prepare_out-txt-20260919.md` 与 `docs/prepare_out-生成方案-20260919.md`。本需求的核心思路是：不再自研生成 phase 算子，而是把厂商 GS 编译器输出的 phase 级实测代价接入 genesim，把评估粒度从"pimmlir 算子级推算"切换为"厂商 phase 级算子实测"，同时保留旧链路原样可用作为对照基线。

### 核心目标

以下六条逐字取自原始需求，是后续设计、编码、评审各阶段的唯一目标基准，不得擅自扩大或缩小范围：  
1. 打通链路：大模型推理 → 图编译 → 算子编译 → gml+bin（优先复用厂家 `Ceva-NeuProM_source_code/vbu_L2_analyzer_python_sim`，依托厂商工具生成 phase 子算子） → phase 算子 → genesim 大模型推理评估。  
2. 新增编译选项：支持切换评估链路。原有链路：图编译→算子编译(pimmlir)→genesim评估；新链路：图编译→算子编译→gml+bin+phase算子列表→genesim评估，代价计算从 pimmlir 算子推算改为基于 phase 算子。  
3. 建立原始算子到 phase 算子的映射关系，保证图编译、算子编译、genesim 三者之间可一一对应。  
4. genesim 维护原始算子与 phase 算子的映射表，使用 phase 算子的硬件代价完成更精准的性能评估。  
5. phase 算子延时代价取自 GS 编译器输出的 Ceva 仿真时序信息；更新 genesim 的评估模型参数，将原有抽象算子级代价，替换为编译输出的 phase 细粒度算子代价。  
6. 完整落地：大模型推理 → 图编译 → 算子编译 → gml+bin → phase 级算子 → genesim 评估仿真的端到端流程。

　　对六条目标的边界细化仅限一处：新链路中 phase 子算子由厂商工具链生成（gml+bin 送入厂商编译器得 txt 参数卡与 profile JSON），本侧负责生成链路打通、性能采集、映射与 genesim 接入，不复现厂商编译器内部逻辑。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按「数据采集与代价表 → 映射 → genesim 接入 → 链路开关 → 端到端 → 可证明性资产」的顺序组织，前者依次是后者的输入：没有可信的 phase 代价数据，映射与接入无从谈起；没有映射，genesim 无法把实测代价绑定到自己的算子；没有链路开关，新旧两条链路无法对照验证。

**R1（P0）phase 算子性能数据采集与代价表生成**

　　本功能点解决"phase 代价数据从哪里来、如何取信"的问题，是全部后续工作的数据地基。现状是 genesim 的三层代价全部为推算：`models/llama2_7b_pimir.ir` 的符号成本由 `genesim_bridge/cost_extractor.py:405-445` 两点拟合，`conf/ceva_64core_4e.yaml:88-123` 的周期单价表（LOAD:12/STORE:10/MAC:0.000244…）来源标注为拟合值，`src/pim/pimir_trace.py:1668-1789` 的 `phase_cycle_breakdown` 按周期表单价乘相位字节数求和——没有一项直接来自厂商 GS 编译器输出。厂商侧素材实测齐备：M1 的每个 `L2_Task` 携带 `L2_task_total_processing_cycles`、`L2_task_total_input/output/weights_dma_*_cycles` 等分口径周期与 `Layers_view_of_L2_Task` 逐层明细；`configuration` 字段记录 `engine_count=4`、`frequency=1250`、`L2 size 8MB`、`bytes per cycle from DDR 162`，正是 genesim Ceva 后端应对齐的硬件参数；逐 task 硬件实测另有 `/data/fjg/ceva/runs/CycleEstimation.csv`（115 万行，Unit Name/Task ID/Start Cycle/End Cycle/Pure Cycles Num/Total Cycles）。落盘逻辑已核实：`/home/jgfeng/ceva/392111_E2E_Llama2_package/Ceva-NeuProM_source_code/vbu_L2_analyzer_python_sim/src/memory_devices/DDR.py` 的 `send2processor()` 定义于第 200 行、JSON 落盘块在 313–336 行，文件名规则 `profile_<model>_<日-月-时分秒>_<pid>_<线程ID>` 与 M1 文件名逐段吻合。本功能要求实现一个 phase 数据采集器：解析 M1 提取逐 phase 算子清单与 cycle/DMA/字节字段，用 M3 main.log 的命令行、线程 ID、输出文件名后缀做证据链校验；以 M1 数值整理 phase 子算子代价表（含 type、shape、cycles、dma_cycles、byte_counts），表结构按硬件配置参数化（engine 数、单 Engine 8K/32K 规格），使临时 4×8K 到量产 32K 的切换是数据变更而非代码变更，32K 参数位仅预留；缺失字段显式留空并标记，禁止编造填充。逐 phase 数值如何聚合才等于端到端延时（逐 phase 求和、考虑 DMA 与计算重叠、取关键路径等候选），以"复现 CEVA 端到端总延时"为目标函数做原型对比后推荐最简者。本文以「采集器对冻结基准 JSON 输出的逐 phase 数值与文件字段逐一一致、代价表带 checksum 可复现、聚合残差及解释落入报告」作为验收判据。

**R2（P0）原始算子↔phase 算子映射建立与三方可追溯**

　　本功能点解决"genesim 的每个原始算子如何对应到厂商的哪些 phase 代价条目"的问题，是核心目标 3 与 4 的载体。原始需求断言"顶层算子到 phase 级算子的映射关系不对外"，本轮实测发现映射线索实际可从 M1 提取：`Layers_view_of_L2_Task` 把 54 个 L2_Task 映射到 422 个唯一原始算子，每个算子条目带 `layer_id`、`original_parameters`（`node_id`、`name`、`op_type`、`input_buffer` 文件名）与逐层 cycle/字节数，op_type 分布为 Fake_Activation 106、Lut 101、GlobalMaxPool 69、MatMul 64、Mask 32、GlobalAveragePool 32、Gemm 7、Mul 5、Add 4、RMSNorm_vpu 2。本仓已有对齐锚点：`gml_bridge/ceva.py:699` 的 `align_to_vendor` 与 `:1121` 的 `publish_vendor_labels` 做逐节点厂商对齐，`contracts/compile_slots.py` 是 prepare_out 尺寸真源，`contracts/op_semantics.py` 是助记符唯一真源。但有一个实测基线事实必须先解决：M1（prompt_v2 运行）与 M2（decode_block_0 参数卡）同构不同号——双方各 422 层、命名模式相同，节点号重叠仅 2 个（如 `RMSNorm_params_189` 对 `RMSNorm_params_197`），分属两次编译产物，直接对账会对不上。本功能要求：首先在**同一 gml 源**上完成厂商编译（产出参数卡与 profile JSON），再以 `Layers_view_of_L2_Task` 的 `original_parameters`（node_id/op_type/buffer 名）与图编译 GML 节点、FlagTree 产物、genesim IR 的 `op_id` 建立映射表，保证图编译、算子编译、genesim 三者一一对应、逐层可追溯；M2 参数卡经 `net.ini` 层序与层名、文件名内 `qidx`/`params_<id>`/`phase<P>` 标记归位；被删自研链的层展开与编号管线（`expand_layers` 200 节点→422 层、`assign_ids`、`layer_fields.py` 23 类层字段填充）是映射重建的直接复用起点（时序贪心对齐、(type, shape) 签名匹配、复用被删补丁逻辑三条候选路线的对比属下游实验 E2）；FlagTree `ExpandPhases.cpp` 的相位展开（DQ 4 相、Softmax 5 相、RoPE 3 相，`pim.phase-bytes` 属性为逐相字节数真源）与厂商 phase 划分的对应关系可作核对子集；DMA 类 phase 可能跨原始算子共享，归属规则须显式定义；映射质量用可核对子集上的覆盖率与准确率度量，映射覆盖不到的算子显式列出缺口，禁止自称"对上了"。本文以「同一 gml 源下映射表逐条可追溯到 文件:字段、genesim 报告中每个原始算子能追到 phase 代价条目、缺口清单显式输出」作为验收判据。

**R3（P0）genesim 评估内核接入 phase 级代价并更新 Ceva 后端参数**

　　本功能点是核心目标 4 与 5 的落地位置，改造对象是 genesim 的代价消费面。现状有三点必须指出：其一，genesim 已有一套 phase 机制，但语义是 pimmlir `#pim.phase_spec` 相位链（unit ∈ vpu/activation/kantor/combiner/fpsu 等）的**推算**（`src/vpu/vpu.py:561-627` 的 `_static_phase_metrics`、`src/pim/pimir_trace.py:1668-1789`），与厂商 phase 子算子是两个同名不同义的概念，设计时须命名区分，避免下游混淆；其二，genesim 已预留成本 sidecar 通道但空置——`conf/ceva_64core_4e.yaml:33` 的 `scheduler.cost_sidecar_file` 为空，读取与校验在 `src/config_loader.py:2226-2243`，消费台账与覆盖校验在 `src/scheduler/gene_sim_scheduler.py:2789-2826`，`src/hardware_profile.py:56-66` 已有 `cost_sidecar_sha256` 绑定字段，这是现成的接入面；其三，conf 的 Ceva 参数与厂商输出存在口径差：conf 用 `pim.clock_period_ns: 1.3333`（750 MHz），M1 `configuration.frequency` 为 1250，两者必须先厘清哪个是 GS 编译器输出的对齐基准。本功能要求：将 R1 代价表与 R2 映射表接入 genesim，使 phase 算子在 Engine 内的执行延时取厂商输出的黑盒固定值（Engine 内部 Tensor 并行不建模，DPU 之间经 Host SOC、DDR 接口的访存与通信延时仍是建模重点）；按厂商输出更新 `/data2/jgfeng_data2/ywci/genesim/conf` 下 Ceva 参数，使其与 GS 编译器输出的 cycle、时序数据一致（原验证标准⑤）；"把 Ceva 仿真 phase 数值直接写入 genesim 配置文件查表"与"拟合参数化模型"两条路线做精度与泛化对比后推荐其一（原文验证标准③所述直接写入是候选实现之一）；新链路任何环节数据缺失（JSON 字段变化、bin 缺失、映射覆盖不全）必须显式报错退出，禁止静默回退到旧链路推算值。本文以「新链路 `results/summary.json` 数值可逐算子溯源到 phase 代价条目与映射表行、人为切断数据源时仿真启动即报错而非回退、conf 参数与厂商输出对齐表逐项核对一致」作为验收判据。

**R4（P0）新增评估链路切换编译选项并串联三仓**

　　本功能点落实核心目标 2，要求新旧两条链路可切换且旧链路零变化。现状是切换基建大半已存在：`scripts/run_full_pipeline.py:794-795` 已有 `--backend genesim|ceva`，CEVA 分支三步（`export_gml.py --ceva-reference` → `verify_gml_artifact.py --ceva-manifest` → 厂商工作区 `run_all.sh --gml-bundle`）在 `run_full_pipeline.py:763-770`；`scripts/export_gml.py:384-393` 已有 `--ceva-reference/--num-ceva/--strategy` 参数；genesim 侧 `run_all.sh` 在当前未提交改动中已把 PROFILE/PLACEMENT/TRACE 环境变量化；调优链 `tune/config.py:152-153` 已有 `placement.evaluation_backend` 字段。同时有一个解放性的实测结论：FlagTree 仓**无需改动**——它不产 gml+bin（GML 文本与 bin 由本仓 `gml_bridge/export.py` 写盘），不含任何 Ceva 调用代码（grep 零命中），phase 相位数真源经 `opcompiler_bridge/phase_source.py` 回传的既有机制保持不变。本功能要求新增一个评估链路切换选项（命名与默认值见第八节 U3，保守建议默认走旧链路），在既有 `--backend` 或 cost sidecar 配置面上以最小侵入方式串联 pim-compiler→FlagTree→genesim：旧链路 = 图编译→算子编译(pimmlir)→genesim 评估，保持原样作为对照基线；新链路 = 图编译→算子编译→gml+bin+phase 算子列表→genesim 评估，代价计算从 pimmlir 算子推算改为基于 phase 算子。切换机制的候选形式（CLI flag / 配置文件 / 环境变量在三仓库间的串联）由下游做侵入性与回归面积对比后推荐。本文以「开关两态下旧链路产物逐字节不变、新链路缺任一环节产物时显式报错、单测覆盖两态分支」作为验收判据。

**R5（P0）端到端流程贯通验证**

　　本功能点落实核心目标 1 与 6：完整跑通"大模型推理 → 图编译 → 算子编译 → gml+bin → phase 级算子 → genesim 评估仿真"。现状是这条链路的每一段都已单独存在但没有串成 phase 评估闭环：gml+bin 产出经 `export_gml.py --ceva-reference`（65 张子图 + bundle 清单），厂商编译消费在 `/data/fjg/ceva`（GC 编译 + L2A 分析器，完整仿真约 4.5 小时且需 License 服务器 27000@172.16.10.198，单次 run 的 ddr_output 约 27G）；而 genesim 至今从未消费厂商 phase 数据。本功能要求把 R1–R4 串成可执行的一次端到端流程：以 llama2_w4a8 decode block 为默认 workload（范围扩展见第八节 U4），从大模型推理产物出发，产 gml+bin、送厂商工具得 phase 参数卡与 profile JSON、采集代价、建映射、genesim 以 phase 级代价完成一次完整仿真评估。端到端验证须可重复执行且各环节产物带身份校验（沿用既有 `verify_sidecar_freshness`/`verify_trace_provenance` 模式，`scripts/run_full_pipeline.py:521-547`）。本文以「第五节验收命令清单全部通过、新链路端到端至少完整跑通一次且每次产物可追溯」作为验收判据。

**R6（P1）三方对照评估与可复现资产**

　　本功能点使"结果是对的"不依赖实现者本人。现状是 CEVA 实测数据（`/data/fjg/ceva/runs/` 各次实验、`CycleEstimation.csv`）与 genesim 评估数字之间没有系统性对照，也没有冻结的基准数据集，对齐无法证伪。本功能要求：冻结 ground truth 数据集（M1/M2/M3 样本 + 采集器输出 + 代价表 + 映射表，带 checksum 与环境记录，附一键重放脚本，利用已核实的确定性前提 `PYTHONHASHSEED: 0` 保证两次运行逐字节一致）；产出三方对照报告——同一 workload 下 pimmlir 估算 / phase 级 genesim 评估 / CEVA 实测逐原始算子对照，给出 top-N 误差清单与误差分布（不只报均值）；基于实测数据缺口生成厂商咨询问题清单并附优先级（例如逐 phase 访存大小明细、映射关系文档、编译流程说明）。本文以「第三人凭脚本与 checksum 重跑得到同一结论、对照报告含逐原始算子误差分布与 top-N、咨询清单逐项对应实测缺口」作为验收判据。

### 2.2 核心流程

　　新链路的执行顺序是：首先由图编译与算子编译产出 gml+bin（`export_gml.py --ceva-reference` 已具备），随后把 gml 送入厂商工具链（优先复用厂家 `Ceva-NeuProM_source_code/vbu_L2_analyzer_python_sim`，经 L2A 调用 `ceva_test_app + libFSimulator.so` 对每个 phase 子算子做确定性硬件建模），得到 prepare_out/txt_files 参数卡与 raw_profilers 的 profile JSON 两类产物；采集器从 profile JSON 提取逐 phase 周期与字节字段，用 main.log 证据链校验后生成 phase 子算子代价表；映射器以 `Layers_view_of_L2_Task` 的 original_parameters 与同一 gml 源的图编译节点对齐，建立原始算子↔phase 算子映射表；genesim 经 cost sidecar 通道读入两张表，仿真时对每个原始算子按映射查到 phase 代价条目，Engine 内延时取黑盒值，DPU 间访存与通信按既有模型计算，最终输出 summary 与逐算子对照报告。整个流程中旧链路（pimmlir 推算）保持原样并行可用，两态由编译选项切换，所有交接沿用三仓既有的文件协议（subprocess + JSON sidecar），不引入新的运行时依赖。实施顺序遵循"先取证再设计、先设计再编码、先让旧链路可对照再切换新链路"：先冻结 ground truth 并验证确定性重放，再建映射与代价表，再接入 genesim，最后开开关做三方对照。

### 2.3 边界定义

　　本需求包含：`/data2/jgfeng_data2/ywci` 下三个仓库的代码改动（flagos-pim-compiler、genesim、flagOS-installers/FlagTree）；对 `/data/fjg/ceva`（env/gc_w4、runs 目录性能评测数据）、`/home/jgfeng/ceva`（L2A 源码与厂商包）、`/data/fjg/flagOS`（xinfangzhou-resource 参考产物）的只读分析；phase 数据采集、映射、代价表、genesim 接入、链路开关与验证资产。本需求不包含：厂商底层编译器内部编译逻辑的复现（闭源，phase 算子由厂商工具产出）；32K 量产 Engine 建模（本期按临时 4-Engine 过渡配置、单 Engine 8K 开展，32K 参数位仅预留）；Engine 内部（核内）Tensor 并行建模（phase 算子在 Engine 内的执行延时取黑盒固定值）；pimmlir 旧评估链路的修改、降级或删除（历史行为不算问题，必须保持可用）；数值正确性链路的任何改动（NumpyBackend 与 PyTorch 逐元素对拍维持现状）；32K 之外的硬件形态扩展以及 prefill、其他模型/精度的验收扩展（是否纳入本期见第八节 U4，默认仅 llama2_w4a8 decode）。三仓工作区现存未提交改动（pim-compiler 10 个文件 +139/-50 与约 45 个未跟踪文件、genesim 12 个文件 +240/-88，含 ceva_64core 系列配置与 tune 相关脚本）是本任务基线，禁止回退或删除。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　本需求横跨两个实施仓库与一个零改动仓库，改动集中在「数据桥、仿真内核消费面、配置、入口编排」四类位置，逐仓影响如下表所示，其中 FlagTree 的零改动结论是本轮实测给出的解放性约束。

| 仓库 | 位置 | 现状与本轮动作 |
| --- | --- | --- |
| flagos-pim-compiler | `genesim_bridge/`（`cost_extractor.py:576-746` 导出模式） | 现有符号成本导出；新增 phase 代价表/映射表导出脚本，沿既有文件协议落盘 genesim 可读文件 |
| flagos-pim-compiler | `scripts/run_full_pipeline.py:794-795`、`scripts/export_gml.py:384-393` | 已有 `--backend` 与 CEVA 链参数；新链路开关挂载于此或其子选项 |
| flagos-pim-compiler | `contracts/`（`compile_slots.py`、`ceva.py:15-46`、`profiles/ceva_*.json`、`hardware_profile.py:102` 的 cycle_costs） | prepare_out 尺寸真源与 Ceva 子图契约已存在；映射 schema 与代价表契约优先落此处 |
| flagos-pim-compiler | `paths.json` | `ceva_workspace`/`ceva_reference_dir` 等站点路径已定义，新增厂商产物路径沿此模式 |
| genesim | `src/config_loader.py:2226-2243`、`src/scheduler/gene_sim_scheduler.py:2789-2826` | `cost_sidecar_file` 通道空置；启用并扩展为 phase 代价数据面 |
| genesim | `src/pim/pimir_trace.py:1668-1789`、`src/vpu/vpu.py:561-627` | 相位推算逻辑所在；新链路改为消费外部实测值，推算路径保留给旧链路 |
| genesim | `conf/ceva_64core_4e.yaml`（周期表 L88-123、时钟 L68、engines L179-184） | Ceva 参数按 GS 编译器输出对齐；口径差（频率）先厘清再改 |
| genesim | `run_all.sh` | 未提交改动已环境变量化；回归入口保持 |
| FlagTree | 全仓 | 实测无 Ceva 代码、不产 gml+bin；本期预期零改动 |
| 只读区 | `/data/fjg/ceva`、`/home/jgfeng/ceva`、`/data/fjg/flagOS` | 仅分析引用，任何修改禁止 |

2. **潜在技术风险与应对建议**

　　最大的技术风险是数据口径与版本错位：M1 的 `configuration.frequency=1250` 与 genesim conf 的 750 MHz 口径不一致，若不先厘清会把对齐建立在错误的时钟换算上，应对是在冻结 ground truth 时显式记录两处口径并以 GS 编译器输出为对齐基准（待确认事项 U7）。其次是 M1 与 M2 分属不同编译产物的同构不同号问题，直接用现有参考产物对账必然失败，应对是同一 gml 源重跑厂商编译再采集。第三是 L2A 重放的环境依赖：厂商工具需 License 与特定环境，完整仿真约 4.5 小时，日常验证只能依赖分析器级别的快速重放（raw_profilers 生成无需完整仿真），完整仿真仅在收尾对照时执行一次。第四是概念混淆风险：genesim 既有 `phase_spec` 相位链与厂商 phase 子算子同名不同义，命名不加区分会让后续评审与日志排查持续踩坑，应对是在契约字段命名上显式区分（如 vendor_phase）。第五是工作区基线风险：两仓未提交改动（ceva_64core 配置、tune 脚本、机器形状白名单等）是 1121 需求的在途工作，本需求的改动必须叠加在其上而非覆盖，收尾时按仓报告净增删行数以便区分两个需求的影响面。最后是评估精度期望管理：厂商侧仅能从日志拿到算子形状、类型、计算延时、DMA 延时，缺完整访存大小等细节的缺口由 R1 的字节字段提取与 E5 敏感性实验量化，无法闭合的部分进厂商咨询清单而不是编造。

## 四、非功能需求

　　可复现性：冻结 ground truth 数据集带 checksum 与环境记录，附一键重放脚本；确定性前提已有实测依据（main.log 首行 `PYTHONHASHSEED: 0`），分析器重放要求两次运行逐字节一致。　　可审计性：每个 phase 代价数值都能指认到具体文件的具体字段（如 M1 的 `L2_Task_N.Layers_view_of_L2_Task.<layer>.layer_total_processing_cycles`），每个链路行为结论附带一条可重跑的复现命令；映射表逐条记录来源字段。　　兼容性：旧链路行为除新增开关外零变化，pim-compiler 232 个快速回归用例与 genesim `run_all.sh` 全绿；`pim.pim_trace_cycle_costs` 既有校准链（`scripts/calibrate.py`、`src/ceva_validation.py`）保持可用。　　失败语义：新链路任何环节的数据缺失、schema 变化、映射覆盖不全都显式报错退出，禁止静默回退到旧链路或默认值兜底。　　通用性：采集、映射、对齐逻辑必须通用，不做 case 定向适配；对单一 workload 的适配一旦出现须作为缺陷处理。　　改动纪律：优先在现有代码上修改，先搜索再写、最小实现、不预造抽象、单文件优先、删优于加；每个新 shell 先激活环境再 import torch。

## 五、验收标准

1. **回归判据**

　　验收命令按仓归类如下，标注了执行频率：频繁跑的命令在每轮改动后执行，收尾命令在整个任务收尾阶段各只跑一次。严禁小时级命令反复执行：7B 全量回归与 genesim `run_all.sh` 只在收尾各跑一次，CEVA 完整仿真（约 4.5 小时、需 License）不在本任务验证清单内，仅在需要端到端对照时按厂商工作区流程单独执行。

```bash
# flagos-pim-compiler 快速回归（约16秒，232个用例，可反复跑；每个新 shell 先激活环境）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python -m pytest tests/ -q -k "not llama2_7b"

# flagos-pim-compiler 7B 全量回归（收尾单独跑一次）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python -m pytest tests/ -q -k "llama2_7b"

# flagos-pim-compiler 快速验证单一层（约1分钟，适合频繁跑）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python scripts/export_gml.py --layers 1 --seq-len 16 --out-dir /tmp/gml_out

# flagos-pim-compiler 全流程（收尾或大改动后跑）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python scripts/run_full_pipeline.py --num-stages 4

# genesim 回归（run_all.sh 收尾跑一次）
cd /data2/jgfeng_data2/ywci/genesim && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && ./run_all.sh
```

2. **快速端到端验收**

　　日常冒烟采用单层 llama2（`export_gml.py --layers 1 --seq-len 16`，约 1 分钟）验证 gml+bin 产出完好；phase 链路接入后，新增冒烟步骤为对该产物运行厂商分析器级采集（不经完整仿真）并检查 phase 代价表与映射表的结构完整性（逐字段非空、映射覆盖率达标、checksum 生成）。完整 block 的端到端对照在收尾执行。单层与完整 block 的覆盖度/时长比由下游按数据推荐日常验证用例（E7），推荐结论写入交付报告。

3. **逐项验收条件**

　　逐项对应原文六条验证标准：① 稳定输出 prepare_out/txt_files 等价物——新链路对指定 gml 产出的 phase 参数卡与 profile JSON 能和 Ceva 每个 phase 级性能数据对上（经 M3 证据链校验），生成逻辑通用而非 case 定向适配（对应 R1/R5）；② 原始算子到 phase 算子的映射在图编译、算子编译、genesim 链路内一一可追溯（对应 R2，验收判据见 R2）；③ genesim 维护映射关系并用 phase 算子代价评估，Ceva 仿真 phase 数值可直接写入 genesim 相关配置文件（候选实现之一，对应 R3）；④ 基于 Ceva 模拟器输出整理 phase 子算子代价表并与仿真结果对齐，完成评估粒度从算子级向 phase 级切换（对应 R1/R3）；⑤ genesim Ceva 后端配置（`conf/ceva_*.yaml`）与 GS 编译器输出的 cycle、时序性能数据保持一致（对应 R3，逐参数对齐表核销）；⑥ 原有功能回归通过（第 1 条回归判据全部命令按频率执行且全绿）。

4. **性能判据**

　　对照指标在本任务内固定：逐 phase 相对误差、逐原始算子聚合误差、端到端块延时误差与分位数（P50/P90）。比较边界为同一 workload、同一 gml 源、同一硬件配置（4 Engine 8K 过渡配置）。三方对照（pimmlir 估算 / phase 级 genesim / CEVA 实测）的误差数字阈值属产品决策，本期先产出基线测量再定承诺值（见第八节 U1），本需求只锁定指标定义与测量方法，不锁定数字。

5. **不回归判据**

　　必须保持的既有行为包括：pimmlir 评估链路全路径可用且结果与切换开关引入前一致；`--use-opcompiler` 校验模式行为不变；genesim 在无 cost sidecar 配置时行为与现状一致（空插槽语义不变）；CEVA 严格模式"禁止回退内置默认值"的约束不因新数据源引入而放松。出现以下情形之一即视为验收无效：旧链路产物字节变化且无解释、回归用例被删改、新链路失败时静默走旧链路、对只读目录产生任何写入。

## 六、调研补充信息

　　相关需求谱系与本文的关系：`request-ceva-llama2-7b-20261028` 打通我方 gml 上厂商仿真器并废止自研 prepare_out 链（其设计 §4.14 是被删补丁的直接记录）；`request-ceva-genesim-hw-align-20261106` 建立 genesim 与 CEVA 硬件对应的配置与评估模型；`request-multi-ceva-cascade-20261114` 扩展多核级联并留下 `run_ceva_pipeline.sh` 一键入口；`request-ceva-perf-bottleneck-20261121` 用真机日志拟合 genesim 代价参数并做瓶颈扫描。本文与 1121 需求互补而不重叠：1121 拟合的是抽象模型参数（时钟、带宽斜率、MAC 单价），本文替换的是代价粒度本身（算子级推算 → phase 级实测），两者共用 `contracts/profiles/ceva_*.json` 与 genesim conf 的参数源但改动面不同。厂商侧可用文档资产（只读）：`/data/fjg/flagOS/xinfangzhou-resource/` 下 `Ceva-NeuPro-M_High_Level_ArchSpec_V1.6.6.GA.pdf`、`VBU-GML Structure-281025-031239.pdf`、`VBU-L2A Output Directory-210926-033019.pdf`、`NPM_SP100.tdf`。M1 profile JSON 的关键字段结构如下表所示，是 R1 采集器与 R2 映射器的直接输入。

| 字段路径 | 含义 | 实测值示例 |
| --- | --- | --- |
| `L2_Sequence_0`（顶层） | phase 任务序列，下挂 L2_Task_N | 54 个任务字典 |
| `L2_Task_N.L2_task_total_processing_cycles` 等 | 逐任务分口径周期 | 计算/DMA/weights 各口径 |
| `L2_Task_N.Layers_view_of_L2_Task` | 任务→原始算子映射与逐层明细 | 422 个唯一算子名 |
| `…<layer>.original_parameters` | 原始算子身份（node_id/op_type/buffer 名） | `RMSNorm_params_20, RMSNorm_vpu` |
| `…<layer>.layer_input/output/weights_byte_count` | 逐层访存字节数 | input 8388608 |
| `model_total_processing_and_dma_cycles` | 模型级汇总周期 | 10661972（=cost） |
| `configuration` | 硬件配置快照 | engine_count=4, frequency=1250 |

　　UPMEM 架构论文（原文指定参考 M7）的结论在本期仅作 Host-DPU 带宽与传输数据量关系模型的建模参考，不引入代码；其适用前提是 PIM 访存经由内存通道转置交织、带宽随数据量减小而降低的形态与 CEVA Host 链路相似，该相似性未经实测，使用时须在报告中声明。

## 七、本轮实测对既有结论的修正

1. 原结论「docs/spec.md 有 2494 行」：实测 `docs/spec.md` 现为 91 字节占位文件，内容仅一行指向 `/media/disk/fengjingge/src/tmp/存算一体大模型推理编译器技术方案.md`，该路径未挂载不存在；`docs/spec-index.md` 的行号表是历史索引，正文暂不可读。依据：`wc -c` 与 `cat` 实测。影响：涉及 spec 正文约束的设计输入需向任务发起人索取原始文档或以既有 docs/*.md 为准。  
2. 原结论「顶层算子到 phase 级算子的映射关系不对外」：实测厂商 profile JSON 的 `Layers_view_of_L2_Task` 已暴露 L2_Task→原始算子（含 node_id/op_type/buffer 名）的归属关系，映射线索可提取；但"厂商编译器闭源、无法复现编译逻辑"的原结论仍成立。影响：R2 的映射重建以 JSON 提取为主、签名匹配兜底，而非纯算法猜测。  
3. 原结论「缺少完整访存大小等细节」：实测 M1 逐层含 `layer_input_byte_count`/`layer_output_byte_count`/`layer_weights_byte_count` 等字节字段（如 RMSNorm_params_20 input=8388608B），至少对该数据源成立；日志侧缺口的原结论不变。影响：E5 敏感性实验的输入比预期更充分，厂商咨询清单该项优先级可下调。  
4. 原结论「424/422/420 个子算子」口径不一：实测 txt_files 共 424 个文件 = 422 张层参数卡（文件名含 `params_`）+ `gml_version.txt` + `l2a_version.txt`，`net.ini [layers]` 恰 422 行。依据：`find -type f` 计数、`grep -c "^layer"`。  
5. 原结论「prepare_out/txt_files … 能够和 ceva 的每个 phase 级性能数据对的上」：实测 txt 参数卡是 162 行硬件建模输入参数（尺寸/stride/buffer 布局等），**不含周期值**；周期与时序数据在 raw_profilers 的 profile JSON 中。两者经层名/层 id 关联而非同文件承载。影响：验收标准①的"对的上"要落到参数卡与 JSON 的关联校验，而非单文件自含。  
6. 原结论「`DDR.py` 的 `send2processor()` 对应代码行 313–338」：实测函数定义在第 200 行，JSON 落盘块（`os.makedirs raw_profilers` 到 `json.dump`）在 313–336 行；原行号对落盘块基本准确，函数入口行号需补注。依据：`grep -n` 实测。  
7. 原结论隐含 M1 与 M2 为同一运行产物：实测两者同构不同号（各 422 层、命名模式一致、节点号重叠仅 2），M1 属 prompt_v2 运行、M2 属 decode_block_0 目录，且 M2 的 naive_runner.log 为 0 字节。影响：三方对账前必须先在同一 gml 源上重跑厂商编译，现有参考产物只能作格式参考不能作数值基准。  
8. 原结论「genesim 评估内核从算子级改造为 phase 级」的对象认知：实测 genesim 已有 `#pim.phase_spec` 相位机制但其语义是 pimmlir 相位链推算，与厂商 phase 子算子同名不同义；改造实质是给 genesim 增加厂商实测 phase 代价的第三条数据通道（cost sidecar 插槽已预留），不是从零新建 phase 概念。git 考古另证实 prepare_out 相关代码从未在 genesim 仓落地（三仓全历史 `-S prepare_out/txt_files` 检索仅 flagos-pim-compiler 有命中）。  

## 八、待确认事项

1. 验收阈值（U1）：phase 级与端到端误差的具体数字承诺属产品决策；本期先出三方对照基线测量，阈值待用户拍板后再写入验收。  
2. 旧链路去留（U2）：pimmlir 评估链路按长期双轨共存处理（保守解释，符合"原有链路必须保持可用"的硬性要求），是否设弃用时间表由用户决定。  
3. 新编译选项命名与默认值（U3）：保守默认走旧链路（新链路显式开启），命名建议随既有 `--backend` 模式（如 `--backend genesim --cost-source phase` 或等价形式），最终由设计阶段在候选形式对比后定，不影响本需求成立。  
4. 本期 workload 范围（U4）：按最保守解释仅验收 llama2_w4a8 decode block_0；prefill、其他模型/精度是否纳入本期验收待用户拍板。  
5. 厂商沟通节奏（U5）：厂商咨询问题清单由本任务基于实测数据缺口生成并交付，是否发出及何时发出由用户掌握。  
6. 32K 参数位（U6）：代价表按硬件配置参数化并预留 32K 量产版参数位，但 32K 数值本期不填、不验证（硬件未就绪，按临时 4-Engine 8K 过渡配置开展）。  
7. 频率口径（U7）：M1 `configuration.frequency=1250` 与 genesim conf `clock_period_ns=1.3333`（750 MHz）不一致；按最保守解释，genesim 对齐基准取 GS 编译器输出（数据同源优先），1250 与 750 的差异（可能分别是分析器建模频率与真机频率）列入厂商咨询清单。  
8. 映射表与代价表的落盘位置（U8）：候选为 pim-compiler `contracts/profiles/`（仓规唯一真源）或 genesim conf 侧直接写入（原文验证标准③所述）；按最保守解释，数据真源放 contracts 侧、genesim 侧经 sidecar 通道消费，具体由设计阶段定。  

## 九、附原始需求描述

# 背景
当前已经初步打通大模型推理→图编译→算子编译→genesim 全流程。但现有 genesim 拟合评估代价，是基于 pimmlir 推算算子代价，**没有使用厂商 gml 编译后、prepare_out 内不同 phase 层级的子算子**（示例路径：`/data/fjg/flagOS/xinfangzhou-resource/llama2_w4a8_decode_block_0/prepare_out/txt_files`）。
之前有补丁可以生成 prepare_out 下相关文件，后续做了修改删除，相关变更记录在 git 里可追溯。

# 目标
1. 打通链路：大模型推理 → 图编译 → 算子编译 → gml+bin（优先复用厂家 `Ceva-NeuProM_source_code/vbu_L2_analyzer_python_sim`，依托厂商工具生成 phase 子算子） → phase 算子 → genesim 大模型推理评估。
2. 新增编译选项：支持切换评估链路。原有链路：图编译→算子编译(pimmlir)→genesim评估；新链路：图编译→算子编译→gml+bin+phase算子列表→genesim评估，代价计算从 pimmlir 算子推算改为基于 phase 算子。
3. 建立原始算子到 phase 算子的映射关系，保证图编译、算子编译、genesim 三者之间可一一对应。
4. genesim 维护原始算子与 phase 算子的映射表，使用 phase 算子的硬件代价完成更精准的性能评估。
5. phase 算子延时代价取自 GS 编译器输出的 Ceva 仿真时序信息；更新 genesim 的评估模型参数，将原有抽象算子级代价，替换为编译输出的 phase 细粒度算子代价。
6. 完整落地：大模型推理 → 图编译 → 算子编译 → gml+bin → phase 级算子 → genesim 评估仿真的端到端流程。

# 实现思路
整体思路是：我们的图编译器（pim-compiler,flagtree）生成gml+bin，然后用外部厂商（ceva）的编译器生成：子算子（424多个）文件->genesim模拟器仿真？ genesim模拟器仿真拟合参数，参照ceva对：子算子（420多个）文件实际评估的数值。
1. phase 级延时数据来源：重点分析 `/data/fjg/ceva/env/gc_w4/python/raw_profilers/profile_relay2gml_graph_29-10-070032_146132_137819537872192.json`。该文件由 gml 送入 GS 编译器后生成，需要梳理其原理，确定 phase 算子性能值的提取方式，以及如何映射到 genesim 的 Ceva 后端。
    - 数据链路：L2A 通过 pybind 调用 CEVA L1 Analyzer（`ceva_test_app + libFSimulator.so`，"U6 analyzer"），对每个 phase 子算子做确定性硬件建模；
    - 落盘逻辑：由 `L2A/src/memory_devices/DDR.py` 的 `send2processor()` 完成 dump，对应代码行 313–338；
    - 校验依据：同一次运行的 main.log 首行包含完整命令行、线程 ID，和输出文件名后缀匹配，证据链自洽。
2. prepare_out/txt_files 生成逻辑：由 Ceva 侧 gml 文件送入 GS 编译器生成，无完整源码。参考路径：`/home/jgfeng/ceva/392111_E2E_Llama2_package/Ceva-NeuProM_source_code`、`/home/jgfeng/ceva/`，可查看 gml 到 L2 代码的转换逻辑作为参考。整体顺序：图编译+算子编译输出 gml+bin → 厂商底层编译器转为 L2A → 再生成最终 bin。
3. 整体实施路线：先研读 `Ceva-NeuProM_source_code` 和相关目录，理清 prepare_out/txt_files 的生成原理；明确 phase 算子性能的采集与提取流程；把 phase 算子性能值映射接入 genesim Ceva 后端；最后增加编译选项，切换到新评估链路。
4. 链路变更要点：原有链路：图编译→算子编译(pimmlir)→genesim评估；新链路：图编译→算子编译→gml+bin→phase级算子（厂家（ceva）编译生成，而不是pim-compiler或flagtree生成）→genesim评估。改动范围包含：phase算子生成能力、phase算子性能指标采集、genesim评估内核从算子级改造为phase级，同步更新代价表与评估模型。

# 和厂商对齐关键信息
1. 编译评估链路变更：原有链路为图编译→算子编译（pimmlir）→genesim 评估；新链路调整为图编译→算子编译→gml+bin→phase 级算子→genesim 评估。配套改动包含：phase 级算子生成、phase 级算子评估指标获取、genesim 由算子级评估改为 phase 级算子评估，同步修改代价值列表与评估模型。
2. Host 与 DPU 带宽特性：Host 端到 DPU 带宽参考 UPMEM 架构论文，带宽和传输数据量强相关；Host 访问 PIM 实测带宽仅三十多 GB/s，远低于理论 DDR 带宽上限。瓶颈在于数据需要转置、交织处理，且不支持要求节点数据完全一致的 broadcast 广播指令；同时带宽会随数据量减小进一步降低。
3. 存储结构说明：L1、L2 不是通用缓存，是可直接寻址的独立 SRAM 区块；控制盒自带缓存容量很小，不参与核心计算。
4. 硬件版本差异：硬件规格分临时测试版与量产目标版。现阶段验证使用临时配置：共 4 个 Engine，单 Engine 8K 规格，属于过渡方案；量产目标为单 Engine 32K 规格，单个量产 Engine 算力等价于临时版本 4 个 Engine 总算力。32K 版本暂未就绪，先用多 Engine 过渡方案开展验证；量产形态下单个 DPU 内部仅包含 1 个 Engine，Tensor 并行能力由厂商编译器固化，上层图编译器无法改动。DPU 即 PIM，8 个 PIM 对应 8 个 DPU。
5. 并行建模规则：Engine 内部（核内并行）的 Tensor 并行由底层 GML 编译器自动调度，仿真器不对其内部细粒度拆解建模，phase 级算子在 Engine 内的执行延时作为固定黑盒取值；DPU 之间（核间并行）是仿真建模重点。核内带宽为 0.8T。
6. 性能评估优先级：DPU 之间经由 Host SOC、DDR 接口带来的访存与通信延时，是核心优化变量。
7. 算子映射约束：顶层算子到 phase 级算子的映射关系不对外，厂商底层编译器闭源，无法直接复现全部 422 个算子。若图编译输出算子集合和厂商原生算子差异较大，会导致访存、跨核通信仿真结果失真；目前仅能从日志拿到算子形状、类型、计算延时、DMA 延时，缺少完整访存大小等细节。
8. 待推进事项：向 Ceva 厂商发起咨询，索取编译流程文档、算子接口及底层技术细节，尝试复现编译输出。

# 涉及代码仓库
- `/data2/jgfeng_data2/ywci/flagos-pim-compiler`：图编译器
- `/data2/jgfeng_data2/ywci/genesim`：模拟器
- `/data2/jgfeng_data2/ywci/flagOS-installers/FlagTree`：算子编译器
- `/data/fjg/ceva/`：Ceva 仿真相关代码，本任务无需修改，仅分析 runs 目录下性能评测数据

# 验证标准
1. 可稳定输出 prepare_out/txt_files（注意是厂家编译输出，能够和ceva的每个phase级性能数据对的上），生成逻辑通用，能够产出和 Ceva 硬件仿真日志一致的 phase 算子，保证 genesim 可读取并有效仿真；编译优化逻辑通用，不是 case 定向适配。
2. 建立原始算子到 phase 算子的映射，图编译、算子编译、genesim 链路内一一可追溯。
3. genesim 维护原始算子、phase 算子映射关系，使用 phase 算子代价做精准性能评估（可以把ceva仿真phase相关数值直接写入到genesim相关配置文件种）。
4. 基于 Ceva 模拟器输出数据，整理 phase 子算子代价表，和 Ceva 仿真结果对齐；该代价表用于 genesim Ceva 后端，支撑大模型推理评估，完成评估粒度从算子级向 phase 级切换。
5. 修改 genesim Ceva 后端配置：`/data2/jgfeng_data2/ywci/genesim/conf` 下 Ceva 参数与 GS 编译器输出的 cycle、时序性能数据保持一致。
6. 原有功能回归验证：
> pim-compiler
> ```bash
> # 快速回归（约16秒，232个用例，优先使用）
> python -m pytest tests/ -q -k "not llama2_7b"
>
> # 7B全量回归，单独执行
> python -m pytest tests/ -q -k "llama2_7b"
>
> # 快速验证：单一层，约1分钟
> python scripts/export_gml.py --layers 1 --seq-len 16 --out-dir /tmp/gml_out
>
> python scripts/run_full_pipeline.py --num-stages 4
> ```
>
> genesim
> ```bash
> # 激活环境
> source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh
> ./run_all.sh
> ```
--------------------------------------------------------------------------------------

注意点，图编译，算子编译，genesim的修改一定是： /data2/jgfeng_data2/ywci文件夹下面的！！！

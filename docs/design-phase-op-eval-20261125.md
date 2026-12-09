# 技术设计文档：genesim 评估粒度从 pimmlir 算子级切换到厂商 phase 级算子——端到端链路落地
> 文档编号：design-phase-op-eval-20261125  
> 创建日期：2026-11-25  
> 关联需求文档：request-phase-op-eval-20261125（flagos-pim-compiler/docs/request-phase-op-eval-20261125.md）  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、flagOS-installers/FlagTree（算子编译器，本期零改动）、/data/fjg/ceva 与 /home/jgfeng/ceva（厂商工作区，只读分析）  

## 一、设计概述

### 1.1 需求背景回顾
　　大模型推理→图编译→算子编译→genesim 的流程已初步打通，但 genesim 当前的算子代价全部来自我方 pimmlir 推算：`genesim_bridge/cost_extractor.py:405-445` 用 prefill/decode 两点拟合出符号成本 `flops_coeffs/data_bytes_coeffs`，`genesim/src/pim/pimir_trace.py:1668` 的 `phase_cycle_breakdown` 再按 `conf/ceva_64core_4e.yaml:88-123` 的周期单价表乘相位字节数求和。厂商侧素材已经齐备：GS 编译器把逐 phase 时序落在 raw_profilers 的 profile JSON（下称 M1，`/data/fjg/ceva/env/gc_w4/python/raw_profilers/profile_relay2gml_graph_29-10-070032_146132_137819537872192.json`，17MB），其中 `Layers_view_of_L2_Task` 暴露了 L2_Task→422 个 phase 层（含 `original_parameters` 的 node_id/name/op_type/buffer 名）的逐层 cycle 与字节数。本设计把评估粒度从「pimmlir 算子级推算」切换为「厂商 phase 级算子实测」，旧链路原样保留作对照基线。

### 1.2 设计目标
　　对应需求六条核心目标：其一，打通「大模型推理→图编译→算子编译→gml+bin→厂商工具产 phase 子算子→genesim 评估」全链路（目标 1/6，功能点 4.5）；其二，新增编译选项切换新旧两条评估链路，默认走旧链路且旧链路零变化（目标 2，功能点 4.4）；其三，建立原始算子↔phase 算子映射，保证图编译、算子编译、genesim 三方一一对应（目标 3，功能点 4.2）；其四，genesim 维护映射表并用 phase 算子实测硬件代价完成评估，phase 延时取自 GS 编译器输出、评估模型参数按 GS 输出对齐（目标 4/5，功能点 4.3）；其五，产出三方对照与可复现资产（需求 R6，功能点 4.6）。

### 1.3 设计范围
- 包含范围(1句话)：/data2/jgfeng_data2/ywci 下 flagos-pim-compiler 与 genesim 两仓的 phase 代价采集、映射、sidecar 接入、链路开关、端到端与对照资产（R1–R6 全部功能点）。
- 不包含范围(1句话)：厂商编译器内部逻辑复现（闭源，phase 算子由厂商工具产出）、32K 量产 Engine 建模（仅预留参数位）、Engine 核内 Tensor 并行建模（phase 在 Engine 内延时取黑盒固定值）、pimmlir 旧链路的任何修改、数值正确性链路改动、prefill/其他模型精度扩展（默认仅 llama2_w4a8 decode block_0，见 U4/U10）。

## 二、现状基线
　　为解决「genesim 代价全部来自推算、未消费厂商实测」的问题，现有代码已支持：gml+bin 导出与厂商 GC 编译编排（CEVA 分支）、genesim 的 cost sidecar 通道基建（存在性校验、消费台账、sha256 快照，但默认空置且只消费 mram_traffic_bytes）、pimmlir 相位推算链（旧链路）。尚不支持：phase 代价从厂商 JSON 的采集、原始算子↔phase 算子映射、genesim 消费实测 phase 延时、新旧链路切换开关。核心结构如下所示。

　　**主仓编排入口（两分支完全隔离）**：`scripts/run_full_pipeline.py:794-795` 定义 `--backend genesim|ceva`（default genesim），`:851` 在 main 顶层分叉。genesim 分支五步：[A] `step_a_model_ir`(:119) 产图骨架 IR → [0] `step_zero_pu_mapping`(:209) → [B+C+D] `step_bcd_export`(:326-426) 跑 `export_pp_placement.py --measure-kernel-tiles` 产放置 sidecar（校验 `requires_pimir`、`pimir_sha256` 新鲜度）→ [A2] `step_a2_refine_pimir_ir`(:155-206) 跑 `genesim/scripts/refine_ir_with_flagtree.py` 产 `models/llama2_7b_pimir.ir` 与 extensions 成本 sidecar → [E] `step_e_simulate`(:506-547) 以 `conf/ceva_64core_4e.yaml` 仿真，含三道闸 `verify_sidecar_freshness`(:608)、`verify_sim_ir_matches_sidecar`(:635)、`verify_trace_provenance`(:678)。ceva 分支 `run_ceva`(:732) 三步(:774-788)：`export_gml.py --ceva-reference --use-opcompiler --out-dir <bundle>` → `verify_gml_artifact.py --ceva-manifest` → 厂商工作区 `bash run_all.sh -n NAME --gml-bundle <bundle>`；`:739-741` 有「分支不支持某开关就显式报错」的先例。

　　**gml+bin 与厂商产物身份**：`gml_bridge/ceva.py:1121-1129` 的 `publish_vendor_labels` 把厂商参考节点 label 抄成我方 GML 节点名（CEVA 链路节点名是契约的一部分）；`gml_bridge/from_fx.py:2618` `_semantic_gml_name` 产 `<语义名>_qidx<N>_params_<node_id>` 形式命名；`gml_bridge/writer.py:75-76` 同时写 `id` 与 `node_id` 字段。bundle.json（`gml_bridge/ceva.py:1298-1352`）携带 `generation_digest/compiler_revision/opcompiler_revision` 与逐图 `files[]` 的 sha256。实测厂商 GC 对我方 gml 的产物（`/data/fjg/ceva/env/gc/python/raw_profilers/`，如 `ours_l0` 运行）分两类：单相层的 `original_parameters.name` 与我方发布的 label 同名同键、`node_id` 与 GML 节点号一致（我方 decode block_0 的 GML 为 200 节点、对应 profile 为 422 层，直配 108 层）；多相层（314 层）层名是 `<GML label>_<附加段>_params_<层号>`——附加段为相位标签（`_gp_dq_phase1`/`_act_sm_phase5` 等）或厂商子算子段（RoPE 的 `_mul_cos`/`_mul_sin`/`_add`、嵌套 `_dynamic_quantization_*`），前相层号从 201 起、末相沿用原图 node_id（被删链 `assign_ids` 的编号口径），按「剥尾部 `_params_<层号>` 后对 GML label 集最长前缀匹配」归位（实测 422 层零歧义：108 直配 + 314 前缀唯一命中）——两类共同构成映射锚点，规则见 4.2。

　　**M1 profile JSON 结构（采集器输入，实测）**：顶层 21 键（`L2_Sequence_0`、`number_of_task=536`、`model_total_processing_and_dma_cycles=10661972`、`cost`、`configuration` 等）；`L2_Sequence_0` 下 54 个 `L2_Task_N` 加 19 个序列级汇总键，每任务 19 键（`L2_task_total_processing_cycles` 等分口径周期）；`Layers_view_of_L2_Task` 每层 34–37 字段（随层类型变化），含逐层周期分项（`layer_total_processing_and_dma_cycles/input/output/data/weights_dma_*`）、字节数（`layer_input/output/weights/bias/aux_byte_count`、`layer_total_data_bytes_to/from_DDR`）与身份（`original_parameters.node_id/name/op_type/input_buffer`）；`configuration` 记 `frequency=1250, engine_count=4, L1 1MB, L2 8MB, bytes per cycle from DDR 162, model path`。落盘逻辑在 `/home/jgfeng/ceva/392111_E2E_Llama2_package/Ceva-NeuProM_source_code/vbu_L2_analyzer_python_sim/src/memory_devices/DDR.py:311-336`，文件名规则 `profile_<model>_<日-月-时分秒>_<pid>_<线程ID>`；同次运行 `main.log`（M3，`/data/fjg/ceva/env/gc_w4/python/logs/cdnn_net_logger_29_06_59_35_266538/`）第 3 行 `PYTHONHASHSEED: 0`（前两行为 Git 信息）、第 4 行完整 L2A 命令行（`main_l2a.py -i <gml>`）与逐行线程 ID，与文件名尾段逐段吻合。M2 参数卡（`/data/fjg/flagOS/xinfangzhou-resource/llama2_w4a8_decode_block_0/prepare_out/txt_files`，424 文件 = 422 层卡 + gml/l2a version）只含形状/布局参数、不含周期值，经 `net.ini [layers]` 422 行层名与其**同一次编译**产出的 profile JSON 的 Layers_view 键同名关联——M2 属 decode_block_0、M1 属 prompt_v2，两者同构不同号、422 个层名重叠仅 2，互相对不上（4.2「同一 gml 源」前提即由此来）。

　　**genesim 代价消费面**：`conf/ceva_64core_4e.yaml:33` `scheduler.cost_sidecar_file: ""`（全部 CEVA conf 空置）；读取校验在 `src/config_loader.py:2226-2243`（CEVA 模式下声明即必须可读，否则 `_fail`）；消费在 `src/scheduler/gene_sim_scheduler.py:2550-2622` `_load_cost_sidecar`——今日只落两个值：`op.source_name` 与 `op.mram_traffic_bytes`（`:617-618` 运行时覆盖 `op.data_bytes`），没有任何时延从 sidecar 进仿真；台账 `_cost_sidecar_consumption`(:2789-2826) 带 sha256 输入快照(:2820-2823)与 coverage；数值契约 `_validate_ceva_cost_sidecar`(:2624-2664)；op_id/op_type 双向核对复用 `_validate_compiler_placement`(:4196-4246)。PIM 时延路径：`src/vpu/vpu.py:353` `execute_profile` → `:561-627` `_static_phase_metrics`（静态相位链 `phase_cycle_breakdown` 推算，`latency = total_cycles × pim.clock_period_ns`，`:616-617`）→ 未命中走 `backend.execute` 指令 trace；`execute`(:333) 与 `estimate` 同构。周期单价真源 `pim.pim_trace_cycle_costs`（conf L88-123）来自 `contracts/hardware_profile.py:102` `cycle_costs` 经 `genesim_overrides()`(:209-251) 映射，参数台账在 conf `ceva.parameter_sources`（L186-336，origin="fitted" 引用拟合证据）。回归基线 `tests/sim/test_cost_sidecar.py` 25 例。

　　**被删自研 prepare_out 链（映射重建参照）**：orchestrator/（`layer_expand.py`、`layer_id.py`、`layer_fields.py` 等 9 文件）在 `1226e96` 删除，删除前完整版本在 `1226e96^ = bf5b8a5`；`expand_layers`（`git show 1226e96^:orchestrator/layer_expand.py:170`）按节点查相位数展开为层序列，`assign_ids`（`orchestrator/layer_id.py:131`）末相沿用 node_id、前相从 `EXTRA_LAYER_ID_BASE=201` 发号，相位数真源是 `contracts/gml_quant.py:151` 的 `PHASE_COUNTS`（DynamicScaling 4 相、Llama2ActivationDQ 4 相、Softmax 5 相，被删链 `layer_expand.py:34-37` 引用作 FlagTree 未装时的回退）——200 节点→422 层即此机制。FlagTree 仓实测零改动成立：自身代码无 Ceva 调用、不产 gml/bin，相位真源是 `#pim.phase_spec<index, bytes, unit, reads>` 属性经 IR 文本回传（`lib/Dialect/TritonPIM/Transforms/ExpandPhases.cpp:77-96` 写、我仓 `opcompiler_bridge/phase_plan.py:201` 读）。

## 三、总体设计

### 3.1 总体设计概述
　　要解决的问题是：厂商 GS 编译器已经输出的逐 phase 实测代价（M1）今天完全没有进入 genesim，评估精度受限于推算模型假设；同时旧链路必须原样可用。当前不足有三：无采集器（M1 无人解析、无证据链校验）、无映射（厂商 phase 层与我方 op_id 无对应）、无通道（cost sidecar 只搬字节数不搬时延）。技术路线：以「厂商 phase 代价 sidecar」为核心数据面——主仓新增采集器与映射器产出一自描述 JSON（代价表+映射表+证据链+硬件上下文），genesim 新增一条独立的 `vendor_phase_file` 消费通道，仿真时 PIM 算子优先查表取黑盒 Engine 延时。对于「数据如何流到 genesim」这一难回退决策，比较三套候选形态后择一：

| 候选 | 形态 | 评估 |
| --- | --- | --- |
| 甲（选定） | 独立 vendor phase sidecar：主仓 `scripts/export_phase_costs.py` 产单一 JSON，genesim 新配置键 `scheduler.vendor_phase_file` + 独立装载/台账/校验三件套 | 单一生产者单一真源；默认空串等价旧行为；与 cost sidecar（B 路 mram 实测）语义互不纠缠；可整体 sha256 绑定 gml 身份 |
| 乙（落选） | 扩展现有 cost sidecar schema，phase 表塞进 `operators.<op_id>.vendor_phases` | 两个生产者（refine_ir_with_flagtree 测量链与新采集链）写同一文件，算子编译重跑与厂商编译重跑生命周期不同会互相覆盖；CEVA 严格校验需按来源分叉 |
| 丙（落选） | phase 数值直写 conf 常量表（原文验证标准③字面） | conf 是跨 workload 硬件画像，phase 表是 per-gml 编译产物，无 gml 身份绑定不可追溯；吸收其合理内核——GS 输出的硬件级参数（frequency/L1/L2/DDR 每周期字节/engine 数）以 evidence 条目对齐进 conf（4.3 节） |

　　切换机制同样比较三候选后择一：CLI 旗标 `--cost-source pimmlir|phase`（挂 `run_full_pipeline.py`，R4 的「编译选项」语义）+ conf 键 `scheduler.vendor_phase_file`（genesim 消费面，无 CLI 也可用，且天然支持 `GENESIM_SCHEDULER_VENDOR_PHASE_FILE` 环境覆盖，`src/config_loader.py:1042-1045` 既有机制）组合胜出；纯 conf 手工编辑不可复现实验编排；三仓环境变量串联是隐式状态、回归不可控，均落选。关键子问题与方法：对于「phase 代价如何采」，用 M1 直接解析 + M3 证据链校验 + 缺失显式标记；对于「三方如何对上」，用单相层完整节点名（含 `_qidx`/`_params` 后缀）+ node_id 直配、多相层按前缀还原与层号口径（末相原图号、前相 201 起）归位，(type, shape) 签名兜底并按结构同构复制到未实测 block（4.2）；对于「Engine 内延时」，取黑盒：`engine_cycles × cycle_period_ns`（周期取自 sidecar 自带 frequency，U7 的数据同源保守解）；对于「防两通道打架」，vendor phase 查表优先于相位推算、结果包显式声明生效通道、校准链强制走旧链路。新链路总体流程如下（【新增】【修改】【原有】标注改动面）：

```
大模型推理(HF Llama-2-7b)                                          【原有】
   │ run_full_pipeline.py step_a/0/bcd/a2                          【原有】
   ▼
图编译+算子编译 → placement sidecar + pimir.ir + extensions.json    【原有】= 旧链路(推算)
   │
   │ 【新增 P1】export_gml.py --ceva-reference --use-opcompiler（run_ceva 第 1 步
   │           命令原样、整包 65 图：厂商 run_all.sh 拒绝 complete≠true 的包）
   ▼
gml+bin bundle（bundle.json 带 generation_digest，complete=true）    【新增调用，代码原有】
   │ 【新增 P2】厂商工作区 compile_gml.py <bundle> <run_dir> decode/model_layers_0_decode_v2
   │           （选图编译走 GC+L2A，产 raw_profilers/profile_*.json；run_all.sh --to 4
   │           全量留作收尾可选；License 依赖，可跳过改用冻结基准）
   ▼
M1 profile JSON + M3 main.log                                       【厂商产物，只读】
   │ 【新增 P3】scripts/export_phase_costs.py
   │     ├─ genesim_bridge/vendor_phase_costs.py  采集器(证据链+代价表)
   │     └─ genesim_bridge/phase_mapping.py       映射器(node_id↔op_id)
   ▼
vendor phase sidecar JSON（代价表+映射表+provenance，落 genesim/models/）【新增】
   │ 【新增 E'】step_e 以临时 conf 设 scheduler.vendor_phase_file
   ▼
genesim 仿真：PIMVPU 查表取黑盒 Engine 延时；DPU 间访存/通信照既有模型  【修改】
   ▼
results/summary.json（cost_source=vendor_phase + 逐算子台账）        【修改】
```

### 3.2 与现有逻辑的衔接
　　新链路不新建进程编排框架，全部挂在既有流程上：数据面从 CEVA 分支借 gml 导出入口（`run_ceva` 第 1 步命令原样复用，`scripts/run_full_pipeline.py:774-777`，bundle 沿用其 `workspace/bundles/<run_name>` 约定——整包约 55G，由厂商工作区磁盘策略统一管理，不落本仓 log_dir），厂商编译入口取 `scripts/compile_gml.py` 的选图参数（`graphs` 位置参数原生支持只编某张子图，绕开 `run_all.sh` 对 complete 整包的全量编排），从 genesim 分支借 step_e 的临时 conf 模式（main 经 `ceva_sim_config`(:470) 把 conf 副本放日志目录 ceva-config、`limited_config`(:517) 同款约定——临时配置放日志目录、不写进 genesim 仓）；控制流在 `main` 的 genesim 分支内按 `--cost-source` 插入 P1→P2→P3→E' 四步（`--profile-json` 冻结重放态 P1/P2 跳过，见 4.4），pimmlir 态（默认）完全不经过插入步骤。数据流动：P1 产整包 bundle（gml 文本内嵌 node_id/label，bundle.json 记 generation_digest）→ P2 选图编译（默认 decode block_0 单图），厂商 GC/L2A 在槽工作副本（`env/gc_w*/python/`）产 profile JSON 与 main.log，P2 以运行前后槽目录快照差集定位本次产物（产物由厂商脚本自管，本侧对只读目录零写入）→ P3 采集器校验证据链（文件名 pid/tid ↔ main.log 线程 ID ↔ `configuration.model path` ↔ bundle 图目录）后解析逐层字段，映射器以「单相层同名直配 + 多相层前缀还原」join GML 节点、以签名 join genesim op_id 并按结构同构复制覆盖未实测 block，产出 sidecar 到 `genesim/models/llama2_7b_vendor_phase.json` → E' 临时 conf 指向该文件，genesim 装载校验后台账、仿真时逐算子查表。调用示例：

```bash
# 新链路端到端（decode block，厂商编译步骤显式开启）
python scripts/run_full_pipeline.py --backend genesim --cost-source phase \
    --phase-run-name phase_e2e --vendor-compile

# 厂商编译已完成/使用冻结基准时（不重跑 GC；P1/P2 跳过，bundle 用同源冻结副本）
python scripts/run_full_pipeline.py --backend genesim --cost-source phase \
    --profile-json <冻结M1> --phase-bundle <产出该M1的同源bundle>

# 单独重建 sidecar（采集+映射，可反复跑）
python scripts/export_phase_costs.py --bundle <bundle_dir> \
    --profile-json <M1> --main-log <M3> \
    --ir <genesim>/models/llama2_7b_pimir.ir \
    --placement <genesim>/models/llama2_7b_tp16_pp4_placement.json \
    --out <genesim>/models/llama2_7b_vendor_phase.json
```

### 3.3 模块划分与职责边界
　　本设计涉及四类模块：主仓契约层（`contracts/vendor_phase.py`，schema 唯一真源）、主仓数据桥（`genesim_bridge/vendor_phase_costs.py` 采集器、`genesim_bridge/phase_mapping.py` 映射器、`scripts/export_phase_costs.py` CLI）、主仓编排（`scripts/run_full_pipeline.py` 开关与 P1-P3）、genesim 消费面（config_loader 校验、scheduler 装载台账、vpu 注入、conf 参数）。依赖方向：契约 ← 采集器/映射器 ← CLI ← 编排；契约 ← genesim 装载 ← vpu 注入。边界：FlagTree 零改动（相位真源经 `#pim.phase_spec` 属性回传机制不变，作映射核对子集而非数据源）；厂商工具链只被调用不被修改也不被复现；`cost_extractor.py` 的 A/B 路测量链一行不动（phase 表是第三条数据通道，不是对拟合框架的扩展——每相常量塞不进 `_fit_coeffs` 的两点线性假设，`cost_extractor.py:405-445`）；DPU 间通信/访存模型（`comm_config`、host relay）不在本期改动（是建模重点但已有模型，phase 通道只是替换 Engine 内延时）。容易重叠的职责：档位（prefill/decode）选择由 vpu 消费点统一裁决并记台账，采集器只按 bundle 子图 stage 归档不做选择；聚合（逐相→算子级）只发生在采集器，genesim 只消费聚合结果——避免两处各算一遍。

## 四、模块详细设计
　　整体问题横跨三仓四个模块：主仓数据桥负责「厂商产物→两张表」，genesim 消费面负责「两张表→逐算子黑盒延时」，编排层负责「新旧链路切换与产物校验」，资产层负责「可复现与对照」。数据流单向：M1/M3 → 代价表+映射表 → sidecar → Operator 字段 → vpu 查表。以下按功能点展开，每点对应需求 R1–R6。

### 4.1 phase 算子性能数据采集与代价表生成
　　要解决「phase 代价从哪来、如何取信」，现状是 M1 无人解析、无任何校验。在 `genesim_bridge/` 新增采集器模块 `vendor_phase_costs.py`（实现）与契约 `contracts/vendor_phase.py`（schema），CLI 入口 `scripts/export_phase_costs.py`。方法：先做证据链校验再提取——从文件名按 `profile_<model>_<%d-%m-%H%M%S>_<pid>_<tid>.json` 规则（`DDR.py:311-336` 实测）解出 pid/tid，与 `--main-log` 给出的 M3 比对（头部 `PYTHONHASHSEED: 0` 行、L2A 命令行含 `-i <gml>`、日志行线程 ID 与文件名尾段一致、日志时间早于 JSON 时间），并与 bundle 的 `configuration.model path` 残段、`bundle.json` 图目录互核；校验失败直接抛错（禁止对不可信数据继续）。提取按二层展开：任务层收 `L2_Task_N` 的 `L2_task_total_*` 分口径周期；层层收 `Layers_view_of_L2_Task` 每层 34–37 个字段（随层类型变化）中代价相关的子集（`layer_total_processing_and_dma_cycles`、`layer_total_processing_cycles`、四类 dma 分项、`layer_*_byte_count`、`layer_total_data_bytes_to/from_DDR`、`layer_engine_mac_count/utilization`）与身份（`original_parameters.node_id/name/op_type/input_buffer/output_buffer/weight_buffer`）；字段缺失显式置 `None` 并记入条目的 `missing_fields`，禁止以 0 填充。聚合为算子级 `engine_cycles` 的候选（逐相求和 / 取关键路径 / DMA 与计算重叠取 max）以「复现 `model_total_processing_and_dma_cycles`」为目标函数在原型中对拍，`aggregate` 参数化、默认 `"sum"`（DDR.py 的模型级汇总本身就是对 L2_Sequence 求和，同构最简），聚合残差（Σ task − model_total 的相对偏差）与解释写入采集报告；同名层跨 L2_Task 出现时显式报错。表结构按硬件配置参数化：`hardware_context` 记 `engine_spec: "8k"`（当前过渡配置）、`engines_per_dpu`、`frequency_mhz`、`l1_mb/l2_mb/ddr_bytes_per_cycle`，均取自 M1 `configuration`；`"32k"` 参数位仅预留枚举值，数值不填不验证（U6）。对应需求 R1；代码位置：新文件 `contracts/vendor_phase.py`、`genesim_bridge/vendor_phase_costs.py`，数据源即 M1/M3 实测结构。

关键代码对比如下（`contracts/vendor_phase.py` 新增，字段与 M1 实测键一一对应）：
```python
# 原有：无任何 M1 解析代码（grep raw_profilers 零命中）
# 目标：
@dataclass(frozen=True)
class VendorPhaseEntry:
    """一个厂商 phase 层（=txt 参数卡 =net.ini layer 行）的实测代价。"""
    layer_name: str            # Layers_view 键；与 net.ini [layers] 同名
    task_index: int            # 所属 L2_Task_N
    node_id: int               # original_parameters.node_id = 层号；单相/末相层即 GML 节点号，前相为 201+ 扩展号
    op_type: str               # 厂商 op_type（RMSNorm_vpu/MatMul/Lut/...）
    stage: str                 # "prefill"|"decode"，取 bundle 子图所属阶段
    engine_cycles: float       # layer_total_processing_and_dma_cycles（黑盒总量）
    compute_cycles: float      # layer_total_processing_cycles
    dma_cycles: float          # input/output/data/weights 四类 dma 分项之和
    memory_bytes: int          # input+output byte_count（访存量下界）
    input_bytes: int | None    # layer_input_byte_count；缺→None 并记 missing_fields
    output_bytes: int | None
    weights_bytes: int | None
    missing_fields: tuple[str, ...]   # 显式缺失，禁止编造填充
```

### 4.2 原始算子↔phase 算子映射建立与三方可追溯
　　要解决「genesim 的每个原始算子如何对应到哪些 phase 代价条目」，现状是三方 id 空间互不相识（厂商层号 / 我方 GML node_id+label / genesim op_id）。在 `genesim_bridge/phase_mapping.py` 新增映射器，分两阶段 join。阶段一（厂商 phase ↔ GML 节点，精确，双规则——实测 422 层中仅 108 层与 GML label 同名）：单相层的键 = `original_parameters.name` 完整名（与我方 `publish_vendor_labels` 后的 GML label 同名，含 `_qidx<N>_params_<M>` 后缀——不用剥后缀的语义键，`gml_bridge/ceva.py:47-49` 的 `operator_key_of` 会把同名逐头节点折叠），`node_id` 即 GML 节点号，直配；多相层（314 层，DQ 4 相/Softmax 5 相等）层名是 `<GML label>_<附加段>_params_<层号>`——末相层号沿用原图 node_id、前相从 201 起发号（被删链 `assign_ids` 编号口径；实测 `dynamic_quantization_params_24_act_dq_phase4_params_24` 末相层号=24、`..._gp_dq_phase1_params_213` 前相层号=213）。附加段有两类：相位标签（`_gp_dq_phase1`/`_act_sm_phase5` 等，304 层）与厂商子算子段（RoPE 的 `_mul_cos`/`_mul_sin`/`_add` 共 6 层、嵌套 `_dynamic_quantization_gp_dq_phase1` 等共 4 层）——只按相位标签剥段会漏后 10 层，故还原规则取「剥尾部 `_params_<层号>` 后对 GML label 集做最长前缀匹配还原基名」，再以层号口径双核对（末相层号=原图 node_id、非末相层号≥201）归位到原图节点（实测 422 层前缀还原零歧义，相位数真源 `contracts/gml_quant.py:151` PHASE_COUNTS）。两类都交叉核对 `input_buffer` 等缓冲名在 bundle 中按 `contracts/gml_names.py` 规则存在，还原不唯一的层显式进 gaps；前提是同一 gml 源完成厂商编译（M1 与 M2 同构不同号的教训，需求 §七.7）。阶段二（GML 节点 ↔ genesim op_id，对齐）：GML 导出侧 `node_id ↔ FX 名` 可得（`from_fx.py:2618`），genesim op_id 侧用 (op_type 家族, input/output shape 签名, 拓扑序) 贪心对齐——op_type 家族表把厂商 op_type 映到 genesim op_type（MatMul→GEMV_SCORE/GEMV_CONTEXT、Gemm→GEMM、RMSNorm_vpu→RMSNORM、Mask→MASK；Lut/Fake_Activation/GlobalMaxPool/GlobalAveragePool 多对多映到 SOFTMAX/SILU/QUANT/ROPE/VECTOR_* 等——一个 genesim 算子可命中一组厂商层，如 RoPE 的 cos/sin Lut 与 Mul/Add 组合），输入取 pimir.ir（`Operator.op_type/input_shapes`，`src/ir/model_ir.py:50-115`）与 placement sidecar（`genesim_bridge/placement_export.py:481` 建 op_id 条目、`:790-791` 写 `local_in_features/local_out_features` 局部形状）；时序贪心、签名匹配、复用被删补丁 `expand_layers` 逻辑三条候选路线的定量对比属下游实验 E2，实现留 `join` 参数（默认 `"signature"`），映射质量用可核对子集（name 直配的单相算子）的覆盖率/准确率度量。默认只实测 decode block_0 单图，其余 31 个 decode block 靠结构同构复制覆盖：实测 32 张 decode 图 GML 逐张同构（各 200 节点、label 集完全一致），未实测块的 genesim 算子按块内结构签名（op_type+形状+拓扑序）命中 block_0 的同位实测档位，join 标 `"signature"`、`coverage.replicated_ops` 计数留审计；签名不一致的块不复制、其算子进 gaps（补编译该块即可解除）。结构性算子豁免：家族表无厂商对应项的 genesim 算子（SPLIT/MEM_COPY/RESHAPE/TRANSPOSE/CONCAT/GATHER/MODEL_INPUT/MODEL_OUTPUT——decode 图 200 节点域内不存在这些家族，它们是图结构胶水而非 phase 替换对象）单列 `coverage.non_gml_ops`、按既有模型计费并台账计数，不算 gaps；判定锚定家族表（图编译契约）而非 bundle 范围，防止用缩小编译范围逃避缺口。映射产出：`operators: {op_id: {op_type, gml_node_id, gml_label, vendor_layers: [...], join: "name_id"|"signature"|"absorbed"}}`（复制算子的 gml_node_id/gml_label 记同位实测图节点）；被融合吸收的算子（placement sidecar 的 absorbed 清单，`cost_extractor.py:749-759` 回写）无独立 vendor 层不算缺口，标 `join: "absorbed"`；DMA 类 phase 的归属采用 M1 Layers_view 的逐层分摊（厂商已分好），L2_Task 级残差（task 总量 − Σ层量）记入 `coverage.task_residual_cycles` 供审计、不静默分摊；可映射域内覆盖不到的算子显式进 `coverage.gaps`，禁止自称对上。对应需求 R2 与核心目标 3；代码位置：新文件 `genesim_bridge/phase_mapping.py`，参照 `git show 1226e96^:orchestrator/layer_expand.py` 的相位展开与 `layer_id.py:131` 的编号口径（末相沿用 node_id、前相 201 起）理解厂商层号语义。

### 4.3 genesim 接入 phase 级代价并更新 Ceva 后端参数
　　要解决「两张表如何变成仿真数字」，现状是 cost sidecar 通道只搬 `source_name/mram_traffic_bytes` 两个字段、无时延进仿真（`gene_sim_scheduler.py:2600-2614`），且概念上 genesim 既有 `#pim.phase_spec` 相位链（推算）与厂商 phase 子算子同名不同义。改造分四点，命名上一律用 `vendor_phase` 前缀与既有相位链区分。第一，配置与装载：`src/config_loader.py` DEFAULTS 的 scheduler 段（`:469-492`）加 `vendor_phase_file: ""`（默认空串等价改动前行为），`_validate_ceva`（`:1965` 起，参照 `:2226-2243` cost_sidecar 先例）加「声明即必须存在可读」校验；`src/scheduler/gene_sim_scheduler.py` 新增 `_load_vendor_phase`（照 `_load_cost_sidecar` 模式：CEVA 模式读不到即 `RuntimeError`、复用 `_validate_compiler_placement` 做 op_id/op_type 双向核对、新增数值契约——engine_cycles 有限非负、dma_cycles ≤ engine_cycles、coverage.gaps（可映射域内 join 失败；non_gml_ops 与 absorbed 不属 gaps，口径见 4.2）在 CEVA 正式模式下非空即报错，落实「缺数据显式退出、禁止静默回退」）与 `_vendor_phase_consumption` 台账（sha256 进 `_input_snapshot`、applied_fields/coverage/stage_fallbacks/replicated_ops/non_gml_ops 计数），落值到 `Operator.vendor_phase_cycles`（新字段，见 5.2）。第二，消费注入：`src/vpu/vpu.py` 的 PIMVPU 三个入口（`execute` :333、`execute_profile` :353、`estimate` :542）在 `_static_phase_metrics` 之前先查 `_vendor_phase_metrics(op)`——命中即返回黑盒结果，未命中按旧链路走相位推算或指令 trace（旧链路原样）；黑盒换算 `latency = engine_cycles × cycle_period_ns × 1e-9`，`cycle_period_ns` 来自 sidecar `provenance.configuration.frequency_mhz`（1250 → 0.8ns，随数据自描述，U7 保守解：对齐基准取 GS 编译器输出；conf 既有 `pim.clock_period_ns: 1.3333` 是甲方产品 750MHz 口径，保留给旧链路，两口径差异列厂商咨询清单）；memory_time 按 `dma_cycles/engine_cycles` 比例拆分、`memory_bytes` 用采集值，复用 `_profile_result`(:419-450) 的峰值带宽下界核对；prefill/decode 档位选择规则 = decode 档优先、缺则用 prefill 档并台账计 `stage_fallbacks`（显式可审计，非静默）。第三，防两通道打架：vendor phase 命中优先于相位推算，summary 与 run_manifest 显式记 `cost_source: "vendor_phase"`（照 `pim_native_backend/result_maturity` 先例，`src/main.py:205/407`）；`genesim/scripts/calibrate.py` 的校准运行在 `evaluate_params`（`:1234`）合并 overrides 处强制塞入 `scheduler.vendor_phase_file=""`（校准拟合的对象是单价表，混入实测通道会让残差失真；该校准链经 `_deep_merge` 合并 overrides，不走 `config.override()`）。第四，conf 参数对齐（R3 ⑤）：`conf/ceva_64core_4e.yaml` 的 `ceva.parameter_sources` 逐项增加 origin="gs_output" 条目（frequency/engines/L1/L2/DDR 每周期字节/权重位宽，evidence 指向 M1 `configuration` 字段路径），数值一致的（engines_per_core）记「已一致」，口径存疑的（DDR 162 B/cy 是否作为访存服务上界）只登记不改数值、列厂商咨询；「查表直读」与「拟合参数化」两路线的精度/泛化对比以查表直读为本期实现（黑盒原则），拟合泛化对比留作后续实验（本期不立项）。对应需求 R3 与核心目标 4/5；代码位置如上，回归基线 `tests/sim/test_cost_sidecar.py` 的 25 例模式。

关键代码对比如下：
```python
# 原有（gene_sim_scheduler.py:2600-2614，_load_cost_sidecar 落值——仅两字段）
for raw_op_id, entry in sidecar["operators"].items():
    op = ops_by_id[int(raw_op_id)]
    op.source_name = entry["source_name"]
    mram = _mram_bytes_of(entry)
    if mram > 0:
        op.mram_traffic_bytes = mram

# 目标（_load_vendor_phase 落值——黑盒延时进 Operator，档位自描述）
for raw_op_id, entry in sidecar["operators"].items():
    op = ops_by_id[int(raw_op_id)]
    if entry["join"] == "absorbed":
        continue                     # 融合吸收算子不单独计费，沿用主算子
    op.vendor_phase_cycles = {       # stage -> 该档聚合结果（含换算参数）
        stage: {
            "engine_cycles": agg["engine_cycles"],
            "memory_cycles": agg["dma_cycles"],
            "memory_bytes": agg["memory_bytes"],
            "cycle_period_ns": sidecar["provenance"]["configuration"]
                                    ["cycle_period_ns"],
        }
        for stage, agg in entry["stages"].items()
    }
```
```python
# 原有（vpu.py:353-357，execute_profile 首查静态相位推算）
def execute_profile(self, op):
    metrics = self._static_phase_metrics(op)
    if metrics is not None:
        ...
# 目标（实测优先：命中即黑盒返回，未命中旧链路原样）
def execute_profile(self, op):
    vendor = self._vendor_phase_metrics(op)      # 查 Operator.vendor_phase_cycles
    if vendor is not None:
        latency, breakdown = vendor
        return self._profile_result(op, latency,
            self._memory_time_from_breakdown(latency, breakdown),
            float(breakdown.get("memory_bytes", 0.0)))
    metrics = self._static_phase_metrics(op)
    ...
```

### 4.4 评估链路切换编译选项并串联三仓
　　要解决「新旧链路可切换且旧链路零变化」，现状是 `--backend genesim|ceva` 两分支隔离、无代价来源维度。在 `scripts/run_full_pipeline.py` 新增 `--cost-source {pimmlir,phase}`（默认 `pimmlir`），仅在 `--backend genesim` 下有效，`--backend ceva` 时给出即报错（照 `:739-741` 「分支显式拒绝不支持的开关」先例，防静默忽略）。
关键代码对比如下：
```python
# 原有（run_full_pipeline.py:794-795）
parser.add_argument("--backend", choices=("genesim", "ceva"), default="genesim",
                    help="genesim=多 DPU 代价仿真；ceva=我方 GML 走厂商 GC 与 CEVA 仿真")

# 目标（新增代价来源维度，默认值保持旧行为）
parser.add_argument("--cost-source", choices=("pimmlir", "phase"), default="pimmlir",
                    help="genesim 后端的代价来源：pimmlir=算子级推算（原链路）；"
                         "phase=厂商 GS 编译 phase 级实测（需 vendor phase sidecar）")
parser.add_argument("--phase-run-name", default=None, help="phase 链路的厂商编译运行名")
parser.add_argument("--vendor-compile", action="store_true",
                    help="phase 链路在厂商工作区跑 GC+L2A 采集（不进设备仿真）")
parser.add_argument("--profile-json", default=None,
                    help="直接给定厂商 raw_profilers profile JSON（跳过厂商编译）")
parser.add_argument("--phase-bundle", default=None,
                    help="与 --profile-json 成对的同源 gml bundle 目录（冻结基准重放，"
                         "跳过 P1：M1 只与产出它的那份 gml 互核）")
```

　　phase 态插入 P1-P3 与 E' 四步（见 3.2 流程图与调用示例）：P1 复用 `run_ceva` 第 1 步命令 `export_gml.py --ceva-reference <ref> --use-opcompiler --out-dir <bundle>` 原样（不加 `--stage`——必须整包 65 图导出，厂商 `run_all.sh:74-77` 显式拒绝 `bundle.json` complete≠true 的包，单阶段包过不了门；整包约 55G，bundle 沿用 run_ceva 的 `workspace/bundles/<phase-run-name>` 约定由厂商工作区磁盘策略管理，本仓 log_dir 只记路径与 generation_digest）；P2 `--vendor-compile` 显式开启时在厂商工作区选图编译：`source env.sh && python3 scripts/compile_gml.py <bundle> runs/<name> decode/model_layers_0_decode_v2`（`graphs` 位置参数是厂商脚本既有的选图能力，U4 的 block_0 限定在此落实；每图一槽一进程走 GC+L2A，产一份 M1/M3 于槽副本 `env/gc_w*/python/`，P2 以运行前后槽目录快照差集定位本次产物；prefill 图每路编译中间产物约 16G——`compile_gml.py` 注释口径，清理后每图仍存留约 4.5G——故不进默认路径），`bash run_all.sh -n <name> --gml-bundle <bundle> --to 4` 全量模式（`--from/--to` 只收数字步骤号，1 检查 2 编译 3 输入 4 DDR 5 仿真；只到第 4 步、不进 4.5 小时设备仿真）保留为收尾对照可选项；否则要求 `--profile-json` 与 `--phase-bundle` 成对给出已有产物（冻结基准重放，P1 同步跳过——M1 只与产出它的那份 gml 同源，拿当次新导出的 bundle 对冻结 M1 正是需求 §七.7 记录的同构不同号错位，采集器证据链校验会显式拒绝）；P3 调 `scripts/export_phase_costs.py` 产 sidecar 到 `genesim/models/llama2_7b_vendor_phase.json`，校验 bundle `generation_digest`（`gml_bridge/ceva.py:1268-1279`）与 profile 的 model path 对应；E' 借 main 既有的 `ceva_sim_config`(:470) 在日志目录的 conf 副本上增设 `scheduler.vendor_phase_file`（`limited_config`(:517) 同款「临时配置放日志目录」约定），仿真后新增校验：summary 的 `cost_source=vendor_phase`、台账 coverage 无 gaps、`verify_trace_provenance` 照旧。旧链路零变化的保证：默认态不进插入步骤、不写临时 conf 的 vendor 键、genesim 侧新字段默认 None 且新分支先查空表——两态产物对比进验证方案（7.2）。FlagTree 串联点为零改动（phase 相位真源 `#pim.phase_spec` 属性回传机制不变，作 4.2 的核对子集）。对应需求 R4 与核心目标 2；代码位置：`scripts/run_full_pipeline.py`（`parse_args` :791-838 加参数、genesim 分支加 `_run_phase_cost_steps` 函数）、`scripts/export_gml.py` 既有参数（`:384-393`）不动。

### 4.5 端到端流程贯通
　　要解决「每段都已存在但没串成 phase 评估闭环」，方法是给 4.4 的 phase 态配齐产物身份校验与可重复执行。身份校验沿用既有模式并落到新产物：P3 校验 profile JSON 与 bundle 的证据链（链同 4.1）；sidecar 整体 sha256 由 genesim `_input_snapshot` 记录（`gene_sim_scheduler.py:2820-2823` 先例）并可经 `verify_sidecar_freshness` 同款思路扩展一个 `verify_vendor_phase_freshness`（校验 conf 指向的 sidecar 内 `provenance.gml_bundle.generation_digest` 与磁盘 bundle.json 一致，防「表与 GML 不是一套」）；端到端各步日志归 `log_dir`。默认 workload 为 llama2_w4a8 decode block_0（U4 保守解释：bundle 整包导出、厂商编译只选 block_0 单图，全模型 decode 段经 4.2 的同构复制覆盖）；完整 65 图的编译（run_all.sh --to 4 全量）在收尾对照时按需执行一次（小时级命令收尾各一次的频率约束，需求 §五.1）。CEVA 完整仿真（约 4.5 小时）不在验证清单内。对应需求 R5 与核心目标 1/6；代码位置：`scripts/run_full_pipeline.py` 新增步骤函数、复用 `verify_gml_artifact.py` 与厂商 `compile_gml.py` 既有编排。

### 4.6 三方对照评估与可复现资产
　　要解决「结果对不对不依赖实现者本人」，方法是冻结 ground truth 与产出对照报告。冻结资产目录 `test-results/vendor_phase_gt/`（沿用主仓 `test-results/ceva-calib` 先例）：同源精简 bundle（整包约 55G 不进冻结——只留 block_0 图的 gml 文本与保留 generation_digest 等身份字段的精简 bundle.json，MB 级；`SHA256SUMS` 另记原包 bundle.json 摘要供外部核对；精简包只供采集器消费，不再进厂商脚本）、M1/M3 的副本与 `SHA256SUMS`、采集器/映射器输出快照、环境记录（python/GC 版本、`PYTHONHASHSEED: 0` 确定性前提）、`replay.sh` 一键重放（重跑 `export_phase_costs.py --self-check` 比对快照逐字节一致）。对照报告由新脚本 `scripts/compare_phase_eval.py` 产出（输入：旧链路 summary、新链路 summary、`/data/fjg/ceva/runs/CycleEstimation.csv` 实测）：同一 workload 下 pimmlir 估算 / phase 级 genesim / CEVA 实测逐原始算子对照，误差分布（P50/P90）与 top-N 清单（不只报均值）；基于实测数据缺口生成厂商咨询清单并附优先级（频率口径 750 vs 1250、DDR 162 B/cy 语义、逐 phase 访存明细缺口、映射关系文档），附在同一报告文件内。对应需求 R6（P1）；指标定义按需求 §五.4 固定（逐 phase 相对误差、逐原始算子聚合误差、端到端块延时误差与分位数），数字阈值属产品决策留 U1。

## 五、改动汇总
　　涉及两个改动仓库与一个零改动仓库：flagos-pim-compiler 改契约、数据桥、脚本编排与测试四类（新增 3 个源文件 + 1 个 CLI + 修改 1 个编排脚本）；genesim 改配置装载、调度器消费、vpu 注入、conf 参数与测试五类（修改 6 个源文件 + 1 个 conf）；FlagTree 零改动（实测无 Ceva 代码、不产 gml/bin）。

### 5.1 文件级改动清单
| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
| ---------- | ---------- | ---------- | ---------- | -------- |
| contracts/vendor_phase.py | 新增 | VendorPhaseEntry/OperatorPhaseCost/sidecar 顶层 schema 与导入期自检（照 op_semantics `_validate_registry` 模式） | 两仓共同契约，下游采集/映射/装载 | P0(R1/R2) |
| genesim_bridge/vendor_phase_costs.py | 新增 | M1 解析、M3 证据链校验、逐层字段提取、任务/层二级代价表、聚合参数化与残差报告 | export_phase_costs.py 消费 | P0(R1) |
| genesim_bridge/phase_mapping.py | 新增 | 两阶段 join（name+node_id 精确 / 签名对齐兜底）、absorbed 处理、gaps 显式输出 | export_phase_costs.py 消费 | P0(R2) |
| scripts/export_phase_costs.py | 新增 | CLI：--bundle/--profile-json/--main-log/--ir/--placement/--out/--aggregate/--self-check | run_full_pipeline P3 与手工重放 | P0(R1/R2) |
| scripts/run_full_pipeline.py | 修改 | parse_args 加 --cost-source/--phase-run-name/--vendor-compile/--profile-json/--phase-bundle；genesim 分支插 _run_phase_cost_steps（P1-P3+E'）；ceva 分支拒绝新开关 | 新旧链路切换唯一入口 | P0(R4/R5) |
| tests/test_vendor_phase_costs.py | 新增 | 采集器单测（冻结 M1 样例逐字段断言、证据链正反用例） | 采集器 | P0(R1) |
| tests/test_phase_mapping.py | 新增 | 映射器单测（同名 join、签名兜底、absorbed、gaps） | 映射器 | P0(R2) |
| tests/test_run_full_pipeline_phase.py | 新增 | 两态分支单测（默认态不触碰插入步骤、phase 态产物路径、ceva 拒绝） | 编排 | P0(R4) |
| genesim/src/ir/model_ir.py | 修改 | Operator 加 `vendor_phase_cycles: Optional[Dict] = None` 字段 + from_dict/to_dict | IR 序列化；默认 None=旧行为 | P0(R3) |
| genesim/src/config_loader.py | 修改 | DEFAULTS scheduler 段加 `vendor_phase_file: ""`；_validate_ceva 加存在性校验 | 配置面；默认空=旧行为 | P0(R3) |
| genesim/src/scheduler/gene_sim_scheduler.py | 修改 | `_load_vendor_phase` 装载落值、数值契约、`_vendor_phase_consumption` 台账、run() 调用点（:4458 后） | 消费面 | P0(R3) |
| genesim/src/vpu/vpu.py | 修改 | PIMVPU 三入口加 `_vendor_phase_metrics` 优先查表 | 时延路径；未配置时零影响 | P0(R3) |
| genesim/src/run_manifest.py | 修改 | vendor_phase 输入条目（照 cost_sidecar_entry :187-196） | 运行清单 | P0(R3) |
| genesim/conf/ceva_64core_4e.yaml | 修改 | scheduler 段加 `vendor_phase_file: ""`；ceva.parameter_sources 加 gs_output 对齐条目 | conf；默认值=旧行为 | P0(R3⑤) |
| genesim/scripts/calibrate.py | 修改 | 校准运行 override 强制 vendor_phase_file="" | 防两通道打架 | P0(R3) |
| genesim/tests/sim/test_vendor_phase.py | 新增 | 装载/契约/查表/台账/两态单测（照 test_cost_sidecar.py 25 例模式） | genesim 回归 | P0(R3) |
| scripts/compare_phase_eval.py | 新增 | 三方对照报告（逐算子误差、top-N、P50/P90、咨询清单） | R6 资产 | P1(R6) |
| test-results/vendor_phase_gt/ | 新增 | 冻结基准（M1/M3 副本+SHA256SUMS+replay.sh+环境记录） | 可复现性 | P1(R6) |

### 5.2 新增/修改的数据结构
　　sidecar 顶层 JSON（`scripts/export_phase_costs.py` 产出，schema 真源 `contracts/vendor_phase.py`）：`schema_version: "vendor-phase-v1"`、`provenance`（profile_json/main_log 的 path+sha256、gml_bundle 的 path+generation_digest、evidence_chain 校验结果清单、configuration 快照含 frequency_mhz 与 cycle_period_ns、hardware_context 含 engine_spec "8k"/32k 预留位）、`vendor_phases: {layer_name: VendorPhaseEntry}`（4.1 的 dataclass 序列化）、`operators: {op_id: {op_type, gml_node_id, gml_label, vendor_layers, join, stages: {stage: {engine_cycles, compute_cycles, dma_cycles, memory_bytes, n_phases, aggregation}}}}`、`coverage: {vendor_layers, mapped_ops, absorbed_ops, replicated_ops, non_gml_ops, gaps, task_residual_cycles, aggregate_residual}`（gaps 只含可映射域内 join 失败，non_gml_ops/absorbed/replicated 单列，口径见 4.2）。genesim `Operator.vendor_phase_cycles: Optional[Dict[str, Dict[str, float]]]`——默认 `None` 等价改动前行为（不进 sidecar 的旧 IR 照常加载，新字段为 None 时所有既有路径不感知）；非 None 时结构 `{stage: {engine_cycles, memory_cycles, memory_bytes, cycle_period_ns}}`，vpu 只做乘法不自持换算参数。conf 新键 `scheduler.vendor_phase_file`（默认 `""`，语义=不启用 vendor phase 通道，与改动前完全一致）。

### 5.3 接口变更
　　`scripts/export_phase_costs.py` 新 CLI（签名见 5.1）；`run_full_pipeline.py` 新增五个 argparse 参数（`--cost-source/--phase-run-name/--vendor-compile/--profile-json/--phase-bundle`，默认值均保持旧行为：`--cost-source pimmlir`）；genesim 新配置键一个（默认空）；`Operator` 加可选字段一个（默认 None）。无签名破坏性变更：`_load_cost_sidecar`、`export_costs_to_genesim`、`phase_cycle_breakdown`、`_static_phase_metrics` 等既有函数零改动；vpu 三入口签名不变（查表在函数体首行）。调用方需改的只有：`run_full_pipeline.py` genesim 分支（加条件步骤）、`gene_sim_scheduler.run()`（加一次 `_load_vendor_phase` 调用）、`calibrate.py`（override 一行）。

## 六、实施计划

### 6.1 阶段划分与依赖
　　三阶段推进：阶段一「数据地基」（契约+采集器+映射器，R1/R2）——先在冻结 M1/M3 上跑通采集与映射，产出可信两张表；阶段二「genesim 接入」（装载+注入+conf 对齐，R3）——表进仿真、黑盒生效；阶段三「开关与贯通」（R4/R5/R6）——端到端、冻结资产、三方对照。实施顺序遵循需求 §2.2「先取证再设计、先让旧链路可对照再切换新链路」。

### 6.2 任务拆分与并行化分析
　　任务单元清单（文件/函数粒度，与 tdd-implement 任务单元一致）：

| 单元 | 内容 | 依赖 | 可并行 |
| ---------- | ---------- | ---------- | ---------- |
| T1 | contracts/vendor_phase.py schema+自检 | — | 独立 |
| T2 | vendor_phase_costs.py 采集器+test_vendor_phase_costs.py | T1 | 与 T3/T5 并行 |
| T3 | phase_mapping.py 映射器+test_phase_mapping.py | T1 | 与 T2/T5 并行 |
| T4 | scripts/export_phase_costs.py CLI（串采集+映射）+单测 | T2,T3 | 与 T5-T7 并行 |
| T5 | genesim 配置装载（config_loader/model_ir/scheduler 装载与台账/run_manifest）+test_vendor_phase.py 装载部分 | T1 | 与 T2-T4 并行 |
| T6 | genesim vpu 注入（三入口查表+calibrate 互锁）+test_vendor_phase.py 消费部分 | T5 | 与 T4/T7 并行 |
| T7 | conf 参数对齐（ceva_64core_4e.yaml gs_output 条目） | T5（同文件串行） | 与 T6 并行 |
| T8 | run_full_pipeline 开关与 P1-P3+E'+test_run_full_pipeline_phase.py | T4,T6 | 单元内串行 |
| T9 | 端到端贯通+verify_vendor_phase_freshness+冒烟接线 | T8 | 单元内串行 |
| T10 | compare_phase_eval.py+冻结资产+replay.sh+对照报告 | T9（数据齐；脚本可自 T4 起并行开发） | 收尾 |

　　共享可变状态检测（并行的唯一硬约束）：`genesim/conf/ceva_64core_4e.yaml` 被 T5（加默认空键）与 T7（参数对齐条目）共同修改——**必须串行 T5→T7**；`genesim/src/scheduler/gene_sim_scheduler.py` 仅 T5 写（T6 只写 vpu.py 与 calibrate.py，无共享）；`genesim/tests/sim/test_vendor_phase.py` 被 T5/T6 先后扩展——串行追加用例；`scripts/run_full_pipeline.py` 仅 T8 写；主仓 `genesim_bridge/` 三个新文件互不共享。合并顺序（DAG 拓扑序）：T1 → {T2 ∥ T3 ∥ T5} → {T4 ∥ T6} → T7 → T8 → T9 → T10。各合并点回归级别：T1-T4 合并后 L0（`python -m pytest tests/test_vendor_phase_costs.py tests/test_phase_mapping.py -q`）；T5-T7 合并后 L0（genesim `tests/sim/test_vendor_phase.py`）+ L1（主仓快速回归，实测当前 `-k "not llama2_7b"` 收集 2243 用例）；T8 合并后 L1（快速回归+单层导出冒烟）；T9/T10 收尾 L2（7B 全量+run_full_pipeline 全流程+genesim run_all.sh 各一次）。

### 6.3 每阶段的回归门槛
　　阶段一完成判据：采集器对冻结 M1 输出与快照逐字段一致、代价表带 checksum、聚合残差及解释落入报告；映射表逐条可追溯到 文件:字段、gaps 显式。阶段二完成判据：genesim 单测全绿（test_vendor_phase.py + 既有 test_cost_sidecar.py 等 25 例不回归）；无 vendor_phase_file 的 conf 行为与现状一致（summary 逐字段不变）；人为切断 sidecar 时仿真启动即报错。阶段三完成判据：两态开关下旧链路产物逐字节不变；新链路端到端至少完整跑通一次且产物可追溯；第三人凭 replay.sh 与 checksum 重放得到同一结论。全程禁令：小时级命令（7B 全量、run_all.sh、CEVA 完整仿真）只在收尾各跑一次。

## 七、验证与测试方案
　　验证分四层：单元测试（逐模块对冻结数据的字段级断言）、集成验证（单层冒烟与两态开关）、兼容验证（旧链路零变化）、端到端验证（收尾全流程）。回归命令按需求 §五.1 的频率约束执行。

### 7.1 单元测试清单
　　`tests/test_vendor_phase_costs.py`（主仓）：`test_filename_rule_parses_pid_tid`（M1 文件名解出 pid=146132/tid=137819537872192）；`test_main_log_evidence_chain`（M3 线程 ID 与文件名一致、命令行含 gml 路径、PYTHONHASHSEED 行存在）；`test_broken_evidence_chain_raises`（篡改 tid 后抛错）；`test_layer_fields_extracted`（RMSNorm_params_20 条目的 engine_cycles 等于 M1 `Layers_view_of_L2_Task.RMSNorm_params_20.layer_total_processing_and_dma_cycles`，input_bytes=8388608）；`test_missing_field_marked_not_fabricated`（删字段重放→None+missing_fields，非 0）；`test_aggregate_residual_reported`（Σ task 与 model_total 的相对残差进 coverage）；`test_duplicate_layer_across_tasks_raises`。`tests/test_phase_mapping.py`：`test_name_and_node_id_join`（样例 bundle 的 gml label 与 original_parameters.name 精确配对——单相层子集）；`test_multi_phase_layer_reduces_to_base_label`（`dynamic_quantization_params_24_gp_dq_phase1_params_213` 前缀还原到 `dynamic_quantization_params_24`、末相 `..._act_dq_phase4_params_24` 层号=原图 node_id；RoPE 子算子段 `self_attn_Reshape_1_qidx18_params_30_mul_cos_params_201` 与嵌套段 `self_attn_Reshape_qidx4_params_22_dynamic_quantization_gp_dq_phase1_params_315` 同经最长前缀匹配还原到各自 GML label）；`test_buffer_names_follow_gml_names_rule`（input_buffer_N.bin 按 contracts/gml_names.py 校验）；`test_signature_fallback_and_gaps`（构造缺名场景走签名对齐、剩余进 gaps）；`test_structural_replication_counted`（未实测 block 的算子按结构签名命中实测档位、coverage.replicated_ops 计数）；`test_non_gml_ops_not_gaps`（SPLIT/GATHER 等无厂商对应家族→non_gml_ops 单列、不进 gaps）；`test_absorbed_ops_marked`（placement absorbed 清单→join=absorbed 不计 gaps）。`genesim/tests/sim/test_vendor_phase.py`：`test_ceva_missing_vendor_phase_raises`、`test_non_ceva_missing_file_still_runs`、`test_engine_cycles_override_static_phase`（配表后 latency=engine_cycles×cycle_period_ns，非推算值）、`test_no_table_falls_back_to_phase_chain`（vendor_phase_cycles=None 时与改动前同值）、`test_stage_fallback_counted_in_ledger`、`test_gaps_rejected_in_ceva_mode`、`test_manifest_records_cost_source`。`tests/test_run_full_pipeline_phase.py`：`test_default_cost_source_skips_phase_steps`（默认态函数不被调用）、`test_ceva_backend_rejects_cost_source_phase`、`test_phase_steps_order`。

### 7.2 集成验证
　　日常冒烟（可反复跑，约 1 分钟）：`cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python scripts/export_gml.py --layers 1 --seq-len 16 --out-dir /tmp/gml_out` 验证 gml+bin 产出完好（普通导出不写 bundle.json——清单仅 CEVA 模式落盘，`scripts/export_gml.py:508-509` 的 `_main_ceva` 独占清单写盘——故此步只验证产物完好，不与冻结 M1 配对）；phase 链路冒烟对冻结三件套重放：`python scripts/export_phase_costs.py --bundle test-results/vendor_phase_gt/<bundle> --profile-json <GT内M1> --main-log <GT内M3> --self-check` 验证代价表与映射表结构完整（逐字段非空、映射覆盖率达标、checksum 生成）且与快照逐字节一致（冻结基准由 T9 首次 `--vendor-compile` 端到端建立，此前阶段以 7.1 对冻结 M1 样例的单测为准）。两态对照：`python scripts/run_full_pipeline.py --num-stages 4`（旧链路）与 `--cost-source phase --profile-json <GT内M1> --phase-bundle <GT内bundle>`（新链路）各跑一次，断言前者 summary 与基线逐字节一致、后者 `cost_source=vendor_phase` 且逐算子台账可溯源。主仓快速回归（每轮改动后）：
```bash
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python -m pytest tests/ -q -k "not llama2_7b"
```

### 7.3 验收标准
　　收尾各跑一次的三条命令：
```bash
# flagos-pim-compiler 7B 全量回归
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python -m pytest tests/ -q -k "llama2_7b"
# flagos-pim-compiler 全流程
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')" && python scripts/run_full_pipeline.py --num-stages 4
# genesim 回归
cd /data2/jgfeng_data2/ywci/genesim && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && ./run_all.sh
```
　　逐项对应需求 §五.3 六条验证标准：① 新链路对指定 gml 产出的 phase 数据经 M3 证据链校验、生成逻辑通用（映射键为命名规则而非 case 硬编码）——7.1 采集器用例+阶段三判据；② 映射三方一一可追溯——`test_name_and_node_id_join`+gaps 显式输出；③ genesim 维护映射并用 phase 代价评估（查表直读为选定实现，丙候选吸收进 conf 参数）——`test_engine_cycles_override_static_phase`；④ 代价表与仿真对齐、粒度切换完成——两态对照+`cost_source` 声明；⑤ conf 与 GS 输出逐参数对齐表核销——`ceva.parameter_sources` gs_output 条目核对；⑥ 回归全绿——上述三命令加快速回归。不回归判据：旧链路产物字节变化且无解释、回归用例被删改、新链路失败静默走旧链路、对只读目录写入——任一出现即验收无效（7.1 的 fallback 用例与 `test_default_cost_source_skips_phase_steps` 钉住前两条）。

## 八、对需求文档的修正记录
1. 需求 §一「txt 参数卡 162 行」→ 实测 RMSNorm 卡 133 行、MatMul 卡 186 行，行数随层类型变化；周期值不在卡内、在 profile JSON——与需求 §七.5 自行修正一致，设计以层名关联两源。依据：`wc -l` 实测 prepare_out 样本。  
2. 需求 §一「删除前完整版本在 `1226e96^ = bf5b8a5`，可经 `git show bf5b8a5:orchestrator/<file>` 找回」→ 核实成立，但 bf5b8a5 本身只改 5 文件、未触碰 orchestrator；删除动作在 1226e96（删 14 文件）。结论不变，引用更正为 `git show 1226e96^:orchestrator/<file>`。依据：`git log --diff-filter=D` 实测。  
3. 需求 §一「License 服务器 27000@172.16.10.198」→ 厂商脚本实测 `LM_LICENSE_FILE="27000@172.16.18.198"`（`/data/fjg/ceva/scripts/07_run.sh`）。两址并存记录，列厂商咨询清单。  
4. 需求 R2「FlagTree `ExpandPhases.cpp` 的 `pim.phase-bytes` 属性」→ 该拼写是已被结构化取代的旧裸属性（lit 测试断言不得残留），现行载体是 `phases` 数组属性中 `#pim.phase_spec<index, bytes, unit, reads>` 的 `bytes` 字段。语义不变，术语更正。  
5. 需求 §一「prepare_out/txt_files（下称 M2）」未给全路径 → 实测 `/data/fjg/ceva/env/gc_w4` 下不存在 prepare_out（那是 GC 工作副本），M2 样本在 `/data/fjg/flagOS/xinfangzhou-resource/llama2_w4a8_decode_block_0/prepare_out/`，与原始需求示例路径一致。影响：采集器不以 gc_w4 为 M2 搜索位置。  
6. 需求 R1「逐 task 硬件实测另有 CycleEstimation.csv」→ 补充实测：`/data/fjg/ceva/runs/CycleEstimation.csv` 为 115 万行（顶层另有一份 568MB 全量）。设备级时序仅收尾对照使用，日常链路不依赖。  
7. 需求 §五.1「快速回归（约16秒，232个用例）」→ 实测当前 `tests/` 收集 2292 例、`-k "not llama2_7b"` 后 2243 例（49 例被排除）；232 为历史数字，回归口径以命令实际收集数为准。依据：`pytest --collect-only` 实测。  
8. 需求 R5「送厂商工具得 phase 参数卡与 profile JSON」的厂商入口实测补充：`run_all.sh:74-77` 拒绝 `bundle.json` complete≠true 的包（单阶段包不可直接走 run_all），选图编译须经 `scripts/compile_gml.py <bundle> <run_dir> <graphs...>` 的位置参数；且厂商 GC 每图一进程、每图一份 profile JSON，故 U4 的 block_0 限定落到 P2 选图参数而非导出侧 `--stage`。依据：run_all.sh/compile_gml.py 源码与 `env/gc` 18 份逐图 profile 实测。

## 九、待确认事项
1. 阈值（U1）：三方对照误差数字承诺属产品决策，本期先出基线测量（compare_phase_eval.py 报告），阈值待用户拍板后写入验收。  
2. 旧链路去留（U2）：按长期双轨共存设计；弃用时间表由用户决定。  
3. 命名与默认值（U3）：本设计定为 `--cost-source {pimmlir,phase}`（默认 pimmlir）+ `scheduler.vendor_phase_file`（默认空），如需改名请在实施前告知。  
4. workload 范围（U4）：厂商编译与实测仅 llama2_w4a8 decode block_0 单图（bundle 仍整包导出，系厂商脚本 complete 校验所迫）；其余 31 个同构 decode block 按结构签名复制实测档位（coverage.replicated_ops 留审计，对照报告可证伪）；prefill/其他精度是否纳入待拍板（联动 U10）。  
5. 厂商沟通（U5）：咨询清单由 compare_phase_eval.py 报告附带生成，是否发出由用户掌握。  
6. 32K 参数位（U6）：`hardware_context.engine_spec` 预留 `"32k"` 枚举，数值不填不验证。  
7. 频率口径（U7）：vendor phase 时延换算用 sidecar 自带 frequency=1250（GS 输出同源）；conf `pim.clock_period_ns=1.3333`（750MHz 产品口径）保留给旧链路；两域差异列咨询清单。是否统一由用户与厂商确认后定。  
8. 落盘位置（U8）：数据真源定为主仓 `contracts/vendor_phase.py` schema + 产物落 `genesim/models/llama2_7b_vendor_phase.json`（sidecar 消费），与本设计候选甲一致；如用户倾向 conf 直写（候选丙）需重开设计。  
9. 厂商编译步骤运行方式（新增 U9）：P2 默认调厂商 `compile_gml.py` 选图在厂商工作区执行（产物写入其 runs/ 与槽副本 env/gc_w*/，bundle 整包亦落其 bundles/（约 55G），均与现有 ceva 分支相同的既有操作模式；本侧代码对只读目录零写入）——若「调用厂商脚本写其工作区」也算违反只读约束，请拍板改为完全由用户手工执行厂商编译后提供 `--profile-json`。  
10. prefill 档编译（新增 U10）：默认仅编译 decode 子图，仿真 prefill 段用 decode 档并台账计 fallback；若要求 prefill 档实测，需 bundle 编 prefill 图并扩双档验收。  
11. 落选候选记录：候选乙（塞 cost sidecar）因双生产者共用一文件、生命周期互踩落选；候选丙（conf 直写逐层值）因混淆硬件画像与编译产物、无 gml 身份绑定落选（其硬件参数内核已吸收进 4.3 conf 对齐）；环境变量串联因隐式状态落选。

### 自评审记录
- 第 1 轮（20261125）：发现 10 个问题（M1 顶层实为 21 键非 20、逐层字段实为 34–37 个非 40、PYTHONHASHSEED 在 main.log 第 3 行非首行、test_cost_sidecar.py 实为 25 例非 30 例、placement sidecar 局部形状字段实名 local_in/out_features 且在 :790-791、run_all.sh 步骤开关只收数字须写 --to 4 非 --from env --to ddr、calibrate 校准机制是 evaluate_params+_deep_merge 非 config.override()、test-results/ceva-calib 先例在主仓非 genesim 且冻结资产补同源 bundle、--profile-json 冻结重放缺同源 bundle 配套新增 --phase-bundle 并跳过 P1、7.2 冒烟原命令因普通导出无 bundle.json 且 1 层 bundle 对全 block M1 错配不可运行），已修复  
- 第 2 轮（20261125）：发现 7 个问题（M1 多相层 314/422 层名带相位标签与 201+ 扩展层号、4.2 同名直配 join 不成立改为单相直配+多相前缀还原双规则、P1 --stage decode 单阶段包被 run_all.sh complete≠true 门拒绝且 32 图产 32 份 M1 与单 --profile-json CLI 矛盾改为整包导出+compile_gml.py 选图编译 block_0、E' 全模型仿真对单图实测必触发 gaps 报错补结构同构复制与 non_gml_ops 结构性算子豁免、快速回归实为 2243 例非 232、被删链扇出表实名 contracts/gml_quant.py:151 PHASE_COUNTS 而非 _DQ_LINKS 且 assign_ids 在 :131、E4 为需求未定义悬空引用并修正 E' 临时 conf 先例为 ceva_sim_config(:470) 且冻结资产 55G 整包改精简 bundle），已修复  
- 第 3 轮（20261125）：发现 4 个问题（M2 与 M1 实测层名重叠仅 2 不能"同名关联"改为同源编译产物关联、前缀还原规则漏 10 层非相位附加段（RoPE 子算子/嵌套 DQ）改为对 GML label 集最长前缀匹配并在 7.1 补样例、7.2 引用 export_gml.py:413 错位改为 :508-509 的 _main_ceva、prefill 中间产物 18G 无据改为 compile_gml.py 注释口径 16G），已修复


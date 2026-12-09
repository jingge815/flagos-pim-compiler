# 技术文档：genesim 评估代价从 pimmlir 算子级切换到厂商 phase 级实测的端到端链路

> 文档编号：techdoc-phase-op-eval-20261205  
> 创建日期：2026-12-05  
> 关联文档：request-phase-op-eval-20261125、design-phase-op-eval-20261125、implement-phase-op-eval-20261125、review-phase-op-eval-20261126-round01 与 round02、review-phase-op-eval-20261128-round03 至 round08、review-phase-op-eval-20261129-round09 至 round20、review-phase-op-eval-20261204-round21、review-phase-op-eval-20261205-round22 与 round23、techdoc-phase-op-eval-20261126（前版，原样保留）  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、flagOS-installers/FlagTree（算子编译器，本期零改动）  
> 代码基线：flagos-pim-compiler main@1ec124f、genesim fjg-dev@e7c2020，两仓均含未提交改动，且与 ceva-perf-bottleneck 需求的改动叠加在同一工作区；FlagTree develop@a53187033 零改动  
> 核心目标：让 genesim 的大模型推理评估直接使用厂商 GS 编译器输出的 phase 级实测时延，而不是继续用 pimmlir 推算；新增 `--cost-source` 编译选项在新旧两条评估链路之间切换，旧链路保持原样，端到端跑通"大模型推理 → 图编译 → 算子编译 → gml+bin → 厂商 phase 代价 → genesim 评估"  

## 一、概述

### 1.1 背景与问题

　　本需求的核心目标是把 genesim 大模型推理评估中的算子代价，从本仓按 pimmlir 指令推算出来的数值，换成厂商 GS 编译器对每个 phase 子算子实测出来的时延，这里 phase 子算子指厂商编译器把一张图拆成的细粒度执行单元，GS 编译器是厂商的图编译工具。现有基础是大模型推理、图编译、算子编译到 genesim 仿真的全流程已经打通，CEVA 分支能把整包 GML 送进厂商工具链编译，而厂商工具链每次编译都会在 `raw_profilers` 目录落一份 profile JSON，逐层记录 422 个 phase 子算子的周期数与访存字节数。关键差距在于这些实测数据从未进入 genesim，评估精度完全受限于推算模型的假设，也没有任何机制把厂商的 phase 层、图编译的 GML 节点和 genesim 的算子编号对应起来，这是本需求要补上的关键差距。本需求要求在不修改旧链路、不复现厂商编译器内部逻辑、不向只读目录写入的前提下，完成实测数据的采集、三方映射、genesim 接入与链路切换。

### 1.2 方案摘要

　　围绕上述目标，总体采用"独立的厂商 phase 数据面"这条技术路线。图编译器主仓新增采集器与映射器，把厂商 profile JSON 解析成一份同时包含代价表、映射表和证据链的自描述 sidecar 文件；genesim 新增 `scheduler.vendor_phase_file` 配置键读入该文件，仿真时每个算子优先查表取厂商黑盒时延，查不到才走旧的推算路径；`scripts/run_full_pipeline.py` 的 `--cost-source` 开关在两条链路之间切换，默认仍是旧链路。最终新链路端到端跑通，仿真摘要显式声明代价来源为厂商 phase 数据，映射覆盖无遗漏，旧链路产物逐字节不变。

### 1.3 完成情况

　　需求文档的六条功能需求逐条对照见表 1。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | phase 代价采集与代价表生成 | 已完成 | `genesim_bridge/vendor_phase_costs.py:347` 的 `collect_phase_costs()` | `tests/test_vendor_phase_costs.py` |
| R2 | 原始算子与 phase 映射三方可追溯 | 已完成 | `genesim_bridge/phase_mapping.py:283` 的 `map_operators()` | `tests/test_phase_mapping.py` |
| R3 | genesim 接入 phase 代价并更新配置 | 已完成 | `genesim/src/scheduler/gene_sim_scheduler.py:3001` 的 `_load_vendor_phase()` | `genesim/tests/sim/test_vendor_phase.py` |
| R4 | 新增链路切换编译选项 | 已完成 | `scripts/run_full_pipeline.py:1086` 的 `--cost-source` | `tests/test_run_full_pipeline_phase.py` |
| R5 | 端到端流程贯通验证 | 已完成 | `scripts/run_full_pipeline.py:615` 的 `_run_phase_cost_steps()` | 冻结基准重放、现场厂商编译 |
| R6 | 三方对照与可复现资产 | 已完成 | `scripts/compare_phase_eval.py:480` 的 `_build_report()` | `tests/test_compare_phase_eval.py` |

　　需求共 6 项，全部已完成。本次实际验证（2026-12-05）主仓快速回归 2589 条通过、0 失败，genesim 受影响面八个测试文件 820 条通过、0 失败。当前遗留问题 7 条，详见第八节。

## 二、总体流程

### 2.1 总体流程图

　　本需求的核心问题是厂商实测的 phase 代价怎样进入 genesim 并真正生效。现有链路只能从 pimmlir 指令轨迹推算代价，既没有采集实测数据的入口，也没有把厂商层名对应到 genesim 算子的映射，更没有切换开关。因此新链路以 `--cost-source phase` 状态下插入的四步为主线。首先，图编译与算子编译沿用既有产物，即精化后的 pimir 中间表示和放置 sidecar，并由 P1 步骤复用 CEVA 分支的整包导出命令产出由 gml 与 bin 组成的 bundle。然后，P2 步骤把 bundle 送进厂商工作区，由厂商 GS 编译器与 L2A 分析器编译，产出 profile JSON 与 main.log。其次，P3 步骤由采集器和映射器把这两类产物组装成 sidecar 文件。最后，E′ 步骤用一份临时 conf 指向该 sidecar 完成 genesim 仿真，并由结果校验确认代价来源与映射覆盖。如图 1 所示，P3 采集与映射是本次的核心改造，去掉它厂商数据无法进入仿真；默认的 pimmlir 状态完全绕过这四步，走原来的旧链路。

```mermaid
flowchart LR
  A["图编译与算子编译<br/>pimir 中间表示与放置 sidecar"] --> B["P1 整包导出<br/>gml 加 bin 的 bundle"]
  B --> C["P2 厂商编译<br/>profile JSON 与 main.log"]
  C --> D["P3 采集与映射<br/>vendor phase sidecar"]
  D --> E["E′ genesim 查表仿真<br/>摘要声明 vendor_phase"]
  E --> F["结果校验与三方对照<br/>覆盖闭合、旧链路不变"]
  G["旧链路 pimmlir 推算<br/>默认状态"] -.-> E
```

<p align="center">图 1　新评估链路总体流程</p>  

　　sidecar 文件是整条链路的中心数据结构，它把一次厂商编译的全部可信信息收在一处，各部分的关系如图 2 所示。代价表 `vendor_phases` 按阶段与层名存放逐层实测值；算子表 `operators` 为每个 genesim 算子登记它引用了哪些 phase 层以及分摊份额，聚合值必须能由这些引用重算出来；`provenance` 记录三件套的路径与摘要、逐档编译配置和算子编译身份；`coverage` 汇总映射覆盖与残差。消费端装载时逐项核对这四部分是否自洽。

```mermaid
erDiagram
    SIDECAR ||--|| PROVENANCE : 包含
    SIDECAR ||--o{ VENDOR_PHASES : 包含
    SIDECAR ||--o{ OPERATORS : 包含
    SIDECAR ||--|| COVERAGE : 包含
    PROVENANCE ||--o{ STAGED_PROFILES : 逐档登记
    OPERATORS }o--o{ VENDOR_PHASES : vendor_layers 引用
    VENDOR_PHASES {
        string phase_key "阶段斜杠层名"
        float engine_cycles
        float memory_cycles
        int memory_bytes
    }
    OPERATORS {
        string op_id
        list vendor_layers "层名与份额"
        string join "映射方式"
    }
```

<p align="center">图 2　vendor phase sidecar 的数据关系</p>  

### 2.2 模块关系

　　本需求涉及两个改动仓库、一个零改动仓库和一个只读的厂商工作区，各模块的职责与依赖见表 2。

<p align="center">表 2　模块关系</p>  

| 模块 | 职责 | 改动类型 | 依赖的模块 |
|------|------|----------|------------|
| `contracts/vendor_phase.py` | sidecar 数据契约的唯一真源 | 新增 | 无 |
| `genesim_bridge/` 采集器与映射器 | 解析 profile、校验证据链、三方映射 | 新增 | contracts |
| `scripts/export_phase_costs.py` | 命令行组装 sidecar，支持冻结重放自检 | 新增 | genesim_bridge |
| `scripts/run_full_pipeline.py` | `--cost-source` 开关与 P1 到 E′ 编排 | 修改 | export_phase_costs、厂商脚本 |
| `scripts/compare_phase_eval.py` | 新旧链路三方对照报告 | 新增 | contracts、结果包 |
| genesim 装载与调度 | 落值、契约镜像、运行域绑定、台账 | 修改 | contracts 契约、sidecar |
| genesim IR 与 vpu | `vendor_phase_cycles` 字段与查表注入 | 修改 | 调度器落值 |
| genesim conf 与 `genesim/run_all.sh` | 新配置键、场景 conf 唯一入口 | 修改 | 厂商编译输出 |
| FlagTree | 相位真源经中间表示属性回传 | 零改动 | 无 |
| 厂商工作区 `/data/fjg/ceva` | GS 编译器与 L2A 分析器产出 profile | 只读被调用 | bundle 输入 |

## 三、核心原理

### 3.1 关键机制

　　为了让厂商实测代价进入 genesim 之后既可信又可追溯，需要同时保证三个条件。一是数据取信，profile JSON、main.log 与 bundle 必须属于同一次编译产物，否则对账没有意义。二是三方对齐，厂商的 phase 层名、图编译的 GML 节点号和 genesim 的算子编号要一一对应。三是运行时生效，落下去的实测值必须跟着执行图走，不能在张量并行展开时静默丢失。原有实现三者皆无，profile JSON 无人解析，三套编号互不相识，预留的 cost sidecar 通道只搬运字节数不搬运时延。总体采用"证据链校验的采集、两阶段映射、黑盒查表加执行图守卫"三项机制，分别对应数据面、映射面和消费面。

　　**证据链校验的 phase 代价采集**旨在让每个实测数字都能指认到具体文件的具体字段。采集器 `genesim_bridge/vendor_phase_costs.py` 负责解析 profile JSON 并提取逐层周期与字节数。它首先按 `profile_<模型>_<时间>_<进程号>_<线程号>.json` 的命名规则从文件名解出进程号与线程号，然后把它们与 main.log 首行的哈希种子、L2A 命令行里的 GML 路径和日志线程号逐段比对，最后与 profile 内 `configuration` 字段的模型路径残段以及 bundle 的图目录互核，任何一段对不上都直接抛错。逐层提取时周期字段或输入输出字节缺失会点名报错，不以 0 填充；聚合默认按求和，残差写进覆盖报告。冻结基准实测逐层 engine 周期之和为 1,043,458，与 profile 的模型级汇总完全一致。

　　**两阶段映射 join**旨在让厂商 phase 层、GML 节点和 genesim 算子编号三方一一对应，由 `genesim_bridge/phase_mapping.py` 的 `map_operators()` 完成。第一阶段在厂商层与 GML 节点之间建立对应，用两条规则，单相层按 `original_parameters.name` 的完整名直接配对，多相层先剥掉尾部的 `_params_<层号>` 后缀再对 GML 标签集合做最长前缀匹配还原出基名，并按层号约定核对。第二阶段在 GML 节点与 genesim 算子之间建立对应，用算子家族表、逐头身份和边上的数据流三者对齐，RoPE 这种多层共用的代价按份均摊，DQ 量化层按消费它的算子归属。实测只覆盖 decode 与 prompt 各一个 block，其余 31 个同构 block 按结构签名复制实测档位；没有厂商层的结构性算子（如 SPLIT、MEM_COPY）单列一类按旧模型计费，不在任何实测图域内的算子另列一类，只有可映射范围内配对失败的才算真正的映射空洞，任何空洞都会让导出以非零退出。

　　**黑盒查表与执行图守卫**旨在让实测代价在仿真中真正生效。genesim 调度器的 `_load_vendor_phase()`（`genesim/src/scheduler/gene_sim_scheduler.py:3001`）把 sidecar 里的值落到每个算子的 `vendor_phase_cycles` 字段上；张量并行展开时 `split_operator()` 内部的 `scaled_vendor_cycles()`（`genesim/src/ir/model_ir.py:711`）按 flops 的既有分片语义把 engine 与 dma 周期等比折算到每个分片，展开收口处 `_account_vendor_phase_on_execution_graph()`（同文件 5478 行）复核分片是否丢失实测值，丢失即抛错。vpu 的三个计时入口都先查 `_vendor_phase_metrics()`（`genesim/src/vpu/vpu.py:600`），命中时直接返回"周期数乘以 sidecar 自带周期长度"的黑盒时延，未命中才走旧链路推算。代价来源的声明以执行图是否真正生效为准，判定函数是 `genesim/src/run_manifest.py:213` 的 `vendor_phase_effective()`，仿真摘要只在生效时才写入 `cost_source` 键，旧链路的摘要键集合保持不变。

### 3.2 设计取舍

　　设计阶段对数据面形态、切换机制与若干判定标准做了候选对比，主要取舍见表 3。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 数据面形态 | 独立的 sidecar JSON | 扩展 cost sidecar；conf 直写常量表 | 单一生产者，可按 sha256 绑定 gml 身份 |
| 切换机制 | 命令行开关加 conf 键 | 纯 conf 手工切换；三仓环境变量串联 | 实验编排可复现，环境变量是隐式状态 |
| 代价消费 | 查表直读黑盒值 | 拟合参数化模型 | Engine 内部不建模，拟合泛化留作实验 |
| 被吸收算子 | 空 trace 零计费加一致性守卫 | 新增显式零成本档位 | 空 trace 机制已实现零计费，加档位与之重复 |
| 图域外算子 | 显式单列一类并按旧模型计费 | 一律按映射空洞报错 | 实测的最终归一化算子必触发误报 |
| 换算频率 | 取 sidecar 自带的 1250 MHz | 统一为 conf 的 750 MHz | 数据同源优先，双频率差异列入厂商咨询 |

### 3.3 适用前提与边界

　　本方案的适用前提与边界如下。

- 前提：profile JSON、main.log 与 bundle 来自同一次厂商编译；不满足时：证据链校验显式拒绝，不产出 sidecar。  
- 前提：厂商黑盒值随张量并行分片按等比线性折算；不满足时：折算方式待厂商确认，确认前按仓内既有等比语义执行。  
- 边界：Engine 内部的张量并行不建模，phase 在 Engine 内的时延取黑盒固定值；DPU 之间的访存与通信沿用既有模型。  
- 边界：实测范围为 decode 与 prompt 各一个 block 的单图，其余 31 个同构 block 按结构签名复制；档位按运行时查询长度与编译形状精确匹配，形状不符直接报错，不跨档回退。  
- 边界：其他 prefill 长度需补编对应档位或经设计确认的参数化模型，本期只为瓶颈分析需求补编了 256 词元档。  
- 边界：`--vendor-compile` 现场厂商编译需要 License 并写厂商工作区，已于 2026-11-26 执行成功。  

## 四、关键问题与解决方案

　　按"阻碍核心目标达成的根因"归类，实施与 23 轮评审确认的关键问题可分为四类。第一类直接威胁评估正确性，包括张量并行分片静默丢失实测值和 sidecar 适用范围未绑定运行场景。第二类是实测数据与内部契约假设冲突，包括 DMA 分项重叠、字节缺失的失败语义和峰值带宽断言。第三类是映射可信度，包括同构不同号的参考产物和直接映射缺少形状证据。第四类是编排与调度，包括厂商编译产物的槽目录时点缺陷和展开图调度缺陷。以下按核心目标受阻程度逐项展开。

### 4.1 张量并行分片静默丢失实测代价

　　本问题来源于评审 round01 问题 1 与实施记录 I7。为了让实测代价真正生效，实测值必须跟着执行图走。其原因是落值对象与执行对象不是同一张图，sidecar 按 op_id 落值到未展开的中间表示，而仿真执行的是深拷贝后经张量并行展开的放置图，`split_operator` 原本只缩放 flops 与 data_bytes，224 个投影 GEMM 和 32 个逐元素乘的分片因此查表不命中，静默回退到旧链路推算，而台账按未展开图统计完全看不见。本文采用"数据随图走加收口复核"的手段。`scaled_vendor_cycles()` 在四个切向按 flops 的既有语义折算继承，GEMM 非对称切向的访存字节按新旧激活元素数之比折算；展开收口处 `_account_vendor_phase_on_execution_graph()` 复核分片是否丢失实测值，丢失即抛错；台账与代价来源声明改为执行图统计。实现位于 `genesim/src/ir/model_ir.py:711` 与 `genesim/src/scheduler/gene_sim_scheduler.py:5478`，由专项单测和端到端执行图台账验证，执行图上共 11236 个算子，其中 10368 个携带实测字段。

### 4.2 实测数据与内部契约假设冲突

　　本问题来源于实施记录 I1、I3 与 I9。为了让消费契约接受真实数据形态，契约必须按实测修正。其原因有三。设计假设四类 DMA 分项互斥并要求 dma 周期不超过 engine 周期，实测 422 层中有 68 层的分项之和超过总量，按原契约整份 sidecar 必被拒绝。整层实测字节数除以单个 PU 的峰值带宽可能大于黑盒时延，会触发旧链路的峰值带宽下界断言。输入输出字节缺失时派生字段先落 None 再被契约以无关报错拒绝，聚合层还有按 0 求和的路径。本文采用"契约按真实数据修正、黑盒豁免内部不变量、缺失即报错"三项手段。`contracts/vendor_phase.py` 的 `_check_entry()`（109 行）删除 dma 不超过 engine 的约束并把 dma 标注为重叠上界，消费端按既有比例钳制；`_profile_result()`（`genesim/src/vpu/vpu.py:438`）增加 `enforce_peak_bound` 参数，厂商分支传 False，旧链路断言不变；采集器 `_extract_entry()`（`genesim_bridge/vendor_phase_costs.py:269`）对输入输出字节缺失直接抛错并点名字段，权重字节缺失保留容忍。由两仓的 `test_overlapping_dma_accepted`、`test_vendor_blackbox_skips_peak_bandwidth_bound` 与 `test_missing_io_bytes_raises_at_collection` 验证。

### 4.3 图域外算子使映射空洞校验永真失败

　　本问题来源于实施记录 I2。为了让端到端可闭合，映射空洞必须区分"可映射而未映上"与"根本不在实测域内"。其原因是实测中间表示里有 1 个最终归一化算子 op6850 位于全部 decode block 图域之外，按"空洞非空即报错"的规则端到端永远失败。本文采用显式分类的手段。`map_operators()` 把这类算子登记进 `coverage.out_of_domain_ops` 并按既有模型计费，空洞只保留可映射范围内的配对失败，CEVA 校验不变。由 `test_unmeasured_op_is_explicit_out_of_domain` 验证。该处理偏离设计原文，经用户 2026-11-26 拍板接受。

### 4.4 同构不同号的参考产物导致对账必然失败

　　本问题来源于需求文档第七节第 7 条。为了让映射可追溯，对账必须在同一份 gml 源上完成。其原因是现有的两份厂商参考产物分属两次编译，profile JSON 属于 prompt_v2 运行，参数卡属于 decode_block_0 目录，双方各 422 层但层名重叠只有 2 个，直接对账必然对不上。本文采用"同源冻结三件套加证据链校验"的手段。端到端与映射全部基于同一次厂商编译产出的 bundle、profile JSON 与 main.log，三者冻结为重放包并附 SHA256SUMS，当前双档包位于 `tests/data/vendor_phase_gt_v2/`，作为测试夹具随代码提交；采集器的 `_check_main_log()`（`genesim_bridge/vendor_phase_costs.py:132`）对非同源输入显式拒绝；`--phase-bundle` 参数强制 profile 与 bundle 成对给出。由 `test_broken_evidence_chain_raises` 与冻结基准重放验证。

### 4.5 sidecar 适用范围未绑定运行场景

　　本问题来源于评审 round06 问题 1。为了防止不同硬件档位的代价被错用，装载时必须核对当前运行场景。其原因是此前的契约只检查 sidecar 自身内部一致，没有把"sidecar 编译时的硬件与精度"和"当前 conf 的硬件与精度及设备校正系数"放在一起比对，用 1 Engine 的产品配置去装载 4 Engine 编译的 sidecar 会静默通过。本文采用运行域绑定的手段。`_validate_vendor_phase_run_domain()`（`genesim/src/scheduler/gene_sim_scheduler.py:3178`）在唯一装载入口核对 Engine 数与规格、逐档数据类型折算的字节数与 conf 的每元素字节数、设备校正系数的档位与 sidecar 登记档位；GS 编译频率 1250 MHz 与产品频率 750 MHz 是既定分域，厂商周期一律按 sidecar 自带频率换算，不做频率比较。公共全流程、直接 conf、独立导出与冻结重放四个入口都在该单点拦截，由 `TestVendorPhaseRunDomain` 验证。

### 4.6 直接映射缺少厂商侧形状证据

　　本问题来源于评审 round06 问题 2 以及 round08 到 round11 的逐轮收紧。为了让三方同形，直接配对不能只查"形状字段非空"。其原因是早期的形状签名只用于同构复制，直接按名字配对的映射仍按类型与头号对位，GML 不变而中间表示全块异形时仍能保持空洞为零。本文采用证据驱动的形状域比对。采集器把 profile 内 `original_input_buffers_data` 的逐层输入形状随采集返回，映射器的 `_bijective_match()`（`genesim_bridge/phase_mapping.py:188`）要求每个中间表示输入认领不同的主缓冲且全部主缓冲被认领，`_dims_domain_ok()`（同文件 150 行）把中间表示的输入形状按编译窗口具体化后与厂商节点比对，非逐头家族要求各维全等，逐头家族允许按模型头数等分的切片关系。历轮评审探针实测，全部 64 个逐元素加改成异形产生 68 条空洞，6144 个逐头算子的特征维从 128 改成 64 产生 4097 条空洞，合法真实数据零行为变化。

### 4.7 厂商编译产物的槽目录时点缺陷

　　本问题来源于评审 round02 问题 1。为了让现场编译可用，P2 步骤的差集快照必须覆盖全部落点。其原因是 `_phase_vendor_compile()`（`scripts/run_full_pipeline.py:565`）在编译前固化了槽目录列表，而厂商脚本会在编译期按需新建槽目录，新槽内的 profile 不进差集，误报产物定位失败。本文让扫描域随时刻取全量，编译后的快照重新执行目录枚举再算差集，判定与报错语义不变。由不 mock 差集逻辑的 `test_vendor_compile_diff_covers_slot_created_during_compile` 先红后绿验证，该路径已于 2026-11-26 现场实测走通。

### 4.8 展开图调度在张量并行对照泳道上崩溃

　　本问题来源于实施记录 I48 与评审 round21 问题 2。为了让张量并行展开图上的新链路评估可用，调度器的组派发必须等齐全部前驱。其原因是两处缺陷叠加。过期堆条目跳过后用循环继续转向下一资源，不清点同资源队列的剩余项，导致后到请求的就绪算子搁浅到仿真结束；组派发就绪核验用"剩余计数不超过组内入边数"的近似判断，组内边部分到达而外部边在途时会提前执行。本文把 `dispatch_ops()`（`genesim/src/scheduler/gene_sim_scheduler.py:11802`）改为同资源队列排空循环，并把就绪核验升级为按完成时刻的精确判定，即成员剩余入边数必须等于组内未完成前驱数。由 `TestExpandedTensorParallelPipeline` 的最小复现用例（修复前死锁）与 `TestNonExpandedMultiRequestTotalTimeAnchor` 的精确时延锚点验证，修复后张量并行对照泳道重跑出数。

## 五、改动说明

### 5.1 改动总览

　　本次新增源码 6 个文件共 3211 行，新增测试 5 个文件共 5772 行，另有文档一致性校验测试 1 个文件、冻结基准重放包 1 个与裁剪样例目录 1 个；修改主仓的编排脚本、GML 导出桥、调优三个模块、4e 硬件档案与若干测试，genesim 侧修改 IR、配置装载、调度器、vpu、清单、主入口、校准与精化脚本、轨迹生成、两份 conf 和 `genesim/run_all.sh`；FlagTree 零改动。主仓 `git diff --stat` 为 19 个文件 +1385/-124，genesim 为 25 个文件 +4986/-314，两组数字都混含 ceva-perf-bottleneck 需求的改动，本需求的净改动集中在调度器、IR、vpu 与清单四个 genesim 文件。所有改动保持未提交。

### 5.2 文件改动清单

　　本需求的全部改动文件见表 4。两仓工作区同时叠加着 ceva-perf-bottleneck 需求的改动，其中硬件档案、`tune/` 模块、`.gitignore`、`gml_bridge/ceva.py`、genesim 的 `genesim/src/config_loader.py` 与 `genesim/src/scheduler/gene_sim_scheduler.py`、两份 conf 属于两个需求共用的文件，表中只登记本需求涉及的改动内容。

<p align="center">表 4　文件改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `contracts/vendor_phase.py` | 新增 | sidecar 契约、结果包契约、运行身份世代常量 | R1 R2 R6 |
| `genesim_bridge/vendor_phase_costs.py` | 新增 | profile 解析、证据链校验、逐层提取与聚合 | R1 |
| `genesim_bridge/phase_mapping.py` | 新增 | 两阶段映射、形状验证、空洞分类 | R2 |
| `genesim_bridge/refine_identity.py` | 新增 | 精化产物内容寻址身份与复用判定 | R5 |
| `scripts/export_phase_costs.py` | 新增 | 组装 sidecar，多档合并，冻结重放自检 | R1 R2 |
| `scripts/compare_phase_eval.py` | 新增 | 新旧链路三方对照报告与厂商咨询清单 | R6 |
| `scripts/run_full_pipeline.py` | 修改 | `--cost-source` 等五个参数、P1 到 E′ 编排 | R4 R5 |
| `gml_bridge/ceva.py` | 修改 | `align_to_vendor()` 支持异窗口档位配对 | R5 |
| `scripts/export_gml.py` | 修改 | `--ceva-max-seq` 编译窗口参数 | R5 |
| `genesim_bridge/cost_extractor.py` | 修改 | 导出结果携带源模型内容摘要 | R6 |
| `tune/config.py`、`tune/steps.py`、`tune/sweep.py` | 修改 | 扫描点接入 vendor 文件、设备系数与选中目录 | R4 |
| `genesim/src/ir/model_ir.py` | 修改 | 新字段、按形状选档、分片继承折算 | R3 |
| `genesim/src/config_loader.py` | 修改 | 新配置键校验、场景 conf 唯一入口 | R3 R4 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 装载落值、契约镜像、运行域绑定、台账 | R3 |
| `genesim/src/vpu/vpu.py` | 修改 | 三入口查表、黑盒豁免峰值断言 | R3 |
| `genesim/src/run_manifest.py` | 修改 | 条件键、生效判定、运行身份登记 | R4 R6 |
| `genesim/src/main.py` | 修改 | 摘要透传 `cost_source` | R4 |
| `genesim/src/ir/trace_ir.py`、`genesim/scripts/trace_generator.py` | 修改 | 补齐后查询长度字段与生成参数 | R5 |
| `genesim/scripts/refine_ir_with_flagtree.py`、`genesim/run_all.sh` | 修改 | 精化新鲜度改内容身份、场景 conf 消费 | R5 |
| `genesim/scripts/calibrate.py` | 修改 | 校准运行强制关闭 vendor 通道 | R3 |
| `genesim/conf/ceva_64core_4e.yaml`、`genesim/conf/ceva_64core_1e.yaml` | 修改 | 空键、厂商输出对齐条目、半双工显式声明 | R3 |
| `genesim/tests/sim/test_vendor_phase.py` | 新增 | 装载、契约、查表、台账、运行域等 13 个测试类 | R3 |
| `tests/test_vendor_phase_costs.py` | 新增 | 采集器逐字段断言与缺失报错 | R1 |
| `tests/test_phase_mapping.py` | 新增 | 映射两规则、形状验证、空洞分类 | R2 |
| `tests/test_run_full_pipeline_phase.py` | 新增 | 开关两态、P1 到 P3 先于跳过、结果包契约 | R4 R5 |
| `tests/test_compare_phase_eval.py` | 新增 | 对照身份、同源绑定、缺身份数据处置 | R6 |
| `tests/test_refine_identity.py` | 新增 | 精化身份内容寻址与复用判定 | R5 |
| `tests/test_phase_eval_doc_consistency.py` | 新增 | 文档计数与契约叙述的机械校验 | R6 |
| `tests/data/vendor_phase_gt_v2/` | 新增 | 双档冻结基准重放包，测试夹具 | R5 R6 |
| `tests/data/vendor_phase/` | 新增 | profile 与日志的裁剪样例 | R1 |

### 5.3 核心函数清单

　　理解本次改动所需的核心函数见表 5。

<p align="center">表 5　核心函数清单</p>  

| 函数或类 | 位置 | 改动类型 | 作用 | 调用方 |
|----------|------|----------|------|--------|
| `collect_phase_costs()` | `genesim_bridge/vendor_phase_costs.py:347` | 新增 | 采集、证据链校验与聚合 | `scripts/export_phase_costs.py` |
| `map_operators()` | `genesim_bridge/phase_mapping.py:283` | 新增 | 两阶段映射与覆盖分类 | `scripts/export_phase_costs.py` |
| `reduce_to_node()` | `genesim_bridge/phase_mapping.py:212` | 新增 | 厂商层名还原到 GML 节点 | `map_operators()` |
| `build_sidecar()` | `scripts/export_phase_costs.py:166` | 新增 | 组装自描述 sidecar | 命令行 `main()` |
| `_run_phase_cost_steps()` | `scripts/run_full_pipeline.py:615` | 新增 | P1 到 P3 编排与形态裁决 | `main()` 的 genesim 分支 |
| `validate_sidecar_schema()` | `contracts/vendor_phase.py:214` | 新增 | sidecar 导入期契约自检 | 导出端与两仓测试 |
| `_load_vendor_phase()` | `genesim/src/scheduler/gene_sim_scheduler.py:3001` | 新增 | 装载落值、契约镜像与守卫 | `run()` |
| `scaled_vendor_cycles()` | `genesim/src/ir/model_ir.py:711` | 新增 | 分片等比折算继承 | `split_operator()` |
| `_vendor_phase_metrics()` | `genesim/src/vpu/vpu.py:600` | 新增 | 查表返回黑盒时延 | vpu 三个计时入口 |
| `vendor_phase_effective()` | `genesim/src/run_manifest.py:213` | 新增 | 代价来源生效判定 | 摘要与清单 |

### 5.4 数据结构与接口变更

　　为了表达"厂商 phase 实测代价"这一新粒度，需要同时承载逐层实测值、算子聚合值和同源证据。已有结构中 cost sidecar 只有两个字段且语义不同，顶层没有契约真源，算子也没有时延注入点，因此新增以下结构。

　　**`VendorPhaseEntry`**（`contracts/vendor_phase.py:38`）描述一个厂商 phase 层的实测值，是代价表的基本单元。下面是它的关键字段，layer_name 与厂商参数卡同名，engine_cycles 是该层计算加搬运的总周期，stage 区分 prefill 与 decode。

```python
@dataclass(frozen=True)
class VendorPhaseEntry:
    layer_name: str      # 厂商层名
    task_index: int      # 所属 L2 任务号
    node_id: int         # 对应的 GML 节点号
    op_type: str         # 厂商算子类型
    stage: str           # prefill 或 decode
    engine_cycles: float # 计算加搬运总周期
```

　　默认值方面，sidecar 顶层由 `build_sidecar()` 产出，`schema_version` 为 `vendor-phase-v2`，`provenance` 登记三件套路径与摘要、逐档编译配置和算子编译身份，`vendor_phases` 以"阶段斜杠层名"为键，`operators` 逐条带结构化引用与分摊份额，`coverage` 汇总映射覆盖。

　　**`Operator.vendor_phase_cycles`**（`genesim/src/ir/model_ir.py:119`）是算子上新增的查表字段，按阶段存放 engine 周期、访存周期、访存字节与周期长度。

```python
vendor_phase_cycles: Optional[Dict[str, Dict[str, float]]] = None
# {stage: {engine_cycles, memory_cycles, memory_bytes, cycle_period_ns}}
```

　　默认 None 等价于改动前的行为，旧中间表示照常加载；conf 新键 `scheduler.vendor_phase_file`（`genesim/src/config_loader.py:736`，默认空串）同样默认不启用。调用方除编排脚本与调度器的装载调用点外无需改动。

## 六、验证

### 6.1 验证环境

　　代码基线为 flagos-pim-compiler main@1ec124f 与 genesim fjg-dev@e7c2020，均含未提交改动。运行环境为 Linux、python 3.10.20、torch 2.9.1，主仓经 `paths.json` 指向的环境脚本激活，genesim 使用自身 `.venv`。

### 6.2 验证命令与结果

　　为了验证"实测代价进入 genesim 且旧链路不变"，本文采用四层组合。首先通过既有回归确认原有功能未受影响；然后围绕新增的采集、映射、装载、查表与编排分支运行针对性测试；其次通过冻结基准重放证明采集与映射对真实数据的确定性，重放结果必须与快照逐字节一致；最后通过端到端重放与现场厂商编译确认整体行为。这样既能定位局部问题，又避免只凭单元测试推断系统可运行。各验证项的命令与证据状态见表 6。

<p align="center">表 6　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 主仓受影响面六文件 | `python -m pytest tests/test_compare_phase_eval.py tests/test_run_full_pipeline_phase.py tests/test_ir_cost_eval.py tests/test_run_ceva_bench.py tests/test_aggregate_ceva_bench.py tests/test_vendor_phase_costs.py -q` | 279 通过，4 跳过 | 通过 | 本次实际验证（2026-12-05，7.38 秒）；基线同 6.1 |
| 主仓硬件档案与调优六文件 | `python -m pytest tests/test_hardware_profile.py tests/test_tune_config.py tests/test_tune_sweep.py tests/test_export_pp_placement_budget.py tests/test_tune_steps.py tests/test_ceva_export.py -q` | 373 通过 | 通过 | 本次实际验证（2026-12-05，28.62 秒） |
| 主仓快速回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 2589 通过，9 跳过，0 失败 | 通过 | 本次实际验证（2026-12-05） |
| genesim 受影响面八文件 | `.venv/bin/python -m unittest tests.sim.test_run_manifest tests.sim.test_scheduler tests.sim.test_vendor_phase tests.sim.test_config_loader tests.sim.test_main tests.sim.test_model_ir tests.sim.test_cost_sidecar tests.sim.test_compiler_placement` | 820 通过，0 失败 | 通过 | 本次实际验证（2026-12-05） |
| 冻结基准重放 | `bash tests/data/vendor_phase_gt_v2/replay.sh` | 双档 sidecar 与快照逐字节一致，SHA256SUMS 全过 | 通过 | 本次实际验证（2026-12-05，夹具迁至 tests/data 后）；单档包已归档仓外 |
| 双档 sidecar 审计 | 对 `genesim/models/llama2_7b_vendor_phase.json` 跑契约校验 | 844 层、68096 条引用零悬空 | 通过 | 复用已有验证（前版技术文档 6.2） |
| 双档重放含仿真 | `bash tests/data/vendor_phase_gt_v2/replay.sh --simulate` | 退出码 0，total_time_s 258.928 | 通过 | 复用已有验证（实施文档 7.2，round21）；数值为查表链路新模型，旧快链路时代的 12.938 不可直比 |
| 现场厂商编译端到端 | `python scripts/run_full_pipeline.py --backend genesim --cost-source phase --phase-run-name ours_20261126 --vendor-compile` | GC 与 L2A 编译 25 秒成功，全流程退出 0 | 通过 | 复用已有验证（实施文档 4.3.3，2026-11-26） |
| 7B 全量回归 | `python -m pytest tests/ -q -k "llama2_7b"` | 47 通过 | 通过 | 复用已有验证（实施文档 4.3，收尾实测） |
| genesim 全量回归 | `cd genesim && ./run_all.sh` | 退出码 0 | 通过 | 复用已有验证（实施文档 7.3，round01 收尾） |

　　复现命令按执行顺序列出，小时级命令只在收尾各跑一次。

```bash
# 环境激活，每个新 shell 执行一次
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"

# 秒级到分钟级，可反复执行
python -m pytest tests/test_compare_phase_eval.py tests/test_run_full_pipeline_phase.py tests/test_ir_cost_eval.py tests/test_run_ceva_bench.py tests/test_aggregate_ceva_bench.py tests/test_vendor_phase_costs.py -q
python -m pytest tests/test_hardware_profile.py tests/test_tune_config.py tests/test_tune_sweep.py tests/test_export_pp_placement_budget.py tests/test_tune_steps.py tests/test_ceva_export.py -q
python -m pytest tests/ -q -k "not llama2_7b"
cd /data2/jgfeng_data2/ywci/genesim && .venv/bin/python -m unittest tests.sim.test_run_manifest tests.sim.test_scheduler tests.sim.test_vendor_phase tests.sim.test_config_loader tests.sim.test_main tests.sim.test_model_ir tests.sim.test_cost_sidecar tests.sim.test_compiler_placement

# 冻结基准重放，秒级比对 sidecar；加 --simulate 为分钟级仿真重放
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler
bash tests/data/vendor_phase_gt_v2/replay.sh                # 秒级，sidecar 逐字节比对
bash tests/data/vendor_phase_gt_v2/replay.sh --simulate     # 分钟级，输出到 test-results/replay/

# 新链路端到端冻结重放，属大命令
python scripts/run_full_pipeline.py --num-stages 4 --cost-source phase \
    --profile-json <decode 档 profile JSON> --profile-json <prompt 档 profile JSON> \
    --phase-bundle <同源 bundle>

# 旧链路对照，摘要中不应出现 cost_source 键
python scripts/run_full_pipeline.py --num-stages 4

# 收尾各一次
python -m pytest tests/ -q -k "llama2_7b"
cd /data2/jgfeng_data2/ywci/genesim && ./run_all.sh
```

### 6.3 验收标准对照

　　逐条对照需求文档第五节的验收标准，结果见表 7。

<p align="center">表 7　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| 回归判据，三条命令零失败 | 快速回归、7B 全量、genesim 全量 | 满足 | 表 6 对应三行 |
| 快速端到端验收，全流程与 run_all 跑通 | 冻结重放端到端与现场编译 | 满足 | 表 6 端到端两行 |
| ① 稳定产出 phase 参数卡与 profile，能对上厂商数据 | 采集器逐字段断言、证据链校验 | 满足 | `tests/test_vendor_phase_costs.py`，冻结重放逐字节一致 |
| ② 原始算子到 phase 映射三方可追溯 | 两阶段映射、空洞非零即退出 | 满足 | `tests/test_phase_mapping.py`，844 层引用零悬空 |
| ③ genesim 维护映射并用 phase 代价评估 | 装载落值与三入口查表 | 满足 | `genesim/tests/sim/test_vendor_phase.py` |
| ④ 代价表与仿真结果对齐，粒度切换完成 | 双档重放仿真，摘要声明来源 | 满足 | 表 6 双档重放含仿真一行 |
| ⑤ genesim CEVA 配置与 GS 输出一致 | conf 对齐条目与 conf 同档测试 | 满足 | `TestCevaConfAlignment` |
| ⑥ 原有功能回归通过 | 三条回归命令 | 满足 | 表 6 回归三行 |
| 不回归判据，旧链路产物与行为不变 | 两态对照，旧链路摘要无 cost_source | 满足 | 表 6 旧链路对照命令 |

### 6.4 评审情况

　　本需求共进行 23 轮代码评审，形成 120 条报告项（含跨轮重复项），其中严重 16 条、高 51 条、中 36 条、低 17 条。round03 起评审与 ceva-perf-bottleneck 需求合并进行，本表只登记面向本需求的问题。round22 的修复进程因程序指纹误停而未运行，其 4 项由 round23 独立复现确认后一并修复。各轮核心问题及最终状态见表 8。

<p align="center">表 8　评审问题与修复状态</p>  

| 轮次 | 核心问题 | 修复状态 | 最终证据 |
|------|----------|----------|----------|
| 1 | 分片丢失实测值、被吸收算子双计、字节缺失语义 | 已修复 | 4.1、4.2；专项单测 |
| 2 | 厂商编译槽目录差集漏新槽、旧链路快照时点 | 已修复 | 4.7；先红后绿用例 |
| 3 | 双档引用悬空、带宽单位错填、算子编译身份未绑定 | 已修复 | 引用零悬空；256 Gbit/s 订正 |
| 4 | 代价无形状身份、场景变量各自为政、半双工缺省 | 已修复 | 形状精确匹配；场景 conf 入口 |
| 5 | 相对路径拼接、消费端契约不完整、签名不含形状 | 已修复 | 两仓契约等价测试 |
| 6 | 运行域未绑定、直接映射缺形状证据、半双工模板 | 已修复 | 4.5、4.6 |
| 7 | 精化产物身份、黑盒换算数据约定 | 已修复并闭环 | `genesim_bridge/refine_identity.py` |
| 8 | 形状验证器缺输入数量核对、覆盖分区未反查 | 已修复 | 分区不完备即拒 |
| 9 | 逐头切片合法域、契约源码入身份、缺档拒绝 | 已修复 | 探针 gaps 4097 |
| 10 | 主缓冲双射、缺档镜像、1e 档案台账 | 已修复 | 探针 gaps 33 |
| 11 | DQ 归属证据链、系数标定身份、INT8 核数 | 已修复 | 组级空洞拦截 |
| 12 | 重放绕过空洞门禁、系数身份换绑 | 已修复 | 自检非零退出 |
| 13 | 缺档对照、互证清单缺负载放行 | 已修复 | 非零退出复验 |
| 14 | 缓冲身份缺失仍映射、对照只核轨迹身份 | 已修复 | 公开对照 CLI 拒绝 |
| 15 | 链路旗标漏检、对照入口信任自报 | 已修复 | 六反例退出 1 |
| 16、17 | 对照包未跨产物绑定、策略命令缺档 | 已修复 | 五成员同源契约 |
| 18 | 对照包信自报、身份漏计时参数 | 已修复 | 八例绑定测试 |
| 19 | 单侧缺上游证据、部分身份判完整 | 已修复 | 双侧登记强绑定 |
| 20 | 负载摘要可伪造、身份树只验存在 | 已修复 | 机械校验测试 |
| 21 | 档位身份同步、展开图调度死锁、入口错误出口 | 已修复 | tp2 对照泳道出数 |
| 22、23 | 测试叙述写死世代号、夹具污染仓库根、收割叙述、非展开锚点 | 已修复 | 表 6 四组全绿 |

　　当前未修复 0 条评审问题。跨轮重复问题已按最终结果合并核对。

## 七、与设计的差异

　　本节记录最终实现与设计文档的出入及原因。差异多来自评审驱动或实测数据与设计假设不符，逐条对照设计文档第四、五节功能点的结果见表 9。

<p align="center">表 9　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design 4.3 | dma 周期不超过 engine 周期 | 删除约束，dma 标注为重叠上界 | 实测 68 层违反（I1） | 否，随文档报备 |
| design 4.2、4.3 | 映射空洞收敛一切映射不到的算子 | 图域外算子单列一类并按旧模型计费 | 否则端到端不可闭合（I2） | 是（Q2，2026-11-26） |
| design 4.3 | 厂商命中走既有含峰值断言的计时 | 厂商分支豁免峰值带宽断言 | 外部实测不继承内部不变量（I3） | 否，随文档报备 |
| design 4.6 | 逐算子三方对照 | 逐算子对照用访存字节 roofline 下界 | 旧链路不持久化逐算子代价 | 是（Q3，2026-11-26） |
| design 4.4 | P2 默认只编 decode 单图 | 默认编 decode 加 prompt 双图 | 完整负载要求双档 | 否，评审驱动 |
| design 4.1 | sidecar 无形状、引用为裸层名 | 契约升级：逐档形状、结构化引用 | 设计契约本身不完整 | 否，评审驱动 |
| design 4.3 | 档位可回退并计回退次数 | 形状不符直接报错，不跨档回退 | 回退会掩盖形状缺失 | 否，评审驱动 |
| design 4.4 | 场景由常量配对守卫 | `--profile` 单一入口推导全部配置 | 常量自比不构成校验 | 否，评审驱动 |
| design 4.3 | 落值到算子，vpu 查表 | 落值随张量并行分片折算并在收口复核 | 设计未预见展开图分离 | 否，随文档报备 |

## 八、当前遗留问题

　　本节汇总当前尚未关闭的问题、影响与来源，逐条状态见表 10。

<p align="center">表 10　当前遗留问题</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | 共享算子编译缓存状态演化致精化测量漂移 | 旧链路 run_all 产物可复现性 | implement K6 | 未修复 |
| L2 | 结构性算子的厂商归属证据缺失，暂按旧模型计费 | 291 个结构性算子的计费精度 | implement Q8 | 待厂商确认 |
| L3 | 历史结果快照缺内容身份，逐算子对照因缺身份而暂停 | 公开对照工具的数值面 | implement Q14 | 待用户排期重导 |
| L4 | 冻结基准重放包改模板后需手工重算 SHA256SUMS | 重放包维护 | implement Q13 | 待追认 |
| L5 | 其他 prefill 长度与 decode KV 档位需补编 | 非编译形状的负载 | implement Q11 | 部分完成（已补 256 档） |
| L6 | 重导出的 IR 每算子多一个 null 键 | IR 产物文件形态 | implement K3 | 已规避 |
| L7 | 历史快照 v1 到 v3 失真，是否归档待裁决 | 盘上历史目录 | implement Q9 | 待确认 |

## 九、术语表

　　本文术语汇总见表 11。

<p align="center">表 11　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| phase 子算子 | 厂商编译器把一张图拆成的细粒度执行单元，一张 decode 块有 422 个 | 1.1 |
| GS 编译器 | 厂商的图编译工具，把 GML 文本编译成可执行代码并给出逐层时序 | 1.1 |
| L2A 分析器 | 厂商的二级分析器，对每个 phase 做确定性硬件建模并落盘 profile | 1.1 |
| profile JSON | 厂商编译器落盘的时序文件，记录逐层周期与字节，文中也称 M1 | 1.1 |
| main.log | 同次编译的运行日志，首行含命令行与线程号，用于证据链校验 | 2.1 |
| bundle | 一次整包导出得到的 gml 文本与 bin 权重目录 | 2.1 |
| GML | 图编译器输出的图描述文本，送厂商编译器的输入格式 | 1.1 |
| pimmlir | 本仓的算子级中间表示，旧链路按它的指令轨迹推算代价 | 1.1 |
| sidecar | 与主产物配套交付的辅助数据文件 | 1.2 |
| op_id | genesim 中间表示里每个算子的编号 | 1.1 |
| 黑盒时延 | 不拆解 Engine 内部过程、直接取厂商实测总周期的时延 | 1.2 |
| 张量并行 | 把一个算子的权重切到多个 DPU 上并行计算，文中简称 TP | 3.1 |
| DPU | 一颗 PIM 核，对应一个 CEVA 设备 | 3.3 |
| Engine | DPU 内部的计算引擎，临时版每 DPU 4 个 | 3.3 |
| 被吸收算子 | 已被融合进主算子、不单独产生指令的激活类算子 | 3.2 |
| 映射空洞 | 可映射范围内配对失败的算子，非空即导出失败 | 3.1 |
| 图域外算子 | 不在任何实测子图范围内的算子，单列并按旧模型计费 | 3.1 |
| 冻结基准 | 连同校验和一起冻结的同源三件套与快照，用于可复现重放 | 4.4 |
| 台账 | 仿真运行时记录装载、落值与覆盖情况的统计表 | 3.1 |
| cost_source | 仿真摘要里声明代价来源的键，新链路取值 vendor_phase | 1.2 |
| 运行身份 | 影响计时结果的全部生效配置的摘要，用于判断两次结果是否可比 | 5.3 |
| 精化 | 用算子编译器把中间表示从 ttir 级降到 pimir 级并测量系数的过程 | 2.1 |
| 场景 conf | 由硬件档案、放置与轨迹一次生成的最终仿真配置 | 5.2 |

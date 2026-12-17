# 技术文档：vendor phase 域内未映射算子的代价计价与对账
> 文档编号：techdoc-vendor-unmapped-ops-cost-20261209  
> 创建日期：2026-12-09  
> 关联文档：request-vendor-unmapped-ops-cost-20261208、design-vendor-unmapped-ops-cost-20261208、implement-vendor-unmapped-ops-cost-20261209、audit-ceva-750mhz-provenance-20261209；评审文档：无  
> 关联项目：flagos-pim-compiler、genesim  
> 代码基线：main@9929067 与 main@298510e，均含未提交改动  
> 核心目标：厂商相位评测里每个算子的代价都有可审计的来源，没有厂商层的算子按规则计价，禁止悄悄回退，并与厂商设备仿真器的周期计数对账  

## 一、概述

### 1.1 背景与问题
　　本需求的核心目标是让厂商相位评测里每个算子的代价都有可审计的来源。现有基础是多数算子已按厂商图层的实测周期计价，但292个在厂商图里找不到对应层的算子会悄悄改用旧的指令级模型，该模型用另一套内存参数，把这些整理类操作算得很贵，单颗芯片每生成一个token多算7.5毫秒。本需求要求在不改变旧模型继续服务其他评测路线的前提下，完成规则计价、装载报错与对账验收，并用厂商设备仿真器的计数证明计价正确。

### 1.2 方案摘要
　　围绕这一目标，总体采用按来源分类计价。导出程序 `scripts/export_phase_costs.py` 负责给每个算子写明计价依据，有厂商层的写实测周期，视图类记零，其余按公式折算；仿真器 genesim 负责装载时把依据落到算子上、执行时按时延规则取值，遇到没有依据的算子直接报错。新增的对账脚本把泳道结果与厂商设备仿真器的周期计数逐项核对，形成端到端验收。

### 1.3 完成情况
　　各项需求的实现位置与验证情况如表1所示。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | 有厂商层的算子补映射 | 已完成 | `genesim_bridge/phase_mapping.py:587` | `test_block_head_dq_group_goes_to_quant` |
| R2 | 无厂商层算子按规则计价 | 已完成 | `genesim_bridge/phase_mapping.py:705` | `test_out_of_block_rmsnorm_gets_formula_entry` |
| R3 | 来源登记与回退门禁 | 已完成 | `../genesim/src/vpu/vpu.py:726` | `test_op_without_evidence_raises_in_vendor_channel` |
| R4 | 带宽与时钟统一出口 | 已完成 | `../genesim/src/vpu/vpu.py:726` | `test_bandwidth_change_scales_bytes_term_only` |
| R5 | 与设备仿真器对账 | 已完成 | `scripts/check_vendor_reconciliation.py:93` | `tests/test_check_vendor_reconciliation.py` 共8例 |
| R6 | 泳道重跑与报告同步 | 已完成 | `scripts/run_phase_bench.sh`、`scripts/check_vendor_reconciliation.py` | 42条泳道全部出数，41条三项核对通过，见第六节 |
| R7 | 非视图算子的显式开关 | 已完成 | `scripts/export_phase_costs.py:277` | `test_cli_formula_requires_allow_flag` |

　　需求共7项，已完成7项，部分完成0项，未完成0项。本次实际验证的相关测试311条，全部通过；genesim 的相位评测测试文件111条，全部通过。当前遗留问题4条，详见第八节。

## 二、总体流程

　　本章说明计价依据从厂商产物到仿真结果、再到对账核对的完整链路，先给总体流程图，再说明各模块如何衔接。

### 2.1 总体流程图
　　本需求的核心目标是让每个算子的代价都有来源。现有相位评测只能给有厂商层的算子计价，缺少对其余算子的计价依据，也没有与外部计数的核对环节。因此总体流程以逐算子写明计价依据为主线。首先，映射程序把内部计算图的算子对到厂商图层，分出四类来源。然后，导出程序把依据写进相位代价表，格式校验拒绝畸形的条目。其次，仿真器装载代价表时把依据落到算子上并检查四类来源是否闭合，执行时按规则取时延。最后，对账脚本把泳道结果与厂商设备仿真器的计数逐项核对。如图1所示，四类来源在同一张代价表里闭合，是整条链路能够成立的关键。

```mermaid
flowchart LR
  A["映射<br/>算子对到厂商层"] --> B["分类计价<br/>四类来源写进代价表"]
  B --> C["格式校验<br/>第3版契约"]
  C --> D["仿真器装载<br/>依据落到算子"]
  D --> E["执行取时延<br/>无依据即报错"]
  E --> F["对账<br/>与设备仿真器计数比对"]
  W["厂商分析器产物<br/>逐层周期"] -.-> B
```

<p align="center">图 1　总体流程</p>  

### 2.2 模块关系
　　各模块的职责、改动类型与依赖关系如表2所示。

<p align="center">表 2　模块关系</p>  

| 模块或文件 | 职责 | 改动类型 | 依赖的模块 |
|------------|------|----------|------------|
| `genesim_bridge/phase_mapping.py` | 算子对厂商层并分类 | 修改 | 厂商分析器产物、模型计算图 |
| `contracts/vendor_phase.py` | 代价表格式与结果包契约 | 修改 | 无 |
| `scripts/export_phase_costs.py` | 生成相位代价表 | 修改 | 上两行的模块 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 装载代价表并落规则 | 修改 | `contracts/vendor_phase.py` 的镜像校验 |
| `../genesim/src/vpu/vpu.py` | 按规则取时延 | 修改 | 算子上的规则字段 |
| `scripts/check_vendor_reconciliation.py` | 三项对账 | 新增 | 泳道结果与相位代价表 |

## 三、核心原理

　　上一章的链路能成立，依赖三个机制，本章说明每个机制为什么能解决问题，以及设计时做过的取舍与适用边界。

### 3.1 关键机制
　　为了让每个算子的代价都有来源，需要同时保证三件事，即厂商有数据的按实测周期、没有数据的按物理量折算、缺依据时必须报错。原实现只能给有厂商层的算子计价，其余算子一律落到旧的指令级模型，而且没有任何登记。总体采用四类来源闭合的方法，分别通过份额平移、规则条目和严格模式三个机制解决。

　　**份额平移**旨在让量化算子拿到厂商周期而不重复计价。采用把已拆分的周期整份转交的做法，首先找到每个块首归一化层之后的量化算子，然后把原本拆给三个投影矩阵乘的份额改为整份记到量化算子名下，最后校验全表周期总和不变。这样通过保持总量不变避免了重复计价。在本项目中，该机制位于 `genesim_bridge/phase_mapping.py:587` 的 `_block_head_quant`。

　　**规则条目**旨在让没有厂商层的算子也有可审计的依据。采用随代价表下发规则的做法，首先把不搬数据的视图类算子记为零代价并附证据，然后为实测块外的算子找同类型同形状的厂商层作参考，按计算周期加净搬运字节折算。这样通过把依据写进产物，避免了执行时无据可查。在本项目中，该机制位于 `genesim_bridge/phase_mapping.py:705` 的 `_formula_rule`。

　　**严格模式**旨在杜绝悄悄回退。采用装载时闭合检查加执行时拒绝的做法，首先把算子分成四类并要求计数之和等于算子总数，然后把规则落到算子字段上并打开严格开关，最后在执行入口对没有厂商周期也没有规则的算子抛出错误。这样通过在两处设卡，避免了缺依据的算子被旧模型兜底。在本项目中，该机制位于 `../genesim/src/vpu/vpu.py:726` 的 `_rule_latency`。

### 3.2 设计取舍
　　设计过程中的主要取舍如表3所示。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 量化算子的周期 | 整份转交给量化算子 | 另加一次周期 | 原份额已拆给投影，再加会重复 |
| 末尾归一化层 | 同型参考折算 | 等厂商补采分析器 | 本机产物只有运行文件 |
| 内存拷贝算子 | 记零并登记证据 | 按20纳秒保守计 | 字节已含在投影层输出里 |
| 回退的处理 | 直接报错 | 保留旧模型兜底 | 回退不可见是本次问题的根因 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：视图类算子的分类以 Llama 2 7B 的计算图为准；不满足时：换模型出现新的结构性算子会因没有依据而报错。  
- 前提：公式条目要显式加开关 `--allow-formula`；不满足时：导出命令把这类算子记为未覆盖并非零退出。  
- 前提：每 token 时间的对账只对单请求且只有一个计算 DPU 的泳道成立；不满足时：脚本打印跳过原因，不做该项判定。  
- 边界：厂商图层按单槽编译，B 大于 1 的合并请求没有厂商周期，不在本方案内。  
- 边界：设备对齐系数不在本次重标，它们是对厂商层周期的修正。  

## 四、关键问题与解决方案

　　第三章的机制在落地时遇到六处阻碍，按性质分三类。第一类是周期归属，量化算子与末尾归一化层属于这一类。第二类是回退不可见，包括装载不登记和执行兜底。第三类是实施与验证中暴露的接线问题，包括分片丢标记、流水泳道被误判和对账对象错位。下面逐项说明。

### 4.1 量化算子的周期归属
　　本问题来源于需求文档 R1 与设计文档 4.2。为了让量化算子按厂商周期计价，需要把厂商图里对应的量化层周期记到它名下。其原因是该组周期原先按 0.331、0.331、0.337 的份额拆给了三个投影矩阵乘，直接再加一次会重复计价。本文采用份额平移，把该组在映射阶段的消费算子换成量化算子本身，它没有直接周期，份额自然取 1，从而在保持全表 decode 周期总和 33,390,656 不变的前提下完成归属。实现位于 `genesim_bridge/phase_mapping.py:587` 的 `_block_head_quant`，由 `tests/test_phase_mapping.py` 的份额与覆盖计数用例，以及相位代价表里 32 个量化条目共 38,048 周期验证。

### 4.2 末尾归一化层没有分析器周期
　　本问题来源于设计文档第八节第 2 条。为了给实测块外的末尾归一化层计价，需要一份可审计的依据。其原因是本机的 lm_head 图产物只有运行文件，没有分析器周期。本文采用同型参考折算，以同类型同形状的厂商归一化层为参考，取其计算周期，净搬运字节取该层的输入、输出与权重字节数，并由导出开关放行。这样依据写在产物里，执行时按带宽与时钟现算，秒数随参数变化而周期不变。实现位于 `genesim_bridge/phase_mapping.py:705` 的 `_formula_rule`，由 `tests/test_phase_mapping.py` 的公式条目用例和 genesim 的 `test_bandwidth_change_scales_bytes_term_only` 验证。

### 4.3 回退不可见
　　本问题来源于需求文档 R3。为了让回退无处藏身，需要在装载和执行两处设卡。其原因是原实现对落到旧模型的算子只在台账里记一个数，执行时照常取旧模型的时延。本文采用四类来源闭合加强制报错，装载时把算子分成厂商周期、视图、公式、被吸收四类并要求计数之和等于算子总数，执行入口对没有依据的算子抛出含"禁止回退"的错误。这样任何未分类的算子都会在装载阶段暴露。实现位于 `../genesim/src/scheduler/gene_sim_scheduler.py:3846` 的 `_vendor_phase_partition` 和 `../genesim/src/vpu/vpu.py:726` 的 `_rule_latency`，由 genesim 的 `test_op_without_evidence_raises_in_vendor_channel` 与主仓的结果包契约用例验证。

### 4.4 张量并行分片丢失规则标记
　　本问题来源于实施文档 I7。为了让张量并行泳道也能按规则计价，需要每个分片都带上原算子的计价依据。其原因是张量并行把被吸收的算子切成多片，新算子在放置副本里重新生成，没有继承规则标记，严格模式下被当成无依据算子。本文采用切分时复制规则字段，为每个新算子写回原算子的规则。这样分片与原算子的计价类别一致。实现位于 `../genesim/src/scheduler/gene_sim_scheduler.py:5869`，由 `test_absorbed_shard_inherits_rule_marker` 验证；修复后张量并行对照泳道与三条 32 核泳道越过了原报错点。

### 4.5 流水泳道的每 token 时间不等于逐算子之和
　　本问题来源于实施文档 I8。为了让对账的每 token 时间一项判定正确，需要先确定哪些泳道的每 token 时间等于逐算子时延之和。其原因是流水线把算子分到多个计算 DPU 后，每 token 还要跨级搬运，逐算子之和只含计算，32 级流水的单请求泳道实测相差 235%。本文采用按有效放置统计计算 DPU 数，0 号 VPU 是主机入口出口，其余多于一个时跳过该项。这样该项只在等式成立的泳道上判定。实现位于 `scripts/check_vendor_reconciliation.py:93` 的 `reconcile`，由 `test_multi_stage_lane_skips_tpot_check` 验证。

### 4.6 对账对象与扫描泳道的定位
　　本问题来源于实施文档 I9 与设计文档 4.8 的加强项。为了让对账的对象确实是仿真消费的那一份代价表，需要在核对前先验明正身。其原因是泳道目录里可能留着上一轮的结果，22 条扫描泳道的目录里又没有 `test-results/ceva-phase-bench/strategy-pp1-b1/best.json` 这类调优结果文件。本文采用摘要预检加两种定位方式，先核对清单登记的代价表摘要与磁盘文件一致，再按有无调优结果文件决定取调优结果目录还是扫描单点记录。这样旧轮次的结果会被明确拒绝，而不是误判为数值不通过。实现位于 `scripts/check_vendor_reconciliation.py:69` 的 `_sim_dir` 与 `reconcile` 的开头，由 `test_sidecar_digest_mismatch_fails` 与 `test_sweep_lane_reconciles_via_sweep_jsonl` 验证。

## 五、改动说明

　　本章列出改动规模、涉及的文件与核心函数，以及对外格式和接口的变化。

### 5.1 改动总览
　　本次共新增2个文件，即对账脚本与其用例；修改主仓10个代码与测试文件和冻结重放包的快照等产物，修改 genesim 4个文件，没有删除文件。主仓10个文件增加916行、删除195行，genesim 4个文件增加508行、删除184行。统计范围是工作区相对提交 `9929067` 与 `298510e` 的未提交改动，其中 `scripts/run_phase_bench.sh` 与两个泳道测试文件混有其他会话的改动。核心改动集中在映射、契约与仿真器的装载和执行三处。

### 5.2 文件改动清单
　　本次全部改动文件及其对应需求如表4所示。

<p align="center">表 4　文件改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `genesim_bridge/phase_mapping.py` | 修改 | 视图与公式条目，量化份额平移 | R1、R2、R7 |
| `contracts/vendor_phase.py` | 修改 | 第3版格式，来源闭合核对 | R2、R3 |
| `scripts/export_phase_costs.py` | 修改 | 公式条目合并与导出开关 | R2、R7 |
| `scripts/run_full_pipeline.py` | 修改 | 导出命令加开关 | R7 |
| `scripts/run_phase_bench.sh` | 修改 | 导出命令加开关 | R7 |
| `scripts/check_vendor_reconciliation.py` | 新增 | 三项对账 | R5 |
| `../genesim/src/ir/model_ir.py` | 修改 | 算子增规则字段与档位表参数 | R2、R3 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 四类分区，落规则，分片继承 | R3 |
| `../genesim/src/vpu/vpu.py` | 修改 | 严格模式与规则时延 | R2、R3、R4 |
| `tests/test_phase_mapping.py` | 修改 | 改8例增6例 | R1、R2 |
| `tests/test_vendor_phase_costs.py` | 修改 | 契约增9例，命令行增1例 | R2、R7 |
| `tests/test_compare_phase_eval.py` | 修改 | 来源缺失与不闭合的拒绝用例 | R3 |
| `tests/test_run_full_pipeline_phase.py` | 修改 | 来源契约与开关透传用例 | R3、R7 |
| `tests/test_run_phase_bench.py` | 修改 | 断言导出命令带开关 | R7 |
| `tests/test_check_vendor_reconciliation.py` | 新增 | 对账用例8例 | R5 |
| `tests/data/vendor_phase_gt_v2/` | 修改 | 快照重导，校验和与模板刷新 | R7 |
| `../genesim/tests/sim/test_vendor_phase.py` | 修改 | 规则计费用例组与等价语料 | R2、R3 |

### 5.3 核心函数清单
　　理解本次改动所需的核心函数如表5所示。

<p align="center">表 5　核心函数清单</p>  

| 函数 | 位置 | 改动类型 | 作用 | 调用方 |
|------|------|----------|------|--------|
| `map_operators()` | `genesim_bridge/phase_mapping.py:296` | 修改 | 逐算子分类并产出条目 | `build_sidecar()` |
| `_block_head_quant()` | `genesim_bridge/phase_mapping.py:587` | 新增 | 找块首量化算子 | `map_operators()` |
| `_formula_rule()` | `genesim_bridge/phase_mapping.py:705` | 新增 | 按同型参考生成公式条目 | `map_operators()` |
| `_check_price()` | `contracts/vendor_phase.py:151` | 新增 | 校验规则条目的形状 | `validate_sidecar_schema()` |
| `_vendor_phase_partition()` | `../genesim/src/scheduler/gene_sim_scheduler.py:3846` | 修改 | 把算子分成四类 | `_load_vendor_phase()` |
| `_check_price_mirror()` | `../genesim/src/scheduler/gene_sim_scheduler.py:3968` | 新增 | 仿真器里的条目镜像校验 | `_vendor_phase_partition()` |
| `_rule_latency()` | `../genesim/src/vpu/vpu.py:726` | 新增 | 按规则取时延或报错 | `execute()`、`estimate()` |
| `reconcile()` | `scripts/check_vendor_reconciliation.py:93` | 新增 | 对一条泳道做三项核对 | `main()` |

### 5.4 数据结构与接口变更
　　为了让没有厂商层的算子带上计价依据，需要在代价表的算子条目里统一表达依据。已有的条目只有厂商档位与层引用两类信息，视图类和公式类算子两者都没有，导致仿真器只能把它们让给旧模型。因此给条目增加 `price` 字段，并把映射方式从三种扩成五种。

　　**算子条目的规则字段**（`contracts/vendor_phase.py:69`）

```python
class OperatorPhaseCost:
    join: str                       # name_id、signature、absorbed、view、formula 之一
    stages: Dict[str, Dict[str, float]] = field(default_factory=dict)
    price: Optional[Dict[str, Any]] = None   # 视图类与公式类的计价依据
```

　　下面是一段规则的内容示例，视图类只有来源、净字节与证据，公式类另带各档的计算周期、净字节与参考层名。

```python
{"source": "view", "net_bytes": 0, "evidence": "模型入口，不搬运数据"}
{"source": "formula", "basis": "…", "stages": {
    "decode": {"net_bytes": 20480, "compute_cycles": 1112, "reference": [...]}}}
```

　　`price` 缺省为 `None`，等于改动前的行为，原有调用方无需改动；格式版本号升到 `vendor-phase-v3`，旧版本号的产物会被拒绝。

　　为了让仿真器在执行时直接取到规则，需要把条目里的依据落到算子对象上。已有的算子对象只带厂商档位表，没有规则字段。因此增加 `cost_rule` 字段，并给档位选择函数加一个可选的档位表参数。

　　**算子对象的规则字段**（`../genesim/src/ir/model_ir.py:148`）

```python
cost_rule: Optional[Dict[str, Any]] = None
# {"source": "view"} 代价为零；{"source": "formula", "stages": {...}} 现算；
# {"source": "absorbed"} 只作标记；None 表示没有规则。
```

　　该字段缺省为 `None`，等于改动前的行为。导出命令新增开关 `--allow-formula`，不加开关时公式类算子记为未覆盖并非零退出，加了才写出条目。

## 六、验证

　　本章给出验证环境、各层验证的命令与结果，并逐条对照验收标准。

### 6.1 验证环境
代码基线：main@9929067 与 genesim main@298510e，含未提交改动；运行环境：Linux，Python 3.10.20，torch 2.9.1。  

### 6.2 验证命令与结果
　　为了验证每个算子的代价都有来源且数值正确，本文采用分层验证。首先通过既有回归确认旧模型服务的评测路线未受影响；然后围绕新增的规则计价与门禁核对针对性测试；其次通过冻结重放包的自检核对产物格式；最后通过单颗 SMPU 泳道与对账脚本确认端到端数值。这种组合既能定位局部问题，又能避免仅凭单元测试推断系统可运行。各验证项的命令与证据状态如表6所示。

<p align="center">表 6　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 本需求相关测试 | `pytest` 主仓6个测试文件 | 通过311条，失败0条 | 通过 | 本次实际验证；覆盖映射、契约、导出、对账 |
| tune 配置测试 | `pytest` 主仓3个 tune 测试文件 | 通过204条，失败0条 | 通过 | 本次实际验证；组大小配置与缓存键 |
| genesim 相位测试 | `pytest tests/sim/test_vendor_phase.py` | 通过111条，失败0条 | 通过 | 本次实际验证；规则计价、门禁、分片继承 |
| 全量回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 通过2807条，跳过9条 | 通过 | 本次实际验证，16路与32路各一遍；基线为2773条通过，多出的用例来自本需求与同期实施的其他需求 |
| 7B 全量 | `python -m pytest tests/ -q -k "llama2_7b" -n 6` | 通过48条，失败0条 | 通过 | 本次实际验证；耗时3079.78秒 |
| 旧模型全流程 | `python scripts/run_full_pipeline.py --num-stages 4` | 返回码0，仿真1626.96秒 | 通过 | 本次实际验证；输出吞吐4.969 tok/s |
| 旧模型全流程的仿真 | `../genesim/run_all.sh` | 返回码0，仿真1654.58秒 | 通过 | 本次实际验证；吞吐4.886 tok/s |
| 旧链逐位不变的对照 | 对照树与本需求代码各跑一次同样的仿真 | 汇总622个字段、容量2194个字段全部相同 | 通过 | 本次实际验证；两条全流程各比一次，做法见表8 |
| 冻结包自检 | `bash tests/data/vendor_phase_gt_v2/replay.sh` | 自检通过 | 通过 | 本次实际验证；仿真重放因放置文件版本过低不可用 |
| 单颗 SMPU 泳道 | `python scripts/check_vendor_reconciliation.py --lane <泳道目录>` | 三项核对通过 | 通过 | 本次实际验证；每 token 时间8.318毫秒，偏差2.45% |
| 编译点带宽泳道 | 同上，带宽参数取121.5 GB/s | 三项核对通过 | 通过 | 本次实际验证；每 token 时间25.846毫秒，偏差0.78% |
| 42条泳道对账 | 逐条执行对账脚本 | 41条三项核对通过，1条按容量预期被拒 | 通过 | 本次实际验证；22条扫描泳道在代码定稿后重跑，返回码均为0 |

复现命令：  
```bash
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -m pytest tests/test_phase_mapping.py tests/test_vendor_phase_costs.py \
    tests/test_compare_phase_eval.py tests/test_run_phase_bench.py \
    tests/test_run_full_pipeline_phase.py tests/test_check_vendor_reconciliation.py \
    -q -n 0 --noconftest -p no:cacheprovider
python -m pytest tests/ -q -k "not llama2_7b" -p no:cacheprovider
python -m pytest tests/ -q -k "llama2_7b" -n 6 -p no:cacheprovider
bash tests/data/vendor_phase_gt_v2/replay.sh
scripts/run_phase_bench.sh strategypp1b1
python scripts/check_vendor_reconciliation.py \
    --lane test-results/ceva-phase-bench/strategy-pp1-b1
python scripts/run_full_pipeline.py --num-stages 4
```

### 6.3 验收标准对照
　　逐条对照需求文档验收标准的结果如表7所示。

<p align="center">表 7　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| 快速回归不低于2730通过且无失败 | 全量回归 | 满足 | 表6全量回归一行，2807条通过 |
| 7B 全量48通过 | 7B 全量 | 满足 | 表6的7B全量一行 |
| genesim 测试全部通过 | 相位测试文件 | 满足 | 111条通过，其余套件与基线相同 |
| 量化条目带厂商周期 | 代价表条目 | 满足 | 32个条目共38,048周期，总和不变 |
| 视图与公式类合计减少32 | 代价表覆盖计数 | 满足 | 视图类259个加公式类1个，原为292 |
| 800 GB/s 下每 token 时间8.1毫秒上下5% | 单颗 SMPU 泳道加对账 | 满足 | 8.318毫秒，偏差2.45% |
| 首 token 时延0.1秒以内 | 单颗 SMPU 泳道 | 满足 | 0.0895秒 |
| 编译点带宽下每 token 25.6毫秒上下5% | 临时特征文件泳道加对账 | 满足 | 25.846毫秒，偏差0.78% |
| 旧模型全流程逐位不变 | 两条全流程加对照树仿真 | 满足 | 汇总与容量字段全部相同，见表6 |
| 42条泳道全部成功且对账 | 泳道重跑加对账脚本 | 满足 | 41条通过，1条按容量预期被拒 |

### 6.4 评审情况
　　本需求未进行代码评审。

## 七、与设计的差异
　　本节记录最终实现与设计文档的出入及原因。逐条对照设计文档第四节功能点的结果如表8所示。

<p align="center">表 8　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 4.2 量化份额 | 循环体开头加独立分支 | 把消费算子换成量化算子 | 复用既有份额代码，行为等价 | 否 |
| 4.6 严格报错 | 写在执行入口内联 | 写在规则时延函数里 | 三个执行入口共用 | 否 |
| 4.3 视图证据 | 文本带具体字节数 | 只写搬运计入哪一层 | 字节数随模型变化会过期 | 否 |
| 4.8 对账项 | 三项核对 | 另加代价表摘要预检 | 保证对账的是仿真消费的那份 | 否 |
| 4.8 跳过条件 | 分片数不为0或请求数不为1 | 另加计算 DPU 多于一个 | 流水泳道的每 token 时间含跨级搬运 | 否 |
| 4.8 结果目录 | 取调优结果文件 | 扫描泳道取单点记录 | 22条扫描泳道没有调优结果文件 | 否 |
| 5.1 冻结包 | 只改快照与校验和 | 另改配置模板与一条用例 | 750 MHz 基线改了装载校验 | 否 |
| 验证方法 | 重跑两条全流程确认能跑通 | 另建对照树实跑比对：只退掉本需求的改动，输入与真实运行相同 | 源码变了但旧链不应经过新代码，只看能否跑通不足以证明数值不变 | 否（加强验证） |
| 验证方法 | 对照树按文件退回 | 按改动块筛：另一个会话的改动块保留 | 整文件退回会把别人的改动一并退掉，差异被错误归因 | 否（修正验证方法） |
| 测试隔离 | 无 | `tests/test_refine_identity.py` 加一个自动生效的夹具，每个用例前后清一次工具链身份缓存 | 既有用例改过环境变量后把缓存留在被改过的取值上，并行调度时偶发失败 | 否（修复既有缺陷） |

## 八、当前遗留问题
　　本节汇总尚未解决的事项，来源包括实施文档的已知问题与待确认事项，以及本次验证中未执行的项。各问题的影响与状态如表9所示。

<p align="center">表 9　当前遗留问题</p>  

| 问题 | 影响 | 来源 | 状态 |
|------|------|------|------|
| 冻结重放包的仿真重放不可用 | 放置文件版本低于消费契约 | 实施文档 K1 | 未关闭，既有问题 |
| 权重出口矩阵乘不在算子代价里 | 单 token 时间不含该层 | 实施文档 K2 | 未关闭，不在本需求范围 |
| 内存拷贝算子取零未经用户确认 | 两种取法相差不到0.6微秒 | 实施文档 5.2 | 待用户追认 |
| 两仓改动未提交 | 代码只在工作区 | 实施文档 Q3 | 等用户下令 |

## 术语表

　　全文需要解释的术语如表10所示。

<p align="center">表 10　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| 厂商相位评测 | 用厂商工具链给出的逐层周期给算子定价的评测路线 | 1.1 |
| 相位代价表 | 逐算子记录厂商周期或计价依据的 JSON 文件 | 1.2 |
| 旧模型 | 仿真器自带的指令级代价模型，按周期单价表估算 | 1.1 |
| 设备对齐系数 | 把逐层周期之和折到设备仿真器计数的比例 | 3.3 |
| 视图类算子 | 只改变张量形状或位置、不搬数据的算子 | 1.2 |
| 被吸收算子 | 已折进相邻主算子、没有独立厂商层的算子 | 3.1 |
| 份额平移 | 把已拆分的周期整份转给另一个算子的做法 | 3.1 |
| 台账 | 仿真清单里记录代价来源与覆盖情况的段落 | 4.3 |
| 泳道 | 一条独立配置的评测运行 | 3.3 |
| DPU | 仿真器里的计算单元，本文与 SMPU 同义 | 3.3 |
| VPU | 仿真器里的执行资源，0 号是主机入口出口 | 4.5 |
| TPOT | 每生成一个 token 所用的平均时间 | 6.2 |

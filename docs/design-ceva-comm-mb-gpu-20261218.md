# 技术设计文档：CEVA 通信代价纠正与单颗 SMPU 真多 batch 评测
> 文档编号：design-ceva-comm-mb-gpu-20261218  
> 创建日期：2026-12-18  
> 关联需求文档：request-ceva-comm-mb-gpu-20261218，即 docs/request-ceva-comm-mb-gpu-20261218.md  
> 关联项目：flagos-pim-compiler 图编译器、genesim 模拟器、CEVA 评测技能  

**速览**

　　我们用软件模拟 CEVA 芯片跑大模型的速度，上一版把芯片之间搬数据的费用算错了，得出的结论偏了很多，这次先把它改对，再把实验重做一遍。改法有四处：所有芯片间的数据都按规定路线经 CPU 中转，并且排在芯片的同一个出入口上；一张每次都重传的小表改成只加载一次；多颗芯片分工时的汇总通信按“各发一份、各收一份”计费，并去掉重复的记录；再给“一颗芯片同时处理多条请求”补上四档评测。改动先用小例子逐项核对账目，核对通过才重跑全部实验，最后更新两份报告和两套操作说明。

## 一、设计概述

### 1.1 需求背景回顾

　　本设计落实需求文档的九个功能点，优先级全部是 P0。原始需求是两件事。其一，12-16 版瓶颈报告里“通信免费时全 token 吞吐从 157.5 升到 16288.9 tok/s，即 103.4 倍”不成立：层间 hidden 即一层算完交给下一层的中间结果被重复计费，RoPE 的 cos 与 sin 小表每次 forward 整张重传，同一台设备内的传输按一条实际不存在的直连链路计算。要求先跑通信单测和小图验证，再重跑基线、通信免费以及所有使用这套通信模型的泳道，泳道是一条固定配置的评测任务。其二，甲方要求在单颗 SMPU 120.23 tok/s 的同一测试环境下加入真多 batch 评测并给出最优组大小。SMPU 是 CEVA 的一颗执行单元，与编译器和模拟器里说的 DPU 是同一个东西；真多 batch 指多条等长请求合成一组、同一步一起解码；组大小即一组里合并的请求数，记为 G。Host 与 SMPU 之间链路的计算方法沿用以前的瓶颈分析报告，不改。

### 1.2 设计目标

　　让模拟器的通信账目做到三点：每份张量只计一次搬运并且按甲方给出的拓扑走，每个通信参数在档案里有据可查，每台设备端口的字节数与忙碌时间能被人手推核对。在此之上产出重跑后的两份报告和单颗 SMPU 厂商链的真多 batch 数据，并把做法沉淀到两个技能。

### 1.3 设计范围

- 包含范围：两个仓库里与通信计费、跨 DPU 通信边导出、合批选档有关的代码、档案与测试，全部多 DPU 泳道的重跑，两份 docx 报告和两个技能。  
- 不包含范围：切分策略与算子级优化，CEVA 设备仿真，组大小 32 的档位，Llama 2 7B 以外的模型，`runtime/` 与 `backend/` 的数值路径，任何提交或推送。两个仓库现有的未提交改动保持原样。  

## 二、现状基线

　　为解决“同一份张量被计多次搬运、每台设备的端口负载无法手推”这个问题，已有代码已经支持四件事：中转模式的时延计算、按逻辑链路记账的通信台账、集合边的导出与补边、按精确形状选厂商档位。尚不支持四件事：中转模式下设备内传输与端口争用、按设备端口汇总的台账、多源与分片聚合的正确计费、G 行解码的厂商档位。核心代码如下所示。

　　第一处是选路与资源键。`../genesim/src/scheduler/gene_sim_scheduler.py:11159` 的 `link_resource_keys()` 负责给一笔传输返回逻辑键与资源键，逻辑键用于按路由记账，资源键用于排队。它的后半段如下。时延本身由 `../genesim/src/node/node.py` 的 `transfer()` 按查表链路算出，本设计不改。

```python
            link = _comm_link_for_route(src_vpu, dst_vpu, route_kind)
            if (route_kind == "pim_inter"
                    and getattr(self.topology, "inter_cluster_mode", "direct") != "direct"):
                is_full_duplex = False
            else:
                is_full_duplex = bool(getattr(link, "is_full_duplex", True))
            logical_key = (*base_key, direction) if is_full_duplex else base_key
            if base_key[0] != "PIM_EXTERNAL_PAIR":
                return logical_key, (logical_key,)
            src_external_key = ("PIM_EXTERNAL", src_vpu.node_id, src_vpu.pim_device_id)
            dst_external_key = ("PIM_EXTERNAL", dst_vpu.node_id, dst_vpu.pim_device_id)
            if is_full_duplex:
                src_external_key = (*src_external_key, "tx")
                dst_external_key = (*dst_external_key, "rx")
            return logical_key, (src_external_key, dst_external_key)
```

　　这段代码有三个事实决定了后面的设计。其一，中转模式下设备内传输只是去掉了键里的方向，逻辑键与资源键仍是 `PIM_INTER` 加设备号，与设备端口 `PIM_EXTERNAL` 加设备号不是同一个资源。按单请求泳道保存的生效配置构造调度器并实际调用这个函数，结果与读码一致。其二，CPU 编排算子与 SMPU 之间的路由在 11131 行的 `_comm_link_for_route()` 里取不到直连链路，`getattr` 取缺省值 True，键变成带 `tx` 或 `rx` 的另一个资源；CPU 编排算子是模拟器放在 CPU 上、负责收发模型输入与输出的虚拟算子。其三，派发时对每个资源键登记整段时延（12803 至 12804 行），通信台账即模拟器落盘的 `communication_metrics.json`，它的 `busy_time_s` 取逻辑键的区间并集（13890 至 13913 行），按端口没有记账。台账条目键的含义如表 1 所示。两仓没有任何代码读取这些键名，只读 `total_bytes` 等顶层字段，`../genesim/src/autotune_dataset.py:538` 用白名单复制字段。

表 1 现有台账条目键的含义
| 键 | 含义 |
|---|---|
| `PIM_EXTERNAL:node:dev` | 设备端口资源，主机与 SMPU 之间、跨设备交接两端的传输共用 |
| `PIM_EXTERNAL:node:dev:tx` 与 `:rx` | CPU 编排算子与 SMPU 之间的上传与下载，各自独立排队 |
| `PIM_EXTERNAL_PAIR:a:b` | 两台设备之间的一条路由，字节记在这里 |
| `PIM_INTER:node:dev` | 设备内 SMPU 之间的传输，直连或中转都记在这里 |

　　第二处是集合边，集合边是导出时记下的跨 DPU 分发或汇总记录。本仓 `genesim_bridge/placement_export.py:827` 起的循环把图上每条重分布边写成一条集合边记录交给模拟器，重分布边即图上一份张量从一种切分布局换成另一种布局的记录；`../genesim/src/scheduler/gene_sim_scheduler.py:9051` 的 `_attach_collective_edges()` 读这些记录并给 IR 补依赖边。补边分两条路。带源与目的列表的完整副本搬运走有向边，但 9117 行只取源列表的第一个 DPU，两端算子由 9194 行的 `_pinned_op_on_dpu()` 取该 DPU 上拓扑序最靠前的一枚。其余的边走旧路径，核心如下。

```python
            for dpu_id in dpu_ids:
                src = self._pinned_op_on_dpu(placed_ir, dpu_id, pinned)
                if src is None or src.vpu_id == gpu_vpus[0].vpu_id:
                    continue
                relay = Operator(op_id=-1, op_type=RELAY_OP_TYPE,
                                 input_shapes=[(1, nbytes)], output_shapes=[(1, nbytes)],
                                 flops=0.0, data_bytes=0.0, device_hint="gpu")
                (relay_id,) = placed_ir.add_operators([relay])
                ...
                placed_ir.dependencies.append(Dependency(
                    src_op_id=src.op_id, dst_op_id=relay_id, always_bytes_coeffs=dict(byte_coeffs)))
```

　　旧路径给每个参与 DPU 各建一个落在 CPU 上的中转算子并上传一份完整字节，没有下载边，中转算子是模拟器为了计费而插入的虚拟算子。受影响最大的是张量并行泳道，张量并行指把一层的权重矩阵切到多颗 SMPU 上一起算，有三个实测事实。其一，不做张量并行的算子全部钉在该层流水段的第一台 DPU 上，流水段即流水线里连续若干层所在的那组 DPU，见 `placement_export.py:450` 的 `_pin_unsharded_ops()`，GEMM 按分片铺在各台 DPU 上。其二，模拟器展开张量并行时（`_expand_multi_shard_operators()`，5713 行）已经把 q、k、v 分片按注意力头用 IR 依赖边接到消费算子，IR 是模拟器使用的算子级中间表示，于是同一份分片数据有两套搬运记录，即 IR 展开的入边与旧路径的集合边。其三，tp16_pp2 泳道即 16 颗 SMPU 做张量并行、32 层分两段流水，它 12-16 版的台账里旧路径上传记了 486.9 GB，IR 层面的跨设备与设备内流量另有 180.8 GB，总时延 3329.96 秒里通信占 99.2%。

　　还有一个结构事实：模拟器用的 IR 由 genesim 自己的解析器从 HF 模型生成，HF 即 Hugging Face 的模型格式，入口是 `tune/inputs.py:124` 的 `_generate_model_ir()`，与图编译器的 FX 图之间没有节点对算子的对应关系，FX 图是 PyTorch 的图格式、图编译器内部用它表示模型，导出器只按层给 IR 算子分 DPU，IR 的 `Operator` 也没有记录图节点名的字段。所以“把边挂在真实的生产者与消费者算子上”不能靠名字对应，只能靠 IR 自己的依赖图，见 4.4。

　　第三处是 RoPE 表。导出器在 `placement_export.py:94` 的 `_rope_table_names()` 里按结构识别 cos 与 sin 的整条生产链，`placement_export.py:113` 的 `_export_seq_len()` 让这些边按序列长度缩放字节，但照样导出。模拟器 IR 里 ROPE 算子只有源输入、没有 cos 与 sin 张量；厂商参考 GML 把 cos 与 sin 当作解码层的输入，没有在设备上现算的算子。pp32 产物里 62 条 RoPE 集合边是这些表在仿真里唯一的存在形式，占修复后单请求通信服务时间的 79.5%。

　　第四处是合批选档。模拟器 `gene_sim_scheduler.py:712` 的 `_check_vendor_stage_shape()` 是厂商档位的运行时形状门，形状门即每次前向的形状必须落在某一档编译形状适用域内的检查，厂商档位是代价表里按查询行数与 KV 槽数区分的一档编译形状，代价表是厂商链使用的逐算子周期数表，`../genesim/src/ir/model_ir.py:159` 的 `select_vendor_stage()` 按运行时行数精确选档。合批解码时两者的检查对象不一致。

```python
        # 形状门按每槽核对，合并执行的槽数放大在它之后。
        self._check_vendor_stage_shape(tq, tp)
        tq, tp, lkv = closed_batch_binding(
            tq, tp, slots if (merged_decode or merged_prefill) else 1)
```

　　形状门按单槽核对，解码档要求行数等于 1；随后 `closed_batch_binding()` 把行数放大成组大小 G，`select_vendor_stage()` 再拿 G 去找档，找不到就抛错。所以组大小不小于 2 的泳道挂不上厂商代价表，本仓的 `validate_workload_bounds()`（`tune/config.py:462`）并不拒绝。代价表 `../genesim/models/llama2_7b_vendor_phase_in256_pp1.json` 的结构如表 2 所示。

表 2 厂商代价表的结构
| 位置 | 内容 |
|---|---|
| `schema_version` | 固定为 `vendor-phase-v3` |
| `operators` | 6852 条，按 op_id 记每个算子在 `decode` 与 `prefill` 两档的周期数 |
| `vendor_phases` | 844 条，键为 `decode/` 或 `prefill/` 加相位名 |
| `provenance.staged_profiles` | 每档一条，含编译形状 `shape` 与编译点的 `hardware_context` |
| `provenance.opcompiler.pimir_sha256_by_op` | 逐算子的编译产物摘要，装载时与放置产物逐项比对，见 `gene_sim_scheduler.py:3781` |

　　代价表里每层 214 个算子，第 1 到 30 层按层内序号与第 0 层逐算子周期相等，只有第 31 层末尾两个算子不同；`staged_profiles` 登记的解码图是第 0 层的那一张，即现有做法本来就是分析一层、按 32 份计。预填充档的对照也已经有数据：`llama2_7b_vendor_phase_in512_pp1.json` 对 `in256` 的预填充引擎周期合计比是 1.821，逐算子最小 1.134、中位 2.324、最大 6.028；`in2048_kv2112` 对 `in256` 是 10.68 倍，因为长序列的注意力更贵，不能往更大的行数外推。

　　测试与重跑设施方面有四个事实。模拟器 `../genesim/tests/sim/test_collective_edges.py:57` 起有小图夹具，但 38 个用例都不读台账，台账由 `scheduler.run()` 的返回值带出、`src/main.py:460` 才落盘。本仓 `tests/test_placement_export.py:700` 有两层图夹具，`:1828` 的 `_one_core_ceva_profile()` 示范了怎样从 64 核档案改出小档案，但两仓之间没有把“导出小图放置”与“跑模拟器”接起来的测试。`tests/test_placement_export.py:1780` 把 genesim 的 `src` 插到搜索路径最前面且不还原，串行执行时后面三个用例因此失败。泳道的缓存键 `tune/steps.py:232` 包含两仓源码与档案的摘要，所以改动之后旧结果不会被复用。

## 三、总体设计

### 3.1 总体设计概述

　　现有实现把“走哪条路”“在哪个资源上排队”“账记在哪里”三件事缠在一起：路由决定时延，同一个函数又顺带决定资源键，台账只按路由记。时延公式本身是对的，问题出在中转模式下有三类传输没有落到设备端口上，以及集合边与 IR 展开各记了一套搬运。因此技术路线是不动时延公式，把三件事拆开分别修正，核心有三条。

- 第一条，把路由与资源分开。资源键只回答“这笔传输占用哪台设备的端口”，所有经主机中转的传输一律占用本设备的端口资源；端口另记一份台账，按资源键累加上传字节数、下载字节数与忙碌时间。  
- 第二条，让导出产物带上能在 IR 里定位的信息，即生产算子的 IR 编号、每个源上传的字节、每个目的下载的字节；模拟器用 IR 自己的依赖图找真实端点，目的端取该 DPU 上第一枚依赖该张量的算子。  
- 第三条，合批档位不改代价表格式。每个组大小派生一份代价表，解码档来自 G 行解码图的真实编译与分析，预填充档按组大小线性合成，选档仍然走精确匹配。G 行解码图把组大小 G 放到 GML 帧轴首维，头数保持 nh，算子种类与单行解码图相同。  

　　关键子问题与对应方法如表 3。

表 3 关键子问题与对应方法
| 子问题 | 方法 |
|---|---|
| 设备内中转不与端口争用 | `link_resource_keys()` 对中转模式下的设备内路由直接返回本设备端口键 |
| CPU 编排算子与 SMPU 之间的传输占带方向的资源 | 取不到直连链路时，双工属性跟随主机与 SMPU 之间那条链路 |
| 每台设备端口的负载读不出 | 传输记录带上端口腿，另用一组累加器记账，台账新增 `ports` |
| RoPE 表每次 forward 重传 | 导出器不导出源节点属于 RoPE 表的集合边 |
| 多源边只认第一个源、分片聚合重复计费 | 放置导出产物升到版本 8，补边按分片聚合与副本搬运两类重写 |
| 集合边端点取每台 DPU 的第一个算子 | 导出器写出生产算子的 IR 编号，模拟器沿 IR 依赖图找端点 |
| G 行解码档不存在 | 导出并编译 G 行解码图，派生每档一份代价表，形状门改查合批后的行数 |
| 错误的模型再消耗一天重跑 | 新增小图对账脚本，作为重跑发射前的门禁 |

　　写模块详细设计之前比较了四种候选形态，结论如表 4。

表 4 候选形态比较
| 决策 | 候选 | 结论 |
|---|---|---|
| 端口资源怎么建模 | 甲，只有经主机中转的设备内路由并入本设备端口键，其余路由的逻辑键不动，端口另记一份台账；乙，所有路由的逻辑键都换成端口键；丙，把一次中转拆成上传、下载两个先后事件 | 选甲。乙把设备出入口与跨设备路由也并进端口键，会丢掉这些路由各自的条目，争用顺序也从按键名序变成合队之后的顺序；丙更准，但要改调度器核心的派发事件 |
| 分片聚合在哪里汇总 | 甲，复用现有中转算子作汇总落点；乙，不设汇总点，每个源直接向每个目的连边 | 选甲。乙的边数是源数乘目的数，而且表达不了每个源只上传一份 |
| RoPE 表怎么处理 | 甲，导出器不导出；乙，改切分传播，把 cos 与 sin 标成常驻张量并复制到全部消费 DPU | 选甲。乙改的 `graph/spec_prop.py` 同时决定 `runtime/` 的执行计划与内存三区偏移，超出本需求不改 `runtime/` 的边界；甲与模拟器 IR 自洽 |
| G 行档位怎么放进代价表 | 甲，每个组大小派生一份代价表，档位键仍是 `decode` 与 `prefill`；乙，一张表里增加按组大小区分的档位键 | 选甲。乙要改模拟器的档位名白名单、逐算子 `stages` 的结构与装载校验 |

　　改动在数据流中的位置如图 1 所示，方括号里标出新增、修改或原有，图里的放置导出产物是图编译器交给模拟器、记录算子放置与通信边的 JSON。

```
本仓硬件档案与模拟器 conf [修改]
   │ inter_cluster_communication = host_relay
   ▼
本仓导出器 placement_export.py [修改] ──放置导出产物版本 8 [新增字段]──▶ 模拟器装载校验 [修改]
   │                                                                        │
   │                                                              补集合边 [修改]
   ▼                                                                        │
模拟器拓扑与 transfer() [原有] ──▶ 选路与资源键 link_resource_keys() [修改] ──▶ 端口台账 ports [新增]
                                                                            │
小图对账脚本 [新增] ──门禁──▶ 泳道重跑 [原有脚本，任务表修改] ──▶ 两份报告与两个技能 [修改]
```

图 1 改动在数据流中的位置

### 3.2 与现有逻辑的衔接

　　本设计接入两条既有流程。第一条是编译到仿真，入口与阶段如下。

- 导出阶段：`tune/steps.py:1085` 的 `_real_compile()` 调 `genesim_bridge/placement_export.py:1077` 的 `export_placement_for_strategy()`，它负责把切分方案落成放置导出产物，集合边在同一个函数的 827 行附近写出。本设计改这里的集合边记录与版本号。  
- 配置生效：`contracts/hardware_profile.py:281` 的 `genesim_overrides()` 负责把档案的取值输出成模拟器的覆盖配置，链路、拓扑开关与中转开销都从这里进入生效配置。档案 JSON 与模拟器 conf 的 yaml 必须同改，因为 `../genesim/src/config_loader.py:87` 的 `profile_conf_projection_errors()` 逐项比对两者。  
- 仿真阶段：`tune/steps.py:877` 的 `run_simulation()` 起子进程运行模拟器 `src/main.py`，调度器在装载时调用 `_attach_collective_edges()`，在派发每笔传输时调用 `link_resource_keys()`，结束时在 15151 行组装台账。本设计在这三处接入。  

　　第二条是厂商档位的出档，入口是 `scripts/run_phase_bench.sh:44` 的 `run_strategy()`。它分两遍：第一遍 tune 只为拿到并缓存放置，tune 即运行评测流水线 `scripts/tune_pipeline.py`，随后 117 行调 `scripts/export_phase_costs.py` 导出该策略的代价表，第二遍 tune 才做仿真。G 行档位沿用这个两遍结构，把中间那一步换成派生脚本。

　　小图对账把两条流程的首尾接起来，调用方式如下。

```python
from scripts.check_comm_small_graph import run_small_graph

# 三种小图各跑一遍导出与仿真，逐项核对台账；任何一项不符直接抛错。
report = run_small_graph(profile="contracts/profiles/ceva_64core_4e.json")
assert report["ok"], report["mismatches"]
```

### 3.3 模块划分与职责边界

　　本设计涉及两个仓库的七个模块，依赖关系是导出器指向放置产物、放置产物指向模拟器装载校验、装载校验指向调度器。

- 本仓 `genesim_bridge/placement_export.py`，负责决定哪些集合边进入产物以及每条边带什么字段，是放置产物格式的唯一来源。  
- 本仓 `genesim_bridge/refine_profile.py`，负责放置产物的版本号与装载前的契约核对。  
- 本仓 `gml_bridge/ceva.py` 与 `scripts/export_gml.py`，负责把模型导出成厂商图层格式 GML，GML 是厂商工具链的图层格式。  
- 本仓 `scripts/` 下的泳道脚本与两个新脚本，负责任务表、派生代价表与小图对账。  
- 模拟器 `src/scheduler/gene_sim_scheduler.py`，负责补边、选路与资源键、记账。  
- 模拟器 `src/config_loader.py` 与 `src/run_manifest.py`，负责放置产物与代价表的装载校验。  
- 模拟器 `src/predictor/dataset.py`，负责给调优特征提取返回同一套资源键，必须与调度器保持一致。  

　　新增部分与既有部分的边界有三条。链路的时延公式、12 档查表数值、中转开销一律不动，只改资源键与登记。放置产物只增加字段，已有字段的含义不变，版本号从 7 升到 8。张量并行的 IR 展开逻辑不动，本设计只在集合边这一层去掉与它重复的入边。容易重叠的职责有两处，由以下方式定死：产品格式只在 `placement_export.py` 定义，模拟器只校验不推断；资源键的规则只在调度器的 `link_resource_keys()` 定义，`src/predictor/dataset.py` 的 `_resource_keys()` 是它的镜像，用一条用例钉住两处相等。

## 四、模块详细设计

　　整体问题分三层。第一层改模型，依次是传输路径与档案登记、设备端口争用与端口台账、RoPE 表、集合通信边，前两者在模拟器的选路与记账里，后两者在导出器与补边里。第二层做验证，依次是两个导出入口的规则统一、通信单测与小图验证。第三层出数据与交付，依次是泳道重跑、G 行解码图的导出与出档、合批代价表的派生与选档、两份报告与两个技能。R7 的两节与重跑互不依赖，可以并行。

### 4.1 传输路径与档案登记

　　为解决同一台设备内的传输被按直连链路计算的问题，需要把拓扑开关改成经主机中转，并把档案里过时的来源说明改掉。该改动对应需求 R1 的配置部分与 R4，代码位于本仓 `contracts/profiles/` 下的四份 CEVA 档案和模拟器 `conf/` 下的五份 yaml。现状是档案与 yaml 都写着 `direct`，档案对它的来源说明是“甲方互连拓扑未确认，按跨簇直连假设”。

　　关键代码对比如下，以 `contracts/profiles/ceva_64core_4e.json` 为例，五份 yaml 的 `inter_cluster_communication` 同样改成 `"host_relay"`，各 yaml 里的 `parameter_sources` 条目同步。

```json
// 原有
"inter_cluster_communication": "direct"
"pim.inter_cluster_communication": {
  "origin": "assumption",
  "evidence": "甲方互连拓扑未确认，按跨簇直连（direct）假设"}

// 目标
"inter_cluster_communication": "host_relay"
"pim.inter_cluster_communication": {
  "origin": "customer",
  "evidence": "甲方 2026-12-18 消息：SMPU 之间没有通信链路，同一根 DIMM 上的 SMPU 之间也必须经主机中转",
  "unit": "mode", "scope": "inter-cluster"}
```

　　差异有两处。取值从 `direct` 变成 `host_relay`，模拟器 `node.py:165` 至 169 行现成的分支会把同设备传输算成上行加下行加 100 纳秒。来源从假设变成甲方给定条件，`customer` 是档案来源分类里已有的类别，不需要新增。`PIM_Inter_Cluster` 直连链路保留不删，只在 `comm_config.links` 的来源说明末尾注明“CEVA 档案改走中转后不参与任何路径，保留给按名字绑定它的校验与用例”；原因是两仓有五个用例按名字取这条链路，而 `host_relay` 下运行时没有任何路径读它。`ceva_single_core_4e.yaml` 同样改成 `host_relay`，并在它的 Host 链路处注明该文件只被测试引用、不用于链路结论。档案 `comm_config.links` 的来源说明与报告 2.3 节同步写明两件事：中转的两段各按对应方向的查表带宽计价，另加 100 纳秒中转开销；设备端口按半双工建模，半双工即同一时刻只能收或者发，收发共用同一个端口资源排队。查表带宽的 12 档数值一个都不改。四份档案改完后，`../genesim/tests/sim/test_config_loader.py` 里把档案与 yaml 绑定检查的用例必须继续通过。

### 4.2 设备端口争用与端口台账

　　为解决中转流量不与设备端口争用、端口负载读不出来的问题，需要改模拟器的资源键并新增端口记账。设备端口即每台 PIM 设备与主机之间的一对收发端口，由设备内 8 颗 SMPU 共享，PIM 设备是含 8 颗 SMPU 的一块器件。该改动对应需求 R1，代码位于 `../genesim/src/scheduler/gene_sim_scheduler.py` 的 `link_resource_keys()`、传输入队与记账处、台账组装处，以及 `../genesim/src/predictor/dataset.py:1025` 的镜像函数。现状是三段代码合起来造成三个结果：设备内中转占 `PIM_INTER` 资源，CPU 编排算子与 SMPU 之间的传输占带方向的资源，台账只按逻辑键记。

　　现状是中转分支只把双工标志设成 False，资源键仍是 `PIM_INTER`；单端路由取不到直连链路时落成带方向的键。目标是给 `link_resource_keys()` 的返回值增加第三项端口腿，端口腿是一笔传输在一个端口上的一次上传或下载，每项是端口键加方向，并让取不到直连链路的单端路由跟随主机链路的双工属性。

```python
# 原有：见第二节的代码，返回 (logical_key, resource_keys)

# 目标：返回 (logical_key, resource_keys, port_legs)
            if (route_kind == "pim_inter"
                    and getattr(self.topology, "inter_cluster_mode", "direct") != "direct"):
                # 经主机中转的设备内传输：上传与下载都占本设备的端口。
                port = ("PIM_EXTERNAL", src_vpu.node_id, src_vpu.pim_device_id)
                return port, (port,), ((port, "upload"), (port, "download"))

            link = _comm_link_for_route(src_vpu, dst_vpu, route_kind)
            if link is None and route_kind == "generic" and (src_is_pim != dst_is_pim):
                # 取不到直连链路的单端路由由 comm_lib 经主机中转，双工属性跟随主机链路。
                pim_vpu = src_vpu if src_is_pim else dst_vpu
                link = self.topology._node_by_id[pim_vpu.node_id].comm.get_link(
                    Domain.HOST, pim_vpu.vpu_type)
            is_full_duplex = bool(getattr(link, "is_full_duplex", True))
            logical_key = (*base_key, direction) if is_full_duplex else base_key
            if base_key[0] != "PIM_EXTERNAL_PAIR":
                legs = ()
                if not is_full_duplex and base_key[0] == "PIM_EXTERNAL":
                    legs = ((base_key, "upload" if src_is_pim else "download"),)
                return logical_key, (logical_key,), legs
            src_port = ("PIM_EXTERNAL", src_vpu.node_id, src_vpu.pim_device_id)
            dst_port = ("PIM_EXTERNAL", dst_vpu.node_id, dst_vpu.pim_device_id)
            if is_full_duplex:
                return logical_key, ((*src_port, "tx"), (*dst_port, "rx")), ()
            return logical_key, (src_port, dst_port), (
                (src_port, "upload"), (dst_port, "download"))
```

　　差异有三处。设备内中转的逻辑键与资源键都从 `PIM_INTER` 变成本设备的 `PIM_EXTERNAL`，这笔传输与该设备出入口的传输排同一个队、记在同一条目下，`PIM_INTER` 条目随之消失。单端路由取不到直连链路时不再落到缺省的全双工，而是取主机与 SMPU 之间那条链路的属性，CEVA 档案里它是半双工，键不带方向。直连模式与非 CEVA 的通用配置不走这两条分支，行为不变。调用点只有 12488 行一处，随之多接一项并写进传输记录的 `port_legs` 字段。

　　记账处复用现有的累加器写法。现状是在 12736 行把字节记到逻辑键上，目标是保持不动，在它后面按端口腿再记一份，并在同一处按端口键记录占用区间；台账循环之后用这些累加器生成端口条目，放进 `communication_metrics` 的新键 `ports`，不并入 `total_transfer_time_s`，也不进入 14228 行的稳态瓶颈计算。

```python
# 原有
                    link_bytes[link_key] = (
                        link_bytes.get(link_key, 0) + transfer["bytes"])

# 目标：在上面两行之后追加
                    for port_key, leg in transfer["port_legs"]:
                        port_bytes[(port_key, leg)] = (
                            port_bytes.get((port_key, leg), 0) + transfer["bytes"])
                    for port_key in {key for key, _ in transfer["port_legs"]}:
                        record_interval(
                            port_interval_stats, port_key, start_time, finish_time)
```

　　端口条目有四个字段：`upload_bytes`、`download_bytes`、`busy_time_s` 与 `utilization`。端口是独占资源，同一端口键的区间天然按时间先后到来，满足 `record_interval()` 的顺序要求；同端口中转的两条腿区间相同，集合去重后只记一次。镜像函数 `src/predictor/dataset.py:1053` 的同设备分支把 `route.host_relay` 为真时的返回值改成 `("PIM_EXTERNAL", src_node, src_pim)`，其余分支已经按主机中转链路的属性取值，不用改。

　　这一步按三个数验收。小图上同设备两颗 SMPU 交接一份 8 KB，端口条目的上传与下载各增加 8192 字节，忙碌时间增加 205.3 微秒，这个数由 SMPU 到 Host 一段 91.52 微秒加 Host 到 SMPU 一段 113.69 微秒加 100 纳秒得到。pp32 单请求泳道的台账里，通信总字节应为 88,851,708，设备 0 的端口为 39,199,996 字节，设备 1 到 3 各为 41,811,968 字节，这些数按当前单请求轨迹手推，算式写在模块文档里。不再出现承载字节的 `PIM_INTER` 条目。

### 4.3 RoPE 表不再跨 SMPU 传输

　　为解决 cos 与 sin 小表每次 forward 重传的问题，需要让导出器不再把它们写成集合边。该改动对应需求 R2，代码位于本仓 `genesim_bridge/placement_export.py:827` 的收集循环。现状是导出器已经能识别 RoPE 表，只是识别之后仍然导出，仅把字节改成按序列缩放。

```python
# 原有
            seen_edges.add(edge.edge_id)
            collectives.append(_collective_entry(
                edge, export_seq_len, export_batch, rope_tables))

# 目标
            seen_edges.add(edge.edge_id)
            # RoPE 表是模型常量，部署时每颗 SMPU 各加载一次，不按每次 forward 重传。
            if edge.src in rope_tables:
                continue
            collectives.append(_collective_entry(edge, export_seq_len, export_batch))
```

　　差异只有一处：源节点在 RoPE 表集合里的边不再进入产物。识别用的集合不变，仍然从 `match.cos` 与 `match.sin` 沿单输入生产链往上收节点名，所以挂在 `getitem` 或类型转换节点上的边也能命中。`_export_seq_len()` 里专为 RoPE 设的分支与 `rope_tables` 参数随之成为死代码，一并删除。验收看两处：pp32 的产物里不再有源节点属于 RoPE 表的集合边；单请求泳道的通信总字节比 R1 完成后的读数少 5,063,168 字节，即 62 条边各 81,664 字节。每颗 SMPU 为此多常驻 64 KB，内存规划没有计入，占 8 GB 的万分之零点八，记入待确认事项。

### 4.4 集合通信边按方向补全

　　为解决多源边只认第一个源、分片聚合重复计费、补出的边时序偏早这三个问题，需要给放置产物补三个字段，并重写模拟器的补边函数。该改动对应需求 R3，代码位于本仓 `genesim_bridge/placement_export.py:162` 的 `_collective_entry()`、模拟器 `gene_sim_scheduler.py:9051` 的 `_attach_collective_edges()`、`../genesim/src/config_loader.py:489` 的 `collective_edge_errors()`，以及两仓的版本号常量。现状有两个不足：产物不告诉模拟器哪一枚 IR 算子生产这份张量，模拟器只好取每台 DPU 的第一个算子；分片聚合走旧路径，每个参与者各上传一份完整字节，同时还留着 IR 展开时按头接入的边。

　　导出器给每条集合边补三个字段，格式版本升到 8。

```python
# 原有
        "from_placement": edge.from_placement.kind,
        "to_placement": edge.to_placement.kind,
    }

# 目标
        "from_placement": edge.from_placement.kind,
        "to_placement": edge.to_placement.kind,
        "src_op_id": _producer_op_id(edge, gm, ir),
        "src_bytes": _source_bytes(edge, ir),
        "dst_bytes": _destination_bytes(edge),
    }
```

　　三个字段的含义如下。`src_op_id` 是生产该张量的 IR 算子编号：生产节点是带权重属性的 GEMM 时取同一权重名的那一枚 GEMM，GEMM 即矩阵乘法算子，权重名在产物的 `operators` 条目里；否则取 `graph/spec_prop.py:55` 的 `_layer_of_node()` 所指那一层的最后一个 IR 算子。`src_bytes` 与 `src_dpu_ids` 对齐，是每个源 DPU 上传的字节，分片来源按 GEMM 各分片的输出特征数比例分摊 `nbytes`，除不尽直接抛错，非分片来源就是 `nbytes`。`dst_bytes` 与 `dst_dpu_ids` 对齐，是每个目的 DPU 下载的字节，布局是 Replicate 即每台 DPU 各持一份完整副本时为 `nbytes`，是 Shard 即各持一段分片时按 `edge.dst_spec.shard_map` 里该 DPU 那一段的元素数分摊。版本号在 `genesim_bridge/refine_profile.py:19` 与 `../genesim/src/run_manifest.py:22` 同步改成 8，`collective_edge_errors()` 对版本 8 增加三项检查：`src_op_id` 是合法编号、两个字节列表都是正整数且与对应的 DPU 列表等长。

　　模拟器把补边函数拆成两类处理，主机来源的边不再处理。下面的代码给出目标逻辑的骨架，省略了原有的入参检查。

```python
# 原有：完整副本到完整副本走有向边且只取 source_ids[0]，其余每个参与者各上传一份

# 目标
            if not edge["src_dpu_ids"]:
                continue            # 模型输入经 IR 入口路径计费，编译期常量不导出
            if edge["from_placement"] == "Shard":
                relay_id = self._new_relay_operator(placed_ir, gpu_vpus[0])
                for dpu_id, size in zip(edge["src_dpu_ids"], edge["src_bytes"]):
                    shard = self._shard_operator_on(placed_ir, edge["src_op_id"], dpu_id)
                    self._join_layer_of(placed_ir, shard.op_id, relay_id)
                    add_dependency(shard.op_id, relay_id, size)
            sources = ([relay_id] if edge["from_placement"] == "Shard"
                       else self._producer_operators_on(placed_ir, edge))
            for dpu_id, size in zip(edge["dst_dpu_ids"], edge["dst_bytes"]):
                consumer = self._dependent_operator_on(placed_ir, edge["src_op_id"], dpu_id)
                if consumer is None:
                    skipped_downloads += 1
                    continue
                if all(s.vpu_id == consumer.vpu_id for s in sources):
                    continue
                if (edge["from_placement"] != "Shard"
                        and self._already_covered(original_dependencies, sources, consumer, byte_coeffs)):
                    continue
                for source in sources:
                    add_dependency(source.op_id, consumer.op_id, size)
```

　　目标逻辑有五条规则。第一，分片聚合复用现有的中转算子作汇总落点：每个分片算子到中转算子一条依赖，字节是该分片的 `src_bytes`；中转算子到每个目的 DPU 的消费算子一条依赖，字节是 `dst_bytes`。中转算子仍然用 `_join_layer_of()` 并入源算子所在的层，所以原有的“补边不能跨层反向”的约束继续成立。第二，分片聚合会取代 IR 展开时从这些分片指向消费算子的入边，这些入边在同一个循环里删除，否则同一份数据到达消费算子会被计两次。第三，副本搬运的源取 `src_op_id` 在 `src_dpu_ids` 里的那些 DPU 上的算子，原图里已有从任一源到该目的、字节相同的依赖边时不补，这就是“每个目的恰好一条入边”。第四，目的端的算子由 `_dependent_operator_on()` 给出，它沿 IR 依赖图从生产算子出发做广度优先遍历，取目的 DPU 上编号最小的那枚后继算子，所以交接边要等数据真的生产出来才发出，也要等数据真的到达才能开工。第五，目的 DPU 上没有后继算子时不下载，计入台账顶层的 `skipped_downloads` 计数。

　　新增四个内部函数，删掉 `_pinned_op_on_dpu()`。`_shard_operator_on()` 从 `_expanded_op_mapping` 登记的分片子算子里找落在指定 DPU 上的那一枚，`_expanded_op_mapping` 是 566 行已有的“原算子编号到分片子算子编号”的映射。`_dependent_operator_on()` 与 `_producer_operators_on()` 按上面的规则取算子。`_already_covered()` 是原有 `covered` 判断的推广，源是一组算子而不是一个。中转算子的类型、代价处理与清理逻辑都不动。

　　验收看三处。两层、多源多目的的小图上，补出的依赖边数等于原图没有覆盖的目的数，每条补出的边的两端都是生产算子与后继算子。两颗 SMPU 的张量并行小图上，台账里每个源上传的字节等于它的分片，每个有后继算子的目的 DPU 下载的字节等于一份完整副本，被取代的 IR 入边不再出现。tp2c 泳道重跑后，手推总字节与台账相等，手推算式写进模块文档。

### 4.5 两个导出入口的同一条核映射规则

　　为解决两个导出入口对核映射的要求不一致的问题，需要让独立入口沿用导出函数的规则。该改动对应需求 R5，代码位于本仓 `scripts/export_pp_placement.py:275` 与 `genesim_bridge/placement_export.py:1121`。核映射即逻辑 DPU 到物理核的对应关系。现状是导出函数在方案自带核映射时优先用它，只有方案不带映射时才要求策略用满全部核；独立入口不看方案，一律要求用满，pp32 因此在这个入口被拒绝。

```python
# 原有
    try:
        ceva_dpu_to_cluster(profile, strategy)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

# 目标
    if plan is None or not plan.dpu_to_cluster:
        try:
            ceva_dpu_to_cluster(profile, strategy)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
```

　　差异只有一处：方案自带核映射时不再做全核核对。放宽之后要证明没有把“仿真只用 8 颗核”的根因重新打开，办法是一条用例：pp32 的显式映射产物在模拟器 `run_manifest.py` 的 `_verify_strict_compile_request()` 下以一对一要求通过，映射覆盖 32 个互不相同的核；tp16_pp2 重新导出的放置产物映射覆盖 num_dpus×replicas 即 32 颗互不相同的核；方案不带映射而策略只用 1 颗核时，两个入口都拒绝。

### 4.6 通信单测与小图验证

　　为解决错误的模型再次通过验证的问题，需要补三层验证并与代码同一次改动完成。该改动对应需求 R5，代码位于本仓 `tests/test_placement_export.py`、模拟器 `tests/sim/` 下的测试文件，以及新增的 `scripts/check_comm_small_graph.py`。

　　第一层先修掉搜索路径污染。现状是两处用例把 genesim 的 `src` 插到搜索路径最前面并且不还原，genesim 的 `backend` 包因此遮蔽本仓同名的 `backend`。仓库里按文件路径单独装载一个 genesim 模块的写法在这里不适用，因为要导入的 `pim.pimir_trace` 还会导入 genesim 的其他顶层包。做法是在测试文件里加一个上下文管理器，进入时保存搜索路径，退出时还原并卸载本次从 genesim 目录装入的模块。

```python
# 原有
    root = str(genesim_root() / "src")
    if root not in sys.path:
        sys.path.insert(0, root)
    from pim.pimir_trace import compile_from_pimir

# 目标
    with _genesim_src():
        from pim.pimir_trace import compile_from_pimir
```

　　`_genesim_src()` 的实现是十行左右：保存 `sys.path` 与当前的模块名集合，把 genesim 的 `src` 插到最前面，退出时恢复 `sys.path`，并把新出现且文件位于该目录下的模块从 `sys.modules` 删掉。两处写法都改用它之后，串行执行该文件应全绿，原有的守卫用例 `test_cross_repo_tests_leave_this_repo_importable` 继续负责检查本仓的 `backend.dpu_sdk` 可导入。

　　第二层与第三层由新脚本 `scripts/check_comm_small_graph.py` 承担，它负责串起导出与仿真并逐项对账。它先用 `tests/test_placement_export.py:1837` 的 `_tiny_llama_model()` 的构造方式生成一个两层小模型并存成 HF 目录，按 `:1828` 的做法从 64 核档案改出 2 核与 4 核档案（临时档案显式开启画像 `test_machine_shapes` 测试开关，生产形状白名单不扩展），再写一份 tune 配置交给 `scripts/tune_pipeline.py` 跑出台账。期望值不写死，由脚本按档案里的 12 档锚点独立重算一次时延，再与台账比较。三种小图与期望如表 5。

表 5 小图对账的三种配置
| 配置 | 图的内容 | 期望 |
|---|---|---|
| 甲，两颗 SMPU 同一台设备，两级流水 | 一次层间交接，一张 RoPE 表，一条主机到单颗 SMPU 的常量边 | 交接记在本设备端口上，上传与下载各一份；RoPE 边与常量边不在产物里 |
| 乙，四颗 SMPU 两台设备，四级流水 | 两次设备内交接，一次跨设备交接 | 设备内交接占本设备端口，跨设备交接的上传记在源设备、下载记在目的设备 |
| 丙，两颗 SMPU 张量并行，一层 | 一组多源多目的的分片聚合边 | 每个源上传自己的分片一次，每个有后继算子的目的 DPU 下载一份完整副本，被取代的 IR 入边消失 |

　　脚本的 `run_small_graph()` 返回对账表，任何一项不符直接抛错。`scripts/run_phase_bench.sh` 增加阶段 `smallgraph` 调用它，作为重跑发射前的门禁；`tests/test_comm_small_graph.py` 用一个带 `slow` 标记的用例调用同一个函数，`slow` 标记表示默认不跑、显式选中才跑。

### 4.7 性能泳道重跑

　　为把纠正后的模型落到全部受影响的数字上，需要调整任务表并按固定顺序重跑。该改动对应需求 R6，代码位于本仓 `scripts/run_phase_bench.sh:138` 的 `STAGE_TASKS` 与 `scripts/harvest_phase_results.py`。任务表是阶段到泳道的唯一映射，泳道只在任务表里增删。

　　任务表有三处改动。删除 `[commrelay]` 的内容与 `[all]` 里的 `sweep:phase_sweep_relaydirect.yaml`，并删除 `examples/tune/phase_sweep_relaydirect.yaml`，这条泳道只是基线的身份对照，基线改走中转后失去意义。新增阶段 `[smallgraph]="smallgraph"` 与 `[commfree]="sweep:phase_sweep_commfree.yaml"`。新增阶段 `[smpuvclosedbatch]`，内容见 4.9。重跑步骤如下。

1. 把 `test-results/ceva-phase-bench` 整体改名为 `test-results/ceva-phase-bench-20261216`，旧证据保留，不删除。  
2. 用 `setsid nohup` 运行 `bash scripts/run_phase_bench.sh smallgraph`，三种小图全部对上才继续。  
3. 依次运行 `commfree` 与 `baseline` 两个阶段，再用 `python scripts/harvest_phase_results.py` 打印闭合检查。  
4. 闭合检查通过后分批运行 `all`，每批不超过 18 条泳道，期间每半小时汇报一次进度。重跑清单以 12-16 版报告表 21 的 69 条证据索引为底稿，逐条登记重跑还是沿用。  

　　闭合检查加在 `scripts/harvest_phase_results.py` 里，这个脚本负责把各泳道目录的结果汇总成表，它现在只抄总时延、吞吐、TPOT 等几个数，TPOT 是生成每个后续 token 的平均耗时。新增的检查读基线与通信免费两条泳道的台账与摘要，核对四件事：两条泳道的通信总字节相等；每条链路的忙碌时间不超过总时延；基线总时延减去通信免费总时延的差值在零与全部链路忙碌时间之和之间；差值与最忙端口忙碌时间相差不超过 15%，超过时打印提示，由模块文档解释重叠方式。单泳道的读取、源字段校验与派生列统一收口到 `scripts/aggregate_ceva_bench.py` 的公共函数，聚合 JSON（`aggregate.json`）与 `scripts/harvest_phase_results.py` 的 Markdown 表共用同一份记录；该脚本还要补两列，解码阶段聚合吞吐与容量占用，解码阶段聚合吞吐按各组 `decode_tokens` 之和除以总时延减平均 `TTFT` 计算（多组合批泳道同样适用），容量列取 `pim_capacity_max_resident_bytes`，并把新增泳道的目录加进名单；聚合 JSON 同步写出失败与容量拒绝任务的状态和原因。

### 4.8 G 行解码图的导出与出档

　　为解决组大小不小于 2 时没有形状匹配的解码档的问题，需要导出并编译 G 行的解码图。该改动对应需求 R7 的出档部分，代码位于本仓 `gml_bridge/ceva.py` 与 `scripts/export_gml.py`。现状是解码查询行数在三处写死为 1：`load_ceva_spec()` 的 322 行、`DecodeLayer.forward()` 的 470 行、`_stage_module()` 的 1010 行。

　　合批解码的图沿用单行解码图的算子种类，把组内 G 条等长请求放到标准 batch 维，对应 GML 四维张量的帧轴首维 `dims[0]`。L2A 文档说明根节点按 `sequence_num_of_frames = dims[0]` 展开任务，每个任务的周期、访存字节与乘加数按帧数计；旧方案把 G 折进头平面成为 `nh*G` 个逐头节点，分析器会再乘一次帧数，注意力周期随组大小平方增长，整图包装器也在 DQ 缓冲尺寸校验处失败。标准帧轴方案保持 `nh` 个逐头节点与 `group_attention_data_num=nh`，激活维度写成 `Gx1x1xD`，查询、键、值张量形状为 `[G,nh,1,hd]`，缓存形状从 `[1, nh, S, hd]` 变成 `[G, nh, S, hd]`，掩码与 cos/sin 为 `Gx1x1xS` 与 `Gx1x1xhd`，位置形状仍为 `3x1xnhx1`；动态量化形状 `[G,1,1,D]`，输出缓冲与 IO_info 激活维度还原为 `[G,1,D]`。新增的层模块如下。

```python
# 原有：DecodeLayer.forward，hidden 为 [1,1,H]，key 与 value 为 [1,nh,S,hd]
        q, k, v = self.project(hidden, cos, sin)
        pos = position[2, 0, 0, 0].to(torch.long).reshape(1)
        key_out = torch.index_copy(key, 2, pos, k.transpose(1, 2))
        value_out = torch.index_copy(value, 2, pos, v)
        return (self.finish(hidden, q.transpose(1, 2), key_out, value_out, mask),
                key_out, value_out)

# 目标：DecodeLayer.forward 支持批维，hidden 为 [G,1,H]，key 与 value 为 [G,nh,S,hd]
    def forward(self, hidden, cos, sin, key, position, mask, value):
        q, k, v = self.project(hidden, cos, sin)
        pos = position[2, 0, 0, 0].to(torch.long).reshape(1)
        key_out = torch.index_copy(key, 2, pos, k.transpose(1, 2))
        value_out = torch.index_copy(value, 2, pos, v)
        return (self.finish(hidden, q.transpose(1, 2), key_out, value_out, mask),
                key_out, value_out)
```

　　差异有两处。`_LayerBody.project` 与 `finish` 按输入的批维 B 推导 reshape，Q/K 为 `[B,T,nh,hd]`，V 为 `[B,nh,T,hd]`，decode 时 `B=G`、`T=1`；缓存更新仍是 `index_copy`，源张量首维为 G。GML 中查询 reshape 折进 RoPE，掩码节点名改为厂商识别的 `mha_masking_headN`，Q Split 直接消费 `Llama2ActivationDQ`。`batched_decode_spec()` 仿照 `shard_ceva_spec()` 构造契约，`runtime_dir` 指向包内自身目录，跳过厂商同名子图对齐，但导出图是标准帧轴形状，厂商 GC 编译器与 `main_l2a` 均可直接处理；输出头不计入本厂商相位代价，G行合批只导出解码层0图。

　　接口改动两处。`export_ceva_bundle()` 增加关键字参数 `decode_rows`，缺省值 1 等价于改动前的行为，大于 1 时解码阶段改用 `batched_decode_spec()` 与支持批维的 `DecodeLayer`。`scripts/export_gml.py` 增加 `--ceva-decode-rows`，缺省 1。出档命令只导出第 0 层解码图；输出头沿用底表映射，不计入本厂商相位代价，不单独导出或编译；厂商工作区即厂商编译工具所在的目录，分析器是其中估算周期数的工具。

```bash
python scripts/export_gml.py --ceva-reference <厂商65图根目录> --use-opcompiler \
    --stage decode --layer-index 0 --ceva-decode-rows 16 --out-dir <bundles/vcb16>
# 厂商工作区里编译并分析解码层0图，再用现有脚本汇总成第 0 层的解码原始表
python scripts/export_phase_costs.py --bundle <bundles/vcb16> \
    --profile-json <分析器输出> --main-log <编译日志> \
    --ir <model.ir> --placement <放置产物> --out <解码原始表>
```

　　只编第 0 层的依据在第二节：现有代价表本来就是分析第 0 层、其余层按层内序号相同。先用组大小 2 把导出、编译、分析走通，再铺开到 4、8、16。

### 4.9 合批代价表的派生与选档

　　为解决合批后选不到档的问题，需要派生每个组大小一份代价表，并让形状门检查合批后的行数。该改动对应需求 R7 的选档与泳道部分，代码位于新增的 `scripts/derive_closed_batch_vendor_table.py`、模拟器 `gene_sim_scheduler.py:779` 的形状门调用处、本仓 `examples/tune/` 下的泳道配置与任务表。

　　派生脚本以 `in256` 的 pp1 代价表为底，做四件事。解码档的逐算子周期取自 4.8 的解码原始表，按层内序号复制到其余各层。预填充档的周期数逐算子乘以 G，布局是 `(kv_slots=256, query_tokens=G*256)`，`vendor_phases` 里的预填充条目同样乘以 G。`provenance.staged_profiles` 的解码条目取自原始表，预填充条目复制底表的并改写形状，另加一条派生记录写明来源表与倍数。`provenance.opcompiler.pimir_sha256_by_op` 用 `scripts/export_phase_costs.py:232` 的 `_opcompiler_identity()` 从该泳道的放置产物重新取，因为装载时要求它与实际放置逐算子相等。输出文件名固定为 `llama2_7b_vendor_phase_in256_pp1_b<G>.json`，格式仍是 `vendor-phase-v3`。

　　模拟器把形状门的检查对象改成合批后的行数。

```python
# 原有
        self._check_vendor_stage_shape(tq, tp)
        tq, tp, lkv = closed_batch_binding(
            tq, tp, slots if (merged_decode or merged_prefill) else 1)

# 目标
        tq, tp, lkv = closed_batch_binding(
            tq, tp, slots if (merged_decode or merged_prefill) else 1)
        # 形状门核对合批后的行数，与随后 select_vendor_stage() 的精确匹配对象一致。
        self._check_vendor_stage_shape(tq, tp, lkv)
```

　　`_check_vendor_stage_shape()` 的解码分支随之从 `tq == 1 and tp + tq <= kv_slots` 改成 `tq == shape["query_tokens"] and lkv <= shape["kv_slots"]`，预填充分支不变。改动后单请求泳道的检查结果与原来相同；合批泳道拿 G 行的表就能通过形状门，`select_vendor_stage()` 按精确匹配选到解码档，不需要改。用 1 行的旧表跑合批泳道时，形状门直接报错，比原来晚一步才报错更清楚。

　　泳道与汇总有三处改动。新增八份配置 `examples/tune/phase_bench_smpu_vclosedbatch{G}.yaml` 与带 `_f747` 后缀的敏感性变体，G 取 2、4、8、16；它们以 `phase_bench_smpu_closedbatch4.yaml` 为样板，轨迹换成 `phase_bench_{G}r_in128_pad256_out128.json`，与 120.23 tok/s 的参照泳道同样的输入输出长度，再挂上派生代价表与 `vendor_device_factors`，解码系数分别取 0.576 与 0.747。`run_strategy()` 增加 `vc2` 到 `vc16` 与 `vcf2` 到 `vcf16` 八个任务，两遍之间的那一步换成派生脚本，输入是第一遍缓存下来的放置产物。`STAGE_TASKS` 新增 `[smpuvclosedbatch]` 并加入 `all`。组大小 32 按 KV 线性外推超过单颗 8 GB，不补编，由报告说明。验收看四处：四条新泳道全部出数且容量规划不超过 8 GB；复跑的单请求参照 TPOT 与 8.318 毫秒一致；最优组大小在两个系数下一致；报告给出以 120.23 tok/s 为参照的倍数。

### 4.10 两份报告与两个技能更新

　　为把重跑结果同步到交付物，需要按既有技能出两份新日期的报告，再更新技能本身。该改动对应需求 R8 与 R9，不涉及业务代码。两份报告各复制为 20261218 版并修改，原文件保留，成稿只放在 `docs/`。瓶颈报告按 `ceva-perf-ana` 技能的步骤走：`extract_template.py` 把模板解成底稿，改写后用 `check_report.py` 与 `check_docx.py` 校验，再用 `apply_to_docx.py` 生成成稿；报告 2.3 节的链路描述、报告表 3 的跨簇路由行、报告表 20 的直连链路行、第四章各表、第五章与三个附录都要改，并新增一节说明本次纠正了什么。单颗报告按 `ceva-single-dpu-perf` 技能走：`new_report.py` 生成初稿，成稿后用 `check_report_docx.py` 校验；新增第 4 章给出真多 batch 结果与最优组大小，并修正首行日期。模块文档同步更新：`docs/comm-accounting-fix-20261218.md` 补上重跑结果、手推算式与最终判据；厂商链真多 batch 新建一份 `docs/` 下带日期的模块文档。

　　技能更新落在三处。`ceva-perf-ana` 的 `SKILL.md` 第 27 行的原则 8 改为允许真多 batch 走厂商链，第 89 至 107 行的必查点换成新版数字并逐条标注证据编号，模板路径换成 20261218 版，实验阶段之前增加一道通信账本自检门槛，内容是 4.6 的三层验证。`ceva-single-dpu-perf` 的 `SKILL.md` 第 32、84、120 行放开三章骨架与 5000 字上限，增加第 4 章的模板地图与校验规则，补上 G 行档的补编命令；它的 `config.toml` 里 `output_dir` 现在指向 `xinfangzhou-resource`，改成 `docs`。两个技能的 `references/smpu-hardware-baseline.md` 写入甲方给出的拓扑，链路描述照搬报告附录核对声明的写法。验收是两个技能全文不再命中 130.01、103.4、157.5 等失真旧值，通信免费按 7.3 的来源判据核对，校验脚本对新报告通过。

## 五、改动汇总

　　改动涉及两个代码仓库、技能目录与报告，共四处。本仓改硬件档案、导出器、图层导出、泳道脚本与测试，新增两个脚本与八份泳道配置；模拟器仓改调度器、装载校验、特征提取、配置与测试；技能目录改两个技能；`docs/` 新增两份报告与模块文档。文件级清单如表 6。

### 5.1 文件级改动清单

表 6 文件级改动清单
| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
|----------|----------|--------------|----------|--------|
| `contracts/profiles/ceva_{64core_4e,64core_1e,128core_4e,32core_4e}.json` | 修改 | 拓扑开关改 `host_relay`；来源改 `customer`；注明直连链路停用 | 全部 CEVA 泳道 | P0 |
| `genesim_bridge/placement_export.py` | 修改 | RoPE 边不导出并删 RoPE 分支；集合边增三个字段；版本写 8 | 放置导出产物 | P0 |
| `genesim_bridge/refine_profile.py` | 修改 | `SIDECAR_SCHEMA_VERSION` 改 8 | 装载前契约核对 | P0 |
| `scripts/export_pp_placement.py` | 修改 | 核映射规则与导出函数一致 | 独立导出入口 | P0 |
| `tests/test_hardware_profile.py` | 修改 | 通信参数都有来源、拓扑来源为甲方给定条件的用例 | 回归 | P0 |
| `tests/test_placement_export.py` | 修改 | 搜索路径上下文管理器；RoPE、集合边、核映射用例 | 回归 | P0 |
| `scripts/check_comm_small_graph.py` | 新增 | 小图对账 | 重跑门禁 | P0 |
| `tests/test_comm_small_graph.py` | 新增 | 调用对账函数的 `slow` 用例 | 回归 | P0 |
| `gml_bridge/ceva.py` | 修改 | 批维泛化的 `DecodeLayer`、`batched_decode_spec()`、`decode_rows` 参数 | GML 导出 | P0 |
| `scripts/export_gml.py` | 修改 | `--ceva-decode-rows` | GML 导出 | P0 |
| `scripts/derive_closed_batch_vendor_table.py` | 新增 | 派生合批代价表 | R7 出档 | P0 |
| `tests/test_derive_closed_batch_vendor_table.py` | 新增 | 派生脚本用例 | 回归 | P0 |
| `examples/tune/phase_bench_smpu_vclosedbatch{2,4,8,16}.yaml` 及 `_f747` 变体 | 新增 | 八份单颗厂商链真多 batch 配置 | R7 泳道 | P0 |
| `examples/tune/phase_sweep_relaydirect.yaml` | 删除 | 泳道取消 | 无 | P0 |
| `scripts/run_phase_bench.sh` | 修改 | 任务表增三个阶段、删 `relaydirect`；合批泳道分支 | 重跑 | P0 |
| `scripts/harvest_phase_results.py` | 修改 | 新泳道目录；两列新指标；闭合检查 | 报告取数 | P0 |
| `../genesim/conf/ceva_{64core_4e,64core_1e,128core_4e,128core_1e,single_core_4e}.yaml` | 修改 | 拓扑开关与来源说明 | 全部 CEVA 泳道 | P0 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 资源键与端口腿；端口记账与 `ports`；补边重写；形状门 | 仿真核心 | P0 |
| `../genesim/src/predictor/dataset.py` | 修改 | `_resource_keys()` 同设备分支 | 调优特征提取 | P0 |
| `../genesim/src/config_loader.py` | 修改 | `collective_edge_errors()` 校验新字段 | 装载校验 | P0 |
| `../genesim/src/run_manifest.py` | 修改 | `PLACEMENT_SCHEMA_VERSION` 改 8 | 装载校验 | P0 |
| `../genesim/tests/sim/test_collective_edges.py` | 修改 | 夹具版本 8；按新规则改写七个用例；新增端点与聚合用例 | 回归 | P0 |
| `../genesim/tests/sim/test_port_ledger.py` | 新增 | 端口资源键与端口台账用例 | 回归 | P0 |
| `../genesim/tests/sim/test_closed_batch.py` | 修改 | 合批形状门用例 | 回归 | P0 |
| `../genesim/models/llama2_7b_vendor_phase_in256_pp1_b{2,4,8,16}.json` | 新增 | 派生的合批代价表 | R7 泳道 | P0 |
| `~/.claude/skills/ceva-perf-ana/` 下 `SKILL.md`、`config.toml`、`references/` | 修改 | 模板、必查点、原则 8、自检门槛、拓扑说明 | 技能 | P0 |
| `~/.claude/skills/ceva-single-dpu-perf/` 下 `SKILL.md`、`config.toml`、`references/` | 修改 | 第 4 章、输出目录、字数上限、补编命令 | 技能 | P0 |
| `docs/` 下两份 20261218 版报告与两份模块文档 | 新增与修改 | 交付物与模块文档 | 甲方与后续开发 | P0 |

### 5.2 新增/修改的数据结构

　　放置导出产物的集合边记录增加三个字段，已有字段含义不变。`src_op_id` 是整数或 `null`，`null` 只出现在生产节点不在任何一层的情况，本需求遇到的生产节点都能定位。`src_bytes` 与 `dst_bytes` 是整数列表，没有列表时视为旧产物，由版本号拒绝，不存在缺省值等价于旧行为的情形。

　　放置导出产物还登记三处字段：算子条目新增 `layer` 与 `shards`，用于同层 TP 组与分片契约核对；集合边生产算子映射写入 `producer_op_map`，供导出与门禁审计；被跳过的 RoPE 边身份写入 `skipped_rope_edges`，供小图门禁结构核对，GeneSim 不消费这两个诊断字段。

　　模拟器内部的三处新增都不对外暴露字段语义。传输记录的 `port_legs` 是端口腿元组，空元组表示这笔传输不经过任何端口，例如设备内同一颗 SMPU 或非 CEVA 的全双工链路，等价于改动前不记端口。台账 `communication_metrics` 新增顶层键 `ports` 与 `skipped_downloads`，前者是端口键到四个字段的映射，后者是整数计数；`links` 与各总量的含义不变。

　　合批代价表的字段与现有表完全相同，只有三处的取值不同：解码档的形状是 `(1024, G)`，预填充档的形状是 `(256, G*256)`，预填充条目的周期数是底表的 G 倍。

### 5.3 接口变更

- `link_resource_keys()` 的返回值从两项变三项，调用点只有 `gene_sim_scheduler.py:12488` 一处。  
- `export_ceva_bundle()` 增加关键字参数 `decode_rows`，缺省 1，现有调用方不用改。  
- `scripts/export_gml.py` 增加 `--ceva-decode-rows`，缺省 1。  
- `_check_vendor_stage_shape()` 增加第三个参数 `lkv`，调用点只有一处。  
- 放置导出产物的版本号从 7 升到 8。带集合边的产物版本不等于 8 时，模拟器与本仓的 `tune/steps.py:653` 都会拒绝，所以全部多 DPU 泳道必须重新导出，这与重跑的要求一致。  
- 台账新增 `ports` 与 `skipped_downloads`，现有消费方不读这两个键，不需要改。  
- 没有破坏性变更需要回滚步骤，两仓改动都未提交，回滚就是还原本仓与模拟器仓的工作区。  

## 六、实施计划

### 6.1 阶段划分与依赖

　　实施分七个阶段。阶段零是重跑前的准备，把旧的泳道结果目录改名挪开。阶段一改传输路径与端口记账。阶段二处理 RoPE 表与集合边。阶段三补测试与小图对账，构成重跑门禁。阶段四重跑。阶段五出两份报告。阶段六更新技能与模块文档。G 行解码档的导出、编译、派生与泳道自成一线，与阶段一到三并行，只要求它的模拟器形状门改动先于阶段一合并。

### 6.2 任务拆分与并行化分析

　　任务单元从表 6 拆到文件与函数粒度，如表 7。

表 7 任务单元
| 编号 | 任务单元 | 涉及文件 | 前置 |
|----|----|----|----|
| A1 | 档案与 conf 改 `host_relay` 与来源 | 四份档案 JSON、五份 conf yaml、`tests/test_hardware_profile.py` | 无 |
| A2 | 端口资源键、端口腿、端口记账与 `ports` | `gene_sim_scheduler.py` 的 `link_resource_keys()`、12488 行、12736 行、13913 行、15151 行 | A1 |
| A3 | 特征提取的镜像函数同步 | `src/predictor/dataset.py` | A2 |
| A4 | 端口资源键与端口台账用例 | `tests/sim/test_port_ledger.py` | A2 |
| B1 | RoPE 边不导出 | `placement_export.py`、`tests/test_placement_export.py` | C1 |
| B2 | 集合边三个字段与版本 8 | `placement_export.py`、`refine_profile.py`、`config_loader.py`、`run_manifest.py` | 无 |
| B3 | 补边函数重写 | `gene_sim_scheduler.py` 的 9051 至 9201 行 | B2、A2 |
| B4 | 集合边用例改写与新增 | `tests/sim/test_collective_edges.py` | B3 |
| C1 | 搜索路径污染与核映射规则 | `tests/test_placement_export.py`、`scripts/export_pp_placement.py` | 无 |
| C2 | 小图对账脚本与门禁阶段 | `scripts/check_comm_small_graph.py`、`tests/test_comm_small_graph.py`、`run_phase_bench.sh` | B2、A4、B4 |
| D1 | G 行解码图导出 | `gml_bridge/ceva.py`、`scripts/export_gml.py` | 无 |
| D2 | G 行解码图编译与分析 | 厂商工作区产物 | D1 |
| D3 | 派生代价表脚本 | `scripts/derive_closed_batch_vendor_table.py` 及其用例 | D2 |
| D4 | 形状门改查合批后的行数 | `gene_sim_scheduler.py` 的 712 与 779 行、`tests/sim/test_closed_batch.py` | 无 |
| D5 | 合批泳道配置与任务表 | 八份 yaml、`run_phase_bench.sh`、`harvest_phase_results.py` | D3、C2 |
| E1 | 重跑 | `test-results/` | C2、D5 |
| E2 | 两份报告 | `docs/` | E1 |
| E3 | 技能与模块文档 | 技能目录、`docs/` | E2 |

　　依赖关系如图 2，同一行里的单元可以并行。

```
A1 ─▶ A2 ─▶ A3 ─▶ A4 ─────────────────────────────┐
B2 ─▶ B3 ─▶ B4 ───────────────────────────────────┤
C1 ─▶ B1 ───────────────────────────┐             │
C1 ────────────────────────────────┴▶ C2 ─▶ E1 ─▶ E2 ─▶ E3 ▲
D4 ─▶ D1 ─▶ D2 ─▶ D3 ───────────────────▶ D5 ─────────────┘
```

图 2 任务依赖

　　共享可变状态检测出四组必须串行的单元。`gene_sim_scheduler.py` 被 A2、B3、D4 三个单元写，顺序定为 D4、A2、B3，D4 只改一个函数的两行，先合并以免与另外两个单元同时改同一个文件。`tests/test_placement_export.py` 被 C1 与 B1 写，C1 先做，先把文件修到串行全绿再加用例。`scripts/run_phase_bench.sh` 被 C2 与 D5 写，C2 先做。`scripts/harvest_phase_results.py` 只由 D5 写，但 C2 的闭合检查也在里面，所以闭合检查归入 D5，在 C2 的门禁之后、重跑之前合并。

　　合并顺序与各合并点的回归级别如下。D4 合并后跑模拟器定向回归。A2、A3、A4 合并后跑两仓定向回归加小图配置甲、乙。B3、B4 合并后跑模拟器定向回归加小图配置丙。C2 合并后跑小图对账全部三种配置与 pp32 单请求泳道，这一步是重跑门禁。D5 合并后跑 G 等于 2 的泳道。E1 之后每个数字都出自聚合脚本。定向回归的命令是本仓 `python -m pytest tests/test_placement_export.py tests/test_tune_steps.py -x -q -n 0 --noconftest -p no:cacheprovider`，模拟器仓对 `tests/sim/test_collective_edges.py`、`test_port_ledger.py`、`test_compiler_placement.py`、`test_closed_batch.py`、`test_run_manifest.py` 用同样参数；全量回归两仓各跑一次 `python -m pytest tests/ -x -q`，放在机器空闲时。

### 6.3 每阶段的回归门槛

- 阶段零：旧目录改名后确认新目录不存在，任务表的 `baseline` 阶段指向的目录为空。  
- 阶段一：两仓定向回归全绿，改动前的三个串行失败不再出现；小图配置甲、乙对账通过。  
- 阶段二：小图配置丙对账通过；版本 7 的旧产物在两仓都被拒绝并给出重新导出的提示。  
- 阶段三：小图对账三种配置全部通过；pp32 单请求泳道的台账与 4.2 的三个手推数相等；任一项不满足不得发射重跑。  
- 阶段四：基线与通信免费的闭合检查通过后才发射其余泳道；清单内多 DPU 泳道全部出数。  
- 阶段五：两份成稿通过各自技能的机械校验与独立校对，旧值清零。  
- 阶段六：两个技能的校验脚本对新报告通过，全文不再命中旧值。  

## 七、验证与测试方案

　　验证分四层。单元测试钉住每条规则，包括两仓各自的定向回归。集成验证把导出与仿真接起来，用三种小图和 7B 泳道核对账目。验收按需求文档的九个功能点逐项对应。长跑期间按仓库约定每半小时汇报一次。

### 7.1 单元测试清单

　　单元用例如表 8，除非特别说明都在串行方式下运行。

表 8 单元测试清单
| 测试文件 | 用例 | 操作步骤 | 预期结果 |
|----------|------|----------|----------|
| `../genesim/tests/sim/test_port_ledger.py` | `test_relayed_intra_device_transfer_uses_the_port` | 拓扑设为 `host_relay`，对同设备两颗 SMPU 调用 `link_resource_keys()` | 资源键是 `("PIM_EXTERNAL", 0, 设备号)`，端口腿是同一端口的一次上传与一次下载 |
| 同上 | `test_cpu_vpu_pim_route_shares_the_port` | 对 CPU 编排算子到 SMPU 的路由调用同一函数 | 资源键与上一例相同，不带方向 |
| 同上 | `test_direct_mode_keeps_pim_inter_resource` | 拓扑设为 `direct` 重复第一例 | 资源键是 `PIM_INTER` 加设备号，端口腿为空 |
| 同上 | `test_relayed_transfer_books_upload_and_download` | 跑两算子小图，读 `run()` 返回值的 `ports` | 上传与下载字节各等于张量字节，忙碌时间等于两段链路时延加 100 纳秒，`links` 里字节只记一次 |
| 同上 | `test_four_transfers_serialize_on_the_port` | 同一台设备三颗 SMPU 同时向另一台设备交接，同时主机向该设备送入模型输入 | 端口忙碌时间等于四笔之和，且不超过总时延 |
| 同上 | `test_predictor_resource_keys_match_scheduler` | 对四种路由分别取调度器与 `dataset.py` 的资源键 | 两种取法逐项相等 |
| `../genesim/tests/sim/test_collective_edges.py` | `test_copy_covered_from_any_source_is_not_added` | 两个源 DPU，原图只有第二个源到目的的依赖 | 不补边 |
| 同上 | `test_copy_starts_from_the_producer_operator` | 源 DPU 上第一枚算子不是生产算子 | 补出的边从 `src_op_id` 指向目的 DPU 上的后继算子 |
| 同上 | `test_shard_gather_uploads_each_shard_once` | 两个分片的 `Shard` 到 `Replicate` 边 | 到中转算子的字节之和等于 `nbytes`，每个有后继算子的目的各下载 `nbytes` |
| 同上 | `test_shard_gather_drops_replaced_ir_edges` | 同上，原图带分片到消费算子的入边 | 这些入边不再出现在依赖里 |
| 同上 | `test_download_without_dependent_is_skipped` | 目的 DPU 上没有后继算子 | 不补边，`skipped_downloads` 加 1 |
| 同上 | `test_host_sourced_edge_adds_nothing` | `src_dpu_ids` 为空 | 依赖与字节都不变 |
| 同上 | 改写 `test_allgather_adds_cross_device_bytes`、删除 `test_relay_hangs_from_the_earliest_operator_on_the_dpu` | 夹具版本改 8 | 断言按新规则成立，其余用例不变 |
| `tests/test_hardware_profile.py` | `test_ceva_communication_parameters_declare_origin` | 读四份档案的 `parameter_sources`，取 `comm_config` 开头与拓扑开关的条目 | 每条都有 `origin`，拓扑开关的 `origin` 是 `customer` |
| `tests/test_placement_export.py` | `test_rope_tables_are_not_exported` | 导出带 RoPE 链的小图 | `collectives` 里没有源节点属于 RoPE 表的边 |
| 同上 | `test_collective_entry_carries_producer_and_bytes` | 导出带张量并行的小图 | `src_op_id` 等于对应 GEMM 的编号，`src_bytes` 之和等于 `nbytes` |
| 同上 | `test_both_export_entries_share_the_mapping_rule` | 带映射的方案与不带映射的方案各导出一次 | 前者两个入口都接受，后者在策略没用满核时两个入口都拒绝 |
| `tests/test_derive_closed_batch_vendor_table.py` | `test_decode_follows_layer_zero` | 用两层各三个算子的假表派生 | 第二层解码周期等于第一层对应位置的周期 |
| 同上 | `test_prefill_scales_linearly` | 同上 | 预填充周期是底表的 G 倍，形状是 `(256, G*256)` |
| `../genesim/tests/sim/test_closed_batch.py` | `test_merged_decode_passes_the_gate_with_a_group_table` | 组大小 2 的请求配解码形状为 2 行的档 | 形状门通过并选到 `decode` |
| 同上 | `test_single_row_table_rejects_a_merged_forward` | 同样的请求配 1 行的档 | 形状门报错，错误信息含运行行数 |

### 7.2 集成验证

- 小图对账：运行 `bash scripts/run_phase_bench.sh smallgraph`，三种配置逐项打印手推值与台账值，全部相等才算通过。  
- 7B 账本闭合：运行 `bash scripts/run_phase_bench.sh single`，读 `communication_metrics.json`，核对通信总字节 88,851,708、四个端口条目的字节数、没有 RoPE 边、没有承载字节的 `PIM_INTER` 条目；再把手推的单请求 TPOT 与仿真值比较，手推取一步解码的计算时间加 31 次交接各约 205 微秒加出口，偏差不超过 15%。  
- 基线闭合：运行 `commfree` 与 `baseline` 两个阶段后执行 `python scripts/harvest_phase_results.py`，四项不等式成立，差值与最忙端口的偏差在 15% 以内，超出时在模块文档里解释；通信免费泳道的总时延与 12-16 版的 1.26 秒相差不超过 5%，否则说明计算部分被改坏。  
- 张量并行对账：tp2c 泳道出数后，按模块文档里的手推算式核对每个端口的下载字节与被删除的 IR 入边。  
- 单颗参照与真多 batch：单颗参照泳道复跑后 TPOT 仍是 8.318 毫秒、TTFT 仍是 89.5 毫秒，TTFT 即从输入送入到返回第一个 token 的等待时延，允许 2% 的运行间差异；随后组大小 2 的泳道先出数，核对容量规划不超过 8 GB，再铺开到 4、8、16 与敏感性变体。  
- 回归：两仓定向回归在串行方式下全绿；机器空闲时两仓各跑一次全量回归，与改动前的失败清单比对，不新增失败。  

### 7.3 验收标准

　　验收按需求的功能点逐项对应。R1 以 4.2 的三个数验收，另加争用测试。R2 以产物里没有 RoPE 边与总字节减少 5,063,168 验收。R3 以多源多目的小图的边数、两颗 SMPU 张量并行小图的字节、tp2c 泳道的手推相等验收。R4 以档案与镜像 yaml 的 12 档数值逐档不变、四处链路描述与报告附录核对声明一致、拓扑来源为 `customer` 验收，数值不变以改动前后的 `git diff` 里 `links` 段只有说明文字变化为准。R5 以两仓定向回归全绿、小图与 7B 账本闭合验收。R6 以基线闭合关系成立、重跑清单全部出数验收。R7 以四条新泳道出数、容量不超限、最优组大小在两个系数下一致验收。R8 以失真旧值（157.5、103.4、130.01）清零、通信免费按来源判据验收（报告中新原始值16,288.88457 tok/s、聚合JSON摘要与新选中attempt路径可核对）与两份成稿通过校验验收。R9 以两个技能与新版报告一致并通过校验脚本验收。以下情形即使数字好看也不算通过：回归只在并行方式下通过；数字由人工抄写而不是来自聚合脚本；把仍按直连链路或带方向的独立资源算出的读数写进报告。

## 八、对需求文档的修正记录

1. 需求原文：R1 写“CEVA 下不再使用的直连链路删除或标明停用”。实测修正：只能标明停用。依据：模拟器 `tests/sim/test_config_loader.py` 的 `TestLinkPairingSemantics` 有四个用例、本仓 `tests/test_tune_calibration.py:512` 起的用例都按名字取 `PIM_Inter_Cluster`；`host_relay` 下运行时没有路径读它，`config_loader.py:2493` 起的运行校验也只在 `direct` 下要求这条链路。  
2. 需求原文：R3 写“源从源集合里配对选取”。实测修正：源取 IR 里生产该张量的算子所在的 DPU。依据：模拟器 IR 由 genesim 的解析器生成，张量只存在于生产算子与消费算子所在的 DPU，`src_dpu_ids` 里其余 DPU 在 IR 层面没有对应算子。  
3. 需求原文：R3 写“每个目的 DPU 下载的字节恰好等于一份完整副本”。实测修正：只对目的 DPU 上存在后继算子时下载，不存在时不下载并计入跳过计数。依据：输出头的分片聚合在张量并行泳道里只有流水段首台 DPU 有消费算子，其余 DPU 上没有可以挂依赖的算子，见 `placement_export.py:450` 的钉扎规则。  
4. 需求原文：R3 现状段写 tp16_pp2 的多源边“应当是流水段边界上 16 个源对 16 个目的……会重复补上 15 条边”。实测修正：这是读码推断，产物没有证实。该泳道的 110 条边全部是同一流水段内的分片聚合与主机分发，重复计费来自 IR 展开的按头入边与旧路径上传并存。依据：该泳道的版本 6 产物与 12-16 版台账。  
5. 需求原文：R7 写“预填充档先做一次对照再定取法”。实测修正：对照用现有数据即可完成，结论是线性合成。依据：第二节给出的 512 行档对 256 行档的周期比。  
6. 需求原文：第三章写 `tune/config.py:470-487` 与 `tune/steps.py:1087` 要允许挂厂商代价表。实测修正：这两处不需要改。依据：`validate_workload_bounds()` 只查整除与等长，拒绝发生在模拟器的形状门与选档。  
7. 需求原文：R2 写 RoPE 的两种做法由设计阶段决定。实测修正：定为只加载一次。依据：厂商参考 GML 把 cos 与 sin 当作解码层输入，模拟器 IR 的 ROPE 算子没有表输入。  
8. 需求原文：R5 写“让两个导出入口遵循同一条核映射规则”。实测修正：规则定为方案自带核映射时优先用它，否则才要求用满全部核。依据：`placement_export.py:1121` 已经这样做，只有 `scripts/export_pp_placement.py:279` 还在无条件核对。  
9. 需求原文：R8/R9 写两份成稿不得出现 16288.9 且技能搜索不命中 16288.9。实测修正：重跑后的通信免费原始吞吐 16,288.88457 tok/s 与旧值 16,288.92085 tok/s 不同，保留一位小数同为 16,288.9，且 R5.3 要求通信免费计算不变，故将 16288.9 从禁用字面量改为来源判据（新原始值、新 attempt 与聚合 JSON 摘要），保留 157.5、103.4、130.01 禁用。依据：2026-12-20 新旧选中 attempt 与台账核对。
10. 设计 4.8 原写 G 行包同时编译分析 decode 与 lm_head 两张图。复核修正：输出头不计入本厂商相位代价，G 行合批只导出解码层 0 图，输出头沿用底表映射；模拟器 IR 无输出投影消费路径，若将输出头计入需新增 IR 算子与全套重跑。依据：`model_ir.py` 与调度器无输出头消费路径，基线 1 行厂商链同样不含输出头。  

## 九、待确认事项

1. 张量并行泳道按哪种语义计费。本设计按图编译器的计划计费，即分片聚合后每台目的 DPU 都收一份完整副本，并删除被它取代的 IR 按头入边。另一种做法是把 IR 的按头入边当作这次聚合的实现，不再补集合边，通信量约小目的数倍。确认前按本设计实施，并在 tp2c 的手推结果里并列给出两种算法的字节数。  
2. 没有后继算子的目的 DPU 不下载，影响输出头那次聚合。若要按计划给这些 DPU 也排一次下载，需要给调度器增加不带依赖的端口占用事件。  
3. 跨设备传输的两端端口仍按整段时延计忙，源端口多算下载那段、目的端口多算上传那段。要精确需要把一次预留拆成两段事件，即表 4 里落选的形态丙。  
4. RoPE 表每颗 SMPU 多常驻 64 KB，内存规划没有计入。  
5. 预填充档按线性合成。组大小 2 时实测合计是线性的 0.91 倍，更大的组大小没有数据；线性合成只影响 TTFT 与端到端吞吐，不影响按解码阶段聚合吞吐选最优。  
6. 厂商编译器能否编译 G 行解码图尚未验证，先用组大小 2 走通；若不能编译，R7 需要重新裁决。  
7. 技能的对账脚本若按编译日志摘要核对每个档位，派生代价表的预填充档需要登记派生来源，实施时核对。  
8. 落选形态一句话记录。端口建模的乙会丢掉设备出入口与跨设备路由各自的条目，丙要改调度器核心事件；分片聚合的乙表达不了每个源只上传一份；RoPE 的乙会改动 `runtime/` 的执行计划；代价表的乙要改档位名白名单与装载校验。  
9. `tests/test_ir_cost_eval.py:697` 有同样的搜索路径写法，不在本需求的回归命令里，本次不改。  

　　2026-12-20 复核决定：第 1 项按图编译器计划计费并保留另一种算法对照；第 2 项按无后继不下载实施并登记 skipped_downloads；第 3 项保留两端整段计忙的保守近似，端口忙时上界多算约一条腿；第 4 项 RoPE 表 64 KB 常驻按现状记录；第 5 项预填充按线性合成并在三份报告披露；第 6 项已由标准帧轴 G 行图通过厂商整图编译与分析关闭；第 7 项由派生表 provenance.derivation 登记关闭；第 8 项落选形态已在报告说明；第 9 项不改。另：输出头不单独编译并按上述范围写入报告，新增的 layer、producer_op_map、skipped_rope_edges 字段在 5.2 登记。  

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |
|---|---|---|
| SMPU | CEVA 的一颗执行单元，本项目里与 DPU 同义 | 一 1.1 |
| DPU | 编译器与模拟器对一颗处理单元的叫法，与 SMPU 同义 | 一 1.1 |
| 甲方 | 委托方，即提出评测要求的客户 | 一 1.1 |
| 泳道 | 一条固定配置的评测任务 | 一 1.1 |
| 真多 batch | 多条等长请求合成一组、同一步一起解码 | 一 1.1 |
| 组大小 | 一组里合并的请求数，记为 G | 一 1.1 |
| 层间 hidden | 一层算完交给下一层的中间结果 | 一 1.1 |
| RoPE | transformer 的旋转位置编码，用到 cos 与 sin 两张常量表 | 一 1.1 |
| forward | 模型完整走一遍前向计算 | 一 1.1 |
| IR | 模拟器使用的算子级中间表示，由 genesim 的解析器从模型生成 | 二 |
| 逻辑键 | 一笔传输所属路由的编号，台账按它记账，经主机中转的设备内传输直接用本设备的端口键 | 二 |
| 资源键 | 一笔传输排队时占用的物理资源的编号 | 二 |
| 通信台账 | 模拟器落盘的 communication_metrics.json，记录字节与忙碌时间 | 二 |
| 忙碌时间 | 一条链路或一个端口被传输占用的时间 | 一 1.2 |
| CPU 编排算子 | 模拟器放在 CPU 上、负责收发模型输入与输出的虚拟算子 | 二 |
| 中转算子 | 补边时插在 CPU 上的虚拟算子，给上传与下载提供一个汇总落点 | 二 |
| 集合边 | 导出时记下的跨 DPU 分发或汇总记录 | 二 |
| 放置导出产物 | 图编译器交给模拟器的 JSON，记录算子放置与通信边 | 三 3.1 |
| 张量并行 | 把一层的权重矩阵切到多颗 SMPU 上一起算 | 二 |
| 厂商档位 | 代价表里按查询行数与 KV 槽数区分的一档编译形状 | 二 |
| 代价表 | 厂商链使用的逐算子周期数表，文件在 genesim 的 models 目录 | 二 |
| KV 缓存 | 存放历史 token 的 K 与 V 的内存区，按槽位编号 | 四 4.8 |
| 设备端口 | 每台 PIM 设备与主机之间的一对收发端口，由设备内 8 颗 SMPU 共享 | 一 1.2 |
| 半双工 | 同一时刻只能收或者发，收发共用同一个资源排队 | 四 4.1 |
| 端口腿 | 一笔传输在一个端口上的一次上传或下载 | 三 3.1 |
| GML | 厂商工具链的图层格式 | 二 |
| 小图对账 | 用两层的小模型走通导出与仿真，并把台账与手推值逐项比较 | 三 3.1 |
| 解码阶段聚合吞吐 | 一组每步产出的 token 数除以每步时延 | 四 4.7 |
| TPOT | 生成每个后续 token 的平均耗时 | 四 4.7 |
| TTFT | 从输入送入到返回第一个 token 的等待时延 | 七 7.2 |
| 技能 | ~/.claude/skills 下一组可复用的操作说明与脚本 | 一 1.2 |
| docx | Word 文档格式 | 一 1.3 |

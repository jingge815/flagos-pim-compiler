# 技术文档：Qwen3-32B 稠密模型的三仓全流程适配

> 文档编号：techdoc-qwen3-32b-20261210  
> 创建日期：2026-12-10  
> 关联文档：request-qwen3-32b-20261208、design-qwen3-32b-20261208、implement-qwen3-32b-20261208、review-qwen3-32b-20261209-round01、review-qwen3-32b-20261209-round02、review-qwen3-32b-20261209-round03  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、FlagTree（算子编译器）  
> 代码基线：flagos-pim-compiler `main@ce24616`（含未提交改动）；genesim `fjg-dev@20f4334`（含未提交改动）；FlagTree `develop@a53187033`（工作区干净）  
> 核心目标：同一套存算一体编译工具链在保持 llama2 7b 可用的前提下，走通 Qwen3-32B 稠密模型的图编译、算子编译与 genesim 仿真全流程，并让 llama2 7b 原有的功能仿真与性能评估支持面在 Qwen3-32B 上都有对应物  

路径约定：模拟器仓与算子编译器仓的路径分别以 `../genesim/` 与 `../flagOS-installers/FlagTree/` 开头，其余路径相对编译器仓根目录；仓库外的留证文件在 `../tmp/` 下。  

## 一、概述

### 1.1 背景与问题

　　本需求的核心目标是让同一套把大模型翻译给存算一体芯片的编译工具链，同时认得 Llama2 7B 和 Qwen3-32B 两个模型，存算一体指在存数据的位置直接做计算。现有工具链已经能对 Llama2 7B 走通三步，把模型翻译成计算图并切给多台设备，把每一步计算编译成设备程序，再用模拟器估算跑多快；它还能用 numpy 模拟设备计算并与单卡 PyTorch 逐元素比对，这种比对下文叫功能仿真。然而入口、文件名和一部分计算的行为只按 Llama2 7B 的结构写死，换成 Qwen3-32B 会算错或中途报错。原因有三个，都是结构上的差异，分别是每个注意力头的向量长度要写进配置文件去读、8 个键值头服务 64 个查询头而 Llama2 7B 两者都是 32、每层多出两个对每个头单独做的归一化即逐头归一化。本需求要求不另做一套 Qwen3 专用入口，llama2 仍是默认模型，新模型靠一个显式参数选择，Llama2 7B 的既有命令与产物保持原样。

### 1.2 方案摘要

　　围绕这个目标，总体采用让模型配置文件成为唯一结构来源的技术路线。图编译器 flagos-pim-compiler 负责按配置取结构参数、按查询头与键值头的对应关系计算注意力，并把 Qwen3-32B 切到 64 台设备。算子编译器 FlagTree 负责把每台设备上的矩阵形状编译成 pim mlir，pim mlir 是描述存算一体操作的中间表示文件。模拟器 genesim 负责生成图骨架并估算性能，图骨架是只含算子类型与形状的模型结构；两个编译器入口和模拟器的一键入口用参数 `--model qwen3-32b` 选用新模型，产物文件名与目录都由模型名拼出。最终两条核心目标都已达成，Llama2 7B 的命令与产物保持原样。

### 1.3 核心目标完成度

　　需求文档把原始需求拆成两条核心目标，编号 G1 与 G2；Llama2 7B 不回归是需求文档第四节的硬约束，一并列出。每条核心目标再按链路环节拆成三行，逐条状态、证据与差距见表 1。表中 token 指模型处理的一个词元，小配置指层数与宽度很小、但保留真实模型全部结构特征的模型，指纹指文件内容的 sha256 摘要，DPU 指存算一体的处理单元。表中写"复用已有验证"的证据都取自实施文档的留证，本文核对了它们与当前代码的适用性，出处见第六节。

<p align="center">表 1　核心目标完成度</p>  

| 编号 | 核心目标条目 | 状态 | 证据 | 差距或外部阻塞 |
|------|--------------|------|------|----------------|
| G1 | 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 稠密模型全流程 | 已完成 | 全流程与 `./run_all.sh --model qwen3-32b` 退出码都是 0，各完成 10 个请求，复用已有验证 | 两条含仿真的全量命令执行于评审修复之前；性能数字是模型预测值，未经厂商设备系数校正 |
| G1 之图编译 | 从配置取结构参数，把模型切到 64 台 DPU | 已完成 | 真模型每台权重字节与每 token 的 KV 字节等于手推值，三区无重叠，复用已有验证 | 无 |
| G1 之算子编译 | 全部本地分片形状都编出 pim mlir | 已完成 | 64 个形状实编通过；全流程里 25666 个算子都编出了 pim mlir，复用已有验证 | 无 |
| G1 之仿真 | genesim 读完精化后的图骨架并给出结论 | 已完成 | `completed_requests` 等于 10，容量装得下，复用已有验证 | 另附一份新请求序列的数字待用户拍板 U3 |
| G2 | 同时兼容 llama2 7b 与 Qwen3-32B，从功能仿真到性能评估 | 已完成 | 真模型用例 9 项、小配置用例 20 项、仿真冒烟 2 项都通过；31 行既有支持面都有对应物 | GML 导出与 CEVA 厂商链路、九项扩展能力没有纳入，待用户拍板 U1、U2 |
| G2 之功能仿真 | Qwen3-32B 与单卡 PyTorch 逐元素对齐 | 已完成 | 全模型整段前向的最大偏差 0.0852、平均 0.01221，8 步贪心解码一致，退回计数为空，复用已有验证 | KV 区比对用 Qwen3-32B 专用容差 `atol=0.24`，经用户批准 |
| G2 之性能评估 | Qwen3-32B 产出时延、吞吐与容量结论 | 已完成 | tp8_pp8 下全流程吞吐每秒 1.380 个 token，一键入口每秒 1.441 个 token，复用已有验证 | 设计 E7 的下界核对与跨模型比值解释没有落盘记录 |
| G2 之支持面 | llama2 原有入口在 Qwen3-32B 上都有对应物 | 已完成 | 需求文档的 31 行支持面清单逐行有证据，见 6.4 节 | 9 份同族配置在 8 台 DPU 上装不下 Qwen3-32B，只保证可加载 |
| 硬约束 | Llama2 7B 不回归 | 已完成 | 全量回归 48 通过、0 失败；快速回归 2786 通过、0 失败；12 项基线指纹 11 项相同、1 项只差源码摘要 | 不带方案的独立放置导出比改动前多出设备到物理核的对应字段，待用户追认 Q4 |

　　两条核心目标与一条硬约束都已完成，没有部分完成或未完成的条目。测试方面，本文复用最终代码上的三组回归结果，快速回归 2786 条、llama2 7B 全量 48 条、Qwen3-32B 真模型 9 条全部通过。本次在最终代码上重新执行了两个仿真冒烟，2 条通过，另做的 7 项只读核对结果都与留证一致。没有执行的只有流程图的渲染检查；另有一条端到端链没有用真实权重跑过，即独立导出的产物交给一键入口。当前遗留问题 33 条，详见第八节。

## 二、总体流程

### 2.1 总体流程图

　　上一章的两条核心目标要靠一条从模型配置到仿真结果的链路达成，链路上有五个环节与本次改动直接相关。首先，入口按显式参数 `--model qwen3-32b` 找到模型目录，图编译器从配置文件读出结构参数，把模型导出成计算图并切到 64 台 DPU，DPU 是存算一体的处理单元。推荐的切分策略是 tp8_pp8，切分策略规定每层权重怎么分给各台设备。tp8_pp8 表示段内 8 台分担同一层权重的计算、全模型分 8 个流水段，流水段是按层划分的一组设备。

　　图编译之后，放置导出把每台设备上的本地分片形状交给算子编译器 FlagTree 编译，本地分片形状是一台设备上实际拿到的矩阵形状。FlagTree 对每种形状产出 pim mlir，放置导出把切分与编译结果写成放置结果文件。成本精化再用这些编译产物给图骨架的每个算子填上成本。

　　最后，模拟器读取精化后的图骨架与冻结的请求序列，输出时延、吞吐与容量结论，请求序列下文叫 trace。图编译的结果另有一条验证支路，主机编排器把它写到 numpy 假后端上执行并与单卡 PyTorch 对拍，假后端是用 numpy 模拟设备内存与计算的环境。如图 1 所示，粗边框的五个节点是本次改造的环节，虚线边框的 FlagTree 没有改动。

```mermaid
flowchart LR
  C["模型配置文件<br/>config.json"] -.-> B
  A["显式模型入口<br/>--model qwen3-32b"]:::mod --> B["图编译<br/>读配置，按 tp8_pp8 切分"]:::mod
  B --> V["numpy 功能仿真<br/>与单卡 PyTorch 对拍"]
  B --> X["放置导出<br/>本地分片形状交给算子编译器"]:::mod
  X --> F["FlagTree 算子编译<br/>产出 pim mlir"]:::old
  F --> R["成本精化<br/>图骨架每个算子填上成本"]:::mod
  R --> S["genesim 仿真<br/>时延、吞吐与容量"]:::mod
  classDef mod stroke-width:3px
  classDef old stroke-dasharray: 5 5
```

<p align="center">图 1　Qwen3-32B 全流程与本次改造的环节</p>  

### 2.2 模块关系

　　上图里的五个环节分布在三个仓库里，算子编译器 FlagTree 没有改动，它只接收图编译器给出的本地分片形状。各模块的职责、改动类型与依赖关系见表 2。

<p align="center">表 2　模块关系</p>  

| 模块 | 职责 | 改动类型 | 依赖的模块 |
|------|------|----------|------------|
| 编译器仓 `contracts/`、`graph/`、`runtime/` | 结构参数、模型装载、注意力内核、切分规则、在图上预先切块 | 修改 | 无 |
| 编译器仓 `genesim_bridge/` | 模型目录、放置导出与核映射、成本精化的归一化宽度 | 修改 | `contracts/`、`graph/`、`runtime/` |
| 编译器仓 `scripts/` 的两个入口 | `--model` 参数、文件名派生、装载权重之前的校验 | 修改 | `genesim_bridge/`、genesim、FlagTree |
| 算子编译器仓 FlagTree | 按本地分片形状编译出 pim mlir | 未修改 | 无 |
| 模拟器仓 `../genesim/src/ir/` 与 `../genesim/src/scheduler/` | 图骨架加逐头归一化；张量并行展开认得新算子 | 修改 | 无 |
| 模拟器仓 `../genesim/scripts/export_fixed_pu_mapping.py` | 切分方案与容量核算 | 修改 | 无 |
| 模拟器仓 `../genesim/run_all.sh` 与 `../genesim/src/config_loader.py` | 一键入口的 `--model`；场景配置的精化 IR 与输出目录 | 修改 | FlagTree 成本精化、编译器仓的放置结果 |

## 三、核心原理

### 3.1 关键机制

　　为了同时服务两个模型，需要保证三件事，结构参数只来自模型配置文件，算子里按头数相等的假设改成读真实的对应关系，Qwen3 新增的归一化在编译、执行、内存规划和模拟器里有一致的表示。原有实现把 Llama2 7B 的结构写成公式和清单，在 Llama2 7B 上成立，在 Qwen3-32B 上不成立。总体采用配置驱动、把约定写明的方法，通过下面四个机制解决。

　　**配置文件作为唯一结构来源**旨在让 head_dim、模型类和模型目录不再靠公式或写死的名字得到，head_dim 是每个注意力头的向量长度。做法是收成三个函数。`head_dim_of` 读配置里的 head_dim 字段，没有才回退到隐层宽度除以头数；`load_causal_lm` 按配置的 `architectures` 选模型类，并按 fp16 装载，fp16 是一种 16 位浮点数；`model_dir_of` 按模型名取模型目录。这样两个推导点共用一份实现，测试可以钉住它，Llama2 7B 的配置里 head_dim 为空时结果仍是 128。在本项目中，它们位于 `contracts/compile_slots.py:13`、`runtime/compile.py:97` 与 `genesim_bridge/paths.py:117`。

　　**算子按对应关系而不是按位置计算**旨在让分组查询注意力在键值头少于查询头时也算对。做法是编译期把 KV 布局里已有的"每个键值头服务哪些查询头"写进注意力命令，KV 布局是注意力的键值缓存在各台设备上的存放方案。内核按这份列表逐个查询头计算，内核是设备上执行的一段程序；拼接算子只收到一段时按恒等拷贝写回，不再交给要求至少两段输入的算子编译器。一个键值头对应一个查询头时列表长度是 1，Llama2 7B 的行为不变。在本项目中，它们位于 `runtime/kernels.py:1267`、`runtime/kernels.py:1374` 与 `runtime/kernels.py:1157`。

　　**逐头归一化在全链路用同一份表示**旨在让 q_norm 与 k_norm 这两个新权重在每一站都被显式处理。图编译器把它们登记为 replicate 切分规则，即按名复制到所在流水段的每台设备；权重被线性层消费时报错，线性层就是矩阵乘层。模拟器的图骨架在每层 q、k 投影之后各加一个 RMSNORM 算子，q、k 投影是注意力里生成查询与键的矩阵乘层，RMSNorm 是按均方根归一化再乘权重的层。仿真的张量并行展开把这个算子当作整层算子，成本精化按算子自己的宽度给它计价。在本项目中，它们位于 `graph/strategy.py:21`、`../genesim/src/ir/model_ir.py:1546` 与 `../genesim/src/scheduler/gene_sim_scheduler.py:114`。

　　**入口按模型名派生产物并把校验前置**旨在让两个模型的产物互不覆盖、非法输入尽早失败。做法是编译器仓的两个入口脚本与模拟器仓的一键入口都加 `--model` 参数，文件名与目录由模型名拼出，缺省值仍是 llama2-7b。放置导出在装载 62GB 权重之前先核对两件事，一是切分策略合法，二是用满硬件 profile 的全部核，硬件 profile 是记录设备数、每核容量等参数的文件。导出时可以带切分方案文件，它由模拟器脚本生成；不带时导出器自己合成一份，并补出逻辑设备到物理核的映射。在本项目中，它们位于 `scripts/export_pp_placement.py:100`、`scripts/export_pp_placement.py:274` 与 `genesim_bridge/placement_export.py:1023`。

### 3.2 设计取舍

　　实现上面四个机制时做过若干取舍，都有设计文档或实施记录作依据，见表 3。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 模型入口 | 命名参数 `--model` | 自由路径参数；沿用环境变量 | 能约定产物命名；环境变量实测会把 Qwen3 写成 llama2 的文件名 |
| 分组查询的广播 | 广播留在主机，内核按对应关系计算 | 新增设备上的广播内核；改图去掉广播 | 只改内核；设备没有广播原语 |
| 装载精度 | 装载时转成 fp16 | 全链路补 bf16 | numpy 没有 bf16；截断真权重模型上对拍可行 |
| 逐头归一化在模拟器里的表示 | 每层加两个 RMSNORM 算子 | 不单列；并入相邻算子的成本 | 不新增算子类型，精化路径现成 |
| head_dim 的推导 | 一个函数两处调用 | 两个文件各改一行 | 两处不一致是这次故障的源头 |
| 推荐切分策略 | tp8_pp8 | tp4_pp16、tp2_pp32、tp1_pp64 | 键值头数允许的最宽张量并行，权重流量下界最小 |
| 独立导出缺核映射 | 导出器补映射，入口在装载前核对 | 入口直接拒绝并指向方案路径 | 设计的命令链要求独立导出的产物被一键入口直接消费 |
| 跨仓测试的导入隔离 | 夹具在每条用例后恢复 sys.path | 跨仓用例改成子进程 | 既有用例有同样写法，且不得改动 |
| Qwen3-32B 的 KV 区容差 | 另定专用容差 `atol=0.24` | 记为已知失败；只在前 51 层对拍；改残差链路精度 | 用户拍板选第三种 |

### 3.3 适用前提与边界

　　本方案的适用前提与边界如下。

- 前提：Qwen3-32B 要显式给流水段数，取 8、16、32 或 64；不满足时：在放置导出这一步非零退出，并提示合法取值。  
- 前提：只做稠密模型，权重按 fp16 装载，MoE、量化与训练不在范围内；不满足时：装载函数拒绝未登记的模型类。  
- 前提：CEVA 硬件 profile 下导出放置结果时，策略必须用满全部核；不满足时：在装载权重之前以非零码退出。  
- 前提：模拟器仿真只接受 head_dim 为 128 的配置；不满足时：仿真启动时报算子形状不一致。  
- 边界：GML 导出与 CEVA 厂商链路、九项扩展能力只保证基础路径，即单请求、单副本。  
- 边界：8 台 DPU 上装不下 Qwen3-32B，9 份同族配置只保证可以加载。  
- 边界：仿真结果是模型预测值，没有套用厂商设备系数。  

## 四、关键问题与解决方案

　　实现两条核心目标的阻碍可以归成四类，分别是结构参数与模型类的来源、Qwen3 新增的两类计算、切分与放置产物的约定、入口与产物的隔离，另有一个只在 64 层真模型上才暴露的数值问题。下面九条都来自设计文档、评审报告或实施记录，按对核心目标的阻碍程度排序。

### 4.1 结构参数按公式推导且模型类写死

　　本问题来源于设计文档 4.1 节与需求 R1，要让 Qwen3-32B 的每一步都建立在正确的形状上，需要从配置文件读到 head_dim 并装载正确的模型类。原有实现用隐层宽度除以头数推导，Qwen3-32B 得 80 而配置写的是 128，内存布局随即报"未对齐 head_dim=80"；装载点写死了 Llama 的模型类。本文把推导收成 `head_dim_of` 一个函数并在两处调用，新增 `load_causal_lm` 按配置选类。由于配置里的值被优先读取，而 Llama2 7B 的配置里该字段为空时回退到原算式，两个模型都得到正确结果。实现位于 `contracts/compile_slots.py:13` 与 `runtime/compile.py:97`，由 `tests/test_qwen3_small.py:367` 与 `tests/test_qwen3_small.py:336` 验证；反向对照 `tests/test_qwen3_small.py:532` 证明 head_dim 取成 24 或 80 时编译会报错。

### 4.2 分组查询注意力算错与单段拼接抛错

　　本问题来源于设计文档 4.2 节、4.3 节与需求 R2，需要注意力内核在 8 个键值头服务 64 个查询头时把每个查询头都算对。原有内核按键值头循环并用键值头下标取查询头，多余的查询头不会被计算；修复前小配置 prefill 的 logits 最大偏差是 1.4957。prefill 指一次处理整段输入的计算，logits 是模型对每个词的打分。另一处问题是张量并行下每台只持一段时，拼接内核把这一段交给要求至少两段的算子编译器，直接抛 `ValueError`。

　　本文让编译期的 `sdpa_kv_info` 给每个键值头条目带上它服务的查询头列表，内核按列表循环，拼接内核只收到一段时按恒等拷贝写回。由于对应关系本来就在 KV 布局里，内核不再依赖头数相等的假设；一段的拼接在数学上就是恒等，数值不变。实现位于 `runtime/kernels.py:1267`、`runtime/kernels.py:1374` 与 `runtime/kernels.py:1157`，由 `tests/test_kernels.py:324` 与 `tests/test_qwen3_small.py:453` 验证。

### 4.3 逐头归一化权重没有登记切分规则

　　本问题来源于设计文档 4.4 节与需求 R3，需要 q_norm 与 k_norm 的权重被明确复制到所在段的每台设备并计入内存规划。原有规则表只列 7 个投影与输出头，这两个权重落在默认分支里碰巧被复制，没有保证。本文给切分规则加 replicate 模式并按名登记，`PartitionPlan` 的合法模式同步扩展，线性层消费的权重遇到 replicate 时报错。由于规则的作用是把复制这件事写明并禁止误切，Llama2 7B 的放置结果不变。实现位于 `graph/strategy.py:21`、`graph/spec_prop.py:276` 与 `contracts/partition_plan.py:38`，由 `tests/test_qwen3_small.py:474` 与 `tests/test_strategy.py:255` 验证，内存台账由 `tests/test_qwen3_32b.py:357` 核对。

### 4.4 图层分块切出算子编译器编不出的块

　　本问题来源于设计文档 4.5 节与需求 R5，需要 decode 图里的每个线性层都能被 FlagTree 编译，decode 指逐个生成 token 的计算。原有图层分块只看高速缓存预算与 512 的块数上限，图层分块是图编译器把一个线性层在图上预先切成多个小块；Qwen3-32B 在张量并行不超过 2 时，k、v 投影被各切成 512 个 2 行块。FlagTree 要求输入、权重、输出三块缓冲的字节数都整除 64 字节的 DMA 对齐量，DMA 对齐要求数据块字节数是最小对齐量的整数倍，2 行块因此编不出。本文给 `_tile_plan` 加同一条约束，`compile_llama2` 的三处调用都传入对齐量；约束与算子编译器的判据相同，切不出的层就整块留给编译器自己选分块。实现位于 `graph/opt_passes.py:737` 与 `runtime/compile.py:317`，判据来自 `../flagOS-installers/FlagTree/lib/Dialect/TritonPIM/Transforms/TileToBudget.cpp:797`，由 `tests/test_opt_passes.py:2221` 与 `tests/test_qwen3_small.py:683` 验证。

### 4.5 切分策略受限与容量核算漏数

　　本问题来源于设计文档 4.6 节、需求 R4 与第 2 轮评审问题 5，需要把 Qwen3-32B 合法地切到 64 台设备，并让模拟器的容量预检不漏算。原有策略要求键值头数能被张量并行宽度整除，llama2 现行的 tp16_pp4 对它不合法。模拟器的容量核算只数第 0 层的权重，漏掉词嵌入、输出头与归一化；评审还查出非代表层的权重为 NaN 时结果被静默少算，NaN 是不是数的浮点值。64 台设备上合法的切分只有 tp8_pp8、tp4_pp16、tp2_pp32、tp1_pp64，设计推荐 tp8_pp8，放置导出在装载权重之前先按配置构造策略，不合法时带合法取值提示退出。容量核算改为把三笔权重按归属加到首段与末段并取最重的一段，图上每份权重都先过数值校验；实现位于 `scripts/export_pp_placement.py:100` 与 `../genesim/scripts/export_fixed_pu_mapping.py:216`，由 `tests/test_strategy.py:352` 与 `../genesim/tests/sim/test_export_fixed_pu_mapping.py:524` 验证。

### 4.6 模拟器不认逐头归一化

　　本问题来源于设计文档 4.7 节与需求 R6，需要模拟器的图骨架、张量并行展开与成本精化都认得 q_norm 与 k_norm。原有图骨架按固定的 Llama 结构生成，没有这两个算子，成本精化对归一化固定用隐层宽度当列数。补上算子之后还有一处阻拦，仿真的张量并行展开只认逐头算子与四种只搬运数据的视图算子，遇到别的算子就在启动时报"既没有 q_head_id 也不是整层视图算子"。张量并行展开是仿真开始前把一层里切给多台设备的投影在图上展开成每台一份。

　　本文在模型类型为 qwen3 时每层加两个 RMSNORM 算子，把整层算子集合提成模块级常量并加入 RMSNORM，归一化的列数改取算子自己的输入宽度。由于 Llama2 的图里这个位置不出现 RMSNORM、归一化宽度都等于隐层宽度，它的图骨架指纹与精化结果不变；实现位于 `../genesim/src/ir/model_ir.py:1546`、`../genesim/src/scheduler/gene_sim_scheduler.py:114` 与 `genesim_bridge/cost_extractor.py:82`，由 `../genesim/tests/sim/test_model_ir.py:1120` 与 `../genesim/tests/sim/test_compiler_placement.py:6550` 验证。

### 4.7 独立放置导出的产物缺核映射

　　本问题来源于第 2 轮评审问题 1、第 3 轮评审问题 3 与实施记录 I18、I24，需要设计文档 7.2 节的命令链一次走通，即独立导出的放置结果能被 `./run_all.sh --model qwen3-32b` 的精化直接消费。第 2 轮评审查出，不带方案的导出合成的方案不带逻辑设备到物理核的映射，而 CEVA 的精化与仿真启动前的严格校验都把它当硬前提，错误被推迟到精化才暴露。第 2 轮修复把补映射与核对用满核放在同一个函数里，入口却只在需要补映射时才调用它，带映射而没用满核的方案要到装载完 62GB 权重之后才失败。

　　本文新增 `ceva_dpu_to_cluster`，CEVA 硬件 profile 下第 k 台 DPU 落在第 k 个核，与模拟器脚本生成的整核方案同一规则，整核方案指用满机器全部核的切分方案。入口对全部 CEVA 导出在装载权重之前做同一项核对；导出函数里的核对保留为无条件，因为仓内的调优器直接调用它，调优器是自动搜索切分与执行参数的那套脚本。实现位于 `genesim_bridge/placement_export.py:1023` 与 `scripts/export_pp_placement.py:274`，由 `tests/test_placement_export.py:1823` 与 `tests/test_export_pp_placement_budget.py:169` 验证。

### 4.8 入口写死 llama2 导致产物互相覆盖

　　本问题来源于设计文档 4.8 节、4.9 节、需求 R7 与实施记录 I12，需要两个模型的产物文件名与目录互不覆盖，llama2 的默认命令逐项不变。原有全流程入口与 `../genesim/run_all.sh` 把图骨架、精化产物和 trace 的文件名写死为 `llama2_7b`，把模型目录指向 Qwen3 再跑就会覆盖 llama2 的图骨架。实施中还发现模拟器的基础配置写死了 llama2 的放置与轨迹，Qwen3 仿真启动即报编译产物的计算类型与算子不符。本文给三个入口加 `--model`，文件名与目录由模型名拼出，`../genesim/run_all.sh` 发现模型目录与模型名不符时拒绝运行，非默认模型一律覆盖场景配置里的放置与轨迹，仿真输出指到带模型名的目录。实现位于 `scripts/run_full_pipeline.py:2596`、`scripts/export_pp_placement.py:143` 与 `../genesim/run_all.sh:41`，由 `tests/test_run_full_pipeline_phase.py:942` 验证；产物隔离由仿真冒烟用例断言共享目录没有被改写。

### 4.9 真模型末层 KV 区超出原容差

　　本问题来源于实施记录 I14 与待确认事项 Q8，需要真模型用例的 KV 区比对在 64 层上成立，KV 区是设备上存放注意力键值缓存的内存。按 llama2 现行的容差 `allclose(rtol=2e-2, atol=3e-2)` 实测不成立，末层 V 区最大偏差 0.2544。排查表明不是代码缺陷，进入第 63 层的残差流最大绝对值达 17,610，残差流是各层输出累加形成的主干数值，而 fp16 在这个量级上的最小间隔是 16。两套 fp16 实现各自舍入，到末层被 v 投影的相消放大；PyTorch 自身的 fp16 对 fp32 在末层同样超出原容差，偏差是 0.2342。

　　实施按需求 R8 没有自行放宽，记入待确认事项；用户拍板后只把这一条用例的 K、V 两处改用 Qwen3-32B 专用容差 `allclose(rtol=2e-2, atol=0.24)`，其余用例与 llama2 的容差不变。实现位于 `tests/test_qwen3_32b.py:321`；在探针数据上重放时头号错开一位则 48 个瓦片全部不通过，用例仍有分辨力。

## 五、改动说明

### 5.1 改动总览

　　第四章的九个问题落在三个仓库里，改动全部保持未提交，本次共新增 11 个文件、修改 36 个文件、删除 0 个文件。编译器仓已跟踪文件增加 1437 行、删除 100 行，其中流程日志 `docs/decisions.tsv` 占 37 行，不计入代码改动。代码与测试净增加 1400 行、删除 100 行，另新增 2 个测试文件共 1454 行；实施文档记录的流程日志是 36 行，多出的 1 行是流程在 2026-12-10 02:04 追加的。模拟器仓已跟踪文件增加 688 行、删除 50 行，另新增 9 份配置共 772 行；算子编译器仓 FlagTree 没有改动。核心改动集中在编译器仓的结构参数、注意力内核、两个入口脚本与放置导出，以及模拟器仓的图骨架、容量核算与一键入口。

### 5.2 文件改动清单

　　全部改动文件分三张表列出，增删行数取自 `git diff --numstat`。编译器仓的源码、脚本与配置见表 4，测试文件见表 5，模拟器仓的全部改动见表 6。

<p align="center">表 4　编译器仓源码、脚本与配置的改动</p>  

| 文件路径 | 改动类型 | 增删行 | 改动内容 | 对应需求 |
|----------|----------|--------|----------|----------|
| `contracts/compile_slots.py` | 修改 | +6 / −1 | 新增 `head_dim_of`，`from_config` 改调它 | R1 |
| `contracts/partition_plan.py` | 修改 | +3 / −3 | 切分模式加 replicate | R3 |
| `genesim_bridge/cost_extractor.py` | 修改 | +3 / −0 | 归一化按算子输入宽度发 IR | R6 |
| `genesim_bridge/op_classify.py` | 修改 | +12 / −4 | `_normalize_ir` 加 `width`，RMSNORM 配方收宽度 | R6 |
| `genesim_bridge/paths.py` | 修改 | +24 / −0 | 新增 Qwen3 模型目录、`MODEL_NAMES`、`model_dir_of` | R1 |
| `genesim_bridge/placement_export.py` | 修改 | +29 / −3 | 新增 `ceva_dpu_to_cluster`，导出时补核映射 | 评审 R2-1、R3-3 |
| `graph/opt_passes.py` | 修改 | +16 / −7 | 三个函数加 `dma_align` | R5 |
| `graph/spec_prop.py` | 修改 | +2 / −0 | 线性层消费 replicate 权重时报错 | R3 |
| `graph/strategy.py` | 修改 | +6 / −4 | 规则表加两条 replicate | R3 |
| `paths.json` | 修改 | +1 / −0 | 增加 `qwen3_32b_model_dir` | R1 |
| `pytest.ini` | 修改 | +4 / −1 | 登记 `qwen3_32b` 标记并默认排除 | R8 |
| `runtime/compile.py` | 修改 | +25 / −4 | 新增 `load_causal_lm`；调 `head_dim_of`；传 `dma_align` | R1、R5 |
| `runtime/kernels.py` | 修改 | +35 / −22 | 注意力按 `q_heads` 循环；单段拼接直接写回 | R2 |
| `scripts/export_pp_placement.py` | 修改 | +84 / −34 | `--model`；装载前校验策略与用满核；文件名前缀 | R4、R7 |
| `scripts/run_full_pipeline.py` | 修改 | +42 / −15 | `--model`；文件名与目录随模型名 | R7 |
| `docs/decisions.tsv` | 修改 | +37 / −0 | 流程决策日志，不是代码 | 流程记录 |

<p align="center">表 5　编译器仓测试文件的改动</p>  

| 文件路径 | 改动类型 | 增删行 | 改动内容 | 对应需求 |
|----------|----------|--------|----------|----------|
| `tests/test_qwen3_small.py` | 新增 | 983 行 | 小配置用例 19 项，另加 1 条收集检查 | R1 到 R5、R9 |
| `tests/test_qwen3_32b.py` | 新增 | 471 行 | 真模型用例 7 个，参数化后 9 项 | R8 |
| `tests/conftest.py` | 修改 | +17 / −0 | 用例结束后恢复 sys.path 的夹具 | 评审 R3-1 |
| `tests/test_batch_sweep_report.py` | 修改 | +1 / −1 | 既有用例的打桩目标改为 `model_dir_of` | 评审 R2-3 |
| `tests/test_export_pp_placement_budget.py` | 修改 | +155 / −0 | 7 个新用例 | R4、R7；评审 R2-1、R3-3 |
| `tests/test_genesim_bridge.py` | 修改 | +91 / −0 | 4 个新用例函数，参数化后 6 项 | R6、R9 |
| `tests/test_genesim_simulation.py` | 修改 | +144 / −0 | 2 个带 `slow` 标记的仿真冒烟 | R9 |
| `tests/test_kernels.py` | 修改 | +170 / −1 | 5 个新用例；手工构造的命令补 `q_heads` | R2 |
| `tests/test_opt_passes.py` | 修改 | +25 / −0 | 1 个新用例 | R5 |
| `tests/test_paths.py` | 修改 | +23 / −0 | 1 个新用例 | R1 |
| `tests/test_placement_export.py` | 修改 | +147 / −0 | 3 个新用例 | 评审 R2-1、R3-1、R3-3 |
| `tests/test_pytest_report.py` | 修改 | +34 / −0 | 1 个新用例 | 评审 R3-1 |
| `tests/test_run_full_pipeline_phase.py` | 修改 | +179 / −0 | `TestModelSwitch` 的 5 个新用例 | R7 |
| `tests/test_strategy.py` | 修改 | +122 / −0 | 5 个新用例 | R3、R9 |

<p align="center">表 6　模拟器仓的改动</p>  

| 文件路径 | 改动类型 | 增删行 | 改动内容 | 对应需求 |
|----------|----------|--------|----------|----------|
| `../genesim/run_all.sh` | 修改 | +102 / −23 | `--model` 与 `GENESIM_MODEL`；文件名随模型名；核对模型目录 | R7 |
| `../genesim/scripts/export_fixed_pu_mapping.py` | 修改 | +75 / −19 | 返回最重一段，含词嵌入、输出头、末层归一化；逐项数值校验 | R4；评审 R2-5 |
| `../genesim/src/config_loader.py` | 修改 | +15 / −0 | `write_scenario_conf` 加三个可选参数 | R7 |
| `../genesim/src/ir/model_ir.py` | 修改 | +47 / −2 | qwen3 每层在 q、k 投影后各加一个 RMSNORM | R6 |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | +10 / −5 | 模块级常量 `ATTENTION_LAYER_WIDE_TYPES`，含 RMSNORM | R6 |
| `../genesim/tests/sim/test_compiler_placement.py` | 修改 | +84 / −0 | 1 个新用例，含反向对照 | R6 |
| `../genesim/tests/sim/test_config_loader.py` | 修改 | +117 / −0 | 3 个新用例 | R7、R9 |
| `../genesim/tests/sim/test_export_fixed_pu_mapping.py` | 修改 | +126 / −1 | 2 个新用例，另加一行导入 | R4；评审 R2-5 |
| `../genesim/tests/sim/test_model_ir.py` | 修改 | +112 / −0 | 1 个新用例 | R6 |
| `../genesim/conf/sim_qwen3_32b_flagtree.yaml` | 新增 | 70 行 | 同族配置，输出目录带模型名 | R9 |
| `../genesim/conf/sim_qwen3_32b_pimir.yaml` | 新增 | 70 行 | 同族配置，输出目录带模型名 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp.yaml` | 新增 | 97 行 | 同族配置，带 tp1_pp8 的放置 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp1pp8_globalcost.yaml` | 新增 | 88 行 | 同族配置，不带放置的全局成本 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp2pp4.yaml` | 新增 | 95 行 | 同族配置，带 tp2_pp4 的放置 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp2pp4_ab_global.yaml` | 新增 | 88 行 | 同族配置，A/B 对照的全局成本 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp2pp4_globalcost.yaml` | 新增 | 90 行 | 同族配置，不带放置的全局成本 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp4pp2_globalcost.yaml` | 新增 | 86 行 | 同族配置，不带放置的全局成本 | R9 |
| `../genesim/conf/sim_qwen3_32b_pp_tp8pp1_globalcost.yaml` | 新增 | 88 行 | 同族配置，不带放置的全局成本 | R9 |

### 5.3 核心函数清单

　　上一节列出的源码改动可以由十个函数或类概括，理解本次改动所需的函数见表 7。

<p align="center">表 7　核心函数清单</p>  

| 函数或类 | 位置 | 改动类型 | 作用 | 调用方 |
|----------|------|----------|------|--------|
| `head_dim_of()` | `contracts/compile_slots.py:13` | 新增 | 读配置里的 head_dim，没有才用隐层宽度除以头数 | `compile_llama2()`、`CompileSlots.from_config()` |
| `load_causal_lm()` | `runtime/compile.py:97` | 新增 | 按 `architectures` 选模型类，按 fp16 装载 | 放置导出入口的 `main()`、测试夹具 |
| `model_dir_of()` | `genesim_bridge/paths.py:117` | 新增 | 按模型名取模型目录，未登记的名字报错 | 两个入口脚本的 `main()` |
| `sdpa_kv_info()` 与 `sdpa_kernel()` | `runtime/kernels.py:1242`、`runtime/kernels.py:1341` | 修改 | 命令的每个键值头条目带 `q_heads`，内核按它循环 | `compile_llama2()`；主机编排器执行注意力命令 |
| `concat_kernel()` | `runtime/kernels.py:1148` | 修改 | 只收到一段时按恒等拷贝写回 | 主机编排器执行拼接命令 |
| `_tile_plan()` | `graph/opt_passes.py:678` | 修改 | 分块搜索加 DMA 对齐约束 | `tile_graph()`，再经 `optimize_graph()` 被 `compile_llama2()` 调用 |
| `build_strategy()` | `scripts/export_pp_placement.py:100` | 新增 | 装载前构造策略，不合法时带合法取值退出 | 放置导出入口的 `main()` |
| `ceva_dpu_to_cluster()` | `genesim_bridge/placement_export.py:1023` | 新增 | CEVA 下补出核映射，没用满核时拒绝 | `export_placement_for_strategy()`、放置导出入口的 `main()` |
| `_per_stage_weight_bytes()` | `../genesim/scripts/export_fixed_pu_mapping.py:216` | 修改 | 返回最重一段的权重字节 | `build_mapping()` |
| `build_from_hf_config()` | `../genesim/src/ir/model_ir.py:1209` | 修改 | qwen3 每层加两个 RMSNORM 算子 | `../genesim/scripts/model_parser.py`、预测器的数据采集 |

### 5.4 数据结构与接口变更

　　为了统一结构参数与模型目录的出处，需要三个小接口。此前 head_dim 在两个文件里各算一次，模型类写死在导出脚本里，模型目录只有 llama2 一项，Qwen3-32B 既读不到正确的 head_dim，也找不到权重。因此新增下面三个接口，代码只保留关键行。

```python
# contracts/compile_slots.py
def head_dim_of(config) -> int:
    """每个注意力头的向量长度：config 写了 head_dim 就用它，没写才用 hidden 除以头数。"""
    return int(getattr(config, "head_dim", 0) or config.hidden_size // config.num_attention_heads)

# runtime/compile.py
def load_causal_lm(model_dir, *, dtype=torch.float16):
    classes = {"LlamaForCausalLM": LlamaForCausalLM, "Qwen3ForCausalLM": Qwen3ForCausalLM}
    architecture = (AutoConfig.from_pretrained(model_dir).architectures or [None])[0]
    if architecture not in classes:
        raise ValueError(...)    # 未登记的模型类
    return classes[architecture].from_pretrained(model_dir, dtype=dtype).eval()

# genesim_bridge/paths.py
MODEL_NAMES = {
    "llama2-7b": "llama2_7b_model_dir",
    "qwen3-32b": "qwen3_32b_model_dir",
}

def model_dir_of(name: str) -> Path:
    if name not in MODEL_NAMES:
        raise ValueError(f"未登记的模型名 {name!r}，可选值：{sorted(MODEL_NAMES)}")
    return _resolve(MODEL_NAMES[name])
```

　　`head_dim_of` 在配置里没有该字段时回退到原算式，所以 Llama2 7B 的结果不变。`model_dir_of` 遇到未登记的模型名直接抛 `ValueError`，三个入口的 `--model` 只接受登记过的名字；不带参数时行为与改动前相同。

　　为了让 q_norm 与 k_norm 的权重被显式复制，需要切分规则能表达复制这种切法。此前规则只有按列切与按行切两种模式，这两个权重落在默认分支里，结果对但没有保证。因此给规则表加两条 replicate，并把合法模式从两种扩成三种。

```python
# graph/strategy.py
LLAMA_WEIGHT_RULES = (..., ("lm_head.weight", "col"),
                      ("q_norm.weight", "replicate"), ("k_norm.weight", "replicate"))
# contracts/partition_plan.py
_VALID_MODES = ("col", "row", "replicate")
# graph/spec_prop.py
if mode == "replicate":
    raise ValueError(f"权重 {node.target} 登记为 replicate，不能被 linear 消费")
```

　　原有的 8 条规则一字未改。replicate 被线性层消费时会报错，避免把只有 head_dim 宽的缩放权重当成行切权重切开；内存规划不用改，它按名收全部常驻权重。

　　为了让注意力内核知道每个键值头服务哪些查询头，需要在编译期把这份对应关系写进命令。此前命令里每个键值头条目只记自己的设备、偏移与行号，内核只能按键值头下标去取查询头。因此给每个条目增加 `q_heads` 一项，它是查询头编号的列表，内核改按它循环。

```python
# runtime/kernels.py，sdpa_kv_info 给每个键值头条目增加一项
"q_heads": [int(h) for h in spec.q_heads_by_kv[head]],
# runtime/kernels.py，sdpa_kernel
kv_groups = [(entry, [h for h in entry["q_heads"] if h < num_heads])
             for entry in info["heads"]]
for q_head in q_heads:
    scores = matmul(k_hist, q[b, q_head, t][:, None]).reshape(-1)
```

　　一个键值头对应一个查询头时列表长度是 1，行为与改动前完全一致。`q_heads` 是必填项，手工构造命令的既有用例补上了这一项，这是本次唯一的不兼容变更。

　　注意力内核所在的文件里还有一处相关改动，拼接内核只收到一段时不再交给编译器，直接把这一段写回。

```python
# runtime/kernels.py，concat_kernel
if len(tensors) == 1:
    # 对齐拼接时这台只持有一段：拼接是恒等拷贝，编译契约要求至少两段。
    _write_result(hal, dpu_id, cmd, tensors[0])
    return
```

　　只有一段的拼接在数学上就是恒等，数值不变。这条命令也不记入内核路由的统计，内核路由记录每个算子走的是编译内核还是 numpy 实现。

　　为了让图上切出的块都能被算子编译器编出，需要把它的对齐要求传进分块搜索。此前 `_tile_plan` 只看高速缓存预算与块数上限，会切出 2 行块。因此给 `_tile_plan`、`tile_graph` 与 `optimize_graph` 加参数 `dma_align`。

```python
# graph/opt_passes.py
def _tile_plan(node, budget: int, tp_width: int, dma_align: int = 0):
    ...
    if dma_align and (
            (m * k * eb) % dma_align
            or (n * k * eb) % dma_align
            or (m * n * eb) % dma_align):
        continue
```

　　默认值 0 表示不约束，直接调用 `optimize_graph` 的既有代码行为不变。`compile_llama2` 的三处调用都传硬件 profile 里的 64。

　　为了让模拟器的图骨架与真实计算一致，需要表达逐头归一化。此前图骨架按固定的 Llama 结构生成，q、k 投影之后直接进视图算子。因此在模型类型为 qwen3 时每层加两个 RMSNORM 算子，并让下游的视图算子改以它们为源。

```python
# ../genesim/src/ir/model_ir.py，build_from_hf_config 的每层循环里
norm_after = {q_proj_id: q_proj_id, k_proj_id: k_proj_id}
if model_type == "qwen3":
    for name, src_id, width in (
            ("q_norm", q_proj_id, q_size),
            ("k_norm", k_proj_id, kv_size)):
        norm_after[src_id] = add_op(
            op_type="RMSNORM",
            input_shapes=[("Tq", width)], output_shapes=[("Tq", width)],
            ...)
        # 另加两条权重依赖，tensor_id 是 layer.<层号>.q_norm.weight 与 layer.<层号>.k_norm.weight
```

　　形状取二维，原因是模拟器提取行宽只认二维，而归一化的代价按元素个数计，与逐头计算相同。每条权重依赖记 head_dim 乘 2 字节的常驻量；模型类型不是 qwen3 时一个算子都不加。

　　图骨架多了算子之后，仿真启动前的张量并行展开也要认得它。此前展开逻辑只认逐头算子与四种视图算子，遇到别的算子就报错，而这个集合是函数里的局部变量，用例改不到。因此把它提成模块级常量并加入 RMSNORM。

```python
# ../genesim/src/scheduler/gene_sim_scheduler.py
ATTENTION_LAYER_WIDE_TYPES = frozenset({
    "SPLIT", "CONCAT", "TRANSPOSE", "RESHAPE", "RMSNORM",
})
```

　　Llama2 的图里这个位置不出现 RMSNORM，展开结果不变。用例把 RMSNORM 从常量里拿掉，就能复现那句报错。

　　为了让 Qwen3 的仿真不覆盖 llama2 的产物，场景配置要能改写精化 IR 与两个输出目录。此前 `write_scenario_conf` 只能覆盖放置文件与轨迹两项。因此增加三个可选参数。

```python
# ../genesim/src/config_loader.py
def write_scenario_conf(
    profile_path, *,
    placement=None, trace=None,
    ir_path=None,               # 新增：仿真要加载的精化 IR，字节进场景摘要
    results_dir=None,           # 新增：仿真输出目录，不进摘要
    pim_traces_dir=None,        # 新增：轨迹输出目录，不进摘要
    out_dir=None, genesim_root=None,
) -> Path:
```

　　三个新参数都不传时派生出的配置与从前逐字节相同。`../genesim/run_all.sh` 只在模型不是 llama2-7b 时传入它们。

　　为了让不带方案的放置导出也能产出可被消费的放置结果，需要由导出器补出核映射。此前映射只有模拟器脚本生成的切分方案文件这一个来源，不带方案的导出要到精化阶段才被拒绝。因此新增 `ceva_dpu_to_cluster`。

```python
# genesim_bridge/placement_export.py
def ceva_dpu_to_cluster(profile, strategy) -> tuple[tuple[int, int], ...] | None:
    if profile is None or profile.pim_type != "CEVA-NPM":
        return None
    physical = strategy.total_dpus
    if physical != profile.total_clusters:
        raise ValueError(...)    # 没用满全部核
    return tuple(
        divmod(dpu_id, profile.clusters_per_device) for dpu_id in range(physical))
```

　　返回值是按 DPU 编号排序的一对一映射，非 CEVA 的硬件 profile 下返回空。导出函数无条件调用它并把映射写进合成方案；放置导出入口在装载权重之前也调用一次，策略没用满全部核时以非零码退出。

　　命令行与测试标记的变更列在下面。

- 三个入口加 `--model {llama2-7b,qwen3-32b}`，缺省 llama2-7b；`./run_all.sh --model` 之外另认环境变量 `GENESIM_MODEL`。  
- Qwen3-32B 的全流程日志目录缺省是 `test-results/full-pipeline-qwen3-32b`，仿真结果副本目录是 `/tmp/full_pipeline_pimir_qwen3_32b`；一键入口的仿真输出是 `../genesim/results/qwen3_32b/` 与 `../genesim/pim_traces/qwen3_32b/`。  
- pytest 新增标记 `qwen3_32b`，含义是装载 62GB 真实权重的用例，默认回归不选中。  
- 不兼容变更只有一处，手工构造的注意力命令必须带 `q_heads`。  

## 六、验证

　　第五章的改动是否正确，要靠分层验证来证明。本章先说明验证环境与证据标注的约定，再逐项列出命令、结果与证据状态，然后对照需求文档的验收标准和既有的 31 行支持面清单，最后汇总三轮评审的问题与修复状态。

### 6.1 验证环境

代码基线：flagos-pim-compiler `main@ce24616` 加未提交改动；genesim `fjg-dev@20f4334` 加未提交改动；FlagTree `develop@a53187033`，工作区干净。  
运行环境：Linux，Python 3.10.20，torch 2.9.1+cpu，transformers 4.57.6，没有 GPU；模型目录 `/data2/pengcheng-models/models/Qwen3-32B` 只读。  
本次实际验证：撰写本文时执行的命令，结果取自本次的输出。  
复用已有验证：实施或评审阶段已经执行并留证的命令，本文核对了代码基线与适用性，没有重新执行。  
仅核对实现但未执行：只读了代码或文档，没有对应的运行结果，不能当作通过。  

　　复用的证据为什么仍然适用，有两点依据。第一，编译器仓源码与测试的最后修改时间是 2026-12-09 23:59:53，模拟器仓是 2026-12-09 17:10:04，而最终代码上的三组回归都晚于这两个时间，见表 8。第二，两条含仿真的全量命令执行于评审修复之前，修复在源码上只动了三处，分别是放置导出的入口脚本与导出函数、全流程入口脚本里删掉的一个导入、模拟器仓切分方案脚本的数值校验。其余改动都是测试与测试夹具。本文把最终代码上前一轮接线检查产出的图骨架、方案、放置用的 IR 与精化 IR，同留档全量运行的对应文件逐一比较；两个模型的这些文件都逐字节相同，放置文件只有源码摘要与输入路径两处不同，所以仿真证据仍然适用。

　　算子编译器 FlagTree 的源码仓没有改动，编译用的是已安装的工具链，`triton-opt` 构建于 2026-11-13，仿真产出的运行清单记录了各工具的 sha256，sha256 是文件内容指纹。需求文档把已装的 flagtree 包记为 0.6.0+git0d7273ba，那是 FlagTree 安装目录自带环境里的包。编译器所用 PyTorch 环境里的包，本次实测是 0.6.0+gitbf4504c7，安装于 2026-10-27。两处安装都早于本需求开始，不影响证据的适用性。

### 6.2 验证命令与结果

　　为了验证两条核心目标，本文采用四层组合。首先用三组回归确认既有功能未受影响，并覆盖本次新增的用例；然后核对真模型与仿真冒烟这两类针对性证据。其次用只读核对确认留档产物没有被改写、运行清单与磁盘一致；最后用端到端命令的退出码与产物确认 Qwen3-32B 的全流程确实走通。测试命令与只读核对见表 8，端到端命令见表 9，表里的"复现命令 N"指本节后面代码块里的第 N 条。

<p align="center">表 8　测试命令与只读核对</p>  

| 验证项 | 命令或方法 | 结果 | 结论 | 证据状态与来源 |
|--------|------------|------|------|----------------|
| 编译器仓快速回归 | 复现命令 1 | 2786 通过、0 失败、9 跳过，206.83 秒 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-quick-regression.log`；2026-12-10 00:09:52 至 00:13:19，晚于源码最后修改时间 |
| llama2 7B 全量回归 | 复现命令 2 | 48 通过、0 失败，3089.92 秒 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-llama2_tests.log`；2026-12-10 01:02:40 至 01:54:10 |
| Qwen3-32B 真模型用例 | 复现命令 3 | 9 通过、0 失败，1936.06 秒 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-qwen3_32b_tests.log`；2026-12-10 00:30:18 至 01:02:39 |
| Qwen3 仿真冒烟 | 复现命令 4 | 2 通过、0 失败，1078.07 秒 | 通过 | 本次实际验证；2026-12-10 02:20:48 至 02:38:47，最终代码；`../tmp/techdoc-qwen3-32b-verify/sim-smoke-techdoc.log`。此前一次是复用已有验证，2 通过，1214 秒，`../tmp/qwen3-impl-logs/closing-qwen3_sim_smoke.log` |
| 模拟器仓单元测试 | 复现命令 5 | 52 个仿真器测试文件与 7 个预测器测试文件全部通过，88 秒 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r02-genesim-test.log`；2026-12-09 17:36:10 至 17:37:38，晚于模拟器仓源码最后修改时间 |
| 默认回归不含真模型用例 | 只读核对命令 1 与 2 | 默认选中 2795 项，真模型 9 项，交集 0 行 | 通过 | 本次实际验证；2026-12-10 02:20；输出在 `../tmp/techdoc-qwen3-32b-verify/` |
| 只读模型目录未被改动 | 只读核对命令 3 | 84 个文件，摘要以 fd5b6c6b94a81a66 开头 | 通过 | 本次实际验证；2026-12-10 02:48；与需求文档记录相同 |
| 三仓没有新提交 | 只读核对命令 4 | 最新提交是 ce24616、20f4334、a53187033；FlagTree 工作区为空 | 通过 | 本次实际验证；2026-12-10 02:48 |
| 共享产物未被改写 | 只读核对命令 5 | 21 个产物的指纹与第 3 轮修复收尾后的记录逐项相同 | 通过 | 本次实际验证；2026-12-10 02:48，在仿真冒烟重跑之后；对照 `../tmp/qwen3-impl-logs/r03/fingerprints-after-r03.txt` |
| llama2 产物与需求基线对比 | 只读核对命令 6 | 12 项里 11 项逐字节相同；另 1 项与备份基线逐字段比较，只差编译器源码摘要 | 通过 | 本次实际验证；2026-12-10 02:48；备份基线的指纹与需求文档记录相同 |
| 运行清单的输入摘要 | 只读核对命令 6 | 4 份运行清单里模型 IR、放置文件与 trace 的摘要都与磁盘产物一致 | 通过 | 本次实际验证；2026-12-10 02:48 |
| 最终代码产物与留档全量产物对比 | 只读核对命令 6 | 两个模型的 4 类文件逐字节相同；放置文件只差 2 个字段 | 通过 | 本次实际验证；2026-12-10 02:48；接线检查的产物在 `../tmp/qwen3-impl-logs/r03/closing-work/` |
| 模型目录与模型名不符时拒绝运行 | 把 `GENESIM_MODEL_DIR` 指向 Qwen3 目录后跑 `../genesim/run_all.sh` | 退出码 1，前后 llama2 图骨架的指纹相同 | 通过 | 复用已有验证；`../tmp/qwen3-r02-fix/check4-r02.txt`；2026-12-09 17:41；脚本此后没有改动 |
| 反向对照的变红记录 | 读三份留证文件 | head_dim 取成 24 与 80 时编译报错；去掉 q_norm 后偏差 0.6960 与 15.5273；调度器报整层算子的错 | 通过 | 复用已有验证；`test-results/reverse-control-small-20261209.txt`、`test-results/reverse-control-genesim-20261209.txt`、真模型用例日志 |
| Mermaid 流程图渲染 | 无可用渲染器 | 未执行 | 未执行 | 仅核对实现但未执行；本机没有 `mmdc`，图 1 没有做渲染验证 |

　　快速回归比基线的 2732 通过多 54 项，逐文件核对等于小配置用例 20 项、内核 5 项、切分规则 5 项、图层分块 1 项、模型目录 1 项。其余是成本精化与精化 IR 6 项、全流程入口 5 项、放置导出入口 7 项、导出函数 3 项、测试夹具 1 项。跳过的 9 项都是需要 GPU、厂商参考产物或 FlagTree 测试环境的既有用例，与本次改动无关。真模型用例的实测偏差如下，全模型 prefill 最大 0.0852、平均 0.01221，5 个位置没有打平位。真权重截断到 4 层的三种切分 prefill 最大 0.0254 以内；去掉 q_norm 后最大偏差 15.5273。

　　端到端命令的结果见表 9。小时级命令各只执行一次，本文没有重新执行。

<p align="center">表 9　端到端命令</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态与来源 |
|--------|------|------|------|----------------|
| Qwen3-32B 全流程，含仿真 | 复现命令 7 | 退出码 0，14815 秒；图骨架 26116 个算子，放置 448 个矩阵乘条目与 25666 个算子级节点；完成 10 个请求，容量装得下 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/closing-qwen3_pipeline.log`；2026-12-09 06:50:54 至 10:57:49；执行于评审修复之前，适用性见表 8 |
| Qwen3-32B 一键入口 | 复现命令 10 | 退出码 0，13153 秒；完成 10 个请求，每秒 1.441 个 token，容量装得下 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/closing-qwen3_run_all.log`；2026-12-09 07:20:30 至 10:59:43；执行于评审修复之前，模拟器仓的仿真代码此后没有改动，读写的共享产物指纹相同 |
| Qwen3-32B 不含仿真的接线检查 | 复现命令 12 | 退出码 0，347 秒；三份产物齐全，26116 个算子编号一致 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-qwen3_skip_sim.log`；2026-12-10 00:17:48 至 00:23:35，最终代码 |
| Qwen3-32B 只跑 1 个请求的探路仿真 | 复现命令 14 | 退出码 0，779 秒；完成 1 个请求共 795 个 token，容量装得下 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-qwen3_probe_1req.log`；2026-12-10 00:26:20 至 00:39:19，最终代码；这是被缩减的运行，不记作全量通过 |
| Qwen3-32B 图骨架生成 | 复现命令 8 | 退出码 0，8 秒；产出 `../genesim/models/qwen3_32b.ir` | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/closing-qwen3_parse_model.log`；2026-12-09 07:07:39 至 07:07:47 |
| Qwen3-32B 独立放置导出 | 复现命令 9 | 退出码 0，165 秒；产物带 64 项一对一核映射，448 个矩阵乘条目与 25666 个算子级条目与方案路径逐项相同 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-qwen3_export_standalone.log`；2026-12-10 00:23:35 至 00:26:20，最终代码 |
| 独立导出的产物供一键入口消费 | 无 | 没有用真实权重执行过这条链 | 未执行 | 仅核对实现但未执行；留档的一键入口用的是方案路径的放置，见待确认事项 Q4 |
| llama2 全流程，含仿真 | 复现命令 6 | 退出码 0，4435 秒；完成 10 个请求，每秒 4.969 个 token | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/closing-llama2_pipeline.log`；2026-12-09 06:50:54 至 08:04:49；执行于评审修复之前，适用性见表 8 |
| llama2 一键入口 | 复现命令 11 | 退出码 0，4363 秒；完成 10 个请求，每秒 4.886 个 token | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/closing-llama2_run_all.log`；2026-12-09 07:21:51 至 08:34:34；执行于评审修复之前，模拟器仓的仿真代码此后没有改动 |
| llama2 不含仿真的接线检查 | 复现命令 13 | 退出码 0，83 秒 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-llama2_skip_sim.log`；2026-12-10 00:17:48 至 00:19:11，最终代码 |
| llama2 独立放置导出 | 复现命令 15 | 退出码 0，56 秒；产物带 64 项一对一核映射，224 个矩阵乘条目与 6626 个算子级条目与方案路径逐项相同 | 通过 | 复用已有验证；`../tmp/qwen3-impl-logs/r03/closing-llama2_export_standalone.log`；2026-12-10 00:27:10 至 00:28:06，最终代码 |

　　复现命令按执行顺序列在下面，参数与路径照实施记录原样写出，全部单行。这些命令里只有第 4 条是本文撰写时重新执行的，原因是它经过的放置导出入口与测试夹具在上一次执行之后改过；其余命令本文都没有重新执行，结果以表 8 与表 9 的记录为准。

```bash
# 0 每个新 shell 先激活环境
source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh

# 1 编译器仓快速回归，约 3.5 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "not llama2_7b"
# 2 llama2 7B 全量回归，约 52 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "llama2_7b" -n 4
# 3 Qwen3-32B 真模型用例，约 32 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -m qwen3_32b -n 0 -rA --tb=short --basetemp=/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b_r03
# 4 Qwen3 的两个仿真冒烟，约 20 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/test_genesim_simulation.py -q -m slow -k "qwen3" -n 0
# 5 模拟器仓单元测试，约 1.5 分钟
cd /data2/jgfeng_data2/ywci/genesim && ./run.sh --test

# 以下除接线检查与探路仿真外都是小时级命令，各只执行一次
# 6 llama2 全流程，含仿真，约 74 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 4
# 7 Qwen3-32B 全流程，含仿真，约 4 小时
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b
# 8 Qwen3-32B 图骨架生成到共享目录
cd /data2/jgfeng_data2/ywci/genesim && ./run.sh --parse-model --model_name /data2/pengcheng-models/models/Qwen3-32B --output models/qwen3_32b.ir
# 9 Qwen3-32B 独立放置导出，约 3 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles --ir /data2/jgfeng_data2/ywci/genesim/models/qwen3_32b.ir --out-dir /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/qwen3-standalone-export
# 10 Qwen3-32B 一键入口，约 3.7 小时
cd /data2/jgfeng_data2/ywci/genesim && ./run_all.sh --model qwen3-32b
# 11 llama2 一键入口，约 73 分钟
cd /data2/jgfeng_data2/ywci/genesim && ./run_all.sh
# 12 Qwen3-32B 不含仿真的接线检查，约 6 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b --skip-simulation --log-dir /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/full-pipeline-qwen3-32b-skip-sim
# 13 llama2 不含仿真的接线检查，约 1.5 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation --log-dir /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/full-pipeline-llama2-skip-sim
# 14 Qwen3-32B 只跑 1 个请求的探路仿真，约 13 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b --max-requests 1 --log-dir /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/full-pipeline-qwen3-32b-probe-1req
# 15 llama2 独立放置导出，约 1 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/export_pp_placement.py --num-stages 4 --measure-kernel-tiles --ir /data2/jgfeng_data2/ywci/genesim/models/llama2_7b.ir --out-dir /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/llama2-standalone-export
```

　　只读核对命令是本文撰写时执行的，完整输出在仓库外的 `../tmp/techdoc-qwen3-32b-verify/readonly-checks.log`。其中两条只收集命令必须带 `--noconftest`，否则测试报告文件会被重写。

```bash
# 0 每个新 shell 先激活环境
source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh
# 1 默认回归的选中集合
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ --collect-only -q -k "not llama2_7b" --noconftest
# 2 真模型用例的选中集合，与上一步的输出求交集，行数应为 0
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ --collect-only -q -m qwen3_32b --noconftest
# 3 只读模型目录的文件清单摘要
find /data2/pengcheng-models/models/Qwen3-32B -type f -printf '%s %p\n' | sort -k2 | sha256sum
# 4 三仓 HEAD 与 FlagTree 工作区
git -C /data2/jgfeng_data2/ywci/flagos-pim-compiler rev-parse --short HEAD
git -C /data2/jgfeng_data2/ywci/genesim rev-parse --short HEAD
git -C /data2/jgfeng_data2/ywci/flagOS-installers/FlagTree rev-parse --short HEAD
git -C /data2/jgfeng_data2/ywci/flagOS-installers/FlagTree status --porcelain
# 5 共享产物与两条全流程留证目录的 21 个指纹；记录文件的中间 6 行相对 test-results，其余 15 行相对模拟器仓
cd /data2/jgfeng_data2/ywci/genesim && sed -n '1,14p;21p' /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/fingerprints-after-r03.txt | sha256sum -c
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler/test-results && sed -n '15,20p' /data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/fingerprints-after-r03.txt | sha256sum -c
# 6 运行清单的输入摘要、最终代码产物与留档产物的对比、与需求基线的对比
python3 -I - <<'PY'
import hashlib, json
R = '/data2/jgfeng_data2/ywci'
T, G = f'{R}/flagos-pim-compiler/test-results', f'{R}/genesim'
W = f'{R}/tmp/qwen3-impl-logs/r03/closing-work'
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
def diff(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in diff(a.get(k), b.get(k), f'{path}/{k}')]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f'{path}[{i}]')]
    return [] if a == b else [path]
for manifest in (f'{T}/full-pipeline-qwen3-32b/work/results/run_manifest.json', f'{G}/results/qwen3_32b/run_manifest.json',
                 f'{T}/full-pipeline/work/results/run_manifest.json', f'{G}/results/run_manifest.json'):
    inputs = json.load(open(manifest))['inputs']
    print('运行清单输入摘要一致', manifest.replace(R + '/', ''), all(sha(v['origin_path']) == v['sha256'] for v in inputs.values()))
for stem, strat, full, skip in (('qwen3_32b', 'tp8_pp8', 'full-pipeline-qwen3-32b', 'full-pipeline-qwen3-32b-skip-sim'),
                                ('llama2_7b', 'tp16_pp4', 'full-pipeline', 'full-pipeline-llama2-skip-sim')):
    for name in (f'{stem}.ir', f'{stem}_{strat}_plan.json', f'{stem}_{strat}_placed.ir', f'{stem}_pimir.ir'):
        same = sha(f'{T}/{full}/work/models/{name}') == sha(f'{W}/{skip}/work/models/{name}')
        print('接线检查对留档产物', name, '相同' if same else '不同')
    placement = f'{stem}_{strat}_placement.json'
    print('接线检查对留档放置文件的差异字段', stem, diff(json.load(open(f'{T}/{full}/work/models/{placement}')), json.load(open(f'{W}/{skip}/work/models/{placement}'))))
BASE = {'genesim/models/llama2_7b.ir': '1122cba75d37c13c', 'genesim/models/llama2_7b_pimir.ir': 'c28fe311decd1df5',
        'genesim/models/llama2_7b_flagtree.ir': 'b4a1b90ac67d5d90', 'genesim/models/llama2_7b_tp16_pp4_placed.ir': '915a0dd980915f30',
        'genesim/models/llama2_7b_tp16_pp4_placement.json': '45f980953bb8a003', 'genesim/models/llama2_7b_pimir_extensions.json': '88121dd0c761b9fd',
        'genesim/traces/llama2_7b.trace': '430a9ddce4bec6b4', 'genesim/conf/ceva_64core_4e.yaml': '4c87ecfd8ef2f5ab',
        'genesim/results/summary.json': 'bfc9b5a794cef6d7',
        'flagos-pim-compiler/test-results/full-pipeline/work/models/llama2_7b_pimir.ir': '5d0c87e8bd762e5c',
        'flagos-pim-compiler/test-results/full-pipeline/work/models/llama2_7b_tp16_pp4_placement.json': '8b6a401ab67da50b',
        'flagos-pim-compiler/test-results/full-pipeline/work/results/summary.json': 'e3742c5fe4fde38e'}
for path, digest in BASE.items():
    now = sha(f'{R}/{path}')[:16]
    print('对需求基线', path, '相同' if now == digest else f'不同，当前 {now}')
backup = f'{R}/tmp/qwen3-impl-logs/backup-full-pipeline/work/models/llama2_7b_tp16_pp4_placement.json'
print('备份基线的指纹前 16 位', sha(backup)[:16])
print('对备份基线的差异字段', diff(json.load(open(f'{T}/full-pipeline/work/models/llama2_7b_tp16_pp4_placement.json')), json.load(open(backup))))
PY
```

　　下面是操作示例，不是实测记录。五条里有四条有实跑记录，其中第一条接线检查实跑时另带了 `--log-dir`。第四条独立放置导出在最终代码上是带着 `--ir` 与 `--out-dir` 实跑的，见复现命令 9；它不带这两个参数的原样形式没有执行，它的产物被 `./run_all.sh --model qwen3-32b` 消费的整条链也没有用真实权重跑过。

```bash
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b --skip-simulation
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b
cd /data2/jgfeng_data2/ywci/genesim && ./run.sh --parse-model --model_name /data2/pengcheng-models/models/Qwen3-32B --output models/qwen3_32b.ir
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles
cd /data2/jgfeng_data2/ywci/genesim && ./run_all.sh --model qwen3-32b
```

　　照示例操作时有三点要注意。第一，编译器入口的缺省输出位置正是留证目录，全流程写 `test-results/full-pipeline-qwen3-32b`，独立放置导出写 `../genesim/models/`，重跑前应当用 `--log-dir` 与 `--out-dir` 另指目录。第二，每次运行 pytest 都会重写 `test-results/pytest-latest.md`，留证要看带日期的副本。第三，`./run.sh --clean` 会删除共享目录里的仿真结果、轨迹和全部图骨架，任何情况下都不要执行。

### 6.3 验收标准对照

　　上一节的测试与端到端命令证明了链路能跑通，本节回到需求文档的验收标准逐条对照。先看性能数字，Qwen3-32B 与 Llama2 7B 用同一份冻结 trace，两个模型的仿真数字对比见表 10，数字取自两个模型的仿真汇总文件，并由本次只读提取核对。

<p align="center">表 10　Qwen3-32B 与 Llama2 7B 的仿真数字</p>  

| 指标 | Qwen3-32B 全流程 | Qwen3-32B 一键入口 | Llama2 7B 全流程 | Llama2 7B 一键入口 |
|------|------------------|--------------------|------------------|--------------------|
| 成本路径 | oplevel | pimir | oplevel | pimir |
| 切分策略 | tp8_pp8 | tp8_pp8 | tp16_pp4 | tp16_pp4 |
| 完成请求数 | 10 | 10 | 10 | 10 |
| 处理的 token 数 | 8084 | 8084 | 8084 | 8084 |
| 首 token 平均时延，秒 | 4198.42 | 3750.52 | 1108.37 | 1132.66 |
| 每 token 平均时延，秒 | 7.32 | 10.79 | 2.36 | 2.39 |
| 吞吐，token 每秒 | 1.380 | 1.441 | 4.969 | 4.886 |
| 仿真总时间，秒 | 5858.053 | 5610.822 | 1626.964 | 1654.580 |
| 最大常驻，字节 | 2,564,239,360 | 2,564,239,360 | 530,792,448 | 530,792,448 |
| 容量装得下 | 是 | 是 | 是 | 是 |
| 成本按公式估算的算子数，即走模板 | 2 / 26116 | 13380 / 26116 | 2 / 6852 | 3556 / 6852 |
| 结果成熟度 | 模型预测值 | 模型预测值 | 模型预测值 | 模型预测值 |

　　这些数字只能按仿真器的成本模型解读，不能当作实测。两条入口走的是成本精化的两条路径，全流程走 oplevel，只编译不执行，一键入口走 pimir，要实际运行算子来测量。

　　按设计 E7 的四项诊断，已有记录的是两项。走模板的算子占比在 oplevel 路径是 0.008%、在 pimir 路径是 51.2%，都不高于 llama2 的 0.03% 与 51.9%。流水段负载方面，首段每台权重字节是中间段的 2.6 倍，仿真器报告的物理资源利用率只有 2.97%。没有记录的也是两项，每步解码时间与常驻权重下界的核对没有做；两个模型之间总时间的比值按本表算是 3.6 倍与 3.4 倍，它能否被层数、宽度与并行度的差异解释也没有记录。两项都列入第八节，不作阻塞判据。

　　需求文档第五节的验收标准逐条对照见表 11。

<p align="center">表 11　验收标准对照</p>  

| 验收标准（来自需求文档） | 验证方法 | 结论 | 证据 |
|--------------------------|----------|------|------|
| 回归通过数不少于基线，失败为 0 | 表 8 前五行 | 满足 | 快速回归 2786 通过、0 失败、9 跳过，基线 2732 通过、9 跳过 |
| 小配置保留全部结构特征，四项结构检查 | `tests/test_qwen3_small.py` | 满足 | 20 项通过，含三区无重叠与分片拼回原形 |
| R1 head_dim 读配置，llama2 编译结果不变 | `test_head_dim_of_reads_config`、llama2 全量回归 | 满足 | 表 8；head_dim 取成 24 与 80 时编译报错 |
| R2 分组查询注意力数值正确 | 三种切分下 prefill 与贪心解码对拍 | 满足 | 小配置与真模型用例的退回计数为空 |
| R3 逐头归一化走通编译与执行 | 去掉 q_norm 的反向对照 | 满足 | 偏差 0.6960 与 15.5273，都大于 0.2 |
| R4 权重与 KV 字节等于手推值，三区无重叠 | `test_full_model_memory_footprint_matches_hand_values` | 满足 | 首、中、末段每台 2,531,168,512、975,343,616、1,169,831,936 字节 |
| R5 全部本地分片形状产出 pim mlir | `test_all_local_shard_shapes_compile` | 满足 | 64 个形状实编通过 |
| R6 三处算子编号一致，模板占比不劣于 llama2 | 全流程 A2 步自检、表 10 | 满足 | 26116 个算子编号一致 |
| R7 仿真完成数等于请求数，llama2 默认命令不变 | 表 9 | 满足 | `completed_requests` 都是 10，llama2 仿真汇总文件的指纹与基线相同 |
| R8 真模型对拍、贪心解码与 KV 区比对 | `tests/test_qwen3_32b.py` | 满足 | 9 项通过；KV 区容差经用户批准改用 0.24 |
| R9 既有支持面逐项有证据指针 | 6.4 节的三张表 | 满足 | 31 行都有证据，2 行待用户拍板 |
| 性能判据，产出四类数字并注明成本路径 | 表 10 | 满足 | E7 诊断有两项没有记录 |
| 不回归判据，源码、产物、命令三层 | `git status`、表 8 的指纹对比、表 9 | 满足 | 9 个 llama2 测试文件没有改动；11 项相同，1 项只差源码摘要；默认命令的产物与基线相同 |
| 验收无效情形没有出现 | 核对实施记录 | 满足 | 缩减运行都标明；一次误写 llama2 三个共享产物后已恢复，指纹相同 |

### 6.4 既有 llama2 支持面逐项对照

　　验收标准里的 R9 要求一张逐项清单，证明 llama2 7B 原有的每一项入口在 Qwen3-32B 上都有对应物。需求文档列了 31 行，终版按类别分成三张表，测试用例见表 12，全流程步骤与脚本见表 13，模拟器入口、配置与算子编译器见表 14。状态只有四种，"已支持"表示有 Qwen3-32B 方面的实跑或用例证据，"需用户拍板"表示在需求划出的范围之外。

<p align="center">表 12　既有支持面对照之测试用例</p>  

| 序号 | llama2 既有入口 | Qwen3-32B 的对应物与证据 | 状态 |
|------|----------------|--------------------------|------|
| 1 | `tests/test_comm_llama2_7b.py`，通信计划表与归约数值 | `tests/test_qwen3_small.py` 的 `test_comm_plan_covers_tp_collectives_and_gqa_broadcast` 与 `test_tp_collectives_match_torch` | 已支持 |
| 2 | `tests/test_concurrency_llama2_7b.py`，并发依赖 | 同文件的 `test_independent_launches_overlap_and_dependent_waits` | 已支持 |
| 3 | `tests/test_executor_llama2_7b.py`，整图对拍与贪心解码 | `test_gqa_logits_and_greedy_match_torch`；`tests/test_qwen3_32b.py` 的 5 个全模型用例与 3 项截断用例 | 已支持 |
| 4 | `tests/test_kv_layout_llama2_7b.py`，KV 布局与缓存对拍 | `test_compile_reports_config_widths`；`test_full_model_kv_region_matches_hf_cache` | 已支持 |
| 5 | `tests/test_mem_planner_llama2_7b.py`，手推字节与三区 | `test_weight_shards_reassemble`；`test_full_model_memory_footprint_matches_hand_values` | 已支持 |
| 6 | `tests/test_natural_prompt_llama2_7b.py`，自然语言提示词 | `test_full_model_prefill_logits_match_torch` 与贪心解码用例，提示词由 Qwen3 分词器编码 | 已支持 |
| 7 | `tests/test_opcompiler_e2e_llama2_7b.py`，编译内核端到端 | 各对拍用例的退回计数为空；`test_all_local_shard_shapes_compile` | 已支持 |
| 8 | `tests/test_spec_prop_llama2_7b.py`，切分传播 | `test_every_device_op_has_rule_and_kernel`、`test_per_head_norm_weights_replicated`、`test_weight_shards_reassemble` | 已支持 |
| 9 | `tests/test_strategy_llama2_7b.py`，三类代表策略 | 小配置的 tp4_pp1、tp2_pp2、tp1_pp2；截断真权重的 tp2_pp1、tp2_pp2、tp1_pp2；全模型的 tp8_pp8 | 已支持 |
| 10 | `tests/test_genesim_bridge.py` 的精化 IR 结构用例 | `test_refined_qwen3_ir_preserves_structure`；全流程 A2 步的算子编号自检 | 已支持 |
| 11 | `tests/test_strategy.py` 的策略枚举用例 | `test_llama_strategies_enumerates_four_points_for_qwen3_32b` | 已支持 |
| 12 | `tests/test_genesim_simulation.py` 的仿真冒烟用例 | 同文件的 `test_qwen3_simulation_produces_a_summary` 与 `test_qwen3_head_dim_128_small_config_simulates_in_genesim` | 已支持 |

<p align="center">表 13　既有支持面对照之全流程步骤与脚本</p>  

| 序号 | llama2 既有入口 | Qwen3-32B 的对应物与证据 | 状态 |
|------|----------------|--------------------------|------|
| 13 | 全流程 A 步，检查矩阵乘算子都有投影身份 | 全流程日志显示七种投影身份齐全，26116 个算子 | 已支持 |
| 14 | 全流程 0 步，切分方案 | 全流程退出码 0；`test_weight_aggregation_counts_embedding_head_and_norm` | 已支持 |
| 15 | 全流程 B、C、D 步及其自检 | 全流程退出码 0；`test_model_switch_keeps_llama2_defaults` | 已支持 |
| 16 | 全流程 A2 步，成本精化 | 全流程退出码 0，走 oplevel；26114 个算子桥接，2 个走模板 | 已支持 |
| 17 | 全流程 E 步，仿真与运行清单 | 全流程与 `./run_all.sh --model qwen3-32b` 退出码 0，各完成 10 个请求 | 已支持 |
| 18 | CEVA 后端 `run_ceva`、`scripts/run_ceva_pipeline.sh` 与 `gml_bridge/` | 无，依赖只读的厂商工具 | 需用户拍板 U1 |
| 19 | 全流程的 `--batch`、`--sweep` 等扩展参数 | 无，只保证单请求、单副本的基础路径 | 需用户拍板 U2 |
| 20 | `scripts/export_pp_placement.py` | 带 `--model` 的导出在最终代码上退出码 0；`test_illegal_strategy_is_rejected_before_loading_weights` | 已支持 |
| 21 | `../genesim/scripts/export_fixed_pu_mapping.py` | 全流程退出码 0；`test_weight_aggregation_validates_weights_outside_layer_zero` | 已支持 |
| 22 | `../genesim/scripts/model_parser.py` | 同一脚本指向 Qwen3-32B 目录，退出码 0 | 已支持 |
| 23 | `../genesim/scripts/refine_ir_with_flagtree.py` 的 ttir、pimir、oplevel 三档 | ttir 与 pimir 各桥接 12736 个算子，oplevel 桥接 26114 个 | 已支持 |

<p align="center">表 14　既有支持面对照之模拟器入口、配置与算子编译器</p>  

| 序号 | llama2 既有入口 | Qwen3-32B 的对应物与证据 | 状态 |
|------|----------------|--------------------------|------|
| 24 | `../genesim/run_all.sh` 第 1 步，图骨架与 trace | `./run_all.sh --model qwen3-32b` 退出码 0；图骨架指纹 53a24bb26d564852 | 已支持 |
| 25 | `../genesim/run_all.sh` 第 2 步，ttir 与 pimir 成本精化 | 同上；首次精化各桥接 12736 个算子，13380 个走模板 | 已支持 |
| 26 | `../genesim/run_all.sh` 第 3 步，仿真 | `completed_requests` 等于 10，每秒 1.441 个 token，容量装得下 | 已支持 |
| 27 | 9 份 `sim_llama2_7b_*.yaml` 仿真配置 | `../genesim/conf/` 下 9 份 `sim_qwen3_32b_*.yaml`；`test_qwen3_sibling_configs_load_with_model_scoped_outputs`；8 台 DPU 上装不下，只保证可加载 | 已支持，限可加载 |
| 28 | `./run.sh --test`，52 个仿真器测试文件与 7 个预测器测试文件 | 52 个与 7 个文件全部通过；四个既有文件新增 7 个以 Qwen3 为对象的用例 | 已支持 |
| 29 | `../genesim/run.sh` 不带参数的默认仿真 | 不提供默认，用 `./run_all.sh --model qwen3-32b` 或带模型名的配置 | 不适用 |
| 30 | `../genesim/src/predictor/` 的预测器基准 | 固定用 Llama-7B 图骨架作训练数据 | 不适用 |
| 31 | FlagTree 按本地分片形状编译 | 源码无改动；`test_all_local_shard_shapes_compile` 的 64 个形状实编通过 | 已支持 |

### 6.5 评审情况

　　支持面清单闭环之后，剩下的问题是评审提出的意见有没有修完。本需求共进行 3 轮评审，形成 13 条报告项，去重后 9 条，其中高优先级 1 条、中优先级 5 条、低优先级 3 条。第 1 轮的 4 条在第 2 轮按同一变体复列，当轮的修复会话因模型配额上限中断，没有改动代码。各轮核心问题与最终状态见表 15。

<p align="center">表 15　评审问题与修复状态</p>  

| 评审轮次 | 核心问题 | 修复状态 | 最终证据 |
|----------|----------|----------|----------|
| 第 1 轮，2026-12-09 14:08 | 独立放置导出缺核映射；四条编译用例没有进并行分组；既有用例打桩失效；每 token 的 KV 字节缺断言 | 当轮未修复，4 条并入第 2 轮 | 见第 2 轮 |
| 第 2 轮，2026-12-09 16:41 | 上述 4 条，另新增容量核算遇到 NaN 静默少算 | 已修复 | `tests/test_placement_export.py:1784` 等 4 条用例；小配置用例文件 20 项四组各落一台进程；`tests/test_batch_sweep_report.py:1604`；`../genesim/tests/sim/test_export_fixed_pu_mapping.py:594` |
| 第 3 轮，2026-12-09 22:58 | 跨仓用例污染导入路径；实施文档缺修复记录；没用满核的方案校验晚于装载；收集检查在子集选择下误报 | 已修复并闭环 | `tests/conftest.py:84` 的夹具与 `tests/test_placement_export.py:1889`；`tests/test_export_pp_placement_budget.py:169`；`tests/test_qwen3_small.py:729` |

　　当前未修复 0 条，重复问题已按最终结果合并核对。第 3 轮评审同时指出三处核心目标的差距，分别是 llama2 7B 全量回归没有 0 失败的干净结果、真模型用例新增的 KV 断言没有在真实权重上执行、接线检查与探路仿真没有单独执行。三处都在第 3 轮修复收尾补齐，见表 8 与表 9；补齐之后没有再做新一轮评审。

## 七、与设计的差异

　　第六节的验证表明最终代码达成了两条核心目标，实现过程中有 18 处与设计文档不同，逐条差异与原因见表 16。差异不是缺陷；是否经确认一列里只有 KV 区容差一条已经得到用户确认，其余仍待追认。

<p align="center">表 16　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design 4.9 | 非默认模型在精化之前解析场景配置 | 精化之后带精化 IR 与两个输出目录再解析 | 精化 IR 要到精化这一步才存在 | 否，待确认 Q1 |
| design 4.8 | qwen3-32b 不带 `--num-stages` 时入口拒绝 | 放置导出这一步拒绝，入口退出码 1 | 设计 4.6 明写入口不另加校验 | 否，待确认 Q2 |
| design 7.1 | 两条通信用例编译后取通信计划表 | 在导出并做切分传播的图上取，不经过图层分块 | 分块后的图在张量并行宽 2 时有 36 条归约边 | 否，待确认 Q3 |
| design 4.4 | 扩展通用的算子级配方接收宽度 | 另写只给归一化用的 `rmsnorm` 配方 | 只有归一化需要宽度 | 否 |
| design 7.1 | 每个文件列出用例 | 另加单元级用例钉住各单元的行为 | 各代码单元要有自己的红灯 | 否 |
| design 4.6 | 三笔权重按归属加到首段与末段 | 另拆出 `_q_proj_elem_bytes`，全部权重先过数值校验 | 便于核对，且取大会吞掉 NaN | 否 |
| design 4.9 | 脚本开头解析 `--model` | 名单外的模型名、缺模型名、未知参数以退出码 2 退出 | 模型名拼错时不能静默跑 llama2 | 否 |
| design 7.1 | 拒绝非法策略的用例用真实结构参数 | 改用小配置，8 台 DPU 上只有 tp4_pp2 合法 | 真实结构参数在 8 台 DPU 上四种都合法 | 否 |
| 真模型用例的命令 | 不带临时目录参数 | 另加 `--basetemp` 指到仓库外目录 | 截断模型落盘约 11GB，根分区紧张 | 否 |
| design 3.2、7.2 | 不带方案的导出只写切分结果 | CEVA 下补出核映射，另落一份合成方案 | 第 2 轮评审问题 1 的修复 | 否，并入 Q4 |
| design 7.2 | 接线检查与探路仿真用缺省工作目录，探路在收尾之前 | 用 `--log-dir` 指到仓库外，探路在全量运行之后执行 | 缺省目录是留证，照缺省执行会覆盖 | 否，待确认 Q11 |
| design 7.2 | 独立导出的产物写到共享目录 | 加 `--ir` 与 `--out-dir` 写到仓库外 | 共享目录的放置是留证的输入 | 否，并入 Q11 |
| design 7.2 | 用独立导出的产物供一键入口使用 | 留档全量用方案路径的产物；修复后独立导出的产物没有用来重跑全量 | 当时独立导出的产物不满足精化的前提 | 否，待确认 Q4 |
| design 7.2 | 跑完 Qwen3 的一键入口再跑 llama2 的 | 两条一键入口的仿真阶段并行执行 | 串行会超出单次调用的时长上限 | 否，待确认 Q5 |
| design 4.9 | 场景配置的默认路径换成所选模型的 | 另加非默认模型一律覆盖放置与轨迹 | 照字面实现时 Qwen3 仍指向 llama2 的放置与轨迹 | 否，并入 Q1 |
| design 7.2 | 收尾之前先跑探路仿真 | 第 3 轮修复收尾才执行，晚于全量运行 | 小配置冒烟通过后直接启动了两条全量 | 否，并入 Q11 |
| design 7.2 | llama2 全量回归不带并行度参数 | 三次都带 `-n 4` | 机器内存紧张 | 否，Q9 已关闭 |
| design 7.1 与 N10 | KV 区容差 `atol=3e-2`，超出转待确认事项 | 用户批准后改用 `atol=0.24` | 64 层 fp16 累积舍入的实测分布 | 是，用户 2026-12-09 |

## 八、当前遗留问题

　　上一节的待追认事项与本节的其他遗留问题合起来，构成当前尚未关闭的全部事项。本节分两张表，影响功能、验收或留证的事项见表 17，范围外的待拍板事项与记录性的已知限制见表 18。每条都注明来源，状态沿用实施文档的记录；来源记为本文核对的两条 L11 与 L13，是撰写本文时新发现的。

<p align="center">表 17　遗留问题之影响功能、验收或留证的事项</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | `--backend ceva` 分支不读 `--model`，选了 qwen3-32b 仍走 llama2 的 CEVA 链路 | CEVA 链路，属待拍板范围 | implement K2 | 未修复，U1 拍板后处理 |
| L2 | Qwen3 的场景配置改为精化之后解析 | `./run_all.sh --model` 的非默认模型 | implement Q1 | 待确认 |
| L3 | qwen3-32b 不带 `--num-stages` 时在放置导出这一步才被拒绝 | 全流程入口的报错时机 | implement Q2 | 待确认 |
| L4 | 两条通信用例取计划表时不经过图层分块 | 测试覆盖面 | implement Q3 | 待确认 |
| L5 | 留档的两条全流程用方案路径的放置，独立导出的产物没有用来重跑全量 | 独立导出到一键入口的整条链 | implement Q4 | 待确认 |
| L6 | 两条 `../genesim/run_all.sh` 的仿真阶段并行执行，没有按设计的先后顺序 | 留证的可复现性 | implement Q5 | 待确认 |
| L7 | `test_run_all_scenario_conf_overrides_llama2_inputs_for_other_models` 不在设计与实施文档的用例清单里 | 模拟器仓的测试清单 | implement Q6 | 待确认 |
| L8 | 设计文档 N10 把 KV 区容差写成"本设计新定"，实际沿用 llama2 的现行标准 | 设计文档的表述 | implement K6、Q10 | 待确认 |
| L9 | 接线检查、探路仿真与两条独立导出的输出位置与设计 7.2 不同 | 留证位置 | implement Q11 | 待确认 |
| L10 | 归约用 fp16 累加，它对末层 KV 区偏差的贡献没有测量 | 精度分析 | implement K9 | 未修复，不在本次范围 |
| L11 | 设计 E7 的下界核对与跨模型比值解释没有落盘记录 | 性能数字的解读 | 本文核对，implement K7 | 未关闭，不作阻塞判据 |
| L12 | 仿真资源利用率读数很低，物理资源利用率 2.97% | 性能数字的解读 | implement K7 | 未关闭，供后续性能分析 |
| L13 | 共享目录多出一个 8 台 DPU 的方案文件 `../genesim/models/qwen3_32b_tp4_pp2_plan.json`，过程文档没有记录它的来源 | `../genesim/models/` 的整洁 | 本文核对 | 待确认 |
| L14 | 调优器与导出器各有一份相同的核映射规则 | 调优器，不在本期范围 | implement K10 | 未修复 |
| L15 | `test_refined_qwen3_ir_preserves_structure` 与既有用例约有 15 行重复 | 测试代码 | implement K4 | 未修复 |
| L16 | 9 份同族配置里留有多余注释与一行不适用的提示 | 配置文件可读性 | implement K3 | 未修复 |
| L17 | 4 处既有测试把模拟器仓的路径插到 sys.path 最前面，靠夹具兜住 | 既有用例 | implement K11 | 已规避 |

　　L13 的方案文件内容是 8 台 DPU 的 tp4_pp2 合成方案，生成时间是 2026-12-09 17:02，落在第 2 轮评审修复的时间段内。它不覆盖任何 llama2 产物，文件名带模型名与策略名，两个一键入口都不读它。

<p align="center">表 18　遗留问题之范围外与记录性事项</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| U1 | GML 导出与 CEVA 厂商链路写死 llama2，没有纳入 | 需求支持面清单第 18 行 | request 第八节 | 需用户拍板 |
| U2 | 多批次请求、DP 副本等九项扩展能力只保证基础路径 | 需求支持面清单第 19 行 | request 第八节 | 需用户拍板 |
| U3 | 性能数字没有套用厂商设备系数；另附一份新 trace 的数字待定 | 性能数字 | request 第八节 | 需用户拍板 |
| U6 | qwen3-32b 的 `--num-stages` 缺省值推荐 8，入口仍要显式给出 | 全流程入口的默认值 | request 第八节 | 需用户拍板 |
| U7 | `compile_llama2` 等历史命名没有改成通用名 | 命名 | request 第八节 | 需用户拍板 |
| Q7 | 需求 U1 到 U8 与设计 N1 到 N15 的待确认事项原样保留，本期没有裁决 | 待确认事项 | implement 第六节 | 未关闭 |
| N2 | `genesim_bridge/cost_extractor.py` 把中间宽写死为 4 倍隐层宽度，Qwen3 的激活成本偏低两成 | 成本精化 | design 第九节 | 未修复，建议另立需求 |
| N3 | 模拟器的图骨架不含输出头，仿真少算这部分 | 性能数字 | design 第九节 | 未修复 |
| N4 | 位置编号超过 2048 后不再精确，llama2 同样如此 | 长序列精度 | design 第九节 | 未修复，本需求的序列不超过 1024 |
| N8 | 7 份带放置的同族配置在 8 台 DPU 上装不下 Qwen3-32B，按手推算式都超过 8 GB | 同族配置 | design 第九节 | 已记录，只保证可加载 |
| N9 | `../genesim/run_all.sh` 的模型目录核对没有单元测试 | 一键入口 | design 第九节 | 已记录，靠手工核对 |
| N11 | q_norm、k_norm 在模拟器里按整层算子计费，每层每 token 多出一次约 1.8 万字节的段内汇集 | 性能数字 | design 第九节 | 已记录 |
| N12 | Qwen3-32B 的模型标识记成 unknown，模型与目录不符的提示对它失效 | 放置导出的提示 | design 第九节 | 已记录，只提示不拦截 |
| N13 | `CompileSlots` 的 KV 属性在分组查询下按 64 个头算，偏大 8 倍 | CEVA 链路 | design 第九节 | 未修复，随 U1 处理 |
| N14 | 图层分块横跨分片时的整除约束、内存规划对小块图的平方级耗时 | 小配置的用法 | design 第九节 | 已记录，真实宽度不触发 |
| N15 | 使用手册 5.3 节与 `../genesim/run_all.sh` 的 pimir 档在无卡机器上的实际行为不符 | 文档 | design 第九节 | 未修复 |

## 九、术语表

　　本文用到的术语汇总见表 19，按首次出现的章节排列。

<p align="center">表 19　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
|------|----------|--------------|
| 存算一体 | 在存数据的位置直接做计算的芯片组织方式 | 1.1 |
| 功能仿真 | 用 numpy 模拟设备内存与计算，并与单卡 PyTorch 逐元素比对，也叫 numpy 功能仿真或对拍 | 1.1 |
| 配置文件 | 模型的配置文件 config.json，下文也叫 config | 1.1 |
| 查询头与键值头 | 注意力里分别来自查询与键值的头，分组查询下多个查询头共用一个键值头 | 1.1 |
| 逐头归一化 | 对每个注意力头单独做的归一化，Qwen3 里是 q_norm 与 k_norm | 1.1 |
| 模拟器 | 估算模型在设备上跑多快的程序，即 genesim | 1.1 |
| 图编译器 | 把模型翻译成计算图并决定权重怎么切给各台设备的程序，即 flagos-pim-compiler | 1.2 |
| 算子编译器 | 把一种矩阵形状编译成设备程序的程序，即 FlagTree | 1.2 |
| 算子 | 模型里的一步计算，比如一次矩阵乘法 | 1.2 |
| pim mlir | 描述存算一体操作的中间表示文件 | 1.2 |
| 图骨架 | 只含算子类型与形状的模型结构，存成 IR 文件 | 1.2 |
| 一键入口 | 一条命令串起图骨架生成、成本精化与仿真三步的脚本 | 1.2 |
| DPU | 存算一体的处理单元，本需求里一台设备对应一个核 | 1.3 |
| tp 与 pp | 切分策略名字里的两段，tp 是段内一起算同一层权重的设备数，pp 是流水段数 | 1.3 |
| 手推值 | 按 config.json 用算式人工算出来、用来核对程序输出的数 | 1.3 |
| token | 模型处理的一个词元 | 1.3 |
| KV 区 | 每台设备内存里存放注意力键值缓存的那一段 | 1.3 |
| 本地分片形状 | 一台设备上实际拿到的矩阵形状 | 1.3 |
| 模型预测值 | 仿真器按成本模型估算的结果，不是实测值 | 1.3 |
| GML | 厂商的图格式，CEVA 厂商链路的输入 | 1.3 |
| CEVA | 厂商的存算一体硬件平台，也是它的硬件仿真器的名字 | 1.3 |
| 贪心解码 | 每步取打分最高的词的生成方式 | 1.3 |
| 退回计数 | 本该走编译内核却退回 numpy 实现的次数，为空表示一次也没有 | 1.3 |
| 小配置 | 层数与宽度很小、但保留真实模型全部结构特征的模型，用来快速探路 | 1.3 |
| 同族配置 | 把 llama2 的某份仿真配置里的模型名换成 Qwen3 得到的配置 | 1.3 |
| 编号 U、N、Q、K、I、R | 依次是需求文档待确认事项、设计文档待确认事项、实施文档待确认事项、已知问题、实施问题与需求功能点的编号 | 1.3 |
| sha256 | 文件内容指纹，内容变一个字节指纹就变 | 1.3 |
| 三区 | 每台设备内存里的权重区、KV 区与激活区 | 1.3 |
| trace | 冻结的请求序列，仿真按它规定的输入输出长度跑 | 2.1 |
| 切分策略 | 规定每层权重怎么分给各台 DPU 的方案，名字形如 tp8_pp8 | 2.1 |
| 流水段 | 按层划分的一组设备 | 2.1 |
| 成本精化 | 用算子编译产物给图骨架的每个算子填上成本 | 2.1 |
| 主机编排器 | 按编译结果逐步下发命令的运行时程序 | 2.1 |
| 假后端 | 用 numpy 模拟设备内存与计算的执行环境 | 2.1 |
| 放置导出 | 把切分与编译结果写成放置结果文件的那一步 | 2.1 |
| 放置结果文件 | 记录每个算子落在哪台设备、本地形状与编译产物的文件 | 2.1 |
| 张量并行展开 | 仿真开始前，把一层里切给多台设备的投影在图上展开成每台一份分片 | 2.2 |
| IR | 中间表示的英文缩写，图骨架与成本精化结果都存成这种文件 | 2.2 |
| 内核 | 设备上执行的一段程序 | 2.2 |
| 分片 | 一个张量切给某台设备的那一段 | 2.2 |
| 核映射 | 逻辑 DPU 到物理核的对应表，字段名是 `dpu_to_cluster` | 2.2 |
| head_dim | 每个注意力头的向量长度 | 3.1 |
| replicate | 一种切分规则模式，表示权重按名复制到所在流水段的每台设备 | 3.1 |
| RMSNorm | 按均方根归一化再乘权重的归一化层，图骨架里的算子类型名是 RMSNORM | 3.1 |
| fp16、bf16 与 fp32 | 三种浮点数格式，名字里的数字是位数；bf16 取值范围大、精度位数少，numpy 没有 bf16 | 3.1 |
| KV 布局 | 注意力的键值缓存在各台设备上的存放方案 | 3.1 |
| 硬件 profile | 记录设备数、每核容量、对齐量等硬件参数的文件 | 3.1 |
| 线性层 | 矩阵乘层，权重乘输入得到输出 | 3.1 |
| 投影 | 注意力里生成查询、键、值等向量的矩阵乘层 | 3.1 |
| 切分方案文件 | 模拟器脚本生成的切分方案，规定每台逻辑设备对应哪个物理核 | 3.1 |
| 夹具 | 测试公用的准备代码 | 3.2 |
| sys.path | Python 查找模块的目录列表，排在前面的优先 | 3.2 |
| MoE | 混合专家结构，本期不做 | 3.3 |
| 反向对照 | 故意制造错误，确认对应用例会失败 | 4.1 |
| prefill 与 decode | 一次处理整段输入的计算与逐个生成 token 的计算 | 4.2 |
| logits | 模型对每个词的打分 | 4.2 |
| 输出头 | 把最后一层的向量变成词表打分的矩阵乘层 | 4.3 |
| 图层分块 | 图编译器把一个线性层在图上预先切成多个小块 | 4.4 |
| DMA 对齐 | 搬运的数据块字节数必须是最小对齐量的整数倍 | 4.4 |
| NaN | 不是数的浮点值，比较时会悄悄失效 | 4.5 |
| 词嵌入 | 把 token 编号变成向量的查找表 | 4.5 |
| 整核方案 | 用满机器全部核的切分方案 | 4.7 |
| 调优器 | 仓内自动搜索切分与执行参数的那套脚本 | 4.7 |
| 残差流 | 各层输出累加形成的主干数值 | 4.9 |
| 探针 | 放在仓库之外的一次性验证脚本 | 4.9 |
| 瓦片 | 从 KV 区按层、设备、头与位置读出的一小块数据 | 4.9 |
| 打桩 | 测试里把真实函数换成假的实现，本文指被替换的那个函数 | 5.2 |
| 标记 | pytest 里给用例打的标签，英文是 marker，用来单独选中一组用例 | 5.2 |
| pytest | Python 的测试框架 | 5.2 |
| 运行清单 | 记录一次仿真全部输入、工具与成本来源的文件，用来核对输入有没有被改 | 6.1 |
| 留证目录 | 存放验收用日志、报告与产物的目录，不能被重跑覆盖 | 6.2 |
| oplevel 与 pimir | 成本精化的两条路径，前者只编译不执行，后者要实际运行算子来测量 | 6.3 |
| 走模板 | 成本不靠编译、按公式估算的算子 | 6.3 |
| ttir | FlagTree 的 Triton 中间表示，成本精化的对照档 | 6.4 |
| 归约 | 把多台设备各自算出的部分结果相加成完整结果 | 6.4 |
| 通信计划表 | 编译期生成的设备之间数据搬运与归约的安排表 | 6.4 |
| 并行分组 | pytest 的分组标签 `xdist_group`，同组用例固定在同一台并行进程执行 | 6.5 |
| DP 副本 | 整套模型复制多份以提高吞吐 | 八 |

# 需求文档：Qwen3-32B 稠密模型的全流程适配

> 文档编号：request-qwen3-32b-20261208  
> 创建日期：2026-12-08  
> 关联项目：flagos-pim-compiler（图编译器，文档所在地）、genesim（模拟器）、FlagTree（算子编译器）  
> 状态：无人值守产出。影响需求成立的未决事项按最保守的解释处理，并登记在第八节。  

**速览**

　　现在有一套编译工具，专门把大模型翻译给一类叫存算一体的芯片去跑，这类芯片在存数据的地方直接做计算。这套工具目前只认得 Llama2 7B 这一个大模型。这次要让同一套工具也能处理另一个更大、结构略有不同的模型 Qwen3-32B：把模型翻译成计算图并切到多台处理单元、把每一步编译成硬件能执行的程序、再用模拟器估算跑得多快，三件事都要走通。原来 Llama2 7B 能做的功能验证和性能评估，Qwen3-32B 也要同样能做。改完之后 Llama2 7B 的命令和结果保持原样，新模型靠一个额外的参数来选择。

## 一、需求背景与目标

### 1.1 需求背景

　　存算一体编译框架目前只服务 Llama2 7B 一个模型，整条链路分三段。图编译器 flagos-pim-compiler 用 `runtime/compile.py:248` 的 `compile_llama2` 把模型导出成计算图、切分到多台 DPU 并规划内存，DPU 是存算一体的处理单元；主机编排器随后在 numpy 假后端上执行，假后端是用 numpy 模拟设备内存与计算的环境，执行结果要与单卡 PyTorch 对拍，也就是逐元素比对。算子编译器 FlagTree 把每种本地分片形状，即一台设备上实际拿到的矩阵形状，编译成内核并产出 pim mlir，内核是设备上执行的一段程序，pim mlir 是描述存算一体操作的中间表示文件。模拟器 genesim 读取图骨架和编译产物来估算性能，图骨架是只含算子类型与形状的模型结构，存成 IR 文件，IR 即中间表示。两个一键入口是 `scripts/run_full_pipeline.py` 和 `genesim/run_all.sh`。

　　这条链路的入口、文件名和一部分行为只按 Llama2 7B 的形状写。Qwen3-32B 与它的差别不只是更大：head_dim 写在 config 里且不等于 hidden 除以头数，head_dim 是每个注意力头的向量长度，config 是模型的配置文件 config.json；8 个 KV 头服务 64 个查询头，即键值头的数量只有查询头的八分之一；每层多出 q_norm 与 k_norm 两个逐头归一化，它对每个注意力头单独做归一化；权重是 bf16，一种 16 位浮点数。本轮还写了几个放在仓库之外的一次性验证脚本，下文叫探针。探针发现两处比写死名字更靠前的问题：分组查询注意力在 numpy 功能仿真上算出的结果是错的；head_dim 按 hidden 除以头数取值之后，现有代码会直接报错。

　　本文要解决的是让同一条由模型 config 驱动的路径同时服务两个模型，不新增与 `compile_llama2`、`run_full_pipeline.py` 并列的 Qwen3 专用副本；新模型用新增的显式入口选择，llama2 仍是默认模型。下文先逐字给出核心目标，再把它拆成功能点、边界、约束与验收标准。

### 1.2 核心目标

　　以下文字逐字照录原始需求，是后续设计、编码、评审各阶段的唯一目标基准，不得擅自扩大或缩小范围；锐化后的任务说明与本节冲突时以本节为准。

> 背景：  
> 当前存算一体编译框架已经支持了llama2 7b推理框架。
>
> 目标：  
> 适配支持Qwen3-32B的稠密模型。  
> 1.走通图编译、算子编译、genesim仿真的Qwen3-32B的稠密模型全流程；  
> 2.同时兼容llama2 7b和Qwen3-32B的稠密模型，从功能仿真（numpy），到性能评估（genesim）之前支持的llama2 7b都要支持Qwen3-32B。

　　为了便于引用，两条目标编号为 G1 与 G2，编号不改变原文含义。G1 对应第 1 条，要求图编译、算子编译、genesim 仿真三段对 Qwen3-32B 稠密模型全部走通。G2 对应第 2 条，要求 llama2 7b 现有的每一项支持面在 Qwen3-32B 上都有对应物，范围从 numpy 功能仿真到 genesim 性能评估，同时 llama2 7b 继续可用。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按"从配置到模型、从单点到整体、从实施到验证"的顺序组织。R1 让编译入口按模型 config 取结构参数，R2 与 R3 补上 Qwen3-32B 相对 llama2 新出现的两类计算，R4 处理由 KV 头数带来的切分约束，R5 到 R7 依次打通算子编译、genesim 图骨架与成本精化、仿真与显式入口，R8 用真模型做功能对拍，R9 把"之前支持的 llama2 7b 都要支持"落成一张逐项清单。R1 到 R8 为 P0，R9 为 P1。

**R1 模型配置驱动的编译入口**

　　本功能点优先级为 P0。编译入口必须从模型 config 读到正确的结构参数，否则后面每一步都建立在错误的 head_dim 上。统一编译入口 `runtime/compile.py:248` 的 `compile_llama2` 负责把模型和切分策略编译成可执行计划，切分策略规定每层的权重怎么分给各台 DPU；它在 `runtime/compile.py:318` 用 hidden_size 除以 num_attention_heads 推导 head_dim，Qwen3-32B 按这个算法得 80，而 config 写的是 128。本轮实测真实形状下随后在 `memory/kv_layout.py:109-111` 报"k_proj 切点 [0,128) 未对齐 head_dim=80"，小配置下在 `memory/kv_layout.py:124-130` 报"k_proj 分片必须恰好覆盖每个 KV head 一次"，是显式失败而不是静默算错。`contracts/compile_slots.py:32` 的 `CompileSlots.from_config` 同样这样推导，实测得到 head_dim=80。模型目录只有 `paths.json` 里的 `llama2_7b_model_dir` 一项，由 `genesim_bridge/paths.py:93` 的读取函数取出；`scripts/export_pp_placement.py:213-215` 等脚本直接写死 `LlamaForCausalLM`。导出用的掩码类型固定为 fp16，`contracts/dtypes.py:17` 的类型集合不含 bf16，`comm/plan.py:232` 遇到 bf16 会报错，所以现有链路只接受 fp16 装载。需要改成：head_dim 一律读 config，没有该字段时才回退到 hidden 除以头数；模型目录进 `paths.json`，模型类按 config 的 architectures 选择；权重按 fp16 装载，依据是第三节的 E1，E1 到 E7 是留给设计阶段用原型验证的七个事项。既有的 4 个 llama2 测试文件也用 hidden 除以头数来取 head_dim，在 llama2 上结果正确，这些既有用例不得改动。本文采用"程序输出的 head_dim=128、q 投影输出宽 8192、k 与 v 投影输出宽 1024 与手推值相等，且 llama2 的编译结果与改动前一致"进行验收，手推值是按 config.json 用算式人工算出来的数。

**R2 分组查询注意力在 numpy 功能仿真上数值正确**

　　本功能点优先级为 P0。Qwen3-32B 用 8 个 KV 头服务 64 个查询头，这种结构叫分组查询注意力；Llama-2-7b-hf 两者都是 32，所以现有真实模型用例从未覆盖它，这是探针发现的第一个功能问题。实测两个极小的分组查询模型，Llama 与 Qwen3 各一个，都是 2 层、hidden 256、8 个查询头配 2 个 KV 头，在现有代码上都能完成编译。但在 tp1_pp1 与 tp1_pp2 两种切分下，名字里 tp 后面是段内张量并行的宽度、pp 后面是流水段数，prefill 的 logits 都与 PyTorch 对不上，Llama 那个最大偏差是 1.55，Qwen3 那个是 1.37，两种切分的数字相同。prefill 是一次处理整段输入的计算，logits 是模型对每个词的打分；贪心解码即每步取打分最高的词，它得到的 token 与参考不一致。同规模的多头对照组最大偏差只有 0.0012。读码可见的直接原因在 `runtime/kernels.py:1387-1409`：注意力内核 `sdpa_kernel` 只按 KV 头循环，并用 KV 头下标去索引查询头，查询头多于 KV 头时其余查询头不会被计算。`graph/partition.py:38` 还把分组用的广播算子 expand 留在主机上，它对数值的单独影响尚未验证。张量并行，即把一层的权重切给多台设备一起算，在 tp2_pp1 下另有第二个问题：k 与 v 投影每台只分到一个 32 宽的分块时，`runtime/kernels.py:1160` 的拼接内核只收到一段输入，而 `opcompiler_bridge/driver.py:793-798` 的编译契约要求至少两段，于是直接抛 ValueError。需要让注意力内核按 KV 头到查询头的对应关系计算，这份对应关系在 `memory/kv_layout.py:35` 的 `q_heads_by_kv` 里已经有了；广播与单段拼接在各种切分下都要能执行。本文采用"极小分组配置在纯张量、混合、纯流水三种切分下，prefill 的 logits 与单卡 PyTorch 的最大偏差小于 0.2、平均偏差小于 0.02，贪心 token 逐个一致，内核路由退回计数为 0"进行验收，这个计数是本该走编译内核却退回 numpy 实现的次数。

**R3 逐头归一化与新增权重走通编译和执行**

　　本功能点优先级为 P0。承接 R1，head_dim 读对之后，Qwen3-32B 每层多出的 q_norm 与 k_norm 是第二类新计算，它们对每个头的 head_dim 个数做 RMSNorm，即按均方根归一化再乘权重。这两个权重形状是 [128]，在导出图里各是一条链：先转 fp32、平方、求均值、加 eps、取平方根倒数、乘回原值，再转回 fp16 并乘权重，作用在四维张量 [batch, seq, 头数, 128] 上，每层比 Llama 多 18 个算子节点。`graph/strategy.py:12-21` 的 `LLAMA_WEIGHT_RULES` 只列了 7 个投影和 lm_head；实测这两个权重按 `graph/spec_prop.py:279-281` 的默认分支落到所在流水段的每台 DPU 上各存一份，流水段是按层划分的一组设备，结果正确但属于碰巧覆盖。`graph/fuse_pim.py:121-170` 的 RMSNorm 匹配不看张量维数，实测会把它们标成融合节点；这一步只在 GML 导出和放置导出里被调用，GML 是厂商的图格式，放置导出是把切分与编译结果写成放置结果文件的那一步，numpy 执行路径不经过它。需要把这两个权重显式写进切分规则并按名复制，确认 numpy 镜像内核在四维张量上的逐元素运算数值正确，numpy 镜像内核是与编译内核同功能的 numpy 实现；内存规划要把它们计入权重区。本文采用"极小配置与真权重单层上，故意去掉 q_norm 的反向对照用例必须变红，每台 DPU 的权重字节数与手推值相等"进行验收。

**R4 切分策略与内存规划适配 8 个 KV 头**

　　本功能点优先级为 P0。新计算能算对之后，还要能把模型合法地切到 64 台 DPU 上。`graph/strategy.py:163-170` 的 `llama_strategy` 负责构造切分策略，它要求 KV 头数能被段内张量并行宽度整除。本轮实测 Qwen3-32B 在 64 台 DPU 上用 llama2 现行的 tp16_pp4 会被拒绝，报"num_kv_heads=8 不能被 tp_width=16 整除"；合法组合只有 tp8_pp8、tp4_pp16、tp2_pp32、tp1_pp64，其中没有纯张量这一档。加副本时 tp8_pp4_dp2、tp8_pp2_dp4、tp8_pp1_dp8 可行，副本指整套模型复制多份。真实形状探针用 8 层真实维度、零权重的模型，在 tp8_pp8 下测得每层每台 DPU 常驻权重 121,917,952 字节，词嵌入在首段 8 台上各存一份 1,555,824,640 字节，输出头在末段每台 194,478,080 字节，与手推值逐项相等；按 64 层手推，首段每台约 2.53 GB、其余每台约 0.98 到 1.17 GB，远低于每台 8,000,000,000 字节的预算，每台每 token 的 KV 是 4096 字节。genesim 的 `export_fixed_pu_mapping.py:180-227` 的 `_per_stage_weight_bytes` 做容量核算时只数第 0 层的权重，不含词嵌入、输出头和归一化权重。需要让各入口接受合法策略、由第三节的 E2 给出推荐默认值，容量核算不因漏数而误判。本文采用"每台 DPU 的权重字节与每 token 的 KV 字节等于手推值、三区地址无重叠、容量不超预算、分片拼回去等于原权重形状"进行验收，三区指每台设备内存里的权重区、KV 区与激活区。

**R5 Qwen3-32B 本地分片形状的算子编译**

　　本功能点优先级为 P0。切分定了，每种本地分片形状都要能被 FlagTree 编译。`runtime/kernels.py:203-214` 的 `_compiled_linear_supports` 判断线性算子能否走编译内核，它只要求 K 不小于 16 且类型是 float16 或 float32，形状本身不再是拒绝理由；`opcompiler_bridge/oplevel_emitter.py:25` 对 11008 这类非 2 的幂的宽度靠目标标记放宽，Qwen3-32B 的 hidden 5120、本地中间宽 3200、k 与 v 输出宽 128 属于同类情形，但尚未实编。FlagTree 源码里与模型有关的只有注释和厂商 GML 的子块名，见 `lib/Dialect/TritonPIM/IR/Ops.cpp:1107-1109`。已装的包是 `flagtree-0.6.0+git0d7273ba`，11-13 13:00 构建；源码 HEAD a53187033 比它多一个提交，只改 `LowerPIMToEmitC.cpp`，增加 20 行、删除 5 行，已装二进制是否含这处改动未核实。需要按 E2 推荐的策略把全部本地分片形状导出并逐个编译，是否需要改 FlagTree 由 E6 的编译结果决定；厂商底层编译器闭源，在 FlagTree 仓库里只改本仓可控的部分。本文采用"全部本地分片形状都产出 pim mlir，放置结果文件记录的内容摘要与磁盘文件一致，执行时的内核路由退回计数为 0"进行验收。

**R6 genesim 图骨架与成本精化支持 Qwen3-32B**

　　本功能点优先级为 P0。图编译器这一段通了之后，模拟器要有对应的图骨架和成本数据。`genesim/src/ir/model_ir.py:1209` 的 `build_from_hf_config` 负责按 config 生成图骨架，它已经从 config 读 head_dim 并按 KV 头数生成分组结构；本轮用 `genesim/scripts/model_parser.py` 指向 Qwen3-32B 的目录实跑成功，得到 25,988 个算子、每层 408 个，llama2 是 6,852 与 216。它是单一的 Llama 结构，没有 q_norm 与 k_norm，`model_type` 在 `genesim/src/ir/model_ir.py:1224` 读出后没有分支。成本精化，即用算子编译产物给图骨架的每个算子填上成本，由 `genesim/scripts/refine_ir_with_flagtree.py` 完成，这个脚本按路径参数工作，本身不绑定模型。`genesim_bridge/placement_export.py:44-52` 的 `_ROLE_TO_WEIGHT_PATTERN` 负责给每个矩阵乘算子匹配投影身份，它按名字片段匹配，Qwen3 的权重名也是 `layers.N.self_attn.q_proj.weight` 的形式，可以命中；放置导出这一整步尚未实跑。两条成本路径在 llama2 上的覆盖数实测为：oplevel 路径有 6850 个算子的成本来自真实编译产物、2 个按公式估算，pimir 路径分别是 3296 个与 3556 个，按公式估算的算子下文叫走模板。需要让图骨架按 config 表达逐头归一化，表示方式由第三节的 E3 定；两条成本路径都能精化 Qwen3-32B 的图骨架；PU 映射、放置导出、成本精化三处的算子编号一致，PU 映射是逻辑设备到物理核的对应表。本文采用"图骨架的投影身份齐全、三处算子编号一致、成本扩展文件的覆盖统计不劣于 llama2 同一路径"进行验收。

**R7 genesim 仿真与显式模型入口**

　　本功能点优先级为 P0。有了图骨架和成本数据，最后要能一键跑完仿真，而且不能动到 llama2 的产物。`genesim/run_all.sh:40-46` 把图骨架、成本扩展文件和 trace 的文件名写死为 llama2_7b，trace 是冻结的请求序列；`genesim/run_all.sh:33` 写死模型目录。读脚本可知，把环境变量 `GENESIM_MODEL_DIR` 指向别的模型再跑它，`genesim/run_all.sh:83-86` 的新旧判断会认为图骨架过期，用新模型覆盖 `models/llama2_7b.ir`。`genesim/conf/ceva_64core_4e.yaml:37,265,268` 写死 llama2 的放置文件、精化 IR 和 trace。`scripts/run_full_pipeline.py:83,863,917,981,1145,2039,2684,2697` 写死 llama2_7b 文件名与模型目录，命令行没有模型参数。llama2 的一次仿真约 69 分钟，Qwen3-32B 的图骨架算子数是它的 3.8 倍，耗时须按第三节的 E5 实测。需要给两个入口加显式模型参数，参数名由设计定案，任务配置暂写作 `--model qwen3-32b`；产物文件名和目录都带模型名；llama2 的默认命令行为逐项不变。本文采用"Qwen3-32B 仿真的 completed_requests 等于 trace 的请求数、pim_capacity_fits 为 true、运行清单记录的输入摘要与本次产物一致，同时 llama2 默认命令产出的文件名与内容和改动前一致"进行验收。

**R8 真实 Qwen3-32B 的功能对拍**

　　本功能点优先级为 P0。前面各点在小配置上成立还不够，核心目标要求的是真实模型。llama2 的现行标准有两处：`tests/test_executor_llama2_7b.py:144-145` 要求 logits 最大偏差小于 0.2、平均偏差小于 0.02，`tests/test_natural_prompt_llama2_7b.py:39` 把参考结果 top-2 间距小于 0.1 的解码步视为打平。Qwen3-32B 的 707 个张量全是 bf16，而现有链路只收 fp16。本轮对全部 17 个分片做了位模式扫描：32,762,123,264 个权重转 fp16 后溢出 0 个、变成 0 的 65,509 个、落入非正规数的 129,738,994 个，占 0.40%，集中在第 0 到 7 层的 MLP；最大绝对值 26.75，出现在第 62 层的 input_layernorm。耗时方面，同类的 7B 用例一次 4 到 24 分钟，按参数量 4.9 倍、DPU 数 8 倍放大后，真模型用例估计在小时级，这一点尚未实测。需要把真模型用例单独标记、独立进程串行执行、只在收尾跑一次，至少在推荐策略下完成全模型 prefill 对拍、多步贪心解码和 KV 区比对。本文采用第三节的 E4 定下的标准进行验收：沿用 llama2 的容差与打平处理；若实测表明在 64 层、词表 151936 上不成立，就给出实测分布并转到第八节 U5，不得自行放宽阈值。

**R9 既有 llama2 支持面的逐项对应**

　　本功能点优先级为 P1。核心目标 G2 里"之前支持的 llama2 7b 都要支持 Qwen3-32B"需要一张逐项清单才能验收，只抽样不行。表 1 按"测试、全流程步骤、脚本、genesim、算子编译器"的顺序，列出 llama2 今天的每一项入口、它在 Qwen3-32B 上的对应物和当前状态。状态只有四种："已支持"必须有 Qwen3-32B 方面的实跑证据，"不适用"说明为什么只属 llama2，"需用户拍板"引到第八节的编号，"未覆盖"由本期补齐。表中"未覆盖"且不带拍板编号的行，全部落在 R1 到 R8 的范围内。清单的终版与每行的证据指针在最终技术文档里给出。

表 1　既有 llama2 支持面与 Qwen3-32B 对应物

| 序号 | llama2 今天的入口 | Qwen3-32B 的对应物 | 当前状态 | 证据 |
| --- | --- | --- | --- | --- |
| 1 | `tests/test_comm_llama2_7b.py`，8 个用例，通信计划表与收集、归约的数值 | 同主题的小配置与真模型用例 | 未覆盖 | 未实跑 |
| 2 | `tests/test_concurrency_llama2_7b.py`，2 个用例，并发依赖 | 同上 | 未覆盖 | 未实跑 |
| 3 | `tests/test_executor_llama2_7b.py`，3 个用例，整图 prefill 对拍与贪心解码 | 小配置与真模型对拍 | 未覆盖 | 探针：分组查询数值不符，tp2_pp1 下抛错 |
| 4 | `tests/test_kv_layout_llama2_7b.py`，3 个用例 | KV 布局与缓存对拍 | 未覆盖 | 探针：head_dim 取 80 时报错 |
| 5 | `tests/test_mem_planner_llama2_7b.py`，9 个用例 | 手推字节与三区检查 | 未覆盖 | 探针：tp8_pp8 每台字节数已测得 |
| 6 | `tests/test_natural_prompt_llama2_7b.py`，1 个用例 | 用 Qwen3 分词器的自然语言提示词对拍 | 未覆盖 | 未实跑 |
| 7 | `tests/test_opcompiler_e2e_llama2_7b.py`，3 个用例，编译内核端到端 | 小配置与真模型的编译内核端到端 | 未覆盖 | 未实跑 |
| 8 | `tests/test_spec_prop_llama2_7b.py`，6 个用例，切分传播 | 小配置与真模型的切分传播 | 未覆盖 | 探针：真实形状传播可过，118 条重分布边 |
| 9 | `tests/test_strategy_llama2_7b.py`，11 个用例，三类代表策略 | 合法策略集合下的推理、KV 与容量 | 未覆盖 | 探针：64 台上没有纯张量这一档 |
| 10 | `tests/test_genesim_bridge.py` 中 `test_refined_ir_preserves_structure` 的 2 个用例 | Qwen3 成本精化 IR 的结构用例 | 未覆盖 | 未实跑 |
| 11 | `tests/test_strategy.py` 中 `test_llama_strategies_enumerates_four_points_for_llama2_7b` | Qwen3-32B 的策略枚举用例 | 未覆盖 | 探针：无副本 4 种、带副本 3 种可行 |
| 12 | `tests/test_genesim_simulation.py` 中带 slow 标记的仿真冒烟用例 | Qwen3 配置的仿真冒烟用例 | 未覆盖 | 未实跑 |
| 13 | 全流程 A 步 `step_a_model_ir`，检查每个矩阵乘算子都有投影身份 | 用 Qwen3 的 config 生成图骨架 | 已支持 | 探针：实跑生成 25,988 个算子；逐头归一化的表示待 E3 |
| 14 | 全流程 0 步 `step_zero_pu_mapping` | Qwen3-32B 的切分方案文件 | 未覆盖 | 容量核算漏数，见 R4 |
| 15 | 全流程 B、C、D 步 `step_bcd_export` 及其自检 | 图编译、算子编译与放置结果 | 未覆盖 | 入口写死 llama2；探针：真实形状导出与切分传播可过 |
| 16 | 全流程 A2 步 `step_a2_refine_pimir_ir` | Qwen3 的成本精化，两条成本路径 | 未覆盖 | 未实跑 |
| 17 | 全流程 E 步 `step_e_simulate` 及其自检 | Qwen3 仿真与运行清单 | 未覆盖 | 未实跑 |
| 18 | CEVA 后端 `run_ceva`、`scripts/run_ceva_pipeline.sh`、`gml_bridge/` | 无 | 需用户拍板 U1 | 依赖只读的厂商工具，写死 llama2 |
| 19 | 全流程的 `--batch`、`--sweep`、`--pipeline-overlap`、`--weight-reuse`、`--kv-head-pin`、`--replicas` | 无 | 需用户拍板 U2 | 扩展能力 |
| 20 | `scripts/export_pp_placement.py` | 显式模型的放置导出 | 未覆盖 | 写死默认 IR、模型目录与模型类 |
| 21 | `genesim/scripts/export_fixed_pu_mapping.py` | Qwen3-32B 的切分方案 | 未覆盖 | 只数第 0 层权重 |
| 22 | `genesim/scripts/model_parser.py` | 同一脚本指向 Qwen3 目录 | 已支持 | 探针：实跑产出 39,127,267 字节的图骨架 |
| 23 | `genesim/scripts/refine_ir_with_flagtree.py` 的 ttir、pimir、oplevel 三档 | 指向 Qwen3 图骨架 | 未覆盖 | 脚本按路径参数工作，未实跑 |
| 24 | `genesim/run_all.sh` 第 1 步，图骨架与 trace | 带模型名的图骨架 | 未覆盖 | 写死文件名，换模型目录会覆盖 llama2 的图骨架 |
| 25 | `genesim/run_all.sh` 第 2 步，ttir 与 pimir 成本精化 | Qwen3 的成本精化 | 未覆盖 | 同上 |
| 26 | `genesim/run_all.sh` 第 3 步，仿真 | Qwen3 的仿真 | 未覆盖 | 同上 |
| 27 | `genesim/conf/sim_llama2_7b_*.yaml` 共 9 份 | Qwen3 的同族配置 | 未覆盖 | 均写死 llama2 的 IR、放置与 trace |
| 28 | `./run.sh --test`，`tests/sim` 52 个与 `tests/predictor` 7 个测试文件，加两个工具自测 | 新增以 Qwen3 小配置为夹具的用例 | 未覆盖 | 现有夹具都是 Llama 结构，必须保持通过 |
| 29 | `./run.sh` 不带参数的默认仿真 | 不提供默认，用显式模型参数或配置 | 不适用 | `run.sh:35` 的默认配置属于 llama2，必须保持 |
| 30 | `genesim/src/predictor/` 的预测器基准 | 无 | 不适用 | `collect.py:32-63` 固定用 Llama-7B 图骨架作训练数据 |
| 31 | FlagTree 按本地分片形状编译 | Qwen3-32B 的本地分片形状 | 未覆盖 | 见 R5 与 E6 |

### 2.2 核心流程

　　两个模型共用同一条流程。首先入口按显式模型参数找到模型目录，图骨架、权重切分和 KV 布局需要的结构参数都从 config.json 读取，这一步决定后面每一步的形状。随后图编译器导出 prefill 与 decode 两张静态图，decode 是逐个生成 token 的计算；权重被切分到各台 DPU，每个张量得到切分规格，即它落在哪台设备上、占哪一段，KV 区、权重区和激活区的地址也规划出来。接着主机编排器把编译结果写到 numpy 假后端上执行，并与单卡 PyTorch 对拍，这一步保证数值正确。在此之后，放置导出把每种本地分片形状交给 FlagTree 编译，得到内核和 pim mlir，并写成放置结果文件；genesim 用同一份 config 生成图骨架，成本精化按放置结果给每个算子填上成本。最后 genesim 仿真读取精化后的图骨架和冻结的请求序列，输出时延、吞吐和容量结论。前一步的产物是后一步的输入，所以任何一段静默退化都要变成非零退出码，这与 `scripts/run_full_pipeline.py:43-44` 的既有约定一致。

### 2.3 边界定义

　　包含范围有三类：三仓内把模型专用点改成由 config 驱动，补上分组查询注意力与逐头归一化两类计算；为 Qwen3-32B 新增显式入口、独立标记的测试和带模型名的产物；表 1 中标为"未覆盖"且不带拍板编号的全部行。只做稠密模型，依据是核心目标点名"Qwen3-32B 的稠密模型"。

　　不包含的范围及原因如下。不做 MoE、量化、训练，MoE 指混合专家结构；也不追求新的性能优化，这些都不在两条核心目标的文字之内，性能数字只要求能按既有评估方式产出并解释得通。GML 导出与 CEVA 厂商链路在原文里没有被点名，而且依赖只读的厂商工具，CEVA 是厂商的硬件平台，这一路包括 `gml_bridge/`、`scripts/export_gml.py`、`scripts/run_ceva_pipeline.sh`，拍板前不纳入，见 U1。多 batch、DP 副本、逐槽 prefill、流水重叠、权重复用、KV 头钉扎、调优回路、相位评估、多 CEVA 级联是九项扩展能力，名字沿用仓库里的叫法，都是后来在 llama2 上叠加的功能，拍板前只保证基础路径，见 U2。历史命名不改，见 U7。三仓之外的目录全部只读，用户没有下令就不做任何 git 提交。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　改动必须落在具体文件上。本轮用不区分大小写的 llama 关键字搜遍三个仓库的非测试源码，flagos-pim-compiler 命中 52 个源码文件，不含 tests、docs、tune 与 examples；genesim 命中 14 个；FlagTree 命中 7 个文件，全部是注释与字符串常量。逐条归类后如表 2 所示，其中最要紧的发现是：真正会让 Qwen3-32B 算错或跑不通的几处，多数不带 llama 字样，靠关键字搜不到。表中"只属 llama2"的行各自对应一个待拍板事项，拍板前不改动。

表 2　模型专用点归类

| 归类 | 位置 | 说明 |
| --- | --- | --- |
| 必须泛化 | `runtime/compile.py:318`、`contracts/compile_slots.py:32` | 按 hidden 除以头数推 head_dim |
| 必须泛化 | `runtime/kernels.py:1387-1409`、`graph/partition.py:38`、`runtime/kernels.py:1160`、`opcompiler_bridge/driver.py:793-798` | 分组查询注意力算错、广播留主机、单段拼接抛错，均不在关键字命中里 |
| 必须泛化 | `graph/strategy.py:12-21`、`graph/spec_prop.py:279-281` | 权重切分规则缺 q_norm 与 k_norm，现靠默认分支复制 |
| 必须泛化 | `paths.json`、`genesim_bridge/paths.py:19,93-98` | 只有 llama2 的模型目录 |
| 必须泛化 | `scripts/run_full_pipeline.py:83,863,917,981,1145,2039,2684,2697,2801`、`scripts/export_pp_placement.py:165,203,211-215,278` | 写死 llama2_7b 文件名、模型目录与模型类 |
| 必须泛化 | `genesim/run_all.sh:33,40-46,116,132,134`、`genesim/conf/ceva_64core_4e.yaml:37,265,268` | 写死模型目录、文件名与 trace |
| 必须泛化 | `genesim/src/ir/model_ir.py:1209-2335`、`genesim/scripts/export_fixed_pu_mapping.py:180-227` | 图骨架缺逐头归一化；容量核算漏数 |
| 待拍板，默认不改 | `gml_bridge/sharding.py:97`、`scripts/tokens_target_roofline.py:90`、`scripts/dimm_roofline_sweep.py:43`；`scripts/export_gml.py:63`、`scripts/verify_gml_artifact.py:499`、`scripts/verify_cpu_only.sh:166`、`scripts/phase_capacity_table.py:51` | 另外 3 处 head_dim 推导与 4 处写死模型类，分布在 GML 链路和评估脚本里，见 U1、U2 |
| 只属 llama2 | `gml_bridge/` 其余文件、`contracts/gml_*.py`、`contracts/op_semantics.py:54`、`graph/fuse_rope.py`、`graph/fuse_pim.py:312-322` | 服务厂商 GML，`Llama2Activation` 是厂商的算子类型名；见 U1 |
| 只属 llama2 | `tune/` 与 `examples/tune/` 下的代码和配置、`cascade/eval.py`、`scripts/phase_*`、`scripts/run_phase_bench.sh` | 扩展能力与相位评估，见 U2 |
| 只属 llama2 | `genesim/src/predictor/collect.py:32-63`、`genesim/src/predictor/benchmark.py:4,1319` | 预测器基准固定用 Llama-7B 图骨架作训练数据 |
| 仅命名或注释 | `compile_llama2`、`llama_strategy`、`llama_strategies`、`llama_shard_config`、`PositionalLlama`、`pytest.ini` 的分组名；`opcompiler_bridge/`、`genesim_bridge/` 与 FlagTree 源码里以 llama2 形状举例的注释；各脚本的帮助文本 | 行为与模型无关；是否改名见 U7 |

2. **潜在技术风险与应对建议**

　　装载精度是第一类风险。Qwen3-32B 的权重是 bf16，而 numpy 没有 bf16，类型集合也只收 fp16 与 fp32，所以只能按 fp16 装载。全量扫描表明没有溢出，但有 0.40% 的权重会落进 fp16 的非正规数范围，非正规数是绝对值极小、精度位数变少的浮点数；这部分对 logits 的影响要由表 6 的 E1 用真模型实测 fp16 与 bf16 的偏差来定，若对拍标准因此达不到，转到 U5，不自行放宽阈值。

　　切分约束收窄和耗时是第二类风险。llama2 现行的 tp16_pp4 对 Qwen3-32B 不合法，候选策略变少之后还要验证图编译能否通过、各段负载是否均衡。耗时上，llama2 一次仿真约 69 分钟，Qwen3-32B 的图骨架算子数是它的 3.8 倍，真模型的 numpy 对拍估计在小时级。应对办法是先小后大：探路一律用合成小配置，或加 `--skip-simulation`、`--max-requests`；小时级命令只在收尾各跑一次。

　　产物被覆盖是第三类风险，有三处。入口改造完成之前，不能把 `GENESIM_MODEL_DIR` 指向 Qwen3-32B 去跑 `genesim/run_all.sh`，否则会覆盖 `models/llama2_7b.ir`。`scripts/run_full_pipeline.py` 的默认输出目录是 `test-results/full-pipeline`，跑 Qwen3-32B 必须用 `--log-dir` 另开目录。`tests/conftest.py:88-103,138-177` 的会话钩子在会话开始时删除、结束时重写 `test-results/pytest-latest.md`，连只收集都会把它重写成全部未运行，所以只收集必须带 `--noconftest`。另外 `genesim/run.sh` 的 `clean_artifacts` 会删除 results、pim_traces、traces 和 models 下的全部 .ir，全程禁止执行 `./run.sh --clean`。

　　工具链与流程约束是第四类风险。已装的 FlagTree 包与源码 HEAD 差一个提交，源码改了必须重装才生效，而安装目录在本任务里只读，处置见 U4。`flagos-pim-compiler` 的源码摘要参与成本精化的复用判断，源码一改，`./run_all.sh` 就会重新精化，这是预期行为，不要为了省时间绕过。根分区只剩 27G，临时产物要放到 /data2。收尾的各条命令合计很可能超过评审修复阶段单次调用 300 分钟的上限，评审修复阶段是流程里评审方反复挑问题、开发方逐条修复的那一步，所以需要拆成多次调用并分别留下退出码、起止时间与输出落点。

3. **模型结构差异事实底稿**

　　下游设计需要一份逐字段、逐类张量的差异表作为事实依据。表 3 对比两份 config.json 的字段，表 4 对比权重文件里的张量，两张表都来自实测，只读权重文件开头的张量清单，不读权重数据。除表 3 列出的字段之外，Qwen3-32B 的旋转位置编码公式、门控激活与 Llama 相同。

表 3　config.json 字段差异

| 字段 | Llama-2-7b-hf | Qwen3-32B | 对现有链路的影响 |
| --- | --- | --- | --- |
| architectures | LlamaForCausalLM | Qwen3ForCausalLM | 写死模型类的加载点要按它选类 |
| num_hidden_layers | 32 | 64 | 层数翻倍，流水段的层划分随之变化 |
| hidden_size | 4096 | 5120 | 不是 2 的幂 |
| num_attention_heads | 32 | 64 | 查询头数是 KV 头数的 8 倍 |
| num_key_value_heads | 32 | 8 | 段内张量并行宽度不能超过 8 |
| head_dim | 没有这个字段，隐含 128 | 128 | 不能再用 hidden 除以头数来推，那样得 80 |
| q 投影输出宽 | 4096，等于 hidden | 8192，不等于 hidden | o 投影的输入宽随之变成 8192 |
| intermediate_size | 11008 | 25600 | 分块后的本地中间宽是 3200 |
| vocab_size | 32000 | 151936 | 输出头按列切到 8 台时每台 18992 行 |
| rms_norm_eps | 1e-5 | 1e-6 | 写死 1e-5 的回退值会算错 |
| rope_theta | 10000 | 1000000 | 位置编码公式相同，频率表不同 |
| torch_dtype | float16 | bfloat16 | numpy 没有 bf16，现有链路不收 |
| attention_bias、tie_word_embeddings、hidden_act | false、false、silu | 相同 | 无影响 |
| 逐头归一化 | 没有 | 每层 q_norm 与 k_norm 各一个 | 每层多两条 RMSNorm 链、18 个算子 |

表 4　权重张量差异

| 张量类别 | Llama-2-7b-hf | Qwen3-32B |
| --- | --- | --- |
| 词嵌入与输出头 | 各 [32000, 4096]，fp16 | 各 [151936, 5120]，bf16，不共享 |
| model.norm.weight | [4096]，fp16 | [5120]，bf16 |
| 每层的 input_layernorm 与 post_attention_layernorm | 各 [4096]，fp16，32 层 | 各 [5120]，bf16，64 层 |
| q_proj.weight | [4096, 4096] | [8192, 5120] |
| k_proj.weight 与 v_proj.weight | [4096, 4096] | [1024, 5120] |
| o_proj.weight | [4096, 4096] | [5120, 8192] |
| gate_proj.weight 与 up_proj.weight | [11008, 4096] | [25600, 5120] |
| down_proj.weight | [4096, 11008] | [5120, 25600] |
| q_norm.weight 与 k_norm.weight | 没有 | 各 [128]，bf16 |
| rotary_emb.inv_freq | 32 个 [64]，fp32，存在权重文件里 | 权重文件里没有，由 transformers 现算 |
| 张量总数与参数量 | 323 个张量，参数 6,738,415,616 | 707 个张量全是 bf16，参数 32,762,123,264 |

　　导出图方面也有实测。小配置探针取 2 层、hidden 256、head_dim 为 32 与 48 两种，Llama 导出 145 个算子节点，Qwen3 导出 197 个，两者算子种类集合相同，Qwen3 没有新增算子种类。真实形状探针取 8 层真实维度、零权重，序列长 8 的 prefill 图与序列长 1 的 decode 图各 793 个节点；每层算子种类序列与各算子输出的维数序列，在小配置与真实形状之间逐项一致，每层 83 个算子，各层之间也一致。也就是说，真实模型的导出图与小配置探针的结构相同、只是形状不同，小配置可以作为探路工具。

4. **llama2 基线**

　　"llama2 不回归"需要改动前的数字作对照。本轮核对过提交记录：快速回归报告之后没有任何代码改动；全量回归与两个一键入口的报告之后只有两次提交，ce24616 只改 `paths.json` 的本机路径，20f4334 只改 `run_all.sh` 的默认路径、`.gitignore` 并把冻结 trace 入库，都不影响行为，所以表 5 的落盘报告可以直接当基线，不必补跑。全流程的成本精化在本机自动走 oplevel 路径，即只编译不执行；`run_all.sh` 走 pimir 路径，即实际运行算子来测量，所以两条入口的基线数字不同。三个仓库的基线是 flagos-pim-compiler 的 main@ce24616、genesim 的 fjg-dev@20f4334、FlagTree 的 develop@a53187033，工作区除本需求的文档外是干净的。

表 5　llama2 基线

| 项目 | 实测结果 | 时间与证据 |
| --- | --- | --- |
| 快速回归 | 2732 通过、0 失败、9 跳过，185.78 秒 | 2026-12-08 17:05，`test-results/pytest-latest.md` |
| llama2 7B 全量回归 | 48 个用例全部通过，1484.49 秒 | 2026-12-07 19:40，`test-results/pytest-llama2_7b-20261207.md` |
| 全流程 `run_full_pipeline.py --num-stages 4` | 约 73 分钟，其中仿真约 69 分钟，成本精化走 oplevel | 2026-12-08 13:40 至 14:53，`test-results/full-pipeline/` 下的日志 |
| `genesim/run_all.sh` | 仿真约 65 分钟，成本精化走 pimir | 2026-12-08 14:45，`genesim/results/summary.json` |
| 全流程仿真指标 | 请求数 10，首 token 平均 1108.37 秒，每 token 平均 2.3565 秒，吞吐 4.9688 token 每秒，容量装得下，最大常驻 530,792,448 字节 | `test-results/full-pipeline/work/results/summary.json` |
| `run_all.sh` 仿真指标 | 请求数 10，首 token 平均 1132.66 秒，每 token 平均 2.3946 秒，吞吐 4.8858 token 每秒，容量结论相同 | `genesim/results/summary.json` |

　　产物层的对照要用文件指纹。下列是需求阶段记录的 sha256 前 16 位，路径相对各仓库根目录，改动后的同名产物要与之比对；pim mlir 要求逐字节一致，IR 与放置结果按算子数值一致。

```text
genesim/models/llama2_7b.ir                                1122cba75d37c13c
genesim/models/llama2_7b_pimir.ir                          c28fe311decd1df5
genesim/models/llama2_7b_flagtree.ir                       b4a1b90ac67d5d90
genesim/models/llama2_7b_tp16_pp4_placed.ir                915a0dd980915f30
genesim/models/llama2_7b_tp16_pp4_placement.json           45f980953bb8a003
genesim/models/llama2_7b_pimir_extensions.json             88121dd0c761b9fd
genesim/traces/llama2_7b.trace                             430a9ddce4bec6b4
genesim/conf/ceva_64core_4e.yaml                           4c87ecfd8ef2f5ab
genesim/results/summary.json                               bfc9b5a794cef6d7
flagos-pim-compiler/test-results/full-pipeline/work/models/llama2_7b_pimir.ir            5d0c87e8bd762e5c
flagos-pim-compiler/test-results/full-pipeline/work/models/llama2_7b_tp16_pp4_placement.json  8b6a401ab67da50b
flagos-pim-compiler/test-results/full-pipeline/work/results/summary.json                  e3742c5fe4fde38e
```

5. **由下游原型验证的选择**

　　有些选择靠读代码定不了，要等设计阶段用原型拿到数据再给推荐。表 6 的七个事项是设计阶段必须完成的实验，每个都要先做原型、再给推荐，推荐连同对照表与原始输出写进设计文档。其中 E2 与 E5 的推荐值经用户确认后才成为默认，见 U6；其余推荐的采纳属于设计内的可逆决定。需求阶段已有的证据一并列在表里，实验必须用自己的命令复现之后才能引用。

表 6　由下游原型验证的选择

| 编号 | 要定的事 | 候选 | 判据 | 需求阶段已有的证据 |
| --- | --- | --- | --- | --- |
| E1 | 装载精度 | 装载时转 fp16；或保持 bf16 并给类型、内核、numpy 镜像补 bf16 | 溢出、下溢、非正规数计数；fp16 与 bf16 的 logits 偏差；对拍能否达标 | 全量扫描：溢出 0 个，变 0 共 65,509 个，非正规数占 0.40%；保持 bf16 要动类型集合、numpy 镜像与内核降级 |
| E2 | 切分策略 | 64 台 DPU 上全部合法组合，必要时加副本 | 图编译能否通过；容量表；同一份冻结 trace 下的时延与吞吐；段间负载是否均衡 | tp16_pp4 不可用；无副本 4 种、带副本 3 种可行；tp8_pp8 的每台字节数已测得 |
| E3 | 逐头归一化在 genesim 的表示与计价 | 不单列；每层加两个归一化算子；并入相邻算子的成本 | 实测代价占每层的比例；对算子编号对齐的改动面；走模板的算子数 | 现有图骨架不含它；真实导出图每层多两条归一化链 |
| E4 | 对拍标准 | 沿用 llama2 的容差与打平处理 | 在 64 层、词表 151936 上是否成立 | 未测；不成立则转 U5 |
| E5 | 探路配置与资源台账 | 合成小配置的层数与宽度；`--skip-simulation` 与 `--max-requests` | 小配置能否在秒级到分钟级复现真模型的每一类故障；各步耗时、峰值内存、磁盘占用 | 真实维度 8 层零权重模型构建 3.6 秒、导出 3.1 秒、常驻内存 10.5 GiB；热缓存下扫描 62GB 用 8.6 秒，冷读速度未测 |
| E6 | 算子编译器是否要改 | 不改；或列出编译失败的形状后再议 | 全部本地分片形状的编译结果 | 未实编；已装包与源码差一个提交 |
| E7 | 性能数字的合理性，诊断项 | 不作阻塞判据 | 只算读写权重的理论最低耗时；同一份 trace 下的跨模型比值；段间均衡；走模板的占比 | llama2 基线：oplevel 走模板的 2 个，pimir 3556 个 |

## 四、非功能需求

　　可复现性方面，探路用的小配置要固定并写进测试夹具，测试夹具是测试公用的准备代码；随机权重用固定种子，性能评估沿用冻结的请求序列。每条命令都要记录退出码、起止时间、耗时与输出落点，探针脚本放在仓库之外。

　　可审计性方面，数值正确的证据来自测试断言与 pytest 报告；性能数字来自 `genesim/results/run_manifest.json` 记录的输入摘要、工具摘要与编译器指纹；只读目录在加载前后各做一次文件清单对比，需求阶段 Qwen3-32B 模型目录的清单摘要是 84 个文件、以 fd5b6c6b94a81a66 开头。评审方要自己重跑命令，并从原始材料复算结构差异、手推字节与基线对比，不照抄开发方文档里的数。

　　兼容性方面，llama2 7b 的兼容是硬约束：既有行为与既有测试必须保持通过，不得靠删除、跳过或放宽既有用例让新功能通过；llama2 仍是默认模型，Qwen3-32B 只通过新增的显式入口选择。代码量遵守 `flagos-pim-compiler/CLAUDE.md` 与 `FlagTree/claude.md` 的约定：先搜索再写，最小实现，不预造抽象，不写防御性兜底，删优于加。FlagTree 若有改动，要同步更新它的 `claude.md` 与 `README.md`。

　　产物隔离方面，Qwen3-32B 的文件名与目录都带模型名，不得覆盖或删除 llama2 的产物。genesim 的虚拟环境与生成产物不入 git，一律直连原仓运行，不建 worktree，worktree 是 git 的另一份工作目录。`docs/spec.md` 在本机只是 91 字节的指针文件，指向不存在的路径，方案依据以代码、`docs/spec-index.md` 与既有文档为准。

## 五、验收标准

1. **回归判据**

　　回归命令逐条照录任务配置的验证命令清单，按仓库归类并标注执行频率。通过条件是：通过数不少于基线，失败数为 0，跳过数的变化逐条解释。Qwen3-32B 的真模型对拍用例要带单独的 marker，marker 是 pytest 里给用例打的标签，标签名暂定 qwen3_32b。

```bash
# 每个新 shell 先激活环境
source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh

# flagos-pim-compiler 快速回归，适合频繁跑；基线 2732 passed / 9 skipped，约 3 分钟
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && python -m pytest tests/ -q -k "not llama2_7b"

# flagos-pim-compiler llama2 7B 全量回归，只在收尾跑一次
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && python -m pytest tests/ -q -k "llama2_7b"

# Qwen3-32B 功能对拍，单独 marker qwen3_32b，只在收尾跑一次；选择表达式以设计定案为准
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && python -m pytest tests/ -q -k "qwen3_32b"

# llama2 7B 全流程，必须保持可用，只在收尾跑一次
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 4

# Qwen3-32B 全流程，探路加 --skip-simulation 验证接线，真仿真只在收尾跑一次；参数名以设计定案为准
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python scripts/run_full_pipeline.py --num-stages 4 --model qwen3-32b

# genesim 回归，适合频繁跑
cd /data2/jgfeng_data2/ywci/genesim && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && ./run.sh --test

# genesim 全流程，只在收尾跑一次；llama2 默认行为不变
cd /data2/jgfeng_data2/ywci/genesim && ./run_all.sh
```

　　执行纪律有四条。小时级命令禁止反复执行；每条命令记录退出码、起止时间、耗时和输出落点；没执行的不得写成通过；默认快速回归不得加载 62GB 权重，用下面的补充核对证明。只收集必须带 `--noconftest`，否则基线报告会被重写。三项补充核对在同一个 shell 里执行，输出文件放在不入库的 `test-results/` 下。

```bash
# 补充核对一：默认快速回归的选中集合里没有 Qwen3-32B 真模型用例，最后一行的输出必须为 0
# 小配置用例不要打 qwen3_32b 标记，否则会被算进这个交集
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ --collect-only -q -k "not llama2_7b" --noconftest > test-results/collect-quick.txt
python -m pytest tests/ --collect-only -q -m qwen3_32b --noconftest > test-results/collect-qwen3-real.txt
grep -Fxf test-results/collect-qwen3-real.txt test-results/collect-quick.txt | wc -l

# 补充核对二：只读目录加载前后文件清单一致，两次输出的摘要相同
find /data2/pengcheng-models/models/Qwen3-32B -type f -printf '%s %p\n' | sort -k2 | sha256sum

# 补充核对三：三仓没有新提交，HEAD 仍是基线的 ce24616、20f4334、a53187033
git -C /data2/jgfeng_data2/ywci/flagos-pim-compiler rev-parse --short HEAD
git -C /data2/jgfeng_data2/ywci/genesim rev-parse --short HEAD
git -C /data2/jgfeng_data2/ywci/flagOS-installers/FlagTree rev-parse --short HEAD
```

2. **快速端到端验收**

　　探路场景用合成的小 Qwen3 配置，随机权重、fp16。小配置必须保留真实模型的全部结构特征：head_dim 是 2 的幂但不等于 hidden 除以头数，例如 hidden 512、16 个查询头、head_dim 64；KV 头数是查询头数的四分之一；带 q_norm 与 k_norm；输出头与词嵌入不共享。输入是十几到几十个 token 的短序列，序列长度的取值参照既有小配置用例。执行方式是把 R1 到 R4 的判据写成快速回归里的用例，反复跑到通过。结构检查有四项：导出不出现 graph break，即计算图没有被断成多段；每个张量节点都有切分规格；三区地址无重叠；分片拼回去等于原权重形状。全流程的接线用真模型加 `--skip-simulation` 探路，产出落到带模型名的独立目录。

3. **逐项验收条件**

　　R1、R2、R3、R4 的判据写在各自的功能点里，由小配置用例和真模型用例共同证明。真模型方面的凭据有四组。numpy 功能仿真：至少在 E2 推荐的策略下，全模型 prefill 的 logits 与单卡 PyTorch 逐元素对齐，多步贪心解码与 transformers 库的 generate 函数逐 token 一致，打平步按 `tests/test_natural_prompt_llama2_7b.py:39` 的间距处理，KV 区与参考实现的缓存一致，内核路由退回计数为 0；是否像 llama2 那样覆盖三类策略，由设计按耗时定并写明。图编译：每台 DPU 的权重字节与每 token 的 KV 字节等于手推值，容量不超预算。算子编译：全部本地分片形状都产出 pim mlir。genesim：PU 映射、放置导出、成本精化三处的算子编号一致，两条成本路径都通，仿真 completed_requests 等于 trace 的请求数。

　　R5 到 R9 的判据同样写在功能点里。关键用例要有反向对照：故意把 head_dim 按 hidden 除以头数取成 80、故意去掉 q_norm，对应用例必须变红，并把这一次变红记录下来，证明用例有分辨力。表 1 的每一行在收尾时更新状态并补上证据指针，不得留空白，也不得写"应当可以"。

4. **性能判据**

　　本期不追求新的性能优化，性能方面只要求 Qwen3-32B 在推荐策略下、用冻结的请求序列产出首 token 时延、每 token 时延、吞吐与容量结论，并注明数字来自哪条成本路径。合理性按 E7 作诊断，不作阻塞判据：每步解码时间不低于每台 DPU 常驻权重字节除以该核访存带宽这个下界；与 llama2 在同一份 trace 下的比值能被层数、宽度、并行度的差异解释；各流水段负载是否均衡要给出数字；成本扩展文件里走模板的算子占比不高于 llama2 同一路径。偏差要解释，解释不了的要查。仿真的结果成熟度是模型预测值，不是实测值，报告时如实标注。

5. **不回归判据**

　　llama2 不回归要从三层证明。源码层，既有 llama2 测试的断言不得删、改、放宽、跳过，对既有测试文件的每一处改动单独列出理由。产物层，改动后重新生成的 llama2 产物与表 5 及其后的指纹对比，有差异就逐条解释来源。命令层，上面的回归命令在改动后重跑，结果不劣于基线。

　　下列情形一律判为验收无效：没执行的命令写成通过；被缩减的运行，比如带 `--max-requests`、`--skip-simulation`、只用单层或短序列的运行，报成全量通过；删改放宽既有 llama2 用例后得到的通过；Qwen3-32B 的产物覆盖了 llama2 的产物文件；FlagTree 改了源码却没有重装就声称生效；把 `docs/spec.md` 当作方案依据。

## 六、调研补充信息

　　无。本需求不涉及需要网络检索的技术选型，依据全部来自三个仓库的代码、本轮实测与已装 transformers 4.57.6 的源码，其中 Qwen3 的前向语义见 `transformers/models/qwen3/modeling_qwen3.py:165,183-184,200-201`。

## 七、本轮实测对既有结论的修正

1. 原文称"快速回归，约 16 秒，232 个用例"。实测同一条命令选中 2741 个用例，2732 通过、9 跳过，耗时 185.78 秒，证据是 2026-12-08 17:05 的 `test-results/pytest-latest.md`。原文数字不动，验收以实测为准。  
2. 任务配置称 llama2 7B 全量回归"历史约 2.5 小时"。落盘报告 2026-12-07 实测 48 个用例全部通过，耗时 1484.49 秒，约 25 分钟。  
3. 原文的"完整一轮 genesim->图编译/算子编译->genesim"。`scripts/run_full_pipeline.py --num-stages 4` 实测约 73 分钟，其中仿真约 69 分钟；成本精化因本机无 GPU 自动改走 oplevel，而 `genesim/run_all.sh` 仍走 pimir，两条路径的基线数字不同。  
4. 锐化后的任务说明称 head_dim"取错了不报错、只算错"。实测在真实形状与小配置下，按 hidden 除以头数得到的 head_dim 都会让 `memory/kv_layout.py` 的 `kv_specs_from_placement` 显式抛错，见 R1。所以本期要修的是让它读对；反向对照用例仍然需要，用来证明用例有分辨力。  
5. 补充要求称 `graph/fuse_pim.py` 的"RMSNorm/尺度匹配注释假设 head_dim 等于 hidden 除以头数"。该注释实际在吸收注意力定标的函数 `_absorb_attention_scale` 里，即 `graph/fuse_pim.py:312-322`，代码从缩放系数反解 head_dim 并要求它是不小于 8 的 2 的幂，没有读 hidden 或头数。它对 Qwen3-32B 的 128 成立；锐化阶段的小配置探针把 head_dim 取成 48，不是 2 的幂，在这条判据上与真实模型不同类，本期探路配置应改取 2 的幂。  
6. 锐化后的任务说明把投影身份匹配与 genesim 图骨架生成都列为"只对 llama2 成立的假设"。实测前者按名字片段匹配，Qwen3 的权重名形式相同；后者已经从 config 读 head_dim 并按 KV 头数生成分组结构，脚本实跑成功。两者真正缺的只有逐头归一化的表示，见 E3。  
7. 静态扫描的 Llama 专用点清单没有覆盖两个更靠前的功能问题：分组查询注意力在 numpy 功能仿真上数值错误，张量并行下 k 与 v 投影只有一个分块时拼接内核抛错，见 R2。Llama-2-7b-hf 是 32 个 KV 头配 32 个查询头的结构，所以既有真实模型用例从未触发。  
8. 关于 `graph/fuse_pim.py` 的 RMSNorm 折叠会不会把 q_norm 与 k_norm 折进去。实测 `fuse_for_pim` 不看张量维数，真实形状下它们各被标成一个 RMSNorm 融合节点，锚点在四维张量上；这一步只在 GML 导出和放置导出里被调用，numpy 执行路径不经过它。

## 八、待确认事项

1. **U1 GML 导出与 CEVA 厂商链路是否纳入。** 原文点名的是图编译、算子编译、genesim 仿真和 numpy 功能仿真；`gml_bridge/`、`scripts/export_gml.py`、`scripts/run_ceva_pipeline.sh` 这一路同样写死了 llama2，并依赖 `/data/fjg/ceva` 下的厂商工具。拍板前不纳入，表 1 第 18 行按未覆盖处理。  
2. **U2 在 llama2 上叠加的扩展能力是否要求同等支持。** 包括多 batch 与合批扫参、DP 副本、逐槽 prefill、流水重叠、权重复用、KV 头钉扎、调优回路、相位评估、多 CEVA 级联。拍板前只保证基础路径，即单请求流、单副本、默认执行策略；扩展能力逐项实测后标状态，不为它们写模型专用代码。  
3. **U3 性能数字的标准。** 其一，`genesim/conf/ceva_64core_4e.yaml:56` 起的厂商设备系数只对 llama2 的形状标定过，记录里绑定着形状与配置摘要，跨形状会被拒绝。拍板前不套用，结果注明未经设备校正。其二，对外报告的负载沿用冻结的 `traces/llama2_7b.trace`，它是 10 个合成请求，token 编号只是占位，便于跨模型对比；另附一份新 trace 的数字作参考。  
4. **U4 算子编译器源码改动的生效途径。** 安装目录 `flagOS-installed/flagTree` 在本任务里只读，源码改了必须重装才生效。已装包是 git0d7273ba，源码 HEAD 是 a53187033，两者只差一个提交。拍板前先核实差异；确实要改就停下回报，不自行重装。  
5. **U5 精度与验收标准。** 仅当 E1 或 E4 得出否定结论时触发：是否投入 bf16 全链路支持，Qwen3-32B 的对拍阈值怎么定。需求阶段已知转 fp16 无溢出，但 fp16 与 bf16 的 logits 偏差、64 层下的容差是否成立都尚未实测。拍板前不放宽阈值。  
6. **U6 默认值定稿。** Qwen3-32B 的默认切分策略与全流程的默认参数，由 E2 与 E5 给出推荐后经用户确认生效。拍板前推荐值只写进文档，入口参数必须显式给出。  
7. **U7 历史命名是否改成通用名。** `compile_llama2`、`llama_strategy`、`llama2_7b_*` 这些名字保持不动只改行为，还是顺势改名，纯属偏好。拍板前不改名。  
8. **U8 收尾命令的时长上限。** llama2 的仿真约 69 分钟，Qwen3-32B 的图骨架算子数是它的 3.8 倍，真模型对拍估计在小时级，收尾各条命令合计很可能超过评审修复阶段单次调用 300 分钟的上限。拍板前按全量执行，需要时拆成多次调用并如实记录；若允许用 `--max-requests` 缩减仿真请求数，请明确可接受的最小规模。

## 九、附原始需求描述

利用：~/.claude/skills/dev-flow ，端到端实现（完成需求分析，设计，编码和迭代评审全流程，输出需求，设计，编码，以及最终的技术文档）如下功能：

背景：
当前存算一体编译框架已经支持了llama2 7b推理框架。

目标：
适配支持Qwen3-32B的稠密模型。
1.走通图编译、算子编译、genesim仿真的Qwen3-32B的稠密模型全流程；
2.同时兼容llama2 7b和Qwen3-32B的稠密模型，从功能仿真（numpy），到性能评估（genesim）之前支持的llama2 7b都要支持Qwen3-32B。

思路：
开发采用glm5.4 AI agent:claude --dangerously-skip-permissions --settings ~/.claude/settings.json.glm
测试采用deepseek AI agent：claude --dangerously-skip-permissions

涉及代码：
/data2/jgfeng_data2/ywci/flagos-pim-compiler  图编译器
/data2/jgfeng_data2/ywci/genesim  模拟器
/data2/jgfeng_data2/ywci/flagOS-installers/FlagTree  算子编译器

大模型存储位置：/data2/pengcheng-models/models/Qwen3-32B

验证满足：
```
pim-compier:
source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh
# 快速回归，约 16 秒，232 个用例
python -m pytest tests/ -q -k "not llama2_7b"

# 7B 全量，另开一轮
python -m pytest tests/ -q -k "llama2_7b"

完整一轮 genesim->图编译/算子编译->genesim
python scripts/run_full_pipeline.py --num-stages 4

genesim：
source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh
 ./run.sh --test
./run_all.sh
```

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |
| --- | --- | --- |
| 存算一体 | 存储单元本身就做计算的组织方式 | 速览 |
| DPU | 存算一体的处理单元，本需求里一台设备对应一个核 | 一、1.1 |
| 图编译器 | 把模型翻译成计算图并决定数据怎么切分到各台设备的程序，即 flagos-pim-compiler | 一、1.1 |
| 主机编排器 | 按编译结果逐步下发命令的运行时程序 | 一、1.1 |
| numpy 假后端 | 用 numpy 模拟设备内存与计算的执行环境，也叫 numpy 功能仿真 | 一、1.1 |
| 对拍 | 把两份实现的结果逐元素比对 | 一、1.1 |
| 本地分片形状 | 一台设备上实际拿到的矩阵形状 | 一、1.1 |
| 内核 | 设备上执行的一段程序 | 一、1.1 |
| pim mlir | 描述存算一体操作的中间表示文件 | 一、1.1 |
| 图骨架 | 只含算子类型与形状的模型结构，genesim 据此算成本 | 一、1.1 |
| IR | 中间表示文件，图骨架与成本精化结果都存成这种文件 | 一、1.1 |
| config | 模型的配置文件 config.json | 一、1.1 |
| head_dim | 每个注意力头的向量长度 | 一、1.1 |
| 查询头与 KV 头 | 注意力里分别来自查询、键和值的头，一组内一个 KV 头服务多个查询头 | 一、1.1 |
| 逐头归一化 | 对每个注意力头单独做的归一化，Qwen3 的 q_norm 与 k_norm | 一、1.1 |
| bf16 与 fp16 | 两种 16 位浮点数，bf16 取值范围大、精度位数少，numpy 没有 bf16 | 一、1.1 |
| 探针 | 放在仓库之外的一次性验证脚本 | 一、1.1 |
| 切分策略 | 规定每层权重怎么分给各台 DPU 的方案 | 二、R1 |
| 手推值 | 按 config.json 用算式人工算出的数，用来核对程序输出 | 二、R1 |
| 分组查询注意力 | KV 头数少于查询头数的注意力结构 | 二、R2 |
| tp 与 pp | 张量并行把一层的权重切给多台设备一起算，流水并行把不同层放到不同设备；tp8_pp8 表示段内 8 台张量并行、分 8 个流水段 | 二、R2 |
| prefill 与 decode | 一次处理整段输入的计算与逐个生成 token 的计算 | 二、R2 |
| logits | 模型对每个词给出的打分 | 二、R2 |
| 贪心解码 | 每步取打分最高的词的生成方式 | 二、R2 |
| 内核路由退回计数 | 本该走编译内核却退回 numpy 实现的次数 | 二、R2 |
| RMSNorm | 按均方根归一化再乘权重的归一化方法 | 二、R3 |
| 流水段 | 按层划分的一组设备 | 二、R3 |
| GML | 厂商的图格式，CEVA 厂商链路的输入 | 二、R3 |
| 放置导出 | 把切分与编译结果写成放置结果文件的那一步 | 二、R3 |
| 放置结果文件 | 记录每个算子落在哪台设备、本地形状与编译产物的文件 | 二、R3 |
| numpy 镜像内核 | 与编译内核同功能的 numpy 实现 | 二、R3 |
| 反向对照 | 故意制造错误，确认对应用例会失败 | 二、R3 |
| 副本 | 整套模型复制多份以提高吞吐，也叫 DP 副本 | 二、R4 |
| 三区 | 每台设备内存里的权重区、KV 区与激活区 | 二、R4 |
| 成本精化 | 用算子编译产物给图骨架的每个算子填上成本 | 二、R6 |
| 走模板 | 成本不靠编译、按公式估算的算子 | 二、R6 |
| PU 映射 | 逻辑设备到物理核的对应表 | 二、R6 |
| trace | 冻结的请求序列，仿真按它规定的长度跑 | 二、R7 |
| 切分规格 | 每个张量落在哪台设备上、占哪一段 | 二、2.2 |
| MoE | 混合专家结构，本期不做 | 二、2.3 |
| CEVA | 厂商的硬件平台，也是其硬件仿真器的名字 | 二、2.3 |
| 非正规数 | 绝对值极小、有效位数变少的浮点数 | 三、2 |
| conftest | pytest 的配置文件，本仓用它生成测试报告 | 三、2 |
| 评审修复阶段 | dev-flow 流程里评审方反复挑问题、开发方逐条修复的那一步 | 三、2 |
| oplevel 与 pimir | 成本精化的两条路径，前者只编译不执行，后者要实际运行算子测量 | 三、4 |
| sha256 | 文件内容指纹，内容变一个字节指纹就变 | 三、4 |
| worktree | git 的另一份工作目录 | 四 |
| marker | pytest 里给用例打的标签，用来单独选中一组用例 | 五、1 |
| graph break | 导出时计算图被断成多段 | 五、2 |

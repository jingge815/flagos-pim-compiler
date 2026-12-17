# 代码评审报告：Qwen3-32B 稠密模型的全流程适配
> 文档编号：review-qwen3-32b-20261209-round02  
> 创建日期：2026-12-09  
> 关联需求文档：request-qwen3-32b-20261208  
> 关联设计文档：design-qwen3-32b-20261208  
> 关联实施文档：implement-qwen3-32b-20261208  

## 一、评审概述

　　这套工具链原先只把一个 7B 的 Llama2 模型翻译到存算一体芯片上运行。本次改动让它也能处理 32B 的 Qwen3：从模型配置读取每个注意力头的向量长度，按多个查询头共用一个键值头的关系计算注意力，给每层新增的逐头归一化权重登记复制规则，并让图编译器、模拟器与两个一键入口按模型名生成各自的文件和目录。改动对应需求文档 request-qwen3-32b-20261208 的两条核心目标。

　　本轮评审覆盖三个仓库的工作区未提交改动。flagos-pim-compiler 修改 22 个跟踪文件并新增 2 个测试文件，genesim 修改 9 个跟踪文件并新增 9 份配置，FlagTree 工作区干净、没有改动。整体结论：Qwen3-32B 的图编译、算子编译与 genesim 仿真都有可核对的实跑产物，真模型 9 项测试全部通过，Llama2 的快速回归、全流程与产物指纹保持。共发现 5 个问题，其中 1 个高、3 个中、1 个低：round01 的 4 个问题在本次工作区仍未修复，按同一变体复列为问题 1 至问题 4；另有 1 个新的容量校验问题。核心目标 G1 已完成，G2 部分完成，差距是 Llama2 全量测试回归没有取得 0 失败的干净结果。

　　round01 报告写于 14:08，而三仓源码与测试的最后修改时间都不晚于 12:23，评审修复阶段在 14:30 以退出码 1 结束（`docs/decisions.tsv` 的 S4 行）。因此本轮看到的代码与 round01 时相同，问题 1 至问题 4 不是新变体，而是在未修复工作区上的再次出现；问题 1 本轮按可触发性复核调整为高。

| 语义族 | 上轮遗留 | 本轮新变体 | 累计复发次数 | 本轮是否给出完备入口清单 |
|--------|----------|------------|--------------|--------------------------|
| 放置契约 | 1 个 | 无 | 2 | 是 |
| 并行分组 | 1 个 | 无 | 2 | 是 |
| 桩与死码 | 1 个 | 无 | 2 | 是 |
| 验收断言 | 1 个 | 无 | 2 | 是 |
| 容量校验 | 无 | 1 个 | 1 | 是 |

## 二、修改建议

### 问题1｜高｜放置契约｜独立放置导出缺核映射，导致设计命令链中断
**问题说明**：设计 7.2 的收尾链要求先运行 `export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles` 生成 `models/qwen3_32b_tp8_pp8_placement.json`，再由 `run_all.sh --model qwen3-32b` 精化并仿真；需求 R7 与 G1 要求这条链一次走通。实际实现中，不带 `--partition-plan` 的导出在 `genesim_bridge/placement_export.py:1064` 合成一份 `PartitionPlan`，其 `dpu_to_cluster` 为 None；写出函数在 `:753-756` 只在映射非空时落这个字段，所以独立导出的放置文件不含逻辑设备到物理核的对应。CEVA 精化前置校验在 `genesim_bridge/refine_profile.py:174-182` 对缺映射的放置文件直接报错，严格运行清单的校验也有同样要求。按设计命令执行会在约 172 秒的导出之后、精化阶段中断。实施文档 I13 与 Q4 记录了改走方案路径的绕过办法，但生产与消费两端的契约仍未统一。  
**根本原因**：`dpu_to_cluster` 只有“GeneSim 方案文件”一个来源，而 CEVA 精化与严格运行清单把它当硬前提；独立导出路径既不提前拒绝也不补齐映射，错误被推迟到下游。同一根因还影响不经过方案文件的全部导出入口，包括 `run_full_pipeline.py --no-pu-mapping`（`:2725-2729`，同样走合成方案），以及任何直接调用 `export_placement_for_strategy` 且不传方案的路径。该族在 round01 已报，当前未修复。  
**涉及文件**：`scripts/export_pp_placement.py` 负责命令行入口、策略构造与放置导出（`build_strategy` 在 `:94`，`main` 在 `:241`）；`genesim_bridge/placement_export.py:1023-1075,1158,753-756` 负责合成方案并把放置结果写成文件；`genesim_bridge/refine_profile.py:174-182` 负责 CEVA 精化前的逻辑设备到物理核映射校验；`genesim/src/run_manifest.py:709-741` 负责严格运行清单的同项校验；`scripts/run_full_pipeline.py:2725-2729` 是不经过方案文件的入口。设计 7.2 与实施文档 I13、Q4 是这条链的文档依据。  
**修改思路**：在 CEVA 硬件配置下统一放置结果的生产契约，二选一但要覆盖全部入口。其一，独立导出在缺映射时于写出文件前明确拒绝，并给出方案路径的指引；同时把 `run_all.sh` 的缺放置检查从“文件存在”扩展到“文件含与硬件配置一致的映射”，让失败发生在精化之前。其二，由导出器按硬件配置与策略生成确定性的映射，并在写出前校验。无论选哪种，都要把设计 7.2 的命令改成能走通的方案路径，或让独立导出与方案路径的产物等价；补一条回归用例钉住“独立 CEVA 导出要么明确拒绝、要么产物可被精化与严格清单消费”，并覆盖 `--no-pu-mapping`。反向复核：带 `--partition-plan` 的方案路径是合法路径，其产物已含映射并通过精化与仿真，修复时不得把它误拒，并要以它作为回归基线。  

### 问题2｜中｜并行分组｜四条例行用例未限并发，导致回归内存失控风险
**问题说明**：设计 4.10 要求把编译并执行的用例按策略打 `xdist_group`，分成 tp4_pp1、tp2_pp2、tp1_pp2 与真实维度四组，让同组用例落在同一台 worker 并共用模块级编译结果；不这样做时，按设计表 5 每个峰值 6.4 到 15.3 GiB，同时跑会到一百多 GiB。实际实现只把标记挂在参数化辅助函数 `tests/test_qwen3_small.py:107-113` 的 `_strategy_params()` 和 `test_wrong_head_dim_is_rejected` 的两个参数上，四条直接使用编译结果的用例没有标记：`:361` 的 `test_compile_reports_config_widths` 用 tp4_pp1，`:439` 的 `test_per_head_norm_weights_replicated` 用 tp2_pp2，`:551` 的 `test_removing_q_norm_changes_logits` 用 tp1_pp2 且编译两份模型，`:646` 的 `test_decode_graph_has_no_uncompilable_blocks` 用真实维度并编译两次。在 `--dist loadgroup` 下，这些用例可能被分到其他 worker 重新编译，四组并发上限不再成立，模块级夹具也可能被两个 worker 各建一份。当前快速回归通过，但设计要求的并发上限没有落实。该族在 round01 已报，当前未修复。  
**根本原因**：分组被实现成参数化辅助函数的属性，而不是所有使用编译夹具的用例的共同属性；后续新增直接用例只要不走参数化就会自动逃出分组。同一根因影响全部直接请求 `small_model`、`real_dim_model` 或 `run_cache` 并执行编译的用例，上列四条就是本轮找到的完备清单。  
**涉及文件**：`tests/test_qwen3_small.py:107-113` 的 `_group` 与 `_strategy_params` 负责给参数化用例加分组；`:277-309` 的模块级夹具 `small_model` 与 `real_dim_model` 负责编译输入的模型；`:361`、`:439`、`:551`、`:646` 是四条没有分组标记的编译用例。  
**修改思路**：把分组收口到夹具或编译辅助函数层，例如按策略返回带 `pytest.mark.xdist_group` 的编译夹具，使所有使用 `small_model` 与 `real_dim_model` 的用例自动同组；或在四条用例上显式加同一标记。再加一条收集检查，列出每个编译用例的组名，确认四组全覆盖并且没有漏网用例；同类新增用例应自动继承分组，而不是靠作者记得加装饰器。  

### 问题3｜中｜桩与死码｜既有打桩目标失效，导致用例隔离失真
**问题说明**：既有 Llama2 用例的隔离性必须保持，代码量约束也要求删除不再使用的导入。实际实现中，`scripts/run_full_pipeline.py:65-68` 仍保留 `llama2_7b_model_dir` 的导入并注释为“留作 tests/test_batch_sweep_report.py 打桩的名字”，而该测试 `tests/test_batch_sweep_report.py:1619` 仍打桩 `fp.llama2_7b_model_dir`；但主流程已经改成在 `scripts/run_full_pipeline.py:2709` 调用 `model_dir_of(args.model)`，旧打桩不再影响主流程解析的模型目录。用例仍能通过，只是因为 `model_dir_of` 不校验目录是否存在，且下一步被记录桩替换；这条既有用例的隔离意图已经失效，源码里留下一个只为测试存在的导入。该族在 round01 已报，当前未修复。  
**根本原因**：模型目录解析集中到 `model_dir_of` 后，没有同步迁移既有测试的打桩目标；为了避免 `AttributeError` 又保留了旧导入，掩盖了失效的打桩。用仓库范围的名字检索复核，未发现第二处针对该名字的打桩；`tune/`、`gml_bridge/` 与 `scripts/export_gml.py` 等处的直接调用属于扩展能力与厂商链路，不在本需求改动范围。  
**涉及文件**：`scripts/run_full_pipeline.py:65-68` 的导入与注释、`:2709` 的 `model_dir_of` 调用；`tests/test_batch_sweep_report.py:1619` 的旧打桩。  
**修改思路**：把该用例的打桩目标改为 `model_dir_of`，返回值指向临时目录，并删除 `run_full_pipeline.py` 里的 `llama2_7b_model_dir` 导入；该用例的既有断言不删、不改、不放宽，只修正打桩对象；改完后单独跑这条用例确认隔离性。  

### 问题4｜低｜验收断言｜每token的KV字节缺断言，导致R4验收不完整
**问题说明**：需求 R4 的验收标准写明“每台 DPU 的权重字节与每 token 的 KV 字节等于手推值”，手推值是按 config.json 用算式人工算出来的数。实际测试在 `tests/test_qwen3_32b.py:353-375` 只断言首、中、末段权重字节、三区首尾相接与容量不超预算，`kv_allocated_bytes` 只用来核对与激活区基址的衔接，不校验每 token 的 KV 字节；`tests/test_qwen3_small.py:361-380` 只核对 head_dim、KV 头归属与三区无重叠，同样没有该数值。设计 7.1 的用例清单也没有把这条需求级验收点列进预期结果，实施按清单落地后留下了这个待补项。Qwen3-32B 的手推值是每台每层每 token 512 字节、每段每 token 4096 字节，依赖 head_dim、每台 KV 头数与元素宽度三个参数；KV 区对拍与区域检查能间接覆盖形状，但没有直接钉住这个容量数字。该族在 round01 已报，当前未修复。  
**根本原因**：设计 7.1 的用例预期遗漏了需求 R4 的 KV 手推值断言，小配置与真模型两条用例都按设计清单写，导致需求级验收项没有测试落点；将来改 head_dim、每台 KV 头数或元素宽度时，容量数字不会被测试拦住。完备入口是本报告列出的两处用例与设计 7.1 的对应两行。  
**涉及文件**：`tests/test_qwen3_32b.py:353-375` 的全模型内存台账用例；`tests/test_qwen3_small.py:361-380` 的配置宽度与三区用例；`memory/kv_layout.py:62-70` 的 `kv_bytes` 负责按层、槽、KV 头与元素宽度算 KV 字节，可作为唯一算式来源。  
**修改思路**：在真模型用例里用 `kv_bytes` 断言每台每层每 token 512 字节、每段每 token 4096 字节；在小配置用例里断言对应的手推值，例如 tp4_pp1 下每台每层每 token 128 字节、每段每 token 256 字节。两处都调用同一个 `kv_bytes` 推导，避免在测试里重写公式；把这条断言补进设计 7.1 的预期结果，防止后续再漏。  

### 问题5｜中｜容量校验｜输出头字节聚合吞NaN，导致容量预检静默少算
**问题说明**：`_per_stage_weight_bytes` 的函数说明承诺“聚合前逐项拒绝 NaN、无穷与负值”，这也是实施文档 I7 修复过的同类问题。实际实现中新加的 `_lm_head_bytes` 在 `genesim/scripts/export_fixed_pu_mapping.py:194-208` 对全部 `.weight` 依赖直接求和，没有像主循环那样逐个校验有限性与非负性；随后 `:266` 的 `max` 在第二个操作数为 NaN 时返回第一个有限操作数，于是任意一个非代表层的权重出现 NaN，都会静默丢掉输出头这一项。本次实际验证：在 `genesim/models/qwen3_32b.ir` 的临时副本上把 `layer.1.q_proj.weight` 的常驻字节改成 NaN，`_per_stage_weight_bytes` 返回 `(9,357,398,016, 64)` 而不是报错，基线是 `(9,357,408,256, 64)`；两者相差 10,240 字节，正是末层归一化一项，说明 1.56 GB 的输出头项被丢弃并切换到了另一个分支。把 NaN 放在第 0 层时仍会正确报错。负的输出头字节同样不会被拒绝。当前由配置生成的正常 IR 不会出现这类值，因此没有现实可达的触发路径，按判据定为中；但它与 I7 修复的根因相同，新聚合没有纳入同一道校验。  
**根本原因**：I7 的校验只覆盖代表层与两笔新增常驻量的逐项循环，新引入的输出头聚合在这个循环之外，`max` 仍是当初吞掉 NaN 的那个操作；一旦非代表层出现非有限值，或登记权重总量超过参数总量使输出头为负，容量预检会静默少算而不报错。完备范围是该聚合进入的全部依赖，以及 `heaviest` 的两路选择。  
**涉及文件**：`genesim/scripts/export_fixed_pu_mapping.py:180-208` 的 `_q_proj_elem_bytes` 与 `_lm_head_bytes` 负责按元素宽度推算输出头字节；`:211-270` 的 `_per_stage_weight_bytes` 负责汇总每段权重并选择最重一段；`genesim/tests/sim/test_export_fixed_pu_mapping.py` 的容量数字用例是现有回归落点。  
**修改思路**：对进入 `registered` 的每个值复用 `finite_float` 与非负校验，或者让 `_lm_head_bytes` 在求和后拒绝非有限值、并把负的输出头字节作为错误；把 `max` 的两路选择改成先分别校验再比较，不让 NaN 参与任何比较。扩展现有 NaN 用例，覆盖非代表层的权重与负输出头两种情况；这样修复的是整条聚合链，而不是只给当前探针的第 0 层加一个判断。反向复核：正常 IR 的有限值路径必须保持不变，现有容量数字用例仍是回归基线，校验只拒绝非有限量与负值，不改变合法结果的取整与比较。  

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 差距或外部阻塞 |
|----------------|------|------|----------------|
| G1 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 稠密模型全流程 | 已完成 | Qwen3-32B 全流程退出码 0，耗时 14,815 秒：图骨架，即只含算子类型与形状的模型结构，有 26,116 个算子；放置导出产出 448 个矩阵乘条目与 25,666 个带 pim mlir 的算子级条目，pim mlir 是描述存算一体操作的中间表示文件；A2 精化后算子编号与图骨架一致；仿真完成 10 个请求、容量判定为真、total_time_s 为 5858.053。`run_all.sh --model qwen3-32b` 退出码 0，耗时 13,153 秒，完成 10 个请求、容量判定为真、1.441 tokens/s。两条运行的输入清单哈希与当前产物逐项一致。FlagTree 工作区无改动，64 个本地分片形状由 `test_all_local_shard_shapes_compile` 实编通过，已装工具链目录中的 flagtree 包为 0.6.0+git0d7273ba | 设计 7.2 的独立放置导出命令与 `run_all.sh` 的前置条件不一致，按设计命令执行会中断，见问题 1；设计 7.2 的 1 请求探路仿真与 Qwen3 的 `--skip-simulation` 接线检查没有单独执行，只能由两条全量运行覆盖同一接线 |
| G2 同时兼容 llama2 7b 与 Qwen3-32B，从 numpy 功能仿真到 genesim 性能评估的全部支持面 | 部分完成 | 需求表 1 的 25 行未覆盖项在设计 7.4 均有对应证据；Qwen3-32B 真模型 9 项通过，全模型 prefill，即一次处理整段输入的计算，最大偏差 0.0852、平均偏差 0.01221，8 步贪心解码，即每步取打分最高的词，与 HF 一致，KV 区在用户批准的 atol=0.24 下通过，退回计数，即本该走编译内核却退回 numpy 实现的次数，为空；快速回归 2777 通过、0 失败、9 跳过，基线为 2732 通过、9 跳过；Llama2 全流程与一键入口退出码 0，12 项产物指纹中 11 项与需求基线逐字节相同 | Llama2 7B 全量测试回归唯一一次完整结果为 47 通过、1 失败，失败项是负载下近打平位的翻转，单独重跑通过且驱动轨迹与基线逐位相同，按用户指示未重跑，尚未取得 0 失败的干净全量；R4 的每 token KV 手推值没有直接断言，见问题 4 |
| Llama2 7B 不回归硬约束 | 部分完成 | 快速回归 0 失败；Llama2 全流程 summary 指纹 e3742c5fe4fde38e 与需求基线相同，pimir IR 指纹相同；tp16_pp4 放置文件与备份基线相比只有 `compiler.toolchain.graph_compiler.source_sha256` 一处不同；一键入口前后 9 个共享产物指纹不变 | 与 G2 同一条差距：全量测试回归没有 0 失败的干净结果，最终验收尚未闭环 |

　　总体来看，Qwen3-32B 的功能适配完成度高，G1 有完整的实跑证据；G2 的 25 个支持面都有对应物，Llama2 的快速回归、全流程与产物指纹保持，但 Llama2 全量测试回归尚未取得 0 失败的干净结果，最终验收不能完全闭环。建议先处理问题 1 与问题 5，再在内存空闲的机器上补一次 Llama2 全量回归；问题 2 到问题 4 可在同一轮修复中一并收敛。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| flagos-pim-compiler 快速回归 `python -m pytest tests/ -q -k "not llama2_7b"` | 复用已有验证 | 2777 通过、0 失败、9 跳过，退出码 0，189 秒 | `test-results/pytest-quick-not-llama2_7b-20261209_1340.md` 与 `tmp/qwen3-impl-logs/closing3-quick-regression.log`；当前工作区改动，HEAD ce24616；运行于 13:37 至 13:40；相关源码最后修改时间不晚于 12:23，代码此后未变；环境为 `env-pytorch.sh` 激活的 torch 2.9.1 |
| Qwen3-32B 真模型用例 `python -m pytest tests/ -q -m qwen3_32b -n 0` | 复用已有验证 | 9 通过、0 失败，退出码 0，2170 秒 | `test-results/pytest-qwen3_32b-20261209.md` 与 `tmp/qwen3-impl-logs/closing-qwen3_32b_tests.log`；当前工作区改动；运行于 13:00 至 13:36；装载 62GB 真权重；KV 区容差依据实施文档 Q8 与 `docs/decisions.tsv` 记录的 2026-12-09 用户批准 |
| genesim `./run.sh --test` | 复用已有验证 | 全部通过，退出码 0，50 秒 | `tmp/qwen3-impl-logs/closing-genesim-test-round2.log`；运行于 10:39 至 10:40，晚于 `tests/sim/test_config_loader.py` 的 08:26 修改 |
| Llama2 7B 全量回归 `python -m pytest tests/ -q -k "llama2_7b"` | 复用已有验证 | 47 通过、1 失败，退出码 1，3468 秒；失败项 `test_compiled_linear_end_to_end_matches_hf_generate[tp8_pp1]` 单独重跑通过，退出码 0，1528 秒 | `test-results/pytest-llama2_7b-20261209.md`、`tmp/qwen3-impl-logs/closing-llama2_tests.log` 与 `closing2-llama2-e2e-tp8pp1-standalone.log`；按用户指示未重跑，未取得 0 失败的干净全量 |
| Llama2 全流程 `python scripts/run_full_pipeline.py --num-stages 4` | 复用已有验证 | 退出码 0，4435 秒，summary 指纹 e3742c5fe4fde38e 与需求基线相同，4.969 tokens/s | `tmp/qwen3-impl-logs/closing-llama2_pipeline.log` 与 `test-results/full-pipeline/`；运行于 06:50 至 08:04 |
| Llama2 一键入口 `./run_all.sh` | 复用已有验证 | 退出码 0，4363 秒，完成 10 个请求，4.886 tokens/s，容量判定为真 | `tmp/qwen3-impl-logs/closing-llama2_run_all.log`；运行于 07:21 至 08:34 |
| Qwen3-32B 全流程 `python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b` | 复用已有验证 | 退出码 0，14,815 秒；图骨架 26,116 个算子，完成 10 个请求，容量判定为真，total_time_s 5858.053 | `tmp/qwen3-impl-logs/closing-qwen3_pipeline.log` 与 `test-results/full-pipeline-qwen3-32b/`；运行于 06:50 至 10:57 |
| Qwen3-32B 一键入口 `./run_all.sh --model qwen3-32b` | 复用已有验证 | 退出码 0，13,153 秒，完成 10 个请求，容量判定为真，1.441 tokens/s | `tmp/qwen3-impl-logs/closing-qwen3_run_all.log` 与 `genesim/results/qwen3_32b/`；运行于 07:20 至 10:59 |
| Qwen3-32B 仿真冒烟 `python -m pytest tests/test_genesim_simulation.py -q -m slow -k "qwen3" -n 0` | 复用已有验证 | 2 通过、7 不选中，退出码 0，1214 秒 | `tmp/qwen3-impl-logs/closing-qwen3_sim_smoke.log` 与 `test-results/pytest-qwen3-sim-20261209.md`；运行于 11:13 至 11:34 |
| 运行清单输入哈希与当前产物的一致性 | 本次实际验证 | 两条 Qwen3 运行的模型 IR、放置文件与轨迹三项哈希都与当前磁盘产物相同；Llama2 全流程的对应三项同样一致 | 本次只读核对 `test-results/full-pipeline-qwen3-32b/work/results/run_manifest.json`、`genesim/results/qwen3_32b/run_manifest.json` 与 `test-results/full-pipeline/work/results/run_manifest.json` 的 `inputs` 字段并重算 sha256 |
| Llama2 产物指纹与需求基线对比 | 本次实际验证 | 12 项中 11 项逐字节相同；`test-results/full-pipeline/work/models/llama2_7b_tp16_pp4_placement.json` 与需求基线不同，与备份基线逐字段比较只有 `compiler.toolchain.graph_compiler.source_sha256` 一处不同 | 本次只读计算 sha256；备份基线在 `tmp/qwen3-impl-logs/backup-full-pipeline/` |
| 容量核算函数在两份真实图骨架上的数值 | 本次实际验证 | Qwen3-32B 输出头为 777,912,320 个元素，8、16、32、64 段的最重段分别为 9,357,408,256、5,456,621,568、3,506,228,224、2,531,031,552 字节；Llama2 的 4 段最重段为 3,500,285,952 字节 | 本次只读调用 `genesim/scripts/export_fixed_pu_mapping.py` 的 `_per_stage_weight_bytes`、`_lm_head_bytes` 与 `_q_proj_elem_bytes`，输入为共享目录的 `models/qwen3_32b.ir` 与 `models/llama2_7b.ir` |
| 输出头聚合对 NaN 的处理 | 本次实际验证 | 非代表层权重为 NaN 时函数静默返回少算后的数值，代表层为 NaN 时正确报错 | 本次在 `genesim/models/qwen3_32b.ir` 的临时副本上注入 NaN 后调用 `_per_stage_weight_bytes`，临时目录位于仓外且已删除 |
| 真实配置上的切分策略校验 | 本次实际验证 | Llama2 得到 tp16_pp4，Qwen3-32B 得到 tp8_pp8；Qwen3-32B 用 4 段时被拒绝并列出 tp8_pp8、tp4_pp16、tp2_pp32、tp1_pp64 | 本次只读调用 `scripts/export_pp_placement.py` 的 `build_strategy`，配置来自只读模型目录 |
| 脚本语法与改动文件编译 | 本次实际验证 | `bash -n run_all.sh` 通过，flagos-pim-compiler 的 14 个改动或新增 Python 文件 `py_compile` 通过 | 本次执行，未运行测试 |
| 设计 7.2 的 1 请求探路仿真 | 仅核对实现但未执行 | 未执行；实施文档偏差说明记录为“没有单独执行”，理由是两条全量运行已覆盖同一接线 | 实施文档 5.2 的对应行；不能据此宣称该探路命令已执行 |
| Qwen3-32B 的 `--skip-simulation` 接线检查 | 仅核对实现但未执行 | 未单独执行；`run_full_pipeline --model qwen3-32b` 全量运行覆盖了 A、0、B、C、D、A2 各步 | 实施文档 4.3 与设计 6.3；全量运行不能替代该命令的单独记录 |
| 本轮问题 1 至问题 5 的代码核对 | 仅核对实现但未执行 | 问题 1 由导出器的映射来源、两个消费方的校验与实施文档 I13 共同确认；问题 2、3、4 由测试源码与设计清单核对确认；问题 5 由本次 NaN 注入实测确认 | 见各问题的涉及文件；除问题 5 的注入实验外未运行新的测试命令 |

　　未覆盖范围及其限制：本轮没有重跑任何小时级命令，包括 Llama2 7B 全量回归、Qwen3-32B 真模型用例、两条全流程仿真；也没有重复执行修复方已经跑过且代码未变的快速回归、genesim 测试与仿真冒烟，因此这些结论依赖上表记录的既有日志与报告。所有复用证据来自同一环境，flagos-pim-compiler 与 genesim 的 Python 由 `env-pytorch.sh` 激活，torch 2.9.1，Qwen3-32B 权重目录只读。适用性核对：相关源码与测试的最后修改时间均早于对应运行，且不晚于 12:23；round01 之后没有代码改动，所以复用的报告仍对应当前工作区。设计 7.2 的 1 请求探路仿真与 Qwen3-32B 的 `--skip-simulation` 接线检查没有单独执行，只能由全量运行覆盖同一接线，不能记作这两个命令已执行。Llama2 全量回归的 47/48 与上述探路差距会限制 G2 最终验收的闭环；这些未覆盖范围不影响 G1 已完成、G2 功能面已完成的判断，但最终验收仍需补齐这两项证据。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
|------|----------|--------------|
| 图编译器 | 把模型翻译成计算图并决定数据怎么切给各台设备的程序，即 flagos-pim-compiler | 一、评审概述 |
| 算子编译器 | 把一种矩阵形状编译成设备程序的程序，即 FlagTree | 一、评审概述 |
| 模拟器 | 估算模型在设备上跑多快的程序，即 genesim | 一、评审概述 |
| 一键入口 | 一条命令串起多个步骤的脚本入口，本报告指 `run_full_pipeline.py` 与 genesim 的 `run_all.sh` | 一、评审概述 |
| 放置结果文件 | 记录每个算子落在哪台设备、本地形状与编译产物的文件 | 二、问题1 |
| 精化 | 用算子编译产物给图骨架的每个算子填上成本的过程 | 二、问题1 |
| 图骨架 | 只含算子类型与形状的模型结构 | 二、问题1 |
| pim mlir | 描述存算一体操作的中间表示文件 | 二、问题1 |
| dpu_to_cluster | 逻辑设备到物理核的对应表，CEVA 精化要求显式给出 | 二、问题1 |
| 硬件配置 | 记录设备数、每核容量、写缓冲与对齐量等参数的文件 | 二、问题1 |
| xdist_group | pytest 的分组标签，同组用例固定在同一并行 worker 执行 | 二、问题2 |
| 手推值 | 按 config.json 用算式人工算出来的数 | 二、问题4 |
| KV 缓存 | 注意力里保存历史键值的缓存 | 二、问题4 |
| 对拍 | 把两份实现的结果逐元素比对 | 二、问题4 |
| 反向对照 | 故意制造错误，确认对应用例会失败 | 三、核心目标完成情况 |
| 退回计数 | 本该走编译内核却退回 numpy 实现的次数 | 三、核心目标完成情况 |
| prefill 与 decode | 一次处理整段输入的计算与逐个生成 token 的计算 | 三、核心目标完成情况 |
| 贪心解码 | 每步取打分最高的词来生成 | 三、核心目标完成情况 |
| trace | 冻结的请求序列，仿真按它规定的长度跑 | 四、验证边界 |
| 语义族 | 按同一根因归类的一组问题，用于跨轮跟踪修复覆盖范围 | 一、评审概述 |
| G1 与 G2 | 需求文档里的两条核心目标编号 | 一、评审概述 |

# 代码评审报告：Qwen3-32B 稠密模型的全流程适配
> 文档编号：review-qwen3-32b-20261209-round01  
> 创建日期：2026-12-09  
> 关联需求文档：request-qwen3-32b-20261208  
> 关联设计文档：design-qwen3-32b-20261208  
> 关联实施文档：implement-qwen3-32b-20261208  

## 一、评审概述

　　这次改动让一套把大模型翻译到存算一体芯片上的工具链，从只认 Llama2 7B 扩展到也能处理 Qwen3-32B。图编译器 flagos-pim-compiler 按模型配置读取每个注意力头的向量长度，按“多个查询头共用一个键值头”的关系计算注意力，并给逐头归一化权重登记复制规则；模拟器 genesim 补上逐头归一化的代价；两个一键入口，即 `run_full_pipeline.py` 与 genesim 的 `run_all.sh`，按模型名派生文件名和输出目录；算子编译器 FlagTree 本期不改。改动对应需求文档 request-qwen3-32b-20261208 的 G1 与 G2，即两条核心目标。

　　评审范围是三个仓库的工作区未提交改动。flagos-pim-compiler 修改 22 个跟踪文件并新增 2 个测试文件，genesim 修改 9 个跟踪文件并新增 9 份配置，FlagTree 没有工作区改动。整体结论：Qwen3-32B 的图编译、算子编译、genesim 仿真三段全流程都有实跑产物与日志，真模型对拍，即把编排器结果与单卡 PyTorch 逐元素比对，9 项通过；Llama2 的快速回归、全流程、一键入口与产物指纹保持。共发现 4 个问题，其中 3 个中、1 个低，没有严重或高；另有 2 项验收证据待补，即 Llama2 7B 全量回归没有取得 0 失败的干净结果，设计 7.2 的 1 请求探路仿真没有单独执行，二者在第三节和第四节列明。

　　本轮是第 1 轮评审，docs 目录下没有更早的 qwen3 代码评审报告；可核对的先行问题清单是设计文档的三轮自评审（25、16、21 个问题）与实施文档的 I1 到 I17、K1 到 K9、Q1 到 Q10。抽查结果：设计第 3 轮提出的调度器整层算子集合提为模块级常量、逐槽图也传 DMA 对齐、真实维度 head_dim=80 反向对照、反向对照变红留档，均已在代码与证据中落实；实施文档 K1 对应的打桩失效列为本报告问题 3，I13 与 Q4 对应的独立放置导出契约列为问题 1，设计第 3 轮提出的 xdist_group 限内存只覆盖了参数化用例，列为问题 2 的复发；K9 与 Q9 对应的 Llama2 全量干净结果缺失记入核心目标与验证边界。

## 二、修改建议

### 问题1｜中｜放置契约｜独立放置导出缺核映射，导致文档命令链中断
**问题说明**：设计文档 7.2 的 Qwen3 收尾命令链要求先运行 `export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles` 生成 `models/qwen3_32b_tp8_pp8_placement.json`，再由 `run_all.sh --model qwen3-32b` 的精化步骤消费这份放置结果；精化即用算子编译产物给图骨架的每个算子填上成本，图骨架是只含算子类型与形状的模型结构；需求 R7 与 G1 要求该链路一次走通。实际实现中，不带 `--partition-plan` 的导出路径在 `genesim_bridge/placement_export.py:1063-1072` 合成一份不带 `dpu_to_cluster` 的方案，`dpu_to_cluster` 即逻辑 DPU 到物理核的对应，DPU 是存算一体的处理单元；随后 `:1158` 把这个空映射传给写出函数，放置结果文件即记录每个算子落在哪台设备、本地形状与编译产物的文件，而 `:753-756` 只在映射非空时落字段，所以独立导出的放置文件不含该对应。CEVA 硬件配置的精化在 `genesim_bridge/refine_profile.py:175-181` 对缺少 `dpu_to_cluster` 的放置文件直接报错，链路在精化阶段中断。实施文档 I13 与 Q4 记录了实际改用方案路径，即先用 `export_fixed_pu_mapping.py` 生成方案、再带 `--partition-plan` 导出，才打通；但设计里的命令与工具行为仍不一致，按设计执行会在耗时导出之后才失败。同一根因还影响 `run_full_pipeline.py --no-pu-mapping` 等不经过方案文件的入口，它们同样产出无映射的放置文件，被 CEVA 精化拒绝。  
**根本原因**：`dpu_to_cluster` 只有“由 GeneSim 方案文件提供”这一个来源，而 CEVA 精化把它当成硬前提；独立导出路径在写出放置结果时既没有校验该前提，也没有早期拒绝或补齐方式，错误被推迟到下游精化才暴露。这是放置结果生产与消费两边契约没有统一入口，不是某一条命令少传一个参数；同类路径还包括其它不带方案文件的导出调用。  
**涉及文件**：`scripts/export_pp_placement.py` 负责命令行入口、策略构造与放置导出；`genesim_bridge/placement_export.py:1063-1072,753-756,1158` 负责合成方案并把放置结果写成文件；`genesim_bridge/refine_profile.py:175-181` 负责 CEVA 精化前的逻辑 DPU 到物理核映射校验；`genesim/run_all.sh:180-185` 负责缺放置文件时的提示。设计文档 7.2 与实施文档 I13、Q4 是这条命令链的文档依据。  
**修改思路**：在 CEVA 硬件配置下统一放置结果的生产契约，做法二选一但要覆盖全部入口。其一，`export_pp_placement.py` 在没有 `--partition-plan` 时直接拒绝导出并给出方案路径的明确指引，同时把 `run_all.sh` 的缺放置检查扩展到“文件存在但缺核映射”的情况。其二，由导出器按硬件配置与策略生成确定性的 `dpu_to_cluster` 并在写出前校验。随后把设计 7.2 的独立导出命令改成方案路径，或明确标注它不能用于 CEVA 精化。补一条回归用例钉住“独立 CEVA 导出要么明确拒绝、要么产物可被精化消费”，并顺带检查 `--no-pu-mapping` 等同类入口。  

### 问题2｜中｜并行分组｜编译用例未全部限并发，导致回归峰值内存失控风险
**问题说明**：设计文档 4.10 要求把编译并执行的用例按策略打 `xdist_group`，即 pytest 的分组标签，分成 tp4_pp1、tp2_pp2、tp1_pp2 与真实维度零权重四组，让同组用例落在同一台 worker 并共用模块级编译结果；不这样做时，按设计表 5 每个峰值 6.4 到 15.3 GiB，同时跑会到一百多 GiB。这条要求是设计第 3 轮自评审的修复项。实际实现只在 `tests/test_qwen3_small.py:107-113` 的 `_strategy_params()` 参数化路径上挂了分组标记，另有四条直接调用 `_run` 或 `_compile_real` 的用例没有标记：`:361` 的 `test_compile_reports_config_widths` 用 tp4_pp1，`:439` 的 `test_per_head_norm_weights_replicated` 用 tp2_pp2，`:551` 的 `test_removing_q_norm_changes_logits` 用 tp1_pp2 且编译两份模型，`:646` 的 `test_decode_graph_has_no_uncompilable_blocks` 用真实维度并编译两次。这些用例可能被分到其他 worker 重新编译，四组并发上限不再成立，模块级夹具也可能被两个 worker 各建一份。快速回归当前通过，但设计要求的并发上限没有落实。  
**根本原因**：分组被实现成参数化辅助函数的属性，而不是所有使用编译夹具的用例的共同属性；设计第 3 轮只修了参数化分支，同一根因在非参数化用例上复发，后续新增用例只要不走参数化就会自动逃出分组。  
**涉及文件**：`tests/test_qwen3_small.py:107-113` 的 `_group` 与 `_strategy_params` 负责给参数化用例加分组；`:277-309` 的模块级夹具 `small_model` 与 `real_dim_model` 负责编译输入的模型；`:361`、`:439`、`:551`、`:646` 是四条没有分组标记的编译用例。  
**修改思路**：把分组收口到夹具或编译辅助函数层，例如按策略返回带 `pytest.mark.xdist_group` 的编译夹具，使所有使用 `small_model` 与 `real_dim_model` 的用例自动同组；或在四条用例上显式加同一标记。再加一条收集检查，列出每个编译用例的组名，确认四组全覆盖并且没有漏网用例；同类新增用例应自动继承分组，而不是靠作者记得加装饰器。  

### 问题3｜中｜桩与死码｜既有用例打桩失效，导致 llama2 用例失隔离
**问题说明**：既有 llama2 用例的隔离性必须保持，代码量约束也要求删除不再使用的导入；实施文档 K1 已经记录了打桩对象未迁移。实际实现中，`scripts/run_full_pipeline.py:65-68` 仍保留 `llama2_7b_model_dir` 的导入并注释为“留作 tests/test_batch_sweep_report.py 打桩的名字”，而该测试 `tests/test_batch_sweep_report.py:1619` 仍打桩 `fp.llama2_7b_model_dir`；但主流程已经改成在 `scripts/run_full_pipeline.py:2709` 调用 `model_dir_of(args.model)`，旧打桩不再影响主流程解析的模型目录。用例仍能通过，只是因为 `model_dir_of` 不校验目录是否存在，且下一步被记录桩替换；这条既有用例的隔离意图已经失效，源码里留下一个只为测试存在的导入。  
**根本原因**：模型目录解析集中到 `model_dir_of` 后，没有同步迁移既有测试的打桩目标；为了避免 `AttributeError` 又保留了旧导入，掩盖了失效的打桩。  
**涉及文件**：`scripts/run_full_pipeline.py:65-68` 的导入与注释、`:2709` 的 `model_dir_of` 调用；`tests/test_batch_sweep_report.py:1619` 的旧打桩。  
**修改思路**：把该用例的打桩目标改为 `model_dir_of`，返回值指向临时目录，并删除 `run_full_pipeline.py` 里的 `llama2_7b_model_dir` 导入；用 grep 检查仓库内其它 `llama2_7b_model_dir` 打桩与引用（本轮只有这一处）一并迁移。该用例的既有断言不删、不改、不放宽，只修正打桩对象；改完后单独跑这条用例确认隔离性。  

### 问题4｜低｜验收断言｜KV 每 token 字节缺断言，导致 R4 验收未覆盖
**问题说明**：需求 R4 的验收标准写明“每台 DPU 的权重字节与每 token 的 KV 字节等于手推值”；手推值即按 config.json 用算式人工算出来的数，KV 是注意力保存历史键值的缓存。实际测试在 `tests/test_qwen3_32b.py:353-375` 只断言首、中、末段权重字节、三区首尾相接与容量不超预算，`kv_allocated_bytes` 只用来核对与激活区基址的衔接，不校验每 token 的 KV 字节；`tests/test_qwen3_small.py:361-380` 只核对 head_dim、KV 头归属与三区无重叠，同样没有该数值。设计 7.1 的用例清单也没有把这条需求级验收点列进预期结果，实施按清单落地后留下了这个待补项。Qwen3-32B 的手推值是每台每层每 token 512 字节，每段每 token 4096 字节，依赖 head_dim、每台 KV 头数与元素宽度三个参数；KV 区对拍与区域检查能间接覆盖形状，但没有直接钉住这个容量数字。  
**根本原因**：设计 7.1 的用例预期遗漏了需求 R4 的 KV 手推值断言，小配置与真模型两条用例都按设计清单写，导致需求级验收项没有测试落点；将来改 head_dim、每台 KV 头数或元素宽度时，容量数字不会被测试拦住。  
**涉及文件**：`tests/test_qwen3_32b.py:353-375` 的全模型内存台账用例；`tests/test_qwen3_small.py:361-380` 的配置宽度与三区用例；`memory/kv_layout.py:62-70` 的 `kv_bytes` 负责按层、槽、KV 头与元素宽度算 KV 字节，可作为唯一算式来源。  
**修改思路**：在真模型用例里用 `kv_bytes` 按 max_seq=1 或等价方式断言每台每层每 token 512 字节、每段每 token 4096 字节；在小配置用例里断言对应的手推值。两处都调用同一个 `kv_bytes` 推导，避免在测试里重写公式；把这条断言补进设计 7.1 的预期结果，防止后续再漏。  

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 差距或外部阻塞 |
|----------------|------|------|------------------|
| G1 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 稠密模型全流程 | 已完成 | Qwen3-32B 全流程退出码 0，耗时 14,815 秒，图骨架，即只含算子类型与形状的模型结构，有 26,116 个算子；放置导出，即把切分与编译结果写成放置结果文件的那一步，产出 448 个 GEMM，GEMM 即矩阵乘，与 25,666 个带 pim mlir 的算子级节点，pim mlir 是描述存算一体操作的中间表示文件；A2 精化算子编号与图骨架一致；仿真 completed_requests=10、pim_capacity_fits=true、trace 来源为 `{'pimir': 37314}`，trace 是冻结的请求序列；`run_all.sh --model qwen3-32b` 退出码 0，耗时 13,153 秒，completed_requests=10、fits=true、1.441 tokens/s，运行清单三项输入哈希与共享产物一致；FlagTree 无源码改动，64 个本地分片形状实编通过，本地分片形状是一台设备上实际拿到的矩阵形状 | 设计 7.2 的独立放置导出命令与 `run_all.sh` 的前置条件不一致，见问题 1；设计 7.2 的 1 请求探路仿真没有单独执行，全量运行覆盖同一接线但不能算该命令已执行 |
| G2 同时兼容 llama2 7b 与 Qwen3-32B，从 numpy 功能仿真到 genesim 性能评估的全部支持面 | 部分完成 | 需求表 1 的 25 行未覆盖项在 design 7.4 均有对应证据；Qwen3-32B 真模型 9 项通过，全模型 prefill，即一次处理整段输入的计算，最大偏差 0.0852、平均偏差 0.01221，8 步贪心，即每步取打分最高的词，与 HF 一致，KV 区在用户批准的 atol=0.24 下通过，退回计数，即本该走编译内核却退回 numpy 实现的次数，为空；快速回归 2777 通过、9 跳过，基线为 2732 通过、9 跳过；Llama2 全流程与一键入口退出码 0，产物指纹与基线一致 | Llama2 7B 全量回归唯一一次完整结果为 47 通过、1 失败，失败项是负载下近打平位的翻转，单独重跑通过且驱动轨迹与基线逐位相同，未按用户指示重跑，尚未取得 0 失败的干净全量；R4 的每 token KV 手推值没有直接断言，见问题 4 |
| Llama2 7B 不回归硬约束 | 部分完成 | 快速回归 0 失败；Llama2 全流程 summary 指纹与基线相同，pimir IR 指纹相同，tp16_pp4 放置文件与基线相比只有 `compiler.toolchain.graph_compiler.source_sha256` 一处不同；一键入口前后 9 个产物指纹不变，pimir 精化重新执行后产物逐字节相同 | 全量回归的 47/48 与验证边界中的说明相同，最终验收尚未闭环 |

　　总体结论：Qwen3-32B 的功能适配完成度高，G1 有完整的实跑证据；G2 的 25 个支持面都有对应物，Llama2 的快速回归、全流程与产物指纹保持，但 Llama2 全量回归尚未取得 0 失败的干净结果，最终验收不能完全闭环。建议先处理问题 1 并补上 Llama2 全量回归的干净结果，再进入交付；问题 2 到问题 4 可在同一轮修复中一并收敛。

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| flagos-pim-compiler 快速回归 `python -m pytest tests/ -q -k "not llama2_7b"` | 复用已有验证 | 2777 通过、0 失败、9 跳过，退出码 0，189 秒 | `test-results/pytest-quick-not-llama2_7b-20261209_1340.md` 与 `tmp/qwen3-impl-logs/closing3-quick-regression.log`；当前工作区改动，HEAD ce24616；运行于 2026-12-09 13:37 至 13:40；环境为 `env-pytorch.sh` 激活的 CPU torch 2.9.1；相关源码最后修改时间不晚于 06:18，真模型用例文件 12:23，均早于运行 |
| Qwen3-32B 真模型用例 `python -m pytest tests/ -q -m qwen3_32b -n 0` | 复用已有验证 | 9 通过、0 失败，退出码 0，2170 秒 | `test-results/pytest-qwen3_32b-20261209.md` 与 `tmp/qwen3-impl-logs/closing-qwen3_32b_tests.log`；当前工作区改动；运行于 13:00 至 13:36；环境加载 62GB 真权重；KV 区容差 atol=0.24 的依据是实施文档 Q8 与 `decisions.tsv` 记录的 2026-12-09 用户拍板 |
| Llama2 7B 全量回归 `python -m pytest tests/ -q -k "llama2_7b"` | 复用已有验证 | 47 通过、1 失败，退出码 1，3468 秒；失败项 `test_compiled_linear_end_to_end_matches_hf_generate[tp8_pp1]` 在当前工作区单独重跑通过（1528 秒，退出码 0） | `test-results/pytest-llama2_7b-20261209.md`、`tmp/qwen3-impl-logs/closing-llama2_tests.log` 与 `closing2-llama2-e2e-tp8pp1-standalone.log`；当前工作区改动；全量运行于 08:04 至 09:02，带 `-n 4`；用户指示本轮不重跑，未取得 0 失败的干净全量 |
| genesim `./run.sh --test` | 复用已有验证 | 全部通过，退出码 0，50 秒 | `tmp/qwen3-impl-logs/closing-genesim-test-round2.log`；当前工作区改动；运行于 10:39 至 10:40，晚于 `tests/sim/test_config_loader.py` 的 08:26 修改；另一次较早结果见 `l0-genesim-test-after-S.log` |
| Llama2 全流程 `python scripts/run_full_pipeline.py --num-stages 4` | 复用已有验证 | 退出码 0，6852 个算子，trace 来源 `{'pimir': 18338}`，summary 指纹 e3742c5fe4fde38e 与基线相同；tp16_pp4 放置文件除 `source_sha256` 外与基线一致 | `tmp/qwen3-impl-logs/closing-llama2_pipeline.log` 与 `test-results/full-pipeline/`；当前工作区改动，HEAD ce24616；运行于 06:50 至 08:04；与备份基线比较得到的唯一差异字段是 `compiler.toolchain.graph_compiler.source_sha256` |
| Llama2 一键入口 `./run_all.sh` | 复用已有验证 | 退出码 0，10 个请求完成，4.886 tokens/s，fits=true；9 个基线产物指纹前后不变，pimir 精化重新执行后产物逐字节相同 | `tmp/qwen3-impl-logs/closing-llama2_run_all.log` 与 `fingerprints-before-round2.txt`、`fingerprints-after-qwen3-run_all.txt`；运行于 07:21 至 08:34 |
| Qwen3-32B 全流程 `python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b` | 复用已有验证 | 退出码 0，14,815 秒，图骨架 26,116 个算子，完成 10 个请求，fits=true，trace 来源 `{'pimir': 37314}`，运行清单三项输入哈希与共享产物一致 | `tmp/qwen3-impl-logs/closing-qwen3_pipeline.log`、`test-results/full-pipeline-qwen3-32b/`；当前工作区改动；运行于 06:50 至 10:57；仿真 total_time_s 为 5858.053 |
| Qwen3-32B 一键入口 `./run_all.sh --model qwen3-32b` | 复用已有验证 | 退出码 0，13,153 秒，完成 10 个请求，fits=true，1.441 tokens/s，运行清单三项输入哈希与共享产物一致；Llama2 的 9 个基线指纹不变 | `tmp/qwen3-impl-logs/closing-qwen3_run_all.log`、`genesim/results/qwen3_32b/`；运行于 07:20 至 10:59；场景配置为 `results/scenario/ceva_64core_4e_4e5d61bc.yaml` |
| Qwen3-32B 仿真冒烟 `python -m pytest tests/test_genesim_simulation.py -q -m slow -k "qwen3" -n 0` | 复用已有验证 | 2 通过、7 不选中，退出码 0，1214 秒 | `tmp/qwen3-impl-logs/closing-qwen3_sim_smoke.log` 与 `test-results/pytest-qwen3-sim-20261209.md`；运行于 11:13 至 11:34 |
| 补充核对一 收集交集 | 复用已有验证 | 快速回归选中集合与 `-m qwen3_32b` 的交集为 0 行 | `tmp/qwen3-impl-logs/check1-collect-20261209.txt`；当前工作区改动 |
| 补充核对二 只读模型目录指纹 | 本次实际验证 | `fd5b6c6b94a81a66716c27672247a2786e540e74ebc40d76eab5153592254582`，84 个文件，与需求文档记录一致 | 本次执行 `find /data2/pengcheng-models/models/Qwen3-32B -type f -printf '%s %p\n' \| sort -k2 \| sha256sum`；只读目录，未改动 |
| 补充核对三 三仓 HEAD | 本次实际验证 | flagos-pim-compiler ce24616、genesim 20f4334、FlagTree a53187033 | 本次执行 `git -C <repo> rev-parse --short HEAD`；与需求基线一致 |
| 补充核对四 模型目录与模型名不符 | 复用已有验证 | `run_all.sh` 退出码 1，前后 `llama2_7b.ir` 指纹都是 1122cba75d37c13c | `tmp/qwen3-impl-logs/check4-model-dir-mismatch-20261209.txt` |
| 补充核对五 反向对照变红 | 复用已有验证 | 报“未对齐 head_dim=24”与“未对齐 head_dim=80”；去掉 q_norm 后偏差 0.6960 与真权重 15.5273；调度器报“既没有 q_head_id 也不是整层视图算子” | `tmp/qwen3-impl-logs/reverse-control-small-20261209.txt`、`reverse-control-genesim-20261209.txt`；真权重偏差见真模型报告 |
| 容量核算函数在真实 IR 上的数值 | 本次实际验证 | Qwen3-32B 的 8、16、32、64 段最重段字节分别为 9,357,408,256、5,456,621,568、3,506,228,224、2,531,031,552；输出头 1,555,824,640 字节，元素宽度 2.0；Llama2 的 4 段最重段 3,500,285,952 字节，按 16 路摊薄后每台 218,767,872 字节，与设计数字一致 | 本次只读调用 `scripts/export_fixed_pu_mapping.py` 的 `_per_stage_weight_bytes`、`_lm_head_bytes`、`_q_proj_elem_bytes`，输入为共享目录的 `models/qwen3_32b.ir` 与 `models/llama2_7b.ir`；环境为 `env-pytorch.sh` 激活的 Python |
| 设计 7.2 的 1 请求探路仿真 | 仅核对实现但未执行 | 未执行；实施文档偏差说明记录为“没有单独执行”，理由是两条全量运行已覆盖同一接线 | 实施文档 5.2 的对应行；不能据此宣称该探路命令已执行 |
| Qwen3-32B 的 `--skip-simulation` 接线检查 | 仅核对实现但未执行 | 未单独执行；`run_full_pipeline --model qwen3-32b` 全量运行覆盖了 A、0、B、C、D、A2 各步 | 实施文档 4.3 与设计 6.3；全量运行不能替代该命令的单独记录 |
| 本轮问题 1 到问题 4 的代码核对 | 仅核对实现但未执行 | 问题 1 由 `export_pp_placement.py` 与 `placement_export.py` 的映射来源、`refine_profile.py` 的校验与实施文档 I13 共同确认；问题 2、3、4 由测试源码与设计清单核对确认，未另跑用例 | 见各问题的涉及文件；未运行新的测试命令 |

　　未覆盖范围及其限制：本轮没有重跑任何小时级命令，包括 Llama2 7B 全量回归、Qwen3-32B 真模型用例、两条全流程仿真；也没有重复执行修复方已经跑过且代码未变的快速回归与 genesim 测试，因此这些结论依赖上表记录的既有日志与报告。所有复用行来自同一环境，flagos-pim-compiler 与 genesim 的 Python 由 `env-pytorch.sh` 激活，torch 2.9.1，Qwen3-32B 权重目录只读。适用性核对：相关源码最后修改时间均早于对应运行，`run_all.sh` 为 07:20:05，早于 07:20:30 的 Qwen3 一键入口；`tests/test_qwen3_32b.py` 为 12:23，早于 13:00 的真模型运行；其它源码不晚于 06:18。设计 7.2 的 1 请求探路仿真与 Qwen3-32B 的 `--skip-simulation` 接线检查没有单独执行，只能由全量运行覆盖同一接线，不能记作这两个命令已执行。Llama2 全量回归的 47/48 与探路缺失会限制 G2 最终验收的闭环；上述未覆盖范围不影响 G1 已完成、G2 功能面已完成的判断，但最终验收仍需补齐这两项证据。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
|------|----------|--------------|
| 图编译器 | 把模型翻译成计算图并决定数据怎么切给各台设备的程序，即 flagos-pim-compiler | 一、评审概述 |
| 算子编译器 | 把一种矩阵形状编译成设备程序的程序，即 FlagTree | 一、评审概述 |
| 模拟器 | 估算模型在设备上跑多快的程序，即 genesim | 一、评审概述 |
| 一键入口 | 一条命令串起多个步骤的脚本入口，本报告指 `run_full_pipeline.py` 与 genesim 的 `run_all.sh` | 一、评审概述 |
| DPU | 存算一体的处理单元，本报告里一台设备对应一个核 | 二、问题1 |
| 放置结果文件 | 记录每个算子落在哪台设备、本地形状与编译产物的文件 | 二、问题1 |
| 精化 | 用算子编译产物给图骨架每个算子填上成本的过程 | 二、问题1 |
| 图骨架 | 只含算子类型与形状的模型结构 | 二、问题1 |
| dpu_to_cluster | 逻辑 DPU 到物理核的对应表，CEVA 精化要求显式给出 | 二、问题1 |
| xdist_group | pytest 的分组标签，同组用例固定在同一并行 worker 执行 | 二、问题2 |
| 手推值 | 按 config.json 用算式人工算出来的数 | 二、问题4 |
| KV 缓存 | 注意力里保存历史键值的缓存 | 二、问题4 |
| 放置导出 | 把切分与编译结果写成放置结果文件的那一步 | 三、核心目标完成情况 |
| GEMM | 矩阵乘算子，本报告里的 448 个条目对应各投影的矩阵乘 | 三、核心目标完成情况 |
| pim mlir | 描述存算一体操作的中间表示文件 | 三、核心目标完成情况 |
| trace | 冻结的请求序列，仿真按它规定的长度跑 | 三、核心目标完成情况 |
| prefill 与 decode | 一次处理整段输入的计算与逐个生成 token 的计算 | 三、核心目标完成情况 |
| 贪心解码 | 每步取打分最高的词来生成 | 三、核心目标完成情况 |
| 退回计数 | 本该走编译内核却退回 numpy 实现的次数 | 三、核心目标完成情况 |
| 对拍 | 把两份实现的结果逐元素比对 | 一、评审概述 |
| G1 与 G2 | 需求文档里的两条核心目标编号 | 一、评审概述 |

# 实施进展文档：Qwen3-32B 稠密模型的全流程适配  
> 文档编号：implement-qwen3-32b-20261208  
> 创建日期：2026-12-09  
> 关联需求文档：request-qwen3-32b-20261208  
> 关联设计文档：design-qwen3-32b-20261208  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）；FlagTree（算子编译器）本期不改  
> 关联评审文档：review-qwen3-32b-20261209-round01、review-qwen3-32b-20261209-round02、review-qwen3-32b-20261209-round03（三份的问题与修复记录统一见第七节；round01 的 4 个问题在 round02 里按同一变体复列）  
> 起始基线：flagos-pim-compiler `main@ce24616`、genesim `fjg-dev@20f4334`、FlagTree `develop@a53187033`（开始实施前记录；dev-flow 任务配置 `use_worktree = false`，三仓直连原仓、不建 worktree。flagos-pim-compiler 工作区在基线之上已有未提交改动，全部是流程文档：`docs/decisions.tsv` 被修改，`docs/request-`、`docs/design-`、`docs/flow-state-`、`docs/progress-qwen3-32b-20261208.md` 未跟踪；genesim 与 FlagTree 工作区干净）  

## 一、实施概述  

### 1.1 任务范围  

　　范围取自设计文档第 1.3 节与 5.1 节的文件级改动清单：把两个仓库里的模型专用点改成由模型 config 驱动，补上分组查询注意力与逐头归一化两类计算，修正一处图层分块，为 Qwen3-32B 新增显式入口、独立标记的测试和带模型名的产物。FlagTree 经设计文档 E6 的 64 次实编验证不需要改。MoE、量化、训练、新性能优化、GML 导出与 CEVA 厂商链路、九项扩展能力都不在范围内。

　　任务单元沿用设计文档 6.2 节的拆分：编译器仓 12 个单元（T1 到 T12），genesim 仓 5 个单元（S1 到 S5）。执行方式按设计文档图 2 的依赖：文件不相交的单元由不同的执行代理在同一工作区同时推进，写同一文件的改动收在同一个代理手里；主对话负责分配、汇总、逐个审阅改动，并在合并点跑回归。测试先行按设计文档 7.2 节的“先红后绿”执行：小配置用例文件 `tests/test_qwen3_small.py` 先整体写好并在未修的代码上跑出红灯，之后各代码单元才让它转绿。

### 1.2 完成标准  

　　三条同时满足才算完成：设计文档的全部任务项都有对应的已完成单元，对应测试全部通过，全量回归没有新增失败。Llama2 7B 的兼容是硬约束，既有用例不得删、改、放宽、跳过。

### 1.3 实施结论  

总体完成状态：全部完成（等待用户裁决的事项除外）。17 个任务单元与第 2、3 轮评审修复的代码、测试都已完成并通过：设计文档的任务项都有对应的已完成单元，对应测试全部通过，快速回归、llama2 7B 全量回归与 Qwen3-32B 真模型用例在最终工作区上都是 0 失败，见第四节与 7.3。三个仓的改动全部保持未提交，HEAD 仍是起始基线；genesim 与 FlagTree 在第 3 轮评审修复中没有改动。

　　需求文档两条核心目标与 Llama2 不回归硬约束的完成度如下，条目名称沿用评审报告第三节。

| 目标 | 状态 | 依据 |
|------|------|------|
| G1 走通 Qwen3-32B 稠密模型的全流程（图编译、算子编译、genesim 仿真） | 已完成 | 全流程退出码 0，完成 10 个请求，total_time_s 为 5858.053；`./run_all.sh --model qwen3-32b` 退出码 0，1.441 tokens/s。设计 7.2 的 `--skip-simulation` 接线检查、独立放置导出、1 请求探路仿真在最终代码上各执行一次，退出码都是 0，见 4.3 |
| G2 同时兼容 llama2 7b 与 Qwen3-32B，从 numpy 功能仿真到 genesim 性能评估 | 已完成 | Qwen3-32B 真模型用例 9 项通过，其中每 token 的 KV 字节手推值断言（第 2 轮评审修复加入）在最终代码上第一次用真实权重执行并通过；快速回归 2786 通过、0 失败、9 跳过；需求表 1 的 25 行未覆盖项在设计 7.4 都有对应证据 |
| Llama2 7B 不回归 | 已完成 | llama2 7B 全量回归 48 通过、0 失败；llama2 全流程与一键入口退出码 0，summary 指纹与需求基线相同；共享目录里 llama2 产物的指纹自 2026-12-09 07:22 起没有变化。不带方案的独立放置导出比第 2 轮评审修复之前多出核映射，算子条目与方案路径的产物逐项相同，见 5.2 |

　　第 3 轮评审报告把 G2 与 Llama2 不回归记为部分完成，差距有三处：llama2 7B 全量回归没有 0 失败的干净结果；真模型用例新增的 KV 断言没有在真实权重上执行；设计 7.2 的 `--skip-simulation` 接线检查与 1 请求探路仿真没有单独执行。三处都在第 3 轮评审修复的收尾里补齐。剩余的只有等待用户裁决的待确认事项（第六节），不影响代码与测试的完成状态。

## 二、任务完成清单  

| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| T1 | `head_dim_of`、`load_causal_lm`、`compile_llama2` 改调并给 `optimize_graph` 传 `dma_align` | 4.1、4.5 | 已完成 | 先红后绿，见 4.2 |
| T2 | `sdpa_kv_info` 加 `q_heads`，`sdpa_kernel` 按它循环，`concat_kernel` 处理单段 | 4.2、4.3 | 已完成 | 多头小 Llama 五种切分的探针在合入前后偏差相同 |
| T3 | 切分规则加两条 replicate，线性层消费 replicate 报错 | 4.4 | 已完成 |  |
| T4 | `_tile_plan`、`tile_graph`、`optimize_graph` 加 `dma_align` | 4.5 | 已完成 |  |
| T5 | `paths.json` 与 `paths.py` 增加模型目录与 `model_dir_of` | 4.1 | 已完成 |  |
| T6 | 归一化代表形状按算子宽度 | 4.7 | 已完成 |  |
| T7 | `run_full_pipeline.py` 的 `--model` 与文件名派生 | 4.8 | 已完成 | 拒绝非法段数的位置见偏差说明第 2 条 |
| T8 | `export_pp_placement.py` 的 `--model` 与装载前校验策略 | 4.6、4.8 | 已完成 |  |
| T9 | `pytest.ini` 登记 `qwen3_32b` 并默认排除 | 4.10 | 已完成 |  |
| T10 | `tests/test_qwen3_small.py` 小配置用例 | 4.1 到 4.5、4.10 | 已完成 | 14 个用例、参数化后 19 项，另加第 2 轮评审修复的收集检查 1 项，共 20 项，全部通过 |
| T11 | `tests/test_qwen3_32b.py` 真模型用例 | 4.10 | 已完成 | 7 个用例、9 项全部通过。`test_full_model_kv_region_matches_hf_cache` 原先在 64 层的末层超出 KV 区容差，按需求 R8 转 Q8；用户拍板后改用 Qwen3-32B 专用容差 atol=0.24、rtol=2e-2，见 4.3 与 Q8 |
| T12 | 六个既有测试文件各加用例 | 7.1 | 已完成 | 仿真冒烟两项在收尾时都通过，见 4.2 与 4.3 |
| S1 | 图骨架每层加两个 `RMSNORM`；调度器的整层算子集合提成常量并加 `RMSNORM` | 4.7 | 已完成 | llama2 图骨架指纹不变 |
| S2 | `write_scenario_conf` 加三个可选参数 | 4.9 | 已完成 |  |
| S3 | `_per_stage_weight_bytes` 容量核算含词嵌入、输出头、归一化 | 4.6 | 已完成 |  |
| S4 | `run_all.sh` 的 `--model` 与模型目录核对 | 4.9 | 已完成 | 无单元测试（设计 N9），替代检查见 4.2 |
| S5 | `conf/sim_qwen3_32b_*.yaml` 九份同族配置 | 4.9 | 已完成 |  |
| R2-1 | 评审 round02 问题 1：不带方案的放置导出在 CEVA 画像下补出核映射 | 设计 3.2、7.2 | 已完成 | 先红后绿，见 7.1 |
| R2-2 | 评审 round02 问题 2：四条直接编译用例进分组，另加收集检查 | 4.10 | 已完成 | 见 7.1 |
| R2-3 | 评审 round02 问题 3：既有用例的打桩目标改为 `model_dir_of`，删掉只为打桩保留的导入 | 4.8 | 已完成 | 见 7.1 |
| R2-4 | 评审 round02 问题 4：两条用例补每 token 的 KV 字节手推值断言 | 7.1、需求 R4 | 已完成 | 见 7.1 |
| R2-5 | 评审 round02 问题 5：容量核算的输出头聚合纳入逐项数值校验 | 4.6 | 已完成 | 见 7.1 |
| R3-1 | 评审 round03 问题 1：同进程调用 GeneSim 代码的用例结束后，sys.path 恢复成用例开始前的样子 | 7.1、7.2（测试与验证） | 已完成 | 先红后绿，见 7.1 |
| R3-2 | 评审 round03 问题 2：补写第七节与验证正文，更新独立导出、已知问题与待确认事项的状态 | 7.2 | 已完成 | 见 7.1、7.3 |
| R3-3 | 评审 round03 问题 3：CEVA 下带方案的导出同样在装载权重之前核对用满全部核 | 4.6、4.10 | 已完成 | 先红后绿，见 7.1 |
| R3-4 | 评审 round03 问题 4：收集检查改为重新收集整个文件，与 `-k`、`-m` 选择无关 | 4.10 | 已完成 | 先红后绿，见 7.1 |
| R3-5 | 评审 round03 核心目标的差距：在最终代码上执行 `--skip-simulation` 接线检查、独立放置导出与 1 请求探路仿真，补真模型用例与 llama2 7B 全量回归 | 7.2 | 已完成 | 见 4.3 |

## 三、代码改动详情  

### 3.1 改动总览  

- 新增文件数：11（编译器仓 2 个测试文件；genesim 仓 9 份配置）  
- 修改文件数：36（编译器仓 27 个；genesim 仓 9 个）  
- 删除文件数：0  
- 核心改动说明：结构参数与模型装载收成 `head_dim_of` 与 `load_causal_lm` 两个出处；注意力命令的每个 KV 头条目带上它服务的查询头列表，内核按列表循环，单段拼接按恒等拷贝写回；切分规则表登记两条 replicate；图层分块把 DMA 对齐量作为硬约束；两个编译器入口与 `run_all.sh` 增加 `--model`，文件名与目录由模型名派生；genesim 图骨架每层增加两个 `RMSNORM`，调度器的整层算子集合提成模块级常量，容量核算补上漏数的权重。评审 round02 的修复另做四处：不带方案的放置导出在 CEVA 画像下补出核映射（`genesim_bridge/placement_export.py`），容量核算对图上每份权重逐项校验，四条直接编译的小配置用例进分组并加一条收集检查，一条既有用例的打桩目标改到现行入口。评审 round03 的修复另做三处：每条用例结束后把 sys.path 里排在本仓根目录之前的部分恢复成用例开始前的样子（`tests/conftest.py`），CEVA 下带方案的导出同样在装载权重之前核对用满全部核（`scripts/export_pp_placement.py`），收集检查改为重新收集整个文件（`tests/test_qwen3_small.py`）。改动量：编译器仓已跟踪文件 +1436 / -100（去掉流程日志 `docs/decisions.tsv` 的 +36 / -0 之后是 +1400 / -100），另新增 1454 行测试；genesim 仓已跟踪文件 +688 / -50（含 Q6 所述、尚未入账的一条用例），另新增配置 772 行。  

### 3.2 详细改动清单  

| 文件路径 | 改动类型 | 改动内容简述 | 核心函数/类 | 对应任务ID |
|----------|----------|--------------|-------------|------------|
| flagos-pim-compiler/paths.json | 修改 | 增加 `qwen3_32b_model_dir` | 无 | T5 |
| flagos-pim-compiler/genesim_bridge/paths.py | 修改 | `_ENV_VARS` 加 `QWEN3_32B_MODEL_DIR`；新增三个名字 | `qwen3_32b_model_dir`、`MODEL_NAMES`、`model_dir_of` | T5 |
| flagos-pim-compiler/contracts/compile_slots.py | 修改 | 新增读取函数，`from_config` 改调它 | `head_dim_of`、`CompileSlots.from_config` | T1 |
| flagos-pim-compiler/contracts/partition_plan.py | 修改 | 模式类型与 `_VALID_MODES` 加 replicate | `PartitionPlan` | T3 |
| flagos-pim-compiler/graph/strategy.py | 修改 | 规则表末尾加两条 replicate，模式类型扩展 | `LLAMA_WEIGHT_RULES`、`ShardStrategy.match` | T3 |
| flagos-pim-compiler/graph/spec_prop.py | 修改 | 线性层消费的权重遇 replicate 报错 | `_weight_spec` | T3 |
| flagos-pim-compiler/graph/opt_passes.py | 修改 | 三个函数加 `dma_align`，默认 0 不约束 | `_tile_plan`、`tile_graph`、`optimize_graph` | T4 |
| flagos-pim-compiler/runtime/compile.py | 修改 | 新增装载函数；`compile_llama2` 调 `head_dim_of`，三处 `optimize_graph` 传 `dma_align` | `load_causal_lm`、`compile_llama2` | T1 |
| flagos-pim-compiler/runtime/kernels.py | 修改 | KV 头条目带 `q_heads`；内核按它循环；单段拼接不编译 | `sdpa_kv_info`、`sdpa_kernel`、`concat_kernel` | T2 |
| flagos-pim-compiler/genesim_bridge/op_classify.py | 修改 | `_normalize_ir` 加 `width`；RMSNORM 配方收宽度 | `_normalize_ir`、`build_recipes` | T6 |
| flagos-pim-compiler/genesim_bridge/cost_extractor.py | 修改 | RMSNORM 按算子自己的输入宽度发 IR | `_measure` | T6 |
| flagos-pim-compiler/scripts/run_full_pipeline.py | 修改 | `--model`；文件名与目录随模型名；`_pimir_ir_name()`；删掉只为测试打桩保留的 `llama2_7b_model_dir` 导入 | `parse_args`、`main`、`step_a2_refine_pimir_ir`、`step_zero_pu_mapping`、`step_bcd_export` | T7、R2-3 |
| flagos-pim-compiler/genesim_bridge/placement_export.py | 修改 | 新增 `ceva_dpu_to_cluster`；不带方案（或方案没带映射）的导出在 CEVA 画像下补出与 GeneSim 整核方案同一规则的一对一核映射；说明与报错写明“用满全部核”对带方案的导出同样适用 | `ceva_dpu_to_cluster`、`export_placement_for_strategy` | R2-1、R3-3 |
| flagos-pim-compiler/scripts/export_pp_placement.py | 修改 | `--model`；装载前校验策略并提示合法取值；文件名前缀随模型名；CEVA 下带不带方案都在装载权重之前核对策略用满画像的全部核 | `parse_args`、`main`、`build_strategy` | T8、R2-1、R3-3 |
| flagos-pim-compiler/pytest.ini | 修改 | 登记 `qwen3_32b`，默认排除 | 无 | T9 |
| flagos-pim-compiler/tests/test_qwen3_small.py | 新增 | 小配置用例，含通信计划与并发两类；调用编译入口的用例都带同策略的 `xdist_group`，另有一条收集检查（重新收集整个文件，与 `-k`、`-m` 选择无关）；配置宽度用例补每 token 的 KV 字节手推值 | 无 | T10、R2-2、R2-4、R3-4 |
| flagos-pim-compiler/tests/test_qwen3_32b.py | 新增 | 真模型用例；KV 区用例的 K、V 两处 `allclose` 用 Qwen3-32B 专用容差 atol=0.24、rtol=2e-2（用户批准，见 5.2）；内存台账用例补每 token 的 KV 字节手推值 | 无 | T11、R2-4 |
| flagos-pim-compiler/tests/test_kernels.py | 修改 | 5 个新用例；既有手工 payload 补 `q_heads` | 无 | T2 |
| flagos-pim-compiler/tests/test_strategy.py | 修改 | 5 个新用例 | 无 | T3、T12 |
| flagos-pim-compiler/tests/test_opt_passes.py | 修改 | 1 个新用例 | 无 | T4 |
| flagos-pim-compiler/tests/test_paths.py | 修改 | 1 个新用例 | 无 | T5 |
| flagos-pim-compiler/tests/test_genesim_bridge.py | 修改 | 4 个新用例函数，参数化后 6 项 | 无 | T6、T12 |
| flagos-pim-compiler/tests/test_run_full_pipeline_phase.py | 修改 | `TestModelSwitch` 的 5 个新用例 | 无 | T7 |
| flagos-pim-compiler/tests/test_export_pp_placement_budget.py | 修改 | 3 个新用例；另加 4 个：CEVA 下不带方案而没用满核时在装载权重之前退出，带核映射但没用满核的方案同样在装载权重之前退出，独立导出命令在 CEVA 画像下写出能被精化消费的映射，带满核方案的导出放行并用方案里的映射 | 无 | T8、R2-1、R3-3 |
| flagos-pim-compiler/tests/test_placement_export.py | 修改 | 3 个新用例：补出的核映射与 GeneSim 整核方案逐项相同，不带方案的导出产物能过精化与严格运行清单的校验（另断言调优器形态的方案在导出函数里被拒），同进程调用 GeneSim 代码的用例跑过之后本仓的 `backend.dpu_sdk` 仍能导入 | 无 | R2-1、R3-1、R3-3 |
| flagos-pim-compiler/tests/test_batch_sweep_report.py | 修改 | 1 条既有用例的打桩目标从 `llama2_7b_model_dir` 改为 `model_dir_of`，断言不动 | 无 | R2-3 |
| flagos-pim-compiler/tests/conftest.py | 修改 | 自动生效的夹具：每条用例结束后，把 sys.path 里排在本仓根目录之前的部分恢复成用例开始前的样子 | `_drop_paths_inserted_ahead_of_repo` | R3-1 |
| flagos-pim-compiler/tests/test_pytest_report.py | 修改 | 1 个新用例：在隔离的临时工程里核对这个夹具，插到本仓根目录之前的路径被撤掉，追加在末尾的不动 | 无 | R3-1 |
| flagos-pim-compiler/tests/test_genesim_simulation.py | 修改 | 2 个带 slow 标记的仿真冒烟 | 无 | T12 |
| genesim/src/ir/model_ir.py | 修改 | qwen3 每层在 q、k 投影后各加一个 `RMSNORM` | `build_from_hf_config` | S1 |
| genesim/src/scheduler/gene_sim_scheduler.py | 修改 | 模块级常量 `ATTENTION_LAYER_WIDE_TYPES`，含 `RMSNORM` | `_expand_attention_tensor_parallel_group` | S1 |
| genesim/scripts/export_fixed_pu_mapping.py | 修改 | 返回最重一段，含词嵌入、输出头、末层归一化；图上每份 `.weight` 常驻量都过同一道数值校验后才进入输出头算式，输出头为负也拒绝 | `_per_stage_weight_bytes`、`_q_proj_elem_bytes`、`_lm_head_bytes` | S3、R2-5 |
| genesim/src/config_loader.py | 修改 | 三个可选参数 `ir_path`、`results_dir`、`pim_traces_dir` | `write_scenario_conf` | S2 |
| genesim/run_all.sh | 修改 | `--model` 与 `GENESIM_MODEL`；文件名随模型名；模型目录与 `model_type` 核对 | 无 | S4 |
| genesim/conf/sim_qwen3_32b_*.yaml | 新增 | 9 份同族配置，输出目录带模型名 | 无 | S5 |
| genesim/tests/sim/test_model_ir.py | 修改 | 1 个新用例 | 无 | S1 |
| genesim/tests/sim/test_compiler_placement.py | 修改 | 1 个新用例，含反向对照 | 无 | S1 |
| genesim/tests/sim/test_export_fixed_pu_mapping.py | 修改 | 2 个新用例，另加一行导入 | 无 | S3、R2-5 |
| genesim/tests/sim/test_config_loader.py | 修改 | 2 个新用例 | 无 | S2、S5 |

### 3.3 实施问题记录  

| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | T1 的两条目标用例红灯都停在缺 `load_causal_lm`，`head_dim_of` 缺失没有被直接证明 | 两条用例开头都从 `runtime.compile` 导入装载函数 | 分两步实现，中间补跑一次，第二次红灯是缺 `head_dim_of` | `runtime/compile.py`（`load_causal_lm`、`compile_llama2`） | `tests/test_qwen3_small.py::test_loader_picks_class_from_architectures`、`::test_head_dim_of_reads_config` |
| I2 | T9 只改配置，没有天然的失败用例 | 登记 marker 不触发任何断言 | 仓库外临时探针带 `qwen3_32b` 标记并让未知标记告警升级为错误，收集即红 | `pytest.ini` | 只收集核对，见 4.2 |
| I3 | 需要确认注意力内核收到的 k、v 有几行，才能定写缓存那一行的下标口径 | 已装 transformers 4.57.6 的注意力在带四维掩码时不走 `enable_gqa`，先 `repeat_kv` 再改形，内核收到的是按查询头展开后的行 | 内核取 `q_heads[0]` 那一行，前提写进文档串 | `runtime/kernels.py`（`sdpa_kernel`） | `tests/test_kernels.py::test_sdpa_kernel_follows_q_heads_for_grouped_query_attention` |
| I4 | 同一后端第二次调用测试辅助函数抛 duplicate command id | 辅助函数每次造编号为 0 的命令，后端按编号去重 | 每步之前调 `backend.reset_events()` | `tests/test_kernels.py` | 多步 sdpa 与拼接用例 |
| I5 | 带层号的权重名不能用 `register_buffer` 注册 | `get_attr` 目标对应嵌套模块，`q_norm` 是子模块 | 夹具用 `ModuleList` 加嵌套 `Module` 搭出同名层级 | `tests/test_strategy.py` | `test_per_head_norm_weight_is_copied_to_every_dpu_of_its_stage` |
| I6 | 小配置用例有五处在红灯之后修正了测试自身错误 | meta 设备上建模型没设默认 dtype；`Qwen3Config` 的 `head_dim` 缺省是 128；`get_attr` 目标多一层 `model.` 前缀且含旋转频率表缓冲区；并发用例只按第 0 层生成 KV 规格；replicate 最小图只有 1 层却分 2 段 | 建骨架时默认 dtype 设为 fp16；回退分支用删属性与置 None 两种形态；按目标路径从导出图取张量（`_resident_tensor`）；改用 `kv_specs_from_strategy`；最小图改用单段策略 | `tests/test_qwen3_small.py` | 该文件 19 项 |
| I7 | 容量核算取最重一段时 `max` 会静默吞掉 NaN | `max(首段, NaN)` 返回第一个操作数 | 词嵌入与末层归一化的常驻量和层权重走同一个数值校验 | `genesim/scripts/export_fixed_pu_mapping.py`（`_per_stage_weight_bytes`） | `genesim/tests/sim/test_export_fixed_pu_mapping.py::test_weight_aggregation_counts_embedding_head_and_norm` |
| I8 | Qwen3 的场景配置不能在精化之前解析 | `ir_path` 要求文件存在，而精化 IR 由精化这一步产出 | 非默认模型在精化之后带精化 IR 与两个输出目录再解析，见偏差说明第 1 条 | `genesim/run_all.sh`（`scenario_conf`） | 脚本开头的 dry-run，见 4.2 |
| I9 | `run_full_pipeline.py` 里 `llama2_7b_model_dir` 成了没人调用的导入却不能删 | `tests/test_batch_sweep_report.py:1619` 按名给它打桩，属性不存在就报 AttributeError；该文件不在改动清单 | 保留导入并加注释。评审 round02 问题 3 的修复把打桩目标迁走，这个导入已经删掉，见 I21 | `scripts/run_full_pipeline.py` | `tests/test_batch_sweep_report.py` 既有用例不改自过 |
| I10 | 装载前拒绝非法策略的两个用例最初断言标准错误输出，抓不到消息 | 进程内抛出的 `SystemExit` 不打印消息 | 改为断言 `SystemExit.code` 带的消息 | `tests/test_export_pp_placement_budget.py` | 两个 illegal 用例 |
| I11 | `test_refined_qwen3_ir_preserves_structure` 在产物生成前只会跳过，看不到红绿 | 它读共享目录里收尾流程才产出的文件 | 仓库外探针把 `genesim_models_dir` 指到临时目录验证分辨力：一致的产物通过，改了输出形状或成本为负时失败 | `tests/test_genesim_bridge.py` | 该用例两项 |
| I12 | `run_all.sh --model qwen3-32b` 的仿真启动即报“op207（GEMV_CONTEXT）的 PIM MLIR 计算原语与算子语义不一致” | 生效的场景配置里放置文件仍是 llama2 的 `llama2_7b_tp16_pp4_placement.json`、轨迹仍是 `llama2_7b.trace`：基础配置 `ceva_64core_4e.yaml` 写死的是 llama2 的两项，而脚本按“与所选模型自己的默认路径是否相等”决定要不要覆盖，Qwen3 用默认放置与轨迹时两项都不覆盖 | 非默认模型一律覆盖放置与轨迹两项，默认模型仍只在换了输入时覆盖 | `genesim/run_all.sh`（`scenario_conf`） | 无单元测试（设计 N9）；红灯是失败日志与生效配置的留档 `qwen3-impl-logs/red-genesim-S4-scenario-20261209.txt`，绿灯是抽出该函数的 dry-run：Qwen3 的生效配置三个输入都指向带模型名的文件，llama2 默认配置与改动前逐字节相同（指纹前 16 位 d73152c551fe249b） |
| I13 | 设计 7.2 的独立放置导出命令跑完之后，`run_all.sh --model qwen3-32b` 在精化之前以“放置 sidecar 缺少 dpu_to_cluster”退出 | 不带 `--partition-plan` 的导出在仓内合成方案，方案不带逻辑 DPU 到物理核的映射；CEVA 精化要求每个逻辑 DPU 显式映射到一个物理核 | 按 `run_all.sh` 缺放置文件时打印的提示走方案路径：先由 genesim 的 `export_fixed_pu_mapping.py` 生成方案，再用 `--partition-plan` 导出；产物文件名相同 | 无代码改动，只换收尾命令。评审 round02 问题 1 的修复让不带方案的导出自己补出核映射，这条绕行不再需要，见 I18 | 日志 `qwen3-impl-logs/closing-qwen3_pu_mapping.log`、`closing-qwen3_export_placement_plan.log` |
| I14 | `test_full_model_kv_region_matches_hf_cache` 在 64 层真模型上按原容差失败：`layer63 dpu56 head0 V 区不匹配: max diff 0.140625` | 不是代码缺陷，也不是索引错误。进入第 63 层的残差流最大绝对值达 17,610，fp16 在这个量级上的最小间隔是 16；两套 fp16 实现各自舍入，到末层时归一化输入已相差 0.56%（均方根），再被 v 投影的相消放大。PyTorch 自身的 fp16 对 fp32、HF 的 eager 对 sdpa 在末层同样超出这个容差 | 先按需求 R8 不改阈值、不改用例，把实测分布记入 Q8；用户拍板方案 C（2026-12-09）之后，这条用例的 K、V 两处 `np.allclose` 改用 Qwen3-32B 专用容差 atol=0.24、rtol=2e-2，函数注释写明口径与实测依据。其余用例与 llama2 的容差不变 | `tests/test_qwen3_32b.py:317`（`test_full_model_kv_region_matches_hf_cache`） | 该用例本身。探针与重放：`qwen3-impl-logs/kv-probe/analysis-full.txt`；改成 0.24 之前在探针数据上重放，11 个瓦片不通过，首条与 07:31 那次逐位相同；改成 0.24 之后 48 个瓦片全过，所需的最小 atol 是 0.2365（`kv-probe/replay-atol-0.24-20261209.txt`）；真模型全量 9 项通过，见 4.3 |
| I15 | 设计 N10 与 7.1 称 KV 区容差“是本设计新定的，llama2 没有先例”，与代码现状不符 | llama2 早有同判法的用例，即 `tests/test_strategy_llama2_7b.py` 的 `test_real_llama2_7b_kv_region_matches_hf_cache_under_every_strategy`，容差是 `allclose(rtol=2e-2, atol=3e-2)`，12-09 的运行里三种切分都通过 | 这个容差按 llama2 的现行标准对待，不当作本设计可以调整的临时值；Qwen3-32B 真模型用例后来另定的容差见 I14 与 Q8，llama2 的容差没有跟着变；设计表述的更正列入 Q10 | 无 | 该 llama2 用例在 `test-results/pytest-llama2_7b-20261209.md` 里为 PASS |
| I16 | 日志里部分测试文件的位置显示成 `/data/fjg/flagOS/flagos-pim-compiler/tests/...`，那是另一份检出 | `tests/__pycache__` 里的 pytest 字节码缓存带着这些文件当年在另一份目录下编译时的 `co_filename`；缓存按源文件的修改时间与大小校验通过后被直接加载 | 只是显示问题，不处理：被测模块的 `__file__` 逐个核对都在本仓，另一份检出里没有 replicate 规则，而失败日志里的策略带着 replicate 规则 | 无 | 仓库外核对：导入各模块并打印 `__file__` |
| I17 | llama2 全量在 12-09 的运行里 `test_compiled_linear_end_to_end_matches_hf_generate[tp8_pp1]` 失败：第 12 个 token 取了 739 而不是 450；12-07 的基线报告里它通过 | 那一步是解码第 6 步，参考的 top-2 是 450 与 739，间距只有 0.0625，属于近打平位，微小的数值扰动就会翻转。排查结果有三条：llama2 tp8_pp1 的两张图与命令计划在基线源码和当前工作区上的指纹相同（prefill e94732aa4289b106、decode 488e32d312515943）；驱动生成的是 numpy 镜像路径，它的逐步 logits 在当前工作区跑两次、在基线源码上跑一次，三份逐位相同（16 步共 512,000 个元素，指纹 7af0f016d4b4e900），token 与 HF 一致；这条用例在当前工作区单独重跑通过。翻转只出现在带编译内核对拍、4 个 worker 并行且机器负载很重的那一次运行里，没能复现 | 不改代码；全量回归要在内存空闲的机器上重跑一次取干净结果，列入 Q9（后续两次全量都是 48 通过、0 失败，Q9 已关闭） | 无 | `qwen3-impl-logs/closing2-llama2-e2e-tp8pp1-standalone.log`、`probe2-llama2-tp8pp1-baseline-run1.log`、`probe2-llama2-tp8pp1-current-run1.log`、`probe2-llama2-tp8pp1-current-run2.log`、`kv-probe/llama2-tp8pp1-*.npz` |
| I18 | 评审问题 1：设计 7.2 的独立放置导出产物没有 `dpu_to_cluster`，CEVA 精化拒绝消费；I13 当时只换了收尾命令绕过 | `export_placement_for_strategy` 不带方案时合成的 `PartitionPlan` 不带映射；CEVA 的精化、严格运行清单与仿真启动校验都把映射当硬前提，生产端既不补也不提前拒绝。同类入口共 7 处，矩阵见 7.1 的族级收口 | 在合成方案处统一补出：新增 `ceva_dpu_to_cluster`，CEVA 画像下第 k 台 DPU 落在第 k 个核，与 GeneSim 整核方案同一规则；策略没用满画像的全部核就拒绝，`export_pp_placement.py` 在装载权重之前做同一项核对。评审给了“提前拒绝”与“导出器补映射”两种修法，选后者的理由是设计 3.2 与 7.2 的命令链要求独立导出的产物被 `run_all.sh` 直接消费，前者要改设计 7.2 的命令。仓内调优器 `tune/steps.py` 的 `_fixed_partition_plan` 已有同一条规则的实现，调优器不在本期范围，没有合并，记入 K10 | `genesim_bridge/placement_export.py`（`ceva_dpu_to_cluster`、`export_placement_for_strategy`）、`scripts/export_pp_placement.py`（`main`） | `tests/test_placement_export.py::test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan`、`::test_standalone_export_under_ceva_carries_a_consumable_mapping`、`tests/test_export_pp_placement_budget.py::test_standalone_export_rejects_partial_cores_before_loading_weights`、`::test_standalone_cli_export_under_ceva_writes_the_mapping` |
| I19 | 评审问题 2：分组标记只挂在参数化辅助函数上，四条直接编译的用例逃出分组；另有 1 项的分组与它编译的策略不符 | 分组不是所有编译用例的共同属性；`test_wrong_head_dim_is_rejected[small-config]` 标的是 tp1_pp2，编译的却是 tp4_pp1 | 四条用例按各自编译的策略打标记，那一项改标 tp4_pp1；另加收集检查 `test_compiling_tests_sit_in_their_strategy_group`：静态找出直接或经辅助函数调用编译入口的用例，逐项核对分组标记恰有一个且等于它所编译的策略，并核对四组齐全 | `tests/test_qwen3_small.py` | 该文件 20 项；逐用例落在哪台 worker 见 4.2 |
| I20 | 评审问题 5：容量核算的输出头聚合没过数值校验，非代表层的 NaN 被静默吞掉，负的输出头也不报错；I7 只覆盖了代表层与两笔新增常驻量 | `_lm_head_bytes` 自己对全部 `.weight` 求和，游离在主循环的逐项校验之外；两段取大小时 `max` 遇 NaN 返回第一个操作数 | 主循环改成对图上每一份 `.weight` 常驻量先校验（有限、非负）再累加，合计传给 `_lm_head_bytes`；输出头求出后拒绝非有限值与负值；两段各自校验后再比较。合法 IR 的数值不变 | `genesim/scripts/export_fixed_pu_mapping.py`（`_per_stage_weight_bytes`、`_lm_head_bytes`） | `genesim/tests/sim/test_export_fixed_pu_mapping.py::test_weight_aggregation_validates_weights_outside_layer_zero`、`::test_weight_aggregation_counts_embedding_head_and_norm` |
| I21 | 评审问题 3：`tests/test_batch_sweep_report.py:1619` 打桩的 `llama2_7b_model_dir` 已不被主流程调用，I9 为了迁就它保留了导入；站点配置缺这个目录时主流程直接报“未配置站点路径” | 模型目录解析集中到 `model_dir_of` 之后没有迁移打桩目标 | 打桩目标改为 `model_dir_of`，`run_full_pipeline.py` 删掉只为打桩保留的导入；打到主流程模块的 26 个名字逐个核对，失效的只有这一处 | `tests/test_batch_sweep_report.py`、`scripts/run_full_pipeline.py` | `tests/test_batch_sweep_report.py::test_main_export_includes_per_slot_for_overlap_and_reuse`，另加仓库外探针：站点配置不可用时旧打桩报错、新打桩通过 |
| I22 | 评审问题 4：需求 R4 的“每 token 的 KV 字节等于手推值”在两条用例里都没有断言 | 设计 7.1 的预期结果漏列了这一项 | 两条用例都调用 `memory/kv_layout.py` 的 `kv_bytes` 推导每 token 的字节数，与手推的 512、4096（小配置 128、256）比较；小配置用例另带元素宽度翻倍的反向对照 | `tests/test_qwen3_32b.py`、`tests/test_qwen3_small.py` | `test_full_model_memory_footprint_matches_hand_values`、`test_compile_reports_config_widths` |
| I23 | 评审 round03 问题 1：`test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan` 跑过之后，同一进程里后面的用例导入 `backend.dpu_sdk` 报 `No module named 'backend.dpu_sdk'`；整文件 `-n 0` 是 2 失败 67 通过 | 同进程调用 GeneSim 代码的用例把它的 src 插到 sys.path 最前面且不恢复，两仓都有顶层 `backend` 包，后面首次导入 `backend.dpu_sdk` 的用例解析到 GeneSim 的包。同一文件里既有的 `test_fused_gate_kernel_carries_the_activation` 有同样写法，只修新增的两条用例，整文件串行运行仍会失败 | `tests/conftest.py` 加自动生效的夹具，每条用例结束后把 sys.path 里排在本仓根目录之前的部分恢复成用例开始前的样子；追加在末尾的路径不动，`tune/_genesim.py` 的 `_ensure_genesim_path` 按缓存只追加一次，撤掉它后面的用例会导入失败 | `tests/conftest.py`（`_drop_paths_inserted_ahead_of_repo`） | `tests/test_pytest_report.py::test_paths_inserted_ahead_of_the_repo_do_not_outlive_a_test`、`tests/test_placement_export.py::test_cross_repo_tests_leave_this_repo_importable` |
| I24 | 评审 round03 问题 3：带核映射但只用 8 台 DPU 的方案配 64 核画像时，命令行入口放行并装载了权重，随后在导出函数里抛出未捕获的 `ValueError` | 第 2 轮修复把“补出映射”和“校验收满核”放在同一个函数里，入口却只在需要补映射时才调用它，带映射的方案因此绕过入口核对 | 入口对全部 CEVA 导出做导出函数里的同一项核对；导出函数里的核对保留为无条件，因为调优器带着自己补的映射直接调用它。设计 4.10 写明 CEVA 整核一对一要求策略用满 64 台 DPU，据此不需要另列待确认 | `scripts/export_pp_placement.py`（`main`）、`genesim_bridge/placement_export.py`（`ceva_dpu_to_cluster` 的说明与报错） | `tests/test_export_pp_placement_budget.py::test_partial_partition_plan_is_rejected_before_loading_weights`、`::test_full_core_partition_plan_is_exported_with_its_own_mapping` |
| I25 | 评审 round03 问题 4：`-k compiling_tests_sit_in_their_strategy_group` 只选中收集检查自己时，检查以 `Extra items in the right set` 失败 | 收集检查在当前会话的收集结果上统计分组，把“四组齐全”这一整文件性质绑在会话的选择上 | 改为 `request.node.parent.collect()` 重新收集整个文件；没有选“检测到选择表达式就跳过”，那种做法会让单独运行这条检查时空转 | `tests/test_qwen3_small.py`（`test_compiling_tests_sit_in_their_strategy_group`） | 该用例本身：`-k` 单选、按节点 id、`-m` 子集、并行四种跑法都通过 |
| I26 | 评审 round03 问题 2：实施文档的标题行与 R2-1 到 R2-5 的任务行都引用第七节，文档却只有一至六节；4.3 的独立导出记录是修复前的状态；I18 引用的 K10 不存在；K1、K8、Q9 的状态落后于事实 | 第 2 轮修复会话写完任务清单、改动表与 3.3 之后，因模型配额上限中断，验证正文与第七节没有写入；那一轮的修复与三条收尾都已执行完，证据留在仓库外的 `qwen3-r02-fix/` | 按 7.1 到 7.3 补写第七节，4.1、4.3、5.1、5.2、第六节按当前状态改写 | `docs/implement-qwen3-32b-20261208.md` | 无代码改动；章节号与交叉引用逐个检索核对 |
| I27 | 收尾时一条独立放置导出命令被拆成两条执行，第一条不带 `--out-dir`，把 llama2 的三个产物写进了共享目录 `genesim/models/` | 留证执行器把跨行写成的命令串交给 `bash -c`，换行被当成命令分隔；同一脚本里 Qwen3 的那一条有同样的写法 | 命令并成一行（原子替换脚本，赶在 Qwen3 那一步执行之前）；三个文件从第 2 轮修复前的备份 `backup-r02-before/genesim-models/` 用 `cp -p` 恢复，共享目录 14 个指纹与覆盖前相同；误写出的三个文件移到 `r03/incident-shared-overwrite/` 留档 | 无代码改动 | `r03/fingerprints-before-r03.txt`、`r03/fingerprints-after-restore.txt`、`r03/incident-llama2_export_standalone-missplit.log` |

## 四、测试验证结果  

### 4.1 测试执行总览  

- 执行命令：快速回归 `cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "not llama2_7b"`；llama2 7B 全量 `cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "llama2_7b" -n 4`；真模型 `cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -m qwen3_32b -n 0 --basetemp=/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b_r03`；genesim `cd /data2/jgfeng_data2/ywci/genesim && ./run.sh --test`；其余收尾命令逐条见 4.3  
- 执行用例总数：快速回归 2795 项，llama2 7B 全量 48 项，真模型 9 项，genesim 59 个测试文件  
- 通过用例数：快速回归 2786 项，llama2 7B 全量 48 项，真模型 9 项，genesim 59 个文件全部通过  
- 失败用例数：快速回归、llama2 7B 全量与真模型都是 0  
- 通过率：快速回归 2786 除以 2795，约 99.7%，跳过的 9 项都是需要 GPU 或 lit 的既有用例；llama2 7B 全量 48 除以 48；真模型 9 除以 9  

### 4.2 分任务测试结果  

| 任务ID | 测试用例名 | 测试用例数 | 通过数 | 失败数 | 测试说明 |
|--------|------------|------------|--------|--------|----------|
| T1 | `tests/test_qwen3_small.py` 的 `test_loader_picks_class_from_architectures`、`test_head_dim_of_reads_config` | 2 | 2 | 0 | 红灯是 `ImportError`，见 `qwen3-impl-logs/red-test_qwen3_small.py-20261209.txt` |
| T2 | `tests/test_kernels.py` 新增 5 项 | 5 | 5 | 0 | 红灯 4 失败 2 通过；分组用例旧内核偏差 1.4957，见 `red-test_kernels.py-20261209.txt` |
| T3 | `tests/test_strategy.py` 新增 5 项 | 5 | 5 | 0 | 红灯 3 失败；`test_llama_strategies_enumerates_four_points_for_qwen3_32b` 是表征用例，未改代码即通过 |
| T4 | `tests/test_opt_passes.py` 的 `test_tile_plan_honors_dma_align` | 1 | 1 | 0 | 红灯是 `TypeError` |
| T5 | `tests/test_paths.py` 的 `test_model_dir_of_resolves_by_name` | 1 | 1 | 0 | 红灯是 `AttributeError` |
| T6 | `tests/test_genesim_bridge.py` 新增 4 个函数，参数化后 6 项 | 6 | 6 | 0 | 另 2 项是 `test_refined_qwen3_ir_preserves_structure`，共享目录有 Qwen3 精化产物之前跳过（L0 时 4 通过 2 跳过），产物齐了以后在 11:07 的快速回归里转为通过 |
| T7 | `tests/test_run_full_pipeline_phase.py` 的 `TestModelSwitch` | 5 | 5 | 0 | 红灯 3 失败 2 错误，都是缺 `_ACTIVE_STEM` |
| T8 | `tests/test_export_pp_placement_budget.py` 新增 3 项 | 3 | 3 | 0 | 其中一项真的起了一次导出子进程 |
| T9 | 只收集核对 | 无 | 无 | 无 | 默认 `addopts` 下 `tests/test_qwen3_32b.py` 为 9 项全部不选中，`-m qwen3_32b` 收集 9 项 |
| T10 | `tests/test_qwen3_small.py` 全部 | 20 | 20 | 0 | 未修代码上 4 失败、1 通过、14 错误，见 `red-test_qwen3_small.py-20261209.txt`；通过的一项是表征用例 `test_all_local_shard_shapes_compile`。20 项里 1 项是第 2 轮评审修复加的收集检查 |
| T11 | `tests/test_qwen3_32b.py` 全部 | 9 | 9 | 0 | 改容差之前（07:31 的真模型运行）8 通过、1 失败，失败项是 `test_full_model_kv_region_matches_hf_cache`，原因与实测分布见 I14；用户拍板 Q8 之后这条用例改用 atol=0.24、rtol=2e-2，先单独跑它通过，再全量收尾 9 项通过；第 3 轮评审修复收尾在最终代码上又跑一次，9 项通过，其中内存台账用例的每 token KV 字节手推值断言是第一次在真实权重上执行，见 4.3 |
| T12 | 六个既有测试文件的新增用例已计入上面各行；`tests/test_genesim_simulation.py` 的两项仿真冒烟 | 2 | 2 | 0 | 红灯 1 失败 1 跳过；收尾时两项都通过（581 秒与 631 秒），见 4.3 |
| S1 | `test_model_ir` 新增 1 项、`test_compiler_placement` 新增 1 项 | 2 | 2 | 0 | 红灯分别是 `240 != 244` 与找不到 q_norm；反向对照打印“既没有 q_head_id 也不是整层视图算子” |
| S2 | `test_config_loader` 新增 2 项 | 2 | 2 | 0 | 红灯是 `TypeError: unexpected keyword argument 'ir_path'` |
| S3 | `test_export_fixed_pu_mapping` 新增 1 项 | 1 | 1 | 0 | 红灯是 `(82176.0, 2) != (95104, 2)` |
| S4 | 无单元测试（设计 N9） | 无 | 无 | 无 | `bash -n` 通过；脚本开头抽到仓库外 dry-run，llama2-7b 不带参数时 10 个变量与改动前相同，模型目录不符时退出码 1 且不写文件 |
| S5 | 同族配置加载用例（计入 S2） | 9 份 | 9 | 0 | 逐份用 `GeneSimConfig` 加载 |
| R2-1 | `test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan`、`test_standalone_export_under_ceva_carries_a_consumable_mapping`、`test_standalone_export_rejects_partial_cores_before_loading_weights`、`test_standalone_cli_export_under_ceva_writes_the_mapping` | 4 | 4 | 0 | 红灯 4 失败（`qwen3-r02-fix/red-p1.log`、`red-p1b.log`）；相关的 6 个测试文件 346 项通过（`p1-related.log`） |
| R2-2 | 四条直接编译用例的分组标记与 `test_compiling_tests_sit_in_their_strategy_group` | 5 | 5 | 0 | 红灯：去掉四条标记后收集检查失败（`red-p2.log`）；整文件 20 项通过，四组各落在一台 worker（`green-p2-full.log`） |
| R2-3 | `test_main_export_includes_per_slot_for_overlap_and_reuse` | 1 | 1 | 0 | 红灯是仓库外探针：站点配置缺模型目录时旧打桩报“未配置站点路径”（`red-p3.log`）；改后探针与该用例 2 项通过（`green-p3.log`） |
| R2-4 | `test_full_model_memory_footprint_matches_hand_values`、`test_compile_reports_config_widths` | 2 | 2 | 0 | 只加断言，没有红灯；小配置那一条 1 项通过（81 秒），真模型那一条见 T11 |
| R2-5 | `test_weight_aggregation_validates_weights_outside_layer_zero`、`test_weight_aggregation_counts_embedding_head_and_norm` | 2 | 2 | 0 | 红灯：`./run.sh --test export_fixed_pu_mapping` 31 项里 5 失败 1 错误（`red-p5.log`）；改后 31 项通过（`green-p5.log`） |
| R3-1 | `test_cross_repo_tests_leave_this_repo_importable`、`test_paths_inserted_ahead_of_the_repo_do_not_outlive_a_test` | 2 | 2 | 0 | 红灯：后者在临时工程里 `sys.path[0]` 仍是泄漏的路径，前者导入到的 `backend` 是 GeneSim 的（`r03/p1-red-new-tests.log`）；改后 4 项通过，整文件 `-n 0` 70 项通过 |
| R3-3 | `test_partial_partition_plan_is_rejected_before_loading_weights`、`test_full_core_partition_plan_is_exported_with_its_own_mapping` | 2 | 2 | 0 | 红灯：前者装载了权重之后才在导出函数里抛 `ValueError`（`r03/p3-red.log`）；后者是合法方案的反向对照，改前改后都通过 |
| R3-4 | `test_compiling_tests_sit_in_their_strategy_group` | 1 | 1 | 0 | 红灯：`-k` 单选时 1 失败（`r03/p4-red-k-only.log`）；改后 `-k` 单选、按节点 id、`-m` 子集、并行都通过，去掉一条分组标记后 `-k` 单选仍失败（`r03/p4-reverse-k-only.log`） |

　　合并点回归。L0：编译器快速回归 `python -m pytest tests/ -q -k "not llama2_7b" -rfE` 得 2775 通过、0 失败、11 跳过，退出码 0，196 秒（2026-12-09 06:34 至 06:38，日志 `qwen3-impl-logs/l0-quick-after-wave1.log`）；比基线多 43 项通过，跳过多 2 项，正是 `test_refined_qwen3_ir_preserves_structure` 的两项在 Qwen3 精化产物进共享目录之前跳过，与设计 7.2 的预期一致。genesim `./run.sh --test` 全部通过，退出码 0，53 秒（日志 `l0-genesim-test-after-S.log`）。S1 合入后重新生成的 `models/llama2_7b.ir` 指纹前 16 位仍是 1122cba75d37c13c。评审修复之前的最后一次是 13:37 那次（`closing3-quick-regression.log`），2777 通过、0 失败、9 跳过，比 L0 多 2 项通过、少 2 项跳过，差的正是 Qwen3 的精化产物进了共享目录；比基线多 45 项通过，等于新增的小配置用例 19 项加六个既有文件里的 26 项。评审修复之后又跑两次：第 2 轮修复收尾 2782 通过、0 失败、9 跳过（213 秒，2026-12-09 17:36:09 至 17:39:42，`r02-quick-regression.log`）；第 3 轮修复收尾 2786 通过、0 失败、9 跳过（206.83 秒，2026-12-10 00:09:52 至 00:13:19，`r03/closing-quick-regression.log`，报告副本 `test-results/pytest-quick-not-llama2_7b-20261210_r03.md`）。第 3 轮比基线多 54 项通过，等于小配置用例 20 项、六个既有文件里的 26 项、第 2 轮评审修复新增的 4 项与第 3 轮新增的 4 项。

　　L1：小配置仿真冒烟 `python -m pytest tests/test_genesim_simulation.py -q -m slow -k "head_dim_128" -n 0` 通过，1 项，674 秒（日志 `l1-sim-smoke-head-dim-128-run1.log`）；放置导出 112 个 GEMM 与 6418 个带 pim mlir 的算子级节点，精化桥接 6530 个算子、走模板 2 个，仿真把 144 个张量并行算子展开成 608 个分片算子、准备 7858 条 trace，完成 1 个请求，容量装得下，与设计 E8 一致。仓库外探针 `probes-main/probe_attn_tp.py` 用 2 层、8 个查询头配 8 个 KV 头的多头小 Llama 在 T2 合入前后各跑一次，五种切分（tp1_pp1、tp2_pp1、tp4_pp1、tp2_pp2、tp4_pp2）的 prefill logits 最大偏差都是 0.0010 到 0.0012，退回计数为空，证明一个 KV 头对应一个查询头时行为与改动前一致。

### 4.3 回归测试结果  

- 执行命令与结果：收尾命令逐条列在下表，顺序同设计 7.2；退出码、起止时间与耗时取自各日志首尾的 `=== START` 与 `=== END` 行。日志与指纹文件都在仓库外的 `/data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/`，表中只写文件名；第 3 轮修复收尾的文件带 `r03/` 前缀，第 2 轮修复的在 `/data2/jgfeng_data2/ywci/tmp/qwen3-r02-fix/`。  

| 收尾命令 | 退出码与耗时 | 结果 | 证据 |
|----------|--------------|------|------|
| `python -m pytest tests/ -q -k "llama2_7b"`（执行时另带 `-n 4`） | 退出码 0；3089.92 秒（2026-12-10 01:02:40 至 01:54:10） | 48 通过、0 失败。此前两次：第一轮带 `-n 4` 启动，47 通过、1 失败（3468 秒，2026-12-09 08:04:44 至 09:02:32），失败项与排查见 I17；第 2 轮修复收尾重跑，48 通过、0 失败（3238 秒，2026-12-09 17:40:19 至 18:34:17）。第一轮的失败没有再出现 | `r03/closing-llama2_tests.log`、`flagos-pim-compiler/test-results/pytest-llama2_7b-20261210_r03.md`；前两次的 `closing-llama2_tests.log`、`r02-llama2_tests.log`，报告 `backup-r02-before/compiler-test-results/pytest-llama2_7b-20261209-round1-47pass-1fail.md` 与 `test-results/pytest-llama2_7b-20261209.md` |
| `python -m pytest tests/ -q -m qwen3_32b -n 0`（执行时另带 `-rA --tb=short --basetemp=/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b_r03`，只影响报告与临时目录） | 退出码 0；1936.06 秒（2026-12-10 00:30:18 至 01:02:39） | 9 通过、0 失败。第 2 轮评审修复给 `test_full_model_memory_footprint_matches_hand_values` 补的每 token KV 字节手推值断言（每层 512、每段 4096 字节）这次是第一次在真实权重上执行，通过。此前两次：改容差之前 07:31 那次 8 通过、1 失败（1937 秒，I14）；改容差之后 13:00 那次 9 通过（2170 秒）。容差见 I14 与 Q8 | `r03/closing-qwen3_32b_tests.log`、`flagos-pim-compiler/test-results/pytest-qwen3_32b-20261210_r03.md`；上一次的 `closing-qwen3_32b_tests.log`、`test-results/pytest-qwen3_32b-20261209.md` |
| `python scripts/run_full_pipeline.py --num-stages 4`（llama2，含仿真） | 本轮未重跑；最近一次退出码 0，4435 秒（2026-12-09 06:50:54 至 08:04:49） | 全流程验证通过；精化出 6852 个算子，编号与图骨架一致；trace 来源是 `{'pimir': 18338}`；仿真 total_time_s 为 1626.964，4.969 tokens/s。这条命令的仿真与精化代码此后没有改动；导出这一步（带方案，64 台 DPU）由本轮的 `--skip-simulation` 在最终代码上重跑通过 | `closing-llama2_pipeline.log`；本轮的 `r03/closing-llama2_skip_sim.log` |
| `python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b`（含仿真） | 本轮未重跑；最近一次退出码 0，14815 秒（2026-12-09 06:50:54 至 10:57:49），其中仿真一步从 06:59:03 到 10:56:26 | 全流程验证通过。图骨架 26116 个算子；放置导出 448 个 GEMM、带 pim mlir 的算子级节点 25666 个；容量表每台合计最大 6510.340 MiB，预算 7629.39 MiB；本机没有 GPU，精化走 oplevel，26116 个算子的编号与图骨架一致；仿真 completed_requests 等于 10，即 trace 的请求数，fits 为 True，最大常驻 2,564,239,360 字节，total_time_s 为 5858.053，1.380 tokens/s；`run_manifest.json` 记录的四项输入摘要与实际产物一致。适用性同上一行 | `closing-qwen3_pipeline.log`、`flagos-pim-compiler/test-results/full-pipeline-qwen3-32b/`（`bcd_export.log`、`a2_refine_pimir.log`、`e_sim_ceva.log`、`work/results/run_manifest.json`）；本轮的 `r03/closing-qwen3_skip_sim.log` |
| `python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b --skip-simulation`（本轮执行时另带 `--log-dir` 指到仓库外目录） | 退出码 0；347 秒（00:17:48 至 00:23:35） | 设计 7.2 的接线检查，第 3 轮评审修复收尾第一次单独执行，结果符合预期：工作目录的 `work/models/` 下有 `qwen3_32b.ir`、`qwen3_32b_tp8_pp8_placement.json`、`qwen3_32b_pimir.ir`；`bcd_export.log` 里放置 448 个 GEMM 与 25666 个算子级节点，容量表每台合计最大 2602.804 MiB，不超过 8,000,000,000；主日志显示精化 IR 的 26116 个算子编号与图骨架一致。产物没有落在设计写的 `test-results/full-pipeline-qwen3-32b/`，原因见 5.2 | `r03/closing-qwen3_skip_sim.log`、`r03/closing-work/full-pipeline-qwen3-32b-skip-sim/` |
| `python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation`（llama2，设计没有列这条；本轮执行时另带 `--log-dir`） | 退出码 0；83 秒（00:17:48 至 00:19:11） | llama2 的同一段接线在最终代码上保持可用：图骨架、方案、放置导出、精化四步通过，产物与 Qwen3 的那次各在自己的工作目录 | `r03/closing-llama2_skip_sim.log` |
| `./run.sh --parse-model --model_name /data2/pengcheng-models/models/Qwen3-32B --output models/qwen3_32b.ir` | 退出码 0；8 秒（2026-12-09 07:07:39 至 07:07:47） | 图骨架 `models/qwen3_32b.ir` 已生成，此后指纹没有变过；本轮的 `--skip-simulation` 与探路仿真在自己的工作目录里重新生成图骨架，不写共享目录 | `closing-qwen3_parse_model.log`、`r03/fingerprints-before-r03.txt` |
| `python scripts/export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles`（Qwen3 的独立放置导出，不带方案；本轮执行时另带 `--ir <genesim>/models/qwen3_32b.ir --out-dir <仓库外目录>`） | 退出码 0；165 秒（00:23:35 至 00:26:20） | 第 2 轮评审修复之后这条命令的产物带 `dpu_to_cluster`：64 项一对一，与方案路径产物的映射相同；精化前的放置契约校验通过，严格运行清单的校验（在 genesim 自己的 .venv 里调 `run_manifest` 的校验函数）也通过；448 个 GEMM、25666 个算子级条目与方案路径的产物逐项相同；容量表每台合计最大 2602.804 MiB。12-09 07:07 那次（退出码 0，172 秒）是修复前执行的，产物没有映射（I13），共享目录里随后的放置是 07:15 按方案路径导出的，本轮没有覆盖它 | `r03/closing-qwen3_export_standalone.log`、`r03/standalone-export-validation.log`、`r03/standalone-export-strict-check.log`；修复前的 `closing-qwen3_export_placement.log`、方案路径的 `closing-qwen3_export_placement_plan.log` |
| `python scripts/export_pp_placement.py --num-stages 4 --measure-kernel-tiles`（llama2 的独立放置导出，不带方案，设计没有列这条；本轮执行时另带 `--ir <genesim>/models/llama2_7b.ir --out-dir <仓库外目录>`） | 退出码 0；56 秒（00:27:10 至 00:28:06） | 产物同样带 64 项一对一的 `dpu_to_cluster`，224 个 GEMM、6626 个算子级条目与共享目录里方案路径的产物逐项相同，容量表每台合计最大 460.638 MiB。相对第 2 轮评审修复之前，不带方案的导出多出核映射字段，见 5.2 | `r03/closing-llama2_export_standalone.log`、`r03/standalone-export-validation.log`、`r03/standalone-export-strict-check.log` |
| `./run_all.sh --model qwen3-32b` | 本轮未重跑；最近一次退出码 0，13153 秒（2026-12-09 07:20:30 至 10:59:43），其中仿真 13147 秒 | 两档成本精化复用已有产物；仿真 completed_requests 等于 10，processed_tokens 为 8084，fits 为 True，峰值常驻占用 32.05%，total_time_s 为 5610.822，1.441 tokens/s；结果在 `genesim/results/qwen3_32b/`，trace 在 `pim_traces/qwen3_32b/`；`run_manifest.json` 的四项输入摘要与实际产物一致。这条命令只读共享目录里的放置并做精化与仿真，本轮 genesim 没有改动，共享目录的输入也没有变化 | `closing-qwen3_run_all.log`、`fingerprints-before-round2.txt`、`fingerprints-after-qwen3-run_all.txt`、`r03/fingerprints-after-r03.txt` |
| `python -m pytest tests/test_genesim_simulation.py -q -m slow -k "qwen3" -n 0`（及报告留证） | 本轮未重跑；最近一次退出码 0，1214 秒（2026-12-09 11:13:46 至 11:34:00） | 2 项通过、7 项不选中。`test_qwen3_simulation_produces_a_summary`（581 秒）读共享目录里的 Qwen3 放置、trace 与 pimir 精化 IR，只跑 1 个请求，completed_requests 等于 1，仿真不改写共享的 `results/` 与 `pim_traces/`；`test_qwen3_head_dim_128_small_config_simulates_in_genesim`（631 秒）现场走完图骨架、方案、放置导出、精化与仿真，completed_requests 等于 1。两项读写的共享产物此后指纹不变 | `closing-qwen3_sim_smoke.log`、`flagos-pim-compiler/test-results/pytest-qwen3-sim-20261209.md`、`fingerprints-after-sim-smoke.txt` |
| `./run_all.sh`（llama2） | 本轮未重跑；最近一次退出码 0，4363 秒（2026-12-09 07:21:51 至 08:34:34），其中仿真 4336 秒 | Completed requests 等于 10，4.886 tokens/s，fits 为 True；`summary.json` 的 total_time_s 为 1654.58，最大常驻 530,792,448 字节。不重跑的理由同 Qwen3 那一行 | `closing-llama2_run_all.log`、`fingerprints-before-round2.txt`、`r03/fingerprints-after-r03.txt` |
| `./run.sh --test`（genesim） | 本轮未重跑；最近一次退出码 0，88 秒（2026-12-09 17:36:10 至 17:37:38） | 仿真器与预测器的测试文件全部通过，DRAMsim3 与 UPMEM checker 的测试通过。那次运行晚于 genesim 改动文件的最后修改时间（17:10），本轮 genesim 没有改动；第 3 轮评审另单独跑过 `tests/sim/test_export_fixed_pu_mapping.py`，31 项通过 | `r02-genesim-test.log`；更早的 `closing-genesim-test-round2.log`（10:39 那次） |
| `python -m pytest tests/ -q -k "not llama2_7b"`（快速回归） | 退出码 0；206.83 秒（2026-12-10 00:09:52 至 00:13:19） | 2786 通过、0 失败、9 跳过：比基线 2732 多 54 项通过，跳过数仍是 9。真模型用例不在选中集合里。第 2 轮修复收尾那次是 2782 通过、0 失败、9 跳过（213 秒，2026-12-09 17:36:09 至 17:39:42） | `r03/closing-quick-regression.log`、`flagos-pim-compiler/test-results/pytest-quick-not-llama2_7b-20261210_r03.md`；`r02-quick-regression.log` |
| `python scripts/run_full_pipeline.py --num-stages 8 --model qwen3-32b --max-requests 1`（1 请求探路仿真；本轮执行时另带 `--log-dir` 指到仓库外目录） | 退出码 0；779 秒（2026-12-10 00:26:20 至 00:39:19），其中仿真从 00:32:18 到 00:39:13 | 完成 1 个请求（输入 726 个 token、输出 69 个 token，共 795 个），fits 为 True，total_time_s 为 584.952，1.359 tokens/s，CEVA 核使用 64 个里的 64 个，峰值常驻占用 31.68%。它是被缩减的运行，只作这条命令的执行记录，不记作全量通过；设计 7.2 写的“耗时未实测”至此有了实测 | `r03/closing-qwen3_probe_1req.log`、`r03/closing-work/full-pipeline-qwen3-32b-probe-1req/` |

　　六条“本轮未重跑”的理由相同：它们经过的精化与仿真代码在本轮没有改动，读写的共享产物指纹也没有变化；编译器仓本轮的改动是测试夹具与测试、导出入口的核对条件，以及 `ceva_dpu_to_cluster` 的说明与报错文字，其中导出这一步由同一轮的两条 `--skip-simulation` 在最终代码上重跑通过。真模型冒烟两项读写的共享产物在 11:34 之后没有变化。

　　设计 7.2 的五项补充核对：第一轮完成并留档，第 2 轮修复收尾复核了第一到第四项，第 3 轮修复收尾复核了第一到第三项，结果都相同。补充核对一，快速回归的选中集合里没有 Qwen3-32B 真模型用例：默认选中 2795 项，`-m qwen3_32b` 选中 9 项，交集 0 行（`r03/check1-3-r03.txt`）。补充核对二，只读模型目录的文件清单摘要是 84 个文件、以 fd5b6c6b94a81a66 开头。补充核对三，三仓没有新提交，HEAD 仍是 ce24616、20f4334、a53187033。补充核对四，模型目录与模型名不符时 `run_all.sh` 以退出码 1 拒绝运行，前后 `llama2_7b.ir` 的指纹都是 1122cba75d37c13c（最近一次是第 2 轮修复收尾，`qwen3-r02-fix/check4-r02.txt`；更早的 `check4-model-dir-mismatch-20261209.txt`）。补充核对五，反向对照的变红记录：注入错误的 head_dim 后编译报“未对齐 head_dim=24”与“未对齐 head_dim=80”，去掉 q_norm 后偏差超过 0.2，调度器报“既没有 q_head_id 也不是整层视图算子”（`reverse-control-small-20261209.txt`、`reverse-control-genesim-20261209.txt`，真权重单层那一条的记录是真模型报告里的 15.5273）；对应的源码此后没有改动。

　　共享目录与留证目录的保护。本轮收尾前后各取一次 20 个产物的指纹（genesim 共享目录 14 个、两条全流程的留证目录 6 个），两次相同（`r03/fingerprints-before-r03.txt`、`r03/fingerprints-after-r03.txt`）；其中 genesim 共享目录的 14 个自 2026-12-09 07:22 起没有变化，Qwen3 与 llama2 两条全流程的留证目录没有被改写。收尾中有一次误写：留证执行器把 llama2 独立放置导出的命令按两行写成，`bash -c` 把换行当成命令分隔，第一条不带 `--out-dir`，按缺省位置把 `llama2_7b_tp16_pp4` 的 placement.json、placed.ir、plan.json 写进了共享目录的 `models/`（00:19 至 00:20）。三个文件在 00:24 从第 2 轮修复前的备份用 `cp -p` 恢复，共享目录 14 个指纹与覆盖前相同（`r03/fingerprints-after-restore.txt`），修改时间也一并恢复；误写出的三个文件移到 `r03/incident-shared-overwrite/` 留档，经过记在 I27。同一执行器里 Qwen3 的那一条有同样的写法，在它执行之前改成了单行，没有覆盖 Qwen3 的产物。

## 五、问题与偏差说明  

### 5.1 已知问题  

| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | `tests/test_batch_sweep_report.py:1619` 按名给 `llama2_7b_model_dir` 打桩，而 `scripts/run_full_pipeline.py` 的 `main` 已改调 `model_dir_of`，这个打桩对主流程不再生效；该文件不在设计改动清单里 | 只影响那条既有用例的隔离性，不影响断言 | 已关闭 | 第 2 轮评审修复（I21）把打桩对象换成 `model_dir_of`，并删掉 `run_full_pipeline.py` 里保留的导入；第 3 轮复核两个入口脚本里测试按名打桩的 28 个名字，没有打桩对主流程不生效的（`r03/r2-3-recheck.log`） |
| K2 | `run_full_pipeline.py --backend ceva` 分支不读 `--model`，选了 qwen3-32b 仍走 llama2 的 CEVA 链路 | CEVA 链路，属需求 U1 的待拍板范围 | 未关闭 | U1 拍板纳入时一并处理 |
| K3 | 9 份同族配置按设计 4.9 的命令块严格生成：两份 globalcost 配置里留下一行多余的 `#`，注释“注意 results/ 是固定路径”对 Qwen3 已不适用 | 只影响配置文件的可读性 | 未关闭 | 生成命令由设计定案，本期不另行修改 |
| K4 | `test_refined_qwen3_ir_preserves_structure` 的判法是照既有用例重写的紧凑版，与 `test_refined_ir_preserves_structure` 约有 15 行重复 | 测试代码 | 未关闭 | 设计 7.3 要求既有测试文件只增加用例，抽公共函数要改既有用例，留待后续 |
| K5 | `runtime/kernels.py` 的 `sdpa_kernel` 里，图上掩码分支用 `row` 存掩码的二维视图，与写缓存阶段的行号变量同名 | 既有代码，先后使用、互不影响 | 未关闭 | 与本次改动无关，只记录 |
| K6 | 设计 N10 与 7.1 称 KV 区容差“是本设计新定的，llama2 没有先例”，与代码现状不符（I15） | 对末层 KV 区失败原因的定性：这个容差是 llama2 的现行标准，不是可以随设计调整的临时值 | 未关闭 | 设计表述的更正列入 Q10 |
| K7 | Qwen3 两条仿真的资源利用率读数很低：物理资源利用率 2.97%，物理资源内部空闲比 96.33%，流水段容量空置比 98.2% | 只影响对性能数字的解读，属设计表 2 的 E7 诊断项，不作阻塞判据 | 未关闭 | 性能数字是模型预测值，如实记录在 4.3，供后续做性能分析时参考 |
| K8 | `test_compiled_linear_end_to_end_matches_hf_generate[tp8_pp1]` 在 12-09 的 llama2 全量里失败，单独重跑通过，没能复现（I17） | llama2 兼容性的凭据不完整：全量回归没有一次干净的结果 | 已关闭 | 第 2 轮修复收尾（2026-12-09 17:40 至 18:34）与第 3 轮修复收尾（2026-12-10 01:02:40 至 01:54:10）各有一次完整的全量结果，都是 48 通过、0 失败（`r02-llama2_tests.log`、`r03/closing-llama2_tests.log`）；那次近打平位的翻转没有再出现 |
| K9 | `comm/lowering.py` 的 `all_reduce` 用张量自身的 dtype 建累加器，fp16 张量的各 DPU 部分和就在 fp16 上逐个相加；tp8 下每个行切投影的输出要经过 7 次 fp16 舍入。这是读代码得到的观察，没有测量它对 Q8 那部分“比 PyTorch 自身略大”的偏离有多少贡献 | 既有代码，llama2 以来一直如此；Qwen3-32B 层数更多、残差流的数值更大 | 未关闭 | 如果 U5 选择从精度一侧处理，可以先做一个对照实验：把累加器改成 fp32、写回时再落回原 dtype，看末层 KV 区的偏差下降多少。不在本次设计范围内，本次不改 |
| K10 | 调优器 `tune/steps.py` 的 `_fixed_partition_plan` 与 `genesim_bridge/placement_export.py` 的 `ceva_dpu_to_cluster` 是同一条核映射规则（第 k 台 DPU 落在第 k 个核）的两份实现 | 调优器，不在本期改动范围 | 未关闭 | 后续需求里让调优器改调 `ceva_dpu_to_cluster`，删掉自己那一份 |
| K11 | 四处既有的测试写法把 GeneSim 的 src 插到 sys.path 最前面且不恢复：`tests/test_placement_export.py` 的 `test_fused_gate_kernel_carries_the_activation`、`tests/test_run_full_pipeline_phase.py` 的 `TestReplayPackageFrozenConf._comm_link_class`、`tests/test_hardware_profile.py` 的 `test_ceva_profile_and_genesim_conf_stay_synchronized`、`tests/test_ir_cost_eval.py` 的 `test_refined_ir_loads_back_in_genesim`。第一处会连带让同进程里后面首次导入 `backend.dpu_sdk` 的用例失败（`r03/p1-probe-e3-preexisting.log`）；后三处今天没有触发，因为生产代码的 `_ensure_genesim_path` 先把这条路径追加到了末尾，或者同进程里后面没有这样的用例 | 既有用例；按 1.2 的硬约束本轮没有改它们 | 已规避 | 第 3 轮评审修复加的夹具（I23）在每条用例结束后统一兜住，四个文件串行各跑一遍，没有一条用例再把路径留在本仓根目录之前（`r03/p1-matrix-after-*.log`）；要不要把这些用例改成不依赖 sys.path 顺序的写法，留待后续需求定 |

### 5.2 偏差说明  

| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design 4.9（S4 场景解析） | `run_all.sh` 生成场景配置时给 Qwen3 传 `ir_path` 与两个输出目录 | llama2-7b 仍在精化之前解析场景配置；非默认模型改在精化之后带精化 IR 与两个输出目录再解析 | 场景配置原来在精化之前生成，而 Qwen3 首次运行时精化 IR 要到精化这一步才存在，照原时机解析会因文件不存在直接失败；T2 偏差，可逆 | 否（无人值守，记入待确认事项 Q1） |
| design 表 6（qwen3-32b 不带 `--num-stages` 被拒绝） | 被拒绝并提示合法取值 8、16、32、64 | 拒绝发生在放置导出这一步：导出子进程带合法策略列表非零退出，列表随日志尾部回到入口，入口退出码 1；入口自身不加校验 | 设计 4.6 明写 `run_full_pipeline.py` 不另加校验、5.3 只把打印合法取值归给导出脚本，按这两处执行；T1 偏差 | 否（记入待确认事项 Q2） |
| design 7.1（两条通信用例） | “tp2_pp2 编译，取通信计划表” | 与 llama2 的对应用例一样，在导出并做切分传播的图上取计划表，不经过 `optimize_graph` | 实测经过图层分块的 prefill 图在张量并行宽 2 时有 36 条 all_reduce 边，“条目数等于 2 乘层数”只对未分块的导出图成立；T1 偏差 | 否（记入待确认事项 Q3） |
| design 4.4（RMSNORM 配方） | `build_recipes` 里 `RMSNORM` 的配方接收宽度 | 没有扩展通用的 `bpath`，另写一个只给归一化用的 `rmsnorm` 工厂 | 只有归一化一种配方需要宽度，不动其余 B 路配方；T1 偏差 | 否 |
| design 7.1（用例清单） | 每个文件列出的用例 | 另加单元级用例钉住各单元的行为保持与契约：`tests/test_kernels.py` 4 项、`tests/test_strategy.py` 4 项、`tests/test_genesim_bridge.py` 2 项、`tests/test_run_full_pipeline_phase.py` 2 项、`tests/test_export_pp_placement_budget.py` 1 项 | 各代码单元要有自己的红灯；T1 偏差（测试组织） | 否 |
| design 4.6（`_per_stage_weight_bytes`） | 三笔漏数的权重按归属加到首段和末段 | 另拆出 `_q_proj_elem_bytes` 取元素宽度；词嵌入与末层归一化的常驻量和层权重走同一个数值校验 | 取元素宽度单独成函数便于核对；`max` 会吞掉 NaN；T1 偏差 | 否 |
| design 4.9（`run_all.sh` 参数解析） | 脚本开头解析 `--model`，与 `--force` 可以同时给 | 名单外的模型名、缺模型名、未知参数都以退出码 2 退出 | `--model` 拼错时不能静默跑 llama2；T1 偏差 | 否 |
| design 7.1（`test_illegal_strategy_is_rejected_before_loading_weights`） | 模型目录指到小配置的临时目录 | 用设计 4.10 的小配置（16 个查询头、4 个 KV 头），它在 8 台 DPU 上只有 tp4_pp2 合法 | 真实结构参数在 8 台 DPU 上四种切分都合法，达不到“合法取值只有 tp4_pp2”；与设计一致，列出以备核对 | 否 |
| 验证命令（真模型用例的临时目录） | `python -m pytest tests/ -q -m qwen3_32b -n 0` | 另加 `--basetemp` 指到 `/data2` 下的仓库外目录（第 3 轮收尾是 `/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b_r03`），另带 `-rA --tb=short`，只影响报告 | 截断模型落盘约 7GB，根分区当时只剩 27G；T1 偏差 | 否 |
| design 3.2、7.2（独立放置导出的产物，llama2） | 不带方案的导出只写切分结果，不带核映射（设计成文时的行为，设计没有为它单列条目） | 第 2 轮评审修复之后，不带方案的导出在 CEVA 画像下补出核映射：llama2 的 tp16_pp4 与 Qwen3-32B 的 tp8_pp8 产物都带 64 项一对一映射，算子条目与方案路径的产物逐项相同，另落一份合成方案（`source` 为 `tune_strategy`）。共享目录里 llama2 的放置是方案路径的产物，本来就带映射，指纹没有变化 | 评审 round02 问题 1 的修复（I18）让独立导出的产物满足 CEVA 精化的前提；对不带方案的老产物是新增字段 | 否（并入 Q4 一起确认） |
| design 7.2（`--skip-simulation` 接线检查与 1 请求探路仿真的落点） | 两条命令用缺省工作目录 `test-results/full-pipeline-qwen3-32b/`，探路仿真在收尾之前执行 | 两条命令都带 `--log-dir` 指到仓库外 `/data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/closing-work/` 下各自的目录，并在全量运行之后执行 | 缺省目录里是 12-09 全流程运行的留证（仿真日志与运行清单），照缺省目录执行会把它覆盖；T1 偏差（执行位置与时机） | 否（记入待确认事项 Q11） |
| design 7.2（两条独立放置导出命令的输出位置） | 产物写到共享目录 `<genesim>/models/` | 两条命令都加 `--out-dir` 写到仓库外目录，图骨架用 `--ir` 读共享目录的那一份 | 共享目录里的放置是方案路径的产物，是两条 `run_all.sh` 留证的输入；T1 偏差（执行位置） | 否（并入 Q11） |
| design 7.2（Qwen3 的独立放置导出） | `python scripts/export_pp_placement.py --num-stages 8 --model qwen3-32b --measure-kernel-tiles` | 12-09 留档的全量运行没有用这条命令的产物：当时它产出的放置文件没有 `dpu_to_cluster`，`run_all.sh --model qwen3-32b` 用不了，改按方案路径导出（`export_fixed_pu_mapping.py` 生成方案，再 `export_pp_placement.py --partition-plan … --measure-kernel-tiles --model qwen3-32b`），共享目录里的放置因此是方案路径的那一份。第 2 轮评审修复之后，这条命令的产物带核映射、能被精化与严格运行清单消费；第 3 轮修复收尾用真实权重在仓库外目录执行并核对通过（4.3）。两条全流程与一键入口没有用它的产物重跑 | 设计 7.2 的命令与 4.9 里缺放置时的提示在当时不一致，前者产出的放置不满足 CEVA 精化的前提；实现问题 I13、I18；T1 偏差（留档的全量走方案路径） | 否（记入待确认事项 Q4） |
| design 7.2（收尾顺序） | `./run_all.sh --model qwen3-32b` 之后才跑 llama2 的 `./run_all.sh`，保证共享目录里留下的是 llama2 的产物 | 两条 `run_all.sh` 的仿真阶段并行执行：Qwen3 的输出指到 `results/qwen3_32b` 与 `pim_traces/qwen3_32b`，不写 llama2 的产物；llama2 产物在 Qwen3 仿真期间与结束之后各取一次指纹核对；Qwen3 的 `run_all.sh` 在 10:59 结束之后，9 个指纹与它开跑时（`fingerprints-before-B3.txt`）、第二轮开始时（`fingerprints-before-round2.txt`）都相同（`fingerprints-after-qwen3-run_all.txt`） | 两条仿真各约四小时与一小时，串行会超出单次调用的时长上限；隔离性由小配置冒烟实测（仿真不改写共享目录）与前后指纹核对保证；T1 偏差（执行顺序） | 否（记入待确认事项 Q5） |
| design 4.9（场景配置的覆盖条件） | `:132`、`:134` 比较的默认路径换成所选模型自己的那一份 | 另加“非默认模型一律覆盖放置与轨迹” | 照设计字面实现时 Qwen3 的生效配置仍指向 llama2 的放置与轨迹，仿真启动即失败；实现问题 I12 | 否（并入 Q1 一起确认） |
| design 7.2（收尾之前的探路仿真） | 收尾之前先跑一次只跑 1 个请求的真模型探路仿真 `--max-requests 1` | 第 1、2 轮没有单独执行；第 3 轮修复收尾时执行了一次，退出码 0，779 秒，完成 1 个请求、795 个 token，fits 为 True，total_time_s 为 584.952（4.3）。它晚于全量运行，只作为这条命令的执行记录，没有起到探路作用 | 第一轮在 L1 的小配置仿真冒烟通过之后直接启动了两条全量，两条全量都走过了探路要暴露的接线步骤并退出码 0；T1 偏差（执行时机） | 否（并入 Q11） |
| design 7.2（llama2 全量回归的启动方式与记录口径） | 命令不带并行度参数，跑完后留一份报告 | 三次运行都带 `-n 4`，原因是机器内存紧张：第一轮 47 通过、1 失败，用户当时指示不再重跑；第 2 轮修复收尾与第 3 轮修复收尾各重跑一次，都是 48 通过、0 失败，报告各留一份 | 命令字面与实际差一个并行度参数；T1 偏差（启动方式），验收凭据已是干净的 0 失败 | 否（并入 Q9） |
| design 7.1 与 N10（Qwen3 真模型 KV 区用例的容差） | 与 HF 缓存 `allclose(rtol=2e-2, atol=3e-2)`，实测超出时转 U5，不放宽阈值 | 64 层上实测不成立后按需求 R8 转入 Q8，没有自行放宽；用户拍板方案 C（2026-12-09）之后，`test_full_model_kv_region_matches_hf_cache` 的 K、V 两处改用 Qwen3-32B 专用容差 `allclose(rtol=2e-2, atol=0.24)`，函数注释写明口径与依据。llama2 的用例仍用 atol=3e-2，logits 与贪心解码的判据不变 | 验收标准变更属于 T3，由用户批准；依据是 64 层 fp16 累积舍入的实测分布，末层 V 区最大绝对偏差为编排器对 HF 0.2544、PyTorch fp16 对 fp32 0.2342、HF eager 对 sdpa 0.3828；T1（只改一条用例的两处 atol 与注释） | 是（用户 2026-12-09） |

## 六、后续与待确认事项  

| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 偏差说明第 1 条：非默认模型的场景配置改为精化之后解析，是否认可 | 未关闭 |  |
| Q2 | 偏差说明第 2 条：qwen3-32b 不带 `--num-stages` 时在放置导出这一步才被拒绝，是否需要在入口处立即拒绝 | 未关闭 |  |
| Q3 | 偏差说明第 3 条：两条通信用例取计划表时不经过图层分块，是否认可 | 未关闭 |  |
| Q4 | 偏差说明里的独立放置导出：设计 7.2 的命令产出的放置文件不能被 `run_all.sh` 使用，实际改走方案路径，是否认可 | 未关闭 | 第 3 轮：设计 7.2 的独立导出命令已在最终代码上用真实权重执行并核对通过（4.3）；留档的两条全量运行用的仍是方案路径的产物。是否认可留档的全量走方案路径，等用户裁决 |
| Q5 | 偏差说明里的收尾顺序：两条 `run_all.sh` 的仿真阶段并行执行，是否认可 | 未关闭 |  |
| Q6 | `run_all.sh` 的模型切换与场景配置覆盖仍没有自动化用例（设计 N9 只为模型目录核对留了手工核对）；本次 I12 的回归靠抽出函数的 dry-run，是否要补一条读脚本、执行 `scenario_conf` 的用例 | 未关闭 | 第三轮（2026-12-09）核对工作区时发现这条用例已经在：`genesim/tests/sim/test_config_loader.py` 的 `test_run_all_scenario_conf_overrides_llama2_inputs_for_other_models`，文件修改时间是 12-09 08:26，晚于 I12 的修复（07:20）。它把 `scenario_conf` 里的 Python 段抽出来执行，钉住默认模型沿用基础配置、别的模型一律覆盖放置与轨迹；10:39 的 `./run.sh --test` 里随该文件通过。设计 N9 没有要求它，本文档的 3.2、4.2 与 I12 也仍按“2 个用例、无单元测试”记；是否保留这条用例、保留后怎样同步那三处，待确认。因它多出 59 行，genesim 已跟踪文件的实际增量是 +612 / -38 |
| Q7 | 需求文档第八节 U1 到 U8 与设计文档第九节 N1 到 N15 的待确认事项原样保留，本期未做裁决 | 未关闭 |  |
| Q8 | 真模型末层 KV 区超出容差，阈值怎么定。对应需求第八节 U5，由需求 R8 与设计 N10 的转办条款触发 | 已关闭 | 用户拍板方案 C（2026-12-09）：为 Qwen3-32B 另定 KV 区容差，atol=0.24，rtol 保持 2e-2；llama2 的原容差继续沿用、不随 Qwen3 调整。按此只改了 `test_full_model_kv_region_matches_hf_cache` 的 K、V 两处 `np.allclose` 与函数注释，其余用例与判据不变（见 5.2）。复跑命令 `python -m pytest tests/ -q -m qwen3_32b -n 0 --basetemp=/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b`：9 项全部通过，退出码 0，2170 秒（13:00:37 至 13:36:47），日志 `qwen3-impl-logs/closing-qwen3_32b_tests.log`，报告 `flagos-pim-compiler/test-results/pytest-qwen3_32b-20261209.md`；此前单独跑这条用例也通过（1 通过，退出码 0，2101 秒，`closing3-qwen3_32b_kv_only.log`）。第二轮按需求 R8 没有自行放宽阈值，是记入本条、等拍板之后才改的。实测分布见本节末尾的表及其前后的说明 |
| Q9 | llama2 7B 全量回归需要一次干净的结果；`test_compiled_linear_end_to_end_matches_hf_generate[tp8_pp1]` 在 12-09 那次运行里的失败怎么处置 | 已关闭 | 干净的全量结果已经取得两次：第 2 轮修复收尾（2026-12-09 17:40:19 至 18:34:17，退出码 0）与第 3 轮修复收尾（2026-12-10 01:02:40 至 01:54:10，退出码 0），都是 48 通过、0 失败。用户 12-09 上午指示不再重跑之后，第 2、3 轮评审修复的收尾各重跑了一次，结果如实记在 4.3。那次失败按 I17 的排查是负载下近打平位的翻转，后续两次全量里没有再出现，不改代码 |
| Q10 | 设计文档 N10 与 7.1 把 KV 区容差写成“本设计新定、llama2 没有先例”，需要更正为“沿用 llama2 的 `tests/test_strategy_llama2_7b.py` 里同判法用例的容差” | 未关闭 | 按用户指示保持，留到 S4、S5 处理。实施不修改设计文档；届时除来源表述外，还要把 7.1 与 N10 里 Qwen3 真模型 KV 区用例的容差补记为 atol=0.24、rtol=2e-2（Q8 的拍板结果） |
| Q11 | 第 3 轮评审修复收尾里三处执行位置与设计 7.2 不同：`--skip-simulation` 接线检查与 1 请求探路仿真用 `--log-dir` 指到仓库外目录，两条独立放置导出命令加 `--ir` 与 `--out-dir`，探路仿真在全量运行之后才执行（原因见 5.2），是否认可 | 未关闭 |  |

　　Q8 的实测来自两个仓库外探针：`qwen3-impl-logs/probes-main/probe_kv_orch.py` 跑编排器并把 64 层的 KV 瓦片落盘，`probe_kv_torch.py` 只用 PyTorch 算出几种参考；数据在 `qwen3-impl-logs/kv-probe/`，分析输出是 `analysis-full.txt`。两个探针都按用例的设定跑完整模型：提示词 5 个 token，解码 8 步，tp8_pp8，KV 有效长度 12；编排器与 HF generate 的 token 序列一致，编排器的退回计数为空。按原容差（atol=3e-2）沿用例的遍历顺序重放断言，首条失败与 07:31 那次逐位相同：`layer63 dpu56 head0 V 区不匹配: max diff 0.140625`。首层与中层的 32 个瓦片全部通过，末层 16 个瓦片里 11 个不过：V 区 8 个头全部不过，最大偏差 0.1191 到 0.2544，平均偏差 0.0164 到 0.0267；K 区 3 个头各有 1 到 2 个元素越界，最大超出 0.0074。索引没有错：末层每个瓦片取对头时，平均偏差不到最近的别的头的 1/168；位置不平移时，不到最近平移的 1/179。

　　偏差来自上游的累积舍入，不是 v 投影这一步。末层 0 号头的 8 次 v 投影调用（prefill 一次、decode 七次）都是不分块的 fp16 本地分片。同一块输入上，内核输出与 fp32 矩阵乘只差 0.0055；把编排器自己的输入按 fp32 矩阵乘拼出来再转成 fp16，与 KV 区里实际存的 V 只差 0.0039。真正的差别在输入：进入第 63 层的残差流最大绝对值达 17,610，fp16 在这个量级上的最小间隔是 16；编排器与 HF 的归一化输入相差 0.56%（均方根），PyTorch 自己的 fp16 与 fp32 在这里也相差 0.385%；经 v 投影的相消放大之后就是 0.14。

　　同一原容差放到 PyTorch 自身上也不过。下表是三种比法在若干层上的 V 区偏差，每层的元素数是 8 个头乘 12 个位置乘 128 维，共 12288 个；越界指超出 `atol + rtol × |参考|` 的元素数。eager 与 sdpa 是 transformers 自带的两种注意力实现，在这里都是 fp16。

Qwen3-32B 各层 V 区的最大绝对偏差（全部 KV 头与位置），括号里是越界元素数

| 层 | 编排器对 HF generate（sdpa，fp16） | PyTorch fp16 对 fp32 | HF eager 对 sdpa（都是 fp16） |
| --- | --- | --- | --- |
| 0 | 0.0001 | 0.0001 | 0.0000 |
| 16 | 0.0015 | 0.0015 | 0.0015 |
| 32 | 0.0039 | 0.0032 | 0.0035 |
| 44 | 0.0161 | 0.0132 | 0.0156 |
| 48 | 0.0237 | 0.0141 | 0.0215 |
| 52 | 0.0664（1） | 0.0277 | 0.0273 |
| 56 | 0.0869（65） | 0.0512（11） | 0.0742（34） |
| 59 | 0.1387（280） | 0.0917（73） | 0.1406（218） |
| 62 | 0.3516（761） | 0.1845（350） | 0.2422（577） |
| 63 | 0.2544（516） | 0.2342（183） | 0.3828（389） |

　　原容差在 64 层模型上只对前 51 层成立：编排器的首个越界元素出现在第 52 层，PyTorch 自身的两种比法出现在第 54 层。末层 16 个瓦片里，编排器不过 11 个，PyTorch fp16 对 fp32 不过 8 个（V 区全部），HF eager 对 sdpa 不过 12 个。编排器对 HF 的最大偏差与不过的瓦片数落在两者之间，平均偏差与越界元素数则比两者都多：末层 V 区的平均偏差是 0.0204，对 0.0139 与 0.0180；越界元素是 516，对 183 与 389。也就是说编排器相对 HF 的偏离比 PyTorch 两种实现之间的偏离略大，属于同一量级。保持 rtol 等于 2e-2 时，让三者全过所需的 atol 分别是 0.237、0.215、0.294。换成项目通用的瓦片级判据（最大偏差小于 0.2 且平均偏差小于 0.02），末层仍有 7 个、1 个、3 个瓦片不过。logits 一侧不受影响：prefill 全部位置的最大偏差 0.0852、平均偏差 0.01221，8 步贪心解码与 `model.generate` 一致。

　　可供选择的处置有四种。一是保持容差与首、中、末三层不动，这条用例记为已知失败。二是只在容差成立的深度做 KV 区对拍，实测是前 51 层。三是为 Qwen3-32B 另定 KV 区容差，数值可参考上面的 0.237。四是改残差链路的精度，可以先做 K9 里说的那个对照实验；要注意 bf16 的尾数只有 7 位，在 1.76 万这个量级上的最小间隔是 128，比 fp16 的 16 更粗，对这里的偏差没有帮助。

　　用户拍板的是第三种，atol 定为 0.24，rtol 保持 2e-2。用例只比编排器对 HF generate 这一种比法，按实测它需要 atol 不低于 0.2365，0.24 够用。放宽之后用例仍有分辨力：在探针落盘的数据上按用例的遍历顺序重放，头号错开 1 时 48 个瓦片全部不通过，位置平移 1 时 47 个不通过（`qwen3-impl-logs/kv-probe/replay-atol-0.24-20261209.txt`，脚本 `probes-main/replay_kv_atol.py`）。

## 七、评审问题修复记录  
> 关联评审文档：review-qwen3-32b-20261209-round01（2026-12-09 14:08，4 个问题；当轮的修复会话因模型配额上限当场中断，没有改动代码）、review-qwen3-32b-20261209-round02（2026-12-09 16:41，5 个问题）、review-qwen3-32b-20261209-round03（2026-12-09 22:58，4 个问题，本轮依据）  
> 代码基线：三仓 HEAD 都是起始基线（ce24616、20f4334、a53187033）加工作区未提交改动，全程没有提交  
> 留证位置：仓库外的 `/data2/jgfeng_data2/ywci/tmp/` 下；第 2 轮修复的日志在 `qwen3-r02-fix/`，第 3 轮在 `qwen3-impl-logs/r03/`，本节只写文件名  

### 7.1 问题确认与修复清单  

　　三轮评审共 13 条问题记录，去重后 9 条：round01 的 4 条在 round02 里按同一变体复列，按 round02 的编号记。9 条都读代码或复现确认成立，都已修复。

| 问题编号 | 来源评审文档 | 严重性 | 语义族 | 确认结果 | 根本原因 | 修复状态 | 修复方式 | 族级收口（入口/收口/剩余） | 同类问题排查 | 涉及文件 | 对应测试用例 |
|----------|--------------|--------|--------|----------|----------|----------|----------|--------------------------|--------------|----------|--------------|
| R2-1 | round02 问题 1（round01 问题 1 同一变体） | 高 | 放置契约 | 成立：不带方案的导出产物没有 `dpu_to_cluster`，CEVA 精化在校验处拒绝 | `export_placement_for_strategy` 不带方案时合成的 `PartitionPlan` 不带映射；CEVA 的精化、严格运行清单与仿真启动校验都把映射当硬前提，生产端既不补也不提前拒绝 | 已修复（第 2 轮修复；带方案而没用满核的入口第 3 轮补齐，见 R3-3） | 在合成方案处补出映射：新增 `ceva_dpu_to_cluster`，CEVA 画像下第 k 台 DPU 落在第 k 个核，与 GeneSim 整核方案同一规则；入口在装载权重之前做同一项核对 | 入口 7 处，收口 7 处（第 2 轮 6 处，第 3 轮 1 处），剩余 0 | 枚举 7 处 / 修复 4 处 / 不适用 3 处（带方案且用满核的导出、非 CEVA 画像是合法路径，保持原样；全流程经命令行子进程，随命令行一处修复） | `genesim_bridge/placement_export.py`、`scripts/export_pp_placement.py` | `tests/test_placement_export.py::test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan`、`::test_standalone_export_under_ceva_carries_a_consumable_mapping`；`tests/test_export_pp_placement_budget.py::test_standalone_export_rejects_partial_cores_before_loading_weights`、`::test_standalone_cli_export_under_ceva_writes_the_mapping` |
| R2-2 | round02 问题 2（round01 问题 2 同一变体） | 中 | 并行分组 | 成立：四条直接编译的用例没有分组标记；`test_wrong_head_dim_is_rejected[small-config]` 的分组与编译策略不符 | 分组只挂在参数化辅助函数上，不是所有编译用例的共同属性 | 已修复（收集检查自身的缺陷第 3 轮修复，见 R3-4） | 四条用例按各自编译的策略打标记，那一项改标 tp4_pp1；另加收集检查 `test_compiling_tests_sit_in_their_strategy_group` | 入口 12 项，收口 12 项，剩余 0 | 枚举 12 处 / 修复 5 处 / 不适用 7 处（经参数化辅助函数的 6 项与 `test_wrong_head_dim_is_rejected[real-dimensions]` 本就分组正确） | `tests/test_qwen3_small.py` | `test_compiling_tests_sit_in_their_strategy_group`；整文件 20 项，四组各落在一台 worker，见 4.2 |
| R2-3 | round02 问题 3（round01 问题 3 同一变体） | 中 | 桩与死码 | 成立：`tests/test_batch_sweep_report.py:1619` 打桩的 `llama2_7b_model_dir` 已不被主流程调用 | 模型目录解析集中到 `model_dir_of` 后没有迁移既有测试的打桩目标，又为迁就它保留了导入 | 已修复 | 打桩目标改为 `model_dir_of`，删掉 `run_full_pipeline.py` 里只为打桩保留的导入；既有断言不动 | 入口 28 个打桩名字，失效的 1 个已改，剩余 0 | 枚举 28 处 / 修复 1 处 / 不适用 27 处（两个入口脚本里其余按名打桩的名字都仍被主流程调用，第 3 轮复核相同） | `tests/test_batch_sweep_report.py`、`scripts/run_full_pipeline.py` | `tests/test_batch_sweep_report.py::test_main_export_includes_per_slot_for_overlap_and_reuse` |
| R2-4 | round02 问题 4（round01 问题 4 同一变体） | 低 | 验收断言 | 成立：两条用例都没有断言每 token 的 KV 字节 | 设计 7.1 的用例预期漏列需求 R4 的这一项 | 已修复 | 两条用例都调 `memory/kv_layout.py` 的 `kv_bytes` 推导，与手推值比较（真模型每层 512、每段 4096 字节；小配置 128、256 字节）；小配置另带元素宽度翻倍的反向对照 | 入口 2 处，收口 2 处，剩余 0 | 枚举 2 处 / 修复 2 处 / 不适用 0 处 | `tests/test_qwen3_32b.py`、`tests/test_qwen3_small.py` | `test_full_model_memory_footprint_matches_hand_values`、`test_compile_reports_config_widths` |
| R2-5 | round02 问题 5 | 中 | 容量校验 | 成立：非代表层权重为 NaN 时容量核算静默少算，评审实测 9,357,398,016 对 9,357,408,256 字节 | I7 的逐项校验只覆盖代表层与两笔新增常驻量，输出头聚合在循环之外，`max` 遇 NaN 返回第一个操作数 | 已修复 | 主循环对图上每一份 `.weight` 常驻量先校验再累加，合计传给 `_lm_head_bytes`；输出头拒绝非有限值与负值；合法 IR 的数值不变 | 入口 4 处，收口 4 处，剩余 0 | 枚举 4 处 / 修复 4 处 / 不适用 0 处（非代表层权重、登记总量、输出头、两段取大） | `genesim/scripts/export_fixed_pu_mapping.py` | `genesim/tests/sim/test_export_fixed_pu_mapping.py::test_weight_aggregation_validates_weights_outside_layer_zero`、`::test_weight_aggregation_counts_embedding_head_and_norm` |
| R3-1 | round03 问题 1 | 中 | 测试隔离 | 成立，已复现：`python -m pytest tests/test_placement_export.py -q -n 0 -k "ceva_dpu_to_cluster or standalone_export_under_ceva"` 得 1 失败 1 通过，失败在导入 `backend.dpu_sdk`；整文件 `-n 0` 得 2 失败 67 通过（`p1-red-order.log`、`p1-red-file-n0.log`） | 同进程调用 GeneSim 代码的用例把它的 src 插到 sys.path 最前面且不恢复；两仓都有顶层 `backend` 包，后面首次导入 `backend.dpu_sdk` 的用例解析到 GeneSim 的包 | 已修复 | `tests/conftest.py` 加自动生效的夹具，每条用例结束后把 sys.path 里排在本仓根目录之前的部分恢复成用例开始前的样子；两条跨仓用例与新用例打进同一个 `xdist_group` | 入口 9 处，收口 9 处（6 处由夹具统一兜住，3 处按设计本仓优先），剩余 0 | 枚举 9 处 / 修复 6 处 / 不适用 3 处（`_use_genesim` 把本仓根目录放在最前；生产代码的 `_ensure_genesim_path` 与 `_genesim_zone_validator` 追加在末尾） | `tests/conftest.py`、`tests/test_placement_export.py`、`tests/test_pytest_report.py` | `tests/test_pytest_report.py::test_paths_inserted_ahead_of_the_repo_do_not_outlive_a_test`、`tests/test_placement_export.py::test_cross_repo_tests_leave_this_repo_importable` |
| R3-2 | round03 问题 2 | 中 | 文档证据 | 成立：文档只有一至六节，4.3 的独立导出记录是修复前的状态 | 第 2 轮修复会话写完任务清单、改动表与 3.3 之后因模型配额上限中断，验证正文与第七节没有写入 | 已修复 | 补写第七节；4.1、4.3、5.1、5.2、第六节按当前状态改写；补 K10 | 入口 7 处（第七节缺失、4.3 的独立导出记录、5.2 的 Llama2 产物变化、K1 与 K8 的状态、I18 引用的 K10 不存在、4.1 的数字、Q9 的状态），收口 7 处，剩余 0 | 枚举 7 处 / 修复 7 处 / 不适用 0 处 | `docs/implement-qwen3-32b-20261208.md` | 无（文档）；章节号与交叉引用逐个检索核对 |
| R3-3 | round03 问题 3 | 低 | 放置契约 | 成立，已复现：带核映射的 8 台 DPU 方案配 64 核画像时，入口放行并调用了装载权重，随后在导出函数里抛出未捕获的 `ValueError`（`p3-red.log`） | “补出映射”与“校验收满核”没有拆开：函数无条件校验，入口只在需要补映射时才调用它，带映射的方案绕过入口核对 | 已修复 | 入口对全部 CEVA 导出做导出函数里的同一项核对，去掉“只在需要补映射时”的条件；报错与说明同步改写 | 入口 7 处，收口 7 处，剩余 0 | 枚举 3 处 / 修复 1 处 / 不适用 2 处（调优器直接调用导出函数，函数里的核对本就无条件；全流程与 `--no-pu-mapping` 用的都是全部核） | `scripts/export_pp_placement.py`、`genesim_bridge/placement_export.py` | `tests/test_export_pp_placement_budget.py::test_partial_partition_plan_is_rejected_before_loading_weights`、`::test_full_core_partition_plan_is_exported_with_its_own_mapping`；`tests/test_placement_export.py::test_standalone_export_under_ceva_carries_a_consumable_mapping` 里补的调优器形态断言 |
| R3-4 | round03 问题 4 | 低 | 并行分组 | 成立，已复现：`-k compiling_tests_sit_in_their_strategy_group` 单选时 1 失败，报 `Extra items in the right set`（`p4-red-k-only.log`） | 收集检查在当前会话的收集结果上统计分组，把“四组齐全”这一整文件性质绑在会话的选择上 | 已修复 | 检查改为 `request.node.parent.collect()` 重新收集整个文件，与 `-k`、`-m` 选中了什么无关 | 入口 1 处，收口 1 处，剩余 0 | 枚举 1 处 / 修复 1 处 / 不适用 0 处（全仓测试里依赖会话收集结果的只有这一处） | `tests/test_qwen3_small.py` | `test_compiling_tests_sit_in_their_strategy_group`：`-k` 单选、按节点 id、`-m` 子集、并行四种跑法都通过；去掉一条分组标记后 `-k` 单选仍失败（`p4-reverse-k-only.log`） |

　　第 2 轮修复五条问题的红绿证据。第 2 轮修复会话没有来得及把它们写进文档，这里按仓库外留下的日志补记；代码基线是 HEAD ce24616 加工作区未提交改动，代码最后修改于 2026-12-09 17:23。日志在 `/data2/jgfeng_data2/ywci/tmp/qwen3-r02-fix/`，表里只写文件名。

| 问题 | 红灯（修复前） | 绿灯（修复后） | 日志 |
|------|----------------|----------------|------|
| R2-1 | `python -m pytest tests/test_export_pp_placement_budget.py tests/test_placement_export.py -q -n 0 -k "standalone or ceva_dpu_to_cluster" --tb=line`：4 失败、78 不选中（21.13 秒）。四条分别是装载权重被调到（`'NoneType' object has no attribute 'config'`）、产物没有 `dpu_to_cluster`（`KeyError`）、缺 `ceva_dpu_to_cluster`（`ImportError`）；用例改对后单跑库级那一条仍是 `KeyError: 'dpu_to_cluster'` | 同一条命令：4 通过、78 不选中（19.83 秒）。相关的 6 个测试文件 `python -m pytest tests/test_placement_export.py tests/test_export_pp_placement_budget.py tests/test_cost_batch.py tests/test_run_full_pipeline_phase.py tests/test_batch_sweep_report.py tests/test_tune_steps.py -q -k "not llama2_7b" --tb=short`：346 通过（40.20 秒） | `red-p1.log`、`red-p1b.log`、`green-p1.log`、`p1-related.log` |
| R2-5 | `./run.sh --test export_fixed_pu_mapping`：31 项里 5 失败、1 错误（`SystemExit not raised`） | 同一条命令：31 项全部通过 | `red-p5.log`、`green-p5.log` |
| R2-3 | 仓库外探针 `python -m pytest /data2/jgfeng_data2/ywci/tmp/qwen3-r02-fix/probe_p3.py -q -n 0 --tb=line -p no:cacheprovider`：1 失败，站点配置缺模型目录时旧打桩报 `未配置站点路径 llama2_7b_model_dir`（1.10 秒） | 探针与 `tests/test_batch_sweep_report.py::test_main_export_includes_per_slot_for_overlap_and_reuse` 一起跑：2 通过（1.34 秒） | `red-p3.log`、`green-p3.log`、`probe_p3.py` |
| R2-2 | 临时去掉四条直接编译用例的分组标记后，`python -m pytest tests/test_qwen3_small.py -q --tb=line -k "compiling_tests_sit or compile_reports_config_widths or per_head_norm_weights or removing_q_norm or decode_graph_has_no or wrong_head_dim or gqa_logits or weight_shards"`：1 失败、12 通过（97.99 秒），报 `test_compile_reports_config_widths 做了 ['tp4_pp1'] 的编译，分组标记却是 []` | 整文件 `python -m pytest tests/test_qwen3_small.py -v -rA --tb=short`：20 通过（96.12 秒），tp4_pp1、tp2_pp2、tp1_pp2、real-dim 四组分别落在 gw0、gw1、gw2、gw3 | `red-p2.log`、`green-p2-full.log` |
| R2-4 | 只加断言，没有红灯 | `python -m pytest tests/test_qwen3_small.py -q -n 0 -k compile_reports_config_widths`：1 通过（81 秒，第 3 轮评审实跑）；真模型那一条在第 3 轮修复收尾通过，见 4.3 | `r03/closing-qwen3_32b_tests.log` |

　　第 3 轮修复三条代码问题的红绿证据。日志在 `/data2/jgfeng_data2/ywci/tmp/qwen3-impl-logs/r03/`，命令都在编译器仓根目录执行。

| 问题 | 红灯（修复前） | 绿灯（修复后） | 日志 |
|------|----------------|----------------|------|
| R3-1 | 评审给的命令 `python -m pytest tests/test_placement_export.py -q -n 0 -k "ceva_dpu_to_cluster or standalone_export_under_ceva" --tb=short -p no:cacheprovider`：1 失败、1 通过（7.07 秒），失败是 `No module named 'backend.dpu_sdk'`；整文件 `-n 0`：2 失败、67 通过（16.88 秒）；新加的两条用例连同两条跨仓用例一起跑：3 失败、1 通过（5.27 秒），导入到的 `backend` 是 GeneSim 的，临时工程里 `sys.path[0]` 是泄漏的路径 | 新加的两条用例连同两条跨仓用例：4 通过（18.04 秒）；评审给的命令：2 通过（16.40 秒）；整文件 `-n 0`：70 通过（21.55 秒）；整文件并行：70 通过，三条同组用例依次落在 gw0；受影响的 9 个测试文件：438 通过、4 跳过 | `p1-red-order.log`、`p1-red-file-n0.log`、`p1-red-new-tests.log`；`p1-green-new-tests.log`、`p1-green-review-cmd.log`、`p1-green-file-n0.log`、`p1-green-file-xdist-v.log`、`p1-related-after.log` |
| R3-3 | `python -m pytest tests/test_export_pp_placement_budget.py -q -n 0 -k "partial_partition_plan or partial_cores or illegal_partition_plan" --tb=short -p no:cacheprovider`：1 失败、2 通过（2.94 秒），失败是装载权重之后在导出函数里抛 `ValueError`；真实进程里给只带 config.json 的目录配 8 台 DPU 的带映射方案，命令以异常栈结束 | `python -m pytest tests/test_export_pp_placement_budget.py tests/test_placement_export.py -q -n 0 -k "partial or full_core or standalone or ceva_dpu_to_cluster or illegal_partition" --tb=short -p no:cacheprovider`：7 通过（22.54 秒）；真实进程里同一个输入退出码 1，只打印提示 | `p3-red.log`、`p3-green.log`、`p3-cli-partial-plan.log` |
| R3-4 | `python -m pytest tests/test_qwen3_small.py -q -n 0 -k compiling_tests_sit_in_their_strategy_group --tb=short -p no:cacheprovider`：1 失败（3.09 秒），报 `Extra items in the right set` | 同一条命令：1 通过（3.27 秒），列出全文件 12 条编译用例的分组；并行跑同一条、按节点 id 串行跑、`-m "not slow" -k "compiling_tests_sit or head_dim_of"`：都通过；反向对照：去掉 real-dim 那条标记后 `-k` 单选 1 失败，文件恢复后 sha256 相同 | `p4-red-k-only.log`；`p4-green-k-only.log`、`p4-green-xdist-k.log`、`p4-green-nodeid.log`、`p4-green-m.log`、`p4-reverse-k-only.log` |

　　三个族的完备性矩阵如下。放置契约族与并行分组族都是第 3 次出现，测试隔离族的入口有 6 处以上，按“语义族收口”的要求把不变量与全部入口列全。

　　放置契约族。不变量：CEVA 画像下导出放置时，策略必须用满画像的全部核；核映射要么来自方案，要么由导出器按同一规则补出，产物必须带一对一映射。

| 入口 | 第 2 轮修复之后 | 现在 | 证据 |
|------|----------------|------|------|
| 命令行 `export_pp_placement.py`，不带方案 | 装载前核对，导出器补映射 | 已设防 | `test_standalone_export_rejects_partial_cores_before_loading_weights`、`test_standalone_cli_export_under_ceva_writes_the_mapping` |
| 命令行，带不带映射的旧方案 | 装载前核对，导出器补映射 | 已设防 | `test_standalone_export_under_ceva_carries_a_consumable_mapping` |
| 命令行，带带映射且用满核的方案 | 合法路径，一直放行 | 不适用，保持放行 | `test_full_core_partition_plan_is_exported_with_its_own_mapping` |
| 命令行，带带映射但没用满核的方案 | 入口跳过核对，装载完权重才在导出函数里抛异常 | 已设防（R3-3） | `test_partial_partition_plan_is_rejected_before_loading_weights` |
| `run_full_pipeline.py`（含 `--no-pu-mapping`） | 经命令行子进程，DPU 数取画像的全部核 | 已设防，随命令行 | 两轮 `--skip-simulation` 退出码 0 |
| 调优器 `tune/steps.py` 直接调用导出函数，方案自带映射 | 函数内无条件核对 | 已设防 | `test_standalone_export_under_ceva_carries_a_consumable_mapping` 里补的断言 |
| 非 CEVA 画像 | 没有映射与核数的要求 | 不适用 | `test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan` |

　　测试隔离族。不变量：每条用例结束后，sys.path 里 GeneSim 的路径不得排在本仓根目录之前。

| 入口（同进程导入或执行 GeneSim 代码的写法） | 评审前 | 现在 | 判定 |
|----------------------------------------------|--------|------|------|
| `tests/test_placement_export.py` 的 `test_ceva_dpu_to_cluster_follows_the_genesim_one_to_one_plan`，按路径执行 GeneSim 脚本（第 2 轮新增） | 泄漏，已复现 | 由夹具恢复 | 修复 |
| `tests/test_placement_export.py` 的 `test_standalone_export_under_ceva_carries_a_consumable_mapping`，`insert(0)` 后导入 `run_manifest`（第 2 轮新增） | 泄漏，已复现 | 由夹具恢复 | 修复 |
| `tests/test_placement_export.py` 的 `test_fused_gate_kernel_carries_the_activation`，既有用例，`insert(0)` 后导入 `pim.*` | 泄漏，已单独复现 | 由夹具恢复，用例不改 | 修复 |
| `tests/test_run_full_pipeline_phase.py` 的 `TestReplayPackageFrozenConf._comm_link_class`，既有用例，`insert(0)` 后按路径加载 `backend/comm_lib.py` | 今天不触发 | 由夹具恢复 | 修复 |
| `tests/test_hardware_profile.py` 的 `test_ceva_profile_and_genesim_conf_stay_synchronized`，同上 | 今天不触发 | 由夹具恢复 | 修复 |
| `tests/test_ir_cost_eval.py` 的 `test_refined_ir_loads_back_in_genesim`，既有用例，`insert(0)` 后导入 `ir.model_ir` | 今天不触发 | 由夹具恢复 | 修复 |
| `tests/test_ir_cost_eval.py` 的 `_use_genesim`，本仓根目录放最前 | 不泄漏 | 不变 | 不适用：本仓优先 |
| `tune/_genesim.py` 的 `_ensure_genesim_path`，追加在末尾，测试经它导入 | 不泄漏 | 不变 | 不适用：追加在末尾 |
| `contracts/hardware_profile.py` 的 `_genesim_zone_validator`，追加在末尾 | 不泄漏 | 不变 | 不适用：追加在末尾 |

　　“今天不触发”的三处，`insert(0, …)` 外面有“这条路径不在 sys.path 里才插入”的判断，而生产代码的 `_ensure_genesim_path` 已经先把这条路径追加到了末尾，判断不成立。它们记在 K11。

　　并行分组族。不变量：`tests/test_qwen3_small.py` 里每条会走到编译入口的用例恰有一个 `xdist_group`，且等于它所编译的策略；四组齐全。

| 入口 | 第 2 轮评审时 | 现在 | 判定 |
|------|--------------|------|------|
| 经参数化辅助函数 `_strategy_params` 的 6 项：`test_gqa_logits_and_greedy_match_torch` 与 `test_weight_shards_reassemble` 各 3 项 | 分组正确 | 不变 | 不适用 |
| `test_wrong_head_dim_is_rejected[real-dimensions]` | 分组正确 | 不变 | 不适用 |
| `test_wrong_head_dim_is_rejected[small-config]` | 标成 tp1_pp2，编译的是 tp4_pp1 | 改标 tp4_pp1 | 修复 |
| `test_compile_reports_config_widths`、`test_per_head_norm_weights_replicated`、`test_removing_q_norm_changes_logits`、`test_decode_graph_has_no_uncompilable_blocks` | 没有标记 | 按各自编译的策略打标记 | 修复 |
| 收集检查 `test_compiling_tests_sit_in_their_strategy_group` | 第 2 轮修复新增，`-k` 单选时误报 | 重新收集整个文件（R3-4） | 修复 |

### 7.2 未修复问题与实现取舍说明  

　　本轮没有不成立的评审问题，四条都已修复；下面只记本轮新增的取舍与更正。

　　R3-1 的三处取舍。第一，用夹具而不是把跨仓用例改成子进程。同一文件里既有的 `test_fused_gate_kernel_carries_the_activation` 有同样的写法：单独运行它之后再运行 `test_export_rejects_single_tensor_pu_overflow_before_products`，同样报 `No module named 'backend.dpu_sdk'`（`p1-probe-e3-preexisting.log`）。只改新增的两条用例，整文件 `-n 0` 仍会失败，而既有用例按 1.2 的硬约束不改；夹具与 `tests/conftest.py` 里已有的 `_restore_grad_mode` 是同一类做法，一处定义、全部用例生效。第二，夹具只恢复 sys.path 里排在本仓根目录之前的部分，不清 sys.modules。泄漏探针显示，同进程导入 GeneSim 的脚本与模块并不载入 GeneSim 的 `backend` 包（`p1-modules-probe.log`），评审说的“名字 backend 指向模拟器的包”是路径顺序造成的；修复后的探针里没有 GeneSim 的 `backend` 进入 sys.modules（`p1-matrix-after-placement.log`）。留下的是 pim、ir、logger、config_loader、run_manifest 等模块：两仓的顶层名字只有 backend 一个重名，它们也正是 `tune/_genesim.py` 按设计在同一进程里加载的那一批，清掉不会多一层保护，反而会让同一个 GeneSim 模块在一个进程里出现两代。第三，其余三处同类的既有写法（K11）本轮没有出问题，用例本身没有动，由夹具统一兜住。

　　评审表述的一处更正，问题本身成立：round03 问题 1 说导出方案的脚本“导入模拟器自己的 backend 包”，实测不是，见上一段。

　　R3-3 按设计定案，不另列待确认。评审给了两种修法，写明取决于设计是否要求 CEVA 下所有入口都用满核。设计 4.10 写明“CEVA 整核一对一要求策略用满 64 台 DPU”，GeneSim 生成方案的脚本（`genesim/scripts/export_fixed_pu_mapping.py` 的 `build_mapping`）也一直拒绝没用满核的整核方案，所以取第一种：入口对所有 CEVA 导出提前拒绝。与评审的措辞有一处不同，导出函数里的核对保留为无条件，没有收缩到“只在补映射的分支”，因为调优器（`tune/steps.py` 的 `_real_compile`）带着自己补的映射直接调用这个函数，收缩后它就没有设防。行为上，带核映射而没用满画像全部核的方案，在第 2 轮评审修复之前能导出，第 2 轮修复之后是装载完权重才在导出函数里抛异常，现在是装载权重之前以退出码 1 给出提示（`p3-cli-partial-plan.log`）；模拟器生成的满核方案与全流程的默认方案不受影响。

　　R3-4 取“重新收集整个文件”，没有取“检测到选择表达式就跳过四组齐全的断言”：后者会让 `-k` 单独运行这条检查时空转。

　　两个族第 3 次出现的原因。放置契约族：第 2 轮修复把“补出映射”和“校验收满核”放在同一个函数里，入口却只在需要补映射时才调用它；带映射的方案不在入口核对的范围内；当时只核对了用满核的带映射方案不被误拒，没有核对没用满核的那一种，本轮补齐。并行分组族：第 2 轮修复新增的收集检查依赖会话的收集结果；当时留的 `green-p2.log` 里 `-k` 单选那一次其实是 1 失败，只有整文件运行那一次通过，修复时没有追查。第 2 轮这两条的修复记录当时没有写进文档，7.1 按实际范围补记：R2-1 在第 2 轮是 7 处入口收口 6 处，R2-2 的收集检查在子集选择下会误报。

### 7.3 回归测试结果  
（只保留最近一轮；历轮趋势：快速回归通过数是基线 2732，之后 2775、2777、2777、2782、2786，失败始终为 0；llama2 7B 全量是 47 通过 1 失败、48 通过、48 通过；Qwen3-32B 真模型是 9 通过、未重跑、9 通过）

- 执行命令：`cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "not llama2_7b"`；`cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -k "llama2_7b" -n 4`；`cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && python -m pytest tests/ -q -m qwen3_32b -n 0 --basetemp=/data2/jgfeng_data2/ywci/tmp/pytest-qwen3_32b_r03`  
- 执行结果：快速回归通过 2786 条，失败 0 条，跳过 9 条，退出码 0，206.83 秒（2026-12-10 00:09:52 至 00:13:19）；llama2 7B 全量通过 48 条，失败 0 条，跳过 0 条，退出码 0，3089.92 秒（2026-12-10 01:02:40 至 01:54:10）；Qwen3-32B 真模型通过 9 条，失败 0 条，退出码 0，1936.06 秒（2026-12-10 00:30:18 至 01:02:39）。genesim 的 `./run.sh --test` 本轮没有重跑，genesim 没有改动，最近一次（2026-12-09 17:36:10 至 17:37:38）全部通过，退出码 0  
- 其他收尾命令：Qwen3 与 llama2 的 `--skip-simulation`、两条独立放置导出、1 请求探路仿真都在最终代码上执行，退出码都是 0，逐条结果见 4.3  

# 代码评审报告：Qwen3-32B 全流程与两项性能评估功能适配第 2 轮复审
> 文档编号：review-qwen3-32b-loop-r02-20261217  
> 创建日期：2026-12-17  
> 关联需求文档：request-qwen3-32b-20261208、request-ceva-perf-bottleneck-20261121、request-phase-op-eval-20261125  
> 关联设计文档：design-qwen3-32b-20261208、design-ceva-perf-bottleneck-20261121、design-phase-op-eval-20261125  
> 关联实施文档：implement-qwen3-32b-20261208  

## 一、评审概述

　　这次修改是在已有 Llama2 流程上增加 Qwen3-32B 选择，让同一个工具处理两种模型，并比较不同硬件参数下的运行速度，对应三份需求文档。本轮复核三仓当前未提交改动、五项问题的修复代码和真实日志，只做了聚焦静态检查与短测试。

　　模型装载、KV 缓存几何以及 phase 的 P1、P3 文件身份已经完成代码修复，顺序扫描参数和 A/B 两次调用也已接线。本轮发现严重问题 0 个、高级问题 7 个，主要是直接 CEVA 流程仍使用 Llama 运行资产、A/B 硬件配置不同，以及扫描与反推入口没有完整支持 Qwen3。代码修复不等于核心目标完成，真实 decode 编译仍失败，phase 数据、六类扫描和有效 A/B 结果均未取得。

| 上轮问题 | 本轮代码复核 | 当前结论 |
|----------|--------------|----------|
| 1 模型语义 | `tune/steps.py:1156-1165`、`scripts/export_gml.py:58-67`、`scripts/phase_capacity_table.py:51-59` 与 `scripts/verify_gml_artifact.py:496-504` 均复用按配置选类的装载函数 | 代码问题已修，439 条五项聚焦测试已有通过记录 |
| 2 phase 同源身份 | P1 已传模型与窗口，P3 已按模型选择精化 IR 和输出文件名；直接 CEVA 的后续运行仍混用 Llama 资产 | P1、P3 代码问题已修，直接 CEVA 遗留见问题 1 |
| 3 KV 头几何 | `contracts/compile_slots.py:32-56` 分开记录查询头与 KV 头，真实第 0 层导出的 K/V 缓存均为 8 头 | 代码问题已修；decode 厂商编译失败仍是核心目标阻塞 |
| 4 扫描参数 | 两个调优入口已接收模型、段数、厂商数据与设备系数，顺序脚本已选择 Qwen3 合法策略和独立目录 | 参数接线已修，扫描支持面仍有五项高级问题 |
| 5 A/B 行为 | 配置名随模型派生，两次仿真输出已隔离，缺配置时会明确报告未执行 | 跳过问题已修，有效对照仍被问题 2 阻塞 |

| 语义族 | 上轮遗留 | 本轮新变体 | 累计复发次数 | 本轮是否给出完备入口清单 |
|--------|----------|------------|--------------|--------------------------|
| 模型语义 | 无 | 无 | 2 | 是 |
| 模型身份 | 1 个 | 无 | 3 | 是 |
| CEVA 几何 | 无 | 无 | 2 | 是 |
| 性能覆盖 | 3 个 | 2 个 | 3 | 是 |
| 对照控制 | 无 | 1 个 | 1 | 是 |
| 配置残留 | 无 | 无 | 1 | 不适用 |

## 二、修改建议

### 问题1｜高｜模型身份｜CEVA仍用Llama基线，导致跨模型判定失真
**问题说明**：phase 与 CEVA 链路要求模型图、运行输入和判定基线属于同一个模型。`run_ceva()` 负责直接 CEVA 全流程，当前只在导出命令中传入 Qwen3，随后仍调用明确面向 Llama2 的 `/data/fjg/ceva/run_all.sh` 或 `run_cascade.sh`。前者使用 Llama2 runner 和固定 prompt，后者复用 Llama2 输入、DDR 管理器及归档基线。触发路径为 `--backend ceva --model qwen3-32b`，单核与级联分支都受影响；即使 token 对拍只得到告警，`main()` 仍可返回 0 并打印全流程通过。该族第 3 次出现，上轮修复只覆盖了图导出，没有覆盖运行与判定。  
**根本原因**：模型身份只接到 `export_gml.py`，没有作为运行器、输入、基线和判定报告的共同契约。P1、P3 的文件名修复不能约束直接 CEVA 的后续子进程，现有测试也只断言导出命令带 `--model`。  
**涉及文件**：`scripts/run_full_pipeline.py:1985-2027` 的 `run_ceva()` 负责单核与级联厂商调用，`:2655-2667` 负责最终成功判定；`/data/fjg/ceva/run_all.sh:2,6-15,190-200` 是 Llama2 单核运行入口；`/data/fjg/ceva/run_cascade.sh:63-92,116-136` 是 Llama2 级联运行与基线对照入口；`tests/test_run_full_pipeline_phase.py:974-986` 只检查 P1 命令，未检查直接 CEVA 的下游资产身份。  
**修改思路**：把模型标识、运行器、输入和基线摘要组成一份不可拆分的运行契约，在单核与级联入口共同校验，任何 Llama 资产进入 Qwen3 流程都应失败。厂商环境具备 Qwen3 输入与基线前，应明确报告该组合未支持并返回非零；补齐后增加两个分支的入口测试，断言不读取 Llama 资产且 token 不匹配不能判为通过。  

### 问题2｜高｜对照控制｜AB硬件配置不一致，导致对照比值失真
**问题说明**：A/B 对照要求只有本地分片形状与模型级全局形状这一变量不同。主流程的本地仿真由当前 CEVA 场景派生，全局仿真却直接读取新增的精简配置。本次用 `GeneSimConfig` 加载两份实际配置，本地为 `CEVA-NPM`、8 个 PIM 设备、时钟 1.3333333333 ns、4 个 Engine，全局落入默认 `HBM-PIM`、16 个 PIM 设备、时钟 0.63 ns，且 QKV 与 FFN 默认部署到 GPU。触发路径为 `--model qwen3-32b --num-stages 8 --ab-compare`，`main()` 随后仍用两次 `total_time_s` 计算并打印比值，结果同时混入了设备类型、数量、时钟和部署位置差异。  
**根本原因**：新增全局配置只复制了模型、轨迹、调度、链路和输出字段，没有从本地生效配置派生。`ceva_sim_config()` 负责复制并覆盖仿真参数，但它只读传入文件，不会补齐当前 CEVA 场景；现有测试只核对两次调用、放置文件和输出目录，没有比较生效硬件字段。  
**涉及文件**：`genesim/conf/sim_qwen3_32b_pp_tp8pp8_ab_global.yaml:15-87` 定义全局仿真，缺少本地 CEVA 场景的硬件段；`scripts/run_full_pipeline.py:1301-1348` 的 `ceva_sim_config()` 负责生成生效配置，`:2824-2829` 生成本地配置，`:2849-2879` 生成全局配置并计算比值；`genesim/conf/ceva_64core_4e.yaml:7-17,91-117,247-272` 是本地硬件参数来源；`tests/test_run_full_pipeline_phase.py:1143-1163` 与 `genesim/tests/sim/test_config_loader.py:2247-2273` 只检查调用和文件字段。  
**修改思路**：从本地已生效的 CEVA 配置派生全局配置，只覆盖精化 IR、放置文件、`use_compiler_local_shapes` 和输出目录，禁止独立维护第二份硬件参数。增加配置级反向对照，逐项断言设备、拓扑、时钟、周期参数、部署和链路一致；真实 A/B 收尾时再核对两份运行清单，确认这些字段的摘要相同。  

### 问题3｜高｜性能覆盖｜反推仍按Llama几何，导致带宽结论失真
**问题说明**：Qwen3 的 roofline 反推必须读取 `head_dim=128` 和分组查询注意力的投影形状。`roofline_analysis()` 负责计算目标带宽与资源条件，仍以 `hidden_size // num_attention_heads` 得到 80；`model_param_count()` 负责估算参数量，仍用 `4 * hidden * hidden` 表示 Q、K、V、O 四个投影。本次用真实 Qwen3 配置执行，单请求单 token 的 KV 字节返回 163,840，手推正确值为 262,144，少算 37.5%；参数量返回 33,432,545,280，真实权重数为 32,762,123,264。`dimm_roofline_sweep.py` 的同类计算重复了这两项假设，直接传入 Qwen3 config 即触发。  
**根本原因**：性能反推没有复用图编译已修正的结构参数与 Q/K/V 投影宽度，Llama 的等头宽假设仍存在于两份计算中。`tests/test_tokens_target_roofline.py` 只用 32 查询头、32 KV 头且没有独立 `head_dim` 的 Llama 配置，因此无法发现该偏差。  
**涉及文件**：`scripts/tokens_target_roofline.py:47-59` 的 `model_param_count()` 负责参数量估算，`:72-105` 的 `roofline_analysis()` 负责 KV、带宽和链路反推；`scripts/dimm_roofline_sweep.py:38-68` 负责单 DIMM 的性能估算；`tests/test_tokens_target_roofline.py:16-51` 是只用 Llama 几何的手推测试。  
**修改思路**：让两个反推入口共同复用配置几何定义，`head_dim` 优先读配置，Q/K/V/O 宽度分别按查询头、KV 头和 `head_dim` 推导，不再用 `4 * hidden * hidden` 代替。增加 Qwen3 精确手推用例，至少锁定每 token KV 为 262,144 字节、真实参数量及两个反推入口的带宽结果。  

### 问题4｜高｜性能覆盖｜并行扫描仍选Llama，导致跨入口行为分裂
**问题说明**：既有性能评估要求顺序与并行入口都能选择 Qwen3，并读取本模型结果。当前只给 `run_ceva_bench.sh` 与 `run_phase_bench.sh` 加了模型参数，两个并行扫描脚本仍读取 Llama 的 `best.json`，不传模型、厂商数据或独立输出目录；`run_phase_bench_chain.sh` 还会删除 Llama 的扫描目录并启动 Llama 基线，`harvest_phase_results.py` 固定读取 Llama 根目录和策略清单。直接调用这些既有入口时，Qwen3 扫描要么运行 Llama，要么汇总错目录。该族第 3 次出现，上轮修复没有覆盖并行执行、链接执行和结果收割入口。  
**根本原因**：模型选择只落在两个顺序脚本，模型根目录、合法泳道和厂商数据没有成为所有执行方式共用的配置。新增测试也只调用两个顺序脚本，未枚举其他公开入口。  
**涉及文件**：`scripts/run_ceva_sweeps_parallel.sh:4-38` 负责 CEVA 并行扫描但固定 Llama 根目录；`scripts/run_phase_sweeps_parallel.sh:4-55` 负责 phase 并行扫描且同样固定；`scripts/run_phase_bench_chain.sh:8-23` 负责清理并接续整链；`scripts/harvest_phase_results.py:18-36` 负责生成结果表但根目录与泳道固定；`tests/test_run_ceva_bench.py:104-142` 和 `tests/test_run_phase_bench.py:104-178` 只覆盖顺序入口。  
**修改思路**：将模型名、结果根目录、厂商数据与合法泳道集中为所有扫描脚本共用的输入，并行脚本和链接脚本必须传递同一组覆盖参数，收割脚本按内容发现本模型泳道。逐入口增加打桩测试，断言 Qwen3 不读取、不删除 Llama 目录，并核对并行与顺序执行生成相同的任务集合。  

### 问题5｜高｜性能覆盖｜扫描产物绕开汇总，导致六类结果被遗漏
**问题说明**：每个成功扫描点都应进入汇总表与 roofline 互证输入。Qwen3 的 `run_sweep()` 负责调用硬件扫描，却把输出目录设为配置文件的完整基名，例如 `ceva_sweep_bandwidth`；`aggregate_ceva_bench.py` 只枚举 `sweep-*`，roofline 输入也只识别 `sweep-bandwidth*`、`sweep-bw*` 和 `sweep-ddr*`。本次目录枚举探针确认，同时存在 `ceva_sweep_bandwidth` 与 `sweep-bandwidth` 时，汇总器只看见后者。运行 `run_ceva_bench.sh bandwidth qwen3-32b` 后即使扫描成功，聚合结果仍为空；时钟、DDR、通信、通信接力和 INT8 共 10 次扫描调用均受影响。  
**根本原因**：修复为隔离 Qwen3 输出而新写了目录名，没有沿用配置和汇总器已经约定的泳道名。`test_qwen3_uses_legal_strategies_and_isolated_outputs` 只断言目录互不重复，没有把脚本输出交给真实聚合入口验证。  
**涉及文件**：`scripts/run_ceva_bench.sh:41-46` 的 `run_sweep()` 负责扫描输出命名；`scripts/aggregate_ceva_bench.py:284-301` 负责生成 roofline 互证输入，`:338-361` 负责汇总扫描目录；`examples/tune/ceva_sweep_bandwidth.yaml:274-275` 等配置已经定义正确的 `sweep-*` 基名；`tests/test_run_ceva_bench.py:104-131` 是只检查命令参数的测试。  
**修改思路**：让顺序脚本从配置中的输出基名派生 Qwen3 目录，只替换结果根目录，泳道名保持一个出处。增加跨文件集成用例，用打桩完成一次 Qwen3 扫描命令，再由真实聚合函数读取临时产物，断言每类扫描及 roofline 互证点均被收集。  

### 问题6｜高｜性能覆盖｜基准轨迹未随仓提供，导致扫描启动即失败
**问题说明**：六类扫描应从仓内冻结轨迹复现，不能在每次运行时依赖仓外归档副本。`ceva_bench_baseline.yaml` 指向 `genesim/traces/ceva_bench_64r_in128_out256.json`，该文件当前不存在。本次实际执行仓内原始配置的 Qwen3 dry-run，在装载配置时抛出 `FileNotFoundError`，尚未进入候选枚举；已有成功日志则明确显示读取的是 `/data2/jgfeng_data2/ywci/evidence-archive/20261205/` 下的归档轨迹。因此 `run_ceva_bench.sh baseline qwen3-32b` 的仓内默认路径当前不可执行，这不是单纯的扫描结果缺失。  
**根本原因**：扫描入口虽然增加了模型覆盖参数，但其共同基准输入没有随三仓改动闭合，验证时使用仓外配置副本掩盖了默认入口故障。现有 shell 测试用假 Python 记录命令，不会加载真实轨迹。  
**涉及文件**：`examples/tune/ceva_bench_baseline.yaml:11-13` 定义 64 请求饱和负载的轨迹路径；`tune/config.py:532-568` 的 `_parse_model()` 负责在调优前检查轨迹存在性；`/data2/jgfeng_data2/ywci/tmp/qwen3-loop-r01-fix/real-ceva-bench-qwen-dryrun-pp8.log:1-8` 记录成功运行实际使用归档副本；`tests/test_run_ceva_bench.py:104-142` 未执行真实配置加载。  
**修改思路**：按设计把冻结基准轨迹及必要单请求轨迹恢复到 genesim 仓内并记录内容摘要，所有扫描配置引用同一份受版本管理的输入。增加不依赖仓外副本的真实 dry-run，分别验证 Llama 默认行为和 Qwen3 合法候选，文件缺失时测试必须失败。  

### 问题7｜高｜性能覆盖｜切分扫描仅有两个点，导致维度验收不成立
**问题说明**：性能需求要求每个扫描维度至少三个有效数据点。Qwen3 的 phase 策略清单只保留 pp32 基线与 pp16，代码和测试还明确把这一状态固定为预期；pp64 是 64 台 DPU 上合法且不同于前两者的切分，却没有进入任务清单。厂商数据齐备后执行 `run_phase_bench.sh strategy qwen3-32b` 仍只会得到一个新增策略点，加基线也只有两个，无法满足切分维度验收。  
**根本原因**：修复把容量不合法的泳道直接删除，却没有用合法的 pp64 补足实验矩阵。`test_qwen_all_keeps_only_legal_strategy_lanes` 只检查非法项被删除，没有检查需求规定的最小有效点数。  
**涉及文件**：`scripts/run_phase_bench.sh:78-145` 的 `run_strategy()` 负责单条策略运行，`:181-189` 负责 Qwen3 的全部任务清单；`tests/test_run_phase_bench.py:149-178` 固定断言只运行 pp32 与 pp16；`docs/request-ceva-perf-bottleneck-20261121.md:29-31` 规定每维至少三个有效点，`docs/request-qwen3-32b-20261208.md:54-56` 给出 pp64 的合法性依据。  
**修改思路**：为 pp64 增加合法策略配置、对应厂商 phase 数据文件名和独立输出目录，并与 pp32、pp16 一起进入任务清单；不能用重复运行同一策略凑点。测试同时断言非法策略被提前拒绝、至少三个不同合法策略进入矩阵，真实收尾时逐点核对结果与运行清单。  

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 差距或外部阻塞 |
|----------------|------|------|----------------|
| G1 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 基础全流程 | 已完成 | 既有两次 10 请求仿真与 64 个本地分片形状编译记录，本轮真权重 9 项通过 | 本轮未重跑小时级基础全流程，结论复用既有证据 |
| G2 同时兼容两个模型并覆盖既有功能与性能评估 | 部分完成 | 模型装载、KV 几何、P1/P3 文件身份和扫描参数已有代码与测试 | 问题 1 至 7，且两项点名功能均没有 Qwen3 端到端结果 |
| Qwen3 numpy 功能仿真 | 已完成 | `qwen3-real-tests.log` 记录 9 通过、0 失败 | 本轮未重跑真权重测试 |
| Qwen3 基础 genesim 性能评估 | 已完成 | 既有 `summary.json` 记录 10 请求完成、容量通过，结果属于模型预测值 | 本轮未重跑，不包含厂商 phase 或设备校正 |
| `ceva-perf-bottleneck` 支持 Qwen3-32B | 未完成 | 顺序参数已接线，pp8 dry-run 仅在仓外轨迹副本下通过 | 仓内轨迹缺失，六类扫描未执行；并行、汇总和反推仍有高级问题 |
| `phase-op-eval` 支持 Qwen3-32B | 未完成 | P1/P3 文件名与 IR 已按模型派生，prefill@256 两次 Registry 通过 | decode@1024 两次失败，没有同源 phase 数据、映射结果和 genesim phase 仿真 |
| Qwen3 A/B 对照 | 未完成 | 打桩测试证明会发起两次仿真且输出隔离 | 真实两次仿真未执行，当前全局硬件配置与本地不同 |
| Llama2 7B 不回归 | 已完成 | 既有最终日志记录 48 通过、快速回归 2821 通过、0 失败 | 本轮未重跑小时级回归 |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 三仓提交与工作区 | 本次实际验证 | 图编译器 `ddb824a` 加当前工作区改动；genesim `8b0810c` 加 7 个修改文件和 1 个新增配置；FlagTree `a53187033` 工作区干净 | 本轮 `git status`、`git diff`、`git rev-parse` |
| 五项问题聚焦测试 | 复用已有验证 | 439 通过、0 失败，90.58 秒 | `final-five-problems.log`，与本轮检查的是同一工作区代码 |
| 扫描、汇总与 roofline 短测试 | 本次实际验证 | 60 通过、0 失败，4.24 秒 | 当前图编译器，激活项目环境，使用 `--noconftest -p no:cacheprovider`，未重写既有测试报告 |
| 两个扫描脚本语法 | 本次实际验证 | `bash -n` 均通过 | 当前 `run_ceva_bench.sh` 与 `run_phase_bench.sh` |
| Qwen3 roofline 手推探针 | 本次实际验证 | 实现按 head_dim 80 算得 KV 163,840 字节，正确值为 262,144；参数量也与真实值不符 | 直接调用当前两个函数，输入真实 Qwen3 config，不读写模型权重 |
| A/B 生效配置比较 | 本次实际验证 | 本地 `CEVA-NPM`、8 设备、1.3333 ns；全局 `HBM-PIM`、16 设备、0.63 ns，部署位置也不同 | genesim `.venv` 中直接用 `GeneSimConfig` 加载当前两份配置，仅执行装载与读值 |
| 扫描目录与汇总器枚举 | 本次实际验证 | `ceva_sweep_bandwidth` 存在但不在 `sweep-*` 枚举结果中 | 临时目录只读探针，目录已自动清理 |
| 仓内原始配置的 Qwen3 dry-run | 本次实际验证 | 退出码 1，`FileNotFoundError` 指向缺失的 64 请求轨迹 | 当前 `examples/tune/ceva_bench_baseline.yaml`，临时输出目录已清理 |
| Qwen3 真权重、Llama2 与快速回归 | 复用已有验证 | 9 通过、48 通过、2821 通过，均为 0 失败；快速回归另有 9 跳过 | `qwen3-real-tests.log`、`llama2-tests.log`、`quick-regression-final.log` |
| 真实第 0 层厂商编译 | 复用已有验证 | prefill@256 两次通过；decode@1024 两次失败，历史可过的 decode@256 对照本次也失败 | `real-vendor-qwen-l0.log`、`real-vendor-qwen-l0-repeat.log`；本轮未重跑厂商编译，失败根因尚不能归于本仓代码 |
| phase 数据、六类扫描与 A/B 仿真 | 仅核对实现但未执行 | 没有 Qwen3 phase 数据与设备校正，没有六类扫描结果，也没有真实 A/B 两次仿真 | 当前代码、实施文档与已检查产物；本轮遵照要求未执行小时级任务 |

　　本轮没有重跑真实 32B 功能测试、Llama2 全量、基础全流程或厂商编译，相关结论复用落盘日志。短测试证明现有断言本身通过，同时也证明它们没有覆盖本报告列出的跨入口与跨配置问题；真实 decode 失败保持为未完成验收，不被包装成已修代码缺陷。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
|------|----------|--------------|
| G1 与 G2 | 需求文档的两条核心目标编号 | 三、核心目标完成情况 |
| CEVA | 厂商硬件平台及其编译、仿真工具 | 一、评审概述 |
| phase | 厂商编译结果中的细粒度执行阶段，本报告指其实测代价通道 | 一、评审概述 |
| P1 与 P3 | phase 链路中的图包导出、代价采集与映射步骤 | 一、评审概述 |
| IR | 描述模型算子、形状与成本的中间表示文件 | 一、五项复核表 |
| KV 头与查询头 | 注意力中分别来自键值与查询的头，多个查询头可共享一个 KV 头 | 一、五项复核表 |
| head_dim | 每个注意力头的向量长度 | 二、问题3 |
| roofline | 用字节量、算力和硬件上限估算性能条件的分析方法 | 二、问题3 |
| A/B 对照 | 比较本地分片形状与模型级全局形状两次仿真的方法 | 一、评审概述 |
| CEVA-NPM 与 HBM-PIM | 两种不同的模拟设备类型，混用会使对照失去意义 | 二、问题2 |
| PIM 设备 | 在存储单元附近执行计算的设备 | 二、问题2 |
| Engine | CEVA 核内执行矩阵等计算的单位 | 二、问题2 |
| pp 与 tp | 分别表示流水并行段数与段内张量并行宽度 | 二、问题7 |
| dry-run | 只检查配置和候选，不真正编译或仿真的运行方式 | 二、问题6 |
| 运行清单 | 记录仿真输入、配置、工具和文件摘要的 JSON 文件 | 二、问题2 |
| 模型预测值 | 由仿真代价模型算出的结果，不是硬件实测值 | 三、核心目标完成情况 |
| 本次实际验证 | 本轮亲自执行并记录结果的检查 | 四、验证边界 |
| 复用已有验证 | 核对既有日志和代码基线后继续采用的证据 | 四、验证边界 |

**严重问题 0 个；高级问题 7 个。核心目标剩余差距：Qwen3 decode@1024 厂商编译仍失败，尚未取得同源 phase 数据与设备校正，六类扫描、phase 仿真和有效 A/B 对照均未完成。**

# 代码评审报告：Qwen3-32B 全流程与两项性能评估功能适配
> 文档编号：review-qwen3-32b-loop-r01-20261217  
> 创建日期：2026-12-17  
> 关联需求文档：request-qwen3-32b-20261208、request-ceva-perf-bottleneck-20261121、request-phase-op-eval-20261125  
> 关联设计文档：design-qwen3-32b-20261208、design-ceva-perf-bottleneck-20261121、design-phase-op-eval-20261125  
> 关联实施文档：implement-qwen3-32b-20261208  

## 一、评审概述

　　这次改动要让同一套工具既能处理 Llama2 7B，也能处理 Qwen3-32B，完成模型翻译、设备程序生成和运行速度估算。本轮还明确检查两项既有能力，即比较不同硬件参数对速度的影响，以及使用厂商提供的细粒度耗时做估算，对应三份需求文档。

　　评审覆盖图编译器提交 `ddb824a` 及其文档改动、模拟器提交 `8b0810c` 及 7 个未提交文件、FlagTree 当前提交 `a53187033`。基础 Qwen3 全流程已有真实产物支撑，但 `ceva-perf-bottleneck` 与 `phase-op-eval` 仍固定使用 Llama2 的模型、文件或校正数据。本轮发现严重问题 2 个、高级问题 2 个、中等问题 1 个，G1 的基础流程已完成，G2 仅部分完成，两项点名功能均未完成。

　　历史设计中的 U1、U2 曾把厂商链路和扩展能力留待确认，历史技术文档随后写下了 G2 已完成。本轮按调用方明确给出的目标验收，因此这些历史声明不能替代两项功能的代码与结果证据。FlagTree 当前工作区干净，当前分支没有 Qwen3 适配提交；全历史检索到的 `cda422955` 是路由归一化通用改动，不是本需求的 Qwen3-32B 稠密模型适配。本次在当前安装环境重编 64 个 Qwen3 本地分片形状全部通过，说明基础算子编译能力可用。

| 语义族 | 上轮遗留 | 本轮新变体 | 累计复发次数 | 本轮是否给出完备入口清单 |
|--------|----------|------------|--------------|--------------------------|
| 模型语义 | 1 个 | 无 | 2 | 是 |
| 模型身份 | 2 个 | 无 | 2 | 是 |
| CEVA 几何 | 1 个 | 无 | 2 | 是 |
| 性能覆盖 | 1 个 | 无 | 2 | 是 |
| 容量校验 | 无 | 无 | 2 | 不适用 |
| 配置残留 | 无 | 无 | 1 | 不适用 |

## 二、修改建议

### 问题1｜严重｜模型语义｜调优器错装Qwen模型，导致性能语义失真
**问题说明**：`ceva-perf-bottleneck` 要求 Qwen3 扫描保留分组查询注意力和逐头归一化，模型结构应由配置文件决定。实际 `_load_model()` 负责给调优与性能扫描装载权重，却固定调用 `LlamaForCausalLM.from_pretrained()`。本次用带完整权重的小 Qwen3 模型实测，该函数无异常返回 `LlamaForCausalLM`，配置仍显示 `model_type=qwen3`，但注意力层没有 `q_norm`。因此，`scripts/run_ceva_bench.sh` 与 `scripts/run_phase_bench.sh` 进入调优装载后，会把 Qwen3 静默改成缺少逐头归一化的 Llama，后续编译与性能数据不再描述原模型。  
**根本原因**：模型装载存在两条并行实现，基础全流程已经复用按架构选类的 `load_causal_lm()`，调优器仍保留固定类名。`tune/config.py` 与 `tune/inputs.py` 在模型目录缺省时也固定选择 Llama2。相同假设还存在于容量表脚本，现有测试没有覆盖 Qwen3 经这些入口装载后的模型类型和逐头归一化是否保留。  
**涉及文件**：`tune/steps.py:1156-1168` 的 `_load_model()` 负责装载并缓存调优模型；`runtime/compile.py:97-112` 的 `load_causal_lm()` 负责按配置架构选择模型类，是应复用的现有入口；`tune/config.py:499-509` 与 `tune/inputs.py:68-76` 负责解析调优输入并在缺省时选 Llama2；`scripts/phase_capacity_table.py:50-56` 负责容量表模型装载，同样固定使用 Llama2；`scripts/run_ceva_bench.sh:10-18`、`scripts/run_phase_bench.sh:13-21` 是两类扫描进入调优器的入口。  
**修改思路**：让调优器和容量表统一复用 `load_causal_lm()`，删除固定模型类的装载实现，并以模型名统一管理默认目录。增加带完整小 Qwen3 权重的回归用例，断言返回类型为 `Qwen3ForCausalLM`、`q_norm` 与 `k_norm` 均存在，导出图也包含两条逐头归一化链；对两个扫描入口和容量表分别增加 Qwen3 入口测试，防止只修直接调用点。  

### 问题2｜严重｜模型身份｜phase固定Llama产物，导致Qwen流程中断
**问题说明**：`phase-op-eval` 要求图包、厂商 phase 数据、原始算子映射和 genesim 仿真针对同一个模型。实际 P1 的 `_phase_export_bundle()` 负责导出厂商图包，却不传当前模型，`export_gml.py` 固定装载 Llama2；P3 的 `_phase_export_costs()` 负责生成 phase 代价文件，又使用固定常量 `_PIMIR_IR_NAME` 和固定输出名。本次在 `_ACTIVE_STEM=qwen3_32b` 下截获命令，P1 没有模型参数，P3 输入仍是 `llama2_7b_pimir.ir`，输出仍是 `llama2_7b_vendor_phase.json`。真实 Qwen3 工作目录只有 `qwen3_32b_pimir.ir`，所以 `--model qwen3-32b --cost-source phase` 会导出错误模型，或因输入不存在而失败。  
**根本原因**：模型名只接入基础全流程，phase 的 P1、P3 绕过 `_ACTIVE_STEM` 与 `_pimir_ir_name()`。同类入口 `run_ceva()` 也直接调用固定模型的图导出，`main()` 的 CEVA 分支没有把 `--model` 变成下游输入。`TestModelSwitch` 只检查基础路径，未覆盖 phase 和 CEVA 分支。当前 `genesim/models` 与图编译器 `test-results` 中没有 Qwen3 phase 产物，不能形成同源证据链。  
**涉及文件**：`scripts/run_full_pipeline.py:1442-1450` 的 `_phase_export_bundle()` 负责 P1 图包导出；同文件 `1486-1503` 的 `_phase_export_costs()` 负责 P3 代价采集与映射；同文件 `1951-2004` 的 `run_ceva()` 负责直接 CEVA 流程，`2614-2645` 负责该分支的入口分派；`scripts/export_gml.py:58-73` 的 `_load_model()` 负责厂商图导出的模型装载；`tests/test_run_full_pipeline_phase.py:942-1104` 的 `TestModelSwitch` 负责模型切换验证，但未覆盖这些分支。  
**修改思路**：把当前模型作为 P1、P2、P3 和直接 CEVA 流程的统一输入，厂商图导出复用 `load_causal_lm()`，P3 改调 `_pimir_ir_name()` 并按 `_ACTIVE_STEM` 命名输出。图包、分析器数据、映射表和运行清单必须绑定同一 Qwen3 内容身份。增加只存在 Qwen3 精化 IR 的端到端测试，覆盖现场厂商编译与冻结重放两个入口，并断言全过程不读取、不生成 Llama2 文件；最终以真实 Qwen3 的 phase 映射零未映射项和 genesim 完成请求数验收。  

### 问题3｜高｜CEVA几何｜KV尺寸按查询头计算，导致容量布局失真
**问题说明**：Qwen3-32B 有 64 个查询头和 8 个 KV 头，KV 缓存尺寸必须按 8 个 KV 头计算。实际 `CompileSlots.from_config()` 负责生成厂商编译尺寸，却把 `num_attention_heads` 写入唯一的 `heads` 字段，`kv_cache_elems`、`kv_index_elems` 与 `kv_new_elems` 全部用它计算。本次以 `head_dim=128`、`max_seq=1024` 实测，`kv_cache_elems` 返回 8,388,608，按 KV 头计算的正确值是 1,048,576，放大 8 倍。仅修正模型装载和文件名仍会留下错误的厂商缓存布局。  
**根本原因**：同一个 `heads` 同时承担查询头与 KV 头两种语义，Llama2 两者相等时不会暴露，Qwen3 的 8 比 1 分组使假设失效。本次改动只把 `head_dim` 改为读配置，没有拆分头数语义；现有 Qwen3 小配置测试只核对 `head_dim`，没有核对 KV 头数和三个缓存尺寸。  
**涉及文件**：`contracts/compile_slots.py:31-52` 的 `from_config()` 与三个 KV 属性负责生成厂商编译形状和缓存尺寸；`gml_bridge/ceva.py:334-370` 负责按这些尺寸描述注意力缓存，`1390` 负责从模型配置创建编译尺寸；`tests/test_qwen3_small.py:369-382` 负责检查配置结构参数，目前缺少 KV 头数断言。  
**修改思路**：在编译尺寸中分别记录查询头数与 KV 头数，KV 缓存、索引和新增 KV 元素统一读取 KV 头数，查询计算继续读取查询头数。同步审查 CEVA 的分组查询映射和逐头归一化表达，增加 64 查询头、8 KV 头的精确字节断言，并用一层 Qwen3 厂商图核对形状、缓存布局与盘上数据一致。  

### 问题4｜高｜性能覆盖｜性能扫描仍绑定Llama，导致Qwen评测缺失
**问题说明**：`ceva-perf-bottleneck` 的既有支持面包括带宽、时钟、DDR、切分、通信与精度敏感性扫描，每个维度至少需要三个有效数据点及完整落盘结果。实际两个扫描脚本没有模型参数，调优配置缺省选择 Llama2，phase 配置引用 Llama2 的厂商代价文件和设备校正数据，容量表也固定装载 Llama2。`phase_bench_baseline.yaml` 中的设备校正系数绑定 Llama2 形状和厂商数据摘要，不能作为 Qwen3 的校正依据。当前配置目录没有 Qwen3 扫描配置，结果目录也没有 Qwen3 扫描产物，因此即使修复问题1，仍不能判定这项功能已经支持。  
**根本原因**：模型适配止于基础图编译与基础 genesim 流程，性能扫描的模型目录、合法策略、厂商校正数据、phase 输入和输出目录没有形成一套 Qwen3 配置。测试集合没有 Qwen3 与调优、phase 或 CEVA 组合的用例，历史文档中的范围排除又使这项缺失未进入收尾验收。  
**涉及文件**：`examples/tune/phase_bench_baseline.yaml:6-8,73-114` 定义性能基准的模型输入、phase 代价文件和设备校正数据；`scripts/run_phase_bench.sh:53-81` 负责选择并生成各策略的 phase 文件，文件名固定为 Llama2；`scripts/phase_capacity_table.py:50-56` 负责容量表模型装载；`scripts/run_ceva_bench.sh:10-18` 与 `scripts/run_phase_bench.sh:13-21` 负责扫描入口；`tune/config.py:499-509` 与 `tune/inputs.py:68-76` 负责缺省模型输入。  
**修改思路**：以模型名统一管理扫描输入、合法切分、厂商数据和输出目录，Qwen3 使用通过容量校验的策略，并重新取得与 Qwen3 同源的厂商 phase 数据及设备校正依据。随后执行六类扫描，每类至少三个有效点，逐点保存 `summary.json`、`communication_metrics.json`、`memory_metrics.json`、`pim_capacity_metrics.json` 与运行清单，最后重算汇总表和瓶颈结论。补一组小配置冒烟与一组真实 Qwen3 收尾证据，报告数字逐点回查落盘 JSON。  

### 问题5｜中｜模型身份｜AB配置仍用Llama名称，导致对照未执行
**问题说明**：既有 A/B 对照用于比较本地分片形状与模型级全局形状，Qwen3 也应有对应能力。实际 Qwen3 主流程仍拼接 `sim_llama2_7b_pp_tp8pp8_ab_global.yaml`，该文件不存在，代码打印“跳过 A/B”后结束对照。触发路径为 `--model qwen3-32b --num-stages 8 --ab-compare`，当前表现为功能未执行而非错误数值，因此列为中。  
**根本原因**：A/B 配置名没有使用 `_ACTIVE_STEM`，同时缺少 Qwen3 推荐策略对应的全局成本配置。模型切换测试未覆盖 `--ab-compare`，使跳过行为没有进入验收。  
**涉及文件**：`scripts/run_full_pipeline.py:2827-2843` 负责选择 A/B 配置、执行全局对照并计算比值；`genesim/conf/` 负责保存各模型的场景配置，当前没有 Qwen3 推荐策略对应的 A/B 文件。  
**修改思路**：按当前模型派生 A/B 配置名并补齐 Qwen3 的全局成本输入，配置缺失时明确报告该功能未支持。增加 Qwen3 `--ab-compare` 测试，断言实际执行两次仿真、输入均属于 Qwen3 且产物互不覆盖，不能用“跳过”作为通过。  

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 差距或外部阻塞 |
|----------------|------|------|----------------|
| G1 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 基础全流程 | 已完成 | 历史全流程产物记录 10 个请求、吞吐 1.380 tokens/s；独立入口记录 10 个请求、吞吐 1.441 tokens/s。本次核对两份运行清单，精化 IR、放置结果和请求轨迹的当前文件摘要均与记录一致；当前 64 个本地分片形状实编通过 | 两条 10 请求流程未在本轮重跑，结果属于复用已有验证；两份清单的 `vendor_phase_file` 都为空，证明的是基础推算路径 |
| G2 同时兼容两个模型并覆盖既有功能与性能评估 | 部分完成 | Qwen3 真模型用例历史记录 9 项通过，基础 genesim 已有结果，Llama2 全量历史记录 48 项通过 | 问题1至5未解决；两项点名功能没有 Qwen3 端到端结果，A/B 对照未执行 |
| Qwen3 numpy 功能仿真 | 已完成 | `test-results/pytest-qwen3_32b-20261210_r03.md` 记录 9 项通过、0 失败，包含全模型打分、贪心解码、KV 区、内存和逐头归一化反向对照 | 本轮新增的小配置对拍执行被会话终止，没有最终结果，不作为新增通过证据 |
| Qwen3 基础 genesim 性能评估 | 已完成 | 两份 `summary.json` 均记录 `completed_requests=10`、`pim_capacity_fits=true`、`result_maturity=model_prediction`；吞吐分别为 1.380 与 1.441 tokens/s | 数字是模型预测值，未形成 Qwen3 厂商设备校正；本轮未重跑小时级仿真 |
| `ceva-perf-bottleneck` 支持 Qwen3-32B | 未完成 | 本次复现调优器把 Qwen3 装载成缺少 `q_norm` 的 Llama；当前没有 Qwen3 扫描配置与结果 | 先修模型装载和 KV 几何，再准备 Qwen3 厂商校正数据，完成六类扫描、逐点落盘与汇总报告 |
| `phase-op-eval` 支持 Qwen3-32B | 未完成 | 本次截获的 P3 命令仍读 Llama2 精化 IR，P1 仍固定导出 Llama2；没有 Qwen3 phase 产物 | 先贯通 Qwen3 同源厂商图、双阶段 phase 数据和映射，再运行 genesim 厂商代价通道并保存逐算子溯源证据 |
| Llama2 7B 不回归 | 已完成 | 历史全量报告记录 48 通过、0 失败；快速回归历史报告记录 2786 通过、0 失败、9 跳过 | 本轮未重跑 Llama2 全量 |
| FlagTree 编译 Qwen3 本地分片 | 已完成 | 本次实际执行 `test_all_local_shard_shapes_compile`，1 项通过，内部 64 个形状全部生成 pim mlir | 当前安装包版本为 `0.6.0+gitbf4504c7`，源码 HEAD 为 `a53187033`；结论适用于该安装环境 |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 小 Qwen3 经 `tune/steps.py::_load_model()` 装载 | 本次实际验证 | 返回 `LlamaForCausalLM`，`model_type=qwen3`，`has_q_norm=False`，无异常 | 当前图编译器 `ddb824a` 加文档工作区改动；临时小模型含完整权重，运行在 `paths.json` 指定环境 |
| Qwen3 的 P1 与 P3 命令构造 | 本次实际验证 | P1 无模型参数；P3 输入 `llama2_7b_pimir.ir`，输出 `llama2_7b_vendor_phase.json` | 当前 `scripts/run_full_pipeline.py`，设置 `_ACTIVE_STEM=qwen3_32b` 后仅截获命令，未执行厂商编译 |
| `CompileSlots.from_config()` 的 KV 尺寸 | 本次实际验证 | 返回 8,388,608，正确值 1,048,576，放大 8 倍 | 当前 `contracts/compile_slots.py`，64 查询头、8 KV 头、`head_dim=128`、`max_seq=1024` |
| 模拟器容量与配置测试 | 本次实际验证 | `test_export_fixed_pu_mapping.py` 35 项通过，`test_config_loader.py` 149 项通过 | 当前模拟器 `8b0810c` 加 7 个未提交文件，使用仓内 `.venv`；单段 Qwen3 权重合计 65,524,246,528 字节，8 段预检返回 9,357,408,256 字节 |
| FlagTree 64 个 Qwen3 本地分片形状 | 本次实际验证 | pytest 1 项通过，22.66 秒，64 个形状全部编译并产出非空 pim mlir | 当前图编译器测试，临时算子缓存；安装包 `0.6.0+gitbf4504c7`，实际调用安装目录的 `triton-opt` |
| Qwen3 全量产物身份 | 本次实际验证 | 两份运行清单中的精化 IR、放置结果、请求轨迹各三项，当前源文件摘要全部与清单一致 | `genesim/results/qwen3_32b/run_manifest.json` 与 `test-results/full-pipeline-qwen3-32b/work/results/run_manifest.json` |
| Qwen3 phase 与性能扫描产物检索 | 本次实际验证 | 未找到 Qwen3 phase 文件或 Qwen3 扫描结果 | 当前 `genesim/models`、图编译器 `test-results` 与 `examples/tune`；结论限于这些已检查目录 |
| Qwen3 基础全流程与独立入口 | 复用已有验证 | 10 请求完成，吞吐分别 1.380 与 1.441 tokens/s，容量检查通过 | 两份 `summary.json` 与运行清单；执行为历史结果，本轮只复核文件与摘要 |
| Qwen3 真模型与 Llama2 回归 | 复用已有验证 | Qwen3 真模型 9 通过、0 失败；Llama2 全量 48 通过、0 失败；快速回归 2786 通过、9 跳过 | `pytest-qwen3_32b-20261210_r03.md`、`pytest-llama2_7b-20261210_r03.md`、`pytest-quick-not-llama2_7b-20261214_r04.md` |
| Qwen3 小配置数值对拍补跑 | 未完成 | 进程被会话终止，没有最终退出码与完整汇总，不计入通过证据 | 当前图编译器，临时算子缓存；报告不引用其部分输出 |
| A/B 对照与真实厂商 Qwen3 链路 | 仅核对实现但未执行 | 未执行两次 A/B 仿真，也未执行 Qwen3 厂商编译、phase 采集或厂商代价仿真 | 当前代码与产物检索；相应目标不能据代码存在或历史 Llama2 结果判为完成 |
| 三仓提交与工作区状态 | 本次实际验证 | 图编译器 HEAD `ddb824a`，只有文档改动；模拟器 HEAD `8b0810c`，7 个未提交文件；FlagTree HEAD `a53187033`，工作区干净 | 本轮 `git status`、`git diff`、`git log`；FlagTree 当前分支没有 Qwen3 适配提交 |

　　本轮没有重跑小时级全流程、真实 32B 功能用例和 Llama2 全量，相关结论复用落盘报告，并用当前文件摘要核对基础仿真输入。历史技术文档关于 G2 全部完成的声明属于历史结论，当前代码事实和本次复现仅支持基础流程完成。操作示例与命令截获只证明参数构造和可达失败路径，不作为厂商编译或仿真已经运行的证据。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
|------|----------|--------------|
| G1 与 G2 | 需求文档的两条核心目标编号 | 一、评审概述 |
| 图编译器 | 把模型翻译成计算图并决定数据如何切分的程序，即 flagos-pim-compiler | 一、评审概述 |
| 模拟器 | 估算模型运行时间和资源占用的程序，即 genesim | 一、评审概述 |
| FlagTree | 把本地矩阵形状编译成设备程序的算子编译器 | 一、评审概述 |
| 语义族 | 按同一根因归类的一组问题，用于跨轮跟踪 | 一、评审概述 |
| phase | 厂商编译结果中的细粒度执行阶段，本报告特指其实测代价通道 | 一、评审概述 |
| CEVA | 厂商硬件平台及其配套编译、仿真工具 | 二、问题2 |
| P1、P2、P3 | phase 链路中的图包导出、厂商编译、代价采集与映射三步 | 二、问题2 |
| IR | 描述模型算子、形状与成本的中间表示文件 | 二、问题2 |
| pim mlir | 描述存算一体设备操作的中间表示 | 三、核心目标完成情况 |
| 查询头与 KV 头 | 注意力中分别来自查询与键值的头，多个查询头可共享一个 KV 头 | 二、问题3 |
| q_norm 与 k_norm | Qwen3 每层对查询头和键头分别做的归一化 | 二、问题1 |
| `CompileSlots` | 生成 CEVA 编译所需形状与缓存尺寸的数据结构 | 二、问题3 |
| 调优器 | 自动尝试不同切分和硬件参数并比较结果的程序，代码位于 `tune/` | 二、问题1 |
| 设备校正 | 用厂商设备数据校准模拟器性能参数的过程 | 二、问题4 |
| A/B 对照 | 比较本地分片形状与模型级全局形状两次仿真结果的方法 | 二、问题5 |
| 运行清单 | 记录一次仿真输入、配置、工具与文件摘要的 JSON 文件 | 三、核心目标完成情况 |
| 模型预测值 | 由仿真代价模型算出的结果，不是硬件实测值 | 三、核心目标完成情况 |
| 本次实际验证 | 评审期间亲自执行并记录结果的检查 | 四、验证边界 |
| 复用已有验证 | 核对既有报告与代码基线后继续采用的证据 | 四、验证边界 |

**严重问题 2 个；高级问题 2 个。**
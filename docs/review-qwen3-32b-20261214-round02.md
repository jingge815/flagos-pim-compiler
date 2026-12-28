# 代码评审报告：Qwen3-32B 稠密模型的全流程适配
> 文档编号：review-qwen3-32b-20261214-round02  
> 创建日期：2026-12-14  
> 关联需求文档：request-qwen3-32b-20261208  
> 关联设计文档：design-qwen3-32b-20261208  
> 关联实施文档：implement-qwen3-32b-20261208  

## 一、评审概述

　　这次改动让一套把大模型翻译成设备程序并估算运行速度的工具，从只处理 Llama2 7B 扩展到也处理 Qwen3-32B。基础翻译和设备程序生成已经跑通，但这次点名检查的两项既有能力仍只会处理旧模型：一项会错误装载新模型，另一项仍读取旧模型的性能数据，对应需求文档是 request-qwen3-32b-20261208。

　　评审覆盖图编译器提交 `ce24616..ddb824a`、模拟器提交 `20f4334..8b0810c` 及两仓当前未提交改动，FlagTree 的 `a53187033` 没有本需求的新改动。按用户本轮明确要求，`ceva-perf-bottleneck` 与 `phase-op-eval` 均为 G2 必验范围，不能沿用 U2 的排除约定。本轮发现严重问题 2 个、高问题 2 个、中问题 1 个。G1 已完成，G2 部分完成但未通过验收，Llama2 兼容性已有通过证据。

| 语义族 | 上轮遗留 | 本轮新变体 | 累计复发次数 | 本轮是否给出完备入口清单 |
|--------|----------|------------|--------------|--------------------------|
| 模型语义 | 无 | 1 个 | 1 | 是 |
| 模型身份 | 无 | 2 个 | 1 | 是 |
| CEVA 几何 | 无 | 1 个 | 1 | 是 |
| 性能覆盖 | 无 | 1 个 | 1 | 是 |
| 容量校验 | 无 | 无 | 2 | 不适用 |
| 配置残留 | 无 | 无 | 1 | 不适用 |
| 放置契约 | 无 | 无 | 3 | 不适用 |
| 并行分组 | 无 | 无 | 3 | 不适用 |
| 桩与死码 | 无 | 无 | 2 | 不适用 |
| 验收断言 | 无 | 无 | 2 | 不适用 |
| 测试隔离 | 无 | 无 | 1 | 不适用 |
| 文档证据 | 无 | 无 | 1 | 不适用 |

## 二、修改建议

### 问题1｜严重｜模型语义｜调优器错用Llama装载，导致模型语义错误
**问题说明**：G2 要求 `ceva-perf-bottleneck` 支持 Qwen3-32B，模型装载必须保留逐头归一化和分组查询注意力。实际 `_load_model()` 负责给调优与性能扫描装载权重，却固定调用 `LlamaForCausalLM.from_pretrained()`。本轮用带完整权重的小 Qwen3 模型实测，该函数无异常返回 `LlamaForCausalLM`，配置仍写着 `model_type=qwen3`，但注意力层没有 `q_norm`。这条调用链会把 Qwen3 静默改成缺少逐头归一化的 Llama，后续编译与性能数据都不再描述原模型。  
**根本原因**：调优输入只有模型目录，没有把模型架构选择接到本次新增的 `load_causal_lm()`，而是保留了单一模型时代的固定类名。`tune/config.py` 与 `tune/inputs.py` 的默认目录、76 份调优配置中的旧模型输入共同放大了这一假设；现有测试没有覆盖 Qwen3 经过调优器装载后的模型类型和逐头归一化是否存在。  
**涉及文件**：`tune/steps.py:1156-1168` 的 `_load_model()` 负责装载并缓存调优模型；`runtime/compile.py` 的 `load_causal_lm()` 负责按配置架构选择模型类，是本次已实现的复用入口；`tune/config.py:499-509` 和 `tune/inputs.py:68-76` 负责解析调优模型目录，默认仍取 Llama2；`scripts/run_ceva_bench.sh:10-18` 与 `scripts/run_phase_bench.sh:13-21` 负责启动两类性能扫描，都会进入上述装载路径。  
**修改思路**：让调优器统一复用 `load_causal_lm()`，以配置中的架构决定模型类，并校验返回对象与配置一致。增加带完整小 Qwen3 权重的回归用例，断言类型为 `Qwen3ForCausalLM`、`q_norm` 与 `k_norm` 均存在，再检查导出图包含两条逐头归一化链；对 `run_ceva_bench.sh` 与 `run_phase_bench.sh` 各增加一个 Qwen3 入口测试，避免只修直接调用点。  

### 问题2｜严重｜模型身份｜phase读写Llama产物，导致Qwen流程中断
**问题说明**：`phase-op-eval` 要求图编译、厂商 phase 数据采集、原始算子映射与 genesim 仿真都针对同一个 Qwen3 模型。实际 P1 的 `_phase_export_bundle()` 不传当前模型，`export_gml.py` 固定装载 Llama2；P3 的 `_phase_export_costs()` 又使用固定常量 `_PIMIR_IR_NAME`，输出文件也固定带 `llama2_7b`。本轮在 `_ACTIVE_STEM=qwen3_32b` 下截获 P3 命令，输入仍是 `llama2_7b_pimir.ir`，输出仍是 `llama2_7b_vendor_phase.json`。真实 Qwen3 工作目录只有 `qwen3_32b_pimir.ir`，所以 `--model qwen3-32b --cost-source phase` 会导出错误模型或因输入不存在而失败。  
**根本原因**：模型名只接入了基础全流程，phase 的 P1、P3 仍绕过 `_ACTIVE_STEM` 与 `_pimir_ir_name()`。`TestModelSwitch` 只检查基础路径的文件名和目录，没有覆盖 `--cost-source phase`，因此 5 项测试通过也无法发现该问题。当前 `genesim/models` 与 `test-results` 中均未找到 Qwen3 的 phase 产物。  
**涉及文件**：`scripts/run_full_pipeline.py:1442-1450` 的 `_phase_export_bundle()` 负责导出厂商图包；同文件 `1486-1503` 的 `_phase_export_costs()` 负责生成 phase 代价文件；`scripts/export_gml.py:58-73` 的 `_load_model()` 负责厂商图导出的模型装载；`tests/test_run_full_pipeline_phase.py:942-1104` 的 `TestModelSwitch` 负责验证模型切换，但缺少 phase 分支。  
**修改思路**：把当前模型作为 P1、P2、P3 的统一输入，厂商图导出复用 `load_causal_lm()`，P3 改调 `_pimir_ir_name()` 并按 `_ACTIVE_STEM` 命名输出。厂商图包、分析器数据、映射表和运行清单必须绑定同一 Qwen3 内容身份。增加只存在 Qwen3 精化 IR 的端到端测试，覆盖现场厂商编译与冻结重放两个入口，并断言全过程不读取、不生成 Llama2 文件；最终以真实 Qwen3 的 phase 映射零缺项和 genesim 完成请求数验收。  

### 问题3｜高｜CEVA几何｜KV尺寸按查询头计算，导致容量布局失真
**问题说明**：需求 R1 要求结构参数由配置驱动，点名支持的 CEVA 路径也必须遵守分组查询注意力几何。实际 `CompileSlots.from_config()` 把 `num_attention_heads` 写入唯一的 `heads` 字段，`kv_cache_elems`、`kv_index_elems` 与 `kv_new_elems` 全部用它计算。本轮以 Qwen3-32B 的 64 个查询头、8 个 KV 头、`head_dim=128`、`max_seq=1024` 实测，`kv_cache_elems` 返回 8,388,608，按 KV 头计算的正确值是 1,048,576，放大 8 倍。  
**根本原因**：同一个 `heads` 同时承担查询头与 KV 头两种语义，Llama2 两者相等时不会暴露，Qwen3 的 8 比 1 分组使假设失效。`gml_bridge/ceva.py:1390` 会把这份尺寸交给 CEVA 导出，因此仅修正模型装载仍不足以打通 phase 链路。  
**涉及文件**：`contracts/compile_slots.py:31-52` 的 `from_config()` 与三个 KV 属性负责生成厂商编译尺寸；`gml_bridge/ceva.py:334-370` 负责按这些尺寸描述注意力缓存，`1390` 负责从模型配置创建编译尺寸；`tests/test_qwen3_small.py:369-382` 目前只核对 `head_dim`，没有核对 KV 头数。  
**修改思路**：在编译尺寸中分别记录查询头数与 KV 头数，KV 缓存、索引和新增 KV 元素统一读取 KV 头数，查询计算继续读取查询头数。同步审查 CEVA 的分组查询映射和逐头归一化表达，增加 64 查询头、8 KV 头的精确字节断言，并用一层 Qwen3 厂商图核对形状、缓存布局与盘上数据一致。  

### 问题4｜高｜性能覆盖｜性能扫描仍绑定Llama，导致Qwen评测缺失
**问题说明**：`ceva-perf-bottleneck` 的既有支持面包括设备校正、带宽、时钟、DDR、切分、通信与精度敏感性扫描。实际两个扫描脚本没有模型参数，调优配置的默认模型目录和 phase 代价文件均指向 Llama2，容量表也固定装载 Llama2。`phase_bench_baseline.yaml` 还引用 Llama2 的厂商设备校正数据，不能作为 Qwen3 的校正依据。仓库中没有 Qwen3 性能扫描结果，故即使修复问题1，仍不能判定这项功能已经支持。  
**根本原因**：本次模型适配止于基础图编译与基础 genesim 流程，性能扫描的模型目录、合法策略、厂商校正数据、phase 输入和输出目录没有形成一套 Qwen3 配置。测试集合没有任何 Qwen3 与调优、phase 或 CEVA 组合的用例，文档却用 U2 把这些必验能力排除。  
**涉及文件**：`examples/tune/phase_bench_baseline.yaml:6-8,73-114` 定义性能基准的模型输入、phase 代价文件和设备校正数据；`scripts/run_phase_bench.sh:53-81` 负责选择并生成各策略的 phase 文件，文件名固定为 Llama2；`scripts/phase_capacity_table.py:50-56` 负责容量表模型装载；`scripts/run_ceva_bench.sh` 与 `scripts/run_phase_bench.sh` 负责六类扫描入口；`docs/techdoc-qwen3-32b-20261210.md:671-672` 把这些支持面记为未纳入。  
**修改思路**：以模型名统一管理扫描输入、合法切分、厂商数据和输出目录，Qwen3 使用通过容量校验的策略，不能复用 Llama2 的形状绑定校正系数。先取得 Qwen3 的厂商 phase 数据与设备校正依据，再执行六类扫描，每类至少三个有效点，逐点保存 `summary.json`、`communication_metrics.json`、`memory_metrics.json`、`pim_capacity_metrics.json` 与运行清单，最后重算汇总表和瓶颈结论。补一组小配置冒烟与一组真实 Qwen3 收尾证据。  

### 问题5｜中｜模型身份｜AB配置仍用Llama名称，导致对照未执行
**问题说明**：既有 A/B 对照用于比较本地分片形状与模型级全局形状，G2 要求 Qwen3 也有对应能力。实际 Qwen3 主流程仍拼接 `sim_llama2_7b_pp_tp8pp8_ab_global.yaml`，该文件不存在，代码打印“跳过 A/B”后结束对照。问题有明确触发路径，但当前表现为功能未执行而非错误数值，因此列为中。  
**根本原因**：A/B 配置名没有使用 `_ACTIVE_STEM`，同时缺少 Qwen3 的全局成本配置。模型切换测试未覆盖 `--ab-compare`，使跳过行为没有进入验收。  
**涉及文件**：`scripts/run_full_pipeline.py:2827-2843` 负责选择 A/B 配置、执行全局对照并计算比值；`genesim/conf/` 负责保存各模型的场景配置，当前没有 Qwen3 推荐策略对应的 A/B 文件。  
**修改思路**：按当前模型派生 A/B 配置名并补齐 Qwen3 的全局成本输入，配置缺失时明确报告该功能未支持。增加 Qwen3 `--ab-compare` 测试，断言实际执行两次仿真、输入均属于 Qwen3 且产物互不覆盖，不能用“跳过”作为通过。  

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 差距或外部阻塞 |
|----------------|------|------|----------------|
| G1 走通图编译、算子编译、genesim 仿真的 Qwen3-32B 全流程 | 已完成 | 复用真实 32B 的 10 请求结果，主流程吞吐 1.380 tokens/s，独立 `run_all.sh` 吞吐 1.441 tokens/s；64 个本地分片形状实编通过，真实模型用例 9 项通过 | 两条 10 请求流程早于 S4 修复，最终代码另做了接线与 1 请求验证，本轮未重跑小时级命令 |
| G2 同时兼容两个模型并覆盖 Llama2 既有支持面 | 部分完成 | numpy 真模型对拍、基础 genesim 仿真与 Llama2 回归已有证据 | 问题1至5未解决；`ceva-perf-bottleneck` 与 `phase-op-eval` 都没有有效的 Qwen3 端到端结果，不能按 U2 排除 |
| `ceva-perf-bottleneck` 支持 Qwen3-32B | 未完成 | 本轮复现调优器把 Qwen3 装载成缺少 `q_norm` 的 Llama | 缺正确模型装载、Qwen3 厂商校正、六类扫描结果与汇总报告 |
| `phase-op-eval` 支持 Qwen3-32B | 未完成 | 本轮截获的 P3 命令仍读 Llama2 精化 IR，P1 仍固定导出 Llama2 | 缺 Qwen3 厂商图、同源 phase 数据、映射、仿真结果及自动化测试 |
| Llama2 7B 不回归 | 已完成 | 复用全量 48 通过、0 失败；快速回归 2786 通过、0 失败、9 跳过 | 本轮未重跑 Llama2 全量 |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 小 Qwen3 经 `_load_model()` 装载 | 本次实际验证 | 返回 `LlamaForCausalLM`，`model_type=qwen3`，`has_q_norm=False`，无异常 | 当前工作区 `ddb824a`，激活 `paths.json` 指定环境，临时模型含完整权重并在运行后删除 |
| Qwen3 的 P3 命令构造 | 本次实际验证 | 输入为 `llama2_7b_pimir.ir`，输出为 `llama2_7b_vendor_phase.json`；真实工作目录没有该 Llama2 输入 | 当前 `scripts/run_full_pipeline.py`，设置 `_ACTIVE_STEM=qwen3_32b` 后只截获命令，不执行厂商编译 |
| `CompileSlots.from_config()` 的 KV 尺寸 | 本次实际验证 | 64 查询头、8 KV 头时返回 8,388,608，正确值 1,048,576，放大 8 倍 | 当前 `contracts/compile_slots.py`，`head_dim=128`、`max_seq=1024` |
| `TestModelSwitch` | 本次实际验证 | 5 通过，但用例不含 `--cost-source phase`，不能覆盖问题2 | `pytest tests/test_run_full_pipeline_phase.py::TestModelSwitch -q -n 0 --noconftest -p no:cacheprovider` |
| Qwen3 phase 与性能扫描产物检索 | 本次实际验证 | `genesim/models/*qwen3*phase*.json`、`test-results/**/*qwen3*phase*` 与 `*qwen3*bench*` 均无匹配 | 当前两仓文件系统；结论限于上述检索范围 |
| Qwen3 基础全流程 | 复用已有验证 | 10 请求完成，1.380 tokens/s；独立入口 10 请求完成，1.441 tokens/s | `test-results/full-pipeline-qwen3-32b/work/results/summary.json` 与 `genesim/results/qwen3_32b/summary.json` |
| Qwen3 真模型与 Llama2 回归 | 复用已有验证 | Qwen3 9 通过，Llama2 全量 48 通过；快速回归 2786 通过、9 跳过 | `test-results/pytest-qwen3_32b-20261210_r03.md`、`pytest-llama2_7b-20261210_r03.md`、`pytest-quick-not-llama2_7b-20261214_r04.md` |
| 上一轮工作区修复 | 复用已有验证 | 单段容量测试 35 项通过，配置装载测试 149 项通过，genesim 全量测试退出码 0 | `docs/implement-qwen3-32b-20261208.md` 第4轮记录与 `qwen3-r04-fix/`，当前未提交改动仍在 |
| FlagTree 生效边界 | 本次实际验证 | 当前 PyTorch 环境包元数据为 `0.6.0+gitbf4504c7`，实际编译调用安装目录的 `triton-opt`；源码 HEAD 为 `a53187033` | `paths.json` 指定环境与技术文档第4章说明；本轮未重编 64 个形状 |

　　本轮没有重跑小时级全流程、真实 32B 用例和 Llama2 全量，相关结论复用落盘报告。两条 10 请求结果早于 S4 修复，其适用性来自后续基础接线、1 请求仿真与回归证据；当前未提交的容量修复对 Qwen3 的 8 段结果不变。DeepSeek 独立复核采用本轮实际证据，结论同样为两项严重问题、G1 已完成、G2 未通过。未执行 Qwen3 的厂商工具链，因此 phase 与 CEVA 的完成状态不能仅凭代码存在或配置可加载改判为完成。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
|------|----------|--------------|
| G1 与 G2 | 需求文档的两条核心目标编号 | 一、评审概述 |
| genesim | 估算模型在设备上运行时间的模拟器 | 一、评审概述 |
| FlagTree | 把本地矩阵形状编译成设备程序的工具链 | 一、评审概述 |
| phase | 厂商编译结果中的细粒度执行阶段，本报告特指其实测代价通道 | 一、评审概述 |
| CEVA | 厂商硬件平台及其配套编译、仿真工具 | 一、评审概述 |
| 调优器 | 自动尝试不同切分和硬件参数并比较结果的程序，代码位于 `tune/` | 二、问题1 |
| q_norm 与 k_norm | Qwen3 每层对查询头和键头分别做的归一化 | 二、问题1 |
| 分组查询注意力 | 多个查询头共享一个 KV 头的注意力结构 | 二、问题1 |
| IR | 描述模型算子、形状与成本的中间表示文件 | 二、问题2 |
| P1、P2、P3 | phase 链路中的图包导出、厂商编译、代价采集与映射三步 | 二、问题2 |
| KV 头 | 注意力中保存键和值的 head，数量可少于查询头 | 二、问题3 |
| `CompileSlots` | 生成 CEVA 编译所需形状与缓存尺寸的数据结构 | 二、问题3 |
| GML | 厂商图格式，是厂商编译器的输入 | 二、问题3 |
| A/B 对照 | 比较本地分片形状与模型级全局形状两次仿真结果的方法 | 二、问题5 |
| tp8_pp8 | 段内 8 台设备做张量并行、全模型分 8 个流水段的切分方式 | 二、问题5 |
| 设备校正 | 用厂商设备数据校准模拟器性能参数的过程 | 二、问题4 |
| 本次实际验证 | 本轮亲自执行并记录结果的检查 | 四、验证边界 |
| 复用已有验证 | 核对既有报告与代码基线后继续采用的证据 | 四、验证边界 |

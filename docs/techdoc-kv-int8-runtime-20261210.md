# 技术文档：KV INT8 落到编译产物与运行时

> 文档编号：techdoc-kv-int8-runtime-20261210  
> 创建日期：2026-12-10  
> 关联需求文档：request-kv-int8-runtime-20261210  
> 关联设计文档：design-kv-int8-runtime-20261210  
> 关联实施文档：implement-kv-int8-runtime-20261210  
> 关联项目：flagos-pim-compiler  

## 一、概述

### 1.1 背景与问题
　　CEVA 的部署条件是权重 INT4、激活 INT8、KV INT8。此前编译器只在容量账本里把 KV 的请求字节按位宽折半，编译产物和运行时里的 KV 仍是每元素 2 字节：内存规划按 2 字节留 KV 区，运行时按 fp16 读写，没有量化。两条路径因此算法不一，单颗 SMPU 上 32 个并发请求能过容量门禁，而合批组大小 32 的图有 32 个 KV 槽，按 2 字节规划出 10.27 GB，被拒。

### 1.2 方案摘要
　　KV 的存储格式由硬件档案的 `ceva.kv_bits` 在编译期一次定下，之后整条链路只认一个结构 `KVRegionSpec`：元素宽度与每层 K、V 的静态 scale。布局、三区偏移、容量账本、执行计划都从它派生，运行时写入时量化、读出时反量化。容量账本里按位宽折算的做法随之删除。

### 1.3 完成情况
　　各项需求的实现位置与验证情况如表1所示。

<p align="center">表 1　需求完成情况</p>  

| 需求编号 | 需求内容 | 完成情况 | 实现位置 | 验证用例 |
|----------|----------|----------|----------|----------|
| R1 | KV 存储格式进编译产物 | 已完成 | `memory/kv_layout.py` 的 `KVRegionSpec` | `test_int8_kv_is_one_byte_per_element` |
| R2 | 每层 K、V 的 scale 落到执行计划 | 已完成 | `quant/calibration.py` 的 `kv_scales_for_deployment`、`runtime/kernels.py` 的 `sdpa_kv_info` | `test_kv_scales_for_deployment_follow_kv_bits`、`test_int8_compile_plans_one_byte_kv_and_bakes_scales` |
| R3 | 运行时量化与反量化 | 已完成 | `runtime/kernels.py` 的 `kv_quantize`、`kv_dequantize`、`sdpa_kernel` | `test_sdpa_with_int8_kv_quantizes_cache_rows`、`test_int8_kv_rows_land_in_mram_as_int8` |
| R4 | 容量账本只记实物字节 | 已完成 | `memory/mem_planner.py` 的 `tensor_pu_usage` | `test_int8_kv_ledger_counts_physical_bytes` |
| R5 | 组大小 32 档重跑与报告更新 | 已完成 | `scripts/run_phase_bench.sh` | 见第六节 |

　　需求共 5 项，已完成 5 项。当前遗留问题见第八节。

## 二、总体流程

### 2.1 总体流程图
　　本需求的目的是让 KV INT8 成为实物，而不是账面上的折算。要做到这一点，需要把 KV 的存储格式在编译期定下来并一路传到运行时。首先从档案读出 KV 部署位宽，8 位时用固定语料标定每层 K、V 的 scale。然后编译器按 1 字节规划 KV 区，把元素类型与 scale 写进执行计划的注意力命令。最后运行时按这些信息写入时量化、读出时反量化。如图1所示，`KVRegionSpec` 是整条链路唯一的数据源。

```mermaid
flowchart LR
  A["档案 ceva.kv_bits"] --> B["标定 kv_scales_for_deployment"]
  B --> C["KVRegionSpec\ndtype_bytes=1\nkv_scales"]
  C --> D["build_kv_layout\n偏移按 1 字节"]
  C --> E["plan_dpu\nKV 区与常驻台账"]
  C --> F["sdpa_kv_info\n命令带类型与 scale"]
  F --> G["sdpa_kernel\n写时量化\n读时反量化"]
```

<p align="center">图 1　KV INT8 的数据流</p>  

### 2.2 模块关系
　　各模块的职责、改动类型与依赖关系如表2所示。

<p align="center">表 2　模块关系</p>  

| 模块或文件 | 职责 | 改动类型 | 依赖的模块 |
|------------|------|----------|------------|
| `memory/kv_layout.py` | KV 规格与布局 | 修改 | 无 |
| `quant/calibration.py` | 标定每层 scale | 修改 | 模型与分词器 |
| `runtime/compile.py` | 编译入口 | 修改 | 上两行的模块 |
| `runtime/kernels.py` | 执行计划的命令与注意力内核 | 修改 | `memory/kv_layout.py` |
| `memory/mem_planner.py`、`genesim_bridge/placement_export.py` | 容量账本与容量门禁 | 修改 | `memory/kv_layout.py` |
| `tune/steps.py`、`scripts/export_pp_placement.py`、`scripts/phase_capacity_table.py` | 编译入口接线 | 修改 | 硬件档案 |

## 三、核心原理

### 3.1 关键机制
　　为了让 KV INT8 成为实物，需要同时保证三件事：字节数按 1 字节算、每层有一个可追溯的 scale、运行时读写的数据确实是 int8。

　　**单一数据源**。`KVRegionSpec` 同时描述元素宽度、偏移和 scale。布局函数、内存规划、容量台账、执行计划都从它取数，不再有第二处折算。在本项目中，该机制位于 `memory/kv_layout.py` 的 `KVRegionSpec`。

　　**按张量标定**。scale 按厂商量化器的同一定法：固定 6 条语料跑整模型，每层 K、V 各取 |x| 的 99.999% 分位除以 128，截到 fp16。在本项目中，该机制位于 `quant/calibration.py` 的 `kv_scales_for_deployment`，复用已有的 `calibrate_llama`。

　　**读写对称**。写入时除以 scale、取整、截到 [-128, 127]，读出时整数乘 scale 还原成计算精度。两步用同一个 scale，未截断元素的往返误差不超过 scale 的一半。在本项目中，该机制位于 `runtime/kernels.py` 的 `kv_quantize` 与 `kv_dequantize`。

### 3.2 设计取舍
　　设计过程中的主要取舍如表3所示。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| scale 粒度 | 每层 K、V 各一个 | 按 head 或按 token | 厂商的部署方式是按张量，用户已确认 |
| scale 来源 | 编译时现标定 | 仓库里存一份固定数值 | 与厂商导出链同一做法，换模型不用另维护数据 |
| 位宽的决定方 | 档案 `ceva.kv_bits` | 配置里另加开关 | 档案已经记录部署位宽，再加一处会漂移 |
| genesim 的 KV 字节 | 保持骨架 IR 系数乘位宽折算 | 在精化产物里改写成实物字节 | 两边结果相等，改动面小；两仓各自维护是已知不足 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：档案 `ceva.kv_bits` 为 8 或 16；不满足时：标定入口直接报错。  
- 前提：int8 时每层都要有 scale；不满足时：布局阶段报错。  
- 边界：只做 8 位 KV，不做按 head 或按 token 的 scale。  
- 边界：权重按部署位宽常驻，没有对应的运行时量化。  
- 边界：对拍参考必须是量化后的模型，见 4.3。  

## 四、关键问题与解决方案

### 4.1 流水并行时 scale 取错 DPU
　　本问题来源于实施文档 I1。为了让每个注意力命令拿到正确的 scale，需要从持有本层 KV 的 DPU 上取。其原因是流水并行时每台 DPU 只持有部分层，从第一台 DPU 的规格上取会取不到。本文按持有关系查找，遍历规格时记下第一个含有本层的 DPU，元素类型、槽数与 scale 都以它为准。实现位于 `runtime/kernels.py` 的 `sdpa_kv_info`，由 `test_sdpa_kv_info_takes_the_scale_from_the_layer_holder` 与两级流水的小模型用例验证。小模型用例原本是纯张量并行，每台 DPU 都有全部层，没有暴露这个问题，是容量表脚本在 7B 上实跑时发现的。

### 4.2 取整中点附近的整数码翻转
　　本问题来源于实施文档 I4、I5。为了让对拍判据站得住，需要先弄清运行时与 PyTorch 参考差在哪里。其原因是 scale 由少数 outlier 决定，普通的 K、V 元素只占几个整数码；运行时与 PyTorch 的 K、V 有 fp16 级的微小差别，落在取整中点附近的元素整数码会差 1，32 层累积后在 logits 上放大。本文分两层验证。量化本身是否正确，在小模型上精确验证：落盘的 int8 行等于同一运行时 fp16 版本落盘的行按 scale 量化。端到端的数值，用相对判据：运行时相对量化参考的差，应远小于量化参考相对不量化参考的扰动。

### 4.3 量化本身的精度代价
　　本问题来源于需求文档第三节。为了给出如实的精度预期，需要单独量出量化方案自己的扰动。在 fp32 的 PyTorch 上实测，按张量 scale 的 INT8 KV 让 logits 相对不量化参考的平均绝对差在自然文本上约为 0.10、随机 token 上为 0.13 到 0.31，`torch.arange(16)` 这类特殊 token 输入可到 1.2，各例最后一步的贪心 token 没有翻转。这是量化方案的性质，不是实现误差。厂商的权重做过 Hadamard 旋转，可能因此 outlier 更小，这一点本文没有验证。

## 五、改动说明

### 5.1 文件改动清单
　　本次全部改动文件及其对应需求如表4所示。

<p align="center">表 4　文件改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应需求 |
|----------|----------|----------|----------|
| `memory/kv_layout.py` | 修改 | int8 类型、`kv_scales` 字段与校验、透传、可读文本 | R1、R2 |
| `quant/calibration.py` | 修改 | `kv_scales_for_deployment` | R2 |
| `runtime/compile.py` | 修改 | `compile_llama2` 增加 `kv_scales` | R2 |
| `runtime/kernels.py` | 修改 | 量化与反量化、命令 payload、内核读写分支 | R2、R3 |
| `memory/mem_planner.py` | 修改 | `tensor_pu_usage` 删 `kv_bits` | R4 |
| `genesim_bridge/placement_export.py` | 修改 | `validate_tensor_pu_capacity` 删 `kv_bits` | R4 |
| `contracts/hardware_profile.py` | 修改 | 编译摘要加入 KV 部署位宽 | R1 |
| `tune/steps.py` | 修改 | `_real_compile` 传 KV 宽度与 scale | R1、R2 |
| `scripts/export_pp_placement.py` | 修改 | 同上 | R1、R2 |
| `scripts/phase_capacity_table.py` | 修改 | 同上，删 `--kv-bits` | R4 |
| `tests/` 下 9 个测试文件 | 修改 | 对应判据 | 全部 |

### 5.2 核心函数清单
　　理解本次改动所需的核心函数如表5所示。

<p align="center">表 5　核心函数清单</p>  

| 函数 | 位置 | 改动类型 | 作用 | 调用方 |
|------|------|----------|------|--------|
| `KVRegionSpec._validate_scales` | `memory/kv_layout.py` | 新增 | 校验 scale 只属于 int8 且每层齐全 | `KVRegionSpec.validate` |
| `kv_scales_for_deployment` | `quant/calibration.py` | 新增 | 按位宽给出每层 scale | 三个编译入口 |
| `sdpa_kv_info` | `runtime/kernels.py` | 修改 | 命令 payload 带 KV 类型与 scale | `compile_llama2` |
| `kv_quantize` | `runtime/kernels.py` | 新增 | 一行 K 或 V 量化成 int8 | `sdpa_kernel` |
| `kv_dequantize` | `runtime/kernels.py` | 新增 | int8 乘 scale 还原 | `sdpa_kernel` |
| `tensor_pu_usage` | `memory/mem_planner.py` | 修改 | 账本只记实物字节 | `validate_tensor_pu_capacity` |

### 5.3 数据结构与接口变更
　　为了让执行计划自带 KV 的存储格式，需要在规格和命令 payload 里各加一组字段。已有的规格只有元素宽度，命令 payload 只有计算精度，两者都不足以还原量化后的数据。

　　**KV 规格的 scale 字段**（`memory/kv_layout.py`）

```python
kv_scales: dict[int, tuple[float, float]] = field(default_factory=dict)
# 层号到本层 (K scale, V scale)；只有 dtype_bytes 为 1 时非空。
```

　　**注意力命令 payload 新增的键**（`runtime/kernels.py` 的 `sdpa_kv_info`）

```python
"kv_dtype": "int8"          # KV 落盘的元素类型；浮点 KV 时等于计算精度
"k_scale": 0.04703          # 本层的 K scale，浮点 KV 没有这两个键
"v_scale": 0.00982
```

　　`compile_llama2` 新增可选参数 `kv_scales`，缺省为 `None`；`tensor_pu_usage` 与 `validate_tensor_pu_capacity` 去掉 `kv_bits`，`scripts/phase_capacity_table.py` 去掉 `--kv-bits`。`ceva.kv_bits` 为 16 时产物与改动前逐字节一致。

## 六、验证

### 6.1 验证环境
代码基线：main@9929067，含未提交改动；运行环境：Linux，Python 3.10.20，torch 2.9.1。  

### 6.2 验证命令与结果
　　为了验证 KV INT8 是实物且数值正确，本文采用分层验证。首先用单元测试锁定布局、标定与内核的量化行为。然后用小模型端到端对拍，精确比较落盘的 int8 行。再在 7B 上验证规模无关的正确性与容量结论。最后重跑泳道确认组大小 32 档出数。各验证项的命令与证据状态如表6所示。

<p align="center">表 6　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| KV 布局与内核 | `pytest tests/test_kv_layout.py tests/test_kernels.py` | 通过 43 条 | 通过 | 本次实际验证；其中新增 11 条 |
| 小模型端到端 | `pytest tests/test_executor_batch.py` | 通过 29 条 | 通过 | 本次实际验证；新增 7 条，int8 行与 fp16 运行时落盘行逐元素相等 |
| 容量账本 | `pytest tests/test_mem_planner.py tests/test_placement_export.py` | 通过 105 条 | 通过 | 本次实际验证；账本只记实物字节 |
| 快速全量回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 通过 2830 条，跳过 9 条 | 通过 | 本次实际验证；上一版 2807 条，多出的 23 条即本需求新增 |
| 7B 的 int8 对拍 | `pytest tests/test_executor_llama2_7b.py -k int8` | 通过 1 条 | 通过 | 本次实际验证；相对判据，见 4.2 |
| 7B 容量表 | `python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 --pad 256 --residency`，并发档换 `--batch`，16 位对照加 `--profile contracts/profiles/ceva_64core_1e.json` | 七张表与 12-08 保存的逐字相同 | 通过 | 本次实际验证；权重按部署位宽的 64、32、16、128、1 五档，32 核三档，16 位对照一张；pp1 的 B=64 仍为 9.132 GB 不可行 |
| 7B 全量回归 | `python -m pytest tests/ -q -k llama2_7b -n 4 -p no:cacheprovider` | 通过 49 条 | 通过 | 本次实际验证；含新增的 1 条 int8 对拍，用时 3134 秒 |
| 组大小 32 档 | `scripts/run_phase_bench.sh closedbatch` | 12 条泳道全部出数，其余 11 条与落地前逐位相同 | 通过 | 本次实际验证；组大小 32 每 token 时延 2660.3 ms、总时延 778.53 秒，规划占用 7.58 GB，读数见实施文档表 3 |
| 两份报告重新生成 | 报告生成脚本，随后跑底稿校验与成稿审计 | 错误 0，警告 0 | 通过 | 本次实际验证；主报告 4.6 节的单颗 SMPU 真多 batch 对照表与单颗 SMPU 报告第 5 节的组大小对照表补上组大小 32 |

复现命令：  
```bash
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -m pytest tests/test_kv_layout.py tests/test_kernels.py \
    tests/test_executor_batch.py tests/test_mem_planner.py \
    tests/test_placement_export.py -q -n 0 --noconftest -p no:cacheprovider
python -m pytest tests/ -q -k "not llama2_7b" -p no:cacheprovider
python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 --pad 256 --residency
python -m pytest tests/ -q -k llama2_7b -n 4 -p no:cacheprovider
scripts/run_phase_bench.sh closedbatch
```

### 6.3 验收标准对照
　　逐条对照需求文档验收标准的结果如表7所示。

<p align="center">表 7　验收标准对照</p>  

| 验收标准 | 验证方法 | 结论 | 证据 |
|----------|----------|------|------|
| 8 位档案下 KV 字节数减半，16 位不变 | 布局单测与 7B 容量表 | 满足 | 表 6 前两行与 7B 容量表一行 |
| 命令带 int8 与本层 scale | 小模型编译产物用例 | 满足 | `test_int8_compile_plans_one_byte_kv_and_bakes_scales` |
| KV 区每元素 1 字节，往返误差不超过 scale 的一半 | 内核与小模型用例 | 满足 | `test_kv_quantize_round_trip_is_within_half_a_scale`、`test_int8_kv_rows_land_in_mram_as_int8` |
| 对量化后的 PyTorch 对齐 | 小模型 B=1、2 | 满足 | max 小于 0.2、mean 小于 0.02 |
| 量化扰动有记录与宽松上界 | 7B 用例与实测 | 满足 | 4.3 |
| 账本不再有 `kv_bits` | 账本用例 | 满足 | `test_capacity_gate_counts_physical_kv_bytes` |
| 组大小 32 档出数 | 泳道重跑 | 满足 | 表 6 最后一行 |

### 6.4 评审情况
　　本需求未进行代码评审。

## 七、与设计的差异
　　最终实现与设计文档一致，另有一处加强：设计没有提到编译身份，实施时把 `ceva.kv_bits` 加进了编译摘要，换位宽必须重编。

## 八、当前遗留问题
　　尚未解决的事项如表8所示。

<p align="center">表 8　当前遗留问题</p>  

| 问题 | 影响 | 来源 | 状态 |
|------|------|------|------|
| 按张量 scale 的量化有精度代价 | logits 相对不量化参考有可见扰动 | 量化方案本身 | 未关闭，厂商部署方式如此 |
| 7B 对拍只能用相对判据 | 不能像 fp16 路径那样逐元素卡 max 小于 0.2 | 取整中点翻转 | 未关闭 |
| genesim 的 KV 字节另行折算 | 两仓各自维护，靠用例对账 | 设计取舍 | 未关闭 |
| 权重常驻位宽没有运行时量化 | 压缩常驻的蓝图仍只供仿真评估 | 不在本次范围 | 未关闭 |
| 改动未提交 | 代码只在工作区 | 等用户下令 | 未关闭 |
| 合批图编译耗时随组大小平方增长 | 组大小 32 冷缓存编译约 2 小时 45 分，源码指纹一变就要重编 | `runtime/exec_plan_gen.py` 的 `_deps_of` 逐个扫描同一地址上的全部写命令，属既有问题 | 未关闭，待用户裁决是否优化 |
| 厂商批量档没有补编 | 真多 batch 的绝对值只来自拟合链，不能与厂商黑盒档同表比较 | 厂商 GS 图按单槽编译 | 未关闭，需厂商工具链 |

## 术语表

　　全文需要解释的术语如表9所示。

<p align="center">表 9　术语表</p>  

| 术语 | 解释 |
|------|------|
| KV 缓存 | 推理时存下每层注意力用过的 K、V，后续 token 不再重算 |
| scale | 量化时除以、反量化时乘回的那个数，决定 int8 每一档代表多大 |
| 按张量 scale | 整个张量共用一个 scale，本文指每层 K、V 各一个 |
| 标定 | 用一批固定输入跑模型、统计激活范围来定 scale |
| 合批组大小 | 真多 batch 里合成一个执行单元的请求数，决定 KV 槽数 |
| 编译摘要 | 把影响编译产物的档案字段算成的一个指纹，变了就要重编 |

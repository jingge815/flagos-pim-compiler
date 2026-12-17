# 技术设计文档：KV INT8 落到编译产物与运行时

> 文档编号：design-kv-int8-runtime-20261210
> 创建日期：2026-12-10
> 关联需求文档：request-kv-int8-runtime-20261210
> 关联项目：flagos-pim-compiler（主仓）
> 前置设计：design-vendor-hw-baseline-20261208（`ceva.kv_bits` 契约）

## 一、总体设计

　　KV 的存储格式由档案的 `ceva.kv_bits` 决定，在编译期一次定下，之后全链路只认 `KVRegionSpec`：元素宽度 `dtype_bytes` 与每层 K、V 的静态 scale `kv_scales`。布局、三区偏移、容量账本、放置 sidecar、执行计划都从这一个结构派生，不再有第二处折算。

```
档案 ceva.kv_bits ──8──> 标定 kv_scales_for_deployment ──┐
                                                         ▼
                              compile_llama2(kv_dtype_bytes=1, kv_scales=每层 (K, V))
                                                         │
                                       KVRegionSpec(dtype_bytes=1, kv_scales)
                          ┌──────────────────────────────┴──────────────────────────────┐
                          ▼                                                         ▼
          build_kv_layout：偏移按 1 字节                            sdpa_kv_info：kv_dtype、k_scale、v_scale
                          │                                                         │
                          ▼                                                         ▼
     plan_dpu：KV 区与常驻台账记实物字节                   ExecutionPlan 的注意力命令 payload
                          │                                                         │
                          ▼                                                         ▼
     容量门禁直接比（不再折算）、sidecar 的 kv_layout           sdpa_kernel：写时 ÷scale 取整成 int8
                                                                               读时 int8 × scale 还原成 fp16
```

　　`ceva.kv_bits` 为 16 时 `dtype_bytes` 仍是 2、`kv_scales` 为空，内核走原来的浮点路径，产物逐字节不变。

## 二、模块级设计

### 2.1 KV 规格（`memory/kv_layout.py`）

　　`KVRegionSpec` 新增 `kv_scales: dict[int, tuple[float, float]]`，键是层号，值是本层 (K scale, V scale)。`validate()` 约定：`dtype_bytes == 1` 时每层都必须有正的有限 scale，其它宽度不允许带 scale。`_NP_DTYPE` 加入 `1 → int8`。`kv_specs_from_placement` 与 `kv_specs_from_strategy` 新增 `kv_scales` 参数（按层号排列的列表），按各自持有的层切给每台 DPU。

### 2.2 标定（`quant/calibration.py`）

　　新增 `kv_scales_for_deployment(model, model_dir, kv_bits)`：16 位返回 None；8 位用模型自带分词器把固定标定语料转成 token，调已有的 `calibrate_llama`，取每层 (K, V) scale 并截到 fp16（厂商的 scale 是一个 fp16 标量）；其它位宽直接抛错。

### 2.3 编译入口（`runtime/compile.py`）

　　`compile_llama2` 新增 `kv_scales`，原样交给 `kv_specs_from_strategy`。int8 而不给 scale 由 `validate()` 拒绝。

### 2.4 运行时（`runtime/kernels.py`）

　　`sdpa_kv_info` 的 payload 增加 `kv_dtype`（int8 时为 `int8`，否则等于计算精度）与本层的 `k_scale`、`v_scale`。scale 取自持有本层 KV 的那台 DPU：流水并行时每台只持有部分层。`sdpa_kernel` 按它读写：

- 写：`kv_quantize`，新值除以 scale、取整、截到 [-128, 127]，得 int8 行，仍走 `pim.kv_cache` 散写（按 i8 编译）。
- 读：按 int8 读出历史，`kv_dequantize` 乘 scale 还原成计算精度，后面的矩阵乘、掩码、softmax 不变。

### 2.5 容量账本（`memory/mem_planner.py`、`genesim_bridge/placement_export.py`）

　　常驻台账里的 KV 请求字节本来就按 `dtype_bytes` 算，KV 实物变成 1 字节后它自然减半。`tensor_pu_usage` 与 `validate_tensor_pu_capacity` 删掉 `kv_bits` 参数。

### 2.6 入口接线（`tune/steps.py`、`scripts/export_pp_placement.py`、`scripts/phase_capacity_table.py`）

　　三个编译入口都按档案传 `kv_dtype_bytes = profile.kv_bits // 8` 与 `kv_scales = kv_scales_for_deployment(...)`。容量表脚本删掉 `--kv-bits`，表头写档案的位宽。

## 三、文件级改动清单

| 文件 | 改动 | 需求 |
|------|------|------|
| `memory/kv_layout.py` | `kv_scales` 字段与校验、int8 类型、两个构造函数透传、可读文本 | R1、R2 |
| `quant/calibration.py` | `kv_scales_for_deployment` | R2 |
| `runtime/compile.py` | `compile_llama2` 增加 `kv_scales` | R2 |
| `runtime/kernels.py` | `kv_quantize`、`kv_dequantize`、payload、`sdpa_kernel` 读写分支 | R3 |
| `memory/mem_planner.py` | `tensor_pu_usage` 删 `kv_bits` | R4 |
| `genesim_bridge/placement_export.py` | `validate_tensor_pu_capacity` 删 `kv_bits` | R4 |
| `tune/steps.py` | `_real_compile` 按档案传 KV 宽度与 scale | R1、R2 |
| `scripts/export_pp_placement.py`、`scripts/phase_capacity_table.py` | 同上；容量表删 `--kv-bits` | R1、R4 |
| `examples/tune/phase_bench_smpu_closedbatch32.yaml` | 随泳道重跑登记 | R5 |
| `tests/test_kv_layout.py`、`tests/test_kernels.py`、`tests/test_executor_batch.py`、`tests/test_executor_llama2_7b.py`、`tests/test_quant_calibration.py`、`tests/test_placement_export.py`、`tests/test_tune_steps.py` | 对应判据 | 全部 |

## 四、验证方案

| 层级 | 用例 | 判据 |
|------|------|------|
| 布局 | int8 规格的字节数是 fp16 的一半；缺 scale、scale 非正、fp16 带 scale 都被拒 | 需求 1 |
| 标定 | 16 位返回 None；8 位返回截到 fp16 的每层 scale；其它位宽抛错 | 需求 2 |
| 内核 | 注意力内核在 int8 payload 下：KV 区每元素 1 字节，写后读回的误差不超过 scale 的一半，输出等于先量化再反量化的参考 | 需求 3 |
| 小模型 | 1 层小模型 B=1、B=2 走完 prefill 与解码，logits 对「同样量化 KV 的单卡 PyTorch」max<0.2、mean<0.02 | 需求 4 |
| 7B | 同上；并记录相对不量化参考的扰动，设宽松上界 | 需求 4、5 |
| 账本 | int8 编译结果的 KV 请求字节不再折算；`tensor_pu_usage` 没有 `kv_bits` | 需求 6 |
| 接线 | 档案 16 位传 `kv_dtype_bytes=2`、scale 为空；8 位传 1 与标定结果 | R1、R2 |
| 泳道 | `smpu-closedbatch-32` 通过容量门禁并出数；同族泳道读数与上一版一致 | 需求 7 |

## 五、已知边界

- 对拍参考必须是量化后的模型：按张量 scale 的 INT8 KV 对 logits 的扰动远超 max<0.2（自然文本 mean 约 0.10），这是量化方案本身的性质。
- genesim 的 KV 请求字节仍由骨架 IR 系数乘 `ceva.kv_bits` 折算得到，与本仓账本的实物字节相等；两仓各自维护，没有合并成一处。

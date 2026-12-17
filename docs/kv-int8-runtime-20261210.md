# KV INT8 落到编译产物与运行时

> 日期：2026-12-10
> 关联文档：request-kv-int8-runtime-20261210、design-kv-int8-runtime-20261210、implement-kv-int8-runtime-20261210

## 一、改了什么

　　厂商的部署条件里有「KV INT8」。此前编译器只在容量账本里把 KV 请求字节折半，编译产物和运行时里的 KV 仍是每元素 2 字节：内存规划按 2 字节留 KV 区，运行时按 fp16 读写，没有量化。这次把 KV INT8 做成实物。

| 位置 | 改动前 | 改动后 |
|------|--------|--------|
| KV 布局与内存规划 | 每元素 2 字节 | 档案 `ceva.kv_bits` 为 8 时每元素 1 字节，三区偏移与常驻台账随之变化 |
| 执行计划 | 注意力命令只带计算精度 | 另带 KV 元素类型 `int8` 与本层 K、V 的 scale |
| 运行时注意力内核 | K、V 行按 fp16 写入和读出 | 写入前除以 scale 取整成 int8，读出后乘 scale 还原 |
| 容量账本 | 请求字节乘 `kv_bits / 16` 折算 | 只记实物字节，折算参数删除 |
| 编译身份 | 不含 KV 位宽 | `ceva.kv_bits` 进编译摘要，换位宽必须重编 |

　　档案 `ceva.kv_bits` 为 16 时（通用硬件、1e 档案）行为不变：KV 仍按 2 字节、不量化。

## 二、数据怎么流

```
档案 ceva.kv_bits
   │ 8
   ▼
标定：固定 6 条语料跑整模型，每层 K、V 各取 |x| 的 99.999% 分位除以 128，截到 fp16
   │
   ▼
KVRegionSpec(dtype_bytes=1, kv_scales={层号: (K scale, V scale)})
   ├──> build_kv_layout：每个 K、V 子块 = max_seq × head_dim × 1 字节
   ├──> plan_dpu：KV 区、常驻台账（每 token 每 KV head 128 字节）
   └──> sdpa_kv_info：命令 payload 带 kv_dtype、k_scale、v_scale
              │
              ▼
        sdpa_kernel
          写：新行 ÷ scale → 取整 → 截到 [-128, 127] → int8 落盘
          读：int8 × scale → fp16 → 矩阵乘、掩码、softmax（与原来相同）
```

## 三、改动的文件与函数

| 文件 | 函数或字段 | 改动 |
|------|-----------|------|
| `memory/kv_layout.py` | `KVRegionSpec.kv_scales`、`_validate_scales` | 新增字段与校验：int8 时每层必须有一对正的有限 scale |
| `memory/kv_layout.py` | `kv_specs_from_placement`、`kv_specs_from_strategy` | 透传 `kv_scales`，按各 DPU 持有的层切分 |
| `memory/kv_layout.py` | `format_kv_layout` | 打印元素类型与 scale 范围 |
| `quant/calibration.py` | `kv_scales_for_deployment` | 新增：按位宽给出每层 scale |
| `runtime/compile.py` | `compile_llama2` | 新增参数 `kv_scales` |
| `runtime/kernels.py` | `kv_quantize`、`kv_dequantize` | 新增 |
| `runtime/kernels.py` | `sdpa_kv_info`、`sdpa_kernel` | payload 带 KV 类型与 scale；读写分支 |
| `memory/mem_planner.py` | `tensor_pu_usage` | 删除 `kv_bits` 参数 |
| `genesim_bridge/placement_export.py` | `validate_tensor_pu_capacity` | 删除 `kv_bits` 参数 |
| `contracts/hardware_profile.py` | `compile_profile_sha256` | 摘要加入 KV 部署位宽 |
| `tune/steps.py` | `_real_compile` | 按档案传 KV 宽度与 scale |
| `scripts/export_pp_placement.py`、`scripts/phase_capacity_table.py` | 入口 | 同上；容量表删掉 `--kv-bits` |

## 四、关键结构

```python
@dataclass
class KVRegionSpec:
    dtype_bytes: int = 1                                # int8 时为 1
    kv_scales: dict[int, tuple[float, float]]           # 层号到 (K scale, V scale)，只有 int8 才有
```

　　执行计划里注意力命令的 payload 多出三个键：

```python
"sdpa": {"np_dtype": "float16",       # 计算精度
         "kv_dtype": "int8",          # KV 落盘的元素类型
         "k_scale": 0.04703, "v_scale": 0.00982,   # 本层的两个 scale，浮点 KV 没有这两个键
         ...}
```

## 五、已实施的测试

| 用例 | 判据 |
|------|------|
| `tests/test_kv_layout.py` 5 例新增 | int8 规格字节数减半、地址区间按 1 字节；缺 scale、scale 非正、浮点 KV 带 scale 都被拒；scale 按层切给各 DPU；int8 缓存按 1 字节落盘 |
| `tests/test_quant_calibration.py` 1 例新增 | 16 位返回 None，8 位返回截到 fp16 的每层 scale，其它位宽报错 |
| `tests/test_kernels.py` 2 例新增 | 量化往返误差不超过 scale 的一半；注意力内核在 int8 下 KV 区每元素 1 字节，输出等于用反量化后的 K、V 算出的注意力 |
| `tests/test_executor_batch.py` 5 例新增 | 小模型：KV 区减半、命令带 int8 与 scale；int8 必须带 scale；B=1、2 的 prefill 与解码对「同样量化 KV 的单卡 PyTorch」max<0.2、mean<0.02；MRAM 里的 K、V 行等于 fp16 版运行时落盘的同一行按 scale 量化 |
| `tests/test_mem_planner.py` 1 例新增、1 例参数化 | int8 的 KV 在三区与台账里按 1 字节登记；与 genesim 按 KV INT8 折算的审计字节相等 |
| `tests/test_placement_export.py` 1 例替换 3 例 | 容量门只比台账里的实物字节 |
| `tests/test_hardware_profile.py` 1 例新增 | KV 位宽变化会改编译摘要 |
| `tests/test_tune_steps.py` 1 例新增 | 编译入口按档案的位宽传 KV 宽度与 scale |
| `tests/test_executor_llama2_7b.py` 1 例新增 | 7B 规模：prefill 与两个解码步上，运行时相对量化参考的差不超过量化扰动的四分之一 |

## 六、组大小 32 档的重跑结果

　　落地后重跑了 12 条真多 batch 泳道，其余 11 条的读数与落地前逐位相同，只有单颗 SMPU 的组大小 32 由容量拒绝变为出数。

| 组大小 | 总时延 s | 首 token 时延 s | 每 token 时延 ms | 输出 tok/s | 规划占用 GB |
|--------|----------|-----------------|------------------|------------|-------------|
| 1（参照） | 1367.41 | 620.63 | 11850.8 | 1.50 | 3.88 |
| 2 | 1029.78 | 610.68 | 6650.8 | 1.99 | 4.00 |
| 4 | 861.71 | 606.22 | 4054.4 | 2.38 | 4.24 |
| 8 | 801.62 | 604.96 | 3120.5 | 2.55 | 4.72 |
| 16 | 785.72 | 606.30 | 2845.4 | 2.61 | 5.67 |
| 32 | 778.53 | 610.93 | 2660.3 | 2.63 | 7.58 |

　　规划占用取自各泳道编译产物 `placement.json` 里的容量表，预算 8 GB。组大小 32 的 KV 为 2.68 GB，按 2 字节规划时是 5.37 GB，合计会到 10.27 GB。读数全部走拟合链，权重搬运按每元素 2 字节计。

## 七、当前不足

- 量化本身有精度代价。按张量 scale 的 INT8 KV 相对不量化参考，logits 的平均绝对差在自然文本上约 0.10、随机 token 上 0.13 到 0.31，特殊 token 输入可到 1.2。这是量化方案的性质，不是实现误差。
- 对拍参考必须是量化后的模型，且 7B 上只能用相对判据。scale 由少数 outlier 决定，典型的 K、V 元素只占约 6 个整数码，运行时与 PyTorch 的 fp16 微差落在取整中点附近就会让整数码差 1。7B 用例的判据是：运行时相对量化参考的差不超过量化本身扰动的四分之一（实测 mean 4% 到 7%、max 2% 到 10%）。量化本身的精确性由小模型用例锁定。
- genesim 的 KV 请求字节仍由骨架 IR 的系数（每 token 每 KV head 256 字节）乘 `ceva.kv_bits` 折算，与本仓账本的实物字节相等，但两仓各自维护。
- 只做了 8 位 KV；权重侧的常驻位宽没有对应的运行时量化。

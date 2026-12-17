# 需求文档：KV INT8 落到编译产物与运行时

> 文档编号：request-kv-int8-runtime-20261210
> 创建日期：2026-12-10
> 关联项目：flagos-pim-compiler（主仓）、genesim（评测链）
> 关联文档：request-vendor-hw-baseline-20261208、request-true-multi-batch-eval-20261209

## 一、背景与问题

　　厂商的部署条件是权重 INT4、激活 INT8、KV INT8。档案字段 `ceva.kv_bits` 已经记录了 KV 部署位宽，但编译器只把它用在容量账本的折算上，编译产物和运行时里的 KV 仍然是每元素 2 字节：

- KV 布局与内存规划（`memory/kv_layout.py`、`memory/mem_planner.py`）按 2 字节规划，数据类型枚举只认 2 与 4 字节。
- 运行时注意力内核（`runtime/kernels.py` 的 `sdpa_kernel`）按计算精度 fp16 读写 KV，没有量化。
- TensorPU 容量账本靠 `kv_bits` 把请求字节折半，属于只改记账、不改实物的做法。

　　两条路径因此口径不一。单颗 SMPU 上 32 个并发请求能过容量门禁，而合批组大小 32 的图有 32 个 KV 槽，规划门禁按 2 字节算出 10.27 GB，被拒。

## 二、功能清单

| 编号 | 功能 | 优先级 |
|------|------|--------|
| R1 | KV 存储格式进编译产物：`ceva.kv_bits` 为 8 时，KV 布局、三区偏移、容量账本、放置 sidecar 的 KV 字节都按每元素 1 字节 | P0 |
| R2 | 每层 K、V 各带一个静态 scale，随编译结果落到执行计划的注意力命令里 | P0 |
| R3 | 运行时量化：新写的 K、V 行除以 scale 取整截断成 int8，读历史时乘 scale 还原成计算精度 | P0 |
| R4 | 删掉容量账本里按 `kv_bits` 折算的做法，账本只记实物字节 | P0 |
| R5 | 重跑单颗 SMPU 合批组大小 32 档，更新两份报告的真多 batch 小节 | P0 |

## 三、非功能需求

- scale 口径与厂商一致：按张量，每层 K、V 各一个 fp16 标量；标定取固定语料上 |x| 的 99.999% 分位除以 128，复用 `quant/calibration.py`。
- `ceva.kv_bits` 为 16 的档案（通用硬件、1e 档案）行为不变，KV 仍按 2 字节、不量化。
- 算子编译产物里读 KV 的注意力矩阵乘本来就按 8 位元素发出，各泳道的耗时读数不应因本需求变化，只变容量门禁。
- genesim 不改：它的 KV 请求字节来自骨架 IR 的系数（每 token 每 KV head 256 字节）乘 `ceva.kv_bits` 的折算，结果与本仓账本的实物字节相同。

## 四、验收标准

1. `ceva.kv_bits` 为 8 的档案下编译，KV 区字节数是 2 字节口径的一半；`ceva.kv_bits` 为 16 时字节数与改动前逐字节一致。
2. 执行计划的注意力命令带 KV 元素类型 int8 与本层 K、V 的 scale。
3. int8 要求下，MRAM 的 KV 区每元素恰为 1 字节，读回后按 scale 还原的值与写入值的误差不超过 scale 的一半。
4. INT8 KV 下，执行计划的输出 logits 与「同样做了 KV 量化的单卡 PyTorch」逐元素对齐，容差 max<0.2、mean<0.02。
5. 量化本身相对不量化参考的扰动有记录并设宽松上界。fp32 下实测：自然文本 mean 约 0.10、max 约 1.9；随机 token mean 0.13 到 0.31。
6. 容量账本不再有 `kv_bits` 参数；`scripts/phase_capacity_table.py` 不再有 `--kv-bits`。
7. 单颗 SMPU 合批组大小 32 档通过容量门禁并出数。

## 五、不做的事

- 不做 4 位 KV，不做按 head 或按 token 的 scale。
- 不改算子编译器里读 KV 的矩阵乘产物，不改 genesim 的容量核算。
- 不给权重侧的常驻位宽做对应的运行时量化（压缩常驻的蓝图仍只供仿真评估）。

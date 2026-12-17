# 核查记录：750 MHz 口径下 CEVA 拟合系数与逐层、逐指令代价的来源

> 文档编号：audit-ceva-750mhz-provenance-20261209  
> 创建日期：2026-12-09  
> 关联项目：flagos-pim-compiler、genesim、CEVA 工具链工作区  
> 触发问题：用户 2026-12-09 提问——硬件仿真器改到 750 MHz 后，decode/prefill 拟合系数是否已更新；未提交的硬件参数改动是否需要重跑 CEVA 并更新系数，以及每层、每条指令的计算、通信、DMA 代价

## 一、结论

1. **两档设备对齐系数已按 750 MHz 设备运行重标。** decode 系数 0.5760366852331383 对应设备仿真器每 token 19,234,242.8 周期，prefill 系数 3.1139980301949635 对应 261,121,141 周期；两条记录的 `device_counters` 都指向 `/data2/jgfeng_data2/ywci/ceva-runs/t7_750_dev_kv1024/run/performance_counters.txt`，文件存在且 sha256 与配置登记一致（本次已核）。已提交版本用的是 1250 MHz 设备运行的 18,846,471.6 周期（系数 0.56442）与 257,750,590 周期（系数 3.0738）。
2. **逐层代价已按 750 MHz 重导。** 相位代价表的 `hardware_context` 记录 `frequency_mhz=750.0`、`ddr_bytes_per_cycle=162`、`cycle_period_ns=1.3333`；decode 档来源是 `env/gc_w20` 的分析器输出，prefill 档是 `env/gc_w21` 的分析器输出，两份分析器文件的 sha256 分别等于系数记录里的 `m1_sha256`（decode `147742bc…`、prefill `956d4ca8…`），系数与逐层周期出自同一次 750 MHz 编译。
3. **分析器的周期数不随该频率设置变化，所以逐指令代价表不需要重拟合。** 证据两条。其一，750 MHz 目标配置 `env/targets_750/NPRM/m32k_vpu500_dtcm64_8m_1024k_4e/cnnha_upd_b.cfg` 与厂商原始发布包同名文件逐行比对，只有 `frequencyOfNPM=1250` 改成 `750` 这一行不同，`multipliers=8192`、`bytesInCycleExternalMemoryRead=162`、`bytesInCycleExternalMemoryWrite=162` 等全部相同。其二，已提交的 1250 MHz 冻结快照与当前 750 MHz 代价表逐层比 decode 周期，6528 个厂商定价算子里 6432 个逐 cycles 相同，总周期都是 33,390,656；另外 96 个是三个投影矩阵乘，差异来自本次把块首量化层的份额移给 QUANT，与频率无关。prefill 档的分析器和（每层 2,620,437）在已提交的 1250 MHz 证据与本版 750 MHz 证据里是同一个数。
4. **逐指令代价表以周期为单位，换算成时间用的是 750 MHz 的周期。** `contracts/profiles/ceva_64core_4e.json` 的 `cycle_costs` 里矩阵乘单价 1/4096 工作单元、读 DMA 37.4148 加 0.01307 周期每字节、写 DMA 0.3123 加 0.03033 周期每字节，都是对分析器逐任务数据的拟合，单位是周期；`pim.clock_period_ns=1.3333` 负责折成纳秒。真多 batch 泳道用的就是这条拟合链，其代价因此与 750 MHz 口径一致。
5. **通信代价不是 CEVA 实测，与频率无关，仍是假设。** Host 与 SMPU 之间两条方向的查表带宽取自 UPMEM 公开的通信压力曲线，启动延迟 500 纳秒与 HOST 中转 100 纳秒是工程假设，参数档案里对应行的来源标为 `fitted` 与 `assumption`。这部分没有 750 MHz 可更新，属于已知限制。
6. **现有 B=1 评测不需要重跑 CEVA。** 逐层周期、设备系数、硬件特征文件三者同源同口径。
7. **B>1 的厂商批量档位需要新的 CEVA 编译。** 厂商相位档位按单槽编译（decode `query_tokens=1`、prefill `query_tokens=256`），组形状 B>1 没有对应档位；要拿到厂商实测的批量代价，须按 B 重导 GML 图、重跑 GS 编译与分析器，再扩代价表档位。本次真多 batch 评测走算子编译器逐档产物加 750 MHz 拟合表，报告已标注来源。

## 二、证据表

| 项目 | 取值 | 来源 | 核对方式 |
|---|---|---|---|
| 750 MHz 目标配置 | 与厂商原始配置只差 `frequencyOfNPM` 一行 | `/data/fjg/ceva/env/targets_750/.../cnnha_upd_b.cfg` 对厂商发布包同名文件 | `diff` 逐行比对 |
| 代价表编译频率 | 750 MHz，162 B/cycle，周期 1.3333 纳秒 | `genesim/models/llama2_7b_vendor_phase_in256_pp1.json` 的 `provenance.hardware_context` | 读文件 |
| decode 分析器产物 | sha256 `147742bc…` | 代价表 `provenance.profile_json`，等于系数记录 `m1_sha256` | 两处摘要比对 |
| prefill 分析器产物 | sha256 `956d4ca8…` | 同上 | 两处摘要比对 |
| decode 设备计数 | 19,234,242.8 周期，系数 0.5760366852331383 | `t7_750_dev_kv1024/run/performance_counters.txt` | sha256 与登记值一致 |
| prefill 设备计数 | 261,121,141 周期，系数 3.1139980301949635 | 同一次运行 | 同上 |
| 逐层 decode 周期跨频率一致 | 6432 个算子逐 cycles 相同，总和均为 33,390,656 | 已提交的 `tests/data/vendor_phase_gt_v2/snapshot/llama2_7b_vendor_phase.json`（1250 MHz）对当前 `llama2_7b_vendor_phase_in256_pp32.json`（750 MHz） | 逐算子脚本比对 |
| 分析器和跨频率一致 | decode 每层 1,043,458，prefill 每层 2,620,437 | `contracts/profiles/ceva_64core_4e.json` 已提交版本与工作区版本的系数证据文字 | 两版文字比对 |
| 硬件特征文件 | 时钟 1.3333 纳秒、800 GB/s、激活与 KV 8 位、乘法器 8192 | `contracts/profiles/ceva_64core_4e.json` | 读文件 |

## 三、对两个提问的直接回答

- **问：仿真器改到 750 MHz，拟合系数更新了吗？** 更新了。decode 与 prefill 两档系数都改用 750 MHz 设备运行的计数重新推导，逐层周期来自 750 MHz 的 GS 编译与分析器，见结论 1、2。
- **问：要不要重跑 CEVA，再更新系数和每层、每条指令的计算、通信、DMA 代价？** 对现有单请求评测不需要：系数与逐层周期已经重跑并更新；逐指令代价以周期计，分析器周期数不随这个频率设置变化，无需重拟合；通信代价本来就不是 CEVA 实测，没有可更新的 750 MHz 数值。对真多 batch 需要：厂商批量档位要按 B 重编并重跑分析器，本次没有做，真多 batch 读数来自拟合链。

## 四、未做的直接核对

- prefill 档没有做跨频率的逐层比对，盘上已没有 1250 MHz 的 in256 prefill 代价表；结论依据是配置只差一行、decode 档逐层一致、两版证据里 prefill 分析器和相同。
- 设备仿真器在两个频率下的周期数相差约 2%（decode 18,846,471.6 对 19,234,242.8），没有拆分其中多少来自频率、多少来自运行间波动。

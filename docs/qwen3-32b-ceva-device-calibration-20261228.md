# Qwen3-32B CEVA 设备级拟合系数标定记录

日期：2026-12-28

## 1. 结论

本次用独立单层设备运行补齐 Qwen3-32B 的 CEVA 拟合系数，结果如下。

| 阶段 | Qwen3-32B 实测层 | 等效 64 层设备周期 | 64 层分析器周期 | 设备对齐系数 |
|---|---:|---:|---:|---:|
| decode@1024 | 第 0 层 1,258,390 周期；第 31 层 1,243,211 周期 | 82,000,193 | 149,316,544 | 0.549170 |
| prefill@256 | 第 0 层 11,348,525 周期 | 726,450,058 | 536,667,584 | 1.353631 |

按新系数对厂商分析器折算的结果如下：

- decode：单层 0.493 ms，其中计算 0.275 ms、DMA 0.218 ms；64 层 31.55 ms；单颗 SMPU 折算解码速率 31.7 tok/s。
- prefill：单层 2.847 ms，其中计算 0.647 ms、DMA 2.200 ms；64 层 182.2 ms。

原 Llama2-7B 设备系数为 decode 0.576037、prefill 3.113998。本次 Qwen3-32B 的系数由其自身单层设备周期推导；与旧假设相比，decode 降 4.7%，prefill 降 56.5%，把 Llama2-7B 的 prefill 系数直接外推到 Qwen3-32B 会把分析器折算的 prefill 时延高估约 2.3 倍。47 条 phase 域泳道仍在既有结果中按原始 GS 周期计费，未套用新系数，也未重跑。

## 2. 标定方法

1. 在 CEVA 独立推理程序 `dsp_app` 的 `HandleInferenceMessageStandalone` 中加入 CSL 定时器：用 `TIMER_allocate64` 分配 64 位自由运行计数器，在 `device_->executeSubgraph` 前后用 `TIMER_read64` 读取，只统计子图执行周期，不含 `initDevice` 与 Registry 加载。改动位于 `/data/fjg/ceva/src/vbu_npm_system/dsp_app/src/npmc_app.cpp`，原文件备份为 `npmc_app.cpp.pre_cal_timer`。标定完成后已恢复原件并重编 `dsp_app0.elf`，插桩源码、原版与 diff 归档在 `/data/fjg/flagOS/tmp/ceva-qwen3-factors-20261228/npmc_app.cpp.instrumented`、`npmc_app.cpp.pre_cal_timer` 与 `npmc_app_timer.diff`。
2. 用 `scripts/compile_gml.py` 在 750 MHz 目标 `m32k_vpu500_dtcm64_8m_1024k_4e` 下把单层 GML 编成 Registry，再由 `scripts/standalone_ini.py` 生成独立 ini。每个并行运行使用独立的 `dsp_app0.elf` 与 `vpu_runtime.elf` 副本，避免 profiler 输出覆盖。
3. Qwen3-32B 运行 decode@1024 的第 0 层和第 31 层、prefill@256 的第 0 层；同时用同一方法运行 Llama2-7B 的 decode 第 0 层、第 31 层与 prefill 第 0 层，与 t7_750_dev_kv1024 的整机 `performance_counters.txt` 对齐，求出单层到整机的层间修正系数。

## 3. 周期与修正计算

Llama2-7B 整机设备锚点来自 `/data2/jgfeng_data2/ywci/ceva-runs/t7_750_dev_kv1024/run/performance_counters.txt`：

- decode 整机每步均值为 19,234,242.8 周期，除以 32 层为 601,070.0875 周期/层；单层实测第 0 层 558,144 周期、第 31 层 615,424 周期；两层均值 586,784.0 周期；层间修正 = 601,070.0875 / 586,784.0 = 1.024346。
- prefill 整机 261,121,141 周期，除以 32 层为 8,160,035.65625 周期/层；单层实测第 0 层 8,158,413 周期；层间修正 = 8,160,035.65625 / 8,158,413 = 1.000199。

Qwen3-32B 推导：

- decode 单层实测第 0 层 1,258,390 周期、第 31 层 1,243,211 周期；两层均值 1,250,800.5 周期；乘 Llama2-7B 层间修正得等效单层均值 1,281,253.0 周期，64 层等效总周期 82,000,193；分析器单层 2,333,071 周期，64 层总周期 149,316,544；系数 = 82,000,193 / 149,316,544 = 0.549170。
- prefill 单层实测第 0 层 11,348,525 周期；乘 Llama2-7B 层间修正得等效单层均值 11,350,782.1 周期，64 层等效总周期 726,450,058；分析器单层 8,385,431 周期，64 层总周期 536,667,584；系数 = 726,450,058 / 536,667,584 = 1.353631。

## 4. 单层设备运行明细

| 模型 | 阶段 | 层 | 实测周期 | 运行日志 | 结果 |
|---|---|---|---:|---|---|
| Qwen3-32B | decode@1024 | 0 | 1,258,390 | `../ceva/runs/qwen3_fit_device/out_decode/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |
| Qwen3-32B | decode@1024 | 31 | 1,243,211 | `../ceva/runs/qwen3_fit_device/out_decode31/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |
| Qwen3-32B | prefill@256 | 0 | 11,348,525 | `../ceva/runs/qwen3_fit_device/out_prefill_flat/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |
| Llama2-7B | decode@1024 | 0 | 558,144 | `../ceva/runs/qwen3_fit_device/out_llama_decode/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |
| Llama2-7B | decode@1024 | 31 | 615,424 | `../ceva/runs/qwen3_fit_device/out_llama_decode31/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |
| Llama2-7B | prefill@256 | 0 | 8,158,413 | `../ceva/runs/qwen3_fit_device/out_llama_prefill/run.log` | DEVICE_EXEC_CYCLES，Inference completed successfully |

## 5. prefill Registry 编译修复

Qwen3-32B prefill 第 0 层的原始 GML 在厂商 test_app 的 BMAN 校验阶段报 `validate_bman(240): exp_num_bsize must be bigger than the actual`，失败原因为 L2A 任务 17 的逐个 RMSNorm 形状变化：`RMSNorm_params_347` 入边形状是 `1x1x2048x128`，出边是 `1x1x256x1024`。

本次采用的修复是只改 GML 中 `view_1 -> RMSNorm_params_347` 一条入边的 dims 为 `1x1x256x1024`，使 RMSNorm 的输入输出形状一致。修改后的包位于 `/data/fjg/ceva/bundles/qwen3_fit_prefill_flatnorm`，编译产物位于 `/data/fjg/ceva/runs/qwen3_fit_pre_flatnorm`，通过原始 test_app 的 BMAN 校验并在设备运行中正常完成。修复只改变该逐头归约节点的归一化宽度，RMSNorm 相位周期可能与原始逐头形状存在差异，未单独量化；但 prefill 总周期的主要部分仍为矩阵乘与 DMA。

另尝试过三种失败路径，未用于本结果：原形状带 BMAN 校验失败；`useBman=0` 目标档运行时报 SequencerBytesFIFO 与空传输错误；只跳过 BMAN 校验的 patched test_app 生成的 Registry 在设备运行时因 System DMA 源维循环错误中止。

## 6. 不确定度与限制

- decode 第 0 层与第 31 层实测相差约 1.2%，Llama2-7B 同行修正为 +2.4%。若不修正，两层原始比值范围为 0.5329 到 0.5394；若仅按第 0 层套用 Llama2-7B 第 0 层到整机修正，则为 0.5809。本文取两层均值加修正后的 0.549170，建议按约 0.533 到 0.581 的边界理解。
- prefill 只测了第 0 层；Llama2-7B 的 prefill 第 0 层与整机 32 层均值偏差小于 0.02%，但 Qwen3-32B 未测更多 prefill 层，且存在上述 k_norm 形状修复。prefill 系数的层间与形状不确定度大于 decode；64 层整机均未做设备仿真。
- 未运行 Qwen3-32B 完整设备推理程序，也没有整机 `performance_counters.txt`。本次结果来自单层独立运行，不是完整的 Qwen3-32B 设备端到端吞吐。
- 47 条 phase 域泳道结果为本次标定之前已完成的原始 GS 周期结果，未按新系数重算；若以后套用新系数，绝对时延会改变，但相对趋势不变。
- 厂商分析器采样为 750 MHz 目标树对第 0 层 decode@1024 与 prefill@256 的 L2A profile；设备系数只在匹配的 shape 与 workload 下有效。

## 7. 产物与复现线索

- 标定汇总：`/data/fjg/flagOS/tmp/ceva-qwen3-factors-20261228/calibration.json`。
- 可直接填入 tune YAML `simulation.vendor_device_factors` 的系数记录：`/data/fjg/flagOS/tmp/ceva-qwen3-factors-20261228/vendor_device_factors.json`，配套推导计数文件为 `derived_performance_counters_decode.txt` 与 `derived_performance_counters_prefill.txt`。
- 设备运行目录：`/data/fjg/ceva/runs/qwen3_fit_device/`，含 `out_decode`、`out_decode31`、`out_prefill_flat`、`out_llama_decode`、`out_llama_decode31`、`out_llama_prefill`。
- 计时器源码 diff、插桩源码与插桩 ELF：`/data/fjg/flagOS/tmp/ceva-qwen3-factors-20261228/npmc_app_timer.diff`、`npmc_app.cpp.instrumented`、`dsp_app0_instrumented.elf`；CEVA 工作区源码已恢复并重编。
- 报告：`/data/fjg/flagOS/flagos-pim-compiler/docs/面向CEVA的模拟器性能瓶颈分析报告-20261228.docx`。

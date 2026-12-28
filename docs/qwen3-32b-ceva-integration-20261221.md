# Qwen3-32B 稠密模型集成与 CEVA 性能评测适配记录

> 日期：2026-12-21（2026-12-22 复验更新）
> 2026-12-28 更新：prefill Registry 的 BMAN 阻塞与 Qwen3-32B 设备系数标定已完成，见文末第八节。
> 关联仓库：flagos-pim-compiler（`/data/fjg/flagOS/flagos-pim-compiler`）、genesim（`/data/fjg/flagOS/genesim`）、FlagTree（`/data/fjg/flagOS/flagOS-installers/FlagTree`，无改动）、厂商工作区（`/data/fjg/ceva`）

## 一、集成范围与来源

从 `/data2/jgfeng_data2/ywci` 三个仓库的已提交代码（flagos-pim-compiler `main@3bfba56`、genesim `fjg-dev@f8bd9c0`、FlagTree `develop@a53187033`）集成 Qwen3-32B 稠密模型适配代码到 `/data/fjg/flagOS` 配套仓库，保留 fjg 侧既有的 CEVA 性能链路提交。

- flagos-pim-compiler：在 `bcde124` 上用三方合并方式合入 `3bfba56`（`ddb824a` 之后的 Qwen3 评估与 CEVA 工作流提交），冲突文件 13 个按两方语义合并：`contracts/compile_slots.py` 同时保留 `kv_heads` 与合批 `batch_rows`；`gml_bridge/ceva.py`、`gml_bridge/from_fx.py` 合并 GQA/逐头归一化与 G 行合批；`scripts/run_full_pipeline.py` 合并 `_pimir_ir_name()` 与末尾 RMSNorm 折算；`scripts/run_phase_bench.sh` 以 fjg 新编排为主体接入 Qwen3 模型隔离、合法切分 pp16/pp32/pp64、模型根目录与 qwen3 因子覆盖；`scripts/harvest_phase_results.py` 以 fjg 审计/闭合主体接入 `--root` 与按目录发现策略泳道；`scripts/phase_capacity_table.py`、`scripts/harvest_phase_results.py`、`scripts/dimm_roofline_sweep.py`、`scripts/tokens_target_roofline.py`、`scripts/export_pp_placement.py` 合并 Qwen3 几何与部署位宽口径。
- genesim：在 `08f19d9` 上合入 `20f4334`、`8b0810c`、`f8bd9c0`，无冲突；`run_all.sh` 保留 fjg 本地站点路径（`/data/fjg/flagOS/flagOS-installed` 与本地 Llama-2-7b-hf），仿真输出按模型命名隔离。
- FlagTree：两树一致（`a53187033`），不需要改动。
- 文档：合入 ywci 的 Qwen3 设计/实施/评审文档与 `examples/tune/phase_bench_strategy_pp64.yaml`；fjg 已删除的 `docs/decisions.tsv`、`scripts/run_phase_bench_chain.sh`、`scripts/run_phase_sweeps_parallel.sh` 维持删除。

## 二、CEVA 厂商工作区适配

Qwen3-32B 的 decode 第 0 层 GML 在厂商 GC+L2A 编译中暴露两处适配点：

1. L2A `networkx2L1Dumps.py` 的 `matmul_b` 过滤使用子串判断，Qwen3 的激活缓冲 `buffer283` 命中权重缓冲 `buffer28` 的子串，导致 `create_dummy_dump_part_f` 空候选崩溃。已改为精确不等比较，并把修补后的源文件放到 `ceva/src/onnx_adapter/networkx2L1Dumps.py`（原版存 `.orig`）。
2. 新增 `ceva/scripts/patch_l2a_slot.py`，把工作区 `src/` 下已修补的 `cyclic_buffer.py`、`memory_devices/L2.py`、`onnx_adapter/op_splitting.py`、`onnx_adapter/networkx2L1Dumps.py` 同步进 GC 工作槽，并把 `build_utils.py` 的 `--layer_by_layer True` 恢复为 `False`（整图 profile 口径，与 Llama2 sidecar 采集一致）；`gc_worker.sh` 在槽初始化后自动调用该脚本。

适配后结果（750 MHz 目标树）：

- decode@1024 槽：第 0 层整图编译 47 秒成功，生成 `SubgraphRegistry.bin` 与 808 相位 profile JSON。
- prefill@256 行：L2A 整图分析完成并写出 808 相位 profile JSON（16.6 MB）；test_app 的 `prepareRegistry` 在 BMAN 处失败，Registry 尚未生成，厂商 phase sidecar 与整机扫描仍待闭环。

## 三、Qwen3-32B 性能证据与折算

1. 模型几何：32.762B 参数、64 层、查询头 64/KV 头 8、head_dim 128、hidden 5120、intermediate 25600、vocab 151936、tie_word_embeddings=false；FP16 权重 65.524 GB，部署位宽（线性 4 位、lm_head/词嵌入 8 位）17.160 GB；INT8 KV 每 token 整模型 128 KiB，每请求（补齐 256、O=64，319 位置）0.0418 GB。
2. 分析器实测（750 MHz，4e 目标）：decode 单层 2,333,071 周期（compute 529,212、DMA 1,959,893），prefill 单层 8,385,431 周期（compute 2,877,018、DMA 10,289,848）。
3. 按 genesim `_vendor_phase_metrics` 同一公式折算（计算/DMA 分量按编译点 121.5 GB/s 与目标 800 GB/s 分拆；设备系数沿用 Llama2-7B 的 decode 0.576、prefill 3.114 作为拟合假设）：decode 单层 0.517 ms（计算 0.289 + DMA 0.228）、满 64 层 33.1 ms、30.2 tok/s；prefill 单层 6.551 ms（计算 1.489 + DMA 5.062）、满 64 层 419.2 ms。同一公式回放 Llama2-7B 单颗 SMPU：decode 8.12 ms 对实跑 8.32 ms（偏差 2.4%），prefill 70.47 ms 对实跑 89.46 ms（偏差 21.2%）。
4. 容量：单颗 SMPU 8 GB 对两种权重都超限，单颗不可部署；FP16 纯流水仅 pp16（5.62 GB）、pp32（3.59 GB权重+KV 下界）、pp64（2.57 GB）通过，pp8 为 9.69 GB 超限；W4A8 下界降到 pp4（5.35 GB）。pp32 编译器实测规划权重 3343.79 MiB、算子分块 1493.18 MiB、合计 4840.17 MiB（预算 7629.39 MiB）。
5. 设计变量：`dimm_roofline_sweep.py` 对 Qwen3-32B 出 17 行单条 DIMM 估算表，目标档主机接口 51.2 GB/s、片内 12.8 TB/s、FP8 786.432 TFLOPS 时 TTFT 5,432.9 ms、TPOT 140.35 ms、输出 229 tok/s。

## 四、验证记录

| 验证项 | 结果 | 备注 |
|---|---|---|
| 快速回归 `pytest tests/ -q -k "not llama2_7b"` | 通过，3265 passed、11 skipped（201.40 秒） | 2026-12-22 复跑；日志 `/tmp/pytest_quick_final2.log` |
| Llama2 7B 全量 `pytest tests/ -q -k "llama2_7b"` | 通过，49 passed（1697.47 秒） | 2026-12-22 复跑；日志 `tmp/qwen3-32b-verification-20261222/pytest-llama2_7b-full-20261222.md` |
| `python scripts/run_full_pipeline.py --num-stages 4` | 通过，total_time_s=2030.456、3.981 tokens/s | 2026-12-21 日志 `tmp/qwen3-32b-verification-20261222/full-pipeline-llama2-20261221.log`；`test-results/full-pipeline/work/results/summary.json` |
| Qwen3 编译链 `run_full_pipeline.py --num-stages 8 --model qwen3-32b --skip-simulation` | 通过，26116 个算子、448 个 GEMM、24 种 pim mlir、pimir 精化完成 | 2026-12-22 日志 `tmp/qwen3-32b-verification-20261222/qwen3-full-pipeline-skip-sim-20261222.log`；产物在 `test-results/full-pipeline-qwen3-32b/work/models` |
| Qwen3 真实权重对拍 `pytest tests/ -q -m qwen3_32b -n 0` | 通过，9 passed、3330 deselected（2462.51 秒） | 2026-12-22 复跑；日志 `tmp/qwen3-32b-verification-20261222/pytest-qwen3_32b-20261222.log`；含全模型 64 层 prefill/decode、KV 对齐、容量与无回退检查 |
| genesim `./run.sh --test` | 通过 | 全部套件通过（All test suites passed）；日志 `/tmp/genesim_test_merged.log` |
| genesim `./run_all.sh` | 通过，Token throughput 4.000 tokens/s | 2026-12-21 完成，仿真 3291 秒；日志 `/tmp/genesim_run_all.log` |
| Qwen3 单请求拟合链仿真 | 完成：总时延 194.395 s、TTFT 87.22 s、TPOT 1.701 s、输出 0.329 tok/s | 32 颗 SMPU、pp32、32 级流水；`test-results/ceva-phase-bench-qwen3-32b/single-fitted/`；聚合 `aggregate.json`（SHA-256 a8efc210…） |
| 报告机械校验 | 瓶颈报告 check_report 0 错、check_docx 0 错；单颗报告 check_report_docx FATAL 0、WARN 0 | `docs/面向CEVA的模拟器性能瓶颈分析报告-20261221.docx`、`docs/单颗SMPU与Orin-Nano端侧推理对比-qwen3-32b-20261221.docx` |

## 五、已知不足与后续

1. Qwen3-32B 厂商 prefill Registry 仍在 BMAN 阻塞，厂商 phase sidecar 无法覆盖全部算子（骨架 IR 与厂商 GQA 逐头子图存在形状域差异），整机 64 请求扫描与通信/访存/时钟/并发/真多batch 泳道均未发射，报告中如实标为待测。
2. 设备系数与 DMA 800 GB/s 折算沿用 Llama2-7B 标定，缺少 Qwen3-32B 设备程序，绝对值不确定度约 30%。
3. 单颗 SMPU 与 Orin Nano/RK1828 的对比因三者 8 GB 平台均不公布 Qwen3-32B 读数，报告按容量拒绝与跨条件量级参考处理，不做同模型倍数计算。

## 六、2026-12-22 收尾修订

1. 补齐合入暂存：冲突文件按工作树内容 `git add` 完成，`git ls-files -u` 清零，两仓改动均已暂存、未提交。
2. 生成 Qwen3 聚合来源：`python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench-qwen3-32b` 产出 `aggregate.json`（single-fitted 泳道 status=success，score=194.395376），单颗报告的 `[4]` 证据引用其 `lane` 字段与真实 SHA-256。
3. 单颗报告修订：删除模板表 4 中重复的 4 行（G=1/2/4/8/16），2048/64 行与容量拒绝结论统一为不适用，128/128 容量段改为 B=1 与 B=64 两个统计范围分列，证据路径按 work_root 相对化。
4. 瓶颈报告修订：修正表 6 pp32 合计（5.155 GB）与 3.3 节编译器规划数值（4840.17 MiB 即 5.075 GB、余量 2.92 GB、墙位 B=396），修正表 2 的 DIMM 笔误，在 4.7 节与表 17、表 21 纳入 32 颗 SMPU pp32 单请求拟合链读数（证据 E18）。
5. 两份报告的机械校验均为 0 错误 0 警告；数据台账见 `tmp/ceva-single-dpu-qwen3-32b-20261221/数据台账.md`。
6. 2026-12-22 在 `/data/fjg/flagOS` 复验 `run_full_pipeline.py --num-stages 8 --model qwen3-32b --skip-simulation` 通过，生成 `qwen3_32b_pimir.ir` 与 `qwen3_32b_tp8_pp8_placement.json`，并复制到 `genesim/models/` 与 `genesim/traces/qwen3_32b.trace`，供 `./run_all.sh --model qwen3-32b` 直接消费。
7. 验证日志与 pytest 结果归档在 `tmp/qwen3-32b-verification-20261222/`。

## 七、2026-12-22 CEVA 评测链路功能修复

1. `genesim_bridge/phase_mapping.py` 支持 Qwen3-32B 结构：GQA 的 K/V 缓冲两种布局（解码 `[1,kv_heads,KV,head_dim]` 与预填充 `[1,1,KV,kv_heads*head_dim]`）按 kv 头切片匹配；RMSNORM 由按节点次序改为按宽度加下游投影角色对位；RoPE 按 Q/K 角色分派到对应厂商 rope 节点；预填充 profile 的 `mha_mask_*` 层名别名回 `mha_masking_*` GML 节点。新增对应单测，`tests/test_phase_mapping.py` 与 `tests/test_vendor_phase_costs.py` 共 139 条通过。
2. `tune/config.py` 修复空映射覆盖被深合并忽略：`--vendor-device-factors '{}'` 现在会清空 YAML 中其他模型的设备系数，不再把 Llama2 的 `m1_sha256` 带入 Qwen3 仿真；新增单测通过。
3. 用上述修复从 Qwen3 decode@1024 / prefill@256 的 750 MHz 分析器 profile 导出 pp16/pp32/pp64 三份 vendor phase sidecar，均为 `mapped_ops=399、replicated_ops=25137、absorbed=64、view=515、gaps=0`，落到 `genesim/models/qwen3_32b_vendor_phase_in256_pp{16,32,64}.json`。
4. 已启动 Qwen3 性能泳道：基线 pp32、pp16、pp64（64 请求、12288 token），仿真进程正常运行；单泳道仿真预计数小时，其余扫描泳道待基线结果后发射。

## 八、2026-12-28 设备系数标定完成

1. 用插桩 CSL 64 位定时器的独立 `dsp_app` 单层设备运行完成 Qwen3-32B 拟合系数标定：decode@1024 第 0 层 1,258,390 周期、第 31 层 1,243,211 周期，经 Llama2-7B 同位置层间修正后得到 decode 系数 0.549170；prefill@256 第 0 层 11,348,525 周期，修正后得到 prefill 系数 1.353631。原 Llama2-7B 整机标定锚点为 decode 0.576037、prefill 3.113998。
2. prefill Registry 的 BMAN 阻塞已清除：原图 `view_1 -> RMSNorm_params_347` 入边形状 `1x1x2048x128` 与出边 `1x1x256x1024` 不一致，导致任务 17 的 BMAN 计数校验失败；把该入边改为 `1x1x256x1024` 后原始 test_app 的 BMAN 校验与设备运行均通过。修复包在 `/data/fjg/ceva/bundles/qwen3_fit_prefill_flatnorm`，产物在 `/data/fjg/ceva/runs/qwen3_fit_pre_flatnorm`。该修复会改变 k_norm 的归约宽度，周期影响未单独量化。
3. 新系数只更新分析器折算与报告参数，47 条 phase 域泳道仍保留原始 GS 周期结果，未按新系数重跑。新系数记录已通过 genesim loader 校验，覆盖 7 份 Qwen3-32B sidecar，见 `/data/fjg/flagOS/tmp/ceva-qwen3-factors-20261228/vendor_device_factors.json`。
4. 标定记录见 `docs/qwen3-32b-ceva-device-calibration-20261228.md`，更新后的瓶颈报告见 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261228.docx`。

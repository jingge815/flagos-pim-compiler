# 技术说明：权重部署常驻位宽与第二轮评测补全（2026-12-06）

## 一、背景与目标

厂商 GS 编译输出里，transformer 各线性层的权重是每元素 4 位（4096×4096 的层
`layer_weights_byte_count` 为 8,388,608 字节），lm_head 是每元素 8 位（权重注册表
131,076,188 字节）。合并后的编译器仍按 FP16 核算权重容量，pp2 泳道因此在图编译前的
TensorPU 门禁被拒（10.22 GB > 8 GB），前版报告把 pp2、pp1 记为不可行，批量扫描、
三个粒度的主场景、单颗 SMPU 的终端部署场景与单条 DIMM 的设计变量都留空。

本轮做三件事：容量按部署位宽核算并实测 pp2 与 pp1 各档；把前版留空的表全部用实测或
按算子估算补数；所有表在最终代码上重跑。多 batch 评测按并发数 B 与容量两个可行维度
展开，合批执行因缺厂商 B 行编译档不在本轮范围。

## 二、设计

三个量必须分开：数值类型（FX 图的 `dtype`，决定执行与激活字节）、GML 容器宽度
（int4 一字节存一个值，`dtype_bytes("int4") == 1`）、部署常驻位宽（GS 压缩后器件上
实际占的位数）。本轮新增的只是第三项，前两项一字未动。

| 位置 | 改动 |
| --- | --- |
| `contracts/dtypes.py` | 新增 `WeightResidency`（linear=4、lm_head=8、embedding=8，按权重名归类，norm 返回 None）与 `residency_bytes`；`RESIDENCY_BITS = {4, 8}` |
| `contracts/pim_tensor_spec.py` | `PIMTensorSpec` 末尾新增 `residency_bits`，只允许标在常驻 DPU 的权重上 |
| `graph/spec_prop.py` | `propagate_specs(weight_residency=)`，`_weight_spec` 按策略给常驻权重标注 |
| `runtime/compile.py` | `compile_llama2(weight_residency=)`；`write_weight_shards` 遇到压缩常驻的蓝图直接抛，主机编排器只能搬运数值类型的完整字节 |
| `memory/mem_planner.py` | 新增 `weight_bytes(detail, spec)`，权重区打包、峰值与常驻台账三处改用它 |
| `genesim_bridge/placement_export.py` | 两个导出入口透传策略，放置 sidecar 顶层写 `weight_residency` |
| `tune/config.py`、`tune/steps.py`、`tune/inputs.py` | `model.weight_residency` 进配置、生效配置（只在给了策略时写键，未给时与原来逐字节一致）与编译身份；`_real_compile` 透传；`RequestBound` 新增 `padded_prompt_tokens`，KV 峰值与上下文上界按补齐后的 prefill 行数计（厂商图按 256 行执行，补齐位置占 KV 槽，每请求 319 个位置），与 genesim 运行时检查同口径 |
| genesim `gene_sim_scheduler.py` | `_apply_weight_residency`：按 sidecar 的策略把权重边的常驻与首次加载字节乘 bits/16，只许调一次；`_residency_bits_for` 与主仓 `bits_for` 是同一份归类规则 |
| `scripts/phase_capacity_table.py` | 新增：按 pp 与 B 核算单 SMPU 容量，走与调优泳道同一道门禁 |
| `scripts/dimm_roofline_sweep.py` | 新增：单条 DIMM 三组设计变量的按算子估算，权重字节按部署位宽（线性层 4 位、lm_head 8 位），KV 与激活按 FP16，受限资源分主机接口、片内带宽、算力三类 |
| `scripts/run_phase_bench.sh` | 新阶段 `strategypp1b32`、`strategypp1b16`、`strategypp1b1`、`singlesmpu`、`batch`、`batchN`；`all` 扩到 37 个任务，pp1 的 B=64 与 B=32 档按容量门禁预期被拒，只作单独阶段不进 `all` |
| `scripts/harvest_phase_results.py` | 策略维度表收 pp1 各档与终端部署档，新增批量维度表 |
| `examples/tune/` | 新增 `phase_bench_batch{2,4,8,16,32,128}.yaml`、`phase_bench_strategy_pp1_b32.yaml`、`phase_bench_strategy_pp1_b1.yaml`、`phase_bench_single_smpu_out128.yaml`；`phase_bench_strategy_pp2.yaml` 改正 sidecar 引用（原误指 pp8）并加 `weight_residency`；`phase_bench_strategy_pp1.yaml` 去掉放宽容量的硬件覆盖，改按位宽核算 |

```
tune 配置 model.weight_residency ──► compile_llama2 ──► propagate_specs ──► spec.residency_bits
        │                                                                        │
        │                                        mem_planner.weight_bytes ◄──────┘
        │                                                │
        ▼                                                ▼
  编译身份 compile_key                        权重区 / 容量台账 ──► 放置 sidecar
                                                                                 │
                                            genesim _apply_weight_residency ◄──┘
```

## 三、验证记录（2026-12-06，本机 CPU 版 torch）

pp1 的 B=32 档先在仿真器运行时被拒（8.72 GB）：规划器的 KV 峰值按真实提示长度
128+64−1=191 个位置计，genesim 按补齐后的 256+64−1=319 个位置计。修正规划器后两边的
每请求 KV 同为 0.167 GB，pp1 的可行边界是 B 不超过 16；这项修正改编译键，须等基线
与扫描泳道都发射之后再落到代码上。

| 步骤 | 结果 |
| --- | --- |
| 新增用例 | `tests/test_weight_residency.py` 7 例、`tests/test_tune_config.py` 增 2 例、`tests/test_dimm_roofline_sweep.py` 4 例、`tests/test_run_phase_bench.py` 按新阶段更新、`tests/test_tune_steps.py` 与 `tests/test_tune_inputs.py` 各增补齐 KV 一例；genesim `tests/sim/test_weight_residency.py` 6 例 |
| pim-compiler 快速回归 `pytest tests/ -q -k "not llama2_7b"` | 2730 通过、9 跳过（约 3 分 20 秒） |
| pim-compiler 7B 全量 `pytest tests/ -q -k "llama2_7b"` | 48 通过（25 分 38 秒；在 KV 修正前跑，该修正只动 tune/） |
| genesim `./run.sh --test` | 全部套件通过（仿真、预测器 7/7、DRAMsim3、UPMEM checker 49 例） |
| genesim `./run_all.sh`（单独跑） | 通过：场景配置由画像解析，10 个请求全部完成，仿真 4.89 tokens/s，CEVA 核使用 64/64；与全流程并发跑会被输入快照校验拒绝，两者共用 `genesim/models/llama2_7b_pimir.ir` |
| `python scripts/run_full_pipeline.py --num-stages 4` | 通过：全流程验证通过，4.97 tokens/s，与合并轮一致 |
| 多 batch 合批冒烟 `--num-stages 4 --batch 2,4 --groups 1,2 --max-requests 8` | 通过（pimir 域，32 分钟）：4 档逐组时间构成守恒全部通过，报告 `test-results/batch-sweep/report-b2-4g1-2.md`；确认合批路径在合并后代码上端到端可跑，但不是本报告的 phase 域读数 |
| 容量表 | 部署位宽下 pp32 到 pp2 在 B=64 全部通过（pp2 每 SMPU 7.38 GB），pp1 在 B=64 为 14.48 GB、B=32 为 9.13 GB 被拒，B=16 为 6.46 GB、B=1 为 3.95 GB；FP16 对照 pp2 12.37 GB、pp1 13.94 GB（未计 KV）被拒 |
| 评测泳道 | 40 条里 38 条成功，2 条是预期的容量拒绝（pp1 的 B=64 在编译期、B=32 在仿真器运行时）；与前版重合的 25 项读数逐位一致。新增读数：pp2 总时延 101.87 s（可行但比 pp4 慢，U 形最优仍在 pp8）；pp1 的 B=16 档 32.61 s、输出 31.4 tok/s，与 32 级流水的整机基线 31.9 tok/s 相当；批量扫描 B=1 到 128 的输出吞吐 21.2、25.7、28.7、30.4、31.1、31.8、31.9、31.9 tok/s，TPOT 随 B 线性增长；单颗 SMPU 输入 128、输出 128 档解码 74.1 tok/s |

## 四、不足

- pp1 的 B=64 档要靠 8 位 KV 的解码编译档放行，当前厂商档只有 FP16 KV。
- 单颗 SMPU 终端部署场景的输入 512 与 2048 档需要 prefill 512/2048 窗口与更长的 decode 窗口，现有厂商图只有 prefill 256 与 decode 1024 两档。
- 合批执行（closed batch B>1）在 phase 域缺 B 行的厂商编译档，`_check_vendor_stage_shape` 按设计拒绝跨形状回退，本轮不评测；DP 副本在 tune 策略空间与 phase sidecar 里都还没有入口。
- 单条 DIMM 的三组设计变量是按算子估算的设计空间上界，不含厂商引擎内部开销与查表链路，只用于相对比较。
- `run_phase_bench.sh` 在运行中被改写会让 bash 按旧偏移读文件而报语法错误，本轮为此杀掉了存活的包装进程；泳道结果由 `tune_pipeline.py` 落盘，未受影响。

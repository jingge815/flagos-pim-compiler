# 技术设计文档：真多 batch（closed batch）评测接入

> 文档编号：design-true-multi-batch-eval-20261209
> 创建日期：2026-12-09
> 关联需求文档：request-true-multi-batch-eval-20261209
> 关联项目：flagos-pim-compiler（主仓）、genesim
> 前置设计：design-multi-batch-20261121（closed batch 全链路）

## 一、总体设计

　　closed batch 的执行机制已在 2026-11-26 提交里实现：tune 之外由 `run_full_pipeline.py --batch B` 驱动，编译侧按相位出 M=B（decode）与 M=B×S（prefill）的算子产物，仿真侧 `scheduler.execution_microbatch_size=B` 在准入时把 B 条等长请求合成一个组请求。本设计只补 tune 评测链的接线与呈现，不改执行机制本身。

　　数据流如下：

```text
tune 配置 model.batch_size=B
  ├─ 输入校验：请求数整除 B，成员等长/等输出/初始 KV 相同
  ├─ 编译：export_placement_for_strategy(batch_sizes=(B,))
  │         └─ 算子按相位出 M=B / M=B×S 产物（FlagTree，既有能力）
  ├─ 仿真：生效 conf 写 scheduler.execution_microbatch_size=B
  │         └─ genesim 准入合成组请求，按 (phase,B) 产物计费
  └─ 结果：summary.json（组即请求）+ batch_metrics.json（逐组归因）
```

## 二、模块级设计

### 2.1 tune 配置（`tune/config.py`）

- `ModelConfig` 新增 `batch_size: int | None = None`。`None` 表示单请求路径，`to_json()` 不写该键，配置身份与现路径逐字节一致；给出时必须是 ≥2 的整数。
- `validate_workload_bounds` 增加组前提校验：请求数整除组大小；全部请求的 `(prompt_tokens, padded_prompt_tokens, initial_kv, output_tokens)` 一致。不满足在编译前抛 ValueError。

### 2.2 编译接线（`tune/steps.py`）

- `_real_compile` 把 `batch_sizes=((batch_size or 1),)` 传给 `export_placement_for_strategy`，逐档算子产物由既有链路真实编译。
- `build_sim` 在给组大小时写 `scheduler.execution_microbatch_size`，不写时保持基线 conf 的缺省值 1。

### 2.3 泳道与代价口径

- 新增 `examples/tune/phase_bench_closedbatch{2,4,8,16,32}.yaml`：机器规模沿用基线（32 DPU、32 级流水），轨迹用 64 请求等长档，组数分别为 32/16/8/4/2。另加 `phase_bench_fitted64.yaml`，同一负载、同一条链、组大小 1 的参照。
- 新增单颗 SMPU 一族 `phase_bench_smpu_closedbatch{2,4,8,16,32}.yaml` 与参照 `phase_bench_smpu_fitted_b1.yaml`：1 颗 SMPU 串行承担 32 层，32 个等长请求，配置从 `phase_bench_strategy_pp1_b32.yaml` 派生并保留 `weight_residency`（容量按部署位宽核算才放得下）。整机 32 级流水上组数少于流水级数时，瓶颈是流水填不满，单颗 SMPU 才是权重复用直接兑现的粒度。
- 这几条泳道不挂 `vendor_phase_file`：厂商相位档位按单槽编译（decode query_tokens=1、prefill 256），组形状 B>1 没有对应档位，接上会按"形状缺失须补编档位"直接报错。代价改走算子编译器逐档产物加 750 MHz 拟合表，报告把这条来源标注为"拟合链"。
- 初版拟合链的权重与KV搬运按每元素2字节计，`weight_residency`只进容量核算。2026-12-10起改为轨迹携带`deployment_bits`，线性层INT4、lm_head INT8、激活与KV INT8同时作用于容量与实际字节项；`pim.compile.bytes_per_element=2`仅是原语模板基准，不再代表部署字节。DMA固定启动成本与计算工作量不变。真多batch的绝对值仍不能与厂商黑盒档同列比较，只在族内比相对变化，表头必须写明。
- 组大小同时进编译键与仿真键：两个键的载荷是手写字段清单，新字段不写进去会在同泳道换档时命中旧缓存。
- 厂商批量档位（GS 按 B 重编 + 分析器重跑）列为后续任务，不在本条泳道内偷用单槽数值线性外推。

### 2.4 报告与技能

- 报告新增「真多 batch」小节与表格：并发请求档（batch-2 到 batch-128）与 closed batch 档（closedbatch-2 到 closedbatch-32）并列，表头写清两类定义与代价口径。
- 技能 `ceva-perf-ana`、`ceva-single-dpu-perf` 增加真多 batch 评测要求：后续评测必须两类 batch 都跑，报告须区分「并发请求」与「合并请求（closed batch）」。

## 三、文件级改动清单

| 文件 | 改动 | 关联需求 |
|---|---|---|
| `tune/config.py` | `ModelConfig.batch_size`；载荷条件写入；组前提校验 | F1 |
| `tune/steps.py` | 导出批次参数；仿真组大小开关 | F1 |
| `examples/tune/phase_bench_closedbatch{2,4,8,16,32}.yaml`、`phase_bench_fitted64.yaml` | 新增整机真多 batch 泳道与同链参照 | F2 |
| `examples/tune/phase_bench_smpu_closedbatch{2,4,8,16,32}.yaml`、`phase_bench_smpu_fitted_b1.yaml` | 新增单颗 SMPU 真多 batch 泳道与同链参照 | F2 |
| `scripts/run_phase_bench.sh` | 新增 `closedbatch` 阶段组（原子替换后生效） | F2 |
| `tests/test_tune_config.py`、`tests/test_tune_steps.py` | 新增配置解析、组前提、导出批次、仿真开关用例 | F1 |
| 报告任务目录 | 真多 batch 表格、定义段与证据号 | F3 |
| `~/.claude/skills/ceva-perf-ana`、`~/.claude/skills/ceva-single-dpu-perf` | 真多 batch 评测要求与定义区分 | F3 |
| `docs/` | 本需求、设计、实施与核查文档 | F4 |

## 四、验证方案

1. 单元：`pytest tests/test_tune_config.py tests/test_tune_steps.py`，覆盖解析、拒绝、导出参数、仿真开关与 B=1 不写键。
2. 集成：closedbatch-2 先跑通（编译产物带 M=2 档、仿真出数、`batch_metrics` 组数为 32），再并行其余四档。
3. 回归：既有 batch 泳道与单请求泳道的缓存键与读数不变；主仓 `pytest -k "not llama2_7b"` 无新增失败。
4. 报告：新版报告两类 batch 并列，附录登记每条泳道产物路径。

## 五、已知边界

- 厂商相位黑盒的批量档位未接入：报告的真多 batch 数字来自拟合链，与厂商黑盒档的数字不同源，表头必须写明，不能混在同列比较。
- `batch_metrics.json` 的归因口径沿用 genesim 已提交的 result_schema，不在本设计内改动。

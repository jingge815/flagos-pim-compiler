# 流水线、全量测试与 GeneSim 全流程并行解耦（2026-12-07）

## 背景与问题

2026-12-07 15:06 启动的一轮 `python scripts/run_full_pipeline.py --num-stages 4`
在 16:15 仿真算完后失败，结果没有落盘：

```
CEVA 输入快照登记的 config_source 内容已变化：
.../test-results/full-pipeline/ceva-config/ceva_64core_4e.yaml
（消费时 7337666b…，当前 7734b7b8…）
```

原因是同一时间在本仓跑的全量 pytest 中，有三个用例调用真实 `main()` 却没传
`--log-dir`，把流水线的仿真配置改写成了指向 `/tmp/pytest-of-*` 的路径。
仿真耗时 67 分钟，白跑一轮。

要求：下面三条命令可以并行运行，互不踩踏。

| 命令 | 说明 |
| --- | --- |
| `python scripts/run_full_pipeline.py --num-stages 4` | 图编译 → 算子编译 → 放置 → GeneSim 仿真 |
| `python -m pytest tests/ -q -k "not llama2_7b"` | 全量回归（不含 7B 慢测） |
| `./run_all.sh`（在 genesim 仓） | IR/trace 生成 → 成本精化 → 仿真 |

## 根因：共享路径清单

| 路径 | 流水线 | pytest | `run_all.sh` |
| --- | --- | --- | --- |
| `genesim/models/llama2_7b*.ir` | 写 | 不写 | 写 |
| `genesim/models/llama2_7b_*_placement.json` | 写 | 不写 | 读 |
| `genesim/traces/llama2_7b.trace` | 读 | 不写 | 写 |
| `genesim/results/` | 写 | 不写 | 写 |
| `genesim/pim_traces/` | 先删后写 | 不写 | 写 |
| `test-results/full-pipeline/` | 写 | 曾写 | 不写 |

冲突有三类：

1. **pytest 与流水线**：三个 `test_main_*_locates_existing_config` 用例往真实
   工作目录写仿真配置，流水线收尾按哈希复核即失败。
2. **流水线与 `run_all.sh`**：两者精化同一个 `models/llama2_7b_pimir.ir`，但
   流水的精化档位是 oplevel、`run_all.sh` 是 pimir，内容不同；两者还共用
   `results/`、`pim_traces/` 和轨迹文件。
3. **同一日志目录的两次流水线**：共写 `ceva-config/` 与工作目录（本次不改，
   见「剩余共享项」）。

## 改动

思路：**让流水线完全自包含**——所有产物、配置、轨迹、仿真结果与 trace 缓存
都放进自己的 `log_dir/work/`，不再读写在 genesim 仓的共享目录；`run_all.sh`
保持原样，独占共享目录。pytest 修掉越界写的用例，并用审计钩子防回归。

```
test-results/full-pipeline/            ← 流水线日志目录（--log-dir 可改）
├── a_model_parser.log / bcd_export.log / …
├── ceva-config/ceva_64core_4e.yaml   ← 仿真配置（绝对路径指向下面各处）
└── work/                              ← 新增：本流程工作目录
    ├── models/                        ← 图骨架、精化 IR、放置 sidecar、placed.ir、方案
    ├── traces/llama2_7b.trace         ← 共享轨迹的私有副本
    ├── results/                       ← 仿真输出
    └── pim_traces/                    ← 仿真 trace 缓存
```

### `scripts/run_full_pipeline.py`

| 函数 | 变化 |
| --- | --- |
| `stage_trace_input` | 新增。把场景配置引用的轨迹复制进工作目录；共享轨迹被 `run_all.sh` 重生成时不影响本轮哈希复核。 |
| `ceva_sim_config` | 新增 `ir_path` / `results_dir` / `pim_traces_dir` 参数，只在显式给出时写入配置。 |
| `step_a_model_ir` | 主流程传 `out_path=work/models/llama2_7b.ir`；缺省行为不变（调优候选目录仍在用）。 |
| `step_zero_pu_mapping` | 新增 `out_dir`，方案写到工作目录。 |
| `step_bcd_export` | 新增 `models_dir` / `ir_path`，导出子进程带 `--ir` 与 `--out-dir`，sidecar 从工作目录读。 |
| `step_a2_refine_pimir_ir` | 新增 `models_dir`，精化 IR 与档位 sidecar 写到工作目录。 |
| `_phase_export_costs` / `_run_phase_cost_steps` / `_maybe_run_phase_steps` | 新增 `models_dir`，phase sidecar 写到工作目录，输入 IR 从工作目录读。 |
| `synthesize_closed_trace` | 新增 `source_trace`，扫参照样读私有轨迹副本。 |
| `step_e_simulate` | 新增 `sim_results` / `trace_dir`；清空与读取都针对私有目录，共享目录里的旧产物不再被删。 |
| `run_batch_sweep` | 新增 `ir_path` / `sim_results` / `trace_dir`，逐档配置与仿真都锁定到工作目录。 |
| `main` | 建立 `work/` 四个子目录；轨迹在仿真前复制；编译、精化、phase、仿真各步传私有路径。 |

所有新参数缺省为 `None`，此时保持旧的共享目录行为——调优链路、慢速仿真测试
和既有单测不受影响。

### `tests/conftest.py`

会话级审计钩子新增一条禁止前缀：`<repo>/test-results/full-pipeline`。测试再往
流水线默认工作目录写文件会立刻失败，提示改用 `--log-dir` 隔离。

### `tests/test_run_full_pipeline_phase.py`

- 三个 `test_main_*_locates_existing_config` 与两个
  `test_main_phase_skip_simulation_*` 用例补 `--log-dir tmp_path/logs`。
- 少量 mock 的签名补 `**k` / `models_dir=None`，跟上步骤函数的新参数。

### `tests/test_pipeline_workspace.py`（新增）

| 用例 | 覆盖点 |
| --- | --- |
| `test_stage_trace_input_copies_and_refreshes` | 轨迹复制，来源被改写后跟随新内容 |
| `test_ceva_sim_config_writes_private_paths_only_when_given` | 新配置键只在显式给出时写入 |
| `test_main_runs_in_private_work_dir` | 主流程四个产物路径都在 `work/` 下，genesim 共享目录一个文件都不落 |
| `test_step_e_simulate_uses_private_results_and_traces` | 私有目录读写；共享 `results/`、`pim_traces/` 原样保留 |
| `test_step_e_simulate_clears_private_dirs_before_running` | 上一轮 summary 不能冒充本轮产物 |

## 验证

```bash
# 定向：改动涉及的 7 个文件
python -m pytest tests/test_run_full_pipeline_phase.py tests/test_batch_sweep_report.py \
  tests/test_ir_cost_eval.py tests/test_refine_identity.py \
  tests/test_genesim_simulation.py tests/test_placement_export.py \
  tests/test_pipeline_workspace.py -n 0 --noconftest -p no:cacheprovider -q
# 234 passed, 4 skipped

# 用户命令全量回归（默认 32 路）
python -m pytest tests/ -q -k "not llama2_7b"
# 2732 passed, 9 skipped，189.88 秒

# 流水线编译侧实跑（不跑 67 分钟仿真）
python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation
# 79 秒通过；产物只出现在 test-results/full-pipeline/work/
# genesim/models、results、pim_traces、traces 的最新修改时间仍是本轮之前
```

审计钩子另用临时用例验证：向 `test-results/full-pipeline/` 写文件会报
「测试不得写流水线默认工作目录（传 --log-dir 隔离）」。

## 剩余共享项

- `.opcompiler_cache`：流水线导出与 `run_all.sh` 的成本精化都会编译算子，共
  用该内容寻址缓存。缓存按内容寻址且单进程内已有 32 路并发编译，保持共享；
  删缓存只会导致重编，不会给出错误产物。
- 同一 `--log-dir` 的两次流水线：仍会互写 `ceva-config/` 与 `work/`。需要并行
  两条流水线时，各自传不同的 `--log-dir`。
- `run_all.sh` 与 `run_all.sh`：两者仍共写 genesim 共享目录，本次未要求。
- 标准输出：三条命令各写各自的终端或日志文件，不共享。

## 使用建议

- 流水线与全量 pytest 可以同时跑；日志里出现 `<work>` 目录即为新口径。
- 确认共享工作区的改动只来自 `run_all.sh` 或手工导出，不再来自流水线。
- 需要复用上一轮编译产物时直接重跑即可：`work/models` 的精化身份清单会让
  未变化的 IR/放置/画像跳过重精化。

# 评测产物不入库（2026-12-07）

## 一、结论

`test-results/` 整个目录不入库，评测证据改为归档到仓外。本仓 `.gitignore` 只留一行 `test-results/`，配套的交付检查一并删除。

## 二、背景

之前的做法是整体忽略 `test-results/`，再用约 75 行白名单放行 `ceva-bench/`、`ceva-phase-bench/` 下的汇总文件和每个评测点的最小证据，并用 `scripts/aggregate_ceva_bench.py --check-delivery` 核对它们没被忽略。这来自四条评审意见：phase-op-eval round04 问题10、ceva-perf-bottleneck round06 问题6、round11 问题4、round14 问题3，出发点是“在本机存在”不等于“已交付”。

用户裁决改为整体不入库，理由有三条：

- 白名单加入后没有一个文件真正进过库。
- 评测路径带每次运行生成的 `attempt-<编号>` 目录，重扫一次整批路径都会变，入库只会让历史每轮多约 10 MB 噪声。
- 大件产物本来就按“仓外归档不入库”处理（见 techdoc-ceva-perf-bottleneck-20261205 第五章）。

这次改动等于撤销上面四条评审意见的结论：别人克隆仓库后拿不到评测证据，只能去归档盘取。

## 三、改动

| 文件 | 操作 | 内容 |
| --- | --- | --- |
| `.gitignore` | 修改 | 删除白名单，恢复一行 `test-results/`，注释指向本文 |
| `scripts/aggregate_ceva_bench.py` | 修改 | 删除 `check_delivery()`、`_report_points()`、`_git_worktree()`、`--check-delivery` 参数和 `subprocess` 导入 |
| `tests/test_aggregate_ceva_bench.py` | 修改 | 删除依赖白名单的 3 个用例和两个辅助函数；逐点缺件记录的用例保留 |
| `docs/techdoc-ceva-perf-bottleneck-20261202.md`、`-20261205.md`、`docs/resume-phase-bench-20261129.md` | 修改 | 复现命令去掉 `--check-delivery`，12-05 版头部加一行修订说明 |
| 技能 `ceva-perf-ana`、`ceva-single-dpu-perf` 的命令参考 | 修改 | 同上（在技能仓，不在本仓） |

相对改动前的暂存状态，前三个文件合计 +28 / −282 行。

聚合器逐点核对必需产物的能力保留：`REQUIRED_RESULT_FILES` 不变，某个评测点缺 summary、run_manifest 或通信、访存、容量分项时，调优点记进 `validation`，扫描点记进行内的 `missing_result_files`。

## 四、流程变化

```
之前：评测落盘 → .gitignore 白名单放行 → --check-delivery 核对 → git add → 进仓库
现在：评测落盘 → 聚合（缺件记进 aggregate.json） → 归档到仓外 → 仓库不保存
```

## 五、证据去向

`test-results/ceva-phase-bench/` 的 2026-12-06 重跑结果已归档到 `/data2/jgfeng_data2/ywci/evidence-archive/20261207/`，选取范围与 12-05 那次相同：

- 每条泳道：泳道层的全部文件、`inputs/inputs.json`、选中结果目录的五件必需产物。
- 顶层：aggregate.json、容量表、矩阵、互证输入、roofline 报告，以及 `logs/` 下的扫描日志。
- 共 40 条泳道、484 个文件、13 MB，逐文件 sha256 与源一致，清单在同目录 `SHA256SUMS`。

各泳道 `sim/` 下其余的中间产物与 `inputs/` 下的大文件（约 6 GB）没有归档，仍只在本机。

## 六、测试

| 命令 | 结果 |
| --- | --- |
| `python -m pytest tests/test_aggregate_ceva_bench.py tests/test_tokens_target_roofline.py tests/test_run_phase_bench.py -n 0 -p no:cacheprovider --noconftest -q` | 42 通过 |

删脚本、还没删用例时先跑了一次：恰好 3 个失败（两个导入不到 `check_delivery`，一个命令行报 `unrecognized arguments`），其余 16 个通过，说明依赖交付检查的只有这 3 个用例。全仓搜索确认没有别的代码引用被删的四个名字。

## 七、不足

- 没跑全量快速回归：改动只涉及一个脚本和它的测试，而且当时另有会话在本仓跑全流程，本仓任何一次 pytest 都会覆盖它刚写的 `test-results/pytest-latest.md`。
- 聚合器发现缺件只记进 aggregate.json，不再有非零退出，看报告时要自己查这两个字段。
- `techdoc-ceva-perf-bottleneck-20261123.md` 与 `-20261130.md` 的命令块仍带 `--check-delivery`：12-05 版头部写明这两份是“历史版本，原样保留”，所以没有改。各实施文档里“交付可见性已修复”的记录也保留原文。
- 归档盘不在版本管理里，只有 `SHA256SUMS` 可核对，没有异地副本。

# 技术说明：CEVA 硬件特性拟合与多 batch 的合并（2026-12-05）

> 文档编号：techdoc-merge-ceva-multi-batch-20261205
> 关联仓库：flagos-pim-compiler、genesim（均未提交，改动留在工作区）
> 关联文档：techdoc-ceva-perf-bottleneck-20261205.md、techdoc-phase-op-eval-20261205.md、
> techdoc-multi-batch-20261124.md、implement-vendor-device-align-20261128.md

## 一、背景与目标

两条线在同一祖先上各自演进，本次要把它们合到一起，并且两条线都要能跑：

| 仓库 | 共同祖先 | CEVA 线（另一台机器，以它为准） | 多 batch 线（本机） |
| --- | --- | --- | --- |
| flagos-pim-compiler | `1ec124f` | `caf0ac7` support for ceva | `ca6df26` support for multi-batch |
| genesim | `e7c2020` | `a1a6bc3` support for ceva | `5514fdb` support for multi-batch |

合并原则只有一条：**硬件相关的配置以 CEVA 线为准**（硬件画像、仿真配置、链路模型、
设备对齐系数、合并派发的执行策略）；多 batch 的功能（closed batch、DP 副本、流水
重叠、权重复用、扫参报告）叠在这套硬件特性之上，时间构成归因的定义不随执行策略
改变。

做法是对两个仓库各做一次不提交的 cherry-pick，再逐个解决文本冲突和语义冲突。

## 二、硬件配置的对齐

| 文件 | 来源 | 说明 |
| --- | --- | --- |
| `contracts/hardware_profile.py`、`contracts/profiles/ceva_64core_{4e,1e}.json` | CEVA 线原样 | 机器形状改为 8 设备 × 8 簇；时钟 750 MHz、乘法器 8192、周期单价为拟合值 |
| genesim `conf/ceva_64core_{4e,1e}.yaml` | CEVA 线原样 | HOST↔PIM 改查表邮政模型；`vendor_device_factors`、`vendor_phase_scaling` 等新段 |
| genesim `conf/ceva_128core_{4e,1e}.yaml`、`contracts/profiles/ceva_128core_4e.json` | **按 64 核拟合值重新生成** | 128 核只被 DP 副本（×2）场景使用，原来是占位参数（时钟 0.63、乘法器 4、带宽 64）；现与 64 核只差机器形状（1 设备 × 128 簇）、名称与配对配置 |
| `paths.json` | 本机保留 | CEVA 线对它的改动只是另一台机器的站点路径 |

128 核的机器形状由两仓共用的白名单 `CEVA_MACHINE_SHAPES` 钉死（128 核只允许
1 × 128），所以拓扑不变、只对齐计时参数。

## 三、主流程冲突的解决（`scripts/run_full_pipeline.py`）

CEVA 线把场景来源改成「`--profile` 画像一份输入」：删掉了 `CEVA_MRAM_BYTES`、
`CEVA_SIM_CONFIG` 等独立常量，`resolve_scenario` 经 genesim 的
`conf_for_profile` 把画像解析成同档仿真配置的绝对路径。多 batch 线仍在用这些常量，
并新增了「DP 副本 ×2 走 128 核配置」。

| 冲突点 | 合并结果 |
| --- | --- |
| 场景配置的来源 | 采用 CEVA 线：`resolve_scenario` 是唯一入口 |
| DP 副本的 128 核场景 | `sim_config_for_cores(物理核数, 画像同档配置)`：64 核沿用画像同档配置，128 核取同目录同档位的兄弟文件（`ceva_64core_4e` → `ceva_128core_4e`），1e 画像不会混到 4e 场景 |
| `step_zero_pu_mapping` / `step_bcd_export` | 同时接受两侧参数：副本数 + 场景配置绝对路径；批次档位、`max_seq`、KV head 钉扎、逐槽 prefill + `--profile` |
| `run_batch_sweep` | 场景配置改为必传的绝对路径，各档配置从它派生 |
| 模式组合 | 与「phase 态不支持 A/B 对照」同款：phase 态不支持 batch 扫参（逐档配置不叠 vendor phase sidecar，两侧代价源不一致），显式拒绝 |

## 四、genesim 调度器的语义合并

| 冲突点 | 合并结果 |
| --- | --- |
| `_get_operator_with_runtime` | vendor 形状门按**每槽** (Tq, Tp) 核对（编译形状身份是单槽口径），之后再做 closed batch 的槽数放大 |
| `dispatch_ops` | 采用 CEVA 线的「合并派发」结构（`execute_single` + 组派发循环），多 batch 的逐算子簿记（等待/忙时区间、GEMM 权重字节、zone 字节、相位分桶）移植进 `execute_single` |
| 组内成员的等待归因 | 各成员从**各自的真实就绪时刻**起算：已入队的取入队时刻，入边全在组内的成员取「外部入边到达」与「组内前驱完成」的较晚者。归因定义与逐算子派发完全一致，守恒式不变 |
| DP 副本路由 | 分组表按静态放置建键，查表回到静态资源；成员执行前按组所属副本路由（原先只在逐算子入队时路由，副本 ≥1 会落到副本 0 的 PU 上） |
| 变量名撞车 | 事件循环里的合并单元成员键改名 `dispatch_group_keys`，不再覆盖 closed batch 的 `group_members` 字典 |
| `vpu.py`、`model_ir.py` | 两侧新增的字段与参数并存（`zone_bytes`/`enforce_peak_bound`，`trace_op_id`/`kv_slots`/`vendor_phase_cycles`） |

```
事件循环（合并后）
  就绪出队 ──► 查分组表(静态资源) ──► 组就绪核验 ──► 逐成员：路由副本 ► 绑定相位产物 ► 记等待/忙时 ► execute_single
                                     └─ 不满足 ──► 单算子回退（同一套簿记）
```

## 五、其他

- tune 完成清单与逐相位多轨迹的归并（合并后实跑 phase 域泳道时暴露）。CEVA 线的仿真
  按相位为同一算子落多份轨迹（`op_<编号>_<相位>_<类型>.pim_trace`，prefill、decode
  各档），多 batch 线的 tune 完成清单假设每算子只有一份轨迹，仿真结束的校验因此报
  「算子有多份 pim trace」。改法在 `tune/steps.py` 的 `_completion_traces`：按编号归并，
  覆盖判据看编号集合，登记文件取全部轨迹，文件名解析不出编号仍直接抛错。新增用例
  `tests/test_tune_steps.py::test_sim_completion_accepts_phase_variant_traces`。
- 两个源仓库各有一份未提交的 `.gitignore` 改动，是 CEVA 提交内测试的前提
  （交付产物白名单校验、`traces/llama2_7b.trace` 入库），一并打到本机。
- genesim 的 `run_all.sh` 与一处测试里的站点路径改回本机路径；测试里改用与
  同文件其他用例一致的「仓根的兄弟目录」写法取画像。
- 新增用例：128 核场景选取、phase 态拒绝 batch 扫参、DP 副本 ≥1 也走合并派发、
  128 核画像与配置成对且计时参数等于 64 核拟合值。

## 六、验证记录（2026-12-05，本机 CPU 版 torch）

| 步骤 | 结果 |
| --- | --- |
| pim-compiler 快速回归 `pytest tests/ -q -k "not llama2_7b"` | 2715 通过、9 跳过（约 3 分钟；CEVA 线带入大量新用例与冻结数据；含完成清单修复后补的 1 例） |
| pim-compiler 7B 全量 `pytest tests/ -q -k "llama2_7b"` | 48 通过（26 分 38 秒） |
| `python scripts/run_full_pipeline.py --num-stages 4` | 全流程验证通过：`total_time_s=1626.96`、`tokens/s=4.97`；trace 来源全部为 pimir；守恒残差 2e-13；容量无溢出；`effective_run_identity` 记录 8 设备 × 8 簇、时钟 1.3333 ns、乘法器 8192 |
| genesim `./run.sh --test` | 仿真 51/51、预测器 7/7、DRAMsim3 与 UPMEM checker 全部通过 |
| genesim `./run_all.sh` | 通过：场景配置由画像解析，两级精化按身份清单重做，仿真 1654.58 s、10 个请求全部完成、CEVA 核使用 64/64 |

吞吐比合并前低是预期内的：HOST↔PIM 改成查表邮政模型后通信成为显著项
（TTFT 约 1100 s，链路等待占大头），这正是 CEVA 线要拟合的硬件特性。

## 七、不足

- 机器形状从 1 × 64 改为 8 × 8 属于编译键，算子编译缓存全部失效，首次全流程要重编。
- 本机没有 GPU（torch 为 CPU 版）：全流程的精化走 oplevel 档，`run_all.sh` 的
  pimir 档靠 FlagGems 的设备回退完成，代价不是 GPU 实测；phase 态与 vendor phase
  的现场采集链路无法在本机验证，只覆盖了冻结重放相关的单测。
- 合并派发改变了跨请求的交错时序，多 batch 的历史报告数字不可与合并前直接对比，
  需要重跑扫参。

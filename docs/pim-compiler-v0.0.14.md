# 存算一体大模型推理编译器 v0.0.14

　　本版的版本信息见表 1。

<p align="center">表 1　版本信息</p>  

| 项目     | 内容                                            |
| -------- | ---------------------------------------------- |
| 版本     | v0.0.14                                        |
| 日期     | 2026-12-07                                     |
| 目标模型 | Llama-2-7B                                     |
| 基线     | `pim-compiler-v0.0.13`（`89b444c`，2026-11-19） |
| 本文范围 | v0.0.13 之后到 v0.0.14 的变化、原理、安装与逐步验证 |

　　本文档接续 `pim-compiler-v0.0.13.md`，只写 v0.0.13 之后的变化。第 6、7 章仍是面向新机器的完整操作清单：安装命令与 v0.0.13 逐条相同，验证在原有项目之外新增多 batch、phase 级代价链路与 CEVA 性能扫描三组。本版的需求、设计、实施与评审细节见 `docs/techdoc-multi-batch-20261124.md`、`docs/techdoc-phase-op-eval-20261205.md`、`docs/techdoc-ceva-perf-bottleneck-20261205.md`、`docs/techdoc-merge-ceva-multi-batch-20261205.md` 与 `docs/techdoc-weight-residency-20261206.md`。技术方案的完整描述仍以 `pim-compiler-v0.0.3.md` 为准。

　　一条主线，三条能力线，一个工程底座。

　　**并行化与 64 核统一。** 算子编译从逐个串行改为线程池并行，测试从串行改为 32 路分组并行，genesim 的仿真缓存去掉三处热点；CEVA 的 64 核配置从图编译器到仿真器统一，缺省策略定为 tp16_pp4 并用满全部 64 核。8 核到 64 核的同一负载实测总时延从 5551.5 秒降到 1457.7 秒，吞吐从 1.456 提到 5.546 词元每秒。

　　**多 batch 全链路。** 把 batch 维从图编译入口贯穿到 genesim 报告：编译阶段导出 `[B,S]` 与 `[B,1]` 图，KV 按槽位规划，放置 sidecar 升到版本 6 并携带逐相位逐档产物，genesim 把 B 个等长请求合成一个组请求执行，评估按目标资源交段做四项守恒归因。B=2 的 7B 推理与单卡 PyTorch 逐元素对齐，四个优化开关各自独立可开关，扫参与报告带统计标准校验。

　　**CEVA 硬件拟合与 phase 级评测。** 把 genesim 代价模型的 39 项参数从工程假设升级为有证据的拟合值，把 64 核机器形状修正为 8 设备乘 8 簇的 DIMM 拓扑，把算子代价从 pimmlir 推算切换到厂商 GS 编译器与 L2A 分析器实测的 phase 级黑盒。在查表邮政链路与片内 800 GB/s 折算的新设定下完成六类扫描与策略对照，结论是 Host 与 DPU 之间的链路是首要瓶颈，通信免费对照把总时延从 128.50 秒压到 7.82 秒。

　　**工程底座。** `test-results/` 整体不入库，评测证据改为仓外归档；流水线、全量测试与 genesim 全流程三条命令并行解耦，流水线产物收进自己的 `work` 目录；FlagTree 本版零代码改动，仍作为算子编译器参与三仓链路。

## 1. 版本与代码量

　　本版横跨三个仓库，但只有两个仓库有代码改动。表 2 给出各仓库的基线、当前状态与提交数，表 3 给出代码量。代码量不含文档与冻结测试夹具；工作区数字统计到 2026-12-07 撰写时。

<p align="center">表 2　三个仓库的基线与当前状态</p>  

| 仓库 | v0.0.13 基线 | v0.0.14 状态 | 提交数 |
| ---- | ---- | ---- | ----: |
| flagos-pim-compiler | `89b444c`（2026-11-19） | `ca6df26`（2026-11-26）加工作区 | 3 |
| genesim | `1536dee`（2026-11-13） | `5514fdb`（2026-11-26）加工作区 | 3 |
| FlagTree | `a53187033`（2026-11-13） | `a53187033` 零改动 | 0 |

<p align="center">表 3　代码量统计</p>  

| 仓库 | 已提交 | 工作区 | 备注 |
| ---- | ---- | ---- | ---- |
| flagos-pim-compiler | 44 文件 +6453/−404 | 138 文件 +26011/−247 | 另有冻结夹具 32 文件 118 万行 |
| genesim | 29 文件 +5775/−579 | 30 文件 +7613/−440 | 无冻结夹具 |
| FlagTree | 0 | 0 | 零改动 |

　　pim-compiler 的三个提交分别是 `5f09790` 与 `1ec124f` 的并行化、64 核统一，以及 `ca6df26` 的多 batch。genesim 的三个提交与它们一一对应：`f9e04bb` 与 `e7c2020` 的并行化，`5514fdb` 的多 batch。工作区承载 CEVA 硬件拟合、phase 级代价链路与性能评测三块改动；12-05 把另一台机器上的 CEVA 线与多 batch 主线合并，合并前的 CEVA 线节点是 pim-compiler `caf0ac7` 与 genesim `a1a6bc3`，在本机以工作区改动承载，未单独提交；合并记录见 `docs/techdoc-merge-ceva-multi-batch-20261205.md`。

　　pim-compiler 工作区的增删主要落在四类位置：契约层新增 `contracts/vendor_phase.py`，并改动三份硬件档案；桥接层新增采集器、映射器与精化身份；脚本层新增 phase 导出、对照、扫描与反推工具；测试层有 23 个文件改动。桥接与契约层最大的两个文件是 `contracts/vendor_phase.py`（827 行）与 `genesim_bridge/phase_mapping.py`（739 行）。`examples/tune/` 新增 74 份扫描与基准配置，共 10823 行；`tests/data/vendor_phase_gt_v2/` 是 52 MB 的冻结重放包，含 844 层 sidecar、pimir 中间表示、放置契约与厂商 profile 日志，作为测试夹具随代码提交。

　　genesim 工作区改动集中在调度器（+1930/−232）、配置装载（+329/−3）、运行清单（+333/−5）、链路库（+118/−15）、IR（+73）、vpu（+111/−7）与四份 CEVA 配置；测试新增 `../genesim/tests/sim/test_vendor_phase.py` 2008 行、`../genesim/tests/sim/test_closed_batch.py` 54 行增量与 `../genesim/tests/sim/test_weight_residency.py` 114 行。

　　FlagTree 本版零代码改动。它的角色仍是算子编译器，负责把精化后的 IR 编译成 pimmlir，并把逐相位的 `#pim.phase_spec` 属性回传给主仓；主仓的 `opcompiler_bridge/phase_plan.py` 读取该属性，编译预算仍经 `PIMHardwareConfig` 下发到 `../flagOS-installers/FlagTree/lib/Dialect/TritonPIM/Transforms/TileToBudget.cpp`。本版对 FlagTree 的要求是 develop 分支含 `a53187033`，与 v0.0.13 的 `0d7273bac` 要求兼容，两处源码副本实测干净。

### 1.1 测试面
　　本版的测试面见表 4。数字来自各特性技术文档与 12-07 的并行解耦实测；本次撰写没有重跑全量回归。

<p align="center">表 4　测试面</p>  

| 项 | v0.0.13 | v0.0.14 |
| ---- | ---- | ---- |
| 快速回归 | 2213 通过，1 失败，9 跳过 | 2732 通过，9 跳过（12-07，189.88 秒） |
| 7B 全量 | 本版未重跑 | 48 通过（12-06，25 分 38 秒） |
| genesim 仿真 | — | `run.sh --test` 全绿，genesim 的 run_all.sh 通过 |
| 多 batch 对拍 | — | 7B B=2 通过，b4g1 单档端到端通过 |
| phase 链路定向 | — | 主仓 279 通过，genesim 受影响面 820 通过 |
| CEVA 扫描泳道 | — | 40 条，38 条成功，2 条预期容量拒绝 |
| 多 CEVA 级联 | 152 通过 | 仍在快速回归内通过 |

　　v0.0.13 到 v0.0.14 的快速回归从 2213 条增到 2732 条，净增 519 条，主要来自 CEVA 线带入的 phase、扫描、硬件档案与多 batch 用例。12-07 的 2732 条通过、9 条跳过是并行解耦改动后的最新全量实测，耗时 189.88 秒。7B 全量 48 条通过，耗时 25 分 38 秒；CEVA 性能泳道 40 条中 38 条成功，2 条是 pp1 在 B=64 与 B=32 时的预期容量拒绝。

### 1.2 配套文档
　　本版的过程文档较多，表 5 只列交付级与排障时最常用的几份。历史版本与评审记录保留在 `docs/` 目录，不在本文重复。

<p align="center">表 5　配套文档索引</p>  

| 文档 | 内容 |
| ---- | ---- |
| `docs/techdoc-multi-batch-20261124.md` | 多 batch 全链路的技术文档 |
| `docs/techdoc-phase-op-eval-20261205.md` | phase 级代价链路的技术文档 |
| `docs/techdoc-ceva-perf-bottleneck-20261205.md` | 硬件拟合与评测框架的技术文档 |
| `docs/techdoc-ceva-perf-bottleneck-20261202.md` | 性能瓶颈分析报告正文 |
| `docs/techdoc-merge-ceva-multi-batch-20261205.md` | CEVA 线与多 batch 线的合并记录 |
| `docs/techdoc-weight-residency-20261206.md` | 权重部署位宽与第二轮评测 |
| `docs/ceva-bench-evidence-policy-20261207.md` | 评测产物不入库的证据策略 |
| `docs/decouple-parallel-runs-20261207.md` | 流水线与测试并行解耦 |

### 1.3 时间线

- 2026-11-20：pim-compiler 与 genesim 各提交并行化与 64 核统一两个节点。  
- 2026-11-21 至 11-25：多 batch 需求、设计与 TDD 实施，26 轮评审在两仓工作区推进。  
- 2026-11-26：两仓提交多 batch；phase 级代价链路完成首轮端到端与现场厂商编译。  
- 2026-11-28 至 11-29：设备对齐系数、prefill 256 补档与六类扫描基建落地。  
- 2026-12-01 至 12-02：查表链路与片内 800 GB/s 折算切换，22 条泳道重跑，瓶颈报告成文。  
- 2026-12-05：CEVA 线与多 batch 主线合并，两仓工作区同时承载两块改动。  
- 2026-12-06：权重部署位宽落地，40 条泳道第二轮评测完成。  
- 2026-12-07：评测产物改为整体不入库，流水线与测试并行解耦，本版文档定稿。  

## 2. 能力变化

### 2.1 本版新链路总览
　　本版在 v0.0.13 的单 CEVA 级联链路之上增加三个分叉。第一条是并行化，算子编译子进程与测试用例按策略分组并行，缩短冷缓存、强制重编与全量回归的墙钟。第二条是多 batch，编译、KV、内存、执行、代价与报告六层同时接受 batch 维，genesim 以组为单位执行。第三条是 phase 级代价，图编译与算子编译之后插入厂商 GS 编译与 L2A 分析，采集实测相位时延，经映射写成 sidecar，再由 genesim 查表消费。图 1 给出三条分叉与原有链路的汇合关系。

```mermaid
flowchart LR
  A["模型与轨迹<br/>Llama-2-7B，64 请求"] --> B["图编译<br/>batch 与切分策略"]
  B --> C["算子编译<br/>线程池并行"]
  C --> D{"代价来源"}
  D -->|pimmlir| E["旧链路推算<br/>默认路径"]
  D -->|phase| F["厂商 GS 与 L2A<br/>phase 实测"]
  F --> G["sidecar 采集与映射<br/>844 层，零悬空"]
  E --> H["genesim 仿真<br/>组执行与查表"]
  G --> H
  B --> I["放置 sidecar v6<br/>逐相位逐档产物"]
  I --> H
  H --> J["归因、扫参与反推<br/>矩阵与 roofline"]
```

<p align="center">图 1　v0.0.14 的三条能力分叉</p>  

　　每项能力的入口、主要产物与首次可用版本见表 6，方便按版本查找。表中的命令与参数在第七章都有可复制的完整示例。

<p align="center">表 6　能力入口与产物</p>  

| 能力 | 入口 | 主要产物 |
| ---- | ---- | ---- |
| 并行算子编译 | `--jobs` 或 `OPCOMPILER_JOBS` | 字节等价的编译缓存 |
| 并行测试 | `pytest` 缺省 32 路 | `test-results/pytest-latest.md` |
| 多 batch | `--batch`、`--groups`、`--sweep` | sidecar 版本 6、逐档报告 |
| phase 级代价 | `--cost-source phase` | vendor phase sidecar、摘要 cost_source |
| 硬件档案 | `--profile` | 4e、1e、128 核三份档案 |
| 六类扫描 | `scripts/run_phase_bench.sh` | 矩阵、聚合、roofline 报告 |
| 权重部署位宽 | `model.weight_residency` | 容量表、pp1 与 pp2 档 |
| 工作区隔离 | `--log-dir` | 流水线私有 `work` 目录 |

### 2.2 并行化与 64 核统一
　　并行化先解决编译阶段的长尾。`opcompiler_bridge/parallel.py` 新增 `job_workers()` 与 `run_jobs()`，前者读 `OPCOMPILER_JOBS`（缺省 32），后者用线程池按提交顺序返回结果；任务数不超过 1 或并行度为 1 时直接串行，不开线程池。被并行化的只有子进程型编译（`triton-opt` 与 `gcc`），线程只负责等待，每个编译键写各自的内容寻址缓存文件，同键编译还有文件锁保护。四处串行循环改为先收集唯一键、再并行、最后按序回填：`runtime/compile.py::peak_kernel_mram_bytes`、`genesim_bridge/placement_export.py` 的 GEMM 段与 `_attach_bpath_pimir`、`genesim_bridge/cost_extractor.py::export_costs_to_genesim`。回填顺序与串行版一致，sidecar 与 IR 产物逐字节等价；冷缓存 A/B 各生成 78 个缓存文件，规范化缓存目录前缀后完全一致。

　　测试阶段用 pytest-xdist 分两层并行。`pytest.ini` 的 `addopts` 增加 `-n 32 --dist loadgroup`，策略级用例按 `xdist_group("llama2-<文件>-<策略名>")` 落到不同 worker，同策略用例固定同一 worker 共享 module 级编译结果；其余 7B 文件整文件一个 worker，避免 32 个 worker 各持一份 7B 模型。7B 全量首次并行实测 48 条全过、墙钟 48 分 53 秒，串行基线为 2 小时以上；随后把最慢的 tp1_pp8 参数实例标为 `slow`，缺省子集变为 47 条，墙钟约 25 分钟；多 batch 又补了一条 B=2 对拍，最终为 48 条。

　　genesim 端做三处缓存优化：`config_loader.get` 记忆化、`_json_identity` 内容指纹、`_SHARED_PHASE_METRICS` 按 FIFO 淘汰。tp2_pp4、10 请求的完整仿真从 30 分 37 秒降到 14 分 31 秒，加速 2.11 倍，`Total time: 5551.468564 s` 与改前逐位一致。热点定位使用 py-spy 原生采样，因为 cProfile 对百万级调用的计数会放大 `config.get`，又会漏报 C 编码器里的 JSON 转换。

　　64 核统一解决的是“配置声明 64 核、实际只跑 8 核”的静默不一致。`scripts/export_pp_placement.py` 新增 `--profile`，`--num-dpus`、`--mram-bytes`、`--sys-reserve-bytes` 缺省从硬件档案推导；`scripts/run_full_pipeline.py` 的 `--num-dpus` 默认改为从档案取 64，默认策略变为 tp16_pp4；`../genesim/scripts/export_fixed_pu_mapping.py` 对正式核数拒绝部分映射，调度器 `_validate_ceva_dpu_mapping()`（`../genesim/src/scheduler/gene_sim_scheduler.py:4549`）按总核数判定是否用满。同一 trace 与同一档案下，8 核 tp2_pp4 到 64 核 tp16_pp4 的总时延从 5551.5 秒降到 1457.7 秒，平均首词元时延从 2664.4 秒降到 654.6 秒，平均逐词元时延从 766 毫秒降到 233 毫秒。注意这组绝对值建立在当时的假设参数上，后续硬件拟合会再次改变数字，它只证明核数统一与用满校验生效。

### 2.3 多 batch 全链路
　　多 batch 的语义是 closed batch：组内请求等长、等输出长度、请求数为 B 的整倍数，整组进出，不做连续 batching 与真抢占。编译入口 `compile_llama2()`（`runtime/compile.py:248`）新增 `batch_size` 参数，prefill 导出 `[B,S]` 图、decode 导出 `[B,1]` 图，编译结果的公开状态 `DecodeState(valid_lens=(0,)*B)` 按 B 个槽初始化。`per_slot_prefill=True` 且 B>1 时额外导出一张 `[1,S]` 逐槽图，并构建 B 份槽位平移的 prefill 计划，供流水重叠与权重复用关闭档使用。

　　KV 与内存按槽位规划。`memory/kv_layout.py:29` 的 `KVRegionSpec` 新增 `num_slots`，`kv_bytes()`（同文件 62 行）把容量乘槽数，`build_kv_layout()`（69 行）以槽为最外层循环，每槽整段连续，方便按槽迁移。`memory/mem_planner.py` 新增 `capacity_batch_fit()`（707 行），逐 DPU 给出固定字节、编译档槽数下的可变字节与可装下的最大 batch，墙位取最紧的 DPU 加一。

　　执行阶段 `runtime/executor.py` 的 `run_decode_loop()`（102 行）支持批量 prefill 与逐槽 decode，`execute_plan()` 增加 `dpu_window` 副本窗口路由，`memory/mem_planner.py` 的 `mem_plans_of_replica()` 按副本给出物理块计划。`graph/strategy.py` 的 `ShardStrategy` 增加 `replicas` 维度，`contracts/partition_plan.py` 同步物理映射。

　　代价阶段按相位出真实产物。`genesim_bridge/placement_export.py` 的 `export_placement_to_genesim()`（641 行）按相位导出 `prefill_b{B}`（M=B×S）与 `decode_b{B}`（M=B），sidecar 算子条目扩为 `pimir_by_phase`，顶层旧字段保留为 `decode_b1` 同值副本，版本升到 6。集合通信边按单行统计写出，导出端的 `_collective_entry()` 对形状首维等于导出 batch 的边把字节数除回，消费端再按组行数放大；带 collectives 的低版本 sidecar 在装载入口直接拒绝。这样同一 B 的仿真结果不随导出档位漂移。

　　genesim 把 B 个请求合成一个组请求。`_form_closed_batch_groups()`（`../genesim/src/scheduler/gene_sim_scheduler.py:10345`）在准入层静态预分组，组占一个 request_index 并携带 `slots=B`；`closed_batch_binding()`（同文件 348 行）定义组行数、每槽 past 与每槽 KV 长度，算子、依赖边、集合通信与首次使用四类消费面共用这一份定义；`prefill_step_count()`（10809 行）缺省返回一步合批 prefill，`step_shape()`（10859 行）把合批 prefill 绑定为 `Tq=B×S`、注意力按 B 个块对角序列计价，其余步骤为 `Tq=B` 的合并 decode。首 token 时点统一为 prefill 完成时刻，所有 B 的 TTFT 与 TPOT 同一定义。

　　评估归因按目标资源交段做四项守恒。对每份等待区间找到其目标资源的占用者：组内争用等于等待与同组同资源忙时的交集，组间争用等于等待与其它组同资源忙时的交集，busy 为忙时并集减被争用类别认领的段，sync 为余项；四项按优先级互斥分账，负数直接抛。链路等待单列 `link_wait_s`、`intra_link_contention_s`、`inter_link_contention_s` 三项，与全局传输队列等待对账。这套统计标准由 round21 的最小反例驱动定案，反例已沉淀为常驻黄金值。

　　四个优化开关独立可开关：`--weight-reuse` 在同一 B 与同一 trace 下对比合批与逐槽两种装载，`--pipeline-overlap` 对比流水重叠关闭与开启，`--replicas` 让不同组路由到不同 DPU 副本，`--kv-head-pin` 把 KV 读算子钉到持有该 head 的 DPU。缺省值全部等价于单 batch 旧行为，B=1 路径有逐位锁定用例。

　　扫参与报告由 `scripts/run_full_pipeline.py` 承担。`--batch` 与 `--groups` 接受逗号列表做笛卡尔积，`--sweep` 展开默认档位，`--sim-batches` 只仿真子集以拆分长命令；`run_batch_sweep()`（2234 行）逐档仿真并聚合，`sweep_scope_dimensions()`（2063 行）给出影响放置与容量标准的全部维度，`_caliber_findings()`（261 行）按 `result_schema` 校验报告统计标准，旧语义产物自动降级标注。`relocate_manifest_to_tier()`（1636 行）把结果目录复制后重定位为本档的内容寻址副本，结果目录脱离共享路径也能独立复现。

　　多 batch 的机制层验证有三组硬数字。真实算子编译显示，M=1、8、17、68 的权重装载份数为 1.000、1.010、3.039、9.107，M=8 的产物 `tile_m=8`，说明权重复用收益来自真实编译产物而非线性外推。b4g1 单档端到端受控对照的 `forward_steps=69`，四项守恒 `53.895+194.046+0+0=247.941` 与墙钟逐位一致，KV zone 为单槽的 4 倍。7B B=2 的 prefill 与每步 decode logits 与单卡 PyTorch 在 max<0.2、mean<0.02 容差内对齐。需要强调，18 档全量扫参、15 份报告与 b4g1 单档是在传输计价与首 token 时点修复前产出的旧语义数字，已全部就地标注，重扫前的“最优配置”结论不得引用。

### 2.4 phase 级代价链路
　　phase 级代价把 genesim 的算子代价从本仓按 pimmlir 推算，换成厂商 GS 编译器与 L2A 分析器对每个 phase 子算子实测的时延。新链路由四步构成：P1 整包导出 GML 与 bin，P2 在厂商工作区跑 GC 与 L2A，P3 采集 profile 与 main.log 并映射成 sidecar，E′ 用临时 conf 指向 sidecar 完成仿真。`scripts/run_full_pipeline.py` 新增 `--cost-source phase` 开关，默认仍是 `pimmlir`，旧链路产物逐字节不变。

　　契约层 `contracts/vendor_phase.py` 是 sidecar 的唯一真源，定义 `VendorPhaseEntry`（38 行）与 `validate_sidecar_schema()`（214 行）。sidecar 顶层包含 `provenance`、`vendor_phases`、`operators` 与 `coverage` 四部分：`provenance` 登记 bundle、profile JSON 与 main.log 的路径和摘要，以及逐档编译配置与算子编译身份；`vendor_phases` 以“阶段斜杠层名”为键存放逐层实测值；`operators` 为每个 genesim 算子登记它引用的 phase 层与分摊份额；`coverage` 汇总映射覆盖与残差。

　　采集器 `genesim_bridge/vendor_phase_costs.py` 的 `collect_phase_costs()`（347 行）从 profile 文件名解出进程号与线程号，与 main.log 首行的哈希种子、L2A 命令行的 GML 路径和日志线程号逐段比对，再与 profile 内的模型路径残段和 bundle 的图目录互核，任何一段对不上都直接抛错。逐层提取时周期字段或输入输出字节缺失会点名报错，不以 0 填充。冻结基准的逐层 engine 周期之和为 1,043,458，与 profile 的模型级汇总完全一致。

　　映射器 `genesim_bridge/phase_mapping.py` 的 `map_operators()`（283 行）分两阶段。第一阶段把厂商层名还原到 GML 节点：单相层按 `original_parameters.name` 直接配对，多相层剥掉尾部 `_params_<层号>` 后对 GML 标签集合做最长前缀匹配。第二阶段把 GML 节点对应到 genesim 算子：用算子家族表、逐头身份与边上的数据流三者对齐，RoPE 这类多层共用的代价按份均摊，DQ 量化层归到消费它的算子。没有厂商层的结构性算子单列一类按旧模型计费，不在任何实测图域内的算子另列一类，只有可映射范围内配对失败的才算映射空洞，空洞非空即导出失败。双档 sidecar 实测 844 层、68096 条引用零悬空，执行图上 11236 个算子中 10368 个携带实测字段。

　　genesim 的消费面由三处守卫。调度器 `_load_vendor_phase()`（`../genesim/src/scheduler/gene_sim_scheduler.py:3234`）把 sidecar 的值落到每个算子的 `vendor_phase_cycles` 字段；张量并行展开时 `scaled_vendor_cycles()`（`../genesim/src/ir/model_ir.py:738`）按 flops 的既有语义把 engine 与 dma 周期等比折算到分片，展开收口处 `_account_vendor_phase_on_execution_graph()`（同文件 5790 行）复核分片是否丢失实测值；vpu 的三个计时入口先查 `_vendor_phase_metrics()`（`../genesim/src/vpu/vpu.py:659`），命中时直接返回黑盒时延。`_validate_vendor_phase_run_domain()`（3411 行）在唯一装载入口核对 Engine 数与规格、逐档数据类型折算的字节数与 conf 的每元素字节数、设备校正系数的档位与 sidecar 登记档位，用 1 Engine 的产品配置装载 4 Engine 编译的 sidecar 会被拒绝。

　　prefill 256 档需要与 decode 1024 档不同的编译窗口。`gml_bridge/ceva.py` 的导出与窗口对齐增加 `max_seq` 参数，形状按“我方等于编译窗口、厂商等于参考窗口”放行，标量整数同规则，其余逐位严格相等；`scripts/export_gml.py` 新增 `--ceva-max-seq`。这样同一份 sidecar 可以成对合并 decode 1024 与 prefill 256 两档，不同窗口的图也不会混进同一个 bundle。

　　设备对齐系数来自设备级仿真与 L2A 分析器的比值。decode 档系数 0.56442 由十步均值 18,846,471.6 周期除以 32 乘 1,043,458 得到，prefill 档系数 3.0738025518262795 由 in256 档 prompt 段 257,750,590 周期除以 32 乘 2,620,437 得到。两个系数都带完整标定身份：形状、硬件上下文、结构化负载定义、M1 内容摘要与 performance_counters 证据文件摘要，装载时逐项核对，失配即拒绝。prefill 128 档被厂商 L1A 分析器拒绝且无错误详情，本版改用输入 128 词元补齐到 256 执行，prefill 工作量翻倍这一事实在报告中显式声明。

　　对照与重放资产保证新链路可复核。`scripts/compare_phase_eval.py` 产出新旧链路三方对照报告与厂商咨询清单；`tests/data/vendor_phase_gt_v2/` 冻结同一次厂商编译的 bundle、profile JSON、main.log、pimir 中间表示与放置契约，附 SHA256SUMS，`tests/data/vendor_phase_gt_v2/replay.sh` 可逐字节重放 sidecar，加 `--simulate` 可重放仿真。旧链路默认状态不进插入步骤、不写临时 conf 的 vendor 键，摘要中不出现 `cost_source`，两态对照是旧链路不变的直接证据。

### 2.5 硬件档案拟合与六类扫描
　　硬件档案从工程假设升级为有证据的拟合值。真机数据源是厂商 L2A 分析器的 195 个逐任务文件，覆盖 65 张图、12036 条样本；`scripts/extract_ceva_observations.py` 的 `extract_observations()`（179 行）把单元名映射到 genesim 的抽象原语，按阶段分派计算类样本并做特征秩检查。既有工具 `scripts/calibrate_profile.py` 做训练集与留出集分离的线性拟合，只有留出集绝对相对误差的中位数不超过 30%、第九十百分位数不超过 50% 才允许写回档案。本轮四组阈值全部通过，decode 与 prefill 的 DMA 拟合误差为 17.9% 与 18.1%，计算类为 0%。写回后 4e 档案的 39 项参数来源中工程假设从 29 项降到 21 项，新增 6 项拟合值、6 项厂商编译输出与 4 项真机实测。

　　机器形状改为贴合 DIMM 拓扑。`contracts/hardware_profile.py:32` 与 `../genesim/src/config_loader.py:587` 定义同一份白名单 `CEVA_MACHINE_SHAPES`，允许 1 乘 64、8 乘 8、4 乘 16、1 乘 128 等组合，以总核数作为机器身份。4e 档案为 8 设备乘 8 簇，1e 档案是同形状的单 Engine 产品配置，128 核档案只用于 DP 副本场景，按时钟、乘法器、带宽等 64 核拟合值重新生成。双档由同一参数源派生，切换只换档案文件；`../genesim/run_all.sh` 用 `GENESIM_PROFILE` 环境变量贯通到最终仿真。

　　链路模型改为查表邮政模型。`contracts/hardware_profile.py:44` 的 `LinkSpec` 新增 `bandwidth_table`，`../genesim/src/backend/comm_lib.py:169` 的 `CommLink` 按“启动延迟加传输量除以查表带宽”计费，锚点之间做 log-log 线性插值，两端饱和。Host 到 DPU 的 12 档锚点由厂商提供的单 DPU 点对点实测曲线拟合，峰值 0.27 GB/s；DPU 到 Host 峰值 0.12 GB/s；启动延迟 500 纳秒为未标定假设。8 KB 档的查表带宽只有 0.072 GB/s，单次级间接力约 113 微秒，这是本版瓶颈结论的关键输入。

　　黑盒时延的参数化换算解决“扫描点了时钟却没改代价”的问题。`contracts/hardware_profile.py:128` 新增可选字段 `vendor_phase_scaling`，经 `genesim_overrides()` 下发到 `scheduler.vendor_phase_scaling`；genesim 的 `_vendor_phase_metrics()` 把黑盒时延按物理分量分解，计算分量随 Engine 时钟缩放、DMA 分量随 DDR 带宽缩放，两个分量的锚点都是 sidecar 自带的编译点，在编译点换算严格恒等。生产档案固定 `ddr_bandwidth_gbs=800`，对应厂商量产标准 0.8 TB/s 以上；扫描档位只改运行值，不触发算子重编。

　　在冻结的饱和负载上执行六类扫描与策略对照。负载为 64 个请求同时到达，输入 128 词元补齐到 256 执行，输出 64 词元，另有单请求轨迹报告逐词元时延。六类扫描各自只动一个维度，档位与作用机制见表 7。

<p align="center">表 7　六类扫描维度与档位</p>  

| 扫描维度 | 泳道与档位 | 作用机制 |
| ---- | ---- | ---- |
| 片内带宽 | bw24、bw50、bw100 | DDR 供给 24、50、100 GB/s |
| DDR 代际 | DDR4-2666/3200，DDR5-4800/5600/6400 | 折算 340.8 到 819.2 GB/s |
| 时钟等比 | clks500、clks750、clks1000 | 主频与带宽等比降档 |
| 时钟恒定 | clkc500、clkc750、clkc1000 | 只降主频，带宽保持 800 |
| Host 链路 | hostbw64、hostbw128、hostbw512、hostbw1024 | 查表整表乘 0.25 到 4 |
| 通信强度 | commh05、commh2、commfree | 整表乘 0.5、乘 2、近零 |
| 跨簇路由 | relaydirect | 与基线同配置复跑 |

　　基线与关键档位的结果见表 8。饱和基线总时延 128.50 秒，全词元吞吐 159.4 词元每秒，输出词元吞吐 31.9 词元每秒，平均逐词元时延 1827.9 毫秒，平均首词元时延 12.49 秒，流水利用率 9.4%。单请求总时延 3.02 秒、逐词元时延 27.3 毫秒，说明饱和负载下近 1.8 秒的逐词元时延不是引擎供给不足，而是 64 路请求在慢速链路下的并发争用。

<p align="center">表 8　基线与关键档位的性能数据</p>  

| 变体 | 总时延，秒 | 全词元吞吐 | 相对基线 |
| ---- | ----: | ----: | ----: |
| 基线 pp32 | 128.50 | 159.4 | 无 |
| 通信免费 | 7.82 | 2620.3 | −93.9% |
| Host 链路乘 4 | 34.07 | 601.2 | −73.5% |
| Host 链路乘 0.5 | 258.47 | 79.2 | +101.1% |
| pp16 | 86.69 | 236.2 | −32.5% |
| pp8 | 70.22 | 291.7 | −45.4% |
| pp4 | 74.62 | 274.4 | −41.9% |
| tp2c 图级张量并行对照 | 689.82 | 29.7 | +436.8% |

　　通信是首要瓶颈，证据有三层。最硬的是通信免费对照，总时延从 128.50 秒降到 7.82 秒，缩短 93.9%，流水利用率从 9.4% 升到 52.2%。其次是 Host 链路带宽阶梯，整表乘 0.25、0.5、2、4 的总时延为 514.78、258.47、65.25、34.07 秒，带宽每减半总时延约翻倍。第三是通信强度对照，整表乘 0.5 与乘 2 的结果与阶梯中对应档位逐位一致，说明本负载的通信流量全部落在 Host 与 DPU 之间的链路上。访存、DDR 代际、时钟与路由四个维度的总时延差异都在 ±0.4% 以内，被通信完全掩盖，这是“先修通信、再谈其他”这一优化排序的实验依据。

　　流水深度是通信条件下的第二杠杆。pp32 到 pp8 总时延单调下降，pp4 回升，曲线呈 U 形，已扫区间最优在 pp8；每解码步的级间接力次数等于流水深度减一，浅流水直接砍掉近半到四分之三的接力成本，但接力收益在 pp8 之后被每 DPU 串行层数的排队成本反超。浅流水的代价在首词元时延上，pp32 为 12.49 秒，pp8 为 18.53 秒，pp4 升到 44.93 秒。图级张量并行对照劣化 5.4 倍，与生产架构禁用图级张量并行的厂商要求互证。

　　目标反推的结论是容量远非约束。按 FP16 计算，每步必需字节为权重 13.48 GB 加 KV 12.88 GB，64 并发下目标步长 640 毫秒，必需聚合带宽 41.2 GB/s，折合每核 0.64 GB/s；三层带宽域的最小核数均为 1，算力条件 1.3 TFLOPS 对每核 FP16 12.288 TFLOPS 余量充足。通信阶梯的实测覆盖区间为 39.8 到 2620.3 词元每秒，目标 100 落在区间内。因此上百词元每秒的差距不在算力与访存容量，而在链路成本；实测达标路径是把 Host 与 DPU 之间的整表带宽提高 4 倍，hostbw1024 档实测输出词元 120.2 词元每秒，达标边界在 2 倍与 4 倍之间。

### 2.6 权重部署位宽与第二轮评测
　　第一轮瓶颈分析把 pp2 与 pp1 记为不可行，原因是编译器按 FP16 核算权重容量，pp2 的 10.22 GB 超过单 DPU 的 8 GB 门禁。厂商 GS 编译输出显示，transformer 线性层的权重每元素 4 位，4096 乘 4096 的层权重 8,388,608 字节，lm_head 每元素 8 位，权重注册表共 131,076,188 字节。本版把“部署常驻位宽”作为独立于数值类型与 GML 容器宽度的第三个量引入。

　　`contracts/dtypes.py:53` 新增 `WeightResidency`，按权重名归类：linear 为 4 位，lm_head 与 embedding 为 8 位，norm 返回 None 表示按数值类型占满；`residency_bytes()`（47 行）做张量级向上取整。`contracts/pim_tensor_spec.py` 的 `PIMTensorSpec` 末尾新增 `residency_bits`，只允许标在常驻 DPU 的权重上；`graph/spec_prop.py` 的 `propagate_specs()`（644 行）按策略给常驻权重标注；`memory/mem_planner.py` 新增 `weight_bytes()`（96 行），权重区打包、峰值与常驻台账三处改用它。`runtime/compile.py` 的 `compile_llama2()` 接受 `weight_residency`，主机编排器遇到压缩常驻的蓝图直接拒绝，因为主机只能搬运数值类型的完整字节。

　　genesim 端 `_apply_weight_residency()`（`../genesim/src/scheduler/gene_sim_scheduler.py:5030`）按放置 sidecar 的策略把权重边的常驻与首次加载字节乘 bits/16，只允许调用一次；`tune/config.py`、`tune/steps.py`、`tune/inputs.py` 把 `model.weight_residency` 接入配置、生效配置与编译身份；`RequestBound` 新增 `padded_prompt_tokens`，KV 峰值与上下文上界按补齐后的 prefill 行数计，与 genesim 运行时检查同标准。按部署位宽核算后 pp2 每 SMPU 7.38 GB、可通过，pp1 在 B=16 为 6.46 GB、B=1 为 3.95 GB，pp1 的可行边界是 B 不超过 16；FP16 对照下 pp2 为 12.37 GB、pp1 为 13.94 GB，未计 KV 即被拒绝。容量数字见表 9。

<p align="center">表 9　部署位宽下的单 SMPU 容量</p>  

| 形态 | B | 每 SMPU 常驻，GB | 8 GB 门禁 |
| ---- | ----: | ----: | ---- |
| pp2 | 64 | 7.38 | 通过 |
| pp1 | 64 | 14.48 | 拒绝 |
| pp1 | 32 | 9.13 | 拒绝 |
| pp1 | 16 | 6.46 | 通过 |
| pp1 | 1 | 3.95 | 通过 |
| pp2，FP16 对照 | 64 | 12.37 | 拒绝 |

　　第二轮评测在 12-06 重跑 40 条泳道，38 条成功，2 条是 pp1 在 B=64 与 B=32 的预期容量拒绝；与前版重合的 25 项读数逐位一致。新增读数包括：pp2 总时延 101.87 秒，可行但比 pp4 慢，U 形最优仍在 pp8；pp1 的 B=16 档总时延 32.61 秒、输出吞吐 31.4 词元每秒，与 32 级流水的整机基线 31.9 词元每秒相当；批量扫描 B=1 到 128 的输出吞吐为 21.2、25.7、28.7、30.4、31.1、31.8、31.9、31.9 词元每秒，逐词元时延随 B 线性增长；单颗 SMPU 在输入 128、输出 128 档的解码吞吐为 74.1 词元每秒。

　　单条 DIMM 的设计变量由 `scripts/dimm_roofline_sweep.py` 按算子估算给出，权重字节按部署位宽取，KV 与激活按 FP16 取，受限资源分主机接口、片内带宽、算力三类。这份表是设计空间上界，不含厂商引擎内部开销与查表链路，只用于相对比较。

### 2.7 工程改动
　　评测产物整体不入库。`.gitignore` 只保留一行 `test-results/`，此前约 75 行的交付白名单与 `scripts/aggregate_ceva_bench.py` 的 `--check-delivery` 一并删除。理由是白名单加入后没有一个文件真正进过库，评测路径带每次运行生成的 `attempt-<编号>` 目录，重扫一次整批路径都会变，入库只会增加历史噪声。聚合器逐点核对必需产物的能力保留，缺件记进 aggregate.json 的 `validation` 或 `missing_result_files`。证据改为仓外归档，12-07 的 40 条泳道、484 个文件、13 MB 已归档并附 SHA256SUMS。

　　流水线、全量测试与 genesim 全流程三条命令并行解耦。此前流水线与 pytest 共写 `test-results/full-pipeline/` 与 genesim 的 models、results、pim_traces 三个共享目录，一次全量 pytest 曾把正在运行的 67 分钟仿真的配置改写，导致结果无法落盘。现在 `scripts/run_full_pipeline.py` 把产物、配置、轨迹、仿真结果与 trace 缓存全部收进 `--log-dir` 指定的 `work` 目录，共享轨迹复制成私有副本，`step_e_simulate()` 的清空与读取都只针对私有目录；`tests/conftest.py` 新增会话级审计钩子，任何测试向流水线默认工作目录写文件会立刻失败。定向验证 234 通过、4 跳过，全量快速回归 2732 通过、9 跳过，编译阶段 `--skip-simulation` 79 秒通过且 genesim 共享目录的修改时间保持不变。

　　测试与长跑事故的修法一并收进本版：三个 `test_main_*_locates_existing_config` 用例补 `--log-dir` 隔离；长跑期间冻结配置文件与源码，避免运行身份变化导致泳道全部被拒；三个扫描脚本补执行位；等待脚本的 `pgrep -f` 加自身排除，避免匹配到自己的命令行而永不退出。

### 2.8 三仓改动分工
　　按仓库归纳的改动面见表 10。pim-compiler 承担契约、编译入口、代价桥接、脚本与配置；genesim 承担调度、IR、vpu、链路、清单与配置；FlagTree 零改动，只作为算子编译器提供相位属性与编译预算接口。

<p align="center">表 10　三个仓库的改动分工</p>  

| 仓库 | 改动面 | 代表性文件 |
| ---- | ---- | ---- |
| flagos-pim-compiler | 契约、编译、桥接、脚本、配置、测试 | `contracts/vendor_phase.py`、`runtime/compile.py`、`genesim_bridge/phase_mapping.py` |
| genesim | 调度、IR、vpu、链路、清单、配置、测试 | `../genesim/src/scheduler/gene_sim_scheduler.py`、`../genesim/src/backend/comm_lib.py` |
| FlagTree | 零代码改动 | 相位属性与编译预算接口不变 |

　　FlagTree 零改动的依据有三条。源码仓的 develop 与 origin/develop 都停在 `a53187033`；两处源码副本在 2026-11-19 之后没有文件改动；本版 phase 链路仍经 `#pim.phase_spec` 属性读取相位真源，编译预算仍经 `PIMHardwareConfig` 下发到 `../flagOS-installers/FlagTree/lib/Dialect/TritonPIM/Transforms/TileToBudget.cpp`，接口未变。因此表 10 把 FlagTree 记为只读参与方，不作为改动仓库。

## 3. 技术原理

　　本章解释三条能力线为什么能工作。多 batch 的关键是把组当成一个请求；phase 级代价的关键是把厂商实测数据做成自描述、可追溯的 sidecar；硬件拟合的关键是让参数来源可核对、让扫描作用在正确的运行时位置。三条线都建立在同一套 contracts 契约之上。

### 3.1 closed batch 组执行
　　closed batch 的核心取舍是“组即合并请求”，而不是在派发层跨请求合并。这样组天然继承现有的准入、依赖跟踪、资源互斥与流水重叠机制，不需要在一万行的调度器里重写事件循环。组占一个 request_index，携带 `slots=B`，步链长度为 prefill 步数加 `output_length−1`；`closed_batch_binding()` 把组行数、每槽 past 与每槽 KV 长度定义成单一真源，算子绑定、依赖边计费、集合通信与首次使用四类消费面都从它取值。

　　prefill 合批一步执行，形状为 `Tq=B×S`、每槽 KV 长度 S、槽数 B，注意力按 B 个块对角序列分别计价，避免把不同请求的 token 混进同一个注意力窗口。decode 步合并为 `Tq=B`，KV 项按槽数放大。首 token 时点记为 prefill 完成时刻，所有 B 的 TTFT 与 TPOT 同一定义；逐槽策略则在最后一个逐槽 prefill 步完成时记录，与主机执行器的逐槽采样边界一致。

　　权重复用收益来自真实编译产物。placement 按相位导出 `prefill_b{B}` 与 `decode_b{B}`，GEMM 执行按 `ceil(M/tile_m)` 折算重放，权重搬运份数随 B 摊薄。两点线性拟合的截距就是权重字节，与 M 无关，在 `Tq=B` 处求值即可覆盖合并行数，不需要逐档重测成本系数。前置实验用同一 linear 的 M=1 与 M=8 产物验证：M=8 的 `tile_m=8`，权重搬运 1.010 份，摊薄机制在真实链路上确实触发。

　　时间归因按目标资源交段做四项守恒。旧做法用“暴露等待”与“链路等待减本组全资源忙时覆盖”两个代理量，与本组是否真的占用着等待的目标资源无关；round21 用最小事件反例证明，两组共享链路时，9 秒等待中有 3 秒被本组另一独立 PU 的忙时覆盖，真实组间等待会被挤进 sync，守恒式仍然成立。现在的做法是让每份等待区间找到其目标资源的占用者，组内、组间、busy、sync 四项按优先级互斥分账，负数直接抛，守恒断言只能证明分账完整，分类正确性由反例黄金值单独钉住。

### 3.2 vendor phase sidecar
　　phase 级代价的数据面是一条证据链。厂商每次编译都会在 `raw_profilers` 目录落一份 profile JSON，逐层记录 422 个 phase 子算子的周期数与访存字节数；main.log 记录命令行、线程号与哈希种子；bundle 是本仓导出的 gml 文本与 bin 目录。采集器先把三者的身份互核，再提取逐层数据；三者不同源时直接拒绝，不产出 sidecar。这样每个实测数字都能指认到具体文件的具体字段。

　　映射面分两阶段是为了让三套编号真正对齐。厂商层名、GML 节点号与 genesim 算子编号彼此不相识，第一阶段用完整名配对与去后缀最长前缀匹配还原基名，第二阶段用算子家族表、逐头身份与边上的数据流对齐。RoPE 这类多层共用的代价按份均摊，DQ 量化层归到消费它的算子，结构性算子与图域外算子分别单列，只有可映射范围内配对失败才算空洞。映射空洞非空即导出失败，避免“看起来对上了”的静默错误。

　　消费面用黑盒查表加执行图守卫。sidecar 的值先落到未展开的中间表示，张量并行展开时按 flops 的既有语义等比折算到分片，展开收口处复核分片是否丢失实测值，丢失即抛错。vpu 的三个计时入口先查表，命中时返回“周期数乘 sidecar 自带周期长度”的黑盒时延，未命中才走旧链路推算。代价来源的声明以执行图是否真正生效为准，仿真摘要只在生效时写入 `cost_source`，旧链路的摘要键集合保持不变。

　　运行域绑定防止不同硬件档位的代价被错用。装载时核对 Engine 数与规格、逐档数据类型折算的字节数与 conf 的每元素字节数、设备校正系数的档位与 sidecar 登记档位；GS 编译频率 1250 MHz 与产品频率 750 MHz 是既定分域，厂商周期一律按 sidecar 自带频率换算，不做频率比较。设备校正系数把 L2A 的逐层串行和与设备级仿真对齐：decode 档 0.56442，prefill 档 3.0738025518262795，两者都带形状、硬件上下文、负载定义、M1 摘要与 counters 证据，失配即拒绝校正运行。

### 3.3 硬件档案与查表链路
　　硬件档案是全链路唯一参数源。一份档案同时派生算子编译预算 `PIMHardwareConfig`、图编译内存预算 `HwBudget`、固定 PU 映射输入与 genesim 的生效配置；时钟、周期和链路只改仿真，其余改动参与编译键。参数来源分五类：真机测得的 `ceva_measured`、厂商编译输出的 `gs_output`、厂商给定标准的 `customer`、按厂商数据拟合的 `fitted`、未获测量的 `assumption`。每项都登记在 `parameter_sources` 里，报告附录可逐项核对。

　　机器形状以总核数为身份。`CEVA_MACHINE_SHAPES` 允许 1 乘 64、8 乘 8、4 乘 16、1 乘 128 等组合，物理含义是一条 DIMM 就是一个设备，设备上再分簇。4e 档案用 8 乘 8，贴合一条 DIMM 八个簇的拓扑；1e 档案是同形状的单 Engine 产品配置；128 核档案只用于 DP 副本，按时钟、乘法器、带宽等 64 核拟合值重新生成，与 64 核只差机器形状与名称。

　　查表邮政模型让链路代价随传输尺寸变化。旧模型是一个峰值带宽标量加固定延迟，小包与大包同价，与厂商实测曲线不符。新模型把链路时延写成启动延迟加传输量除以查表带宽，锚点之间做 log-log 插值，超过 32 MB 用饱和锚点，小于 8 B 用最小锚点。12 档锚点来自单 DPU 点对点实测曲线，Host 到 DPU 峰值 0.27 GB/s，DPU 到 Host 峰值 0.12 GB/s，8 KB 档只有 0.072 GB/s。小尺寸段的有效带宽大幅下降，是通信成为首要瓶颈的直接原因。

　　参数化换算让扫描作用在正确的运行时位置。厂商 phase 时延按编译点固定，不随扫描点的时钟变化；如果只改 conf 里的时钟而不改黑盒时延，扫描就是空跑。现在的做法是把黑盒时延按物理分量分解，计算分量随 Engine 时钟缩放，DMA 分量随 DDR 带宽缩放，两个分量以 sidecar 自带的编译点为锚，在编译点换算严格恒等。这样时钟与带宽档位只改运行值，不触发算子重编，扫描点之间也可以复用同一份编译产物。

### 3.4 权重部署位宽
　　权重容量必须区分三个量。数值类型决定执行与激活的字节，GML 容器宽度决定一个值在文本与缓存里占几字节，部署常驻位宽决定 GS 编译压缩后器件上实际占几位。前两个量本版一字未动，只引入第三个量。`WeightResidency` 按权重名归类，`weight_bytes()` 在内存规划的三处替换原来的数值类型字节计算，权重区、峰值与常驻台账因此用同一份定义。

　　`residency_bits` 是 `PIMTensorSpec` 上的可选字段，只允许标在常驻 DPU 的权重上。编译时 `propagate_specs(weight_residency=...)` 按策略给常驻权重标注；放置 sidecar 顶层写 `weight_residency`，genesim 的 `_apply_weight_residency()` 按同一份归类规则把权重边的常驻与首次加载字节乘 bits/16，只允许调用一次。主机编排器遇到压缩常驻的蓝图直接拒绝，因为主机只能搬运数值类型的完整字节；这套位宽只供仿真评估，不是可执行的主机计划。

### 3.5 并行编译与工作区隔离
　　线程池只并行子进程型编译。被并行的任务是 `triton-opt` 与 `gcc` 的子进程调用，线程只负责等待；每个编译键写各自的内容寻址缓存文件，同键编译还有 `flock` 文件锁，唯一键先去重再派发，同键不会并发编译。GPU 捕获路径（FlagGems 实跑加全局补丁）不进池，保持串行。回填按提交顺序进行，`widths.setdefault` 等“首见优先”聚合与串行版一致，sidecar 与 IR 产物逐字节等价。

　　pytest 的分组并行按策略切分。策略级用例带 `xdist_group` 标记，同一策略固定同一 worker，共享 module 级编译结果；其余 7B 文件整文件一个 worker，避免 32 个 worker 各持一份 7B 模型撑爆内存。worker 内的 BLAS 与 torch 线程限为 4，主进程与串行模式不限。

　　工作区隔离让三条命令可以同时跑。流水线把自己的模型骨架、精化 IR、放置 sidecar、轨迹副本、仿真结果与 trace 缓存放进 `--log-dir` 指定的 `work` 目录的四个子目录；共享轨迹在仿真前复制成私有副本，`step_e_simulate()` 的清空与读取只针对私有目录；`tests/conftest.py` 的审计钩子禁止测试向流水线默认工作目录写文件。`.opcompiler_cache` 仍是共享的内容寻址缓存，删缓存只会导致重编，不会给出错误产物；同一个 `--log-dir` 的两次流水线仍会互写，需要并行时各传不同的 `--log-dir`。

## 4. 这一版修掉的问题

　　本版的问题修复跨三条线：多 batch 经 26 轮评审、82 条问题；phase 级代价与硬件拟合两需求合并评审 23 轮、120 条报告项；CEVA 性能需求面向本需求的问题 21 条。下面只列会改变数值、契约或交付物的问题，局部文字与排版修复不单列。

### 4.1 多 batch 计价与语义

　　多 batch 的关键问题与修法见表 11。

<p align="center">表 11　多 batch 的关键问题与修法</p>  

| 问题 | 修法 |
| ---- | ---- |
| prefill 三层 batch 语义不一致，图执行 `[B,S]`、产物只导 M=S、genesim 逐槽绑定 | 三层统一为合批一步，逐 B 导出 `prefill_b{B}` |
| 合并 decode 的 KV 计费不随 B 放大 | `Operator.kv_slots` 单一真源，KV 项按槽数放大 |
| 归因用暴露等待等代理量，真实组间等待被挤进 sync | 目标资源交段四项守恒，反例沉淀为黄金值 |
| 编译期容量墙写死 `MAX_SEQ=64`，与 trace 脱节 | 容量标准从实际 trace 推导，缺键或不一致直接抛 |
| 四项守恒台账使事件循环仿真开销高一个数量级 | 轨迹核缓存、形状与请求按步记忆化、交段双指针聚合 |
| `compiled.state` 恒为单槽，B>1 在 prefill 前抛错 | 状态按 B 槽初始化，公开契约用例锁定 |
| 集合通信字节携带导出档 batch 维，结果随无关输入漂移 | 导出端除回单行，sidecar 版本 6 加装载门禁 |
| 合批 prefill 依赖传输少算 B 倍 | `closed_batch_binding` 单一真源，四类消费面共用 |
| 多槽 TTFT 记在首个合并 decode 步，TPOT 为零 | 首 token 时点统一为 prefill 完成，两种策略各留黄金值 |
| 逐槽优化只在仿真端可执行，生产导出链未传开关 | 执行策略升为统一编译输入，导出端缺计划即退出 |

　　这些修复的验证以跨层锚点与黄金值为主。prefill 合批的跨层锚点用 B=2 与 B=4、S=17 检查图执行折叠 M 与产物 `tile_m`、权重字节逐项一致；KV 计费用真实 `PIMVPU` 与真实相位链 pimir 的锚点用例验证，旧 mock 路径曾掩盖三层缺陷；归因方法的最小反例在 round22 定案后沉淀为 `TestLinkWaitCoveredByOwnBusy`；传输绑定与首 token 各有 4 条与 2 条黄金值，round26 复核零复发。

### 4.2 phase 级代价链路

　　phase 链路的关键问题与修法见表 12。

<p align="center">表 12　phase 链路的关键问题与修法</p>  

| 问题 | 修法 |
| ---- | ---- |
| 张量并行分片静默丢失实测代价 | 分片按 flops 语义折算，展开收口复核，丢失即抛 |
| 实测 DMA 分项之和超过总量，原契约整份拒绝 | 删除 dma 不超过 engine 的约束，dma 标为重叠上界 |
| 图域外算子使映射空洞校验永真失败 | 图域外算子单列一类按旧模型计费，空洞只留可映射范围 |
| 参考产物同构不同号，profile 与参数卡分属两次编译 | 同源冻结三件套加证据链校验，不同源直接拒绝 |
| sidecar 未绑定运行场景，1e 配置可装载 4e sidecar | 装载入口核对 Engine 数、字节数与设备系数档位 |
| 直接映射缺形状证据，GML 不变而中间表示全块异形也能过 | 主缓冲双射加逐维形状域比对，探针可造 4097 条空洞 |
| 厂商编译槽目录在编译期新建，差集快照漏新槽 | 编译后重新枚举目录再算差集 |
| 展开图组派发就绪核验用近似判断，张量并行对照崩溃 | 按完成时刻精确判定，同资源队列排空 |

　　phase 链路的修复以“数据随图走、证据随数据走”为主线。张量并行展开是最大的一次根因修复：落值对象与执行对象不是同一张图，224 个投影 GEMM 与 32 个逐元素乘的分片曾静默回退旧链路，台账按未展开图统计完全看不见；修复后执行图上 11236 个算子中 10368 个携带实测字段。证据链修复让双档 sidecar 的 844 层、68096 条引用零悬空；形状证据修复用异形探针证明，64 个逐元素加改成异形会产生 68 条空洞，6144 个逐头算子的特征维从 128 改成 64 会产生 4097 条空洞，合法真实数据零行为变化。

### 4.3 硬件拟合与评测长跑

　　硬件拟合与评测长跑的关键问题与修法见表 13。

<p align="center">表 13　硬件拟合与评测长跑的关键问题与修法</p>  

| 问题 | 修法 |
| ---- | ---- |
| 1e 档案计算单价按 32K 与 8K 网格统一乘 4，混用精度 | 删除乘 4，1e 与 4e 同精度单价一致 |
| 目标反推把 FP16 再折成 2 倍 INT8 操作数，核数翻倍 | 同单位直除，FP16 与 INT8 核数均为 1 |
| 22 泳道同时加载 7B 模型，约两分钟后整机崩溃 | 每 6 条一批、批间 90 秒，编译后释放权重 |
| 编译产物落盘后权重缓存不释放，11 小时钉住 308 GB | `_real_compile()` 清空模型缓存并回收内存 |
| 已完成算子集合单调增长，每个进程约 17 GB | 改为按步登记与入队登记两个有界结构 |
| 基线启动后同步配置，22 泳道因运行身份变化全部被拒 | 长跑期间冻结一切配置与源码 |
| 厂商分析器拒绝 prefill 128，且错误处理掩盖真实原因 | 基准改为输入 128 补齐 256，并列入厂商咨询 |
| 权重按 FP16 核算，pp2 与 pp1 被误判不可行 | 按部署常驻位宽核算，pp2 与 pp1 各档重测 |

　　长跑事故的修法有一个共同前提：任何影响运行身份的配置或源码在长跑期间都不能动。12-01 的 22 泳道全拒就是基线启动三分钟后同步了 genesim conf 文本，conf 摘要进入 sim_key，22 条泳道全部被拒；基线重跑后两轮 `total_time_s` 逐位一致，证明 `parameter_sources` 纯文本不影响计算。内存事故的三个根因分别处理：分批发射把编译期峰值从约 350 GB 压到 19.5 GB，编译后释放权重把稳态从 308 GB 压到 6.9 GB，有界登记结构把每个仿真进程的 17 GB 增长消掉；22 泳道错峰发射的峰值约 117 GB。

### 4.4 工程与测试

　　工程与测试的关键问题与修法见表 14。

<p align="center">表 14　工程与测试的关键问题与修法</p>  

| 问题 | 修法 |
| ---- | ---- |
| 全量 pytest 改写流水线配置，67 分钟仿真白跑 | 流水线产物收进私有 `work`，测试审计钩子禁写 |
| 单测把伪 PASS 写进 runs 归档树 | 路径打桩与写守卫 |
| 评测路径每次重扫都变，白名单入库只增噪声 | `test-results/` 整体不入库，证据仓外归档 |
| 扫描脚本在运行中被改写，bash 按旧偏移读文件 | 长跑期间冻结脚本，存活包装进程单独看护 |
| 等待脚本 `pgrep` 匹配到自身，永不退出 | 排除自身 PID |
| 三个扫描脚本丢失执行位 | 补 `chmod +x` |

## 5. 环境与容量要求

　　基础环境与 v0.0.13 相同，操作系统、GPU、网络、CEVA 工具链与 license、root 要求见 v0.0.13 第 5 章。本版新增的要求集中在内存、磁盘、厂商工作区产物与并行纪律，一并列在表 15。

<p align="center">表 15　本版环境与容量要求</p>  

| 项目 | 要求 |
| ---- | ---- |
| 单核 CEVA | 同 v0.0.13：厂商工作区、license 服务器可达、磁盘至少 130 GB |
| 多 CEVA 级联 | 同 v0.0.13：PP2 一次完整运行约 9.6 小时、磁盘约 63 GB |
| phase 扫描主机 | 112 核、503 GB 内存的 CPU 服务器，无可用 GPU |
| 22 泳道并行 | 错峰发射峰值约 117 GB，稳态约 154 GB |
| 单泳道时长 | out64 设定下约 3 小时，全链基线加 22 泳道约 7 小时 |
| 40 条泳道重跑 | 12-06 实测 38 条成功、2 条预期容量拒绝 |
| 冻结重放包 | 52 MB，含 844 层 sidecar 与同源三件套 |
| FlagTree | develop 分支含 `a53187033`，本版零改动 |
| 评测证据 | `test-results/` 不入库，归档到仓外并附 SHA256SUMS |

　　断点与复用可以压缩复核成本。多 CEVA 级联沿用 v0.0.13 的 `--cache-from` 三重校验复用；phase 扫描的策略泳道采用两段式，第一遍 tune 产出并缓存该策略的编译产物，第二遍复用编译缓存完成 vendor 仿真；流水线 `work` 目录下 models 的精化身份清单会让未变化的 IR、放置与硬件档案跳过重精化。同一 `--log-dir` 的两次流水线仍会互写，需要并行时各传不同的 `--log-dir`。

## 6. 安装步骤

　　6.1 到 6.6 与 v0.0.13 第 6 章逐条相同，此处照抄关键命令；6.7 是本版新增的同步与产物要求。FlagTree 本版零改动，安装要求与 v0.0.13 相同，develop 分支含 `a53187033` 即可。四个安装脚本都不需要 root，也不需要 GPU；纯 CPU 机器上 2-install-pytorch.sh 必须加 `--torch-cpu`。

### 6.1 系统命令自检

```bash
for c in git tar gzip dpkg-deb apt-get awk sed find make cc c++ ar ld curl; do
  command -v "$c" >/dev/null 2>&1 || echo "缺: $c"
done
```

　　有任何一行“缺”就停下来找管理员预装，后面的脚本不会替你装系统包。

### 6.2 网络

```bash
export UV_HTTP_TIMEOUT=600
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
```

### 6.3 四个安装脚本

```bash
git clone https://github.com/jingge815/flagOS-installers.git
cd flagOS-installers

bash 0-install-flagtree.sh        # 最慢：编译 LLVM/Triton/PIM pass，约 23 GB
bash 1-install-flaggems.sh
bash 2-install-pytorch.sh --torch-cpu
bash 3-install-model-inference.sh --torch-cpu \
    --model-path /path/Llama-2-7b-hf --skip-inference
```

　　环境脚本只能 `source`，不能直接执行。后面的验证只需要 source 最后一个：

```bash
source /path/flagOS-installed/pytorch/env-pytorch.sh
```

### 6.4 图编译器与 GeneSim

```bash
cd /path
git clone https://github.com/jingge815/flagos-pim-compiler.git
git clone https://github.com/pimtools/genesim.git

cd /path/genesim
./install.sh --skip-attacc --torch-cpu
uv pip install "torch-geometric==2.8.0.post1"
```

### 6.5 GML 参考产物与 paths.json

　　`paths.json` 的全部键与 v0.0.13 相同，本版没有新增键，照 v0.0.13 6.5 节配置即可。配完确认都解析到真实路径：

```bash
source /path/flagOS-installed/pytorch/env-pytorch.sh
python -c 'from genesim_bridge.paths import describe; print(describe())'
```

### 6.6 CEVA 工作区

　　CEVA 工作区按 v0.0.13 6.6 节从甲方交付包整体拷贝并配置 `ceva_workspace`、`ceva_reference_dir`、`ceva_embedding` 三个键，确认厂商 license 服务器可达与磁盘余量。多 CEVA 级联所需的段式 runner、多核 DDR 布局、受控仿真会话与 run_cascade.sh 六步编排，沿用 v0.0.13 6.7 节的工作区同步；本版没有新增工作区代码改动。

### 6.7 本版同步项

　　本版的代码改动分布在 pim-compiler 与 genesim 两个仓库，撰写时都在工作区未提交。新机器同步时按表 16 核对，缺一项就可能跑到旧代码或无法复现 phase 链路。

<p align="center">表 16　本版同步项</p>  

| 仓库 | 同步内容 | 核对方式 |
| ---- | ---- | ---- |
| flagos-pim-compiler | `ca6df26` 加工作区改动 | `git log -1` 与 `git status` |
| genesim | `5514fdb` 加工作区改动 | `git log -1` 与 `git status` |
| FlagTree | 保持 `a53187033`，不改 | `git log -1` |
| CEVA 工作区 | 沿用 v0.0.13 的未提交补丁 | run_cascade.sh 可执行 |
| 厂商产物 | `ours_20261126` 与 `ours_in256_20261129` 两个 bundle，或冻结重放包 | 冻结重放逐字节通过 |

　　phase 扫描依赖两个厂商 bundle 与同源 profile。decode 档来自 `ours_20261126`，prefill 档来自 `ours_in256_20261129`；如果没有这两份产物，先用 7.4 的冻结重放验证实现，再按 7.5 的步骤 2 与步骤 3 现场生成。厂商工作区与冻结包都不随 git 仓库交付，新机器要先拷贝或重新生成。

## 7. 验证步骤

### 7.1 验证顺序与判据

　　验证顺序与判据见表 17。

<p align="center">表 17　验证顺序与判据</p>  

| 序 | 验证项 | 覆盖什么 | 耗时 |
| -- | ---- | ---- | ---- |
| 1 | pim-compiler 快速回归 | 全部契约与单测，含多 batch 与 phase 定向 | 约 3 分钟 |
| 2 | 7B 全量 | 图编译、执行器与对拍 | 约 26 分钟 |
| 3 | 多 batch 定向与端到端 | 组执行、计价、归因、报告门禁 | 分钟级到 5 分钟 |
| 4 | phase 冻结重放 | sidecar 逐字节与仿真重放 | 秒级到分钟级 |
| 5 | genesim 全量 | 调度、链路、清单、容量 | 约 30 分钟 |
| 6 | CEVA 性能扫描 | 基线、六类扫描、策略与反推 | 约 7 小时 |
| 7 | 多 CEVA 级联 | 蓝图、驱动、评估 | 约 9.6 小时 |

　　验证分三层：先跑单元与快速回归，确认契约与旧行为不变；再跑定向与冻结重放，确认新链路的数值与证据链；最后才是小时级扫描与级联。小时级命令只在收尾各跑一次，且用 `setsid nohup` 脱离会话。本文的数字来自各特性技术文档与 12-07 的并行解耦实测，本次撰写没有重跑这些命令；读者复现时以实际输出为准。

### 7.2 pim-compiler 快速回归与 7B 全量

```bash
cd /path/flagos-pim-compiler
source "$(python3 -c 'import json;print(json.load(open("paths.json"))["pytorch_env_script"])')"

python -m pytest tests/ -q -k "not llama2_7b"
#    预期: 2732 passed, 9 skipped（2026-12-07 实测 189.88 秒）

python -m pytest tests/ -q -k "llama2_7b"
#    预期: 48 passed（2026-12-06 实测 25 分 38 秒）
```

　　快速回归缺省 32 路并行，单文件调试时加 `-n 0` 关闭。7B 全量包含 B=2 的执行器对拍用例，prefill 与每步 decode 的 logits 与单卡 PyTorch 比，容差为 max<0.2、mean<0.02。12-06 的 48 条通过是在权重部署位宽改动之后跑的；12-07 的并行解耦只动流水线路径与测试，不触及执行数值。

### 7.3 多 batch 验证

```bash
# 定向用例：编译、KV、内存、执行、代价与报告
python -m pytest tests/test_compile_batch.py tests/test_kv_layout_batch.py \
  tests/test_mem_planner_batch.py tests/test_executor_batch.py \
  tests/test_cost_batch.py tests/test_batch_sweep_report.py -q

# 单档端到端受控对照 B=4、G=1（约 5 分钟）
python scripts/run_full_pipeline.py --num-stages 4 --batch 4 --groups 1 \
  --max-requests 4 --log-dir test-results/full-pipeline-r23-smoke
#    预期: EXIT=0，forward_steps=69，四项守恒相加等于墙钟
```

　　单档对照的产物是旧语义数字，传输量与 TTFT 在 round25 修复后已失效并就地降级标注；它现在只用于验证组执行、KV 倍数、守恒与冻结落位的机制，不作为新数字引用。新语义的全档扫参按用户 2026-11-25 终裁登记不执行，重扫前“最优配置”结论视为未定。

```bash
# 扫参示例：B 与 G 的笛卡尔积，先导出全部档、只仿真子集
python scripts/run_full_pipeline.py --num-stages 4 \
  --batch 1,2,4,8 --groups 1,2 --sim-batches 1,2,4,8 \
  --max-requests 32 --log-dir test-results/full-pipeline-bsweep

# 四个优化开关
python scripts/run_full_pipeline.py --num-stages 4 --batch 4 --groups 1 \
  --weight-reuse --pipeline-overlap --replicas 2 --kv-head-pin \
  --log-dir test-results/full-pipeline-opt
```

　　扫参报告写入 `<log-dir>/report*.md`，索引里带产物指纹、统计标准维度与过期行标注。报告生成器的 `_caliber_findings()` 会按 `result_schema` 自动给旧语义产物加警示；看到“旧语义/推荐未定”字样时不要引用推荐行。B=1 的逐位回归由 `test_b1_export_identical` 等锁定用例保证；B=2 的 7B 对拍可用 `pytest tests/test_executor_llama2_7b.py::test_b2_prefill_and_decode_match_torch -q` 单独跑，约 11 分钟。

### 7.4 phase 级代价链路验证

```bash
cd /path/flagos-pim-compiler
source "$(python3 -c 'import json;print(json.load(open("paths.json"))["pytorch_env_script"])')"

# 冻结重放：采集与映射重跑，sidecar 与快照逐字节一致（秒级）
bash tests/data/vendor_phase_gt_v2/replay.sh

# 加仿真：用包内 conf 模板与轨迹重跑 genesim（分钟级）
bash tests/data/vendor_phase_gt_v2/replay.sh --simulate
#    预期: total_time_s 与冻结基线一致，摘要 cost_source=vendor_phase
```

```bash
# 定向用例：采集、映射、编排、对照与契约
python -m pytest tests/test_vendor_phase_costs.py tests/test_phase_mapping.py \
  tests/test_run_full_pipeline_phase.py tests/test_compare_phase_eval.py \
  tests/test_refine_identity.py -q
#    预期: 279 passed, 4 skipped（2026-12-05 实测 7.38 秒）

# 默认旧链路，摘要中不应出现 cost_source
python scripts/run_full_pipeline.py --num-stages 4

# 新链路：冻结 profile 与同源 bundle
python scripts/run_full_pipeline.py --num-stages 4 --cost-source phase \
  --profile-json <decode 档 profile JSON> --profile-json <prefill 档 profile JSON> \
  --phase-bundle <同源 bundle>

# 需要现场跑厂商 GC 与 L2A 时，上面的新链路命令加：
#   --vendor-compile --phase-run-name <名>
# 没有 license 或只想验证实现时，用上面的冻结重放。

# 三方对照报告
python scripts/compare_phase_eval.py --old-results <旧链路结果> \
  --new-results <新链路结果> --sidecar <sidecar> \
  --oplevel <oplevel 中间表示> --m1 <profile JSON> --out <报告>
```

　　旧链路的判据是产物逐字节不变、摘要键集合不变；新链路的判据是 sidecar 证据链通过、映射空洞为零、摘要 `cost_source=vendor_phase`、台账 `gaps=0`。冻结重放的 `--simulate` 使用包内 conf 模板与轨迹，当前代码重放的 `total_time_s` 为 258.928 秒，与冻结基线一致；该数字是查表链路新模型，旧快链路时代的 12.938 秒不可直接对比。

### 7.5 CEVA 性能瓶颈分析实验

　　本节给出从轨迹冻结到报告汇总的完整命令链，按执行顺序排列。步骤 1 到 5 产出的 sidecar 与设备系数是扫描的静态输入；如果已有冻结产物，可跳过 1 到 5，直接从步骤 6 开始。所有长跑都用 `setsid nohup` 脱离会话。

```bash
# 0) 环境激活，每个新 shell 执行一次
cd /path/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
GENESIM="$(python3 -c 'import json; print(json.load(open("paths.json"))["genesim_root"])')"
CEVA_WS="$(python3 -c 'import json; print(json.load(open("paths.json"))["ceva_workspace"])')"
CEVA_REF="$(python3 -c 'import json; print(json.load(open("paths.json"))["ceva_reference_dir"])')"

# 1) 冻结轨迹：64 请求与单请求，输入 128 补齐 256，输出 64
( cd "$GENESIM" && .venv/bin/python scripts/trace_generator.py \
    --fixed --num_requests 64 --input_len 128 --output_len 64 --is_prefill true \
    --padded_query_len 256 --fixed_arrival_time_ns 0 \
    --output traces/phase_bench_64r_in128_pad256_out64.json && \
  .venv/bin/python scripts/trace_generator.py --fixed --num_requests 1 \
    --input_len 128 --output_len 64 --is_prefill true --padded_query_len 256 \
    --fixed_arrival_time_ns 0 \
    --output traces/phase_bench_1r_in128_pad256_out64.json )

# 2) 整包 GML 导出，编译窗口 256
python scripts/export_gml.py --ceva-max-seq 256 \
    --ceva-reference "$CEVA_REF" --use-opcompiler \
    --out-dir "$CEVA_WS/bundles/ours_in256_20261129"

# 3) 厂商 GC 与 L2A 编译 prompt@256，约 5 分钟
( cd "$CEVA_WS" && source env.sh && python3 scripts/compile_gml.py \
    bundles/ours_in256_20261129 runs/ours_in256_20261129 \
    prompt/model_layers_0_prompt_v2 )

# 4) 双档 sidecar 导出，decode@1024 与 prefill@256 逐对成组
python scripts/export_phase_costs.py \
    --bundle "$CEVA_WS/bundles/ours_20261126" \
    --profile-json <decode 档 profile JSON> --main-log <decode 档 main.log> \
    --bundle "$CEVA_WS/bundles/ours_in256_20261129" \
    --profile-json <prefill 档 profile JSON> --main-log <prefill 档 main.log> \
    --ir "$GENESIM/models/llama2_7b_pimir.ir" \
    --placement "$GENESIM/models/llama2_7b_tp16_pp4_placement.json" \
    --out "$GENESIM/models/llama2_7b_vendor_phase_in256.json"

# 5) 设备级校准与 prefill 系数推导，已有产物可跳过
( cd "$CEVA_WS" && LM_LICENSE_FILE=<许可证> bash run_all.sh -n ours_in256_dev \
    --gml-bundle bundles/ours_in256_20261129 -s 10 --token-check warn )
python scripts/derive_prefill256_factor.py \
    --counters "$CEVA_WS/runs/ours_in256_dev/run/performance_counters.txt" \
    --sidecar "$GENESIM/models/llama2_7b_vendor_phase_in256.json" \
    --out test-results/ceva-phase-bench/prefill256_factor.json
python scripts/apply_prefill256_factor.py \
    --record test-results/ceva-phase-bench/prefill256_factor.json
```

```bash
# 6) 一键重跑链：清陈旧产物、基线 tune、22 条泳道并行接力
setsid nohup scripts/run_phase_bench_chain.sh > /tmp/phase_chain.log 2>&1 &

# 7) 策略泳道：单请求、pp16 与 pp8、图级张量并行对照
scripts/run_phase_bench.sh single
scripts/run_phase_bench.sh strategy
scripts/run_phase_bench.sh tp2contrast

# 8) 权重部署位宽相关档位：pp1 的 B=16 与 B=1、单颗 SMPU、批量扫描
scripts/run_phase_bench.sh strategypp1b16
scripts/run_phase_bench.sh strategypp1b1
scripts/run_phase_bench.sh singlesmpu
scripts/run_phase_bench.sh batch

# 9) 汇总矩阵、聚合与反推
python3 scripts/harvest_phase_results.py \
    -o test-results/ceva-phase-bench/matrix.md
python scripts/aggregate_ceva_bench.py --root test-results/ceva-phase-bench
python scripts/tokens_target_roofline.py \
    --model-config /path/Llama-2-7b-hf/config.json \
    --profile contracts/profiles/ceva_64core_4e.json \
    --per-core-bandwidth-gbs 202.5 \
    --sweep-jsonl test-results/ceva-phase-bench/roofline_sweep_input.jsonl \
    --out test-results/ceva-phase-bench/roofline.md

# 10) 容量表与单条 DIMM 设计空间，可选
python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 --batch 64 \
    --residency --out test-results/ceva-phase-bench/capacity_w4.md
python scripts/dimm_roofline_sweep.py \
    --model-config /path/Llama-2-7b-hf/config.json \
    --out test-results/ceva-phase-bench/dimm_roofline.md
```

　　`scripts/run_phase_bench.sh` 的阶段名是单一映射，`baseline` 只跑基线，`bandwidth` 只跑三条带宽泳道，`batch` 顺序跑 B=1 到 128 六档，`all` 展开 37 个任务。基线完成前不能跑扫描泳道，`scripts/run_phase_sweeps_parallel.sh` 会检查 best.json 是否存在。22 条泳道每 6 条一批、批间等 90 秒，避免 22 个进程同时加载 7B 模型撞上内存墙。`scripts/harvest_phase_results.py` 产出矩阵后，`scripts/aggregate_ceva_bench.py` 逐点核对 summary.json、run_manifest.json、通信与访存指标；缺件记进 aggregate.json，不再非零退出。`scripts/tokens_target_roofline.py` 的互证输入只从带宽泳道生成，缺少 `sim_key` 或负载身份的行不会进入覆盖区间。

### 7.6 genesim 全量

```bash
cd /path/genesim
source /path/flagOS-installed/pytorch/env-pytorch.sh
./run.sh --test
#    预期: 仿真、预测器、DRAMsim3 与 UPMEM checker 全部通过

./run_all.sh
#    预期: 退出码 0，10 个请求全部完成，CEVA 核使用 64/64
```

　　genesim 仓库的 run_all.sh 与全流程流水线共用 genesim 的共享目录，二者不能同时跑；需要并行时给流水线传独立的 `--log-dir`，并把 genesim 的 run_all.sh 安排在另一时间窗。12-06 的单跑结果为 4.89 词元每秒、64/64 核，与合并轮一致。

### 7.7 实测结果汇总

　　实测结果汇总见表 18。

<p align="center">表 18　实测结果汇总</p>  

| 验证项 | 命令 | 结果 |
| ---- | ---- | ---- |
| 快速回归 | `pytest tests/ -q -k "not llama2_7b"` | 2732 通过，9 跳过（12-07） |
| 7B 全量 | `pytest tests/ -q -k "llama2_7b"` | 48 通过（12-06，25 分 38 秒） |
| 多 batch 对拍 | `pytest tests/test_executor_llama2_7b.py::test_b2_prefill_and_decode_match_torch` | 1 通过（约 11 分钟） |
| b4g1 端到端 | `scripts/run_full_pipeline.py --batch 4 --groups 1 --max-requests 4` | 通过（旧语义数字） |
| phase 冻结重放 | `bash tests/data/vendor_phase_gt_v2/replay.sh` | sidecar 逐字节一致 |
| phase 仿真重放 | `bash tests/data/vendor_phase_gt_v2/replay.sh --simulate` | total 258.928 秒 |
| phase 定向 | 五个测试文件 | 279 通过，4 跳过 |
| genesim 受影响面 | 八个测试文件 | 820 通过 |
| genesim 全量 | `./run.sh --test` 与 genesim 的 run_all.sh | 通过，64/64 核 |
| CEVA 扫描 | `scripts/run_phase_bench_chain.sh` 加策略泳道 | 40 条，38 条成功 |
| 多 CEVA PP2 | `scripts/run_ceva_pipeline.sh --num-ceva 2 --strategy pp2` | 11/11 token 一致（v0.0.13） |

## 8. 限制与注意事项

　　按影响排列，表 19 汇总本版尚未关闭的问题与使用边界。

<p align="center">表 19　限制与注意事项</p>  

| 领域 | 条目 | 说明 |
| ---- | ---- | ---- |
| 多 batch | 全档扫参与最优推荐为旧语义 | 重扫前推荐视为未定，报告已就地标注 |
| 多 batch | 连续 batching 与真抢占未做 | 等长、同相、整组进出是硬前提 |
| 多 batch | CEVA 厂商级联路径仅支持 B=1 | 多 batch 只在 genesim 链路生效 |
| phase | prefill 128 档被厂商分析器拒绝 | 输入 128 补齐到 256，prefill 工作量翻倍 |
| phase | 权重位宽存在 4 位与 8 位两个来源 | GS 输出与旧分析器标准冲突，待厂商裁决 |
| phase | 查表锚点属跨架构参考 | 启动延迟 500 纳秒未标定，结论适用性待确认 |
| 评测 | 全部性能数字是模型预测 | 仿真黑盒经设备级校准，不是整机实测 |
| 评测 | pp1 的 B=64 档需 8 位 KV | 当前厂商档只有 FP16 KV，B=32 也超容量 |
| 评测 | 单颗 SMPU 的长输入档未覆盖 | 输入 512 与 2048 需要更长的厂商编译窗口 |
| 工程 | 两仓工作区改动未提交 | 对外交付前需先落库，CEVA 工作区补丁沿用 v0.0.13 |
| 工程 | 评测产物不在仓库 | 证据走仓外归档，克隆仓库拿不到评测数据 |
| 工程 | 同一 `--log-dir` 的流水线会互写 | 并行流水线各传不同的 `--log-dir` |
| 工程 | 共享算子编译缓存 | `.opcompiler_cache` 由流水线与 genesim 的 run_all.sh 共用 |
| FlagTree | 本版零改动 | 版本固定在 `a53187033`，升级需重新核对接口 |

## 9. 术语表

　　本文反复出现的术语与项目内部名词见表 20，按首次出现顺序排列。

<p align="center">表 20　术语表</p>  

| 术语 | 白话解释 | 首次出现章节 |
| ---- | ---- | ---- |
| closed batch | 等长请求整组进出，组内请求一起编译与执行 | 2.3 |
| phase 子算子 | 厂商编译器把一张图拆成的细粒度执行单元 | 2.4 |
| GS 编译器 | 厂商的图编译工具，把 GML 编译成可执行代码并给出逐层时序 | 2.4 |
| L2A 分析器 | 厂商的二级分析器，对每个 phase 做确定性硬件建模并落盘数据 | 2.4 |
| sidecar | 与主产物配套交付的辅助数据文件 | 2.4 |
| 映射空洞 | 可映射范围内配对失败的算子，非空即导出失败 | 2.4 |
| 设备对齐系数 | 把分析器逐层周期换算到设备级仿真的乘子 | 2.4 |
| 查表邮政模型 | 时延等于启动延迟加传输量除以查表带宽的计费方式 | 2.5 |
| 机器形状 | 设备数与每设备簇数的组合，以总核数为身份 | 2.5 |
| 部署常驻位宽 | GS 编译压缩后权重在器件上实际占的位数 | 2.6 |
| 泳道 | 一个扫描点对应的一次独立评测运行 | 2.5 |
| roofline 反推 | 按每词元必需访问的字节量与计算量反推硬件下限 | 2.5 |
| 目标资源交段 | 把等待区间与占用该资源的忙时求交的归因方法 | 2.3 |
| 统计标准 | 一组数字的统计范围与定义，例如 out64 指输出 64 词元 | 2.5 |
| 冻结重放 | 连同校验和一起冻结的同源产物，用于逐字节复现 | 2.4 |
| 运行身份 | 影响计时结果的全部生效配置的摘要 | 4.3 |
| 台账 | 仿真运行时记录装载、落值与覆盖情况的统计表 | 2.4 |
| DPU | 一颗 PIM 核，对应一个 CEVA 设备 | 2.2 |
| Engine | DPU 内部的计算引擎，临时版每 DPU 四个，量产一个 | 2.5 |
| DIMM | 内存条，一条即一个设备，上面有 8 或 16 个 PIM 核 | 2.5 |

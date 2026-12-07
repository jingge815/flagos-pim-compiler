# 实施：查表带宽模型 + 片内 800 GB/s 折算（2026-12-01）

## 概述

本轮按用户指令完成两项硬件参数口径切换，为性能瓶颈分析报告的全部实验提供新基准：

1. **Host↔DPU 链路改查表邮政模型**：弃用旧「32/22.7 GB/s 峰值标量 + 500ns」公式，
   以 111.png 左图（单 DPU 点对点实测）拟合，CPU→DPU 峰值 **0.27 GB/s**、
   DPU→CPU 峰值 **0.12 GB/s**。
2. **片内数据访问带宽按 0.8 TB/s+ 折算**：CEVA 分析器导出产物完全不动，
   vendor 相位的 DMA 分量在运行时按 202.5÷800 线性反比折算。

两项均改变全部性能数据口径，此前所有实验结果作废，需重跑
（`scripts/run_phase_bench_chain.sh` 一键链：清陈旧产物 → 基线 tune → 22 条泳道并行）。

## 模型一：查表邮政链路

```
T = α + s / B(s)
```

| 符号 | 含义 | 取值 |
|---|---|---|
| α | 通信启动延迟 | latency_base_ns = 500ns |
| s | 单次传输字节数 | 任意尺寸 |
| B(s) | 查表带宽 | 12 档锚点 |

查表规则（任意尺寸都有值，评测无缺数据点）：

- 锚点间：log-log 线性插值（几何中点 = 两锚点几何平均）
- s > 32MB：统一用 32MB 饱和锚点
- s < 8B：用 8B 锚点

锚点表（GB/s，conf 中以 Gbit/s 存储 = ×8）：

| 尺寸 | 8B | 32B | 128B | 512B | 2KB | 8KB | 32KB | 128KB | 512KB | 2MB | 8MB | 32MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H→DPU | .000048 | .00019 | .00096 | .0058 | .029 | .072 | .154 | .217 | .256 | .265 | **.27** | .265 |
| D→H | .0001 | .0003 | .0015 | .008 | .045 | .09 | .098 | .105 | .112 | .118 | **.12** | .12 |

H→DPU 表由用户 12 点参考序列按峰值锚定 0.27/0.56 整体缩放；D→H 序列峰值 0.12 与读图一致未缩放。

## 模型二：片内 800 GB/s 折算

vendor 相位黑盒时延（CEVA 分析器导出 + 设备系数 0.56442/3.0738）不动，运行时乘换算因子：

```
相位时延 = CEVA 黑盒时延 × [ (1-w) × (编译点主频/运行主频) + w × (202.5 ÷ 800) ]
```

w = 该相位 DMA 周期占比。主频不变时计算分量不动、搬运分量 ×0.253。
对 pp32 sidecar 13056 档的静态统计：

| 统计 | 乘子 | 效果 |
|---|---|---|
| 中位 | 0.290 | 快 3.45× |
| 均值 | 0.531 | 快 1.88× |
| 纯计算相位（乘子=1） | 15.7% | 不变 |
| 纯 DMA 相位（乘子≈0.253） | 48.8% | 快 ~4× |

依据：分析器编译点锚点 162 B/cycle × 1250 MHz = 202.5 GB/s；用户口径量产片片内访问
0.8 TB/s+ = 640 B/cycle × 1250 MHz。clks 泳道耦合值同步改为 800×f/1250
（clks500→320、clks750→480、clks1000→640 GB/s）。

## 改动文件

| 仓库 | 文件 | 改动 |
|---|---|---|
| genesim | `src/backend/comm_lib.py` | `CommLink` 增 `bandwidth_table` 字段与 `_table_bandwidth_gbps`（log-log 插值+饱和）；`latency/concurrent_latency` 走邮政模型，无表链路保持旧公式；新增 `link_table_errors` 契约校验；`from_dict` 解析表 |
| genesim | `src/config_loader.py` | `_LINK_SEMANTIC_KEYS` 增 `bandwidth_table`（画像↔conf 漂移检查） |
| genesim | `src/scheduler/gene_sim_scheduler.py` | `_normalized_links` 增表指纹（运行身份含查表，防缓存串台） |
| genesim | `conf/ceva_64core_{4e,1e}.yaml` | HOST↔PIM 链路换查表；`scheduler.vendor_phase_scaling.ddr_bandwidth_gbs: 800` |
| genesim | `tests/sim/test_comm_lib.py` | 旧 32GB/s 档钉住测试重写为查表钉住；新增锚点/插值/饱和/非法表 5 组测试 |
| genesim | `tests/sim/test_run_manifest.py` | 运行身份元组形状 +表指纹位 |
| pim-compiler | `contracts/hardware_profile.py` | `LinkSpec` 增 `bandwidth_table` 字段、to_json 往返、build_profile 锚点归一化 |
| pim-compiler | `contracts/profiles/ceva_64core_{4e,1e}.json` | 链路查表、`vendor_phase_scaling: {ddr_bandwidth_gbs: 800}`、parameter_sources 证据链改写 |
| pim-compiler | `tests/test_hardware_profile.py` | 32GB/s 档测试重写为查表断言 |
| pim-compiler | `examples/tune/phase_sweep_*.yaml` ×7 | hostbw×4/commh×2 带缩放查表；clks×3 耦合值改 800×f/1250 |
| pim-compiler | `scripts/run_phase_bench_chain.sh` | 新增：清产物→基线→22 泳道一键链（setsid 防会话死亡） |

净增删（今日带宽相关部分）：genesim 约 +330/-60，pim-compiler 约 +280/-40
（两仓另有此前调度器修复的未提交改动，不在本篇范围）。

## 关键结构

```python
@dataclass
class CommLink:
    bandwidth_gbps: float                            # 查表模式=峰值语义（=表最大锚点）
    latency_base_ns: float                           # 邮政模型 α
    bandwidth_table: Optional[List[Tuple[float, float]]] = None  # [(size_bytes, Gbit/s)]
```

- 表存在 → `T = α + s/B(s)`（B 查表）；表缺省 → 旧峰值公式（commfree 泳道等兼容）
- 表指纹进 `_normalized_links` → 运行身份（schema v3 的 communication.links）
- `vendor_phase_scaling` 是画像字段：经 `genesim_overrides()` 下发
  `scheduler.vendor_phase_scaling`，泳道扫描点用 `with_fields` 整段替换

## 已实施测试

| 套件 | 结果 |
|---|---|
| 数值审计 8 项（锚点/峰值/插值/饱和/半双工/单位/边界） | 全过 |
| 结构链 E~J 复查（泳道字段/画像↔conf 双档全等/tune 合并顺序/身份元组防串台/往返/实际仿真 conf 落表） | 全过 |
| genesim `test_comm_lib`（57）+ `test_config_loader`（145）+ `test_vendor_phase`（103） | 全过 |
| genesim 全套 1793 过；仅余 2 个既有供应商通道审计失败 + predictor 8 个 torch_geometric 缺失（环境） | 零回归 |
| pim-compiler 全套 2628 过 + 修复后复验（40+130+43）；套件固定 `-n 32 --dist loadgroup`，全程约 28 分钟 | 零回归 |
| 8r 探测端到端（仅查表模型） | 58.69s，行为符合理论（TPOT +5.3ms 对应 31×205µs 级间交接） |

复查轮（1 轮全面检查）发现并修复：
1. 13 条泳道 yaml 头注释残留旧口径「写 256/读 181.5」→ 已更新为新口径。
2. `test_vendor_phase_scaling_defaults_to_absent` 钉住旧设计（基线画像不带换算档）→
   按新现实重写（4e/1e 常驻 800 + with_fields 整段替换语义）。
3. **重放包冻结模板 `test-results/vendor_phase_gt_v2/conf/vendor_phase_v4_template.yaml`
   的链路未随基 conf 同步**（还是 256/181.5 无表）→ 已同步新模型（2.16/0.96 +
   12 锚点表 + 800 折算），配置同步链（目标 8）补齐。
   （round21 补齐该同步的两个尾巴：当时模板写成了 YAML 而 replay.sh 按 JSON
   解析、SHA256SUMS 未随内容刷新，`--simulate` 重放自 12-01 起不可用；已转回
   JSON 并刷新校验和，见 implement-phase-op-eval 7.1 round21。）

注：8r 探测跑在 800 折算落地之前，其数值仅验证查表链路；两项合并后的正式数据以
`run_phase_bench_chain.sh` 重跑为准。

## 当前不足

1. 800 折算是一阶线性估算：不重建计算/搬运重叠结构（分析器在 202.5 假设下分解）；
   换算后总时延低于设备计数器实测值为口径切换的有意结果。日后可让厂商按
   640 B/cycle 重导 sidecar 升级为方案 A（重锚定）。
2. H→DPU 查表的 GB/s→Gbit/s 换算引入第 3 位有效数字舍入（<0.5%），报告口径以
   GB/s 原值表述。
3. （round21 问题1 订正并已修复）此前登记「2 个既有审计测试失败（vendor_phase
   属性在无 sidecar 配置下未初始化）」与本轮两个真实失败的对应关系已查明：其一
   实为 12-02 把 conf 的 prefill 系数切到 in256 档后，`test_real_4e_conf_factors_
   project_to_active_tiers` 夹具仍硬编码 1024/1024 编译形状与旧 analyzer 总量，
   装载层形状绑定守卫如实拒绝——round21 已把夹具的形状/总量/M1 三项身份全部改为
   从 conf 记录派生（档位切换后夹具自动跟随）；其二在 test_tune_placement_audit
   的两处 __new__ 绕过式夹具（vendor phase 属性缺初始化，登记的签名对这一半是
   准确的）——round21 补齐属性。genesim 全套 1751 例当前全绿。
4. 重跑链发射前的 8r 复验探测建议先行（~20 分钟），确认两项口径合并后行为正常。

## 内存泄漏修复（2026-12-01 追加）

用户报告两次整机崩溃（均发生在 22 泳道并行长跑发射后 ~2 分钟，如 12-01
03:23:42 发射→03:25 崩溃、13:53 重启）。查明三个叠加原因并修复：

| # | 根因 | 量级 | 修复 |
|---|---|---|---|
| 1 | 发射惊群：22 进程 2 分钟内同时 `from_pretrained(7B fp16)`（编译缓存按泳道输出目录隔离，不共享） | 峰值 ~350-380GB 撞 503GB 墙 | `run_phase_sweeps_parallel.sh` 分批发射：每 6 条一批、批间隔 90s |
| 2 | 权重常驻全程：`_MODEL_CACHE` 编译后不释放，11h 钉死 22×14GB | 稳态 ~308GB 白占 | `tune/steps.py _real_compile` 编译产物落盘后清缓存 + `gc.collect()`（多候选搜索按需重载） |
| 3 | `completed_ops` 扁平集合单调增长（调度器修复新增）：64r×256 步×6850 算子 ≈ 112M 项 | ~17GB/仿真进程 × 22 = 370GB | 改为两个有界结构：`started_ops_by_step`（按步登记、步骤推进回收）+ `task_index`（入队登记/弹栈注销，组派发对成员旧堆条目惰性标记 `started`） |

实测（8r 探测 + 进程树 RSS 采样）：编译期峰值 19.5GB → 编译完释放降至
6.9GB 稳态；22 泳道错峰发射峰值 ≈117GB、全程稳态 ≈154GB。

回归测试：`test_real_compile_releases_model_cache`（缓存清空断言）；
genesim sim 套件 1745 过、pim 侧 GT 重放 + 调优 262 过（含冻结数字逐位
一致，证明调度器重构行为等价）。采样工具 `scripts/mem_probe_sample.sh`。

## 评测口径与时长调整（2026-12-01 追加）

1. **800 折算端到端生效验证（阳性对照）**：1r out8 迷你负载，配对画像
   开/关 vendor_phase_scaling——202.5 锚 1.6359s vs 800 折算 1.4910s
   （-8.8%）✓。慢速查表链路下负载通信主导，相位提速多被通信串行掩盖
   （8r 探测全程仅 -0.19%）——这正是新瓶颈矩阵要呈现的核心结论：通信
   已成为头号瓶颈。诊断教训：tune_pipeline 不消费 sweep.fields（那是
   tune_sweep 的机制），对照实验必须走画像/静态通道。
2. **out64 口径（用户选定方案 B）**：全部 phase 域配置（基线+22 泳道+
   策略对照 single/pp8/pp16/tp2）切到 out64 轨迹（输出 256→64 token，
   事件量 ÷3.7），单泳道 ~3h，全链基线+泳道+报告 ≈7h。绝对 TPOT 有
   百分之几的流水填充效应，报告注明 out64 口径；六类相对灵敏度矩阵
   不受影响。新轨迹：phase_bench_64r_in128_pad256_out64.json 与
   phase_bench_1r_in128_pad256_out64.json（与 out256 逐字段同构，仅
   output_length）。

## 全链重跑与报告交付（2026-12-02 追加）

重跑链于 12-01 18:39 发射（中间经历一次身份竞态返工），全部数据
同日落地；12-02 完成五轮审核与报告交付。

| 环节 | 结果 |
|---|---|
| 基线 + 22 泳道 | 全部成功，`aggregate --check-delivery` 通过 |
| 策略泳道 | single 3.02s / pp16 86.69s / pp8 70.22s / pp4 74.62s；pp2 容量拒绝（10.22GB>8GB）；U 形最优在 pp8 |
| out256 复核点 | 462.34s，TPOT 1760.8ms——out64 填充效应实测 -3.7% |
| tp2c | 首轮（12-01）因调度器组派发缺陷崩溃（幂等防护后仍暴露展开图路径缺陷，列遗留项）；round21 修复根因（组派发就绪核验精确化+同资源队列排空）后重跑出数：总时延 689.82 s、较基线劣化 5.4 倍（+436.8%）、TPOT 6098.0 ms、通信服务 1234.4 s 主导、利用率 5.9%——「通信主导」结构与生产禁用 tp 的厂商口径互证 |
| 报告 | docs/techdoc-ceva-perf-bottleneck-20261202.md + docx，五轮审核（数据/厂商/逻辑/规范/终审） |

事故与修复：
1. **泳道身份竞态**（12-01）：基线启动（18:39）后 18:42 同步 genesim conf
   文本 → conf sha 进 sim_key → 22 泳道全拒。教训：**长跑期间冻结一切
   conf/源码**；基线 30 分钟重跑解决（两轮 total_time_s 逐位一致，
   证明 parameter_sources 纯文本不影响计算）。
2. **脚本执行位丢失**：run_phase_bench_chain/sweeps_parallel/bench.sh
   无 x 位导致 exec 失败；chmod +x 三脚本 + mem_probe。
3. **waiter pgrep 自匹配**：`pgrep -f "pattern"` 会匹配 waiter 自身
   命令行导致永不退出——改用 `pgrep -f pattern | grep -v $$` 或监控 PID。

本轮新增改动（主仓）：harvest_phase_results.py +策略维度表与 pp4/pp2、
run_phase_bench.sh +strategypp4/2 阶段键、泳道配置 pp4/pp2/out256 三份、
.gitignore +baseline-out256 白名单、profile prefill evidence 修正
（in256 档 3.0738 推导）。genesim：conf prefill 档同步 in256 身份、
调度器 execute_single 幂等防护（+11 行）。

# 多 batch 压测报告（GeneSim 载体）

> 日期：2026-11-29
> 对象：多 batch 与 MoE exact dispatch 提交后的仿真链（编译器 `49d07a5`、GeneSim `665cb40`）
> 驱动：`scripts/stress_genesim_multi_batch.py`；原始数据：`genesim/runs_stress_mb/`（REPORT.md + results.jsonl + 每档 conf/日志）
> 数据纪律：只总结可信维度——守恒判据、契约行为、规模线性度、资源行为、相对比较；仿真绝对延迟/吞吐不进结论（成本模型未经真硬件校准，cycle 表含 placeholder 项）

## 一、压测链路与备料

运行链：trace → GeneSim 调度器（准入/微批合并/exact 计费）→ event 时序模型 → summary。备料链全部走主链工具，产物同源自洽：

1. `export_pp_placement.py --measure-kernel-tiles` 导出三档 v4 sidecar（3778 算子全带 `pimir_sha256`，算子编译缓存命中，无需 CUDA）：
   - **A** `stress_b8s16`：B=8 / 请求槽 16 / 并行窗 8（residency=8，exec_limit=8）
   - **B** `stress_b1s64`：B=1 / 槽 64 / 激活池 64（宽并发，无合并能力）
   - **C** `stress_b8s64`：B=8 / 槽 64 / 激活池 64（重载组合档）
2. 每份 sidecar 配对一次 `refine_ir_with_flagtree --ir-level oplevel --fusion-from`（CPU 可跑，~3.5 分钟/次）。`absorbed_ops` 由 refine 回写进 sidecar——只 refine 一份会让其余 sidecar 撞融合闭合校验，本次已逐份配套。
3. trace 用 `trace_generator` 固定 seed：std（in~8/out~4，主链同款）、ragged（in~8/out~24，总长上界贴满 max_seq=64）、decmix（30% decode-only）、fixed 超长（48+32=80>64，负例用）。

备料阶段被前置 verify 拦下并修复的三类错配（本身就是契约读侧在工作）：快速导出缺 `pimir_sha256`（需 `--measure-kernel-tiles`）；旧精化 IR 与新 sidecar 融合清单不自洽（需同版配套 refine）；未配套 sidecar 缺 `absorbed_ops`。

## 二、档位与结果

| 组 | 内容 | 结果 |
|---|---|---|
| p0 | N=10 基线（sidecar A） | PASS 36.3s / RSS 460MB |
| p1 | N=40/160/640 规模扫描（sidecar B，inflight=64） | 全 PASS：150.6 / 652.5 / 2705.3s；RSS 861 / 1244 / 1290MB |
| p2 | m∈{1,2,4,8} 扫描 + ragged + decmix（sidecar A，N=160） | 全 PASS：m 四档 626-630s 持平、merged=1229 逐档相同；ragged 3546.6s、merged=983；decmix 646.7s、merged=996 |
| p2 负例 | C3（inflight 32>驻留 8）、C4（单请求 80>64）、C5（m=16>exec_limit 8） | 3/3 按预期拒绝，~9s/次，不消耗仿真 |
| p2 定标 | ragged N=80 中点 | PASS 1707.5s、merged=712 |
| p3 | N=640+ragged+m=8+inflight=64 组合长跑 | 未完成（90 分钟预算内未跑完，按两轴各自线性外推 ≈4.1h，记为边界） |

## 三、可信结论

1. **计费守恒在负载下全程成立**。M2 成本刀（包络 = Σ行 − (m−1)×固定项 + 影子行，flops 与 data_bytes 双刀，容差 1e-9）是调度器内联强断言：所有 PASS 档的每一个合并事件（累计 26+1229×4+983+996+712 ≈ 7600+ 次）都逐个通过，退出码 0 即证明。ragged 档（行长 [2,64] 混流、983 次合并）说明影子行/尾组路径下等式同样成立。
2. **并发契约不误报不漏报**。三读数（configured/effective/max_observed）全部自洽；峰值 inflight 精确贴 C3 边界（N=160/640 档 max_observed=64=驻留宽，N=40 档=40=请求数）；三条负例在压力配置下仍被加载期拒绝且报错信息可指导修正。
3. **m 的语义边界与实现一致**。B=1 sidecar（p1 全档）merged=0、张量合并关——容量字段再宽也不合并；B=8 sidecar 上 merged 事件来自 v4 物理组（补到 B 行、影子行计费），与 m 无关（m 扫描四档 merged 恒 1229、墙钟持平 ±1%），m 只切换 `cross_request_tensor_batching` 语义。decmix 档 merged=996<1229：decode-only 请求相位不同降低凑组率，方向符合预期。
4. **仿真器规模行为健康**。请求维度线性：std 4.33×/4×（40→160）、4.15×/4×（160→640）；ragged 2.08×/2×（80→160）。ragged 每 token 常数比 std 高 ~2.2×，与 KV 块事件随历史增长一致（模型行为，非病态）。RSS 亚线性收敛（N=160→640 仅 +4%），同参数四档重复运行 RSS 稳定（488-491MB），无泄漏迹象；inflight=64 比 8 的驻留状态高 ~2.5×，属正常并发扩展。

## 四、MoE exact dispatch 档（p4，Qwen3-30B 真权重）

权重在 `/data2/pengcheng-models/Qwen3-30B-A3B`（48 层 / 128 专家 / top-8 / KV 头 4，tp4_pp2 整除全过）。全新产物链：骨架 48,725 算子 → v4 sidecar（42,531 算子全带 `pimir_sha256`，B=8/槽 16/并行窗 8）→ 配套 oplevel 精化 IR。

- **p4_probe_n10 PASS**：N=10 / m=8 / inflight=8 下 exact dispatch 全程跑完——三读数自洽、completed==10、`moe.execution==exact_dispatch`、Σk_e 恒等式等 exact 计费守恒由调度器内联断言逐事件保证（完整 summary 即证明）。此档为超时杀壳后孤儿进程完成，墙钟未采（判据与计时无关）。
- **语义发现**：MoE exact 上 `merged_op_events==0` 是设计行为——exact 走「物理组整批服务」分支，不进张量合并计数（该计数只反映 M2 张量合并路径）；压测判据已按此分支。
- **规模边界**：42.5k 算子使仿真每 token 墙钟在十几到几十秒级（与 2026-11-12 历史 48L 全链仿真的量级一致，非本次退化；当时负载 2.0/112 核排除竞争解释）。N=40、ragged（out~24）、轻量 ragged（out~12）分别超出 1h/3h/2.5h 预算——MoE 负载档在本机的现实边界是 N≤10×短输出；更大规模需要专门的长时间窗口，或先做仿真器 exact 路径的性能优化（ragged 每 token 成本 ≥ std 的 2.2×，机制未定位，候选：exact 组逐事件枚举随行长多样性变化）。

## 五、边界与缺口

- **p3 组合长跑未完成**：外推 ≈4.1h 超出本次预算；两轴各自已证线性，组合档风险低，如需可单独补跑（`--only p3_heavy_m8 --timeout-override 16000`）。
- **MoE 负载规模档**（见第四节）：probe 级已验证守恒与语义，规模/ragged 档为时间边界。
- **绝对数字不采信**：cycle 表含 placeholder 项（GELU/SILU/RSQRT）、GPU 为 roofline、链路为配置常数。本报告所有结论不依赖绝对延迟。
- 真硬件（L2）验证仍是既有边界，与本次无关。
- 机器当时与他人共享（原环境 CEVA 12:37 起、ywci 仿真 14:23 起）；llama 全套完成于 11:30 前，**未被污染**；qwen3 各档墙钟因此一并不采。

## 六、产物与复现

- 驱动：`scripts/stress_genesim_multi_batch.py`（新增 ~430 行，含档位表/trace 缓存/判据断言/报告汇总；`--list/--only/--timeout-override/--report`）。压测中修的两个自身缺陷：超时改为独立进程组+整组杀（否则 run.sh→uv→python 链留孤儿继续跑）；合并计数判据按 dense/MoE 分支（exact 不进张量合并计数）。
- 副产物（均未跟踪）：`genesim/models/stress_*/`（sidecar+精化 IR）、`genesim/runs_stress_mb/`（每档 conf、pim_traces、results、REPORT.md）。
- 复现：source 环境 后 `python scripts/stress_genesim_multi_batch.py --jobs p0,p1,p2`；llama 全量约 4.5h（p3 需加大超时）；p4（MoE）每档按第四节边界给足预算。

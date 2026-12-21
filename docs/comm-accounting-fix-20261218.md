# CEVA 通信计费修复说明（2026-12-18）

## 问题与结论

　　20261216 版报告中“关闭通信后快 103.4 倍”的结论建立在三处失真账本之上，不能作为硬件性能结论。第一，完整副本跨 DPU 时导出器只保留参与者并集，丢失方向；模拟器又给每个参与者补一份上传，层间 hidden 已有原 IR 搬运边，因而被重复计费。第二，RoPE 的 cos 与 sin 表每次 forward 被当成跨 DPU 集合数据传输，整张 prefill 表反复计费。第三，设备内 SMPU 之间的传输按一条不存在的直连链路计算，与甲方给出的“SMPU 之间没有通信链路，同一根 DIMM 上也要经主机中转”矛盾。

## 修复内容

- `contracts/profiles/ceva_{64core_4e,64core_1e,128core_4e,32core_4e}.json` 与 `../genesim/conf/ceva_*.yaml`：拓扑开关改 `host_relay`，来源改 `customer`，`PIM_Inter_Cluster` 直连链路保留并注明停用；查表带宽 12 档数值不变；链路数据源统一写明为厂商提供的单 SMPU 点对点实测曲线、源自 UPMEM 论文的 Host 与 SMPU 带宽测量图，属跨架构参考。
- `../genesim/src/scheduler/gene_sim_scheduler.py`：`link_resource_keys()` 返回逻辑键、资源键与端口腿三项；经主机中转的设备内传输与单端主机路由占用本设备 `PIM_EXTERNAL` 端口资源；台账新增 `ports`（`upload_bytes`、`download_bytes`、`busy_time_s`、`utilization`）与 `skipped_downloads`；补边函数按分片聚合与副本搬运两类重写，删除被取代的 IR 入边；形状门在合批后按行数核对。
- `../genesim/src/predictor/dataset.py`：镜像函数同设备分支返回端口键，与调度器逐项一致。
- `genesim_bridge/placement_export.py`：RoPE 源节点的集合边不再导出；集合边新增 `src_op_id`、`src_bytes`、`dst_bytes`；版本升到 8。`genesim_bridge/refine_profile.py` 与 `../genesim/src/run_manifest.py` 同步版本 8，`../genesim/src/config_loader.py` 校验三项新字段。
- `scripts/export_pp_placement.py`：方案自带核映射时不再要求策略用满全部核，与导出函数共用一条规则。
- `scripts/run_phase_bench.sh` 与 `scripts/harvest_phase_results.py`：任务表新增 `smallgraph`、`commfree`、`smpuvclosedbatch`，删除 `commrelay` 与 `relaydirect`；合批派生表写盘改原子替换并为敏感性变体建立基础泳道前置依赖；汇总脚本补解码聚合吞吐、容量占用两列与基线闭合检查，闭合检查把 `total_bytes`、`links`、`ports` 作为必需字段并检查端口忙碌时间不超过总时延。

## 手推算式与判据

### 小图对账

　　同设备两颗 SMPU 交接 8 KB 张量时，一次主机中转拆成 SMPU 到 Host 与 Host 到 SMPU 两段，各按对应方向查表带宽计价，另加 100 纳秒中转开销。8 KB 档 SMPU 到 Host 一段 91.52 微秒，Host 到 SMPU 一段 113.69 微秒，合计 205.31 微秒。端口条目上传与下载各增加 8192 字节，忙碌时间增加 205.3 微秒。`scripts/check_comm_small_graph.py` 用独立按档案 12 档锚点重算的期望值核对台账，三种配置共 66 项全部通过；其中 RoPE 门禁按导出侧登记的被跳过边身份核对，并检查主机来源 scatter 均为常量边。

### 7B 单请求台账

　　轨迹为 `../genesim/traces/phase_bench_1r_in128_pad256_out64.json`（1 条请求，输入 128 token，补齐后 prefill 查询 256 行，输出 64 token），IR 取自 `../genesim/models/llama2_7b.ir`，代码基线为 `flagos-pim-compiler` main@c48ac62 加当前未提交改动。一次请求共 64 次前向，每次前向产生 256 行 prefill 与 63 行 decode，合计 319 个行次；隐藏态宽 4096、16 位元素，每行 4096×2 = 8192 字节；模型输入的 token id 系数为每行 4 字节。pp32 把 32 层逐层分给 32 颗 SMPU（4 台 PIM 设备 × 8 颗），共 31 次层间交接，其中设备内交接 28 次、跨设备交接 3 次。

　　逐张量类别手推如下：

| 类别 | 算式 | 字节 |
|---|---|---:|
| 31 次层间交接 | 31 × 319 × 8192 = 31 × 2,613,248 | 81,010,688 |
| 模型输入隐藏态（HOST→CPU） | 319 × 8192 | 2,613,248 |
| 输出隐藏态（CPU→HOST） | 319 × 8192 | 2,613,248 |
| 末层输出到 CPU 编排算子（PIM 设备 3→CPU） | 319 × 8192 | 2,613,248 |
| token id 输入（CPU→PIM 设备 0） | 319 × 4 | 1,276 |
| 合计 | 81,010,688 + 3 × 2,613,248 + 1,276 | 88,851,708 |

　　每次交接在源设备端口记一次上传、在目的设备端口记一次下载，源与目的为同一设备时两条腿都记在本设备端口。设备 0 承担 DPU 0 到 7 的 8 次上传（7 次设备内交接加 1 次跨设备交接）与 DPU 1 到 7 的 7 次下载，另加 token id 下载；设备 3 承担 DPU 24 到 30 的 7 次上传、末层输出上传与 DPU 24 到 31 的 8 次下载；设备 1 与设备 2 各承担 8 次上传与 8 次下载：

| 端口 | 上传算式（字节） | 下载算式（字节） | 端口合计（字节） |
|---|---:|---:|---:|
| 设备 0 | 8 × 2,613,248 = 20,905,984 | 7 × 2,613,248 + 1,276 = 18,294,012 | 39,199,996 |
| 设备 1 | 8 × 2,613,248 = 20,905,984 | 8 × 2,613,248 = 20,905,984 | 41,811,968 |
| 设备 2 | 8 × 2,613,248 = 20,905,984 | 8 × 2,613,248 = 20,905,984 | 41,811,968 |
| 设备 3 | 7 × 2,613,248 + 2,613,248 = 20,905,984 | 8 × 2,613,248 = 20,905,984 | 41,811,968 |

　　因此设备 0 端口承担 39,199,996 字节，设备 1 到 3 各承担 41,811,968 字节。RoPE 表边全部不再导出，相对修复前少 62 条边、每条 81,664 字节，共少 5,063,168 字节；归档的单请求旧台账 93,914,876 字节减去 RoPE 的 5,063,168 字节正好等于本表合计 88,851,708 字节。台账中不再出现承载字节的 `PIM_INTER` 条目。

　　单请求 TPOT 手推为一步解码计算时间加 31 次级间交接再加出口。一步解码计算按单颗 SMPU 单请求 128/128 泳道 `single-smpu-out128` 的选中 TPOT 8.3176715 毫秒计（其内部已含输出出口与单颗通信）；31 次级间交接每次按 12 档查表锚点独立重算 8 KB 两段主机中转时延：SMPU→Host 91.5222 微秒加 Host→SMPU 113.6883 微秒加 0.1 微秒中转开销，单次 205.3105 微秒。手推 TPOT = 8.3176715 + 31 × 0.2053105 = 14.6822963 毫秒；pp32 单请求泳道 `single` 选中 TPOT 为 14.6822963 毫秒，偏差约 1.0×10^-9%，满足不超过 15% 的判据。

### 基线闭合

　　`commfree` 与 `baseline` 两条泳道的台账须满足四项不等式：两条泳道通信总字节相等；每条链接忙碌时间不超过总时延；基线总时延与通信免费总时延的差值大于等于零且不超过全部链路忙碌时间之和；差值与最忙端口忙碌时间的偏差不超过 15%，超出时在本文解释重叠方式。通信免费泳道总时延与 12-16 版的 1.26 秒相差不超过 5%，用于确认计算部分未被改坏。

　　基线泳道用同一 64 条请求轨迹（`../genesim/traces/phase_bench_64r_in128_pad256_out64.json`，每条请求仍为 64 次前向、319 个行次），逐张量类别手推为 64 倍单请求值：

| 类别 | 算式（字节） | 字节 |
|---|---|---:|
| 31 次层间交接 | 31 × 64 × 319 × 8192 = 31 × 20,416 × 8192 | 5,184,684,032 |
| 模型输入与输出隐藏态、末层输出到 CPU 编排算子 | 3 × 64 × 2,613,248 | 501,743,616 |
| token id 输入 | 64 × 1,276 | 81,664 |
| 合计 | 5,184,684,032 + 501,743,616 + 81,664 | 5,686,509,312 |

　　端口字节同样按 64 条请求放大：四台设备的上传各为 64 × 20,905,984 = 1,337,982,976 字节；设备 0 的下载为 64 × 18,294,012 = 1,170,816,768 字节，设备 1 到 3 的下载各为 64 × 20,905,984 = 1,337,982,976 字节。归档基线台账 `/data2/jgfeng_data2/comm-mb-gpu-20261218/ceva-phase-bench-preD1-20261219/baseline/` 的总字节与各端口字节与上述算式逐项相等。

　　重跑后的实测值是：基线总时延 60.868 秒，通信免费总时延 1.257 秒，差值 59.611 秒；两条泳道通信总字节同为 5,686,509,312 字节；每条链接忙碌时间都不超过各自总时延；全部链路忙碌时间之和为 78.541 秒，满足差值不超过该上界；最忙单个端口忙碌时间为 22.246 秒，差值与它的偏差为 168.0%，超过 15% 阈值。该偏差说明本次基线时延由多端口、多阶段的串行等待共同构成，没有某一颗端口的忙时单独装满整条临界路径；全部链路忙碌时间之和 78.541 秒大于总时延 60.868 秒，体现不同链路和端口在流水级之间的并发重叠，而 59.611 秒的关闭通信收益同时包含跨端口排队与依赖等待，不能用最忙单个端口的 22.246 秒代替。通信免费总时延 1.257 秒与 12-16 版 1.26 秒基本一致，确认计算部分未被改坏。最终工作区 2026-12-19 在评审收敛后重跑基线与通信免费，复核得到基线 60.868489 秒、通信免费 1.257299 秒，总字节与端口数据逐位复现上述值，四项闭合检查全部通过。

### 张量并行对账

　　tp2c 泳道按图编译器计划计费：分片聚合后每台目的 DPU 收一份完整副本，被取代的 IR 按头入边删除。手推算式按每个端口的上传字节等于本源分片、下载字节等于一份完整副本登记；与把 IR 按头入边当作实现、不补集合边的另一种算法并列记录，供设计文档待确认事项 1 对照。选中配置 `num_pim_devices=8`，台账 `ports` 键 `PIM_EXTERNAL:0:0` 到 `PIM_EXTERNAL:0:7` 共 8 台设备的端口。手推行次与分项如下：

| 项目 | 算式 | 数值 |
|---|---|---:|
| 请求与行次 | 64 条请求，每条 256 行预填充 + 63 步解码；总行次 = 64 × (256 + 63) | 20,416 行 |
| 单行隐藏态字节 | hidden 4096 × 2 字节 | 8,192 字节/行 |
| 总行字节 | 20,416 × 8,192 | 167,247,872 字节 |
| token id | 20,416 × 4 | 81,664 字节 |
| 隐藏态搬运单元 | 台账总字节 104,530,001,664 减 token id 后除以 167,247,872 | 625 单元 |
| 总字节闭合 | 625 × 167,247,872 + 81,664 | 104,530,001,664 字节 |

　　静态依赖求值按展开图上的依赖边、同张量共享去重后合并和预热权重预装占驻留不计时口径求和，与台账 `total_bytes` 差值为 0；各节点保留生产算子与消费算子之间的单次依赖，集合边分片上传与副本下载不重复。分项上，8 台设备端口上传合计 61,379,969,024 字节（其中 7 个端口各 7,693,402,112 字节 = 46 行，末端口 7,526,154,240 字节 = 45 行），下载合计 66,564,734,720 字节（首端口 8,027,979,520 字节 = 48 行加 81,664 字节 token id，其余 7 个端口各 8,362,393,600 字节 = 50 行）。放置产物集合边的静态类别为：分片聚合 `all_gather Shard→Replicate` 97 条，按 seq_len 与隐藏行字节折算每行单元系数合计 295.8125；副本搬运 `all_gather Replicate→Replicate` 34 条，每行单元系数合计 124.1259765625；主机来源 `scatter Replicate→Replicate` 35 条（`src_dpu_ids` 为空，由 IR 入口计费，不补依赖）。集合边系数与展开图 IR 依赖边共同构成台账的 625 行单元；被取代的 IR 按头入边在补边时删除，避免同一份数据在源端与目的端重复计费。实测 tp2c 台账总字节 104,530,001,664，16 条链路与 8 个 PIM_EXTERNAL 端口入账，与 `python scripts/harvest_phase_results.py --audit` 的 `tp2c` 分项逐项相等；Q1 的对账数已由主流程重跑后并列填入。

## 重跑记录

　　旧结果目录已整体移到 `test-results/ceva-phase-bench-20261216`；新泳道输出在 `test-results/ceva-phase-bench/`。小图门禁已通过，三配置对账全部相等；评审 round01 与 round02 修复后重跑为 60 项全部通过，round03 增加 RoPE 边身份与主机来源 scatter 结构检查后为 66 项全部通过。2026-12-19 最终重跑已完成基线、通信免费、全部报告证据多 DPU 泳道、25 条硬件扫描与八条单颗厂商链泳道。按 `run_phase_bench.sh` 的 `STAGE_TASKS` 展开并去重，必需任务集合为 `all` 69 条、`pp2closedbatch` 9 条与 `strategypp1` 1 条，共 79 条：当前 75 条成功（`all` 全部 69 条加 `pp2closedbatch` 6 条），3 条为容量拒绝（`strategy-pp1` 9,132,187,712 B、`smpu-fitted-b1-out256` 8,066,834,496 B、`smpu-closedbatch-8-out256` 8,188,862,528 B，均超过单颗 8 GB），1 条缺失为中断归档的 `pp2-fitted-64-out256`；另有集合外手工跑出的成功条目 `closedbatch-4-out256` 是聚合 JSON 的第 76 个成功条目，不计入必需清单。`python scripts/harvest_phase_results.py --audit` 输出各集合哈希与状态计数、关键比值分子分母来源以及 tp2c 手推分项；闭合检查四项全部通过。两份 20261218 报告与技能已按本轮读数更新，GPU 与 CEVA 差异分析报告保存在 `docs/gpu-vs-ceva-llama2-7b-perf-diff-20261218.md`。厂商链真多 batch 的标准帧轴八条泳道最终读数见 `docs/vendor-closed-batch-20261218.md`。

## 回归证据

- 本仓定向回归（2026-12-20 最终工作区）：`python -m pytest tests/test_placement_export.py tests/test_export_pp_placement_budget.py tests/test_hardware_profile.py tests/test_ceva_export.py tests/test_phase_mapping.py tests/test_vendor_phase_costs.py tests/test_comm_small_graph.py tests/test_derive_closed_batch_vendor_table.py tests/test_harvest_phase_results.py tests/test_run_phase_bench.py -q -n 0 --noconftest -p no:cacheprovider` 输出 493 通过、1 条按配置取消选择、0 失败（164.90 秒）；另 `tests/test_run_full_pipeline_phase.py` 49 通过。历史 full 回归记录 3009 通过、11 跳过为 round03 前工作区结果，不再代表当前工作区。
- 模拟器仓定向回归（同一工作区）：`cd ../genesim && python -m pytest tests/sim/test_collective_edges.py tests/sim/test_port_ledger.py tests/sim/test_compiler_placement.py tests/sim/test_closed_batch.py tests/sim/test_run_manifest.py tests/sim/test_config_loader.py tests/sim/test_vendor_phase.py -q -n 0 -p no:cacheprovider` 输出 801 通过、0 失败（87.15 秒）。
- 小图门禁：`python scripts/check_comm_small_graph.py` 输出三种配置共 66 项对账全部通过（退出码 0）。

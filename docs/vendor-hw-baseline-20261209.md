# CEVA 硬件评测基准修正落地：750 MHz 与 W4A8 全链路重跑

> 日期：2026-12-09  
> 关联文档：`request-vendor-hw-baseline-20261208.md`、`design-vendor-hw-baseline-20261208.md`、`implement-vendor-hw-baseline-20261208.md`  
> 涉及仓库：flagos-pim-compiler、genesim、厂商工作区 `/data/fjg/ceva`、两个报告技能（`ceva-perf-ana`、`ceva-single-dpu-perf`）

## 一、这次做了什么

　　厂商在 2026-12-08 更正了 CEVA NeuPro-M 的硬件条件：主频是 750 MHz 而不是 1250 MHz，每颗 SMPU 有 32K INT8 乘加器和 8K FP16 乘加器，片内数据访问带宽是 0.8 TB/s，评测量化用 W4A8 加 KV INT8。条件变了，原来的相位代价表、设备对齐系数、泳道结果和两份报告都要按新条件重做。本文记录这次重跑的做法、结果和遗留问题。

| 项目 | 旧条件 | 新条件 |
|---|---|---|
| 主频 | 1250 MHz | 750 MHz |
| INT8 峰值 | 81.92 TOPS | 49.152 TOPS |
| FP16 峰值 | 被误写成 81.9 TFLOPS | 12.288 TFLOPS |
| 片内数据访问带宽 | 2 TB/s（1 GHz 设计目标） | 0.8 TB/s |
| 编译点 DDR 供给 | 202.5 GB/s | 121.5 GB/s（162 B/cycle × 750 MHz） |
| 激活与 KV | FP16 | INT8，KV scale 按张量（已核实） |

## 二、总体流程

```text
厂商目标配置副本（750 MHz，不改原版包）
        │
        ▼
① 按 750 MHz 重新编译 65 张图 ──► M1 分析器产物（频率 750，周期数与 1250 时相同）
        │
        ▼
② 用新 M1 导出 10 份相位代价表（频率 750，dtype int8）
        │
        ▼
③ 设备级仿真两次（都按 750 MHz）
   ├─ in256 包：prefill 256 行 + decode 256 槽
   └─ 混合包：decode 1024 槽 + prefill 256 行 + lm_head
        │
        ▼
④ 推导两档设备对齐系数（设备周期 ÷ 32 × 分析器周期），回填 44 份泳道配置
        │
        ▼
⑤ 并行跑 42 条泳道（JOBS=18）
        │
        ▼
⑥ 汇总矩阵、聚合、roofline ──► 两份报告（旧报告保留）
```

　　第 ③ 步要跑两次是因为两档系数的标定形状不同：prefill 档是查询 256 行、KV 256 槽，decode 档是查询 1 行、KV 1024 槽。`ours_in256` 包里的 decode 图只有 256 槽，不能用来推 decode 系数，所以另建了一个混合包 `ours_kv1024dec_in256pre_20261208`（decode 图取 `ours_20261126`，prompt 与 lm_head 取 `ours_in256_20261129`，用硬链接拼成）。

## 三、厂商工作区的改动

　　原版厂商包 `/home/jgfeng/ceva` 没有动，所有改动都在工作副本 `/data/fjg/ceva`。

| 位置 | 改动 | 目的 |
|---|---|---|
| `env/targets_750/` | `vbu_targets` 的副本，只把 `cnnha_upd_b.cfg` 里的 `frequencyOfNPM` 改成 750 | 让工具链按 750 MHz 编译与仿真 |
| `env_750.sh` | 新入口，把 `TARGETS_PATH` 指向上面的副本再 source `env.sh` | 单独 `source env.sh` 仍是原始的 1250 |
| `env.sh` | `TARGETS_PATH`、`VPU_ELF` 可用环境变量覆盖 | 两次仿真并行时各用一份 ELF 副本 |
| `run_all.sh` | 磁盘检查按运行目录所在文件系统算 | 运行目录放到 `/data2` |
| `bundles/ours_kv1024dec_in256pre_20261208/` | 混合包 | 两档系数同源的设备运行 |
| `runs/t7_750/` | 各阶段的编排脚本、状态文件与笔记 | 断点续跑与证据 |
| `runs/t7_750_dev`、`runs/t7_750_dev_kv1024` | 两次 750 MHz 设备运行的目录（软链到 `/data2`） | 设备计数证据 |
| `env/license/` | 用厂商 `lmgrd` 拉起的许可证服务日志 | 机器重启后服务不会自己恢复 |

## 四、图编译器与模拟器的改动

### 4.1 flagos-pim-compiler

| 文件 | 改动 | 关键函数 |
|---|---|---|
| `contracts/hardware_profile.py` | 机器形状白名单加 4 设备 × 8 簇；新增 `kv_bits` 属性 | `CEVA_MACHINE_SHAPES`、`HardwareProfile.kv_bits` |
| `contracts/profiles/ceva_32core_4e.json` | 新增，32 核按 4 台 PIM 设备 × 每设备 8 簇 | — |
| `contracts/profiles/ceva_{64core,128core}_4e.json`、`ceva_64core_1e.json` | `parameter_sources` 的证据改到 750 MHz、121.5 GB/s，设备系数证据指向 750 MHz 运行 | `parameter_sources` |
| `genesim_bridge/vendor_phase_costs.py` | 形状 dtype 改取量化节点 DQ 的输出类型 | `extract_stage_shape` |
| `genesim_bridge/placement_export.py` | 容量门禁的 KV 位宽缺省取档案 | `validate_tensor_pu_capacity` |
| `scripts/export_phase_costs.py` | 默认校验 M1 频率等于 750 | `--expected-frequency-mhz` |
| `scripts/run_phase_bench.sh` | 换 750 的 M1 路径；`EXPORT_ONLY`；`JOBS` 并行发射；`all` 加 pp4、pp1 B=32 与 32 核三档；时钟扫描 750 档换成 1250 档 | `run_task`、`STAGE_TASKS` |
| `scripts/derive_prefill256_factor.py` | 支持 `--stage decode|prefill`，返回完整标定记录 | `device_cycles_of`、`build_record` |
| `scripts/apply_prefill256_factor.py` | 按档替换全部 44 份泳道配置里的记录 | `main` |
| `scripts/tokens_target_roofline.py` | 给了部署位宽就只出一节 | `main` |
| `examples/tune/phase_sweep_clks1250.yaml`、`phase_sweep_clkc1250.yaml` | 由 750 档改名而来；500 与 1000 档的耦合带宽改为 533.3 与 1066.7 GB/s | — |
| `examples/tune/phase_bench_32c_*.yaml` | 画像改用 `ceva_32core_4e.json` | — |
| `scripts/run_phase_sweeps_parallel.sh`、`scripts/run_phase_bench_chain.sh` | 删除，功能并入 `run_phase_bench.sh` 的 `JOBS` 模式 | — |

　　删除两个脚本的原因：先写了 `JOBS` 并行模式，之后才发现仓库里已有两个并列的并行脚本。三份做同一件事的脚本保留一份，把线程数限制与发射间隔并进去，另外两份删掉。

### 4.2 genesim

| 文件 | 改动 | 关键函数 |
|---|---|---|
| `src/config_loader.py` | 机器形状白名单加 4 × 8 | `CEVA_MACHINE_SHAPES` |
| `src/pim/capacity.py` | KV 的请求字节按部署位宽折算，权重与激活不变 | `tensor_pu_capacity_metrics`、`validate_tensor_pu_capacity` |
| `src/scheduler/gene_sim_scheduler.py` | 从 `ceva.kv_bits` 折算比例并传给容量核算 | `_kv_request_scale` |
| `conf/ceva_*.yaml` | 证据文字同步到 750 MHz、121.5 GB/s | `ceva.parameter_sources` |

## 五、关键结构

　　设备对齐系数是一条完整的标定记录，写进每份泳道配置的 `simulation.vendor_device_factors`。装载时逐项核对形状、硬件、M1 摘要与计数文件，任何一项对不上就拒绝。

```yaml
vendor_device_factors:
  decode:
    factor: 0.5…            # 设备周期 ÷（32 × 分析器周期）
    shape: {dtype: int8, kv_slots: 1024, query_tokens: 1}
    device_cycles: …        # 设备仿真十步 decode 的均值
    analyzer_cycles: 1043458.0
    analyzer_replicas: 32
    m1_sha256: …            # 必须等于所用代价表的 M1 摘要
    device_counters: {path: …, sha256: …}   # 750 MHz 设备运行的计数文件
```

　　`kv_bits` 是档案字段 `ceva.kv_bits` 的只读视图。编译期的容量账本和 genesim 运行时的容量门禁都用它把 KV 请求字节折半；内存规划器仍按 FP16 规划 KV，因为它的数据类型枚举只支持 2 与 4 字节。（2026-12-10 起这一条已被 `kv-int8-runtime-20261210` 取代：KV INT8 落到了编译产物与运行时，内存规划器按档案位宽以 1 字节规划 KV，编译期容量账本不再折算；genesim 运行时的门禁仍按 `ceva.kv_bits` 折算。）

　　`JOBS` 模式把 42 条任务按清单并行发射：基线先跑，扫描点等基线的 `best.json` 出来再发；每发一条睡 15 秒；可用内存不足 30 GB 时暂停发射；基线失败时扫描点记为跳过并以非零退出。

## 六、实测结果

### 6.1 750 MHz 目标配置编译出的是同一批图

　　对比 in256 包的两次设备运行（1250 MHz 的 `ours_in256_dev` 与 750 MHz 的 `t7_750_dev`），结果在 `/data/fjg/ceva/runs/t7_750/s1_registry_compare.json`。

- 65 张图的输入摘要全部一致，编译无报错；65 份分析器日志都用了 750 目标配置。
- 分析器周期数与 1250 时相同。
- 每张图的 `SubgraphRegistry.bin` 不是逐字节相同：尾部内嵌的配置文本里 `frequencyOfNPM@1250` 变成 `@750`，少一个字节，文件头 2 个、尾部 1 或 5 个长度字段随之减一。把主频数值对齐后，指令与权重负载逐字节一致。
- 有一处没解释清楚：lm_head 注册表文件头偏移 221 的一个字段从 437,391 变成 437,290。
- 两次 750 MHz 运行（in256 包与混合包）的 33 张公共图逐字节一致，说明编译是确定的。

### 6.2 设备周期数的运行间波动

　　设备仿真器报的周期数在同图、同输入的重复运行之间并不完全一样。表里是四次设备运行的计数，`t7_750_dev` 与 `ours_in256_dev` 是同一张 prompt 图与 256 槽 decode 图，`t7_750_dev_kv1024` 与 `merged_ceva_20261115` 是同一批 1024 槽 decode 图。

| 运行（主频） | prompt | decode 十步均值 | lm_head 十步均值 | argmax 十步均值 |
|---|---|---|---|---|
| `ours_in256_dev`（1250 MHz） | 257,750,590 | 14,049,325（256 槽） | 286,791 | 64,170 |
| `t7_750_dev`（750 MHz） | 255,280,329 | 13,512,787（256 槽） | 268,980 | 64,168 |
| `merged_ceva_20261115`（1250 MHz） | 971,130,435（1024 行，图不同） | 18,846,472（1024 槽） | 278,499 | 64,171 |
| `t7_750_dev_kv1024`（750 MHz） | 261,121,141 | 19,234,243（1024 槽） | 278,898 | 64,171 |

　　读法有四点。其一，纯计算的 argmax 四次运行相差不到 0.01%，仿真器对计算是确定的；带访存的阶段才有波动。其二，两次 750 MHz 运行的 prompt 相差 2.3%。其三，与 1250 MHz 相比，750 MHz 的差异方向不一致：prompt 一次低 0.96%、一次高 1.3%，256 槽 decode 低 3.8%，1024 槽 decode 高 2.1%。其四，所以不能说主频系统性地改变了设备周期数，只能说运行间波动在 2% 到 4% 之间。

　　对系数的影响：用一次运行推出来的系数，精度也就是 2% 到 4%。本版的两个系数仍取自 750 MHz 的运行，因为计数必须出自目标主频；两次 750 MHz 运行的 prompt 周期数取平均会得到 3.079，本版用的是混合包那一次的 3.114。

### 6.3 两档设备对齐系数

　　两档系数都取自混合包的 750 MHz 设备运行 `t7_750_dev_kv1024`，计数文件是它下面的 `run/performance_counters.txt`。系数等于设备周期数除以 32 层的分析器周期数之和。

| 档 | 标定形状 | 设备周期数 | 分析器周期数（32 层） | 新系数 | 旧系数 | 变化 |
|---|---|---|---|---|---|---|
| decode | 查询 1 行、KV 1024 槽 | 19,234,242.8（十步均值） | 1,043,458 | 0.57604 | 0.56442 | +2.1% |
| prefill | 查询 256 行、KV 256 槽 | 261,121,141 | 2,620,437 | 3.11400 | 3.07380 | +1.3% |

　　两个系数的变化幅度都落在 6.2 节的运行间波动之内。系数记录写进 44 份泳道配置的 `simulation.vendor_device_factors`，证据文字写进 4 份画像与 genesim 配置。单测守住三件事：44 份配置的记录与基线一致，系数与周期数成算，证据指向这次的设备运行。

### 6.4 泳道结果

　　42 条泳道全部成功。另外单独跑了单颗 SMPU 的 B=64 档，被容量门禁拒绝，常驻需求 9.132 GB 超过 8 GB，符合预期。一条插曲：批量 B=2 在编排里第一次被拒，原因是目录里残留冒烟测试的调优日志，清掉后补跑成功；`run_tune` 已改成重跑前先清掉旧日志。

　　下表是主要泳道的读数，最后一列是总时延相对上一版（2026-12-06 版）的变化。完整矩阵在 `test-results/ceva-phase-bench/matrix.md`。

| 泳道 | 总时延 s | TPOT ms | 输出 tok/s | 与上一版总时延之差 |
|---|---|---|---|---|
| 基线 pp32，B=64 | 128.50 | 1828.9 | 31.9 | 0.0% |
| 单请求，32 级流水 | 3.03 | 27.3 | 21.1 | +0.3% |
| pp16 | 86.72 | 1149.3 | 47.2 | 0.0% |
| pp8 | 70.46 | 816.8 | 58.1 | +0.3% |
| pp4 | 75.08 | 470.9 | 54.6 | +0.6% |
| pp2 | 106.73 | 551.0 | 38.4 | +4.8% |
| tp2c，64 颗、图级 TP2 | 645.78 | 5374.1 | 6.3 | −6.4% |
| 32 核 tp16_pp2 | 3330.21 | 22665.3 | 1.2 | 新增 |
| 32 核 tp8_pp4 | 2280.18 | 11499.3 | 1.8 | 新增 |
| 32 核 tp4_pp8 | 1281.75 | 7621.6 | 3.2 | 新增 |
| 单颗 SMPU，B=1 | 2.21 | 15.6 | 28.9 | +6.9% |
| 单颗 SMPU，B=1、输出 128 | 3.21 | 15.6 | 39.9 | +9.5% |
| 单颗 SMPU，B=16 | 34.88 | 253.9 | 29.4 | +7.0% |
| 单颗 SMPU，B=32 | 69.77 | 508.5 | 29.4 | 上一版被容量拒绝 |
| 批量 B=8 | 16.86 | 217.3 | 30.4 | 0.0% |
| 批量 B=128 | 257.01 | 3687.1 | 31.9 | 0.0% |
| 链路 ×0.25（hostbw64） | 514.79 | 7281.4 | 8.0 | 0.0% |
| 链路 ×4（hostbw1024） | 34.08 | 464.9 | 120.2 | 0.0% |
| 通信免费（commfree） | 8.11 | 76.6 | 505.1 | +3.8% |
| 时钟 1250 MHz 等比 / 恒定 | 128.50 / 128.50 | 1828.0 / 1827.9 | 31.9 | 新增 |

　　三点读法。其一，整机流水各档与上一版几乎相同，总时延相差不到 0.7%，只有 pp2 多 4.8%、通信免费对照多 3.8%。这些泳道由链路传输主导，链路查表模型两版相同，所以读数几乎不动。其二，单颗 SMPU 的解码变慢，TPOT 由 13.5 毫秒升到 15.6 毫秒，增加 15.7%，因为解码步里每个周期由 0.8 ns 变成 1.3333 ns。其三，32 核实验给出明确结论：固定 32 颗 SMPU、用张量并行把流水级数压到 2、4、8 级，总时延是 32 级纯流水的 10 到 26 倍，张量并行越宽越慢，通信服务累计从 277 秒涨到 1417 到 6493 秒。机器规模固定时不应靠张量并行减级。

　　耗时：64 请求的泳道单条 110 到 140 分钟；最长的三条是 batch-128 416 分钟、32 核 tp16_pp2 404 分钟、32 核 tp8_pp4 229 分钟。`batch-128` 上一版也要 417 分钟，属于负载本身慢。

### 6.5 容量

　　KV 按 INT8 核算后单颗 8 GB 器件的并发边界：B=1 与 B=32 放得下，B=64 放不下。

| 并发 | 常驻需求 | 结论 |
|---|---|---|
| B=1 | 3.864 GB | 可行 |
| B=32 | 6.456 GB | 可行 |
| B=64 | 9.132 GB | 超过 8 GB，被容量门禁拒绝 |

　　32 核三档（tp16_pp2、tp8_pp4、tp4_pp8）在 B=64 下分别只要 0.418、0.436、0.470 GB。表在 `test-results/ceva-phase-bench/capacity_*.md` 与 `capacity_32c_kv8.md`。

## 七、测试

| 测试文件 | 用例数 | 守住什么 |
|---|---|---|
| `tests/test_run_phase_bench.py` | 12 | 阶段分派、`EXPORT_ONLY`、`JOBS` 并行与扫描点等基线、失败任务列名、基线失败时扫描点跳过、`all` 共 42 条且含 pp4、批量泳道重跑前清掉旧调优日志、时钟扫描以 750 MHz 为锚；脚本副本在临时仓库里跑，不碰真实泳道产物 |
| `tests/test_device_factor_records.py` | 9 | decode 取十步均值、prefill 取 prompt 行、缺阶段与 M1 摘要不符时拒绝、回填覆盖全部泳道配置、44 份配置与基线一致、系数与周期数成算 |
| `tests/test_harvest_phase_results.py` | 2 | 矩阵收割的策略表覆盖全部策略泳道，单颗 SMPU 的 B=32 档不再写成容量拒绝 |
| `tests/test_hardware_profile.py` | 新增 4 个函数共 8 例，修改 1 例 | 白名单接受 4 × 8、证据跟随 750 MHz 编译点、genesim 配置镜像编译点与设备系数证据、设备系数证据指向 750 MHz 的设备运行 |
| `tests/test_placement_export.py` | 新增 1 | 容量门禁的 KV 位宽缺省取档案 |
| `tests/test_tokens_target_roofline.py` | 新增 2 | 不给位宽出两节，给了位宽只出一节 |
| `tests/test_vendor_phase_costs.py` | 新增 1 | 形状 dtype 取量化节点的输出类型 |
| genesim `tests/sim/test_closed_batch.py` | 新增 2 | `ceva.kv_bits` 只让 KV 的请求常驻减半 |
| genesim `tests/sim/test_config_loader.py` | 修改 1 | 白名单提示里有 4 × 8 |

　　回归结果。主仓定向 261 例通过。主仓全量在最终代码上 2821 通过、9 跳过、0 失败，耗时 27 分钟。genesim 全量跑了两遍，都是 1956 通过、11 失败、1 跳过，失败清单相同，11 个是既有失败，见第九节。

　　全量回归中间出过一次偶发：机器内存紧张、swap 用满时跑的那一遍有 2 例失败，都在 `tests/test_strategy_sweep.py`（`tp4_pp1` 与 `tp2_pp2` 两档，报 KV 区不匹配）。这两例单独重跑与 8 路并行三遍都通过，相关源文件没有改动，机器空闲后的两次全量都全绿，所以判为高负载下的偶发，不是回归。

## 八、两份报告

| 报告 | 成稿 | 位置 |
|---|---|---|
| 单颗 SMPU 与端侧对照平台对比 | `单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261209.docx` | `xinfangzhou-resource/` 与 `docs/` |
| CEVA 模拟器性能瓶颈分析 | `面向CEVA的模拟器性能瓶颈分析报告-20261209.docx` | `xinfangzhou-resource/` 与 `docs/` |

　　瓶颈分析报告的读数：整机基线总时延 128.50 秒，TPOT 1828.9 毫秒，输出 31.9 tok/s。通信仍是首要瓶颈，把链路设为免费后总时延降到 8.11 秒，释放 93.7%；第一台 PIM 设备的发送端口在全部墙钟内满载。流水深度是第二因素，pp8 最优，总时延 70.46 秒，比基线降 45.2%。访存、DDR 代际、时钟与路由的变化都在 ±0.4% 以内，被通信掩盖。批量输出吞吐自 B=32 起持平。固定 32 颗的三档是基线的 10 到 26 倍，机器规模固定时不用张量并行减级。与上一版逐项对照的结论是瓶颈结构没有随新基线改变。生成器、底稿与证据索引在 `/data/fjg/flagOS/tmp/ceva-perf-ana-llama2-7b-phasebench-20261209/`。

　　单颗对比报告的读数：输入 128、输出 128、单请求，模拟解码 64.09 tok/s，TPOT 15.604 ms，TTFT 1,228 ms，整次请求 39.87 tok/s；峰值所需 5.81 GB，占 8 GB 的 72.6%。对照读数：RK1828 上 Qwen2.5-7B 解码 70.47 tok/s，是单颗 SMPU 的 1.10 倍；原版 Orin Nano 上 Llama-2-7B 解码 16.4 tok/s，单颗 SMPU 是它的 3.91 倍。成稿脚本、数据台账与对照来源的存档在 `/data/fjg/flagOS/tmp/ceva-single-dpu-llama2-7b-20261209/`。

　　复核中改掉的三处。其一，底稿写的 2024-07-11 存档快照在存档索引里查不到，现存最早的图表快照是 2024-12-18，图上标签是整数 16 与 47，小数读数 16.4 与 47.1 沿用项目给定值；旧版引用的 Orin Nano Super 博客地址已失效，算力与带宽改引官网产品页。其二，KV 容量按 INT8 计为 0.067 GB，预算合计由 5.88 GB 变为 5.81 GB。其三，底稿缺段首缩进、中英文之间有空格、正文没有标证据编号，成稿时全篇修正。改写脚本第一次把表格文字改坏了，去空格时只保留了空格前一侧的字符，机械校验没有发现，回读全文才看出来，所以成稿后必须回读。

## 九、当前不足

1. 设备周期数有 2% 到 4% 的运行间波动，两档系数各只取自一次运行；多次运行取平均要改系数记录的结构，本次没有做。
2. lm_head 注册表文件头有一个字段随主频变化，含义未知，指令与权重负载确认一致，不影响结论，已列入厂商咨询。
3. INT4 峰值 196.608 TOPS 与 FP8 峰值 49.152 TFLOPS 仍是假设，报告里已标成待厂商书面确认。
4. 单颗对比报告里输入 512 与 2048 两档是外推，不是仿真，缺对应窗口的厂商编译图。
5. 原版 Orin Nano 的解码读数在官方图表上只有整数标签，小数读数沿用项目给定值。
6. 内存规划器仍按 16 位规划 KV，只有容量账本与运行时门禁按 INT8 折算；规划器的数据类型枚举只支持 2 与 4 字节。（2026-12-10 已由 `kv-int8-runtime-20261210` 解决。）
7. 三份冒烟与探针配置按设计不参与系数回填，还带着旧记录，直接跑会被消费端拒绝。
8. 并行任务的两份文档 `request/design-vendor-unmapped-ops-cost-20261208.md` 仍按 1250 MHz、202.5 GB/s 写，不属于本次范围，没有改。
9. genesim 全量回归有 11 个既有失败，与本次改动无关：9 个缺 `torch_geometric`，2 个放置夹具还是 schema v4。
10. 两次设备运行的目录与计数文件在 `/data2`，`/data/fjg/ceva/runs/` 下是软链；系数记录里写的是软链展开后的 `/data2` 路径，目录挪走后记录会失效。
11. 许可证服务是本次手工拉起的，机器重启后不会自己恢复。

## 十、证据归档

　　按 `ceva-bench-evidence-policy-20261207.md` 的做法，`test-results/` 不入库，证据归档在仓外：`/data2/jgfeng_data2/ywci/evidence-archive/20261209/`，共 686 个文件、约 203 MB，逐文件 sha256 与源一致，清单在同目录 `SHA256SUMS`，用 `sha256sum -c SHA256SUMS` 核对。

| 目录 | 内容 |
|---|---|
| `flagos-pim-compiler/test-results/ceva-phase-bench/` | 43 条泳道的最小证据（泳道层文件、`inputs/inputs.json`、选中结果的五件必需产物），以及矩阵、聚合、roofline、容量表、设备系数记录和全部泳道日志 |
| `ceva/device-runs/` | 两次 750 MHz 设备运行的计数文件、判定与运行日志 |
| `ceva/vendor-m1/` | decode 与 prefill 两张图的分析器产物（profile JSON 与 main.log） |
| `ceva/t7_750/` | 各阶段的编排脚本、状态文件、笔记与回归日志 |
| `ceva/targets_750/`、`ceva/bundles/` | 750 MHz 目标配置与混合包的说明 |
| `genesim/models/`、`genesim/traces/` | 10 份相位代价表、模型 IR 与冻结轨迹 |
| `reports/` | 两份报告的任务目录（生成器、底稿、证据索引、数据台账）与成稿，以及四份需求、设计、实施、模块文档 |

　　归档脚本在 `/data/fjg/ceva/runs/t7_750/archive_evidence.py`，加 `--dry-run` 只列清单。各泳道 `sim/` 下其余的中间产物（约 5 GB）没有归档，仍只在本机。

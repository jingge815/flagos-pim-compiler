# 实施进展文档：CEVA 硬件评测基准修正与 32 核流水实验
> 文档编号：implement-vendor-hw-baseline-20261208  
> 创建日期：2026-12-08  
> 更新日期：2026-12-09（T7 完成，全部任务收口）  
> 关联需求文档：docs/request-vendor-hw-baseline-20261208.md  
> 关联设计文档：docs/design-vendor-hw-baseline-20261208.md  
> 关联模块文档：docs/vendor-hw-baseline-20261209.md  
> 关联项目：flagos-pim-compiler、genesim、ceva-perf-ana、ceva-single-dpu-perf、厂商工作区 /data/fjg/ceva  
> 起始基线：main@9929067（工作区已有未提交的需求、设计、对比文档与两个 skill 的先行修改）  

## 一、实施概述

### 1.1 任务范围

　　本次实施 T1 至 T7：硬件基准字段与派生峰值、生成端与消费端频率及激活位宽门禁、KV INT8 容量与 roofline、32 核 tp16_pp2/tp8_pp4/tp4_pp8 配置与编排、两个 skill 与模板同步、按 750 MHz 与 W4A8 全链路重跑并重写两份报告。T7 原计划等厂商提供 750 MHz、W4A8 的 M1 与设备计数，实际由我方在厂商工作区副本 `/data/fjg/ceva` 里落地：目标配置副本把 `frequencyOfNPM` 改成 750，重编、重导代价表、设备仿真、推系数、跑泳道，原版厂商包 `/home/jgfeng/ceva` 不动。

### 1.2 完成标准

　　设计文档 T1 至 T7 的改动项全部落地，对应单元测试先红后绿，主仓与 genesim 受影响模块回归通过。全量回归不新增失败。T7 另要求：10 份代价表频率 750、dtype int8；两档设备对齐系数由 750 MHz 设备计数推出并回填；泳道全部重跑成功；两份报告重出且旧值清零。

### 1.3 实施结论

　　总体完成状态：全部完成。T1 至 T6 在 2026-12-08 完成；T7 在 2026-12-09 完成。两次 750 MHz 设备仿真判定 PASS，两档设备对齐系数 decode 0.57604、prefill 3.11400 已回填 44 份泳道配置；`all` 的 42 条泳道全部成功，单颗 SMPU 的 B=64 档按预期被容量门禁拒绝；两份报告的 20261209 版成稿，机械校验 0 错误；主仓全量回归在最终代码上 2821 通过、9 跳过、0 失败，genesim 全量 1956 通过、11 个既有失败。所有改动都没有提交。

## 二、任务完成清单

| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| T1 | 硬件基准字段与派生峰值 | design 4.1 | 完成 | 三份档案、五份模拟器配置、契约与测试 |
| T2 | 生成端频率校验 | design 4.2 | 完成 | `--expected-frequency-mhz` 默认 750 |
| T3 | 消费端频率与激活位宽校验 | design 4.2 | 完成 | genesim 相位测试全量通过 |
| T4a | roofline 位宽拆分 | design 4.3 | 完成 | 权重/KV/激活分开 |
| T4b | DIMM 扫描基准 | design 4.3 | 完成 | 12.8 TB/s、786.432 FP8、KV 1 字节 |
| T4c | KV 8 位容量核算 | design 4.3 | 完成 | `kv_bits`、`--num-dpus`/`--num-stages`；T7 补上编译期账本与 genesim 运行时两道门禁 |
| T5 | 32 核三档配置与编排 | design 4.4 | 完成 | 三份 YAML、`sidecar_name`、`strategy32c`；T7 新增 32 核画像并改接 |
| T6 | 两个 skill 与模板 | design 4.5 | 完成 | 基准文件、旧值清单、模板单元格 |
| T7 | 厂商重编与报告重跑 | design 4.6 | 完成 | 两次 750 MHz 设备仿真、10 份代价表重导、两档系数回填、42 条泳道、两份报告 |

## 三、代码改动详情

### 3.1 改动总览

- 新增文件数：主仓 3 份 32 核泳道配置、1 份 32 核画像 `ceva_32core_4e.json`、1 份测试 `tests/test_device_factor_records.py`、2 份 1250 时钟扫描配置（由 750 档改名）；2 份 skill 基准文件；厂商工作区的 750 目标配置副本 `env/targets_750/`、入口 `env_750.sh` 与混合包；两份报告的成稿 20261209 版。模板备份在 `/tmp/ceva-template-backup-20261208/`。  
- 修改文件数：主仓 64 个（其中 41 份泳道配置只是回填设备系数记录），genesim 11 个，两个 skill 的 SKILL.md、template-map、experiments 与 config，两个模板 docx。  
- 删除文件数：主仓 2 个并行脚本 `run_phase_sweeps_parallel.sh`、`run_phase_bench_chain.sh`，2 份 750 时钟扫描配置（改名）。  
- 核心改动说明：T1 至 T6 见上一版记录。T7 的部分是：`CevaProfile` 所在契约加 4 设备 × 8 簇的机器形状与 `kv_bits` 属性；相位代价表的形状 dtype 改取量化节点的输出类型；编译期容量账本与 genesim 运行时都按 `ceva.kv_bits` 折算 KV 请求字节；`run_phase_bench.sh` 换 750 的 M1 路径、加 `EXPORT_ONLY` 与 `JOBS` 并行模式、`all` 扩到 42 条；系数推导与回填支持 decode 与 prefill 两档并覆盖全部泳道配置；时钟扫描改以 750 MHz 为锚。  
- 净增删行数：主仓已跟踪文件 65 个 +1634/−1163，其中泳道配置 41 个 +550/−808（主要是系数记录回填与两份时钟扫描档的增删）、脚本 10 个 +326/−238、契约与档案 4 个 +195/−26、`genesim_bridge` 与 `memory` 3 个 +26/−8、测试 7 个 +537/−83；未跟踪的新文件共 1395 行，其中代码与测试 763 行（32 核档案 516、两份新测试 247），另有两份 1250 时钟扫描配置 251 行（由 750 档改名）与三份 32 核泳道配置 381 行。genesim 11 个文件 +189/−60。测试的增量偏大，主要是把 `run_phase_bench.sh` 的测试改成在临时仓库里跑并补齐并行模式、42 条清单、残留日志三类场景，以及系数记录与证据的用例。

### 3.2 详细改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 核心函数/类 | 对应任务ID |
|----------|----------|--------------|-------------|------------|
| `contracts/hardware_profile.py` | 修改 | `CevaProfile` 新增 5 字段与 2 属性；`HardwareProfile` 新增 4 个派生峰值；`_validate_ceva` 校验位宽 | `CevaProfile`、`HardwareProfile` | T1 |
| `contracts/profiles/ceva_64core_4e.json` | 修改 | `ceva` 写 8192/2048、800.0、8/8；补 5 条来源 | `parameter_sources` | T1 |
| `contracts/profiles/ceva_128core_4e.json` | 修改 | 同上 | 同上 | T1 |
| `contracts/profiles/ceva_64core_1e.json` | 修改 | `ceva` 写 32768/8192、800.0、16/16；补 5 条来源 | 同上 | T1 |
| `genesim/conf/ceva_64core_4e.yaml` 等 5 份 | 修改 | 镜像新字段；4e 与单核 8/8，1e 16/16 | `ceva` 块 | T1 |
| `genesim_bridge/vendor_phase_costs.py` | 修改 | `_hardware_context` 增加期望频率校验；`collect_phase_costs` 透传 | `_hardware_context`、`collect_phase_costs` | T2 |
| `scripts/export_phase_costs.py` | 修改 | 新增 `--expected-frequency-mhz` 默认 750，逐 pass 透传 | `build_sidecar`、`_collect_one_pass` | T2 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 消费端校验编译周期等于 `pim.clock_period_ns`、dtype 字节等于 `ceva.activation_bits/8` | `_validate_vendor_phase_run_domain` | T3 |
| `memory/mem_planner.py` | 修改 | `tensor_pu_usage` 新增 `kv_bits`，只缩放 `kv:` 请求字节 | `tensor_pu_usage` | T4c |
| `genesim_bridge/placement_export.py` | 修改 | `validate_tensor_pu_capacity` 透传 `kv_bits` | `validate_tensor_pu_capacity` | T4c |
| `scripts/phase_capacity_table.py` | 修改 | 新增 `--kv-bits`、`--num-dpus`、`--num-stages`，`--pp` 改为可选 | `main` | T4c |
| `scripts/tokens_target_roofline.py` | 修改 | 权重/KV/激活位宽拆分；帮助文字改 121.5 | `model_param_split`、`roofline_analysis` | T4a |
| `scripts/dimm_roofline_sweep.py` | 修改 | 基准 12.8 TB/s、786.432 FP8、KV 与激活 1 字节；输出标明假设值 | `BASE`、`roofline` | T4b |
| `examples/tune/phase_bench_32c_tp16_pp2.yaml` | 新增 | 32 DPU、2 级流水、TP16 | `space.strategy` | T5 |
| `examples/tune/phase_bench_32c_tp8_pp4.yaml` | 新增 | 32 DPU、4 级流水、TP8 | 同上 | T5 |
| `examples/tune/phase_bench_32c_tp4_pp8.yaml` | 新增 | 32 DPU、8 级流水、TP4 | 同上 | T5 |
| `scripts/run_phase_bench.sh` | 修改 | 32c2/32c4/32c8 分支、`sidecar_name`、`strategy32c` 阶段 | `run_strategy` | T5 |
| `tests/test_hardware_profile.py` | 修改 | 峰值、旧档案默认值、非法位宽 | 新增 4 例 | T1 |
| `tests/test_vendor_phase_costs.py` | 修改 | 频率不匹配拒绝、匹配接受、CLI 夹具时钟固定 | 新增 2 例 | T2 |
| `tests/sim/test_vendor_phase.py` | 修改 | 夹具切 750/1.3333；频率与激活门禁；缩放期望 | 新增 4 例 | T3 |
| `tests/test_placement_export.py` | 修改 | KV 8 位缩放与容量门禁 | 新增 2 例 | T4c |
| `tests/test_tokens_target_roofline.py` | 修改 | W4A8/KV8 字节拆分 | 新增 1 例 | T4a |
| `tests/test_dimm_roofline_sweep.py` | 修改 | 基准手推改 12.288/0.8/1 字节 | 修改 1 例 | T4b |
| `tests/test_strategy.py` | 修改 | 32 核三种 TP 宽度与三份配置一致性 | 新增 2 例 | T5 |
| `ceva-perf-ana/references/smpu-hardware-baseline.md` | 新增 | 750 MHz 基准表、旧值纠正、scale 说明 | — | T6 |
| `ceva-single-dpu-perf/references/smpu-hardware-baseline.md` | 新增 | 同上，报表写法按单颗报告 | — | T6 |
| `ceva-perf-ana/SKILL.md`、`references/template-map.md`、`references/experiments.md` | 修改 | 读基准、旧值清零、121.5 与 750 前置检查 | — | T6 |
| `ceva-single-dpu-perf/SKILL.md`、`references/template-map.md`、`config*.toml` | 修改 | 读基准、旧值清零、量化默认值、跨量化说明 | — | T6 |
| `xinfangzhou-resource/面向CEVA的...-20261204.docx` | 修改 | 表 1 单颗行分两列；DIMM/整机目标行标 1 GHz 设计目标；表 2 量化列改 W4A8+KV8 | — | T6 |
| `xinfangzhou-resource/单颗SMPU与Orin-Nano...-new.docx` | 修改 | 表 1 量化行、表 2 计算与访问路径行；RK1828 跨量化说明 | — | T6 |
| `/data/fjg/ceva/env_750.sh`、`env/targets_750/` | 新增 | 750 MHz 目标配置副本与入口，不改原版厂商包 | — | T7 |
| `/data/fjg/ceva/bundles/ours_kv1024dec_in256pre_20261208/` | 新增 | decode 取 1024 槽图、prompt 与 lm_head 取 in256 图的混合包 | — | T7 |
| `/data/fjg/ceva/env.sh`、`run_all.sh` | 修改 | `TARGETS_PATH` 与 `VPU_ELF` 可覆盖；磁盘检查按运行目录所在文件系统算 | — | T7 |
| `contracts/hardware_profile.py` | 修改 | 机器形状白名单加 4 设备 × 8 簇；`HardwareProfile.kv_bits` 属性 | `CEVA_MACHINE_SHAPES`、`kv_bits` | T7 |
| `contracts/profiles/ceva_32core_4e.json` | 新增 | 32 核按 4 台 PIM 设备 × 每设备 8 簇 | — | T7 |
| `contracts/profiles/ceva_{64core,128core}_4e.json`、`ceva_64core_1e.json` | 修改 | `parameter_sources` 的编译点四项与设备系数两项证据改到 750 MHz | `parameter_sources` | T7 |
| `genesim_bridge/vendor_phase_costs.py` | 修改 | 形状 dtype 改取量化节点 DQ 的输出类型 | `extract_stage_shape` | T7 |
| `genesim_bridge/placement_export.py` | 修改 | 容量门禁的 KV 位宽缺省取档案 | `validate_tensor_pu_capacity` | T7 |
| `scripts/run_phase_bench.sh` | 修改 | 换 750 的 M1 路径；`EXPORT_ONLY`；`JOBS` 并行发射；`all` 加 pp4、pp1 B=32 与 32 核三档，共 42 条；时钟扫描 750 档换 1250 档 | `run_task`、`STAGE_TASKS` | T7 |
| `scripts/derive_prefill256_factor.py`、`apply_prefill256_factor.py` | 修改 | `--stage decode\|prefill`；derive 返回完整标定记录；apply 覆盖全部 44 份泳道配置 | `device_cycles_of`、`build_record`、`main` | T7 |
| `scripts/run_phase_sweeps_parallel.sh`、`scripts/run_phase_bench_chain.sh` | 删除 | 并行发射并入 `run_phase_bench.sh` 的 `JOBS` 模式 | — | T7 |
| `scripts/tokens_target_roofline.py` | 修改 | 给了部署位宽就只出一节 | `main` | T7 |
| `scripts/harvest_phase_results.py` | 修改 | 策略表加入 32 核三档，单颗 SMPU 的 B=32 档不再写成容量拒绝 | `STRATEGY_DIRS` | T7 |
| `examples/tune/phase_sweep_clks1250.yaml`、`phase_sweep_clkc1250.yaml` | 改名 | 由 750 档改名；500 与 1000 档的耦合带宽改为 533.3 与 1066.7 GB/s | — | T7 |
| `examples/tune/phase_bench_32c_*.yaml` | 修改 | 画像改用 `ceva_32core_4e.json` | — | T7 |
| `genesim/src/config_loader.py` | 修改 | 机器形状白名单加 4 × 8 | `CEVA_MACHINE_SHAPES` | T7 |
| `genesim/src/pim/capacity.py` | 修改 | KV 的请求字节按部署位宽折算 | `tensor_pu_capacity_metrics`、`validate_tensor_pu_capacity` | T7 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 从 `ceva.kv_bits` 折算比例传给容量核算 | `_kv_request_scale` | T7 |
| `genesim/conf/ceva_*.yaml` | 修改 | 证据文字同步到 750 MHz、121.5 GB/s | `ceva.parameter_sources` | T7 |
| `tests/test_device_factor_records.py` | 新增 | derive 与 apply 的 9 个用例 | — | T7 |
| `tests/test_harvest_phase_results.py` | 新增 | 策略表覆盖全部策略泳道、B=32 展示名 | 2 例 | T7 |
| `tests/test_run_phase_bench.py` | 重写 | 12 个用例，脚本副本在临时仓库里跑 | — | T7 |
| `tests/test_hardware_profile.py` | 修改 | 4×8 白名单、证据跟随 750 MHz 编译点、genesim 配置镜像 | `test_ceva_evidence_follows_the_750mhz_compile_point` | T7 |
| `tests/test_tokens_target_roofline.py` | 修改 | 部署位宽数与两节合并 | 2 例 | T7 |
| `tests/test_vendor_phase_costs.py` | 修改 | 形状 dtype 取量化输出 | `test_stage_shape_dtype_uses_quantized_output` | T7 |
| `genesim/tests/sim/test_closed_batch.py` | 修改 | `ceva.kv_bits` 只让 KV 的请求常驻减半 | `TestKvBitsCapacity` | T7 |
| `ceva-single-dpu-perf/references/{comparison-sources,template-map,experiment-commands}.md`、`SKILL.md` | 修改 | 对照读数复核记录、底稿排版修正约定、主测试泳道名 | — | T7 |

### 3.3 实施问题记录

| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | 派生峰值首版得到 1.2288e-05 而非 12.288 | 周期换算用了 `1e3 / clock_period_ns`，得到 MHz 而不是 Hz | 改为 `1e9 / clock_period_ns`，与 `tokens_target_roofline` 的 750e6 同源 | `contracts/hardware_profile.py` 的 `fp16_peak_tflops`、`int8_peak_tops` | `test_ceva_peak_derived_from_tdf` |
| I2 | 相位测试夹具切到 750/1.3333 后，多档频率不匹配与语料期望失效 | 旧夹具用 0.8 作为全局周期，测试把 decode 改成 1.3333 制造差异；切换后方向反了 | 全局改 1.3333，decode 改 0.8；语料 mutator 同步 | `tests/sim/test_vendor_phase.py` | `test_staged_frequency_mismatch_rejected_at_load`、`test_both_validators_agree_on_corpus` |
| I3 | KV 8 位容量测试期望差 1 字节 | `value * 8 // 16` 对奇数逐请求向下取整，两个请求合计比直接折半少 1 | 测试改用逐请求取整后的公式 | `tests/test_placement_export.py` | `test_kv_bits_changes_the_capacity_gate` |
| I4 | 导出 CLI 默认 750 后，历史 1250 夹具用例失败 | CLI 默认值变为产品主频，夹具仍是 1250 的冻结样例 | 测试显式传 `--expected-frequency-mhz 1250`；生产默认仍为 750 | `tests/test_vendor_phase_costs.py` 的 `_argv` 与多档 CLI 用例 | `TestExportCli` 全组 |
| I5 | 32 核容量无法用原 `--pp` 核算 | `--pp` 同时表示 DPU 数与流水级数，只能算纯流水 | 新增 `--num-dpus`/`--num-stages`，`--pp` 改为可选 | `scripts/phase_capacity_table.py` | `--help` 与 32 核配置一致性用例 |
| I6 | 模板 docx 修改不可回退 | 二进制文件原地改 | 先备份到 `/tmp/ceva-template-backup-20261208/`，再改单元格 | 两份模板 | 单元格回读核对 |
| I7 | 设备仿真第 1 步连不上许可证服务 | 机器 12-01 重启后 `lmgrd` 没有恢复 | 用厂商 `lmgrd` 按 `fl_up.sh` 的参数启动，日志改写到 `/data/fjg/ceva/env/license/`，不跑会写回原版目录的 `fl_up.sh` | `/data/fjg/ceva/env/license/` | `lmutil lmstat` 显示服务在线，两次设备运行通过 |
| I8 | 设备运行被磁盘检查拦下 | `run_all.sh` 按 `/data` 算要 130 GB，只剩 56 GB | 磁盘检查改成按运行目录所在文件系统算；运行目录放 `/data2` 再软链 | `/data/fjg/ceva/run_all.sh` | 两次设备运行通过 |
| I9 | 用旧放置导出了代价表，第一遍编译静默失败 | 旧泳道目录的输入快照 `max_seq` 是 192、现在是 320，流水线按设计拒绝覆盖，外层的 `\|\| echo 预期失败` 把错误掩盖了 | 旧泳道目录归档挪走，删掉用旧放置导出的代价表，用新编译重导 | `/data/fjg/ceva/runs/t7_750/s2b_export_sidecars.sh` | 10 份代价表 gaps=0，泳道装载通过 |
| I10 | 代价表形状 dtype 记成 float16，消费端按激活位宽拒绝装载 | `extract_stage_shape` 取的是量化节点 DQ 的输入类型，编译图实际输出 int8 | dtype 改取 DQ 的 `output_buffer_dtype` | `genesim_bridge/vendor_phase_costs.py` | `test_stage_shape_dtype_uses_quantized_output` |
| I11 | decode 系数不能用 in256 包的设备计数推 | 该包的 decode 图只有 256 槽，与 decode 档的 1024 槽标定形状不同 | 建混合包 `ours_kv1024dec_in256pre_20261208` 再跑一次设备仿真 | `/data/fjg/ceva/runs/t7_750/s1c_device_750_kv1024.sh` | 计录形状 KV=1024，消费端装载通过 |
| I12 | 三份脚本做同一件事 | 写了 `JOBS` 并行模式之后才发现仓库里已有两个并列的并行脚本 | 把线程数限制与发射间隔并进 `JOBS` 模式，删掉另外两份 | `scripts/run_phase_bench.sh` | `test_jobs_runs_in_parallel_and_sweeps_wait_for_baseline` |
| I13 | 时钟扫描以 1250 为锚 | 750 档与基线重合，旧档位直接改名会让耦合带宽错位 | 改以 750 为锚，750 档换成 1250 档，500 与 1000 档的耦合带宽改成 800×f÷750 | `examples/tune/phase_sweep_clks*.yaml`、`phase_sweep_clkc*.yaml` | `test_clock_sweeps_anchor_on_the_750mhz_product_point` |
| I14 | 单测会删掉真实泳道目录里的 `responses.jsonl` | 测试直接跑仓库里的脚本，脚本在真实目录里清理文件 | 脚本复制到临时仓库根下跑，桩 python 记录调用 | `tests/test_run_phase_bench.py` | 全组 11 例 |
| I15 | 档案与模拟器配置的证据仍写 1250 MHz、202.5 GB/s | T1 只改了数值字段，没改证据文字 | 先写测试让它红，再改证据文字 | 4 份画像、4 份 genesim 配置 | `test_ceva_evidence_follows_the_750mhz_compile_point`、`test_genesim_conf_mirrors_the_compile_point_evidence` |
| I16 | `all` 清单漏了 pp4 泳道 | HEAD 的 `all` 本来就没有 `strategy:4`，上一版的 pp4 是单独跑的 | 对照上一版结果矩阵发现后补进 `all`，41 条变 42 条 | `scripts/run_phase_bench.sh` | `test_all_full_set_not_regressed` 先红后绿 |
| I17 | 注册表逐字节比较报 65 张图全不一致 | 每张图的 `SubgraphRegistry.bin` 尾部内嵌 `frequencyOfNPM@1250`，改成 750 后少一个字节，长度字段随之减一 | 比较脚本把主频数值对齐后再逐字节比较，并把差异归类 | `/data/fjg/ceva/runs/t7_750/s1_compare_registries.py` | `s1_registry_compare.json` rc=0，负载无未解释差异 |
| I18 | 凭一对运行就断言“主频改变设备周期数” | 只看了 in256 包的 750 与 1250 两次对比（prompt −0.96%、decode −3.8%），没有同条件的重复运行 | 第二次 750 MHz 运行出来后推翻：同图同输入的 prompt 两次相差 2.3%，与 1250 相比的方向也不一致；改成“运行间波动 2% 到 4%”，系数仍取 750 MHz 运行 | 文档与本记录 | 四次运行的计数对比，见模块文档 6.2 |
| I19 | 单颗对比报告的底稿过不了机械校验 | 底稿缺段首缩进、中英文之间有空格、正文没有标证据编号 | 改写脚本全篇修正，不只改数字 | `tmp/ceva-single-dpu-llama2-7b-20261209/edit_report.py` | `check_report_docx.py` FATAL 0、WARN 0 |
| I20 | 报告 A 的收割脚本导入失败 | 上一版收割脚本依赖的 `_report_points` 在当前 `aggregate_ceva_bench.py` 里已不存在 | 改用现有的 `_selected_attempt` 与 `collect_sweep` | `tmp/ceva-perf-ana-llama2-7b-phasebench-20261209/collect_results.py` | 43 个报告点收割成功 |
| I21 | 70 分钟的设备仿真随会话退出被杀 | 后台任务挂在会话进程下 | 长任务一律 `setsid nohup` 脱离会话，起完确认父进程为 1 | `/data/fjg/ceva/runs/t7_750/*.sh` | 两次设备仿真与 42 条泳道全部跑完 |
| I22 | 批量泳道一发射就被拒：输出目录已有调优日志 | 批量泳道的入口 `run_tune` 不像策略泳道那样先清掉 `responses.jsonl`；被我删掉的旧链式脚本原来在开头整体清理；冒烟测试在 batch-2 目录里留了日志 | `run_tune` 先按配置的 `output.dir` 清掉调优日志再跑；本次 batch-2 清掉日志后手工补跑成功 | `scripts/run_phase_bench.sh` 的 `run_tune`、`lane_dir` | `test_tune_lane_clears_a_stale_journal` 先红后绿 |

## 四、测试验证结果

### 4.1 测试执行总览

- 执行命令：`python -m pytest tests/test_hardware_profile.py tests/test_vendor_phase_costs.py tests/test_placement_export.py tests/test_strategy.py tests/test_tokens_target_roofline.py tests/test_dimm_roofline_sweep.py -x -q -n 0 -p no:cacheprovider`  
- 执行用例总数：244  
- 通过用例数：244  
- 失败用例数：0  
- 通过率：100%  

genesim 执行 `python -m pytest tests/sim/test_vendor_phase.py tests/sim/test_config_loader.py tests/sim/test_weight_residency.py tests/sim/test_run_manifest.py -q -n 0 -p no:cacheprovider`，401 通过、0 失败。

T7 定向回归：`python -m pytest tests/test_run_phase_bench.py tests/test_device_factor_records.py tests/test_hardware_profile.py tests/test_placement_export.py tests/test_tokens_target_roofline.py tests/test_vendor_phase_costs.py tests/test_harvest_phase_results.py tests/test_phase_eval_doc_consistency.py tests/test_aggregate_ceva_bench.py -q -n 0 -p no:cacheprovider --noconftest`，261 通过、0 失败；genesim 的 `tests/sim/test_closed_batch.py` 新增 2 例通过。

T7 的集成验证（不是单测，按设计 7.2）：

| 验证项 | 结果 |
|--------|------|
| 10 份相位代价表 | 频率 750、周期 1.3333 ns、dtype int8、gaps 0 |
| 两次 750 MHz 设备仿真 | `run_all` 退出码都是 0，结果判定 PASS |
| 两档设备对齐系数 | decode 0.57604、prefill 3.11400，回填 44 份泳道配置，证据写进画像与 genesim 配置 |
| 旧系数记录被拒绝 | 形状 dtype 为 float16 的旧记录在装载期被消费端拒绝，改 int8 后通过 |
| 单颗 SMPU 并发边界 | B=64 常驻 9.132 GB 被容量门禁拒绝；B=32 6.456 GB、B=1 3.864 GB 可行并实测 |
| 32 核三档 | 容量每颗 0.418、0.436、0.470 GB，通过门禁并实测 |
| 泳道 | `all` 42 条全部成功；单颗 SMPU 的 B=64 档单独跑一次，被容量门禁拒绝，常驻 9.132 GB |

### 4.2 分任务测试结果

| 任务ID | 测试用例名 | 测试用例数 | 通过数 | 失败数 | 测试说明 |
|--------|------------|------------|--------|--------|----------|
| T1 | `test_ceva_peak_derived_from_tdf` 等 4 例 | 4 | 4 | 0 | 4e/1e 峰值、旧档案默认、非法位宽 |
| T2 | `test_expected_frequency_mismatch_rejected` 等 2 例 | 2 | 2 | 0 | 1250 拒绝、750 接受 |
| T3 | `test_sidecar_frequency_must_equal_product_clock` 等 4 例 | 4 | 4 | 0 | 频率、激活位宽、默认 16、缩放 |
| T4a | `test_w4a8_kv8_byte_split` | 1 | 1 | 0 | 权重/KV/激活字节拆分 |
| T4b | `test_base_point_matches_hand_derivation` | 1 | 1 | 0 | 12.8 TB/s、786.432 FP8、KV 1 字节 |
| T4c | `test_kv_bits_scales_only_kv_request_bytes` 等 2 例 | 2 | 2 | 0 | 只缩放 kv:，容量门禁随位宽变化 |
| T5 | `test_32core_pp2_pp4_pp8_tp_widths` 等 2 例 | 2 | 2 | 0 | TP 16/8/4 与三份配置一致性 |
| T6 | 模板单元格回读、skill 基准文件检查 | — | — | — | 已核对，见 3.2 |
| T7 | `test_all_full_set_not_regressed` 等 12 例 | 12 | 12 | 0 | `run_phase_bench.sh` 的阶段分派、并行发射、42 条清单、批量泳道重跑前清掉旧调优日志 |
| T7 | `test_derive_decode_uses_mean_of_all_decode_steps` 等 9 例 | 9 | 9 | 0 | 系数推导、回填覆盖、44 份配置一致、系数成算 |
| T7 | `test_strategy_table_covers_every_strategy_lane`、`test_b32_lane_is_no_longer_labelled_rejected` | 2 | 2 | 0 | 矩阵收割的策略表覆盖全部策略泳道，B=32 不再写成容量拒绝 |
| T7 | `test_device_factor_evidence_points_at_the_750mhz_device_run`、`test_genesim_conf_mirrors_the_device_factor_evidence` | 2 | 2 | 0 | 设备系数证据指向 750 MHz 运行，画像与 genesim 配置一致 |
| T7 | `test_stage_shape_dtype_uses_quantized_output` | 1 | 1 | 0 | 代价表形状 dtype 取量化输出 |
| T7 | `test_capacity_gate_defaults_to_profile_kv_bits` | 1 | 1 | 0 | 容量门禁缺省取档案的 KV 位宽 |
| T7 | `test_cli_with_deployment_bits_emits_one_section` 等 2 例 | 2 | 2 | 0 | roofline 给了部署位宽只出一节 |
| T7 | genesim `TestKvBitsCapacity` | 2 | 2 | 0 | 只有 KV 的请求常驻按位宽折算 |

### 4.3 回归测试结果

T1 至 T6（2026-12-08）：

- 执行命令：`python -m pytest tests/ -q`（主仓全量、非 slow，默认 32 路并行）  
- 执行结果：2792 通过、9 跳过、0 失败，耗时 1653.31 秒（27:33），退出码 0。  
- genesim 受影响面 401 通过、0 失败。

T7（2026-12-08 夜至 12-09）：

- 主仓全量 `python -m pytest tests/ -q`（默认 32 路并行）：最终代码上 2821 通过、9 跳过、0 失败，耗时 1626.71 秒（27:06），退出码 0。此前在机器内存紧张、swap 用满时跑过一遍，有 2 例失败（`tests/test_strategy_sweep.py::test_every_strategy_kv_region_matches_hf_cache` 的 `tp4_pp1`、`tp2_pp2` 两档），单独重跑与 8 路并行三遍都通过，相关源文件没有改动，机器空闲后的两次全量都通过，记为高负载下的偶发，见 K13。
- genesim 全量：1956 通过、11 失败、1 跳过，12-08 夜与 12-09 上午各跑一遍，失败清单相同。11 个失败在已提交的 HEAD 上同样失败，与本次改动无关：9 个在 `tests/predictor/`，缺 `torch_geometric` 依赖；2 个是 `TestExpandedTensorParallelPipeline`，放置夹具还是 schema v4，契约已是 v6。

## 五、问题与偏差说明

### 5.1 已知问题

| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | T7 未实施：厂商 750 MHz、W4A8 的 M1 与设备计数未到位 | 相位代价表、设备系数、泳道与报告 | 已关闭 | 2026-12-09 由我方在 `/data/fjg/ceva` 按 750 MHz 目标配置重编、重导、设备仿真并重跑，见模块文档 `vendor-hw-baseline-20261209.md` |
| K2 | 整机模板表 3 与表 10 仍保留旧时钟耦合 800×f/1250 与 480 GB/s 的历史数据 | 下一版报告生成时需按新基准重写 | 已关闭 | 报告 20261209 版的表 3 与表 10 由生成器按 750 MHz 锚点重写，耦合值 533.3、1,066.7、1,333.3 GB/s |
| K3 | 两份 skill 基准文件的硬件表与旧值清单一致，报表写法段按各自报告体裁不同 | 报告生成 | 已规避 | 共享值同源，差异仅在表 1/表 2 的改写指令 |
| K4 | `conf/sim.yaml` 的通用时钟仍是 0.63 ns | 非 CEVA 测试通道 | 已规避 | CEVA 五份配置显式 1.3333，通用通道不消费厂商相位表 |
| K5 | 1e 档案的激活与 KV 位宽保持 16 | 1e 分析路径 | 已规避 | 4e 与单核写 8；1e 不消费 W4A8 代价表 |
| K6 | 设备周期数有运行间波动，两档系数各只取自一次运行 | 系数精度约 2% 到 4% | 未关闭 | 多次运行取平均要改记录结构，本次不做；波动范围见模块文档 6.2 |
| K7 | lm_head 注册表文件头偏移 221 的一个字段随主频变化，含义未知 | 无功能影响，指令与权重负载一致 | 未关闭 | 列入厂商咨询 |
| K8 | INT4 196.608 TOPS 与 FP8 49.152 TFLOPS 两个峰值仍是假设 | 报告参数表 | 未关闭 | 报告里已标成待厂商书面确认 |
| K9 | 并行任务的两份文档 `request/design-vendor-unmapped-ops-cost-20261208.md` 仍按 1250 MHz、202.5 GB/s 写 | 那个任务实施前的验收数字 | 未关闭 | 不属于本次范围，没有改，已向用户说明 |
| K10 | genesim 全量回归有 11 个既有失败 | 与本次改动无关 | 未关闭 | 9 个缺 `torch_geometric`，2 个放置夹具是 schema v4 |
| K11 | 三份冒烟与探针配置不参与系数回填，仍带旧记录 | `phase_probe_8r`、`phase_smoke_*` 现在直接跑会被拒绝 | 已规避 | 回填脚本头注释写明冒烟配置不参与；要跑先手工回填 |
| K13 | `tests/test_strategy_sweep.py` 有两例在机器内存紧张、swap 用满时跑全量会偶发失败 | 全量回归的可信度 | 未关闭 | 源文件没有改动，内存空闲时全量全绿；机器内存紧时不要跑全量，或对失败例单独重跑再下结论 |
| K12 | 批量泳道重跑前不会清掉上一轮的调优日志 | 重跑批量泳道时可能被流水线拒绝 | 已关闭 | 本次 batch-2 因此失败一次，清掉日志后手工补跑成功；`run_tune` 已改成先清掉旧日志，见 I22 |

### 5.2 偏差说明

| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design 4.1 | 示例给出 4e 的 8192/2048 | 1e 档案写 32768/8192，保持每 SMPU 32K/8K | 1e 是一颗 32K 量产 Engine，每 SMPU 总量须与 4e 等价 | 是（需求 R2 的每 SMPU 总量） |
| design 4.3 | `--pp` 改为可选 | 同时新增 `--num-dpus`/`--num-stages`，保留 `--pp` 纯流水路径 | 32 核混合并行不能由 `--pp` 表达 | 是（设计 §4.4） |
| design 4.5 | 模板单元格直接改 | 先备份到 `/tmp`，再改表 1/表 2 与 RK1828 段落 | 二进制文件需要可回退 | 是（本次实施决策） |
| design 4.2 | CLI 默认 750 | 历史 1250 夹具用例显式传 1250 | 夹具是冻结的历史样例，生产默认仍 750 | 是（测试夹具） |
| design 4.6 | 在厂商工作区把 `frequencyOfNPM` 改成 750 | 在 `/data/fjg/ceva` 里另存一份目标配置副本，只改副本，原版包 `/home/jgfeng/ceva` 不动 | 用户要求原版包只读 | 是（用户指示） |
| design 4.6 | 一次 750 MHz 设备仿真推两个系数 | 跑两次：in256 包一次、混合包一次；两档系数都取自混合包那次 | decode 档的标定形状是 1024 槽，in256 包的 decode 图只有 256 槽 | 是（本次实施决策） |
| design 4.6 | 重跑 40 条泳道、B=32 一条与 32 核三条 | `all` 共 42 条：40 条里 pp1 的 B=64 按容量预期被拒、不进 `all`，加上 B=32、32 核三档与原先漏掉的 pp4 | HEAD 的 `all` 本来就没有 pp4 | 是（见 I16） |
| design 4.4 | 32 核沿用 64 核画像 | 新增 `ceva_32core_4e.json`，机器形状 4 设备 × 8 簇，白名单同步加形状 | 用户确认 32 核拓扑是 4 台 PIM 设备 × 每设备 8 簇 | 是（用户确认） |
| design 4.3 | `kv_bits` 作为参数传入，默认 16 | 编译期账本缺省取档案的 `ceva.kv_bits`；genesim 运行时的容量门禁也按 `ceva.kv_bits` 折算 KV 请求字节 | 容量门禁要跟着档案走，否则 pp1 的 B=32 仍被拒 | 是（本次实施决策） |
| design 4.6 | 时钟扫描沿用原有档位 | 改以 750 MHz 为锚，750 档换成 1250 档，耦合带宽按 800×f÷750 重算 | 750 MHz 与基线重合，再设一档没有信息量 | 是（见 I13） |
| 无 | — | 删除两个旧的并行脚本，并入 `run_phase_bench.sh` 的 `JOBS` 模式 | 三份脚本做同一件事 | 是（见 I12），副作用见 I22 |

## 六、后续与待确认事项

| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 厂商 750 MHz、W4A8 的 M1 重编 | 已关闭 | 2026-12-08 在 `/data/fjg/ceva` 按 750 目标配置重编 65 张图，分析器周期数与 1250 时相同 |
| Q2 | 750 MHz 设备仿真与 decode/prefill 系数重标 | 已关闭 | 两次设备仿真均 PASS；decode 0.57604、prefill 3.11400，已回填 |
| Q3 | 全部策略代价表重导与泳道重跑 | 已关闭 | 10 份代价表重导；`all` 42 条泳道重跑，结果见模块文档 6.4 |
| Q4 | 32 核三档实跑与报告表更新 | 已关闭 | 三档实测，报告 20261209 版新增固定 32 颗的对照表 |
| Q5 | FP8/INT4 倍率、KV scale 粒度、厂商 4×8192 与 TDF 的 FP16 冲突 | 部分关闭 | KV scale 粒度已核实为按张量（`updates_sf` 2 字节，单个 fp16 标量），W4A8 同时覆盖 prefill 与 decode 两张图已核实；FP8/INT4 倍率与 TDF 的 FP16 冲突仍待厂商 |
| Q6 | 设备运行目录与计数文件在 `/data2`，`/data/fjg/ceva/runs/` 下是软链；许可证服务是手工拉起的 | 未关闭 | 证据归档在 `/data2/jgfeng_data2/ywci/evidence-archive/20261209/`；机器重启后许可证服务要重新拉起 |

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |  
|---|---|---|  
| SMPU | CEVA 的执行单元，本文与单颗 DPU 同义 | 一 |  
| DPU | 模拟器的一个调度单元，对应一颗 SMPU | 一 |  
| Engine | SMPU 内部的计算引擎，当前为 4 个 | 一 |  
| MAC | 一次乘加运算，峰值按每次乘加两个操作折算 | 一 |  
| TFLOPS | 每秒万亿次浮点操作 | 一 |  
| TOPS | 每秒万亿次整数操作 | 一 |  
| W4A8 | 权重 4 位、激活 8 位的量化组合 | 一 |  
| KV cache | 推理时缓存的历史键值，避免重复计算 | 一 |  
| 相位代价表 | 厂商逐算子周期与字节的实测表，代码中称 sidecar | 一 |  
| 设备对齐系数 | 厂商设备仿真周期除以分析器周期的比值，用于修正相位代价表 | 一 |  
| M1 | 厂商 L2A 输出的配置与性能 JSON | 一 |  
| TDF | 厂商目标硬件描述文件 | 一 |  
| 编译点 | 厂商工具链导出周期时采用的硬件假设 | 一 |  
| 1e/4e | 单 Engine 与四 Engine 配置 | 一 |  
| roofline | 用算力上限与带宽上限估算性能下界的方法 | 一 |  
| TP | 张量并行，把一个矩阵切到多颗芯片 | 一 |  
| 流水长度 | 本文指流水并行级数 PP | 一 |  

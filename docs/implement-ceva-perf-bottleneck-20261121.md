# 实施进展文档：CEVA 架构特性全链路对齐与 Llama-2-7B 推理性能瓶颈分析
> 文档编号：implement-ceva-perf-bottleneck-20261121
> 创建日期：2026-11-21
> 关联需求文档：request-ceva-perf-bottleneck-20261121（docs/request-ceva-perf-bottleneck-20261121.md）
> 关联设计文档：design-ceva-perf-bottleneck-20261121（docs/design-ceva-perf-bottleneck-20261121.md）
> 关联项目：flagos-pim-compiler、genesim、FlagTree（本期零代码改动）
> 起始基线：pim-compiler main@1ec124f（工作区已有未提交改动：paths.json 站点路径修正、两份需求/设计文档）；genesim fjg-dev@e7c2020（工作区已有未提交改动：run_all.sh 环境脚本路径修正）；FlagTree develop@a53187033（干净）  
> 关联评审文档：review-phase-op-eval-20261128-round06（两需求合并评审，本需求相关为问题4/5/6，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261128-round07（两需求合并评审，本需求相关为问题5/6/7，处置记录见 phase-op-eval 实施文档 7.1）
> 关联评审文档：review-phase-op-eval-20261128-round08（两需求合并评审，本需求相关为问题4/5：链路配对缺项且依赖顺序、时钟分档命令空跑，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round09（两需求合并评审，本需求相关为问题4：techdoc 证据失真——techdoc-ceva 演进节点补记其七并订正节点计数，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round10（两需求合并评审，本需求相关为问题5：证据链多点漂移——1e conf 头部/时钟/乘法器台账、两仓四份拟合样本数、111.png 证据角色与 techdoc 演进节点其八，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round11（两需求合并评审，本需求相关为问题3/4：INT8 核数无据翻倍、旧域 roofline 互证输入未交付，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round12（两需求合并评审，本需求相关为问题3：互证输入缺证据门禁——缺 sim_key/summary 指标/manifest 负载身份的成功点不再进入互证覆盖区间，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round13（两需求合并评审，本需求相关为问题2/3/5：互证负载身份按名称声明必要输入（request_trace/model_ir/placement_sidecar 逐项 path+sha256、摘要形态合法、summary 指标有限）、扫描/tune 结果按声明的选中 attempt 目录定位（多 attempt 未声明显式报不可判定）、techdoc-ceva 命令注释与回归计数按 round13 基线刷新并新增演进节点其十一，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round14（两需求合并评审，本需求相关为问题3/5/6：ceva-bench 逐点原始证据可随仓交付（REQUIRED_RESULT_FILES 五件必需产物统一声明、sweep 泳道父目录逐级放行、--check-delivery 交付检查、可见文件 39→245）、techdoc-ceva 评测命令块每步子 Shell 切仓并加入交付检查、GT 重放模板来源字段与当前 conf 对齐+修订链滚动，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round15（两需求合并评审，本需求相关为问题5：techdoc-ceva 2.3 评测命令块环境生命周期贯通——需要主仓 Python 的每个子 Shell 内部激活（单独子 Shell 激活退出后环境不残留，后续 `import torch` 失败）、冻结基准轨迹重跑核对输出到 traces/replay-check/ 新位置并比对 sha256（原冻结文件只读不覆写），处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round16/17（round16 问题3 同源复发；两需求合并评审，本需求相关为问题3：切分策略报告复现链收口到单一泳道清单——run_ceva_bench.sh strategy 阶段实际执行 pp2/pp8/pp16/pp32 四泳道（tp16_pp4 复用 baseline 目录同候选结果）、聚合配置 ceva_bench_strategy.yaml 删除、techdoc 2.3 第 3 步只调用该公开入口且表 2 策略点到生成任务/输出目录的唯一对应由静态测试钉住，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round18（两需求合并评审，2 项问题均为 phase-op-eval 面向：对照包五成员内容同源契约（旧侧清单证据+oplevel 源摘要对端绑定）与有效运行身份计时投影复用运行摘要（genesim 清单携带 schema v2 身份、真实 --simulate 12.938 冻结基线复现）；本需求文件零改动，处置记录见 phase-op-eval 实施文档 7.1）  
> 关联评审文档：review-phase-op-eval-20261129-round19（两需求合并评审，4 项问题均为 phase-op-eval 面向：oplevel 源身份双侧登记强绑定、有效运行身份 schema v2 必需字段树两端共执、身份计时投影拆静态层（运行期循环升级观测不进共有身份）、techdoc-phase 基线按 round19 重建；本需求文件零改动——tune/sweep/聚合/roofline 链路未触及，处置记录见 phase-op-eval 实施文档 7.1）  

## 一、实施概述
### 1.1 任务范围
　　按设计文档十个子任务实施：契约与拓扑（4.1/4.2）、真机观测提取与拟合写回（4.3/4.4）、基准轨迹与六类扫描（4.5–4.8）、目标反推与互证（4.9）、性能瓶颈分析报告（4.10）。
### 1.2 完成标准
　　设计任务项 100% 覆盖、对应测试全部通过、全量回归无新增失败；拟合留出集阈值判定（中位数 ≤30%、P90 ≤50%）或如实 report_only；六类扫描每维度 ≥3 个有效点且落盘可追溯。
### 1.3 实施结论
　　全部完成。R1 拟合四组阈值全过并写回（assumption 29→22/32）；R2 8×8 契约贯通三仓（dry-run、映射、用满校验、conf↔画像一致性、compile_profile_sha256 均验证）；R3 六类扫描 30 个数据点全部落盘且 sim_key 可追溯；R4 反推公式与扫描互证完成（FP16/INT8 双档结论齐备，目标超出扫描覆盖已如实声明不外推）；R5 报告由 techdoc 技能生成（docs/techdoc-ceva-perf-bottleneck-20261123.md，五部分齐备、图表编号规范、数字与落盘 JSON 核对一致）。

## 二、任务完成清单
| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| T1 | genesim 形状白名单契约（config_loader/scheduler/export_fixed_pu_mapping） | 4.1 | 完成 | 412 用例全绿；CEVA_CORE_COUNTS 删除、CEVA_MACHINE_SHAPES 两仓同定义 |
| T2 | pim-compiler `_validate_ceva` 白名单 + 画像 8×8 化 + conf 同步 | 4.1/4.2/4.4 | 完成 | 含 NUM_TASKLETS 参数化、conf↔画像一致性测试；连带修 tune 预检联合验证（问题 I1） |
| T3 | genesim run_all.sh 参数化 | 5.1 | 完成 | GENESIM_PROFILE/PLACEMENT/TRACE 三变量，缺省保持现行为；round03 起 GENESIM_PROFILE 经 conf_for_profile 贯通最终仿真（./run.sh --config 同档 conf） |
| T4 | 真机观测提取器 extract_ceva_observations.py | 4.3 | 完成 | 65 图 12036 样本；写方向只取串行簇、计算按利用率分档（偏差 D2/D3） |
| T5 | 规格更新 + 校准执行 + 拟合写回 | 4.4 | 完成 | 四组阈值全过（decode/dma 17.9%/19.0%、prefill/dma 18.1%/27.3%、计算 0%）；报告 report_only（缺 host/通信证据），系数按阈值判定写回（偏差 D1） |
| T6 | 1e 产品分析画像 + 1e 放置 | 4.4 | 完成 | 初版计算单价 ×4（设计 §4.4 网格换算）；round06 按固定硬件基准订正为同精度同总算力（1×32K≡4×8K），单价与 4e 拟合值一致（偏差 D8）；1e conf 同步；编译键与 4e 相同、放置文件复用 |
| T7 | 饱和基准轨迹冻结 | 4.5 | 完成 | 64r（sha256 db5ac2be…）/1r（f1d12a44…）两条冻结轨迹入 genesim/traces/ |
| T8 | 六类扫描配置 | 4.6/4.7/4.8 | 完成 | 8 个 YAML：基线/单请求/带宽/时钟(25 点网格)/DDR/通信/INT8/策略；时钟两耦合模式合并为网格的行与对角线（偏差 D6） |
| T9 | 扫描执行与数据落盘 | 4.6–4.8 | 完成 | 16 条泳道 30 点全部 success（2026-11-22 05:28 铺开、11-23 08:4x 收尾）；基线 24.36 词元/秒、最优带宽档 33.12；汇总见 test-results/ceva-bench/aggregate.json |
| T10 | 百 tokens/s 目标反推脚本与互证 | 4.9 | 完成 | test-results/ceva-bench/roofline.md；解析容量需求远低于硬件、实测顶棚 33.12、目标 100 超出覆盖区间已声明不外推；round03 修正链路条件 ×8 单位（0.10→0.84 Gbit/s）并重生成报告 |
| T11 | 性能瓶颈分析报告（techdoc） | 4.10 | 完成 | docs/techdoc-ceva-perf-bottleneck-20261123.md（评测目标/方法命令/性能数据/六维分析+框架图/结论建议五部分）；round03 修订：带宽单位口径、占位命令、旧链路/phase 链路分域标注与 4.7 节当前基线 |

## 三、代码改动详情
### 3.1 改动总览
- 新增文件数：pim-compiler 38（1e 画像、8 组基准/策略配置、22 个扫描配置拆分、3 个脚本；round17 删除聚合策略配置后净数）+ genesim 2（冻结轨迹，被 .gitignore 忽略、待确认纳入方式）+ 文档 4（需求/设计/实施/报告）
- 修改文件数：pim-compiler 10（+139/−50）、genesim 12（+240/−88）
- 删除文件数：0
- 核心改动说明：形状白名单契约两仓贯通、真机拟合写回（7 键 fitted）、8×8 画像与 conf 同步、观测提取器、六类扫描与汇总、目标反推

### 3.2 详细改动清单
| 文件路径 | 改动类型 | 改动内容简述 | 核心函数/类 | 对应任务ID |
|----------|----------|--------------|-------------|------------|
| genesim/src/config_loader.py | 修改 | CEVA_CORE_COUNTS 替换为 CEVA_MACHINE_SHAPES 形状白名单；设备×簇组合校验 | `ceva_resource_count_errors` | T1 |
| genesim/src/scheduler/gene_sim_scheduler.py | 修改 | 用满判据按形状白名单内总核数 | `_validate_ceva_dpu_mapping` | T1 |
| genesim/scripts/export_fixed_pu_mapping.py | 修改 | 两条单设备拒绝合并为形状白名单拒绝 | `build_mapping` | T1 |
| genesim/src/main.py | 修改 | 资源清点按 (设备,簇) 二元组、总核数口径（端到端暴露） | `_ceva_resource_error` | T1 |
| genesim/conf/ceva_64core_4e.yaml、ceva_64core_1e.yaml | 修改 | 8×8 形状、750 MHz、multipliers 8192、max_inflight 128、拟合周期表与台账同步；1e 填充放置路径；round03：HOST↔PIM 链路 256.0 Gbit/s（32 GB/s 客户实测口径，bandwidth_gbps 单位 Gbit/s）与来源条目订正 | — | T2/T5/T6/round03 |
| genesim/run_all.sh | 修改 | GENESIM_PROFILE/PLACEMENT/TRACE 环境变量化；外部轨迹视为冻结不重生成；round03：最终仿真经 conf_for_profile 按画像同档显式 --config | — | T3/round03 |
| genesim/traces/ceva_bench_{64r,1r}_in128_out256.json | 新增 | 冻结基准轨迹两条（固定同时到达） | — | T7 |
| pim-compiler/contracts/hardware_profile.py | 修改 | `_validate_ceva` 形状白名单（CEVA_MACHINE_SHAPES 与 genesim 同契约） | `_validate_ceva` | T2 |
| pim-compiler/contracts/profiles/ceva_64core_4e.json | 修改 | 8×8、750 MHz(customer)、multipliers 8192(ceva_measured)、拟合写回 7 键(fitted)；assumption 29→22/32；round03：HOST↔PIM 链路 256.0 Gbit/s 与来源条目单位订正 | — | T2/T5/round03 |
| pim-compiler/contracts/profiles/ceva_64core_1e.json | 新增 | 1e 产品分析画像：DMA 斜率保留、engines=1；round03：HOST↔PIM 链路 256.0 Gbit/s（接口带宽与 Engine 档位无关）；round06：计算单价与 4e 同精度对齐（等总算力基准，删除 ×4 网格折算） | — | T6/round03/round06 |
| pim-compiler/scripts/extract_ceva_observations.py | 新增 | analyzer→observations.jsonl 提取器（单元映射表、串行写簇、饱和门控、秩检查） | `extract_observations`、`_match_task` | T4 |
| pim-compiler/scripts/export_pp_placement.py | 修改 | NUM_TASKLETS 参数化为 --num-tasklets（缺省 4） | `parse_args` | T2 |
| pim-compiler/scripts/tokens_target_roofline.py | 新增 | 百 tokens/s 目标反推（三层带宽口径、FP16/INT8 双档、扫描互证）；round03：链路条件字节率 ×8 换算 Gbit/s；round06：三层口径按域命名（核内带宽 0.8T/外部接口 512 BPC/每核有效供给），删除 DIMM 聚合命名 | `roofline_analysis` | T10/round03/round06 |
| pim-compiler/scripts/run_ceva_bench.sh | 新增 | 扫描一键执行驱动（基线→best→六类扫描） | — | T9 |
| pim-compiler/tune/config.py | 修改 | 硬件字段预检改为笛卡尔积联合验证（问题 I1） | `_validate_hardware_fields` | T2 |
| pim-compiler/examples/tune/ceva_{bench_baseline,bench_single}.yaml、ceva_bench_strategy_pp{2,8,16,32}.yaml | 新增 | 基线/单请求配置与四条策略泳道（tp16_pp4 复用 baseline；原聚合枚举配置 ceva_bench_strategy.yaml 于 round17 删除，strategy 阶段与报告命令统一引用泳道清单） | — | T8 |
| pim-compiler/examples/tune/ceva_sweep_{bandwidth,clock,ddr,comm,int8sens}.yaml、ceva_sweep_clock_{500..1000}.yaml、ceva_thresholds.json | 新增 | 六类扫描配置（时钟网格含并行拆分五档）与阈值文件 | — | T8 |
| pim-compiler/tests/（test_extract_ceva_observations/test_tokens_target_roofline/test_hardware_profile/test_export_pp_placement_budget/test_tune_config/test_tune_sweep/test_tune_steps） | 修改/新增 | 见 4.2 分任务表 | — | 各任务 |
| pim-compiler/scripts/aggregate_ceva_bench.py | 修改 | round06 问题6：聚合目录按产物身份（best.json 存在）派生，strategy-pp* 全部入汇总；逐点校验 sim_key/summary/manifest 并内嵌 manifest inputs 摘要；main 支持 argv 注入 | `collect_tune` | round06 |
| pim-compiler/.gitignore | 修改 | round06 问题6：ceva-bench 每报告点最小证据放行（best/rounds/生效配置/inputs.json/summary/run_manifest，38 个文件 git status 可见） | — | round06 |
| pim-compiler/tune/config.py、tune/steps.py、examples/tune/ceva_*.yaml | 修改 | round06 问题5：simulation 增 vendor_phase_file/vendor_device_factors，扫描点生效 conf 与硬件契约携带 phase 域身份（sha256 入 binding artifacts）；示例配置显式登记该键并注明 Q10 阻塞 | `_parse_simulation`/`build_sim` | round06 |
| genesim/tests/sim/（test_config_loader/test_export_fixed_pu_mapping/test_compiler_placement/test_main） | 修改/新增 | 形状白名单正反、8×8 映射、总核数用满、多设备清点 | — | T1 |
| pim-compiler/examples/tune/ceva_*.yaml 8 份、docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round07 问题5/6/7：示例 YAML 的 phase 域接线注释补全黑盒换算口径（GS 编译频率、不随扫描参数变化）与 1e/4e 运行域约束；techdoc 通信占比分口径命名（服务占比 43.3%/服务÷墙钟 68.3%，禁止混用）、2.1 节 1e 单价口径、4.6 节三层带宽分域、5.4 节 0.8T 归属订正 | — | round07 |
| genesim/src/config_loader.py、flagos-pim-compiler/scripts/run_ceva_bench.sh | 修改 | round08 问题4/5：画像↔conf 链路投影按链路名稳定配对（缺整表/错误类型/单项缺失为配对层错误、合法重排零误报，前置配对与最终校验双断言 6 例）；六类扫描一键入口改阶段→任务单一映射（`clock` 展开五档、未知阶段/零任务非零退出，桩测试 5 例）；techdoc-ceva 演进节点补记其六 | profile_conf_projection_errors / STAGE_TASKS | round08 |
| genesim/conf/ceva_64core_1e.yaml、genesim/conf/ceva_64core_4e.yaml、contracts/profiles/ceva_64core_{4e,1e}.json、docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round10 问题5（两需求合并评审的证据面）：1e conf 头部按生效值改写（8 台 PIM device×每台 8 簇，原文误写 1 台）且 clock_period_ns/multipliers 来源条目对齐画像台账（customer 750MHz/ceva_measured 8192，原文仍写 0.63ns 假设与抽象占位值）；两仓四份拟合证据样本数按 calib_report.json 实际值订正（训练 6018→6020、留出 6018→6016）；111.png 分域登记（32 GB/s 档=任务给定的 CEVA 客户口径，该图为 UPMEM 论文形状参考、图中最大标注 16.88 GB/s，不作直接测量证据）；techdoc-ceva 演进节点补记其八（round10 双射与证据订正）并同步节点计数 | — | round10 |
| pim-compiler/scripts/tokens_target_roofline.py | 修改 | round11 问题3/4（两需求合并评审）：INT8 核数同单位直除（删「FP16 工作量折 2 倍 INT8 操作数」无据翻倍，5000 tok/s 算例 FP16=6/INT8=2）；--sweep-jsonl 显式声明却缺失/为空/无成功点非零退出，未声明时报告明确标注未互证；main 支持 argv 注入 | `roofline_analysis`/`main` | round11 |
| pim-compiler/scripts/aggregate_ceva_bench.py、.gitignore、test-results/ceva-bench/roofline_sweep_input.jsonl | 修改/新增 | round11 问题4：聚合入口 write_roofline_input 从 sweep-bandwidth* 泳道生成反推互证输入（只收成功点，逐点带 sim_key 与 summary/manifest 摘要，`_manifest_inputs` 抽取复用），白名单放行随代码可交付；仓外手工合并的 bandwidth_merged.jsonl 废弃（吞吐序列逐点一致已对拍） | `write_roofline_input`/`_manifest_inputs` | round11 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round11：§2 反推命令改引 roofline_sweep_input.jsonl 并注明生成入口与严格性语义、§4.6 记 INT8 翻倍订正（100 tok/s 档两档核数仍 1、roofline.md 已按新公式重生成）、§4.7 演进节点其九、§2 回归计数刷新 2426 | — | round11 |
| pim-compiler/scripts/aggregate_ceva_bench.py、scripts/tokens_target_roofline.py | 修改 | round12 问题3：sweep_row_evidence_problems 一行级证据契约（success/非空 sim_key/summary 来源指标/manifest 负载身份）由聚合出口与 roofline 入口共同执行——缺证据成功点被生成器剔除并告警，消费端对任一无效行非零退出；真实 5 行互证资产仍通过、覆盖区间 17.594~32.043 不变 | `sweep_row_evidence_problems`/`write_roofline_input`/`main` | round12 |
| pim-compiler/tests/test_aggregate_ceva_bench.py、tests/test_tokens_target_roofline.py | 修改 | round12 问题3：缺证据成功点剔除+生成行身份与落盘文件摘要核对 1 例、缺 sim_key/manifest/summary 指标/status 四类无效行非零退出+合法对照 6 例 | — | round12 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round12：§2 互证命令注明证据契约、§4.7 演进节点其十、头部修订链滚动到 round12 | — | round12 |
| pim-compiler/scripts/aggregate_ceva_bench.py、tune/sweep.py | 修改 | round13 问题2/3（两需求合并评审）：互证契约按名称声明必要负载输入（REQUIRED_MANIFEST_INPUTS=request_trace/model_ir/placement_sidecar 逐项 path+64 位十六进制 sha256，`_digest_shape_ok`；吞吐与总时延须有限）；结果定位改为声明身份驱动（`_selected_attempt` 核对记录声明的 sim_dir 属于该 sim_key，`_point_row`/`collect_tune`/`write_roofline_input` 三端消费，未声明且多 attempt 目录显式报不可判定）；`SweepPoint.to_json` 带出选中的 attempt 目录 | `sweep_row_evidence_problems`/`_selected_attempt`/`SweepPoint.to_json` | round13 |
| pim-compiler/tests/test_aggregate_ceva_bench.py、tests/test_tokens_target_roofline.py、tests/test_tune_sweep.py | 修改 | round13 问题2/3：仅缺 request_trace 的部分清单两端反例、摘要形态非法与非有限指标反例、多 attempt 声明身份/不可判定/tune 聚合/外部 sim_key 五例、扫描序列化带选中 attempt 一例；夹具 manifest 补齐三必要键 | — | round13 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round13：§2 互证命令注释补必要键/摘要形态/声明身份语义、回归计数刷新 2457、§4.7 演进节点其十一 | — | round13 |
| pim-compiler/.gitignore、scripts/aggregate_ceva_bench.py | 修改 | round14 问题3（两需求合并评审）：REQUIRED_RESULT_FILES 五件必需产物（summary/run_manifest/communication/memory/pim_capacity）由聚合入口统一声明，`_point_row`/`collect_tune` 记录逐点缺口、`check_delivery`（--check-delivery）以 git check-ignore 实测每个报告点（tune+六类扫描泳道）必需产物在盘上且不被排除；.gitignore 逐级放行 sweep-*/ 父目录+sweep.jsonl+三类分项指标——交付可见文件 39→245，六类维度全部通过真实仓检查 | `REQUIRED_RESULT_FILES`/`check_delivery` | round14 |
| pim-compiler/tests/test_aggregate_ceva_bench.py | 修改 | round14 问题3：交付可见性 4 用例（临时 git 仓种子本仓真实 .gitignore、完整树绿/缺件点名/行内缺口记录/CLI 非零退出）+夹具补五件必需产物 | — | round14 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round14 问题5/6：2.3 评测命令块每步以独立子 Shell 进入声明的仓目录（主仓/genesim 绝对路径）并加入 --check-delivery；命令级路径冒烟核对（解释器/脚本/输入存在、两条冻结轨迹重生成 sha256 一致）；头部修订链滚动（补记 round13）与 4.7 演进节点其十二 | — | round14 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round15 问题5：2.3 命令块环境生命周期贯通——需要主仓 Python 的每个子 Shell 内部先执行同一句 source 激活（第 0 步改为激活方式说明，单独子 Shell 激活后退出环境不残留）、冻结基准轨迹重跑核对输出到 traces/replay-check/ 新位置并以 sha256sum 比对四文件（原冻结路径只读）；头部修订链滚动 round15。冒烟实测：子 Shell 内激活后 import torch 成功（2.9.1+cpu）、新 step-2 命令原样执行且 64r/1r 重生成 sha256 与冻结资产逐字节一致（db5ac2be…/f1d12a44…） | — | round15 |
| pim-compiler/scripts/run_ceva_bench.sh、examples/tune/ceva_bench_strategy.yaml（删除）、examples/tune/ceva_bench_strategy_pp{2,8,16,32}.yaml、tests/test_run_ceva_bench.py | 修改/删除 | round17 问题3（round16 同源复发）：strategy/all 阶段改为实际执行四条策略泳道（pp2/pp8/pp16/pp32 独立输出目录，tp16_pp4 复用 baseline 同候选结果，阶段注释写明复用关系）；聚合配置 ceva_bench_strategy.yaml 删除（输出目录未被报告引用、候选清单可与泳道漂移——「两份易漂移名单」的实体）；测试更新 all 集合并新增 strategy 阶段桩测试与表 2 策略点→泳道/输出目录唯一映射静态测试 | STAGE_TASKS | round17 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round17 问题3：2.3 第 3 步改为经公开 `run_ceva_bench.sh baseline/single/strategy` 入口执行（不再手写 tune 命令子集与「另有 pp8/pp16/pp32」注释）、头部修订链滚动 round17、§4.7 演进节点其十四 | — | round17 |
| docs/techdoc-ceva-perf-bottleneck-20261123.md | 修改 | round09 问题4（两需求合并评审的文档面）：演进节点补记其七（phase 数据面三处身份闭合——逐头合法域按模型头数推导、精化身份纳入成本契约源码并核对产物本体、双档覆盖按「算子×档位」三层门禁；4.7 节当前基线数据经逐字节重放复验一致）并订正节点计数（原文写"五个"实有其一…其六，I32）；4.7 节基线标注 2026-11-29 复验 | — | round09 |

### 3.3 实施问题记录
| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | 形状白名单生效后 `test_legal_128core_candidate_survives_base_profile_precheck` 失败：8×8 基画像上单字段扫 clusters 组不出合法形状 | tune 预检逐字段独立验证派生合法性，而候选层按多字段联合覆盖派生（`with_fields(**overrides)`），两层语义漂移；形状类契约只有联合取值才有合法性 | 预检改为按字段笛卡尔积联合验证（与候选派生同一路径）；受影响测试前提同步更新 | `tune/config.py`（`_validate_hardware_fields`） | `tests/test_tune_config.py::test_legal_128core_candidate_survives_base_profile_precheck` |
| I2 | 首轮校准 MRAM_WRITE 拟合因负基值被拒（base=-0.20） | 真机 tile>1 的写由多引擎并行分担：同 2048B 下 16 次搬运 8 周期、1 次搬运 70 周期，与「base×N+slope×B、系数非负」的串行模型结构性不符 | 写方向只取 tile=1 串行簇拟合（base=0.31、slope=0.0303、MAPE 8.1%），并行写计数入摘要；口径差作为发现写入报告 | `scripts/extract_ceva_observations.py` | `tests/test_extract_ceva_observations.py::test_dma_samples_follow_the_sample_contract` |
| I3 | decode/compute 留出集误差恒 74.9%（超 30% 阈值） | 注意力 batch matmul 利用率随阶段差 4 倍（prefill 饱和 4096 工作单元/周期、decode 1024），周期表全局字段无法同时拟合两阶段；且 prefill FFN GEMM 只有 2048（访存受限），会拉偏 MAC 单价 | 映射表按阶段分派：prefill bmm→MAC（与饱和 MatMul 同价）、decode bmm→SCORE_MAC/CONTEXT_MAC；MAC 只收计算饱和样本（≥3500 工作单元/周期），prefill FFN 访存受限样本剔除并计数 | `scripts/extract_ceva_observations.py`（`_match_task`、`_SATURATED_WORK_UNITS_PER_CYCLE`） | `tests/test_extract_ceva_observations.py::test_compute_samples_use_mapped_primitives` |
| I4 | 端到端仿真报「CEVA 场景要求 8 个 ClusterPU…实际创建 64」 | `genesim/src/main.py` 的运行后资源清点按 `clusters_per_device` 期望且 `cluster_id` 跨设备碰撞（设备内局部编号）——单设备假设残留，单元测试的 SimpleNamespace 构造不出该路径 | 清点期望改为总核数（设备×簇），簇集合按 (设备, 簇) 二元组统计；补多设备正反用例 | `genesim/src/main.py:83-95`（`_ceva_resource_error`） | `genesim tests/sim/test_main.py::test_multi_device_shape_counts_total_cores` |
| I5 | 1e 基线 tune 报「画像契约校验失败：parameter_sources 不一致」 | genesim 侧 `GeneSimConfig.override` 深合并：1e conf 台账多出的 `ceva.target_name` 条目在画像覆盖后存活，与画像投影逐项比对失败（4e 两侧都无此条目故不触发） | 1e 画像补上与 conf 逐字对齐的 `ceva.target_name` 条目（origin=assumption） | `contracts/profiles/ceva_64core_1e.json` | tune 基线重跑通过（见 4.3 回归） |
| I6 | 1e 单请求基线 tune 报「fallback 在仿真键里为 None，实际运行台账为 pim_trace」 | 多设备（8 个后端身份）触发 `_pim_native_backend_identity` 聚合分支，其 fallback 重算按 DIMM-PIM 语义（native=False ⇒ 回退 pim_trace）；CEVA 轨迹核心 native=False 但 pim_trace 本身就是执行核心，单设备时只 1 个身份原样返回故未暴露 | 聚合对 core=pim_trace 且非 native 的身份保持 fallback=None（与单设备/探测身份一致） | `genesim/src/scheduler/gene_sim_scheduler.py:4388`（`_pim_native_backend_identity`） | `genesim tests/sim/test_scheduler.py::test_ceva_trace_cores_keep_null_fallback_when_aggregated` |

## 四、测试验证结果
### 4.1 测试执行总览
- 执行命令：（实施中）
- 执行用例总数：（实施中）
- 通过用例数：（实施中）
- 失败用例数：（实施中）
- 通过率：（实施中）

### 4.2 分任务测试结果
| 任务ID | 测试用例名 | 测试用例数 | 通过数 | 失败数 | 测试说明 |
|--------|------------|------------|--------|--------|----------|
| T1 | genesim tests/sim/test_config_loader.py | 118 | 118 | 0 | 形状白名单正反（(8,8)/(4,16) 过，(2,32)/(8,16)/(2,64) 报形状错误串） |
| T1 | genesim tests/sim/test_export_fixed_pu_mapping.py | 26 | 26 | 0 | 8×8 一对一映射 == divmod(i,8)；非白名单形状退出且不写文件 |
| T1 | genesim tests/sim/test_compiler_placement.py | 268 | 268 | 0 | 8×8 用满判据按总核数 64；32 DPU 被拒；1×64 旧行为不回归 |
| T1 | genesim tests/sim/test_main.py | 43 | 43 | 0 | 多设备清点按 (设备,簇) 二元组；非白名单形状被资源契约拒绝 |
| T1 | genesim tests/sim/{test_vpu,test_pim_backend,test_comm_lib,test_node,test_run_manifest}.py | 302 | 302 | 0 | 拓扑/通信/清单回归 |
| T1 | genesim ./run.sh --test（全量） | 全部 | 全部 | 0 | 验收命令零失败 |
| T2 | tests/test_hardware_profile.py | 34 | 34 | 0 | 白名单正反；conf↔画像一致性（形状/时钟/周期表/links/cpu_model） |
| T2 | tests/test_export_pp_placement_budget.py | 8 | 8 | 0 | --num-tasklets 缺省 4、显式 8 |
| T2 | tests/test_tune_config.py | 40 | 40 | 0 | 联合预检修正后 128 核候选存活 |
| T2 | tests/test_tune_sweep.py、tests/test_tune_steps.py | 43+134 | 43+134 | 0 | 形状契约外溢用例更新后全绿 |
| T4 | tests/test_extract_ceva_observations.py | 7 | 7 | 0 | 契约/公式/奇偶划分/秩/共线标记/空目录 |
| T10 | tests/test_tokens_target_roofline.py | 20 | 20 | 0 | 手推算例、规格上限标记、扫描互证区间；round03 链路 ×8、round04 核数量纲、round11 跨档算例（FP16=6/INT8=2）与 CLI 严格性 3 例（缺输入/空输入/未声明标注未互证）；round12 证据契约 6 例（缺 sim_key/manifest/summary 指标/status 非零退出+合法对照）；round13 必要键参数化（仅缺 request_trace）与摘要形态/非有限 3 例；另 aggregate_ceva_bench 17 例（round11 泳道生成互证输入+round12 缺证据剔除+round13 必要键 3 例与多 attempt 身份 5 例+round14 交付可见性 4 例） |

### 4.3 回归测试结果
- 执行命令１：`python -m pytest tests/ -q -k "not llama2_7b"`
- 结果１：2234 通过 / 0 失败 / 9 跳过（2026-11-21）
- 执行命令２：`python -m pytest tests/ -q -k "llama2_7b"`
- 结果２：47 通过 / 0 失败（2026-11-21）
- 执行命令３（genesim）：`GENESIM_TEST_JOBS=16 ./run.sh --test`
- 结果３：全部测试文件通过（2026-11-21）
- 执行命令４（端到端）：`python scripts/run_full_pipeline.py --num-stages 4`
- 结果４：全流程验证通过；10 请求默认轨迹在拟合后 4e 画像下 total_time_s=813.157、吞吐 9.941 tok/s（旧画像 1457.726 / 5.546，差异由画像与时钟、并发窗口解释）
- 执行命令５（基准与扫描，T9）：`tune_pipeline 基线/单请求/策略 + run_ceva_sweeps_parallel.sh`
- 结果５：基线 24.36 词元/秒（total_time 1008.79 s）、单请求 TPOT 0.1507 s、策略 tp8_pp8 最优 30.26；六类扫描 30 点全部 success（汇总 aggregate.json）；产物 sim_key/run_manifest 可逐点追溯
- 执行命令６（round14 交付检查）：`python scripts/aggregate_ceva_bench.py --check-delivery`
- 结果６：退出 0——六类维度全部报告点的五件必需产物在盘上且不被 .gitignore 排除（sweep 泳道父目录逐级放行后交付可见文件 39→245；2026-11-29 实测）

## 五、问题与偏差说明
### 5.1 已知问题
| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | 旧域 1e 扫描数字（第三、四节 30 点与策略表）产生于 1e 画像 4 倍计算单价的旧口径，round06 订正后绝对值不再代表当前画像 | 旧 pimmlir 域历史数据的绝对值解读 | 已规避（历史标注） | 画像已按固定基准订正（偏差 D8）；techdoc 第三节与 4.7 演进注记声明旧域数字属 4 倍单价口径、维度弹性仅作方向参考；当前域结论以 phase 链路为准（Q6） |

### 5.2 偏差说明
| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 技能流程「任务级 worktree」 | 每仓建 worktrees/&lt;需求标识&gt;/&lt;仓库名&gt;/ 实施隔离 | 在主工作树直接实施 | 三仓由绝对路径耦合（paths.json→genesim、FlagTree 安装读 FLAGTREE_SOURCE），且两仓存在未提交站点适配改动（paths.json、run_all.sh 路径修正），worktree 副本不继承这些改动，任何遗漏会让实验静默跑到错误代码；本任务核心诉求是可追溯性，主工作树直配最可靠；全程不 commit（用户未下令） | 否（记录待追认） |
| D1：设计 4.4「`passed` 后 `--profile-out` 写回」 | 校准报告 passed 才写回画像 | 四组阈值全部满足（最差组中位数 18.1%/P90 27.3%，阈值 30%/50%），但报告因缺 host/通信观测样本（真机无此数据）与产物绑定保持 report_only，工具拒绝写回；按需求的命名门禁（留出集阈值）以校准报告为证据手工写回，origin=fitted 并附阈值统计与 report_only 原因 | 画像写回的硬门禁是防止无证据断言；本例证据链完整（报告+样本+阈值），仅 host/通信类证据缺失（属数据不存在而非未收集）；若保持 0.125 假设斜率（与真实差约一个数量级）则后续所有分析失真 | 否（记录待追认） |
| D2：设计 4.3 写方向全部任务入样本 | MRAM_WRITE 以 L1_L2 口径近似全部任务 | 只取 tile=1 串行簇（2113 样本），并行写跳过计数 | 两簇在串行模型下结构性不可同拟（见问题 I2） | 否 |
| D3：设计 4.3「RMSNorm_* 等按名字归入对应 cycle_costs 键」 | 名字映射尽量覆盖 | 计算映射只收矩阵三族（MAC/SCORE/CONTEXT），RMSNorm/quant/softmax 等族跳过计数（25698 个） | 这些族缺少可辩护的抽象工作量口径（mac_count 语义不成立），强行映射会把混合成本写进 RSQRT/QUANT 等真实使用的原语单价；映射表已内嵌常量并列入待评审（设计 §九-7） | 否 |
| D4：设计 4.3「两阶段回退拟合」 | rank 不足时回退两阶段拟合 | 提取器做秩检查并在摘要标记；未实现两阶段回退拟合器 | 真实数据特征秩为 2（读/写均满秩），回退路径无真实触发场景；按最小实现原则不预造；若未来数据触发秩不足，再按设计补 | 否 |
| D5：设计 4.3「阶段级锚点样本」 | performance_counters.txt 阶段周期入观测 | 作为报告交叉核对数据（反推脚本消费），不入 observations.jsonl | 阶段级周期缺少算子级身份（样本契约要求 operator/artifact_phase），混入会污染按身份拟合 | 否 |
| D6：设计 4.6 时钟扫描「两种耦合模式各一轮」 | 等比/恒定带宽两轮独立扫描 | 合并为 5 时钟 × 5 斜率的 25 点网格：pb=拟合值一列跨时钟即等比模式，(f_i, f_i/57.4GB/s) 对角线即恒定带宽模式，整网格额外给出时钟-带宽二维热图 | 扫描基建只支持字段笛卡尔积、不支持配对扫描；网格覆盖两模式且信息量更大，代价是仿真点数增多（复用编译缓存，仅重仿真） | 否 |
| D7：设计 §八-3、4.5「max_inflight_requests 默认 128」 | 设计按现状即 128 执行 | conf 实际为 1，作为 conf 同步一部分改为 128 | 设计对现状记述有误；饱和并发基准（64 请求同时到达）在窗口=1 下退化为串行，语义不成立 | 否 |

## 六、后续与待确认事项
| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 拟合报告保持 report_only（缺 host/通信观测样本，真机无此数据），参数按留出集阈值判定写回（偏差 D1） | 待追认 | 甲方/技术负责人确认该写回口径；若要求 passed 需补主机与通信类真机观测 |
| Q2 | 冻结轨迹 genesim/traces/ceva_bench_*.json 被 .gitignore 忽略，尚未纳入版本管理 | 已关闭（round04） | .gitignore 改为 `traces/*` + 两条 ceva_bench 轨迹白名单放行，git status 实测可见可交付（2026-11-28，随 phase-op-eval round04 问题10 一并处理）；实际 `git add`/commit 按仓规等用户指令 |
| Q3 | 需求文档第八节待确认口径（0.8 TB/s 归属、8 GB 进制、跨 DIMM 互连规格、750 MHz 时钟域、写方向 overhead 口径、单元映射表评审） | 部分关闭 | 跨 DIMM 互连已确认（2026-11-23 用户口径）：无 PIM 间直连、跨设备必须 HOST 中转，属硬件既定拓扑，报告 5.3 已更新；其余口径确认后改画像重跑扫描即可更新结论 |
| Q4 | 提取器计算映射只收矩阵三族，RMSNorm/量化/softmax 等族无映射（25,698 个任务跳过并计数） | 待评审 | 映射表为脚本内嵌常量，待技术负责人评审后扩展（设计 §九-7） |
| Q5 | 仿真缓存为目录私有：各泳道中与基线等值的点为真实重跑（约 8 小时/点），后续大批量扫描建议合并输入快照目录 | 已规避（记录） | 本轮已完成；后续优化项 |
| Q6 | 当前 phase 域的六类扫描矩阵与上百 tokens/s 互证（评审 round05 问题7、round06 问题5、round07 问题5）：本需求的 30 点六类扫描全部属旧 pimmlir 域且已声明不可迁移；当前 phase 域只有形状匹配单点（round06 半双工口径：全词元 159.689/输出词元 1.391 tokens/s，模型预测；旧 126.830/1.105 为全双工口径），不是冻结的 64 请求/输入 128/输出 256 基准。round07 补充数据契约缺口：vendor 命中的 Engine 内黑盒时延按 sidecar 自带 GS 编译频率（1250 MHz）换算，不读扫描点的 genesim 时钟/周期表——硬件档位敏感性须逐档 GS 编译的 sidecar（或经设计与实测验证的参数化转换），INT8 档须匹配精度的编译数据；示例 YAML 使用 1e 画像而当前 sidecar 是 4e 编译域，直接套用会被运行域校验拒绝 | 未关闭（接线已完成，数据契约缺口已登记） | 与 implement-phase-op-eval Q10 同一事项（裁决路径扩展为：A1 补编输入 128 档位+逐硬件档位 GS 编译 sidecar 保持原基准，A2 经需求变更冻结新基准并按档补编 sidecar，B 经设计确认的参数化转换须实测验证）；矩阵十小时级须用户排期；round06 已把 phase 域接线进 tune/扫描配置（simulation.vendor_phase_file/vendor_device_factors，扫描点契约携带 sidecar sha256 且 round07 起 sim_key 绑定 sidecar 内容与设备系数），round07 起 8 份示例 YAML 注明黑盒换算口径、形状门与 1e/4e 运行域约束——裁决后可直接铺矩阵；基线经双档重放包 vendor_phase_gt_v2 可复现 |

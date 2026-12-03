# 实施进展文档：多 batch「真支持」证据级审计
> 文档编号：implement-multi-batch-audit-20261125  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-multi-batch-audit-20261125.md  
> 关联设计文档：docs/design-multi-batch-audit-20261125.md  
> 关联项目：flagos-pim-compiler（审计主体）、genesim（被审计仓）  
> 起始基线：直连原仓（flow W0 决策，未建 worktree）；flagos-pim-compiler pengcheng@405a06481ff6、genesim pengcheng@766e5256b78c、flagOS-installers pengcheng@33b677563cd5；编译器仓开工时未提交改动仅限审计流程文档（decisions.tsv、docs/arena/、request/design/flow-state/progress 五项），genesim 与 installers 干净

## 一、实施概述
### 1.1 任务范围
　　本任务为 S3 实施阶段：「实现」=按设计 DAG 执行实验 E1–E7 并撰写审计文档 `docs/review-multi-batch-20261124-round01.md`，不是写功能代码。TDD 纪律映射为「先写判据（期望 diff 到什么/手算值是多少）再跑实验，判据落文档」；严禁实现新功能；探针对仓内代码的最小改动逐条记录文件与回滚方式（`test-results/multi-batch-audit-20261125/probes/spikes.md`——全部为审计根内副本与进程级环境变量，产品源码零改动）。

### 1.2 完成标准
- 设计文档任务项 100% 覆盖：T0–T15 全部执行（T6b 管线臂按时间盒完成，无降级）。  
- 审计文档存在且含 7 子问题×7 阶段结论矩阵、每格证据块、严重问题清单、修复点推荐。  
- E1–E7 全部真实执行且产物落本轮专有根目录 `test-results/multi-batch-audit-20261125/`。  
- 反向验收机器门禁 `gate_report.json` 为 `ok: true`（failures=[]）；收尾抽查 E1 diff 与 E5 手算对拍各一次（重放逐字节一致）。  
- 环境未破坏：快速子集 32 passed 无新增失败；genesim 五个自检目标全过；CLAUDE.md 零改动；零 git commit。

### 1.3 实施结论
　　全部完成。E1–E7 全部真实执行（B=1/B=4 各至少一次不带 `--skip-simulation` 的真仿真：等效链路 chain_b1/chain_b4 与管线载体 mb01b1/mb01b4）；预注册判据冻结后零修改；49 格矩阵（支持 19 / 部分支持 12 / 不支持或假支持 18）；严重问题 10 条（P0×3、P1×4、P2×3）全部附最小复现；修复点推荐 7 条（推荐 sidecar 路线）；反向验收门禁 ok=true；两仓回归全绿无新增失败。审计核心发现：跨仓 sidecar/IR 不含 B（编译内存计划与仿真 B 静默错配）、张量 batch 维（A 轴）结构性恒 1、`prefill_decode_overlap` 死旋钮、KV 自动定容静默封顶无告警、全链路测试 0 例。

## 二、任务完成清单
| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| T0 | S2 截断合成稿补全（§4.7–§七） | 设计文档全文 | 已完成 | 从 base 候选稿移植，见偏差 D1 |
| T1 | 基线与产物根目录 | §4.1 | 已完成 | meta/baseline.json（gpu_available=false） |
| T2 | E6 静态扫描与跨仓接口对查 | §4.8 | 已完成 | static_hits.json（170 命中）+ interface_table.md |
| T3 | E7 测试覆盖盘点 | §4.9 | 已完成 | 32 例收集、全链路 0 例、单模块 30、词面 9 |
| T4 | 预注册判据冻结 | §4.2 | 已完成 | prereg.md + sha256=1be83401… |
| T5 | E1 预检轨+编译层 B 扫描 | §4.3 第 0/1 步 | 已完成 | B∈{1,2,4} 公式逐字节过；超容两形态；PC1 过 |
| T6 | E1/E3 等效链路真仿真 | §4.3 第 2 步 | 已完成 | 三臂+串行臂+3×重复（median T1=1.9676/T4=2.0336，range=0） |
| T6b | E1 管线载体真仿真臂 | §4.3 第 3 步 | 已完成 | mb01b1/mb01b4 全量真跑 + PC2；oplevel 档（无 GPU） |
| T7 | E2 数值对拍 | §4.4 | 已完成 | 24 passed 217.48s，token 逐字一致 |
| T8 | E3 时间线定档 | §4.5 | 已完成 | T4/T1=1.0335 并发档；三臂隔离+物理界+下界 |
| T9 | E4 旋钮矩阵 | §4.6 | 已完成 | 两层矩阵 + 回显核查 + PC3/PC4 正控 |
| T10 | E5 手算与同工异形 | §4.7 | 已完成 | 32768/33088 相等；同工异形两组相等；PC5 过 |
| T11 | R5 三路线探针 | §4.11 | 已完成 | spikes.md；sidecar 注入零效果；推荐 sidecar 路线 |
| T12 | 矩阵与证据索引综合 | §4.2/§4.10 | 已完成 | evidence/index.json（49 格）+ artifact_inventory.json |
| T13 | 报告成稿 | §4.12 | 已完成 | docs/review-multi-batch-20261124-round01.md（239 行） |
| T14 | 反向验收门禁 | §4.12 | 已完成 | gate_report.json ok=true，failures=[] |
| T15 | CLAUDE.md 条款草案（报告附录） | §4.13 | 已完成 | 报告第十节；CLAUDE.md 本轮零改动 |

## 三、代码改动详情
### 3.1 改动总览
- 新增文件数：3 个 tracked（审计报告、实施文档、设计稿补全部分）+ 审计根目录约 60 个 gitignored 产物/探针文件  
- 修改文件数：1 个 tracked（docs/decisions.tsv，flow 决策日志追加 S3 行）  
- 删除文件数：0  
- 核心改动说明：**产品源码（两仓代码、测试、conf、CLAUDE.md）零改动**；唯一 tracked 新增为审计文档；全部探针落 gitignored 审计根，回滚=删目录。

### 3.2 详细改动清单
| 文件路径 | 改动类型 | 改动内容简述 | 核心函数/类 | 对应任务ID |
|----------|----------|--------------|-------------|------------|
| docs/design-multi-batch-audit-20261125.md | 补全 | §4.7–§七自 base 候选稿移植（文首编辑记录显著标记；截断版备份 meta/design-truncated-backup-20261125.md） | 无（文档） | T0 |
| docs/implement-multi-batch-audit-20261125.md | 新增 | 实施进展文档 | 无（文档） | T1 |
| docs/review-multi-batch-20261124-round01.md | 新增 | 审计报告：基线、49 格矩阵、14 个证据块、10 条问题、7 条推荐、预测-实测、证据清单、自省、待确认、附录条款 | 无（文档） | T13/T15 |
| docs/decisions.tsv | 追加 | S3 五行决策记录 | 无 | 收尾 |
| docs/progress-multi-batch-audit-20261125.md | 追加 | S3 完成条目 | 无 | 收尾 |
| test-results/multi-batch-audit-20261125/** | 新增（gitignored） | baseline/prereg/E1–E7/R5 产物、探针脚本、gate_report.json | probes/*（约 15 个脚本） | T1–T14 |

### 3.3 实施问题记录
| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | 设计稿截断于 §4.6，缺失 §4.7–§七 | S2 arena 移植合成于 2026-11-25 16:00 被 API 限额（429）打断 | 从裁判选定的 base 候选稿移植补全，截断版备份于审计根 meta/，文首显著标记 | docs/design-multi-batch-audit-20261125.md（编辑记录块） | 备份 diff + 本表 |
| I2 | 首次链路仿真全挂：`semantic_role='' 与源 IR 'q_proj' 不一致` | 探针配置生成器把 `compiler_placement_file` 误指 cost_ext.json（成本 sidecar），应为 placement sidecar；genesim `_validate_entry_classes`（gene_sim_scheduler.py:1393）严格校验类别一致性——该严格校验本身成为审计正面素材（与注入探针「顶层键被忽略」形成对照） | 修正 e1_gen_chain_configs.py 的 SIDECAR_CHAIN 指向 scan_b1 placement；失败发生在任何证据采集前，失败日志被成功重跑覆盖（根因与修复在本表留档） | test-results/multi-batch-audit-20261125/probes/e1_gen_chain_configs.py:13 | 重跑 6 个重复臂 + 8 个隔离臂全 EXIT=0 |
| I3 | 预检轨 grep 门误报 2 处命中 | 审计根目录名 `multi-batch-audit-20261125` 自身含字面 "batch"，被产物内嵌路径携带 | 按预注册纪律如实记「预测-实测不符」，判读依据写入 preflight.json 的 gate_interpretation 字段；prereg 冻结文本零修改 | experiments/E1/preflight/preflight.json | 归一化 diff 全空 + 两档命中文本相同 |
| I4 | 两个探针脚本 sed 移植后 `write_text` 括号错位（AttributeError） | `Path(...)/"x.json".write_text(...)` 的运算符优先级 | 改为独立 `out_p = Path(...)` 再 write_text；py_compile 全部探针通过 | probes/e5_ir_cost_probe.py:60、probes/e4/env_knob_probe.py:43、probes/e3_timeline_stats.py:81 | python3 -m py_compile 全过 + 重跑出 JSON |

## 四、测试验证结果
### 4.1 测试执行总览
- 执行命令：见 4.2/4.3（全部可复制重放）  
- 执行用例总数：编译器 32（快速子集）+ 24（E2）+ 2400（collect-only 口径）；genesim 5 个自检目标（pipeline_execution 48 例、scheduler 17、config_loader 39、trace_ir 34、trace_generator 1）  
- 通过用例数：全部  
- 失败用例数：0（E4 的 microbatch2/predictor 两臂非失败用例，是预注册预期路径的探针臂，退出码 1 即证据）  
- 通过率：100%

### 4.2 分任务测试结果
| 任务ID | 验证方式 | 结果 |
|--------|----------|------|
| T1 | baseline.json 可解析、字段齐全（describe 18 行） | 已完成 |
| T4 | sha256sum meta/prereg.md 复算一致；冻结后重算零变化 | 1be83401… |
| T5 | preflight 门（归一化 diff 全空+判读注记）；compare_b_scan ok=true；capacity_probe 两形态；PC1 224/224 | 全过 |
| T6 | 6 个重复臂 + 8 个隔离臂 EXIT=0；arm_summary.json 落数 | 全过 |
| T6b | mb01b1/mb01b4 EXIT=0（completed 1/4）；PC2 EXIT=0 且 sidecar diff 非空 | 全过 |
| T7 | pytest test_multi_request_decode.py test_parallel_requests.py | 24 passed（217.48s） |
| T8 | e3_timeline_stats.py 六时间线；physical_sanity 全 true；flops_floor in_bounds=true | 全过 |
| T9 | PC3/PC4 正控过；microbatch2 拒绝；predictor FileNotFoundError；env 探针 4× | 全过 |
| T10 | e5_ir_cost_probe 三 equal=true；PC5 一行 IR=1/4 flops 复现 | 全过 |
| T14 | probes/test_check_report.py 自测 PASS；check_report.py 门禁 ok=true | 全过 |
| 收尾抽查 | E1 compare_b_scan 重放逐字节一致；E5 ir_cost_probe 重放逐字节一致 | 一致 |

### 4.3 回归测试结果
- 执行命令：`python -m pytest tests/ -q -k "batch or multi_request or preemption"`（编译器，source PyTorch 环境）；`./run.sh --test {pipeline_execution,scheduler,config_loader,trace_ir,trace_generator}`（genesim 自带 .venv）  
- 执行结果：编译器 **32 passed, 2368 deselected, 266.24s**（基线 266.77s，无新增失败）；genesim 五个目标全部 `[SUCCESS] … passed.`（pipeline_execution 48 例、scheduler 17、config_loader 39、trace_ir 34、trace_generator 1）。`./run.sh --test sim` 全量未跑（按需求验证表标注「最终阶段一次、非必要不跑 all」；本轮以五个相关目标为门禁，与需求验收表一致）。

## 五、问题与偏差说明
### 5.1 已知问题
| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | 本机无 GPU（baseline gpu_available=false） | T6b 管线臂精化档位由 `_refine_ir_level()` 自动落 oplevel | 已规避 | 按实际档位记录于报告 EB-8 与预测-实测表；算子编译链仍真实走过 oplevel 档 |
| K2 | 审计期发现的仓内问题（死旋钮/静默封顶/回显缺失等 10 条） | 两仓产品代码 | 未关闭（本轮不修） | 全部记录于审计报告第四节，附最小复现与修复点推荐；修复优先级留用户 |

### 5.2 偏差说明
| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| D1 设计稿完整性 | 设计稿应为 S2 完整合成稿 | 截断于 §4.6，S3 前自 base 候选稿补全 §4.7–§七 | S2 被限额打断；补全属恢复设计意图而非新决策 | 否（无人值守，待确认事项 Q1） |
| D2 探针脚本落点 | 设计 §5.3 写 `probes/e1_real_scale_b_scan.py` 等平铺名 | 沿用设计阶段已试跑脚本的分组名（probes/e1/…、probes/e4/…） | 复用已验证脚本减少返工；命令路径相应调整 | 否（T1 级，可逆） |
| D3 prereg §8 Q1/S5 预期 | 预期「部分支持」（并发参数不暴露 CLI） | 实判「支持」（判据只问 B>1 是否真跑通；CLI 缺失由 Q5/S1 与 S-P1-2 承载） | 预期偏保守；结论按冻结判据而非预期给出，差异入报告预测-实测表 | 否（预注册纪律允许预期偏离，禁止的是判据偏离） |
| D4 管线臂精化档 | 设计 §4.3 预期 pimir（含 FlagTree） | oplevel（无 GPU 自动降级） | 本机硬件限制 | 否（T1 级，已显著标记） |

## 六、后续与待确认事项
| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 设计稿补全方式是否认可（或要求重跑 S2 合成） | 未关闭 | 见偏差 D1；补全部分仅「编号衔接+数字改标预期参考」两类适配 |
| Q2 | 审计产出文档名沿用 review-multi-batch-20261124-round01.md（需求原文指定，日期早于执行日） | 未关闭 | 需求文档待确认事项 5 |
| Q3 | 修复优先级/round02/是否提交/探针回滚/CLAUDE.md 条款批准/A 轴立项 | 未关闭 | 全部见审计报告第九节，留用户裁决 |

## 七、评审问题修复记录
（本轮尚无评审文档；S3 产出 review 文档后由后续轮次按本节格式补充）

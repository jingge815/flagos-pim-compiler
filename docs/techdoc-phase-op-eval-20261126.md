# 技术文档：genesim 评估粒度从 pimmlir 算子级切换到厂商 phase 级算子——端到端链路落地
> 文档编号：techdoc-phase-op-eval-20261126  
> 创建日期：2026-11-26  
> 关联文档：request-phase-op-eval-20261125、design-phase-op-eval-20261125、implement-phase-op-eval-20261125、review-phase-op-eval-20261126-round01、review-phase-op-eval-20261126-round02、review-phase-op-eval-20261128-round03、review-phase-op-eval-20261128-round04、review-phase-op-eval-20261128-round05、review-phase-op-eval-20261128-round06、review-phase-op-eval-20261128-round07、review-phase-op-eval-20261128-round08、review-phase-op-eval-20261129-round09、review-phase-op-eval-20261129-round10、review-phase-op-eval-20261129-round11、review-phase-op-eval-20261129-round12、review-phase-op-eval-20261129-round13、review-phase-op-eval-20261129-round14、review-phase-op-eval-20261129-round15、review-phase-op-eval-20261129-round16、review-phase-op-eval-20261129-round17、review-phase-op-eval-20261129-round18、review-phase-op-eval-20261129-round19、review-phase-op-eval-20261129-round20（本文取 round19 修复后终态；round01–18 为沿革，不参与当前完成度判断；文档一致性核对清单见 6.4）  
> 关联项目：flagos-pim-compiler（图编译器）、genesim（模拟器）、flagOS-installers/FlagTree（算子编译器，本期零改动）、/data/fjg/ceva 与 /home/jgfeng/ceva（厂商工作区，只读）  
> 代码基线：flagos-pim-compiler main@1ec124f（含未提交改动）、genesim fjg-dev@e7c2020（含未提交改动）、FlagTree develop@a53187033（零改动）；两仓工作区另叠加 1121 需求在途改动，按需求 §2.3 边界排除  
> 核心目标：把 genesim 的评估代价来源从 pimmlir 算子级推算切换为厂商 GS 编译器输出的 phase 级实测黑盒值，新增 `--cost-source` 编译选项切换新旧链路且旧链路零变化，端到端跑通"大模型推理→图编译→算子编译→gml+bin→厂商 phase 代价→genesim 评估"  

## 一、概述

### 1.1 背景与问题
　　本需求的核心目标是以厂商实测数据替换推算模型，提升 genesim 大模型推理评估的精度。现有基础是大模型推理→图编译→算子编译→genesim 全流程已打通：`genesim_bridge/cost_extractor.py` 拟合出符号成本，`genesim/src/pim/pimir_trace.py` 的相位推算链按周期单价表乘相位字节数求和。关键缺口在于厂商 GS 编译器已经输出的逐 phase 实测时序（raw_profilers 的 profile JSON，422 个 phase 层、含逐层周期与字节数）完全没有进入 genesim，评估精度受限于推算模型的假设。本需求要求在不修改旧链路、不复现厂商编译器内部逻辑、不写只读区的前提下，完成采集、映射、接入与链路切换。

### 1.2 方案摘要
　　围绕上述目标，总体采用"独立 vendor phase sidecar 数据面"的技术路线。主仓 flagos-pim-compiler 新增采集器与映射器，把厂商 profile JSON 解析为"代价表+映射表+证据链"合一的自描述 JSON；genesim 新增 `scheduler.vendor_phase_file` 消费通道，仿真时 PIM 算子优先查表取黑盒 Engine 时延；`run_full_pipeline.py` 的 `--cost-source {pimmlir,phase}` 开关串联新旧两条链路，默认走旧链路。最终新链路端到端跑通、summary 显式声明 `cost_source="vendor_phase"`、映射 gaps 为零、旧链路产物行为不变。

### 1.3 核心目标完成度
　　需求文档冻结的六条核心目标逐条对照见表 1，状态取评审 round20 修复后的当前判定（round20 确认的负载摘要可伪造、身份树只验字段存在、验证计数同文矛盾三类缺陷已修复并经探针复验——共有负载三键（request_trace/model_ir/placement_sidecar）的「非空 path+合法 64 位十六进制摘要」身份判据在生产登记、主流程验收与公开对照统一执行（两侧同写非法同值冒充同源在报告生成前退出，聚合/roofline 复用同一判据），必需字段树升级为语义 schema（标量类型/有限性/容器内容/周期表与区域系数正式必需键/逐请求数组长度在四层共同执行，双侧同错不再构成「已经核对且相等」），techdoc 全部当前计数以实施 7.3 当轮记录为唯一来源并新增机械一致性校验测试（表 6 的 796/801 并存由该测试直接拦截）；round19 确认的单侧缺上游证据仍出数值、部分身份被判完整、运行状态混入身份、文档基线残留四类缺陷已修复并经探针复验——oplevel 源身份升级为双侧登记强绑定、schema v2 必需字段树存在性核验两端执行、身份计时投影静态化；round18 确认的对照包仍信局部自报、有效身份漏计时参数两类缺陷已修复并经探针复验——对照包升级为五成员内容同源契约（旧侧清单证据+oplevel 源摘要与两侧登记上游对端绑定，缺身份历史产物按数据缺口处理）、身份计时投影复用运行摘要并以静态映射对账必需参数全集；round17 确认的对照包未跨产物绑定、有效运行身份漏检、策略命令缺档、执行说明残留旧语义四类缺陷已修复并经探针复验——round16 提出的同源三项合并按 round17 处置；round15 确认的链路旗标漏检、对照入口信任自报、可比身份投影不全、结果路径可缺位、命令环境未贯通、文档轮次计数残留六类缺陷已修复并经探针复验；round14 确认的缓冲身份缺失仍映射、对照只核轨迹身份、扫描原始证据未交付、结果包缺字段仍放行、复现命令缺切仓、派生证据未同步，round13 确认的缺档 M1 可对照、互证清单缺负载放行、多 attempt 错取首项、缺失清单判通过、文档计数漂移，round12 确认的重放绕过缺口门禁、系数身份换绑、互证输入缺证据门禁，round11 确认的 DQ 证据链、系数标定身份、INT8 核数与互证输入交付，round10 确认的主缓冲双射与档位投影等缺陷在其后各轮修复并持续由回归钉住，见 6.4）；「已完成」指该目标的代码与资产侧闭环且有可复现证据，实验面开放的事项在缺口栏注明（Q10 类排期事项不随代码修复自动完成）。

<p align="center">表 1　核心目标完成度矩阵</p>  

| 核心目标 | 状态 | 证据（状态与来源） | 缺口 / 外部阻塞 |
|----------|------|--------------------|------------------|
| 1 打通链路：推理→图编译→算子编译→gml+bin→厂商工具产 phase→genesim | 已完成 | 端到端以同源冻结三件套跑通（退出码 0、`cost_source=vendor_phase`、执行图台账 10368/4608）；`--vendor-compile` 现场厂商编译已于 2026-11-26 执行成功（GC+L2A 25 秒、全流程退出 0，与冻结重放数值一致），round03 起 P2 默认编 decode+prompt 双图；round04 起形状身份贯通（staged_profiles.shape + 运行时形状门），形状匹配负载复测通过（round06 半双工口径见 6.2 表 6） | 档位形状固定（prefill=1024、decode KV 窗口 1024）：其他 prefill 长度需补编档位或经确认的参数化模型（Q11） |
| 2 新增编译选项切换评估链路，默认旧链路零变化 | 已完成 | `--cost-source` 默认 pimmlir、ceva 分支显式拒绝；旧链路键集不变；公共入口输入路径按调用者 cwd 一次性规范化（相对 `--log-dir`/相对画像可用，round06 问题7） | K3 重导出 IR 每算子多 null 键（已报备） |
| 3 原始算子↔phase 算子映射三方一一对应 | 已完成 | 双档 sidecar 844 层（decode 422+prefill 422）引用全闭合：vendor_layers 结构化引用（phase+share）0 悬空、反向闭合成立；聚合值由引用与份额唯一推导（round04 起两仓装载端各自重算校验，篡改/删引用即拒）；provenance.opcompiler 逐算子绑定 pimir 摘要（pimir_sha256_by_op），genesim 装载时逐键严格比较（交换/缺算子/空身份即拒）；直接 join、RoPE 份额归属与 DQ 归属共用统一形状身份验证器（round08 问题1：全部输入+输出形状域+输入数量对厂商图入边数核对——rope/mask 的编译期常量表边显式豁免，复制只锚定已过审源算子；round09 问题1：逐头切片合法域由模型声明的 num_heads 推导——厂商末维必须恰为 IR 末维 × 头数，任意体积整除的子切片（真实 GT 128→64 探针）进 gaps，真实双档零新 gaps、GT 重放逐字节一致；round10 问题1：形状比对升级为角色明确的一一匹配——主输入/主输出集合按缓冲名与量化元数据旗标建立（sf/zp 元数据、相位内部中间缓冲、常量表显式豁免），每个 IR 输入须认领不同主缓冲且全部主缓冲被认领，重复认领与失配主缓冲都进 gaps（真实 GT add_1 第二主缓冲改 [7,8192] 探针 gaps=33 不再错绑，合法对照零行为变化）） | out_of_domain=1（op6850）口径待追认（Q2） |
| 4 genesim 维护映射表并用 phase 代价精准评估 | 已完成 | 落值 6528 算子（双档）、执行图分片继承生效（分片携带形状身份）；档位按运行时 Tq 精确匹配编译形状，形状不符直接报错（round04 起，prefill/decode 互退废止）；装载入口绑定运行场景与 sidecar 适用域（round06 问题1：Engine 数/规格/精度/设备系数档位，异 Engine、异精度显式拒绝）并按当前 IR 重算完整覆盖分区（round08 问题2：可映射算子缺条目/状态与类型放置不一致直接拒绝，coverage 计数由分区派生不信任自报值——真实 sidecar 分区精确闭合 6852=291 non_gml+32 absorbed+1 域外+6528 实测；round09 问题3：覆盖完整性按「算子 × 档位」判定，staged_profiles 登记的每个档位可映射算子都必须覆盖，缺档在导出 schema、合并器与装载入口启动即拒，不再推迟到运行时选档；round10 问题2/3：装载分区拆分「携带厂商证据」与「档位完整」两个判据并补齐消费端缺档镜像（结构性算子只带部分档位启动即拒、不再被落值，落值集合与分区集合同源）；设备系数按 sidecar 活跃档位投影（单档 sidecar 配默认双档系数合法、未知档位仍拒））；结构性算子按设计 4.2 旧模型计费并单列 non_gml=291 | absorbed 零计费（Q5）、分片等比折算（Q6）、结构性算子厂商归属证据（Q8）待确认 |
| 5 phase 延时取 GS 输出、更新评估模型参数 | 已完成 | 双档各自 1250 MHz（异频被契约拒绝）；设备对齐系数 decode 0.56442/prefill 2.84636 按档生效并进对照报告；HOST↔PIM 链路 32 GB/s=256 Gbit/s 客户实测口径（round03 单位修正） | 1250/750 双时钟域差异、DPU 间链路参数列厂商咨询（U7） |
| 6 完整落地端到端流程 | 已完成 | 端到端跑通、GT 资产随代码可获取（round04 起 .gitignore 白名单放行）；当前口径端到端复测（双档+256 Gbit/s+半双工+形状匹配负载，round06 修复重放模板后 12.938 s/159.689/1.391）见 6.2 表 6；对照报告按档重生成且跨负载不再混算——round17 起对照包跨产物绑定（旧侧角色/命令行 sidecar 内容摘要/oplevel 层级与逐算子类型/M1 档位互相咬合，主流程与公开对照共用 expected_vendor_sha256 判据），round18 升级为五成员内容同源契约：旧侧清单须证明未配置未消费 vendor phase（复制 vendor 结果删标签即拒）、oplevel 源摘要须与两侧清单登记的上游基座 IR 摘要一致（同类型异源拒绝、缺身份历史产物按数据缺口不放行数值），round19 起该绑定升级为双侧登记强绑定（单侧缺上游登记同样按数据缺口停止逐算子数值）、有效运行身份过 schema v2 必需字段树（部分身份/不可核验空值不再判可比）且只消费静态计时投影（运行态升级不再误拒合法对照），round20 起负载三键摘要形态与身份语义 schema（标量类型/正式必需键/逐请求数组）并入同一验收面（非法同值冒充同源、非法叶值/空必需容器在报告生成前退出），换 sidecar/错角色/错层级/异源输入在报告生成前退出 1，「每次产物可追溯」可全路径验收 | 逐算子对照以 roofline 替代（Q3）；old_chain 快照时点标注（Q7）；v1/v2/v3/v4 历史数字因单位、归零、形状盲用与全双工口径废止（Q9/Q12 及 round06 问题3） |

　　六条目标在代码与资产侧保持"已完成"（目标 3–5 的精度类追认项属外部确认，不是实现缺口；与「上百词元/秒」目标 5 的实验面互证等 Q10 排期事项见缺口栏与第八节，不随代码闭环自动完成）。round23 修复后的本轮实际验证（2026-12-05，全部代码修改完成后一次执行，命令与数字见 6.2 表 6 与实施文档 7.3）：主仓快速回归全绿（2589/9/0）、genesim 受影响面八文件全绿（820 passed / 0 failed）；round22 报告的 4 项（修复进程未运行）经 round23 独立复现确认后全部修复——两仓机械校验扫描面扩到测试叙述（主仓 5 处「schema v2」+genesim 2 处「schema v3」清零）、对照测试夹具全部走 tmp_path 并加模块级仓库根零污染守卫（污染先复现再转绿）、收割 docstring 改写为身份声明式选中表述并纳入机械校验、非展开多请求 tp1 菱形流水新增精确 total_time 锚点（60.0/80.0 秒，先错误值验证断言咬合、与过期条目旧跳过语义 A/B 逐位一致；round22 探针脚本未存档，形状为同族重建、值取本轮实测，见实施 I51）。round21 修复后的历史验证（2026-12-04）：全套 1751 例全绿（bw-model 登记的两个审计失败定位关闭：in256 档位夹具派生修复+绕过式夹具补属性）、单档+双档 GT 重放 sidecar 逐字节一致（重放包模板转回 JSON 并刷新校验和，12-01 同步尾巴关闭）、双档 `--simulate` 端到端重放退出 0（cost_source=vendor_phase；total_time_s=258.928 为查表邮政+800 折算新链路口径——旧调度代码在同一重放上崩溃 KeyError，本轮调度器修复后首次跑通；12.938 为旧快链路口径历史冻结值）；round21 评审反例复验（in256 档切换夹具形状失配先 RED 后转绿；最小 tp2 展开形状死锁与外部入边因果序双 RED 后转绿、tp2c 泳道重跑出数；tp2 非 1024 窗口 CLI 退出码 2；两仓契约叙述 0 处世代数字残留并由机械校验钉住；收割 attempt-9/10 字典序陷阱按声明身份选中且与聚合器互锁）；round20 评审反例复验（两侧 request_trace.sha256 同写非法同值→公开 CLI 报告生成前退出 1，合法完整包零误伤；两侧时钟叶同为空列表/两侧周期表同为空表且实际单价不同→登记边界与对照端同判据拒绝；techdoc 表 6 的 796/801 计数并存在机械一致性校验下直接断言失败、重建后通过）；round19 评审反例复验（单侧删除旧/新任一侧清单的 upstream_ir_sha256→公开 CLI 改列数据缺口、不再放行 op1 数值行与 P50/P90；两侧身份同缺整个 cost_model_timing 且实际时钟不同→共享契约在新侧报告生成前拒绝、旧侧判不可比，不再生成新旧相对差；真实短循环升级（set_tile_count 4096 就地升长循环）后同配置两侧身份静态投影相等→主仓对照器判可比，use_long_loop_counts 静态变化仍拒比）；round18 评审反例复验（复制合法新侧作旧侧删 summary 标签保留 vendor 台账→公开 CLI 退出 1；同类型异源 oplevel 摘要+放大测量字节→退出 1；真实 GT 资产上历史 oplevel 缺源身份时逐算子数值改列数据缺口、合法包与历史空 configured:false 键零误伤；七字段计时参数（num_cpus/mac_width/tile_size/max_bulk_transfer_bytes/bytes_per_element/use_long_loop_counts/multipliers）逐一变化经真实调度器身份→对照器逐项拒比、等价配置不误拒）；round17 评审反例复验（公开 CLI 台账与输入登记同改另一份合法摘要仍退出 1 不写报告、真实 replay-results 换 v1 快照 sidecar 退出 1 而配同源 v2 快照退出 0；旧侧标 vendor_phase 报告生成前退出 1；oplevel 改 ir_level/op 类型/摘要形态均退出 1；六类身份探针经真实调度器身份→对照器逐项拒比、等价配置（num_requests 缺省=全量、并发上限≥请求数）不误拒；strategy 阶段桩调用实际执行四泳道、表 2 五策略点静态核对唯一生成任务；P2 文档与 run_all 摘要无废止语义）；round15 及更早各轮反例（路由旗标翻 false 点名拒绝、结果包字段 16 反例、时钟/MAC/HOST 开销拒比、DQ 缺形无效快照退出 1、逐头 128→64 gaps=4097 等）由本轮回归内的既有用例继续钉住。当前遗留问题见第八节。

## 二、总体流程

### 2.1 总体流程图
　　本需求的核心问题是"厂商实测 phase 代价如何进入 genesim"。现有基础只能做 pimmlir 推算，缺少采集、映射与消费通道。因此新链路以 `--cost-source phase` 态插入的 P1→P2→P3→E′ 四步为主线：首先，图编译与算子编译沿用既有产物（pimir.ir 与放置 sidecar），并经 P1 复用 CEVA 分支的整包导出命令产出 gml+bin bundle；然后 P2 把 bundle 送厂商工作区选图编译（GC+L2A），产出 profile JSON 与 main.log；其次 P3 由采集器与映射器生成 vendor phase sidecar；最后 E′ 以临时 conf 指向 sidecar 完成 genesim 仿真。如图 1 所示，P3 采集映射是本次核心改造，去掉它厂商实测数据无法进入仿真，链路不再成立；默认 pimmlir 态完全绕过插入步骤走旧链路。

```mermaid
flowchart LR
  classDef stage fill:transparent,stroke:#fff,color:#fff
  classDef input fill:transparent,stroke:#fff,color:#fff,stroke-dasharray:5 3
  linkStyle default stroke:#fff,color:#fff

  A["大模型推理<br/>Llama-2-7b"]:::stage --> B["图编译+算子编译<br/>pimir.ir+放置sidecar"]:::stage
  B --> C["P1 整包导出<br/>gml+bin bundle"]:::stage
  C --> D["P2 厂商编译<br/>profileJSON+main.log"]:::stage
  D --> E["P3 采集+映射<br/>vendor phase sidecar"]:::stage
  E --> F["E′ genesim仿真<br/>黑盒查表+执行图台账"]:::stage
  F --> G["summary<br/>cost_source=vendor_phase"]:::stage
  W["冻结基准三件套<br/>重放态跳过P1/P2"]:::input -.-> E
  B -.-> O["旧链路对照<br/>pimmlir相位推算"]:::input
```

<p align="center">图 1　新链路总体流程</p>  

　　两条执行形态由 `_run_phase_cost_steps`（`scripts/run_full_pipeline.py:605`）统一裁决：`--vendor-compile` 走现场厂商编译（P1+P2 真执行）；否则要求 `--profile-json` 与 `--phase-bundle` 成对给出，走冻结基准重放（P1/P2 跳过）。两者都不给即显式报错，禁止拿当次新导出的 bundle 对旧 profile 错配。仿真后 `_verify_phase_eval_results`（`:645`）断言 summary 的 `cost_source` 与台账 gaps，未生效即失败。

### 2.2 模块关系
　　本需求涉及两个改动仓库、一个零改动仓库与一个只读厂商工作区，各模块职责与依赖见表 2。

<p align="center">表 2　模块关系</p>  

| 模块 | 职责 | 改动类型 | 依赖的模块 |
|------|------|----------|------------|
| 主仓 `contracts/vendor_phase.py` | sidecar schema 唯一真源 | 新增 | 无 |
| 主仓 `genesim_bridge/` 采集器与映射器 | M1 解析、证据链校验、两阶段 join | 新增 | contracts |
| 主仓 `scripts/export_phase_costs.py` 等 | CLI 组装 sidecar、对照报告 | 新增 | genesim_bridge |
| 主仓 `scripts/run_full_pipeline.py` | `--cost-source` 开关与 P1-P3+E′ 编排 | 修改 | export_phase_costs、厂商脚本 |
| genesim 装载与台账 | `_load_vendor_phase` 落值、契约校验 | 修改 | contracts schema、sidecar 文件 |
| genesim IR 与 vpu | `vendor_phase_cycles` 字段、查表注入 | 修改 | scheduler 落值 |
| genesim conf | `vendor_phase_file` 键、gs_output 条目 | 修改 | GS 编译器输出（只读对齐） |
| FlagTree | phase 相位真源经 IR 属性回传 | 零改动 | 无（映射核对子集） |
| 厂商工作区 `/data/fjg/ceva` | GC+L2A 编译产 profile 与日志 | 只读被调用 | bundle 输入 |

## 三、核心原理

### 3.1 关键机制
　　为了达成"实测代价进入 genesim 且可信可追溯"，需要同时保证三个条件：数据取信（profile 与日志、bundle 同源可证）、三方对齐（厂商层名、GML 节点、genesim op_id 一一对应）、运行时生效（落值随执行图走且不可静默丢失）。原有实现三者皆无——M1 无人解析、id 空间互不相识、cost sidecar 通道只搬字节数不搬时延。总体采用"采集校验、两阶段映射、黑盒查表加执行图守卫"三件机制解决，分别对应数据面、映射面与消费面。

　　**证据链校验的 phase 代价采集**旨在让每条实测数字可指认到具体文件的具体字段。采用"文件名规则+日志互核+bundle 互核"的技术路线：首先按 `profile_<model>_<时间>_<pid>_<tid>.json` 规则从文件名解出进程与线程 ID，然后与 main.log 的 `PYTHONHASHSEED: 0` 行、L2A 命令行（含 `-i <gml>`）与日志线程 ID 逐段比对，最后与 `configuration.model path` 残段、bundle 图目录互核；校验失败直接抛错。逐层提取周期与字节字段，缺失显式报错或记入 `missing_fields`，禁止以 0 填充；聚合默认按 sum 口径，残差进 coverage 报告。该机制位于 `genesim_bridge/vendor_phase_costs.py:220`（`collect_phase_costs`）与 `:64`（`_check_main_log`），冻结数据实测 Σ 逐层 engine_cycles=1043458 与 M1 模型级汇总完全一致（偏差 0.0000%）。

　　**两阶段映射 join**旨在让厂商 phase 层、GML 节点、genesim op_id 三方一一对应。第一阶段（厂商层↔GML 节点）用双规则：单相层以 `original_parameters.name` 完整名（含 `_qidx`/`_params` 后缀）直配；多相层剥尾部 `_params_<层号>` 后对 GML label 集做最长前缀匹配还原基名，再按层号口径（末相沿用原图 node_id、前相从 201 起发号）双核对，冻结基准 422 层零歧义。第二阶段（GML 节点↔genesim op_id）用家族表+逐头身份+边数据流对齐，RoPE 多层代价均摊、DQ 层按消费周期归属，总量守恒有单测钉住；未实测的 31 个同构 decode block 按结构签名复制实测档位（`replicated_ops`=6324），不可映射的结构性算子单列 `non_gml_ops`（291）、图域外算子单列 `out_of_domain_ops`（1），可映射域内 join 失败才进 gaps。该机制位于 `genesim_bridge/phase_mapping.py:69`（`reduce_to_node`）与 `:136`（`map_operators`）。

　　**黑盒查表与执行图守卫**旨在让实测代价在仿真中真正生效且不可静默丢失。`_load_vendor_phase`（`genesim/src/scheduler/gene_sim_scheduler.py:2836`）把 sidecar 落值到 `Operator.vendor_phase_cycles`；TP 展开时 `split_operator` 四个切向经 `scaled_vendor_cycles`（`src/ir/model_ir.py:695`）按 flops 同款语义等比折算（engine/dma 周期 1/num_parts，memory_bytes 按激活元素口径）；展开收口处 `_account_vendor_phase_on_execution_graph`（`gene_sim_scheduler.py:4476`）复核分片丢失即抛；vpu 三入口（`src/vpu/vpu.py:340/:359/:575`）先查 `_vendor_phase_metrics`（`:587`），命中即返回黑盒结果 `latency = engine_cycles × cycle_period_ns × 1e-9`（周期取 sidecar 自带 frequency=1250），未命中走旧链路推算；`cost_source` 声明以执行图生效为单一真源（`run_manifest.py:211` 的 `vendor_phase_effective`）。端到端实测执行图 11236 个算子中 10368 个携带实测字段（256 个 TP 展开算子 ×16 分片恰与台账一致）。

### 3.2 设计取舍
　　设计阶段对数据面形态、切换机制与若干口径做了候选对比，主要取舍见表 3。

<p align="center">表 3　设计取舍</p>  

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| 数据面形态 | 独立 vendor phase sidecar JSON | 扩展 cost sidecar schema；conf 直写常量表 | 单一生产者真源；可 sha256 绑定 gml 身份；conf 是硬件画像非编译产物 |
| 切换机制 | CLI 旗标+conf 键组合 | 纯 conf 手工；三仓环境变量串联 | 实验编排可复现；环境变量是隐式状态回归不可控 |
| 代价消费 | 查表直读黑盒值 | 拟合参数化模型 | 黑盒原则符合"Engine 内不建模"；拟合泛化留后续实验 |
| absorbed 算子 | 空 trace 零计费+一致性守卫 | 新增显式零成本档位 | 空 trace 机制已实现零计费，加档位与之重复（round01 问题2 实证） |
| 图域外算子 | out_of_domain 显式类别 | 一律按 gaps 报错 | 实测 final norm 必触发误报；显式登记优于静默或硬失败 |
| 频率口径 | 换算取 sidecar 自带 1250 MHz | 统一为 conf 的 750 MHz | 数据同源优先；双口径差异列厂商咨询 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：profile JSON、main.log 与 bundle 属同一次编译产物（同源）；不满足时：证据链校验显式拒绝，不产出 sidecar。  
- 前提：厂商黑盒值随 TP 分片按等比线性折算；不满足时：折算口径待 Q6 厂商确认，确认前按仓内既有等比语义执行。  
- 边界：Engine 内部 Tensor 并行不建模，phase 在 Engine 内的延时取黑盒固定值；DPU 间访存与通信沿用既有模型（HOST↔PIM 链路取客户实测 32 GB/s=256 Gbit/s 档）。  
- 边界：实测范围为 decode 与 prompt 各 block_0 单图（双档）；其余 31 个同构 block 按结构签名复制覆盖；档位按运行时 Tq 与编译形状精确匹配（round04 起：prefill 档 query_tokens=1024、decode 档 query_tokens=1 且 KV+查询 ≤ kv_slots=1024，prefill 要求初始 KV=0），形状不符直接报错、不跨档回退。  
- 边界：档位形状固定——其他 prefill 长度需补编对应档位或经设计确认的参数化模型（round04 遗留 Q11）；v3 的 10 个输入长度全部不等于 1024，属形状盲用，已被运行时形状门拒绝（负向探针实测）。  
- 边界：无厂商 phase 层的结构性算子（SPLIT/GATHER/MEM_COPY 等 291 个）按设计 4.2 旧模型计费并单列台账，未获逐类厂商归属证据前不清零（round03 恢复原口径）。  
- 边界：`--vendor-compile` 现场厂商编译需 License 与写厂商工作区，已于 2026-11-26 执行成功（25 秒、全流程退出 0）。  

## 四、关键问题与解决方案

　　按"阻碍核心目标达成的根因"归类，实施与历轮评审共确认 11 项关键问题：2 项直接威胁评估正确性（TP 分片丢失、运行域未绑定），3 项属实测数据与内部模型假设的冲突，3 项属口径一致性风险（含重放模板全双工与直接映射形状证据），3 项属工具链定位与时点问题。以下按核心目标阻塞度排序逐项展开。

### 4.1 TP 展开分片静默丢失实测代价（来源：review-round01 问题1 / implement I7）
　　为了达成目标 4 的"实测代价真正生效"，vendor 值必须随执行图走。其原因是落值对象（未展开 model_ir）与执行对象（deepcopy 后经 `_expand_multi_shard_operators` 展开的 placed_ir）不是同一张图，`split_operator` 原本只缩放 flops/data_bytes，224 个投影 GEMM 与 32 个 VECTOR_MUL 的分片查表不命中、静默回退旧链路，而台账按未展开 IR 统计完全不可见。本文采用"数据随图走+收口复核"手段：`scaled_vendor_cycles` 在四个切向按 flops 同款语义折算继承（GEMM 非对称切向按新旧激活元素和之比折算字节），展开收口 `_account_vendor_phase_on_execution_graph` 复核丢失即抛，台账与 `cost_source` 改为执行图口径。实现位于 `genesim/src/ir/model_ir.py:695` 与 `src/scheduler/gene_sim_scheduler.py:4476`，由 4 个专项单测与端到端执行图台账（10368/4608）验证，修复后新链路 total_time_s 从失真的 266.562 修正为 130.140。

### 4.2 实测数据与内部契约假设冲突（来源：implement I1/I3）
　　为了达成目标 5 的"参数与 GS 输出一致"，消费契约必须接受真实数据形态。其原因是设计假设四类 DMA 分项互斥（dma≤engine），实测 68/422 层分项之和超过总量，按原契约整份 sidecar 必被拒绝；同时整层实测字节数除以单 PU 峰值带宽可能大于黑盒时延，触发旧链路的峰值带宽下界断言。本文采用"契约按真实数据修正、黑盒豁免内部不变量"手段：删除 dma≤engine 约束、消费侧按既有 `min(1.0, dma/engine)` 钳制并把 dma 标注为重叠上界；`_profile_result` 增加 `enforce_peak_bound` 参数（`src/vpu/vpu.py:441`），vendor 分支传 False，旧链路断言不变。由两仓 `test_overlapping_dma_accepted` 与 `test_vendor_blackbox_skips_peak_bandwidth_bound` 验证。

### 4.3 图域外算子使 gaps 校验永真失败（来源：implement I2）
　　为了达成目标 6 的端到端可闭合，映射缺口必须区分"可映射而未映上"与"根本不在实测域"。其原因是实测 IR 含 1 个 final norm（op6850）位于全部 decode block 图域之外，按"gaps 非空即报错"端到端永远失败。本文采用"显式类别"手段：引入 `coverage.out_of_domain_ops` 登记并按既有模型计费，gaps 保留可映射域内 join 失败语义，CEVA 校验不变。实现位于 `genesim_bridge/phase_mapping.py` 的 out_of_domain 归类，由 `test_unmeasured_op_is_explicit_out_of_domain` 验证；该口径偏离设计原文，列 Q2 待追认。

### 4.4 两份 sidecar 的 absorbed 口径脱钩风险（来源：review-round01 问题2 / implement I8）
　　为了达成目标 4 的计费正确性，vendor 侧与放置侧的"融合吸收算子"集合必须一致。评审原判 absorbed SILU 被双重计费，实证不成立——放置 sidecar 的 absorbed_ops 使这些算子只发空 trace（0 指令 0 计费，单测与 512 条 SILU 分片 trace 双重证据）；真正的风险是两份 sidecar 各自携带 absorbed 口径而无一致性校验，一侧跳值一侧计费即静默双计。本文采用"一致性守卫"手段：`_validate_vendor_absorbed_consistency`（`src/scheduler/gene_sim_scheduler.py:2919`）双向比对两侧 absorbed 集合，不一致直接抛错并要求用同一份放置侧车重导 sidecar。由 `test_absorbed_set_mismatch_raises` 验证，零计费口径本身转 Q5 待追认。

### 4.5 字节字段缺失的契约自相矛盾（来源：review-round01 问题4 / implement I9）
　　为了达成目标 1 的数据可信，缺失字段的失败语义必须直指根因。其原因是设计 dataclass 把 `memory_bytes` 定为非负 int 而 `input/output_bytes` 定为 Optional，派生字段遇缺失先落 None 再被 schema 以无关报错拒绝，聚合层又存在按 0 求和的不可达路径。本文采用"缺失即报错"手段：采集侧 input/output 任一缺失直接抛错并点名字段（与周期字段同款），weights 缺失保留 None 容忍，聚合删除 None 路径，契约注释与自检样例同步订正。实现位于 `genesim_bridge/vendor_phase_costs.py:149`（`_extract_entry`），由 `test_missing_io_bytes_raises_at_collection` 与 `test_missing_weights_bytes_tolerated` 验证；冻结数据无此类缺失，重放逐字节不受影响。

### 4.6 M1 与 M2 同构不同号的错位风险（来源：request §七.7）
　　为了达成目标 3 的映射可追溯，对账必须在同一 gml 源上完成。其原因是现有参考产物分属两次编译：M1 属 prompt_v2 运行、M2 属 decode_block_0 目录，各 422 层但层名重叠仅 2，直接对账必然失败。本文采用"同源冻结三件套+证据链校验"手段：端到端与映射全部基于同一次厂商编译产出的 bundle、profile JSON 与 main.log（冻结于 `test-results/vendor_phase_gt/`），采集器证据链校验对非同源输入显式拒绝；`--phase-bundle` 参数强制 profile 与 bundle 成对给出。由 `test_broken_evidence_chain_raises` 与 GT 重放验证。

### 4.7 P2 产物定位的扫描域时点缺陷（来源：review-round02 问题1）
　　为了达成目标 1 的现场编译可用，P2 快照差集必须覆盖全部落点。其原因是 `_phase_vendor_compile` 在编译前固化槽目录列表，而厂商脚本（`gc_worker.sh` 的 `mkdir -p`）会在编译期按需新建槽目录，新槽内的 profile 不进差集、误报"产物定位失败"。本文采用"扫描域随时刻取全量"手段：after 快照在编译后重新执行 `workspace.glob("env/gc*/python")` 再扫差集，判定与报错语义不变。实现位于 `scripts/run_full_pipeline.py` 的 `_phase_vendor_compile`，由不 mock 差集逻辑的 `test_vendor_compile_diff_covers_slot_created_during_compile`（先红后绿）验证；该路径已于 2026-11-26 现场实测走通（厂商编译 25 秒成功、产物经槽差集正确定位），round03 起差集期望扩为每图一份（decode+prompt 双图）。

### 4.8 sidecar 适用域未绑定运行场景（来源：review-round06 问题1）
　　为了达成目标 4 的"异档代价不可错用"，phase 黑盒值的装载必须核对当前运行场景。其原因是 round05 的"完整契约"只覆盖 sidecar 自洽（内部各档一致），没有把"sidecar 硬件与精度—当前画像/conf—设备校正系数"的外部兼容性纳入装载契约：1e 场景装载 4e 编译的 sidecar、或 FP16 场景装载 INT8 样本周期，都静默通过。本文采用"运行域绑定"手段：`_validate_vendor_phase_run_domain`（`genesim/src/scheduler/gene_sim_scheduler.py`）在唯一装载入口核对 `engines_per_dpu` 与 `ceva.engines_per_core`、engine_spec 与 Engine 数的自洽、逐档 `shape.dtype` 折字节与 `pim.compile.bytes_per_element`、设备系数档位与 sidecar 档位集合；GS 1250 MHz 与产品 750 MHz 是既定分域（vendor 周期用 sidecar 自带换算），不做频率比较。所有入口（公共全流程/直接 conf/独立导出/冻结重放）在该单点拦截；没有 1×32K 实测数据时 1e+phase 显式拒绝。

### 4.9 直接映射缺厂商侧形状证据（来源：review-round06 问题2）
　　为了达成目标 3 的"三方同形"，直接 join 不能只查"形状字段非空"。其原因是 round05 的形状签名只用于同构复制，直接 `name_id` 映射仍按类型/角色/头号对位，GML 不变而 IR 全块异形时（含所有复制块一致错形、同体积异形两类）保持 gaps=0。本文采用"证据驱动的形状域比对"手段：采集器把 M1 `original_input_buffers_data` 的逐层输入形状（layer_dimensions）随采集返回，映射器把 IR 输入形状按编译窗口具体化（Tq→query_tokens、Tp+Tq→kv_slots）后与厂商节点全部输入缓冲比对——非 head 家族要求规范维全等（剥前导 1 维后逐维一致），head/rope 家族允许"逐头切片"关系（秩相同、前缀维全等且厂商末维恰为 IR 末维 × 模型声明的 num_heads——round09 问题1 起合法域由头数推导，任意体积整除的子切片不是对应头的真实切片）；证据缺失或不一致一律进 gaps。历轮评审探针实测：全部 64 个 VECTOR_ADD 改 [7,8192] 产生 68 条 gaps、6,144 个逐头算子特征维 128→64 产生 4,097 条 gaps，合法真实数据（双档 844 层）零行为变化（重放逐字节一致）。

## 五、改动说明

### 5.1 改动总览
　　本次共新增源码 5 个文件、测试 5 个文件、资产目录 2 个，修改主仓 2 个文件与 genesim 8 个源文件加 1 个 conf；FlagTree 零改动。主仓新增源码 1302 行、测试 1480 行；genesim 侧 `git diff --stat` 显示 +819/-96（混含 1121 在途改动，phase-op-eval 净改动集中在 `gene_sim_scheduler.py`(+354)、`model_ir.py`(+52)、`vpu.py`(+62) 等 8 文件）。改动均保持未提交，与两仓 1121 基线叠加共存。

### 5.2 文件改动清单
　　本次 phase-op-eval 需求的全部改动文件见表 4；`git diff --stat` 中的其余文件（`tune/`、`hardware_profile.py`、`run_all.sh`、`ceva_64core_1e.yaml` 等）属 1121 在途基线，按需求 §2.3 边界排除。

<p align="center">表 4　文件改动清单</p>  

| 文件路径 | 改动类型 | 改动内容 | 对应目标 |
|----------|----------|----------|----------|
| `contracts/vendor_phase.py` | 新增 | sidecar schema 契约与导入期自检 | 3/4 |
| `genesim_bridge/vendor_phase_costs.py` | 新增 | M1 解析、证据链校验、聚合与残差 | 1/5 |
| `genesim_bridge/phase_mapping.py` | 新增 | 两阶段 join、absorbed、gaps 分类 | 3 |
| `scripts/export_phase_costs.py` | 新增 | CLI 组装 sidecar，`--self-check` 重放 | 1/3 |
| `scripts/compare_phase_eval.py` | 新增 | 两态对照报告与厂商咨询清单 | 6 |
| `scripts/run_full_pipeline.py` | 修改 | 五参数、P1-P3+E′、新鲜度与结果校验 | 1/2/6 |
| `contracts/profiles/ceva_64core_4e.json` | 修改 | 镜像 6 条 gs_output 对齐条目 | 5 |
| `genesim/src/ir/model_ir.py` | 修改 | 新字段、档位选择、四切向继承 | 4 |
| `genesim/src/config_loader.py` | 修改 | `vendor_phase_file` 默认键与校验 | 4 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 装载、契约、台账、执行图守卫 | 4 |
| `genesim/src/vpu/vpu.py` | 修改 | 三入口查表、黑盒豁免断言 | 4/5 |
| `genesim/src/run_manifest.py` | 修改 | 条件键、`vendor_phase_effective` | 2/4 |
| `genesim/src/main.py` | 修改 | summary 透传 `cost_source` | 2 |
| `genesim/scripts/calibrate.py` | 修改 | 校准强制关闭 vendor 通道 | 4 |
| `genesim/conf/ceva_64core_4e.yaml` | 修改 | 空键+6 条 gs_output 条目 | 5 |
| `genesim/tests/sim/test_vendor_phase.py` | 新增 | 装载/契约/查表/台账/身份、覆盖分区与缺档门禁、设备系数标定身份 94 例（round20 八文件受影响面实测内含，本文件计数不变） | 4 |
| `tests/test_vendor_phase_costs.py` 等 6 个主仓测试 | 新增 | 采集/映射/编排/对照/双档契约/精化身份/bench 分派/文档一致性 289+1 例（round20 时点实测 67+48+40+113+14+7，另 test_phase_eval_doc_consistency 1 例） | 1/2/3/4/6 |
| `test-results/vendor_phase_gt/` | 新增 | 冻结基准：三件套+快照+replay.sh | 6 |

### 5.3 核心函数清单
　　理解本次改动所需的核心函数见表 5。

<p align="center">表 5　核心函数清单</p>  

| 函数/类 | 位置 | 改动类型 | 作用 | 调用方 |
|---------|------|----------|------|--------|
| `collect_phase_costs()` | `genesim_bridge/vendor_phase_costs.py:220` | 新增 | 采集+证据链校验+聚合 | `export_phase_costs` |
| `map_operators()` | `genesim_bridge/phase_mapping.py:136` | 新增 | 两阶段 join 与 coverage | `export_phase_costs` |
| `reduce_to_node()` | `genesim_bridge/phase_mapping.py:69` | 新增 | 层名还原到 GML 节点 | `map_operators` |
| `build_sidecar()` | `scripts/export_phase_costs.py:53` | 新增 | 组装自描述 sidecar JSON | CLI main |
| `_run_phase_cost_steps()` | `scripts/run_full_pipeline.py:605` | 新增 | P1-P3 编排与形态裁决 | genesim 分支 |
| `_load_vendor_phase()` | `genesim/.../gene_sim_scheduler.py:2836` | 新增 | 装载落值+契约+守卫 | `run()` |
| `_account_vendor_phase_on_execution_graph()` | `genesim/.../gene_sim_scheduler.py:4476` | 新增 | 展开收口复核与台账 | 放置装载 |
| `scaled_vendor_cycles()` | `genesim/src/ir/model_ir.py:695` | 新增 | 分片等比折算继承 | `split_operator` |
| `_vendor_phase_metrics()` | `genesim/src/vpu/vpu.py:587` | 新增 | 查表返回黑盒时延 | vpu 三入口 |
| `vendor_phase_effective()` | `genesim/src/run_manifest.py:211` | 新增 | 生效判定单一真源 | summary/manifest |

### 5.4 数据结构与接口变更
　　为了表达"厂商 phase 实测代价"这一新粒度，需要同时承载逐层实测值、算子聚合值与同源证据。已有结构中 cost sidecar 只有两个字段且语义不同（B 路测量链的 mram 字节），sidecar 顶层无 schema 真源，Operator 无时延注入点，因此新增以下结构。

**`VendorPhaseEntry`**（`contracts/vendor_phase.py:34`）
```python
@dataclass(frozen=True)
class VendorPhaseEntry:
    layer_name: str            # Layers_view 键；与 net.ini [layers] 同名
    task_index: int            # 所属 L2_Task_N
    node_id: int               # 单相/末相层即 GML 节点号，前相为 201+ 扩展号
    op_type: str               # 厂商 op_type（RMSNorm_vpu/MatMul/...）
    stage: str                 # "prefill"|"decode"
    engine_cycles: float       # layer_total_processing_and_dma_cycles
    # compute/dma_cycles、memory/input/output/weights_bytes、missing_fields 等
```

　　sidecar 顶层（`scripts/export_phase_costs.py` 产出）为 `schema_version:"vendor-phase-v2"` 加 `provenance`（三件套路径与 sha256、证据链清单、configuration 快照含 frequency_mhz/cycle_period_ns、`opcompiler` 算子编译身份绑定——放置 sidecar 的逐算子 pimir_sha256_by_op（op_id→摘要，6,850 条精确双射）与 bundle opcompiler_revision，genesim 装载时与本次实际消费的放置按全集逐键交叉校验，round05 起消费端与主仓 schema 同契约等价校验）、`vendor_phases`（双档 844 层，多档键为 `"<stage>/<层名>"` 规范键）、`operators`（6,560 条 = 204 映射 + 6,324 复制 + 32 absorbed，逐条带 gml_node_id/gml_label/vendor_layers/join/stages，vendor_layers 为 {phase, share} 结构化引用、聚合值由引用与份额唯一推导）、`coverage`（mapped/replicated/absorbed/non_gml/out_of_domain/gaps 与聚合残差；staged_profiles 逐档记 profile_json/main_log 摘要、硬件上下文与编译形状（query_tokens/kv_slots/dtype），异频/异 Engine 规格/缺档/缺证据绑定均被 schema 拒绝）。

**`Operator.vendor_phase_cycles`**（`genesim/src/ir/model_ir.py:119`）
```python
vendor_phase_cycles: Optional[Dict[str, Dict[str, float]]] = None
# {stage: {engine_cycles, memory_cycles, memory_bytes, cycle_period_ns}}
```

　　默认 None 等价改动前行为，旧 IR 照常加载；conf 新键 `scheduler.vendor_phase_file`（`genesim/src/config_loader.py:487`，默认空串）同样默认不启用。调用方除编排脚本与 scheduler 的装载调用点外无需改动；`from_dict` 容忍新键，重导出 IR 每算子多一个 null 键（K3 已报备）。

## 六、验证

### 6.1 验证环境
代码基线：flagos-pim-compiler main@1ec124f、genesim fjg-dev@e7c2020（均含本需求未提交改动，与 1121 在途改动叠加）；FlagTree develop@a53187033 零改动。运行环境：python 3.10.20、torch 2.9.1（主仓经 `paths.json` 的 `pytorch_env_script` 激活，genesim 用自身 `.venv/bin/python`）。round03–05 的修复沿革见实施文档 7.1；round06 修复了重放模板全双工口径（当前基线 12.938 s/全词元 159.689/输出词元 1.391 tokens/s，旧 16.290/126.830 为全双工历史口径）、装载端运行域绑定、直接映射形状证据、公共入口相对路径规范化与聚合目录派生；round09 起验证计数与反例复验见 6.4；本文数字与验证均取 round20 修复后的当前基线（round11–20 的代码修复对真实合法数据零行为变化，GT 重放逐字节一致、端到端 12.938 复现）；round01–05 时点的历史数字（130.140/62.118、813.157/9.941、16.290/126.830 等）属各自时点口径，仅在对照时引用并标注。

### 6.2 验证命令与结果
　　为了验证"实测代价进入 genesim 且旧链路不变"，本文采用四层组合：新增单测逐模块钉住采集、映射、装载、查表与编排分支；冻结基准重放证明采集映射对真实数据的确定性与可复现性；两态产物核对证明旧链路键集不变、新链路声明生效；端到端重放与回归命令建立整体行为证据。既避免只凭单测推断系统可运行，也不为写文档重跑小时级命令。各验证项见表 6。

<p align="center">表 6　验证命令与结果</p>  

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 主仓新增测试（6 文件） | `python -m pytest tests/test_vendor_phase_costs.py tests/test_phase_mapping.py tests/test_run_full_pipeline_phase.py tests/test_compare_phase_eval.py tests/test_refine_identity.py tests/test_run_ceva_bench.py -q` | 289 passed（实测 67+48+40+113+14+7，2026-11-29 round20 修复后统计时点；round19 记 250、round18 记 236、round17 记 223、round14 记 194、round07–13 依次 132/147/155/162/167/170/180 为历史时点值）；另 test_phase_eval_doc_consistency 1 例（round20 新增，文档一致性机械校验） | 通过 | 本次实际验证（2026-11-29 round20 修复后）；含单侧上游缺失两方向数据缺口与身份 schema 必需字段树矩阵（round19 问题1/2）、无名主缓冲门禁与元数据旗标豁免对照（round14 问题1）、对照统一可比身份（问题2：逐键失配/缺键/合法新旧差异/新侧非 vendor phase）、结果包必需字段参数化反例与真实 replay-results 合法对照（问题4）；含档位绑定门禁与双档各合法/历史单档回退/重复档/缺摘要（round13 问题1）、结果包最小契约六反例（问题4）、主缓冲双射反例（重复认领/失配主缓冲/元数据与常量表豁免，round10 问题1）、DMA 分项缺失四反例与公开入口重复认领（问题4）、映射逐头合法域反例与 DQ 头几何（round09 问题1）、schema 缺档与合并器缺档拒绝（问题3）、精化身份契约源码与产物篡改反例（问题2）、以及 round07/08 全部既有反例（全形状证据、sim_key 代价身份、P1–P3 先于 skip、check-fresh、bench 分派） |
| 主仓受影响面（round17 改动 6 文件） | `python -m pytest tests/test_compare_phase_eval.py tests/test_run_full_pipeline_phase.py tests/test_ir_cost_eval.py tests/test_run_ceva_bench.py tests/test_aggregate_ceva_bench.py tests/test_vendor_phase_costs.py -q` | 279 passed，4 skipped（round23 时点实测 8.17s：round21 收割选中 2 例后 279；test_compare_phase_eval.py 内含 round23 的 tmp_path 化 4 用例与仓库根零污染守卫，从仓库根执行后 git status 无新增未跟踪文件） | 通过 | 本次实际验证（2026-12-05 round23 修复后）；覆盖互证必要负载键与摘要形态（round13 问题2）、多 attempt 声明身份与不可判定（问题3）、单位边界、roofline ×8 与核数条件、聚合目录派生与精化身份 |
| genesim 新增测试 | `.venv/bin/python -m unittest tests.sim.test_vendor_phase` | 94 passed（unittest 实测口径，2026-11-29 round20 八文件受影响面实测内含、本文件本轮零改动单测计数不变；round12 后单跑实测维持 94；round05 记 94 为历史口径误差订正前记录，round06 起按 I26 统一实测口径；round10 记 82、round11 记 87 为历史时点值） | 通过 | 复用已有验证（round19 八文件口径实测内含）；含结构性部分档位两方向反例、分区判据拆分单元面与真实 4e conf 设备系数三组投影、装载端契约正反（异频/异 Engine/缺档/缺 M1/未引用/聚合口径/身份缺键多键）、两仓同语料等价测试（20 例正反语料，主仓拒绝即本侧拒绝）、覆盖分区与缺档门禁正反（round08 问题2/round09 问题3）、设备系数完整标定身份六反例（round12 问题2） |
| genesim 受影响面回归 | `.venv/bin/python -m unittest tests.sim.test_run_manifest tests.sim.test_scheduler tests.sim.test_vendor_phase tests.sim.test_config_loader tests.sim.test_main tests.sim.test_model_ir tests.sim.test_cost_sidecar tests.sim.test_compiler_placement` | 820 passed，0 failed（round23 修复后八文件口径实测 64.47s：round21 记 818（展开图调度回归 2+世代叙述 1）；round23 净增非展开多请求 total_time 锚点 2 例——两处测试叙述改常量引用表述、机械校验扫描面扩到测试文件自身；round22 无修复进程、计数不动） | 通过 | 本次实际验证（2026-12-05 round23 全部代码修改完成后一次）；round23 genesim 改动仅测试文件（叙述+锚点），src 零行为改动；GT --simulate 行为面复用 round21 实跑（见实施 7.3 未重跑项） |
| GT 冻结重放（单档历史 + 双档当前） | `bash test-results/vendor_phase_gt/replay.sh` 与 `bash test-results/vendor_phase_gt_v2/replay.sh [--simulate]` | 单档与双档 sidecar 均与快照逐字节一致、SHA256SUMS 全过（6+15 条 OK）；双档 `--simulate`（round06 半双工模板）total_time_s=12.938、全词元 159.689、输出词元 1.391 tokens/s；旧 16.290/126.830/1.105 为全双工历史口径（round05 模板复制了 v4 历史清单，链路缺 `is_full_duplex` 键） | 通过 | 本次实际验证（2026-11-29 round20 修复后重跑：真实 844 层合法数据零行为变化——round20 负载摘要契约/身份语义 schema/对照收紧不触及合法数据与装载路径，重放清单为携带 schema_version=2 完整身份的当前世代产物并实际通过语义 schema 登记；round06–19 亦各实测一次）；单档 GT 保留为历史用例 |
| 双档 sidecar 审计 | 对 `genesim/models/llama2_7b_vendor_phase.json` 跑 schema 校验+引用审计脚本 | 844 层、68,096 条引用 0 悬空、反向闭合成立；decode/prefill 各自 Σ=M1（1,043,458/10,661,972）精确一致；opcompiler 21 摘要 | 通过 | 本次实际验证；round03 修复前同审计得 34,048 条悬空引用（评审复现一致） |
| 主仓快速回归 | `python -m pytest tests/ -q -k "not llama2_7b"` | 2589 passed / 9 skipped / 0 failed（round23 全部代码修改完成后一次实测 180.56s；round21 记 2588（tp2 窗口 CLI 1+世代叙述机械校验 1+收割选中 2）；round23 净增收割叙述机械校验 1 例；round22 无修复进程、计数不动） | 通过 | 本次实际验证（2026-12-05 round23） |
| 7B 全量回归 | `python -m pytest tests/ -q -k "llama2_7b"` | 47 passed，0 failed（27.5 分钟） | 通过 | 复用已有验证：实施 4.3.2（实施收尾实测）；round01–03 修复模块不被该用例集引用（grep 证实） |
| genesim 全量回归 | `./run_all.sh` | 通过（退出码 0，Simulation finished） | 通过 | 复用已有验证：实施 7.3（round01 收尾执行一次）；漂移归因见 K5/K6；round03 起最终仿真 conf 按画像同档显式传递 |
| 新链路端到端（历史，单档旧口径） | `python scripts/run_full_pipeline.py --num-stages 4 --cost-source phase --profile-json <GT内M1> --phase-bundle <GT内bundle>` | 退出码 0；total_time_s=130.140、tokens/s=62.118（round01 修复后口径） | 通过（历史） | 复用已有验证：实施 4.3.1；单档 decode 口径，与当前双档数字不可直比 |
| 两态对照（历史） | 旧链路 `--num-stages 4` 与新链路各一次 | old 813.157/9.941 tokens/s，new 130.140/62.118（round01 口径） | 通过（历史） | 复用已有验证：实施 4.3.2；old_chain 快照 schema 时点见 Q7 |
| 当前口径端到端复测（形状匹配负载，半双工） | `bash test-results/vendor_phase_gt_v2/replay.sh --simulate`（conf 模板=当前 4e 基础 conf+vendor 双档 sidecar+设备系数+`traces/vendor_shape_matched_v4.json`：2 个 prefill padded=1024/初始 KV=0 + 2 个 decode-only KV 1000/960 各 8 步） | 退出码 0；total_time_s=12.938、全词元 159.689、输出词元 1.391 tokens/s（processed 2066，模型预测口径）；形状门全部命中（无回退路径）、non_gml=291 旧链路计费、gaps=0、累计通信服务时间 8.841 s（summary 服务占比 43.3%、服务/墙钟商 68.3%，两口径分母不同不得混用——round07 问题6） | 通过 | 本次实际验证（2026-11-29 round19 修复后重跑，退出码 0、total_time_s=12.938 与冻结基线一致、设备系数以带标定身份记录装载、重放清单携带完整 schema v2 身份；round06–18 亦各实测一次）；v4 目录（16.290/126.830）为全双工历史口径，v3（71.880/112.466）因形状盲用废止，v1/v2 因单位与归零口径废止（Q9/Q12） |
| round09 评审反例复验（真实 GT 与公开入口） | ①真实 decode GT 逐头算子特征维 128→64（8,192 处维度）后跑 `build_sidecar()`；②篡改 `contracts/op_semantics.py` 读取结果比对 `_tool_sha256()`、篡改输出 IR+sidecar 后跑 `refine_identity_matches()`；③合法双档夹具删单算子 prefill 档与引用后跑主仓 `validate_sidecar_schema()` 与 genesim `_load_vendor_phase()` | ①gaps=4097、mapped 204→76，逐头条目不再发放（修复前 gaps=0 原样错绑）；②契约源码变化换身份、篡改产物判陈旧（修复前身份不变、--check-fresh 退出 0）；③schema 与装载入口都启动即拒（修复前 loaded=5、missing=[] 放行到执行期） | 通过 | 本次实际验证（2026-11-29 round09 修复前先复现评审反例、修复后复验拦截）；合法对照 gaps=0 且 GT 重放逐字节一致 |
| round11 评审反例复验（真实 GT 与真实 conf） | ①真实 decode GT 临时副本删 `dynamic_quantization_params_12` 的 `original_shape` 后跑公开 `build_sidecar()`（decode 单档与双档各一次）；②真实 4e conf 记录系数装载真实 GT sidecar，另把 prefill 档编译身份改 seq=128 后经 main.py 启动；③`roofline_analysis(target=5000)` 手算对照与 `--sweep-jsonl` 指向不存在文件的真实 CLI | ①gaps=2（DQ 组缺形状证据+组未认领）且全图 0 处引用该组相位（修复前 gaps=0、四相位复制 32 块）；②合法装载 prefill 800 周期×2.84636=2277.088 不变，seq=128 启动即拒（标定形状失配）；③FP16=6/INT8=2（修复前 3），缺互证输入退出码 1（修复前 0） | 通过 | 本次实际验证（2026-11-29 round11 修复前先复现评审反例、修复后复验拦截）；合法对照 gaps=0、GT 重放逐字节一致 |
| round12 评审反例复验（CLI 夹具 + 真实 conf + 临时泳道） | ①删 DQ24 `original_shape` 的无效快照先普通导出（rc=1、gaps=2）再对同一快照追加 `--self-check`；②真实 4e conf 系数记录配同身份夹具 sidecar 后分别换负载文本、device×analyzer 同乘 2、换 m1_sha256、换绑证据文件装载；③无 sim_key 的 success 行经 `write_roofline_input` 生成互证输入后由真实 roofline CLI 消费 | ①`--self-check` rc=1（修复前 0 并打印「self-check 通过」），三类缺口家族参数化同判；②四类篡改全部启动即拒，合法装载与端到端 12.938 数值不变；③生成 0 行并告警、CLI rc=1（修复前生成 1 行、rc=0 并纳入 42 tok/s 覆盖区间），真实 5 行资产在新契约下仍 rc=0 | 通过 | 本次实际验证（2026-11-29 round12 修复前先复现评审探针、修复后复验拦截）；合法对照全部保持 |
| round13 评审反例复验（真实单档 GT + 真实互证资产 + 真实结果包 + 多 attempt 夹具） | ①真实单档 GT sidecar（staged_profiles 只登记 decode）配现有 old/new 结果与 oplevel，公开 CLI 指定 `--stage prefill`；同输入换 `--stage decode` 作合法对照；②真实 `roofline_sweep_input.jsonl` 5 行经真实 roofline CLI 消费；③真实 `vendor_phase_gt_v2/replay-results`（含完整台账）与空目录分别过 `_verify_phase_eval_results`；④同 sim_key 摆 attempt-a（10 tok/s、100 s）与 attempt-z（30 tok/s、40 s）双目录，sweep 行/best.json 声明 attempt-z 或不声明 | ①prefill 方向 rc=1 且不写报告（修复前 rc=0 并写出「prefill 0 层对 M1 1,043,458、偏差 -100%」），decode 方向 rc=0、422 层 1,043,458 偏差 +0.0000% 不变；②rc=0、覆盖区间 17.594~32.043 不变（新契约下必要键/摘要形态/有限性全过）；③真实结果包通过全部最小契约检查，空目录被拒（修复前放行）；④声明 attempt-z 时聚合/互证/tune 三端取 30 tok/s、40 s（修复前按名称取首得 10 tok/s、100 s），未声明显式报「不可判定」并从互证输入剔除 | 通过 | 本次实际验证（2026-11-29 round13 修复前先复现评审探针、修复后复验拦截）；合法对照全部保持 |
| round14 评审反例复验（真实 decode GT + 公开对照 CLI + 真实仓交付检查 + 真实结果包 + 轨迹重生成） | ①真实 decode GT 临时副本删除 RMSNorm_params_25 全部输入输出缓冲的 orig_buff_name 后公开导出；②公开 compare CLI 构造身份全等/仅换 model_ir 或 placement 摘要/删身份键/换 hardware/换链路带宽/新侧多登记 vendor_phase 输入/新侧无 cost_source 各组；③`python scripts/aggregate_ceva_bench.py --check-delivery`；④真实 replay-results 副本删台账 sha256、删 gaps 与整个 coverage；⑤冻结轨迹以报告命令原参重生成到新位置 | ①33 条 gaps（op3 直映射+32 复制位）、mapped 204→203、退出码 1（修复前 gaps=0 退出 0），报错点名「M1 输入缓冲缺少名字证据」；②身份全等保留相对差，逐键失配/缺键均拒比并逐项列明，vendor_phase 固有差异仍可比，无 cost_source 退出 1；③退出 0，六类维度全部报告点五件必需产物可见（交付文件 39→245）；④全部非零拒绝（修复前均通过），真实包原样通过；⑤64r/1r 两条轨迹 sha256 与盘上冻结资产逐字节一致 | 通过 | 本次实际验证（2026-11-29 round14 修复前先复现评审探针、修复后复验拦截）；合法对照全部保持 |
| round15 评审反例复验（真实画像/conf + 公开对照 CLI + 真实 replay 清单 + 真实结果包副本 + 命令环境探针） | ①真实 4e 画像与 conf 基线，conf/画像两侧分别翻 PIM_Inter_Cluster.inter_cluster_only；②公开 compare CLI 构造身份全等但缺 configured/缺 vendor 输入/摘要失配/执行图零/含 gaps 的「新侧」；③真实 replay 清单副本改时钟 1.3333→2.0、MAC×2、HOST 开销 100→250 与同组链路逆序；④真实 replay-results 副本删台账 path、改 /other.json、coverage.gaps 置 false、configured 置 "yes"；⑤子 Shell 内激活后 `import torch`、新 step-2 命令重生成两条轨迹到 replay-check 并 sha256 比对 | ①两侧翻旗标均从零错误变为点名拒绝（修复前 RED 复现），真实 4e/1e 配对与 conf_for_profile 零误伤；②五类弱输入全部退出 1 不写报告（修复前均退出 0 渲染相对差表）；③时钟/周期表/HOST 开销失配均点名拒比、链路逆序仍可比（修复前前三个误放、第四个误拒）；④四种字段破坏全部拒绝（修复前均通过），真实包原样通过；⑤torch 2.9.1+cpu 导入成功、64r/1r 重生成 sha256 与冻结资产逐字节一致（db5ac2be…/f1d12a44…）且冻结文件未被覆写 | 通过 | 本次实际验证（2026-11-29 round15 修复前先复现评审探针、修复后复验拦截）；合法对照与真实数据零误伤 |
| 负向探针（形状门拒绝） | 同 v4 conf 但 `trace.path` 换回 `traces/llama2_7b.trace`（num_requests=1） | 首个 prefill 前向即报错「(Tq=726, 初始 KV=0) 不在任何 vendor phase 档位的编译形状适用域内」 | 通过（预期失败） | 本次实际验证（round04 问题1 的 RED 证据：v3 口径在新契约下被正确拒绝） |
| 三方对照报告重生成 | `python scripts/compare_phase_eval.py --old-results <old_chain> --new-results <v4> --sidecar <双档 v2> --oplevel <oplevel 扩展> --m1 <对应档 M1> --stage decode|prefill --out .../compare_report{,_prefill}.md` | 两档报告落盘；端到端段因两侧 request_trace sha256 不同而拒绝给出相对差并逐侧列明负载身份；prefill 档逐算子 roofline 已改用 measurements[prefill] 字节（round05 问题6：P50 2343.0%→3899.9%），缺档时列数据缺口并停止误差统计；round18 起逐算子数值对照还要求 oplevel 源摘要与两侧清单登记的上游基座 IR 摘要一致——历史产物缺身份时该节按数据缺口处理（盘上两份报告为 round05 时点历史快照，重生成行为以当前契约为准） | 通过 | 本次实际验证（round05 问题6 修复后重生成；round18 数据缺口语义由单测与真实 GT 复验钉住） |
| `--vendor-compile` 现场厂商编译 | `python scripts/run_full_pipeline.py --backend genesim --cost-source phase --phase-run-name ours_20261126 --vendor-compile` | GC+L2A 编 `decode/model_layers_0_decode_v2` 25 秒成功（1 成功 0 失败）、全流程退出 0；现场与冻结重放数值一致（130.140） | 通过 | 复用已有验证：实施 4.3.3（2026-11-26 执行，License 可用）；round03 起 P2 默认编 decode+prompt 双图 |

复现命令（按频率约束执行；小时级命令收尾各跑一次，日常勿反复）：
```bash
# 环境激活（每个新 shell）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"

# 新增测试（秒级，可反复）
python -m pytest tests/test_vendor_phase_costs.py tests/test_phase_mapping.py tests/test_run_full_pipeline_phase.py tests/test_compare_phase_eval.py -q
cd /data2/jgfeng_data2/ywci/genesim && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && python -m pytest tests/sim/test_vendor_phase.py -q

# 冻结基准重放（秒级，sidecar 逐字节比对；双档包另可 --simulate 分钟级复跑 v4 仿真）
cd /data2/jgfeng_data2/ywci/flagos-pim-compiler && bash test-results/vendor_phase_gt/replay.sh
bash test-results/vendor_phase_gt_v2/replay.sh            # 双档当前终态（v2 契约）
bash test-results/vendor_phase_gt_v2/replay.sh --simulate # 含 v4 仿真重放（输出目录可配置）

# 主仓快速回归（约 3 分钟，每轮改动后）
python -m pytest tests/ -q -k "not llama2_7b"

# 新链路端到端：冻结重放（旧链路数值一轮约 50 分钟，重放态更快但仍属大命令）
python scripts/run_full_pipeline.py --num-stages 4 --cost-source phase \
    --profile-json test-results/vendor_phase_gt/raw_profilers/profile_relay2gml_graph_28-10-224941_3746148_125107557217600.json \
    --phase-bundle test-results/vendor_phase_gt/bundle

# 旧链路对照（summary 应无 cost_source 键）
python scripts/run_full_pipeline.py --num-stages 4

# 收尾各一次：7B 全量与 genesim 全量
python -m pytest tests/ -q -k "llama2_7b"
cd /data2/jgfeng_data2/ywci/genesim && source /data2/jgfeng_data2/ywci/flagOS-installed/pytorch/env-pytorch.sh && ./run_all.sh
```

　　操作示例（现场编译入口，2026-11-26 已实测执行成功；round03 起默认编 decode+prompt 双图）：
```bash
python scripts/run_full_pipeline.py --backend genesim --cost-source phase \
    --phase-run-name phase_e2e --vendor-compile
# 冻结重放双档（多份 --profile-json 逐对给出，main.log 按线程 ID 自动配对）
python scripts/run_full_pipeline.py --num-stages 4 --cost-source phase \
    --profile-json <decode M1> --profile-json <prompt M1> \
    --phase-bundle <同源 bundle>
```

### 6.3 验收标准对照
　　逐条对照需求文档 §五.3 六条验证标准的结果见表 7。

<p align="center">表 7　验收标准对照</p>  

| 验收标准（需求原文摘要） | 验证方法 | 结论 | 证据 |
|--------------------------|----------|------|------|
| ① 稳定产出 phase 数据并与 Ceva 逐项对上，逻辑通用 | 采集器+证据链校验+守恒核对 | 满足 | Σ逐层=1043458 与 M1 汇总一致（偏差 0）；键为命名规则非 case 硬编码；表 6 重放项 |
| ② 映射在图编译、算子编译、genesim 内一一可追溯 | sidecar 逐条 gml_node_id/label/vendor_layers/join；gaps 显式 | 满足 | 双档各 422 层零歧义、gaps=0、引用闭合（表 6 重放与产物核对项） |
| ③ genesim 维护映射并用 phase 代价评估 | 查表直读实现（候选丙的硬件参数内核吸收进 conf） | 满足 | `test_engine_cycles_override_static_phase` 等 94 例（表 6，round12 时点实测） |
| ④ 代价表与仿真对齐，粒度完成切换 | 两态对照+`cost_source` 声明+执行图台账 | 满足 | 表 6 端到端与两态对照项 |
| ⑤ genesim Ceva conf 与 GS 输出一致 | `ceva.parameter_sources` 逐项 gs_output 条目核销 | 满足 | conf 与 contracts 镜像各 6 条（本次核对在盘）；口径存疑项只登记列咨询 |
| ⑥ 原有功能回归通过 | 回归命令按频率执行 | 满足 | 表 6 快速回归/7B/受影响面/run_all 各项 |

### 6.4 评审情况
　　本需求共进行 23 轮评审，形成 120 条报告项（round01 7 条、round02 2 条、round03 9 条、round04 10 条、round05 9 条、round06 8 条、round07 7 条、round08 5 条、round09 4 条、round10 5 条、round11 4 条、round12 4 条、round13 5 条、round14 6 条、round15 6 条、round16 3 条、round17 4 条、round18 2 条、round19 4 条、round20 3 条、round21 5 条：高 2/中 2/低 1；round22 4 条：中 2/低 2，修复进程未运行；round23 4 条：round22 同四项经独立复现确认）。round01–14 已全部修复或按实证处置；round16 与 round17 问题 1–3 同源（跨产物同源/有效身份/策略命令），合并按 round17 处置并全部修复；round15 的 6 项问题全部修复——画像—conf 链路同步契约覆盖 CommLink 消费的完整字段集（路由旗标 intra/inter_cluster_only 纳入按名配对后的逐键校验、省略键按 CommLink 默认值归一、字段清单与 CommLink 字段集由测试锁死，conf/画像两侧翻旗标从零错误变为点名拒绝且真实 4e/1e 配对零误伤），phase 结果包验收收敛为两入口共用契约（contracts.vendor_phase.verify_phase_results_contract 由主流程仿真后与对照报告生成前共同调用：configured 严格为真、台账与输入登记 path 非空字符串且一致、摘要形态合法且同源、执行图落值正整数、coverage.gaps 非布尔整数零、gaps 空列表——独立对照不再只信 summary 自报，对照测试夹具同步合法化），对照可比身份升级为计时语义规范化投影（时钟、完整周期表、区域系数、主机模型、HOST 中转开销逐项入身份，链路按名规范化排序后比较——跨时钟/跨单价误放与合法链路重排误拒同时消除，真实 replay 清单自对照可比），结果包与对照的末端验收补齐台账 path 与布尔计数反例（删台账 path/指他源/coverage.gaps 置 false/configured 置真值字符串全部拒绝），techdoc-ceva 命令块环境生命周期贯通（需主仓 Python 的每个子 Shell 内部激活、冻结轨迹重跑核对输出到 traces/replay-check/ 新位置并比对 sha256、原冻结文件只读），本文档遗留引言、评审计数、缺陷声明与一致性清单按当轮基线整体重建（消除「头部 round14、遗留段十三轮 79 项」的基线矛盾）。其中 round15 问题2/3/4 证明 round13–14 的结果包与身份修复仍留旁路，复发链与根因如下：round13 问题4→round14 问题4→round15 问题4 三轮递进的复发原因一致——每轮只把当轮探针命中的字段加判断，「必需字段、类型与跨字段相等关系的集中契约」始终没有建立，且对照入口另立简化判据；round04 问题7→round14 问题2→round15 问题3 的身份递进复发原因是可比身份始终手工挑子集（先只轨迹、再三键+两个命名字段），没有从「所有影响计时的生效配置」建立语义投影，链路比较混入序列化顺序；round14 问题5→round15 问题5 的复发原因是「cwd 显式化」被当成「环境贯通」，环境生命周期从未进入命令验收。该轮在各自根因处闭合（共享单点契约、计时语义字段域、子 Shell 内激活+输出路径断言），真实数据零行为变化由 GT 逐字节重放与端到端 12.938 复现证明。round16→round17 的三项复发（对照包跨产物同源、有效运行身份、策略命令）证明 round15 的闭合仍停在「清单内部自洽」与「对照器侧字段域」：round17 把对照验收对象升为完整对照包（旧侧角色/命令行 sidecar 内容摘要三方绑定/oplevel 层级与逐算子类型/M1 档位互相咬合，共享契约经 expected_vendor_sha256 同时服务主流程与公开对照）、把可比身份生产移到结果生产端（genesim _effective_run_identity 唯一真源写入 run_manifest.effective_run_identity，对照器白名单删除、只消费规范化身份块，截取/机器形状/调度边界/路由六类探针逐项拒比且等价配置不误拒，两仓语义跨仓同语料锁死）、把策略报告复现收口到单一泳道清单（strategy 阶段实际执行四泳道、聚合配置删除、表 2 覆盖关系静态测试钉住），另清理两处废止语义执行说明；真实 replay-results 换 sidecar 反例退出 1、--simulate 清单携带身份且 12.938 复现、GT 逐字节重放一致。round18 的两项复发（对照包仍信局部自报、有效身份漏计时参数）证明 round17 的闭合仍留在成员级检查与手挑字段子集：round18 把对照包升为五成员内容同源契约（旧侧清单须证明未配置未消费 vendor phase；生产端清单登记精化身份清单的上游基座 IR 摘要，oplevel 源摘要必须与两侧登记一致——同类型异源拒绝、缺身份历史产物按数据缺口处理不放行数值）、把身份计时投影改为直接复用运行摘要（_ceva_cpu_model_summary/_ceva_cost_model_summary+元素宽度，schema_version=2 世代标记），字段全集由「CEVA_REQUIRED_SOURCE_PATHS→身份字段路径」完备映射静态测试对账（唯一豁免容量类）；复制 vendor 结果删标签、异源 oplevel 摘要+放大字节、七字段计时参数逐一变化均在报告生成前/可比判定处拒绝，真实 GT 资产合法包零误伤、--simulate 清单携带 v2 身份且 12.938 复现、GT 逐字节重放一致。round19 的四项复发（单侧缺上游证据仍出数值、部分身份被判完整、运行状态混入身份、文档基线残留）证明 round18 的闭合仍留三态契约被压缩成布尔、schema 只映射字段全集不验失败语义、身份复用完整运行摘要不分层三处缺口：round19 把 oplevel 源身份收紧为双侧登记强绑定（任一侧缺 upstream_ir_sha256 即数据缺口、双侧登记且一致才放行逐算子数值，可核验失配仍在报告生成前退出），为有效运行身份建立 schema v2 必需字段树并在生产登记（genesim build_ceva_run_manifest 拒绝部分身份字典）与公开对照（主仓共享结果契约拒绝携带 v2 部分身份的结果包、_comparability 对任一侧缺失/空值/旧世代判不可核验）两端共同执行（两仓镜像树由跨仓测试锁死），身份计时投影改为静态配置投影（_ceva_cost_model_summary 拆 observe_runtime 两层：运行期循环升级观测留给 CEVA 验证、身份不消费——vendor 命中与旧链执行的运行态差异不再误拒同配置对照），本文档全部当前状态位置（头部/1.3/表 6 证据列/6.4/表 8/遗留总结/核对清单）按 round19 基线一次性重建；单侧缺失两方向、双侧同缺必需路径矩阵、真实短循环升级探针、部分身份结果包全部先 RED 复现再修复复验，真实 GT 资产零误伤、--simulate 清单携带完整 v2 身份且 12.938 复现、GT 逐字节重放一致。round20 的三项复发（负载摘要可伪造、身份树只验字段存在、验证计数同文矛盾）证明 round19 的闭合仍留三个缺口：round19 把包级同源收紧到 vendor sidecar/oplevel/M1，三个共有负载输入（request_trace/model_ir/placement_sidecar）始终绕过摘要契约——本轮把「非空 path+合法 64 位十六进制摘要」判据单点化（contracts.vendor_phase 的 WORKLOAD_INPUT_KEYS/workload_input_identity_errors），在 genesim 快照登记（内存条目摘要形态）、主流程结果验收（共享契约）与公开对照（非法即报告生成前退出）统一应用，聚合/roofline 经委托复用同一判据，缺失仍按数据缺口、合法摘要路径迁移正例钉住；必需字段树升级为语义 schema——标量叶类型（布尔与整数严格区分）/有限性/字符串与容器内容/周期表与区域系数的正式必需键（conf/画像键全集，至少覆盖、超集合法，两仓镜像锁+键集钉死测试双向固定）/逐请求数组长度与元素类型/schema_version 整数世代，在生产投影、登记边界、共享验收、对照消费四层同树执行（两侧时钟空列表/空周期表且实际单价不同的评审探针修复后报告生成前退出）；techdoc 当前计数以实施 7.3 当轮记录为唯一来源重建，一致性清单落实为机械文本校验测试（tests/test_phase_eval_doc_consistency.py，表 6 的 796/801 并存由该测试直接拦截）。三个反例全部先 RED 复现再修复复验，真实 GT 资产零误伤（--simulate 12.938 复现、重放清单实际通过语义 schema 登记）、GT 逐字节重放一致。round14 的 6 项问题（主缓冲名字证据必需化、负载三键+运行域可比身份、五件必需产物交付检查、结果包字段契约、命令块子 Shell 切仓、GT 模板来源对齐）与 round13 的 5 项问题（缺档 M1 可对照、互证清单缺负载、多 attempt 错取首项、缺失清单判通过、文档计数漂移）亦全部修复，细节见表 8 与实施文档 7.1。Q10 类实验排期事项（当前 phase 域六类实验矩阵与逐档 sidecar 数据契约）不属代码缺陷，维持待用户裁决。round21 的五项问题（档位身份同步、展开图调度、入口错误出口、契约世代叙述、收割选中语义）证明 12-01 内存重构与档位切换两轮跨仓变更各自留了跟随缺口：本轮把组派发就绪核验落到「外部在途边数必须为 0」的精确不变量（同资源出边在前驱 op_done 同步到达是判据成立的结构基础），把档位钉住测试的身份来源统一到 conf 记录，把「叙述与常量同步」「收割与聚合同源」固化为两仓机械校验；GT simulate 链路自 12-01 起的断裂（模板 YAML 化+调度器崩溃）一并修复，全套 1751 例定位并关闭 bw-model 登记的两个审计失败。代码侧当前无未修复评审项；K6（共享编译缓存漂移）与 Q10/Q11 等外部裁决项见第八节。各轮核心问题与最终状态见表 8。

<p align="center">表 8　评审问题与修复状态</p>  

| 轮次 | 核心问题 | 修复状态 | 最终证据 |
|------|----------|----------|----------|
| round01-1（严重） | TP 展开分片静默丢失 vendor 代价，台账不可见 | 已修复并闭环 | 四切向继承+执行图守卫；端到端台账 10368/4608、4 专项单测 |
| round01-2（中） | absorbed 算子疑似双重计费 | 已按根因加固 | 实证双计不成立（空 trace 零计费）；一致性守卫+2 单测 |
| round01-3（中） | 收尾回归证据缺口（run_all 未落档） | 已修复并闭环 | run_all 补跑退出码 0（实施 7.3）；文档改代码/验收分述 |
| round01-4/5/6/7（低） | 字节缺失契约矛盾、旧链路 manifest 空键、测试计数失实、折行违例 | 已修复 | 采集侧缺失即报错；条件键写法；collect-only 订正；折行规范 |
| round02-1（低） | P2 差集扫描域编译前固化，新槽误报 | 已修复 | after 快照编译后重取全量槽；不 mock 用例先红后绿 |
| round02-2（低） | old_chain 快照为修复前 schema，误导审计 | 已处置（文档标注） | 重导实证不可行（placement 已覆盖、约 50 分钟、覆写证据产物）；4.3.2 时点标注+Q7 |
| round03-1/2（严重） | 双档合并引用悬空（34,048 条）与异频被接受；HOST↔PIM 带宽 GB/s 与 Gbit/s 混用（差 8 倍） | 已修复 | phase_key 规范键+schema 引用/异频校验+真实 sidecar 重导（0 悬空）；两仓画像/conf 统一 256 Gbit/s+roofline ×8+手算夹具互证 |
| round03-3/4（高） | 算子编译身份未绑定；双档未接入主入口、回退漏记 | 已修复 | provenance.opcompiler+装载交叉校验；P2 双图编译+--profile-json 可重复+运行时双向回退台账 |
| round03-5/6/7（高） | 结构性算子按类型清零；画像与 conf 漂移（同步测试红）；GENESIM_PROFILE 未达最终仿真 | 已修复 | 恢复设计 4.2 旧链路计费；画像真值统一修正后同步测试参数化转绿；conf_for_profile 贯通 run_all 最终仿真 |
| round03-8（高） | 对照器把双档求和对单份 M1、硬编码 422 层 | 已修复 | --stage 按档核算+M1 同源校验+设备系数双列 |
| round03-9（中） | 两份 techdoc 冻结在旧时点、含占位命令 | 已修复 | 本文与 techdoc-ceva-perf-bottleneck 按 round03 终态刷新，历史数据分域标注 |
| round04（严重×3/高×4/中×3） | phase 代价无形状身份且 prefill/decode 互退掩盖缺失；run_all 场景变量（轨迹/放置/画像）未进最终仿真、精化缓存不含画像；conf 省略双工键使运行时语义与画像相反；聚合不可由引用重算；编译身份集合比较可交换；Host 带宽来源未按适用域标定；报告跨域矛盾与失效命令；DMA 基值漏乘搬运数；INT8 核数多乘 1e3；冻结资产被 .gitignore 排除 | 已全部修复 | staged_profiles.shape+运行时形状门（互退废止）；write_scenario_conf 唯一场景入口贯通 run_all 与主流程 --profile；conf 显式半双工+同步测试经 CommLink.from_dict；vendor_layers 结构化引用（phase+share）两仓重算校验；pimir_sha256_by_op 逐键比较；来源台账分域订正+尺寸曲线夹具；techdoc 分域重写+对照报告按档重生成且跨负载拒绝混算；观测公式乘搬运数并重生成；核数公式订正并进报告；.gitignore 白名单放行重放资产与汇总契约 |
| round05（严重×2/高×4+1 待排期/中×2） | 场景解析返回相对串被拼出 conf/conf/ 双前缀（新旧链路仿真前必失败）；消费端契约只镜像聚合校验（异频/异规格可绕过）；映射签名不含算子形状（跨块错绑静默复制）；场景身份按文件名与部分摘要配对；编译身份允许子集；对照器 prefill 档取 decode 字节；当前域无六类矩阵（转 Q10）；重放资产停于单档旧档；聚合校验写死 sum（max 入口必败） | 已修复 8 条 + 1 条转 Q10 待排期 | conf_for_profile 返回绝对 Path 且主流程全下游从同一对象派生（三分支 main() 实测定位到存在配置）；genesim 消费端完整镜像契约+两仓同语料等价测试（20 例正反语料逐字段一致）；映射签名含全局输入输出形状；场景身份按内容配对；身份改全集精确双射；对照器按档取数并重生成两档报告；另建 vendor_phase_gt_v2 双档重放包；聚合校验按 aggregation 分派 sum/max |
| round06（严重×2/高×4/中×1/低×1） | sidecar 未绑定运行场景（异 Engine/异精度静默生效）；直接映射绕过形状校验（GML 不变 IR 全块异形仍 gaps=0）；重放模板全双工（当前基线失真）；1e 画像计算单价 4 倍违背等总算力基准、roofline 把 0.8T 写成 DIMM 聚合；当前域扫描未接线（转 Q10）；聚合器硬编码目录漏 strategy-pp*、逐点证据不可交付审计；公共入口相对路径误失败（含 K4）；本文档轮次/计数/完成度自相矛盾 | 已修复 7 条 + 问题5 维持 Q10 待排期 | 装载入口增运行域校验（Engine 数/规格/精度/设备系数档位，1e+4e sidecar 显式拒绝，含 6 例正反测试与真实半双工重放验证）；直接 join 消费 M1 逐层输入形状证据（head 家族允许头切片、其余规范维全等，评审探针 [7,8192] 全块错形实测进 gaps，合法数据零行为变化）；重放模板链路由当前基础 conf 重新生成+消费者级测试钉住，半双工重放 12.938/159.689/1.391 复现；1e 计算单价与 4e 同精度对齐+roofline 分域（核内 0.8T/外部接口 512 BPC/Host 实测档）；tune 配置增 vendor_phase_file/vendor_device_factors 接线（扫描点身份入契约）；聚合目录按 best.json 派生+逐点校验+manifest 摘要内嵌+.gitignore 最小证据放行；公共入口路径一次性规范化（K4 关闭）；本文档按 round06 基线统一重生成 |
| round07（严重×1/高×4/中×1/低×1） | 直接映射只比首输入（第二输入/输出异形仍 gaps=0、错绑实测档位）；sim_key 不含代价来源身份（换 sidecar/改设备系数复用旧结果）；--skip-simulation 在 P1–P3 前返回（phase 态假成功）+phase 与 ab-compare 代价源不一致；精化复用只比算子编号（跨画像/异内容 IR 混用陈旧成本）；扫描未进相位域（黑盒不随档位变化，转 Q10）；通信占比分母混用（68% 冒充 summary 43.3%）；两份 techdoc 与环境记录混用历史口径 | 已修复 6 条 + 问题5 维持 Q10 待裁决 | 直接 join 消费全部输入+输出缓冲形状证据（采集器提取 original_output_buffer_data，head 家族输入输出均允许头切片、多相层按节点聚合，评审反例实测进 gaps、双档真实数据零新 gaps、GT 重放逐字节一致）；sim_key v2 绑 sidecar 内容 SHA256+规范化设备系数（五组换键测试+fast 缓存换源重跑端到端）；P1–P3 先于 skip 返回、phase+ab-compare 显式拒绝（main() 级 3 用例）；精化产物落内容寻址身份清单（源 IR/画像/放置/融合清单/seq_len/ir_level/工具源码，run_full_pipeline 与 run_all 共用 --check-fresh，四组场景测试）；示例 YAML 注明黑盒换算口径与 1e/4e 运行域约束；通信占比分口径命名（服务占比 43.3%/服务÷墙钟 68.3%）；techdoc 计数/L12/完成度与环境记录按 round07 终态订正 |
| round08（严重×2/高×1/中×2） | 特殊映射绕过形状校验（RoPE 分摊不经验证器、输入数量不核对：RoPE 输出错形/VECTOR_ADD 删第二输入仍 gaps=0、2048/64 条目照发）；缺映射仍声明相位生效（装载只信自报 gaps、不反查应映射而未出现的算子：只含 RMSNORM 的 sidecar 仍 cost_source=vendor_phase、GEMM 静默走旧链路）；精化身份漏算子编译链（FLAGTREE_PREFIX 换装不换身份、opcompiler_bridge 与 FlagTree 工具内容不在清单）；链路配对缺项且依赖顺序（缺整表不报错、合法逆序误报 18 项）；时钟分档命令空跑（`run_ceva_bench.sh clock` 退出 0 零任务） | 已修复 5 条 | 统一形状身份验证器（直接 join/RoPE 份额归属/复制锚定共用：全部输入输出形状域+输入数量对厂商图入边数核对，rope/mask 的 cos/sin/掩码常量表边显式豁免；评审反例实测 RoPE 输出/输入错形 gaps=2050、VA 删第二输入 gaps=66、GEMM 冗余输入 gaps=239，双档真实数据零新 gaps、GT 重放逐字节一致）；装载端按当前 IR+放置 absorbed+QUANT 块域重算互斥完备分区（缺条目/状态与类型放置不一致拒绝、coverage 计数由分区派生，真实 sidecar 分区精确闭合 6852=291+32+1+6528）；精化工具链身份纳入 opcompiler_bridge 全部源码与 FlagTree 工具选择/内容（文件级读取不初始化运行环境，check-fresh 子进程在裸环境验证）；链路配对强制两侧列表+按名稳定配对（缺整表/错误类型/单项缺失/重名报错、合法重排零误报，前置配对与最终校验双断言）；run_ceva_bench 阶段→任务单一映射（clock 展开五档、未知阶段/零任务非零退出，桩测试钉住） |
| round09（严重×1/高×2/中×1） | 逐头切片校验过宽（`_dims_domain_ok` 只查秩/体积整除/末维整除：真实 decode GT 6,144 个逐头算子特征维 128→64 后仍 gaps=0、op16/op14 周期原样错绑，公开 build_sidecar 同样接受；`_consumes_dq_slice` 同按体积整除）；精化身份未闭合（`_tool_sha256` 不读 contracts/op_semantics.py——改变其内容前后身份相同；`refine_identity_matches` 只核输入身份与产物存在性——篡改输出 IR+sidecar 后真实 --check-fresh 仍退出 0）；双档覆盖校验缺层（schema 只拒"携带未登记档位"、分区只查 bool(stages)：删单算子 prefill 档后 loaded=3、missing=[]、cost_source=vendor_phase，直到执行 select_vendor_stage(1024) 才失败）；techdoc 证据失真（表 6 仍列 round07 计数、表 4/7 仍写 56 例、宣称 round08 未重跑 --simulate 与实施记录矛盾、六目标全"已完成"与文末"部分完成"冲突） | 已修复 4 条 | 逐头合法域由 IR 顶层 num_heads 推导：切片关系收紧为「秩相同+前缀维全等+厂商末维==IR 末维×头数」，DQ 归属复用同一关系（全量=规范维全等），直接 join/RoPE/复制共用（评审反例实测：真实 GT 128→64 篡改 gaps=4097、公开导出同拦；合法对照 gaps=0、GT 重放逐字节一致）；精化身份复用驱动 `_graph_source_digest`（contracts/graph/comm/memory/runtime/opcompiler_bridge/genesim_bridge+paths.json 全入摘要）并落产物内容摘要与 sidecar 绑定路径（篡改输出 IR/sidecar、换绑路径、契约源码变化均判陈旧重精化，--check-fresh 不初始化运行环境不变）；双档覆盖按「算子 × 档位」三层门禁（导出 schema、合并器、genesim 装载分区都要求每个可映射算子覆盖 staged_profiles 登记的全部档位，删 decode/删 prefill 启动即拒、单档登记单档覆盖合法、absorbed/non_gml/域外豁免不受影响）；本文档与 techdoc-ceva 按当前实施记录统一刷新（计数、证据状态、目标完成度与遗留清单同源，"已完成"限定代码与资产侧） |
| round10（严重×1/高×3/中×1） | 形状匹配非双射（`_shape_failure` 只要求每个 IR 输入/输出各自命中任一厂商缓冲：真实 decode GT add_1 第二主输入改 [7,8192] 后仍 gaps=0、op14 保留 70 周期——多个 IR 输入可重复命中同一缓冲，另一主缓冲失配不影响放行）；缺档判定留绕行（genesim 分区 `has_tier` 混载「带厂商代价」与「档位完整」两种语义：MODEL_INPUT 只带 decode 档逃过结构性禁入还被落值，消费端镜像漏主仓已有的缺档检查）；单档系数未裁剪（默认 4e conf 双档系数配 decode 单档 sidecar 被「声明了不存在档位」拒绝，文档承诺的单档重放在默认环境不可用）；DMA 缺失按零求和（`_extract_entry` 求和时过滤缺失分项：删 data 分项后 15→11 且 missing_fields 为空）；证据链多点漂移（1e conf 头部/时钟/乘法器台账与生效值矛盾、calib 报告 6020/6016 被写成 6018/6018、111.png 被当成 32 GB/s 直接证据而图中最大标注 16.88 GB/s、techdoc 基线与 L9/K5 状态过期） | 已修复 5 条 | 主缓冲一一匹配（`_bijective_match`+主缓冲集合：BufferDim 携带缓冲名与量化元数据旗标，sf/zp 元数据、相位内部中间缓冲（名字以节点 label 开头）、常量表家族的表缓冲显式豁免，同名缓冲跨相去重；真实 GT 探针 gaps=33 不再错绑、合法对照零行为变化）；装载分区拆分 has_evidence/covers_all 两判据+消费端补缺档镜像+落值只遍历分区确认的 vendor 集合（仅 decode/仅 prefill 的结构性条目启动即拒）；设备系数按活跃档位投影（真实 4e conf 的 decode 单档/prefill 单档/双档三组合法装载、未知档位仍显式拒绝）；四类 DMA 分项升必需字段（缺失采集现场点名报错，真实 422×3 层全带分项零行为变化）；conf/画像/techdoc 证据台账按实际校准报告与图片内容订正（6020/6016、111.png 分域登记、L9 拆 K5 已串行化/K6 开放、验证基线取 round10） |
| round11（严重×1/高×1/中×2） | DQ 特殊归属保留「有形状才检查」旁路（仅一个 DQ 缺 gml original_shape、其余 DQ 仍推出全局编译窗口时直接跳到周期比例分摊：mini world 与真实 decode GT 删单 DQ 形状均 gaps=0，四个相位仍复制给 32 块）；设备系数跨标定形状复用（`stage→float` 无标定身份：prefill 编译身份改 seq=128 后仍装载并乘 2.84636）；INT8 核数无据翻倍（`compute_tflops_needed×2`：目标 5000 tok/s 返回 3 核、同操作量手算 2 核）；旧域 roofline 互证输入未交付（报告引用的 bandwidth_merged.jsonl 被忽略、无生成脚本，`--sweep-jsonl` 指向不存在文件仍退出 0 静默丢互证） | 已修复 4 条 | DQ 自身证据纳入共享验证器（gml original_shape+M1 主输出缓冲+消费者切片关系任一缺失/不同域即 gaps，导出 CLI 非空 gaps 非零退出、gaps 按 (op_id,reason) 合并不再折叠；真实 GT 删单 DQ 形状探针 gaps=2 且全图 0 引用该组相位、合法双档重放逐字节一致）；设备系数升级带标定身份记录（factor/shape/engines_per_dpu/engine_spec/workload/device_cycles/analyzer_cycles/analyzer_replicas，装载层与 sidecar 活跃档位精确匹配、factor 须可由证据重算、裸数值拒绝；真实 conf+sidecar 装载数值不变、seq=128 启动即拒、端到端重放 12.938 复现，conf/重放模板/tune 解析同步）；INT8 核数同单位直除（5000 tok/s 手算 FP16=6/INT8=2 对齐，报告文案同步）；互证输入由聚合入口从 sweep-bandwidth* 泳道生成 roofline_sweep_input.jsonl（逐点带 sim_key+summary/manifest 摘要、入交付白名单，roofline.md 按新链重生成，缺输入/空/无成功点非零退出、未声明明确标注未互证） |
| round12（高×2/中×2） | 重放绕过缺口门禁（`--self-check` 分支快照逐字节一致即返回 0，非空 gaps 的退出检查在普通写盘分支末端，含缺口快照被误报重放成功）；系数身份仍可换绑（`_vendor_device_factors` 只比较形状与两个硬件字段，workload 仅查键存在、analyzer_cycles 只进比值重算，换负载文本+device/analyzer 同乘 2 仍装载且数值不变）；互证输入缺证据门禁（`write_roofline_input` 对 success 行无条件收行，无 sim_key/summary/manifest 的点也成互证输入，roofline CLI 不核对来源身份即纳入覆盖区间）；技术文档基线漂移（头部/1.3/6.1 停在 round10 而正文已含 round11，完成度声明与入口绕行反例不符） | 已修复 4 条 | 验收门禁提升为所有出口共用前置（含缺口的快照重放非零退出，三类缺口家族参数化用例）；系数记录升级完整标定身份（m1_sha256 与 sidecar 该档 profile 摘要互证、analyzer_cycles 与该档 phase 总量互证、结构化负载口径 stage/图族绑定、device_counters 证据文件可读+摘要一致+device_cycles 可由其重算，conf/重放模板/tune 深合并杂交旁路一并整体替换）；互证输入一行级证据契约由聚合出口与 roofline 入口共用执行（缺证据点剔除并告警、任一无效行非零退出，真实 5 行资产仍通过）；两份 techdoc 以 round12 基线重建并增加文档一致性核对清单 |
| round13（高×1/中×3/低×1） | 缺档 M1 仍可对照（`_stage_m1_binding` 对 staged_profiles 存在但无目标档返回 None、`_verify_m1_matches_stage` 仅在绑定非空且带摘要时检查——单档 GT 指定 `--stage prefill` 退出 0 并写出「0 层对 M1 1,043,458、偏差 -100%」的失真报告）；互证清单缺负载仍放行（证据契约只要求 manifest_inputs 非空且现有键合法，缺 request_trace 的部分清单生成互证行并被 roofline 纳入覆盖区间，summary 指标无有限性检查）；多 attempt 结果错取首项（`_find_result_file` 按名称排序无条件返回首个 attempt、`SweepPoint.to_json()` 丢弃 `paths.sim_dir`——同键两个合法结果时 30 tok/s 被错写成首目录的 10 tok/s 并错绑轨迹摘要，tune 聚合同样忽略 best.json 已带的选中身份）；缺失清单仍判端到端通过（`_verify_phase_eval_results` 仅在 run_manifest.json 存在时读取检查，空结果目录凭 summary 自报 cost_source 即通过）；技术文档证据计数漂移（表 4/6/7 仍写 87/162/167 例与 round11 的 2426/849，与实施文档 round12 的 170/94/2435/856 不同源） | 已修复 5 条 | 档位证据严格解析入口（当前格式缺档/重复档/缺摘要在报告生成前非零退出，历史单档走顶层回退并同样要求 path+sha256；「单档选另一档/双档各合法/绑定缺摘要/历史单档兼容/重复档」公开 CLI 用例钉住，合法方向报告数字不变）；互证契约按名称声明必要输入（request_trace/model_ir/placement_sidecar 逐项 path+64 位十六进制 sha256、吞吐与总时延须有限，聚合端剔除告警、消费端逐行非零退出，真实 5 行资产 rc=0 且覆盖区间不变）；结果身份改为声明驱动（扫描序列化带出选中 attempt 的 sim_dir，聚合/互证/tune 三端核对声明身份属于该 sim_key 后取数，未声明且多目录显式报不可判定，单 attempt 历史记录兼容）；phase 结果包最小契约集中在仿真后校验（清单必须存在且可解析、configured 台账、inputs.vendor_phase 与台账 sha256 同源、执行图落值非零、gaps 空——缺失清单/损坏 JSON/未配置台账/来源断链/空执行图/含 gaps 六类反例）；本文档按 round13 基线重建表 4/6/7 与 6.4/文末全部计数引用 |
| round14（高×3/中×2/低×1） | 缓冲身份缺失仍映射（`_layer_buffer_dims` 把缺失 orig_buff_name 转空串、`_main_buffers` 把空串当合法名字参与集合与去重——真实 decode GT 删除 RMSNorm_params_25 全部缓冲名后公开导出仍 422 层/6560 算子/gaps=0）；对照只核轨迹身份（`_trace_identity` 只读 request_trace，换模型/放置/硬件条件的数字被写成同一实验的新旧链路差异）；扫描原始证据未交付（`test-results/ceva-bench/*` 整体排除 sweep-* 父目录，子级否定规则无法穿透，六类扫描逐点证据停留本机）；结果包缺字段仍放行（`if ledger_sha` 只在为真时比对、`or []` 把缺失 gaps/coverage 当空集合——删台账 sha256/删 gaps 与 coverage 均通过）；复现命令缺切仓（注释中的仓名不改变进程工作目录，序列无法依序重跑）；派生证据未同步（重放模板样本数 6018/6018 滞后于 calib_report 的 6020/6016，techdoc-ceva 头部停在 round12） | 已修复 6 条 | 名字证据必需化（元数据旗标优先豁免，无名且无旗标即角色不可判定进 gaps，四条归属路径共用；真实探针 33 条 gaps 退出 1，GT 重放逐字节一致）；统一可比身份（负载三键+hardware+comm links 逐项核对、缺口逐条列明，新侧 cost_source 门禁，vendor_phase 输入显式排除）；交付可见性（REQUIRED_RESULT_FILES 五件产物统一声明，聚合/白名单/--check-delivery 同源消费，可见文件 39→245）；必需字段契约前置（64 位摘要且一致、正整数落值、两处 gaps 存在且空，真实包合法对照通过）；命令块子 Shell 切仓+命令级冒烟核对（轨迹重生成 sha256 一致）；模板 38 条来源字段与当前 conf 逐字对齐+SHA256SUMS/环境记录/修订链同步 （--simulate 12.938 复现） |
| round15（高×3/中×2/低×1） | 链路旗标漏检（`_LINK_SEMANTIC_KEYS` 只含名称/端点/带宽/延迟/双工且注释错误声称 CommLink 不消费——conf 侧 PIM_Inter_Cluster.inter_cluster_only 翻 false 后投影仍零错误，跨设备选路把专用链路当普通直连候选）；对照入口信任自报（公开 `compare_phase_eval.main()` 只查 summary.cost_source，不查 configured 台账/inputs.vendor_phase/执行图/gaps——缺台账的「新侧」退出 0 渲染相对差表）；可比身份投影不全（只比 manifest.hardware 与原始 links 数组——新侧时钟 1.3333→2.0、MAC 加倍仍可比，同组链路逆序反而不可比）；结果路径可缺位（`_verify_phase_eval_results` 不读台账 path、coverage.gaps 的 isinstance(int) 接受布尔——删台账 path/改 /other.json/gaps 置 false 均通过）；命令环境未贯通（激活只在第 0 步子 Shell、退出即丢——后续子 Shell `import torch` 失败；轨迹 `--output` 指向冻结资产与「输出到新位置」注释不符）；文档轮次计数残留（头部/表 8/清单取 round14，第 378 行仍写「十三轮评审 79 项」只概述 round13） | 已修复 6 条 | 链路语义字段扩为 CommLink 完整字段集+默认值归一+字段锁测试（旗标两方向失配点名拒绝，真实 4e/1e 零误伤）；结果包验收下沉 contracts.vendor_phase.verify_phase_results_contract 两入口共用（对照夹具合法化，六类 CLI 反例全拒）；计时语义规范化投影（时钟/周期表/区域系数/主机模型/HOST 开销入身份、链路按名归一排序，真实清单自对照可比）；字段契约集中定义（path 一致且非空、非布尔整数计数、configured 严格为真，参数化 16 反例）；命令块子 Shell 内激活+轨迹重放输出 replay-check 新位置 sha256 比对（冻结资产只读）；本文档按 round15 基线整体重建六处一致性面（GT 重放逐字节一致、--simulate 12.938 复现、快速回归 2484 全绿） |
| round16+17（高×2/中×1/低×1，同源合并按 round17 处置） | 对照输入未同源绑定（共享契约只验证 summary+manifest 内部自洽——台账与输入登记同改另一份合法摘要、命令行 sidecar 不变仍退出 0 出报告；旧侧标 vendor_phase 仍写「pimmlir 估算」列；oplevel 改 source_ir 路径与 op1 类型仍退出 0）；有效运行身份漏检（`_result_identity` 手工白名单不含 trace.num_requests 截取、system.num_pim_devices、并发/重叠/微批与跨簇路由——六类探针均 (True, [])）；策略命令缺三档（techdoc 第 3 步只执行 pp2，公开 strategy 阶段跑未被报告引用的聚合配置，表 2 的 pp8/pp16/pp32 无生成命令）；执行说明残留旧语义（P2 文档仍写 prefill 段整体回退 decode 档、run_all 步骤摘要仍显 ttir ∥ pimir） | 已修复 4 条 | 对照验收对象升为完整对照包：旧侧角色门禁（cost_source 只允许缺省或 pimmlir）、共享契约增 expected_vendor_sha256 三方绑定（主流程传 P3 产物摘要、公开对照传 --sidecar 字节摘要）、oplevel 绑定（ir_level 层级+共有 op_id 的 op_type 逐个核对+生产 schema 增 source_ir_sha256）；可比身份收口生产端唯一真源：genesim `_effective_run_identity`（截取后请求边界/完整设备×簇形状/生效计时调度边界/路由/计时配置）写入 run_manifest.effective_run_identity，对照器删除白名单只消费该块、差异按字段路径逐项列差，两仓语义跨仓同语料锁死；策略泳道清单统一驱动：strategy 阶段实际执行四泳道（tp16_pp4 复用 baseline），聚合配置删除，techdoc 只调用公开入口且表 2 覆盖关系静态测试钉住；两处废止语义说明按当前契约改写并测试钉住（真实 replay-results 换 sidecar 反例退出 1、--simulate 清单携带身份且 12.938 复现） |
| round18（高×2，两项均为第 3 次复发的族级收口） | 对照包仍信局部自报（`_verify_old_chain_role` 只读旧侧 summary.cost_source，不检查清单 vendor 输入与消费台账——复制合法新侧删 summary 标签即冒充旧侧出 +0.00% 相对差；`_verify_oplevel_binding` 对 source_ir_sha256 只在存在时核形态、不与任何对端内容身份比较——同 op_id/op_type 的异源 oplevel 自报合法摘要并放大测量字节仍退出 0 采用 3,000,000 cycles）；有效身份漏计时参数（`_effective_run_identity` 手挑子集漏 system.num_cpus 与 pim.compile 的 mac_width/tile_size/chunk_size/max_bulk_transfer_bytes/bytes_per_element/use_long_loop_counts 及 tensor_pu_config.multipliers——七个值逐一变化身份完全相等、七次比较均 (True,[])，且这些字段是 CEVA_REQUIRED_SOURCE_PATHS 正式必需参数并被 CPUModel/相位工作量/DMA 分段实际消费） | 已修复 2 条 | 五成员包级内容同源契约：旧侧清单证据（inputs.vendor_phase 登记或 configured 台账即拒，历史空 configured:false 键不误伤）、生产端 build_ceva_run_manifest 登记上游基座 IR 摘要（精化身份清单 out_ir_sha256 自证绑定才采纳）、oplevel 源摘要与两侧登记上游强绑定（异源/矛盾/形态非法退出 1，缺身份按数据缺口停止数值对照）；身份计时投影复用运行摘要（schema_version=2+bytes_per_element+cost_model 摘要全集），「必需参数→身份字段路径」完备映射静态测试对账字段全集（唯一豁免容量类），真实调度器七字段探针逐项拒比、等价配置不误拒 |
| round19（高×2/中×2，前三项为第 4 次复发的族级变体） | 单侧缺上游证据仍出数值（`_verify_oplevel_source` 以 `return bool(declared)` 收口——只有一侧登记 upstream_ir_sha256 且与 oplevel 相符即判已核验，删除旧侧或新侧任一登记，公开对照均退出 0 生成 op1 数值行与 P50/P90，不放行既定的数据缺口）；部分身份被判完整（`_comparability` 只对身份块已有键做递归差集、不验 schema v2 必需字段树，`build_ceva_run_manifest` 原样接受任意 run_identity——两侧同为「合法 schema v2 减整个 cost_model_timing」且实际时钟 1.3333 vs 2.0 时返回 (True,[]) 并生成相对差）；运行状态混入身份（身份复用的 `_ceva_cost_model_summary` 含 `_ceva_runtime_loop_upgraded` 的 trace_cache 事后观测——旧链 execute_runtime 在短循环+次数>4095 时真实升级、vendor 命中在 PIMVPU 入口提前返回，同配置两身份仅动态原语不同即误拒）；文档基线残留（表 6 已写 round18 数值却标 round14/15 证据状态、「十五轮评审 91 项」与「18 轮 100 项」并存、核对清单仍取 round15） | 已修复 4 条 | oplevel 源身份双侧登记强绑定（任一侧缺失统一数据缺口、双侧登记且一致才放行数值，双侧缺失/单侧两方向/两侧冲突参数化矩阵）；schema v2 必需字段树单点定义、生产登记与公开对照两端共同执行（genesim 登记边界拒绝部分身份字典并镜像锁树；主仓共享契约拒绝携带 v2 部分身份的结果包——主流程与独立报告同判据；_comparability 对任一必需路径缺失/为空/旧世代判不可核验再作差异比较，文档化缺省登记允许、对照判不可比）；身份计时投影拆静态层（observe_runtime=False：运行期升级观测留给 CEVA 验证、身份按配置开关投影，真实升级/vendor 命中/缓存已有状态三路径同配置可比、use_long_loop_counts 静态变化仍拒比）；本文档全部当前状态位置按 round19 基线一次性重建 |
| round20（高×2/中×1，前两项为第 5 次复发的族级收口） | 负载摘要仍可伪造（`_result_identity` 对 request_trace/model_ir/placement_sidecar 三个共有输入只判 sha256 真值即 str() 转换，不验 64 位十六进制形态——两侧同写 `same-invalid` 即冒充同源，实际文件内容不同仍生成 total_time_s 相对差）；身份树只验字段存在（`run_identity_schema_errors` 的 int/float/bool/str 标量规格与空容器内容不执行——两侧 clock_period_ns 同为 []、两侧 cycle_costs 同为 {} 且实际单价不同均放行相对差，genesim 镜像同样返回空错误）；验证计数同文矛盾（表 6 genesim 行把 round19 当前结果写成 796 passed、同一格又写较 round18 的 796 净增 5 例，与同文 1.3/核对清单及实施 7.3 的 801 并存） | 已修复 3 条 | 负载三键「非空 path+合法摘要」判据单点化并在生产登记（genesim 内存条目摘要形态）/主流程验收（共享契约）/公开对照（报告生成前退出）统一应用，聚合/roofline 委托同一判据，缺失仍数据缺口、路径迁移正例钉住；必需字段树升级语义 schema（标量类型/有限性/容器内容/周期表与区域系数正式必需键/逐请求数组长度/整数世代）四层同树执行，两仓镜像锁+conf/画像键集钉死；techdoc 按 7.3 唯一来源重建并新增机械一致性校验测试（轮次标签+四组计数+表 6 两行对账，796/801 并存直接拦截） （--simulate 12.938 复现、快速回归 2572/genesim 806 全绿） |
| round21（高×2/中×2/低×1，四项新族+文档基线族第 12 次复发） | in256 档切换未同步钉住测试（conf 的 prefill 系数切 in256 档后夹具仍硬编码 1024 形状与旧 analyzer 总量，受影响面 1 failed，bw-model 已知失败登记签名失真）；调度器重构致 tp2 展开图崩溃（组派发就绪核验用「剩余 ≤ 组内入边数」近似无法区分外部在途边，过期堆条目跳过后搁浅同资源就绪项——tp2c 泳道缺数、GT simulate 自 12-01 起同根因崩溃）；export_gml tp2 窗口守卫引用未定义 parser（非法组合变栈回溯）；契约叙述停留 v2 世代（6+1 处「schema v2/整数常量 2」与常量 3 矛盾）；收割按字典序取最新 attempt（attempt-10 排在 attempt-9 前会选错行） | 已修复 5 条 | 夹具档位身份（形状/总量/M1）全部从 conf 记录派生，档位切换链条固化（含受影响面复跑与 7.3 记录）、bw-model 登记订正；组派发就绪核验升级精确判定（外部在途边数必须为 0，started_ops_by_step 记完成时刻与幂等防护共用）+同资源队列排空循环，最小 tp2 展开形状固化为秒级回归，tp2c 泳道重跑出数、GT simulate 跑通（全套 1751 例定位并修复 bw-model 登记的第二个审计失败）；tp2 窗口校验上移 main() 参数区（退出码 2）；契约叙述改引用常量并由两仓机械校验钉住；收割复用聚合器身份声明式选中（与聚合互锁）；重放包模板转回 JSON 并刷新校验和（12-01 同步尾巴，I49） |
| round22+23（中×2/低×2；round22 修复进程未运行，四项由 round23 独立复现确认后修复） | 测试叙述写死旧世代号（主仓对照器测试 5 处「schema v2」与 genesim 镜像 2 处「schema v3」并存，机械校验只扫源文件，守卫绿着放过残留）；单测夹具写进仓库根（4 处 _sidecar(Path(".")) 落下 vendor_phase.json/profile.json 污染未跟踪清单）；收割 docstring 残留「最新 attempt」目录次序判据表述；非展开多请求流水无精确 total_time 锚点（数值漂移不可检） | 已修复 4 条 | 两仓机械校验扫描面扩到测试叙述（含校验文件自身）并转绿；夹具全部改走 tmp_path 并加模块级仓库根零污染守卫（RED 复现后转绿）；docstring 改写为身份声明式选中表述并纳入机械校验；非展开 tp1 菱形多请求流水固化为精确锚点 60.0/80.0 秒（先错误值验证断言咬合、与过期条目旧跳过语义 A/B 逐位一致；round22 探针脚本未存档，形状为同族重建、值取本轮实测，见实施 I51） |

## 七、与设计的差异
　　本节记录最终实现与设计文档的出入及原因。差异多为实测数据与设计假设冲突后的保守修正，或评审实证后的方案替换，逐条见表 9。

<p align="center">表 9　与设计的差异</p>  

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design §4.3 | dma_cycles ≤ engine_cycles 契约 | 删除约束，dma 标注重叠上界 | 实测 68/422 层违反（I1） | 否（无人值守，随文档报备） |
| design §4.2/4.3 | gaps 收敛一切映射不到的算子 | 图域外算子单列 out_of_domain | 否则端到端不可闭合（I2） | 否（Q2 待追认） |
| design §4.3 | vendor 命中走含峰值断言的 `_profile_result` | 传 `enforce_peak_bound=False` | 外部实测不继承内部不变量（I3） | 否 |
| design §5.1 | gs_output 条目只进 genesim conf | 同步镜像进 contracts JSON | 1121 契约同步校验所迫（I4） | 否 |
| design §4.2 | 阶段二用 (type,shape) 签名贪心对齐 | 家族表+逐头身份+边数据流 | 精度更高，RoPE 均摊与 DQ 归属总量守恒 | 否（升级性偏差） |
| design §4.4 | P2 现场厂商编译 | 已现场执行成功（2026-11-26），round03 起默认编 decode+prompt 双图 | 实测 License 可用；双档为完整 prefill+decode 负载所需 | 否（执行记录见实施 4.3.3） |
| design §4.6 | 逐原始算子三方对照 | pimmlir 侧以 roofline 下界替代 | 旧链路不持久化逐算子代价，禁止改其产物（Q3） | 否 |
| design §4.3 | absorbed 建议显式零成本档位 | 空 trace+一致性守卫 | 双计前提实证不成立，加档位与既有机制重复 | 否（Q5 待追认） |
| design §4.1 | 字节缺失置 None 记 missing | input/output 缺失采集侧即报错 | 派生 int 字段与 Optional 输入的契约矛盾（I9） | 否（采纳评审推荐） |
| design §4.3 扩展 | 落值到 Operator、vpu 查表 | 增 TP 展开继承与执行图口径 | 落值图与执行图经展开分离（round01 问题1） | 否（Q6 待咨询） |
| design §7.1 | 清单级 cost_source 测试 | 帮助函数单测+端到端断言替代 | 全量 CEVA fixture 过重 | 否 |
| design §4.2（round03） | non_gml 结构算子按既有模型计费 | 曾按类型白名单清零，round03 已恢复旧链路计费+台账单列 | 「没有独立层」≠「零成本」，逐类归属证据未获（Q8） | 否（评审 round03 问题5 裁定） |
| design §4.4（round03） | 单图编译、单份 profile | P2 双图（decode+prompt）、--profile-json 可重复、异频拒绝 | 双档契约升级（round03 问题1/4） | 否（评审驱动） |
| 契约（round03） | 映射只绑 GML/genesim 编号 | 增 provenance.opcompiler 身份绑定与装载交叉校验 | 三方同源不能依赖调用顺序假设（round03 问题3） | 否（评审驱动） |

## 八、当前遗留问题
　　本节汇总尚未关闭的问题、影响与来源，逐条状态见表 10。L1 已随现场编译执行关闭；L2–L7 属口径追认与资产口径类事项，L8–L9 是登记未修的健壮性缺口与在途基线问题，L10–L12 为 round03 新增。round22/23 的 4 项（测试叙述世代号、测试工作区卫生、收割叙述同源、非展开数值锚点）已随 round23 全部修复闭环，不进本表。

<p align="center">表 10　当前遗留问题</p>  

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | `--vendor-compile` 现场厂商编译 | 曾为目标 1/6 的外部阻塞 | U9/Q1（实施六） | 已关闭（2026-11-26 执行成功，25 秒；round03 起默认双图编译） |
| L2 | out_of_domain 口径（final norm op6850 按既有模型计费） | 新链路图域外算子评估粒度 | I2/Q2 | 待追认 |
| L3 | 旧链路逐算子对照以 roofline 下界替代 | 对照报告逐算子侧口径为指示性 | 设计 §4.6 偏差/Q3 | 待立项 |
| L4 | 冻结 bundle 为旧 schema（无 generation_digest），freshness 强校验降级 | GT 重放链路的 digest 绑定 | K2/Q4 | 已规避（证据链+SHA256SUMS 兜底；GT 快照另有 opcompiler 身份绑定） |
| L5 | absorbed 零计费口径待追认 | MLP 链路 32 个 SILU 的计费语义 | K1/Q5 | 待追认 |
| L6 | TP 分片等比折算的厂商黑盒线性假设 | 展开算子的实测份额精度 | Q6 | 列厂商咨询 |
| L7 | old_chain 快照为 round01 修复前 schema | 对照资产独立审计有歧义（键集核验以 run_all 新产物为准） | round02 问题2/Q7 | 已规避（文档标注） |
| L8 | `_phase_sim_config` 相对 `--log-dir` 时 conf 路径解析缺陷 | 手工以相对路径跑 phase 态端到端 | K4/round06 问题7 | 已关闭（公共入口把 `--log-dir` 等输入按调用者 cwd 一次性规范化为绝对路径，测试覆盖相对画像+相对 log-dir 的默认/phase 两分支） |
| L9 | run_all.sh 双精化竞争（K5，已解决）与共享算子编译缓存状态漂移（K6，开放）是两个面：双精化并行已改串行（2026-11-26 用户拍板后落地，--force 重跑成功），串行化消除了并行竞争路径；但缓存状态演化仍使同脚本不同时点产出不同 pimir | 旧链路 run_all 产物的可复现性（K5 部分关闭：870.3s 未回 813 基准；K6 未关闭） | K5/K6 | 部分关闭（串行化已落地；K6 的清缓存/隔离缓存键对照实验待用户裁决，每次约 50 分钟） |
| L10 | 结构性算子的厂商归属证据未逐类确认 | SPLIT/GATHER/MEM_COPY 等 291 个算子按旧模型计费（非实测黑盒） | round03 问题5/Q8 | 待厂商逐类确认 |
| L11 | 档位形状固定（prefill=1024、decode KV 窗口 1024） | 其他 prefill 长度/超窗 decode 被形状门拒绝，需补编档位或参数化模型 | round04 问题1（Q11） | 已规避（显式报错不静默；v4 用匹配形状负载验收） |
| L12 | v1/v2/v3/v4 历史结果与 GT compare 快照因口径演进失真 | 历史目录数字不得作为验收证据 | round03 问题2/5/Q9、round04 问题1/Q12、round06 问题3 | 已规避（round07 订正表述：当前口径由重放包半双工基线 12.938/159.689/1.391 承载，v4 目录同为全双工历史口径一并废止；历史目录文档标注废止原因） |
| L13 | 当前 phase 域无同负载六类扫描矩阵，跨域方向性结论不可用 | 当前域带宽/时钟/DDR/通信/PP-TP/INT8 弹性与百 tokens/s 条件推导缺数据 | round04 问题7（Q10） | 未验证（小时级实验矩阵待排期） |
| L14 | CEVA Host 链路小尺寸段无逐尺寸实测点 | 小尺寸有效带宽为外推（500 ns 未标定），来源台账已按分域订正 | round04 问题6 | 已规避（适用域显式；标定实验列厂商咨询） |

　　除上表外已核对：实施文档已知问题 K1/K3 已关闭或报备，二十轮评审 107 项问题全部闭环或转待确认（round20 新增 3 项：负载摘要可伪造、身份树只验字段存在、验证计数同文矛盾，均已修复；Q10 为唯一实验类缺口），表 6 验证项全部通过或明确标注历史口径，六条核心目标的代码与资产侧无"未完成"项——但目标 5/9/10 的实验面（逐档 sidecar 数据契约、当前域六类矩阵、上百 tokens/s 互证）仍开放于 Q10，完成度只能记"部分完成"；K4 已随 round06 问题7 关闭，K5 串行化已落地（部分关闭）、K6（共享编译缓存漂移）仍开放。

　　文档一致性核对清单（round12 问题4 建立，round19 问题4 扩展为「当前轮次、问题计数、证据状态、未执行项」四类一致校验；每轮修复后按当前实施证据逐项重建，同一取值必须与本文其余章节逐一相符，不再靠局部追加维护状态）：

| 核对项 | 当前状态 |
|--------|----------|
| 轮次基线 | 头部、1.3、6.1、6.4、表 8、遗留总结与本清单均取 round23 修复后终态；round01–22 为沿革（round22 无修复进程，其 4 项由 round23 复核确认后修复） |
| 当前缺陷数 | 20 轮 107 项全部闭环或转待确认；代码侧无未修复评审项（与最新评审 round20 的 3 项已全部修复并探针复验一致） |
| Q10 排期项 | 六类扫描矩阵、in128 基准补编、上百 tokens/s 互证、逐档厂商编译维持实施文档 Q10 登记，不随代码闭环自动完成 |
| 验证命令来源 | 表 6 与实施文档 7.3 的命令为本轮实际执行（2026-12-05 round23 修复后：主仓快速回归 2589+9 跳过/主仓新增六文件组 373/受影响面 279+4 跳过/genesim 八文件 820；GT 重放与泳道重跑本轮零 src 行为改动不重跑，复用 round21 实跑：GT 重放逐字节一致+--simulate 新口径 258.928）；复用证据标注历史时点与代码基线；当前计数由 tests/test_phase_eval_doc_consistency.py 机械校验（轮次标签、四组通过/跳过计数、表 6 genesim 与快速回归行逐一与实施 7.3 对账——round20 问题3 的收口，问题计数因 round16/17 合并处置口径不同维持人工核对） |
| 未执行项 | 7B 全量、run_all 全量长仿真、当前域六类矩阵、逐档 sidecar 补编与历史 oplevel/清单重导（Q10/Q14）本轮未执行；表 6 对应行均标注「复用已有验证」或登记待排期，未写成通过 |


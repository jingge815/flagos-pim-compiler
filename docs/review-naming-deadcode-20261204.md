# 代码评审报告：变量语义统一与死代码清理
> 文档编号：review-naming-deadcode-20261204
> 创建日期：2026-12-04
> 关联需求文档：request-naming-deadcode-20261203
> 关联设计文档：design-naming-deadcode-20261203
> 关联实施文档：implement-naming-deadcode-20261203

## 一、评审概述

　　这次改动给编译器仓做了一次大扫除：把同一个概念在代码里的多个名字统一成一个、删掉确认没人调用的死代码、合并重复粘贴的逻辑、把八个上千行的超长函数拆短，全程要求程序行为与产物一字不变。改动对应需求文档 request-naming-deadcode-20261203 的七个功能点（R1–R7），落在提交 e21f234（132 个文件，加 4822 行删 5307 行，基线 2e56619）。

　　评审覆盖该提交全部 diff，按四个维度（需求一致性、设计符合度、代码质量、测试完备性）核验：机械门禁（大写字面量、删除符号、旧名残留、合并组单一实现）全部用 grep 实测复核，八个拆分函数抽查了编排结构与分支认领序，被改断言的测试逐个与基线版本对照。总体结论：核心目标全部达成、验收判据绝大部分实测通过；发现 5 个问题（3 中 2 低，无严重/高）——两条是设计阶段清单遗漏（`OpCompileRequest.kind` 第四处同名多义漏改、sha256 三份合并在设计里消失），一条是删除连带不彻底（dma 命令类型的死契约面），两条是文档与审计留痕级问题。全部无运行时触发路径，不影响数值与产物。

## 二、修改建议

### 问题1（中）: OpCompileRequest.kind 漏改，同名多义残留【族：同名多义收尾】
**问题说明**：需求 R3 的原则条款是「同包内同名词不得出现在两种结构的字段上」，设计 §7.3 验收写「grep kind opcompiler_bridge 仅剩 category/variant/phase_kind/payload 键」。实际 `OpCompileRequest`（算子编译请求的契约结构）仍有 `kind: str | None = None` 字段，承载运算变体语义（add/mul/sub，contracts/op_contract.py 内定义）；其消费面 opcompiler_bridge/driver.py:615 `kind = request.kind or "add"` 与同文件 :357/:453 的 `shard.kind`（placement 档位义）构成同文件双义；opcompiler_bridge/oplevel_emitter.py:317 的局部 `kind = str(tail.activation).lower()`（激活种类义）同族。
**根本原因**：设计 §4.3 的 kind 三义清单（EmittedOp/eltwise_kernel 形参/PhasePlan）调研时漏掉了 OpCompileRequest.kind 这第四处同语义字段——它藏在契约层字段而非 bridge 包内定义，三路调研与设计复核都没扫到；实施照设计执行故未改。同一根因还影响 oplevel_emitter.py:317 的局部变量（无独立字段面，随字段改名顺带归一即可）。
**涉及文件**：contracts/op_contract.py（OpCompileRequest.kind 字段，算子编译请求契约）；opcompiler_bridge/driver.py:159/:615（缓存键与变体校验，读 request.kind）；opcompiler_bridge/oplevel_emitter.py:317（融合发射的激活种类局部变量）。
**修改思路**：回到设计确认后把 `OpCompileRequest.kind` 改名为 `variant`（与 eltwise_kernel 形参同词根），联动 driver.py 两处读取、构造点（tests 与生产）与 :159 缓存键 f-string（值不变、只改变量名，缓存键内容零变化）；oplevel_emitter.py:317 局部变量同步改 `variant`。守卫 test_export_chain_naming 补一条「OpCompileRequest 构造不出现裸 kind=」断言，防第四义回潮。

### 问题2（中）: sha256 三份合并无落点，需求点名组消失【族：需求覆盖缺口】
**问题说明**：需求 R6 把「文件 sha256 三份」列进行为完全一致的高置信组（genesim_bridge/placement_export.py:688 `_file_sha256` 64KB 分块、gml_bridge/ceva.py:216 `_sha256` 1MB 分块、run_full_pipeline.py 内联 hashlib），并要求逐组合并。实际设计 §4.6 的合并清单（四优先组＋顺延组）与不合并清单（GML 双解析器、write_io_info、sim.yaml 改写）都没有收录该组，实施随设计执行，三份实现至今并存。
**根本原因**：需求→设计传递时丢组——设计 §4.6 重排优先级时把 sha256 三份从高置信组清单里漏抄，既没进合并清单也没进不合并的理由清单；实施文档 U8 的十组清单随之缺失，形成「需求点名、设计沉默、实施不知」的断链。
**涉及文件**：genesim_bridge/placement_export.py:688（`_file_sha256`，sidecar 哈希计算）；gml_bridge/ceva.py:216（`_sha256`，CEVA 产物清单哈希）；scripts/run_full_pipeline.py:1558（内联 hashlib，sidecar 新鲜度校验）。
**修改思路**：设计层先补决策：三处哈希值与分块大小无关（sha256 逐块喂入结果一致），建议合并——`_file_sha256` 公有化为 `file_sha256` 留在 placement_export.py（设计 §3.3 本就指定它做宿主），ceva.py 与 run_full_pipeline.py 改 import；若决定不合并，需在设计不合并清单补一行理由。决策后实施侧一个单元可完成。

### 问题3（中）: dma 命令类型死契约面，删除连带不彻底【族：死代码收尾】
**问题说明**：设计 §4.5 删除了 backend/hal_numpy.py 的 dma_in/dma_out 发射分支（无生产发射方）。实际 grep 全仓发射方为零，但 contracts/exec_plan.py:17-18 的 `Command.op` Literal 类型联合仍登记 `"dma_in"/"dma_out"` 两成员，scripts/profile_execution.py:43 的注释与 :55-57 `kind` 属性里的 `("dma_in","dma_out")` 分支成为永远走不到的死消费面。
**根本原因**：删除单元只圈定了 hal_numpy 的分支与其测试，没有沿「谁还认识这两个命令类型名」做连带清扫——契约层的类型联合与剖析脚本的分类分支是同一条被替代路径的尾端；六条硬约束的「死代码未删（已被本次改动替代但仍保留的旧路径）」要求删到消费面。
**涉及文件**：contracts/exec_plan.py:17-18（Command.op 类型联合，执行计划的命令契约）；scripts/profile_execution.py:43/:55-57（执行剖析的命令分类）。
**修改思路**：先确认 profile_execution 是否需要解析含 dma 命令的历史落盘记录（若是日志回放工具则分支有数据面理由、改为注释说明保留）；确认无数据面后，从 Literal 联合删两成员、删 profile_execution 的 dma 分类分支并同步注释，守卫 test_r5_deletions_gone 的清单补这两项。

### 问题4（低）: 删除用例与 skip 未对账留痕【族：审计留痕】
**问题说明**：验收标准要求「用例数不低于基线减去被删测试的登记数（按清单扣除并留痕）」「SKIP 需在实施文档说明原因且不得计入绿灯」。实际本次删除 53 个测试函数、新增 15 个（git diff 实测），L1 通过数从 2481 降到 2432、skip 从 12 降到 9——数字可被删除清单解释，但实施文档只有定性记录（I20/I24 等条目），没有逐用例的「删除函数→参数化用例数」对账表，最终 9 条 skip 也没逐条列原因。
**根本原因**：收尾期以「定向重跑全绿」作为通过证据，没有回头补验收条款明确要求的数目对账动作。
**涉及文件**：docs/implement-naming-deadcode-20261203.md（实施记录，需补对账表）。
**修改思路**：在实施文档 §4.3 补一张对账表（删除的 53 个函数按文件归组、参数化用例折算数、与 2481→2432 差额闭合）与 9 条 skip 的逐条原因（应全为既有环境条件跳过）；纯文档动作。

### 问题5（低）: 文档口径滞后与旧名残留【族：文档滞后】
**问题说明**：其一，实施文档 §3.1 写「130 个文件 +4294/−5307、唯一新增代码文件（未跟踪）」，而提交 e21f234 实际为 132 个文件 +4822/−5307（守卫文件与实施文档自身已入库），两套口径并存会让交叉核对者困惑。其二，tests/README.md:175 仍写「先查 `slot_index` 传递」——该变量已按 R2 改名 window_index，排查指引指向了不存在的变量名。
**根本原因**：提交动作发生在文档定稿之后，总账段落没有随提交回写；tests/README.md 不在设计 §5.1 的文件清单里，改名 sweep 没有覆盖测试文档。
**涉及文件**：docs/implement-naming-deadcode-20261203.md §3.1（改动总账）；tests/README.md:175（测试索引的排查指引）。
**修改思路**：§3.1 补一句提交终值口径（132 文件 +4822/−5307，含两个新入库文件）；tests/README.md:175 的 slot_index 改 window_index 并顺带 grep 该文件其他旧名。

## 三、核心目标完成情况

| 需求编号或目标 | 状态 | 证据 | 缺口或外部阻塞 |
|----------------|------|------|----------------|
| R1 placement 三档小写单轨化 | 已完成 | 生产与 tests 大写字面量 grep 零命中（唯一命中是守卫自身检测清单）；PLACEMENT_KINDS/PARTIAL_REDUCS 定义于 pim_tensor_spec.py 顶部、op_contract import 同源；validate 含 else-raise 与设计目标逐字一致；.lower() 粘合已删（exec_plan_gen 无残留）；守卫 2 条常驻 | 无 |
| R2 执行链并发语义命名 | 已完成 | slot_index（from_fx 豁免外）/owner/max_windows/裸 parallel_slots/n_tokens 全仓清零；vllm_computed、computed_len、kv_slot_tokens 链、step_wave_batched(requests)、phase_groups 实测到位；payload 键与 lane_key 未动（git diff 复核） | 无 |
| R3 导出链命名与撞名消除 | 部分完成 | kind 三处点名改名落地（category/variant/phase_kind）；_shape_of/_export_seq_len 各只剩一处定义；cost_extractor 形参与 scripts 配置改名到位；SIDECAR_VERSION 等维持不动 | 问题1：OpCompileRequest.kind 第四处同义字段漏改（设计清单遗漏） |
| R4 死代码与不可达分支删除 | 已完成 | 9 函数＋1 死参数＋3 分支全部 grep 零命中（残留命中全部定性为守卫清单自持、pimir dict 键 phase_count、测试局部 spec_of 等合法用点） | 无 |
| R5 仅测试引用函数三列分类 | 已完成 | 删除类零残留；ctx 链删净（reset_events/bind_inputs/_bound_* 仅存于守卫清单文本）；保留类注释与三处例外按偏差表落地；limited_config 已删 | 问题3：dma 命令类型的契约面连带残留 |
| R6 重复逻辑合并 | 部分完成 | 十组单一实现实测：_prefill_plan 仅存守卫断言、_COMPILED_KERNEL_CACHE 直访只剩骨架（13 包装＋1 定义，compiled_linear_kernel 的带锁路径不在 13 之列、属既有分立）、_transpose_run/_element_count/层号助手/blocks_for/tiny_llama_dir/synthetic_trace_command/vllm_llm_kwargs 全部落位；三组不合并保持两份 | 问题2：需求点名的 sha256 三份在设计消失（设计层漏项） |
| R7 超长函数拆分 | 已完成 | 八函数 AST 实测行数全部达标（最大 _pl_export_gemms 151 行≈「<约 150」弹性措辞，编排器 38–77 行）；_propagate_dpu_node 编排器逐字核对：认领序、公共尾（replicate 交集＋_append_edge＋规格落盘）保留；U9 各字节/探针判据复用有效 | 无 |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
|--------------|----------|------|----------------------|
| 大写字面量/删除符号/旧名残留/合并单一实现 grep 系列 | 本次实际验证 | 全部零命中或定性为合法自持（本报告 §二 各问题的取证命令） | worktree e21f234，评审当次执行 |
| R1 真源同源与 validate 语义 | 本次实际验证 | op_contract import 同源；else-raise 逐字符合设计目标 | contracts/pim_tensor_spec.py、op_contract.py 现版读取 |
| test_total_bytes 断言变化的行为核对 | 本次实际验证 | 基线夹具 write_identity_lut（288B，R5 删除类）换为 write_activation_scale（2B）——测试侧重组合，生产行为未变，断言注释如实 | git show 2e56619 与现版并排对照 |
| _propagate_dpu_node 拆分忠实性 | 本次实际验证 | 编排器分支认领序与公共尾逐字保留 | graph/spec_prop.py 现版读取 |
| 其余七个拆分函数的逐行忠实性 | 仅核对实现但未逐行执行 | 复用字节判据（export_gml 99410 文件、export_pp_placement 2 文件 diff -r 逐字节一致）与 66/72 case 探针判据覆盖，未做全文逐行比对 | implement §4.2 U9a–U9h 行，基线 2e56619 |
| L1 全量回归 / 主链贯通 / L2 slow | 复用已有验证 | L1 收口 0 失败 0 错误（修复 I25–I28 后定向重跑全绿）；主链 --skip-simulation 通过；L2 3 passed / 1 failed（唯一失败经基线复现论证为既有跨仓契约错配 I30/K4，非本任务回归） | implement §4.3，worktree e21f234 提交前工作区 |
| 用例数对账（2481→2432） | 仅核对实现但未执行 | 删 53 函数/增 15 函数实测，逐用例折算对账表缺失（问题4） | git diff 2e56619..e21f234 -- tests/ |

　　未覆盖范围：本评审未重跑全量回归与字节判据（复用提交前同代码态的既有结果，代码未再变动）；八个拆分函数中七个未做基线全文逐行比对（以产物判据＋编排抽查替代）；genesim 仓与 FlagTree 仓不在本轮范围（K4 的跨仓错配留契约归属方）。

## 五、术语表

| 术语 | 白话解释 | 首次出现位置 |
| --- | --- | --- |
| placement | 张量在多台 DPU 之间的放置方式（切分/复制/归约三档） | 一 |
| 档位 | placement 三种取值的统称：shard 切分、replicate 复制、partial 局部和归约 | 一 |
| DPU | 设备端计算单元，每台有独立内存地址空间 | 问题1 |
| sidecar | 本仓既有命名，指随仿真器下发的放置清单附件 | 问题2 |
| Literal | Python 类型标注，限定字段只能取列出的字符串值 | 问题3 |
| 契约层 | contracts 目录，全仓字段约定的唯一真源 | 问题3 |
| 守卫测试 | 扫描源码文本、断言约定未被违反的常驻测试 | 问题1 |
| 死代码 | 没有任何调用方的函数或永远走不到的分支 | 一 |
| 语义族 | 同一根因产生的一类问题，用族名跨轮追踪复发 | 问题1 |
| 对拍 | 把编译器输出与单卡 PyTorch 输出逐条比对的验证手段 | 四 |
| 字节判据 | 重构前后生成的厂商格式文件逐字节相同的验收标准 | 四 |
| skip | 测试因环境条件不满足被跳过，不算通过 | 问题4 |
| 参数化用例 | 一个测试函数按参数组合展开成多条用例 | 问题4 |

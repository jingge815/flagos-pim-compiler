# 技术文档：多 batch 与 MoE exact dispatch 提交审计
> 文档编号：techdoc-multi-batch-exact-20261128
> 创建日期：2026-11-28
> 关联需求文档：request-multi-batch-exact-20261126
> 关联设计文档：design-multi-batch-exact-20261126
> 关联实施文档：implement-multi-batch-exact-20261126
> 关联评审文档：review-multi-batch-exact-20261126-round01～round08、round09、round10、round11，review-multi-batch-exact-20261127-round12～round17、round18、round19、round20，review-multi-batch-exact-20261128-round21（共 21 份）
> 关联项目：flagos-pim-compiler、genesim
> 代码基线：flagos-pim-compiler `pengcheng`@`497d1e6`（含未提交修复）、genesim `pengcheng`@`3e1259a`（含未提交修复）
> 核心目标：对多 batch 与 MoE exact dispatch 的 40 个提交做证据级审计，根因级修复全部确认缺陷，使 exact 语义、多 batch token 等式、跨仓契约与成本守恒（G1–G5）在既定验证边界内成立

## 一、概述

### 1.1 背景与问题
　　本需求的核心目标是对两仓最近 40 个提交（编译器 34 个、GeneSim 6 个）做证据级审计并修复确认缺陷。现有基础是这些提交引入的多 batch 窗口、静态 B 合并、MoE exact dispatch 与 M2 微批合并能力，但它们缺少系统的数值、并发、内存与跨仓契约核查，缺陷未被发现与收敛。本需求要求在不提交、不改写历史、禁止全量 pytest 与 7B/CEVA/真硬件长跑的边界内，完成「提交链与当前净效果 → 评审修复循环 → 定向回归」的闭环，并解决阻碍 G1–G5 五项核心目标的关键问题。

### 1.2 方案摘要
　　围绕上述目标，总体采用「提交链 + 当前净效果」双层审计驱动的评审—修复循环，按 exact 数值内存、多 batch 执行、跨仓契约、GeneSim M2、修复收敛五个工作包推进。编译器侧收敛包络执行、静态 B 物理组、专家链 `k_e` 行级契约与 v4 写侧派生终检；GeneSim 侧收敛读侧几何核对、注册表生命周期与 M2/exact 计费契约。循环共 21 轮，确认的 45 项缺陷全部根因级修复并配常驻负例，最终轮复核 0 项问题。

### 1.3 核心目标完成度
　　五项核心目标的逐条状态、证据与缺口见表 1，证据状态按「本次实际验证／复用已有验证／仅核对实现但未执行」标注。

<p align="center">表 1　核心目标完成度</p>

| 目标 | 内容 | 状态 | 证据 | 缺口/外部阻塞 |
|------|------|------|------|---------------|
| G1 | 逐提交审计并发现缺陷 | 已完成 | 21 轮审计确认 45 项缺陷并全部修复（round01–20）；终轮复核 0 项（round21）。本次实际验证：git 层核对两仓净改动与记录一致 | 7B、CEVA/GC、真硬件未执行（L2） |
| G2 | exact 语义五链一致 | 已完成 | 复用已有验证：静态 B 多请求与 HF 逐字对拍、`k_e` 贯穿专家链、Σk_e==top_k×T 两仓对账、组级成本贯通 PIM profile（`implement` 4.2 R1/R37/R38/R40） | 限 CPU 假后端与 tiny 用例 |
| G3 | 多 batch 不改 token、成本守恒 | 已完成 | 复用已有验证：token 逐字一致、m<B 包络计费黄金值、timeline/summary/计数/资源账同口径（R17/R20/R28/R31） | 真硬件与小时级负载未验证 |
| G4 | 配置同源、非法组合边界报错 | 已完成 | 复用已有验证：v4 九字段与五条派生错配矩阵、C3–C5 三入口、MoE 语义三方、注册表按次重建（R33/R36/R42–R45） | 限已声明契约与定向矩阵 |
| G5 | 根因修复加定向回归，不提交 | 已完成 | 45 项均先复现红灯再修复；改动全部未提交。本次实际验证：`git status` 与 diff 统计核对 | 全量回归与真硬件是外部边界 |

　　五项目标全部完成（限既定验证边界）。修复后测试证据为复用已有验证：主链七文件 77 项与定向组 665 项全部通过（见第六节）；当前遗留 3 条边界类事项，详见第八节。

## 二、总体流程

### 2.1 总体流程图
　　本需求的核心目标是让 40 个提交建立的多 batch 与 exact dispatch 链路经证据级审计后可靠成立。审计输入是两仓提交区间与过程文档，双层审计先按提交链理解意图、再在当前 HEAD 核对净效果。确认的问题进入根因修复，修复落在两条主线：编译器执行链（包络执行、物理组、`k_e` 内核）与 v4 跨仓契约（写读两侧同源），后者直接驱动 GeneSim 的计费与对账。每轮修复后跑定向与主链回归，未收敛则进入下一轮审计。如图 1 所示，评审—修复回环是本工作的主体，去掉它流程退化为一次性读码，核心目标无法达成。

```mermaid
flowchart LR
  classDef stage fill:transparent,stroke:#fff,color:#fff
  classDef input fill:transparent,stroke:#fff,color:#fff,stroke-dasharray:5 3
  linkStyle default stroke:#fff,color:#fff

  A["审计输入<br/>34+6 提交与两仓 HEAD"]:::input --> B["双层审计<br/>提交链 × 当前净效果"]:::stage
  B --> C["根因修复与常驻测试<br/>先复现红灯再修复"]:::stage
  C --> D["编译器执行链<br/>包络·物理组·k_e 内核"]:::stage
  C --> E["v4 契约边界<br/>写读两侧同源"]:::stage
  E --> F["GeneSim 计费对账<br/>M2 包络·exact 组级"]:::stage
  D --> G["定向与主链回归<br/>45 项负例常驻"]:::stage
  F --> G
  G -. "未收敛，进入下一轮（18 轮修复）" .-> B
  G --> H["评审收敛<br/>round21 通过"]:::stage
```

<p align="center">图 1　总体流程</p>

### 2.2 模块关系
　　本次改动横跨编译器与 GeneSim 两仓，各模块的职责与依赖关系见表 2。

<p align="center">表 2　模块关系</p>

| 模块/文件 | 职责 | 改动类型 | 依赖的模块 |
|-----------|------|----------|------------|
| `runtime/executor.py` 等 | 静态 B 编译几何与包络执行 | 修改 | `contracts`、`backend` |
| `runtime/kernels.py` | exact 专家链 `k_e` 截断 | 修改 | `backend/hal_numpy` |
| `backend/vllm_worker.py` | 抢占影子快照与重放凭证 | 修改 | `runtime` |
| `genesim_bridge/placement_export.py` | v4 写侧契约与 MoE 语义收敛 | 修改 | `runtime/compile`（`CompiledModel`） |
| `genesim` 调度器 | 读侧核对、物理组、exact 计费 | 修改 | `src/ir`、`src/pim`、`src/vpu` |
| `genesim` `vpu/ir/main` | PIM 服务契约与包络真源 | 修改 | `src/ir` |

## 三、核心原理

### 3.1 关键机制
　　为了达成核心目标，需要同时保证静态 B 前向的 token 语义只属于真实行、exact 每专家只处理自己的 `k_e` 行、跨仓成本按物理包络守恒、非法配置在边界报错。审计前的实现把这四个条件分散在各提交的局部约定里，缺少统一契约。总体采用「单一真源 + 写读两侧镜像」的技术方法，分别通过下面四个机制解决。

　　**包络执行与符号形状解耦**旨在让静态 B 多请求一次前向不被逐行查询长度破坏。采用把「每行查询 token 数」与「符号形状绑定／通信行数」拆成两个语义的路线：`ExecutionContext.envelope_shapes`（`backend/hal_numpy.py:42`）为真时符号形状与通信行数按编译包络整单执行、不随 `num_tokens` 收缩（`bound_shape_tokens` 返回 `None`，`backend/hal_numpy.py:498`）；B=1 动态执行时 `_clamped_rows`（`runtime/exec_plan_gen.py:684`）才按 T 轴形状表达式求值通信行数（扁平 `[B*T,H]` 边得 `B*T`）。这样同一条计划在两种执行方式下都拿到正确的物理行数，避免了尾行分叉。

　　**exact 行级 `k_e` 契约与组级双行数计费**旨在让编译器实际执行行数与 GeneSim 计费行对上同一恒等式 Σk_e == top_k×T。路由阶段把每专家有效行数写进 `hal.moe_rows`，payload 带 `(gate, expert)` 标签的命令经 `_valid_rows_of`（`runtime/kernels.py:999`）统一取行数，投影、逐元素、激活、gather、scatter 全部按 `k_e` 截断读入计算写出，零命中不提交工作。计费侧 `_apply_exact_dispatch_billing`（`genesim/src/scheduler/gene_sim_scheduler.py:657`）拆分 `physical_tq`（含影子，行项按 `k_e`）与 `real_route_tq`（真实成员，固定项按命中并集），PIM 后端 `_service_factor`（`genesim/src/vpu/vpu.py:317`）用同一因子贯通最终 profile，从原理上消除「执行一套行数、计费另一套行数」的失真。

　　**静态 B 物理执行组与影子行**旨在让一次前向固定执行 B 行且成本守恒。编译器 `step_wave_batched`（`runtime/executor.py:298`）按（阶段, 兼容键）分组后组内按 B 连续切块，`run_one_step`（`runtime/executor.py:481`）把全部 wave 摊平编组，不足 B 的组用复制首行路由的影子行补齐；影子行只进成本，不参与采样、依赖与完成计数。GeneSim 侧 `envelope_active`（`gene_sim_scheduler.py:7346`）只认 v4 并发块声明的 `batch_size>1`，`_form_microbatch`（`gene_sim_scheduler.py:125`）按编译 B 凑组，可合并算子一次 profile 服务整批，逐行算子经 `_aggregate_row_services`（`gene_sim_scheduler.py:559`）逐成员求和并补首行影子服务。两仓对同一场景断言同一组计划，m<B 不足组按 B 包络计线性成本（用户 2026-11-26 定案）。

　　**v4 写读两侧同源契约**旨在让非法或错配组合在边界报错。写侧 `concurrency_payload`（`genesim_bridge/placement_export.py:855`）的九个字段只从 `CompiledModel` 派生，返回前做内置正整数类型终检与五条派生关系终检；`_resolve_exported_moe_execution`（`genesim_bridge/placement_export.py:959`）以 `compiled.moe_execution or None` 为唯一蓝图真源，独立参数与 IR 自声明必须一致，只接受 `exact_dispatch`。读侧 `_validate_concurrency_block`（`gene_sim_scheduler.py:6282`）执行同款 schema 与派生核对，`_compiler_concurrency` 注册表随每次加载先清后登记（`gene_sim_scheduler.py:875`），C3–C5 经 `_resolve_execution_concurrency`（`gene_sim_scheduler.py:3462`）覆盖 pipeline、predictor、autotune 三个入口。这样不可能由真实编译器产生的产物在写盘前或加载时即被拒绝。

### 3.2 设计取舍
　　审计修复过程中的主要取舍见表 3，均来自实施文档 5.2 与 7.2 的记录。

<p align="center">表 3　设计取舍</p>

| 取舍点 | 采用方案 | 未采用方案 | 理由 |
|--------|----------|------------|------|
| C3/C5 宽度口径 | C3 取 min(请求槽,窗口池)；C5 再缩 min(并行宽,B) | C3 也纳入 num_parallel_slots | 驻留与执行波宽是两个概念 |
| 时延缓存键 | 保持形状与成本键 | 追加逐成员签名 | 同 ΣTq 已完备，追加只降命中率 |
| 实测 MRAM 分解 | prefill/decode 双测点线性求解 | 多形状测量分解 | 双测点是 sidecar 已有信息 |
| prefill 包络口径 | 峰值 seq_len+output_length−1 | 历史+output_length 整估 | 与容量链峰值逐字对齐 |
| 旧 v4 缺 `batch_size` | 缺字段即拒绝 | 升 version 5 | 升版会让旧 v4 静默丢 C3–C5 |
| round14 截断范围 | 四类真实链内核截断 | 视图与门控通信也截断 | 经计划核实不在 exact 命令集合 |
| 编译内核 `k_e` | 部分命中回退镜像 | 改 opcompiler 工具链加实参 | 跨仓改动超出审计范围 |

### 3.3 适用前提与边界
　　本方案的适用前提与边界如下。

- 前提：物理包络与影子行计费只在 v4 并发块声明 `batch_size>1` 时启用；不满足时：无 sidecar／v3 产物按真实成员行计费，不伪造影子服务。
- 前提：`exact_dispatch` 是唯一受支持的 MoE 执行语义；不满足时：`dense_sim`、`dynamic_dispatch` 等已删除语义在写盘前指名拒绝。
- 前提：实测 MRAM 分解依赖 sidecar 的 prefill/decode 双测点；不满足时：v3 单点标量上 exact 计费与 M2 合并被明确 `RuntimeError`。
- 前提：结论限定 CPU 假后端（`NumpyBackend`、假 trace 的 `PIMVPU`）与 tiny/定向用例；不满足时：7B、CEVA/GC、真硬件行为未验证。
- 前提：全部修复保持未提交、叠加在同一工作树；不满足时：本文基线哈希失效，证据需重新核对。

## 四、关键问题与解决方案

　　45 项确认缺陷按「阻碍核心目标达成」可分为数值正确性、内存生命周期、成本守恒、跨仓契约四类，下面按类收录根因不显然或实施中确实踩坑的八项；与目标无关的局部措辞清理不单列。

### 4.1 静态 B 通信行数错裁（来源：round01 问题 1）
　　为了静态 B 多请求与 HF 逐 token 一致，通信裁剪行数必须等于物理行数。原实现把每行查询 token 数同时当符号 T 绑定值与通信物理行数，静态 B 扁平 `[B*T,H]` 边被裁到 T 行，B=2 双请求第二请求 logits 全零（`[[28,115],[0,0]]` 对 HF `[[43,89]]`）。修复拆成两个绑定：`num_tokens` 只限 KV 写入行数，`envelope_shapes` 置位时形状与行数整单按包络。全部 redistribute 类型经 `_clamped_rows` 单点收敛，实现位于 `runtime/executor.py:580`、`runtime/exec_plan_gen.py:684`、`backend/hal_numpy.py:42`，由 `test_static_batch_two_multi_request_tokens_match_hf` 与包络大于实际两分支的 HF 逐字对拍验证。

### 4.2 组宽与波宽漏静态 B（来源：round01 问题 2、round07 问题 1）
　　为了 B>1 一次合并执行只占 B 份窗口，组宽与波宽契约必须包含 B。原 `step_wave_batched` 分组后不按 B 切块、默认波宽只受窗口池限制，B=2、3 等长请求首次执行即 `IndexError`；round07 进一步发现组员判定两仓口径分裂——编译器 decode 按 prompt 长度分组且被 wave 边界隔开，GeneSim 凑组上限用配置 m 而非编译 B。修复让组内按 B 连续切块、默认波宽以 B 为上限、B>1 时全部 wave 摊平成整个本步待执行集合再编组（wave 只决定谁执行），兼容键 decode 不再含 prompt 长度。实现位于 `runtime/executor.py:298` 与 `runtime/executor.py:481`，两仓对同一场景断言同一组计划字面值，由 `test_batch_two_three_active_requests_chunk_by_batch` 与 decode 异长同组、prefill 跨 wave 合组用例验证。

### 4.3 M2 合并资格缺失（来源：round01 问题 3、round03 问题 2）
　　为了合并相对逐行执行只省 (B−1)×固定项，成员的运行期形状与成本结构必须可合并。原实现没有资格约束，系数浮点累加污染合并形状（`(2.0,128)`），Tp 维求和虚构历史，真 `PIMVPU` 直接 `ValueError`。修复新增 `_microbatch_mergeable`（`gene_sim_scheduler.py:96`）：形状与成本只依赖 Tq、flops 与 data_bytes 双系数表非空、实测标量已分解，三者齐备才允许进张量合并；合并形状取整，成本对账无条件执行。这样资格判定从「成本项可求和」收紧为「结构显式可判定」，由 `TestMicrobatchMergeContract` 与无系数算子逐请求执行对照验证。

### 4.4 调度与抢占的内存生命周期（来源：round01 问题 7、round04 问题 1、round10 问题 1、round13 问题 1）
　　为了多 wave 弹性调度下窗口地址不冲突、KV 不多算不少算，影子快照与重放凭证必须有完整生命周期。审计先后发现四处断裂：未排空再抢占时影子快照被覆盖泄漏预留块；恢复数据面没有拷贝动作（影子零拷贝即释放）；「重放未结束→再抢占→影子耗尽」路径上重放凭证未作废，导致 KV 缺失与额度吞没；单行波绕过前波 KV 预留，余量不足仍执行并在中段耗尽。修复以 `_ShadowState.drained` 游标（`backend/vllm_worker.py:54`）逐块配对拷贝、`_retain_victim`（`backend/vllm_worker.py:618`）原子换快照并在放弃时将 `slot.replay_remaining` 清零（恢复与普通重算同一出口）、默认波准入统一为「已持有+需求 ≤ 池总容量」的容量规划（暂时挤占的整波推迟本步执行）。token 与不抢占基线逐字一致，由 `test_preemption` 17 项与 `test_multi_request_decode` 19 项验证。

### 4.5 prefill 物理包络未跨仓（来源：round09 问题 1、round10 问题 2、round11 问题 1）
　　为了静态 B prefill 的成本与物理执行一致，跨仓必须共享 `[B, prefill_seq_len]` 二元组真源。round09 报告该缺口后未闭合，round10 补齐：sidecar v4 并发块新增 `prefill_seq_len`（第九个必填字段），GeneSim 的合并绑定、逐行影子、exact、依赖传输、trace 重复数、最终 profile 与资源账统一消费该包络。round11 再把启用前提绑定到「v4 并发块声明的编译静态 B」——删除无并发块时包络退配置 m 的回退，使无 sidecar／v3 产物按真实成员行计费，配置 m 回到纯张量合并语义开关。实现位于 `genesim_bridge/placement_export.py:855` 与 `gene_sim_scheduler.py:7346`，由 prefill 包络计费黄金值（Tq=4 与 Tq=T_max 均 320、B=1 动态 192）与无块产物 m=1/2 逐字节同账用例验证。

### 4.6 专家链按包络行数执行（来源：round14 问题 1）
　　为了 exact 的实际工作守恒，部分命中的专家链必须只算 `k_e` 行。审计发现 `k_e` 只贯穿 gather/scatter 两个端点，gate/up/down 投影、逐元素与激活仍按包络 T 行执行（含「行 0 填尾」的补尾复制），编译器执行行数与 GeneSim 的 `k_e` 计费失真。修复把行级契约下沉到内核层：以 payload 的 `(gate, expert)` 标签为契约载体、`hal.moe_rows` 为真源，`_valid_rows_of`（`runtime/kernels.py:999`）统一取行数，linear 三形态、逐元素（行携带实参）、一元激活、gather（索引段只读前缀）、scatter（专家侧段前缀）全部按 `k_e` 截断。每泳道 Σk_e == top_k×T 由两仓常驻对账锁定，覆盖部分命中、零命中、全命中、静态 B 扁平与 PP/EP 宿主段，token 对拍维持逐字一致。

### 4.7 组级成本与路由样本口径（来源：round15 问题 1、round16 问题 1）
　　为了 exact 组级成本对齐编译器的真实服务粒度，固定项必须按组计一次而不是逐行求和。round15 前，可批算子（投影、共享归约、非专家）的固定项被每个成员重复计费；修复改为组级绑定——铺平物理行后固定项按组级命中并集只计一次、行项按组级 `k_e`，编译器侧锚点（top_k==E、B=2 时每前向恰 24 条 linear、权重整份只读一次）常驻锁定。round16 又发现组级 `group_tq` 把「物理执行 token 数」与「产生独立真实路由的 token 数」折叠成一个输入，影子行复制首行路由被当成独立样本扩大命中并集（不足组 decode 32 应为 20、prefill 127.993571 应为 127.358554）。修复拆分 `physical_tq` 与 `real_route_tq` 贯穿计费、对账与 PIM profile，实现位于 `gene_sim_scheduler.py:657` 与 `genesim/src/vpu/vpu.py:317`，由 `TestPimServiceCostContract` 18 项验证。

### 4.8 v4 派生关系未整体镜像（来源：round12 问题 1、round13 问题 2、round17–19 问题 1、round20 问题 1）
　　为了非法 v4 产物在边界报错，读写两侧必须重建「真实编译产物的全部派生关系」，而不是逐轮追加评审点名的关系。round12 补三条跨字段关系（B ≤ min(并行宽,窗口池)、blocks == ceil(max_seq/kv_slot_tokens)、kv_pool ≥ blocks）并消除 B=1 prefill 越界旁路；round13 补第四条 `prefill_seq_len<=max_seq` 在编译、写侧、读侧三边界同源；round20 发现并行宽 `num_parallel_slots` 是编译入口 min(显式并行宽, 窗口池, 请求槽) 的收敛结果而非可独立声明的原始值，补第五条写读两侧镜像。复发根因已登记：关系清单每轮追加一条，编译赋值链从未整体重建。同一时期 MoE 执行语义也收敛进写侧统一边界（round17 报告、round18 收口、round19 补 IR 自声明无条件读取），错配与旧语义在写盘前指名拒绝。实现位于 `genesim_bridge/placement_export.py:855`、`genesim_bridge/placement_export.py:959` 与 `gene_sim_scheduler.py:6282`，由错配矩阵负例与六处夹具派生同步验证。

## 五、改动说明

### 5.1 改动总览
　　本次全部改动保持未提交，统计范围为两仓 `git diff HEAD`（基线 `497d1e6`／`3e1259a` 加未提交修复，本次实际验证重新度量）。编译器仓修改 28 个文件：代码 10 个（`+593/-127`）、测试与测试说明 17 个（`+2304/-44`）、循环决策日志 1 个（`+43`）；新增 0、删除 0。GeneSim 仓修改 13 个文件：源码 6 个（`+807/-185`）、测试 6 个（`+2364/-32`）、README 1 个（`+2/-2`）；新增 0、删除 0。核心改动集中在 `runtime/executor.py`、`runtime/kernels.py`、`genesim_bridge/placement_export.py` 与 GeneSim 调度器。

### 5.2 文件改动清单
　　编译器仓全部改动文件见表 4，GeneSim 仓见表 5。

<p align="center">表 4　编译器仓文件改动清单</p>

| 文件路径 | 改动类型 | 改动内容 | 对应目标 |
|----------|----------|----------|----------|
| `backend/hal_numpy.py` | 修改 | `envelope_shapes` 绑定与 `bound_shape_tokens` | G2/G3 |
| `backend/vllm_worker.py` | 修改 | 影子游标、原子换快照、重放凭证作废 | G3 |
| `runtime/compile.py` | 修改 | 并发参数校验规范化、几何与序列包络校验 | G4 |
| `runtime/exec_plan_gen.py` | 修改 | `_clamped_rows` 按 T 轴表达式求值 | G2 |
| `runtime/executor.py` | 修改 | 包络执行、按 B 切块、容量规划、decode 分流 | G3 |
| `runtime/kernels.py` | 修改 | 专家链 `k_e` 截断与 silu 缓存分流 | G2 |
| `runtime/scheduler.py` | 修改 | `_shape_env` 消费 `bound_shape_tokens` | G2 |
| `genesim_bridge/placement_export.py` | 修改 | v4 九字段五派生终检、MoE 语义写侧收敛 | G4 |
| `scripts/export_pp_placement.py` | 修改 | `--batch-size` 旋钮透传 | G4 |
| `scripts/run_full_pipeline.py` | 修改 | 失败模式措辞统一 exact 口径 | G4 |
| `docs/decisions.tsv` | 修改 | 循环决策日志追加（过程记录） | — |
| `tests/README.md` | 修改 | 失败模式描述统一 exact 口径 | G5 |
| `tests/test_cli_concurrency.py` | 修改 | CLI 透传与并发旋钮用例 | G4 |
| `tests/test_comm_row_clamp.py` | 修改 | 扁平 `mul(B,T)` 表达式求值新例 | G2 |
| `tests/test_compile_batch_size.py` | 修改 | 几何契约、整型规范化、负例矩阵 | G4 |
| `tests/test_genesim_simulation.py` | 修改 | v4 消费用例与措辞更新 | G5 |
| `tests/test_group_execution.py` | 修改 | B 切块、跨 wave 组、docstring 契约置换 | G3 |
| `tests/test_moe_dispatch.py` | 修改 | 旧语义措辞统一、拒绝负例保留 | G4 |
| `tests/test_moe_ep.py` | 修改 | EP/TP 行数对账扩展 | G2 |
| `tests/test_moe_exact_dispatch.py` | 修改 | HF 对拍、行数守恒、组级锚点 | G2 |
| `tests/test_moe_rows_kernels.py` | 修改 | 内核级 `k_e` 截断与缓存用例 | G2 |
| `tests/test_multi_batch_pipeline.py` | 修改 | 跨仓端到端与 M2 物理组语义 | G3 |
| `tests/test_multi_request_decode.py` | 修改 | 单行波推迟追平、逐 token 一致 | G3 |
| `tests/test_preemption.py` | 修改 | 影子游标、重放凭证作废、守恒 | G3 |
| `tests/test_runtime_scheduler.py` | 修改 | `_shape_env` 契约（假 HAL 同步） | G2 |
| `tests/test_sidecar_concurrency.py` | 修改 | v4 契约、MoE 语义矩阵、错配矩阵 | G4 |
| `tests/test_slot_isolation.py` | 修改 | `envelope_shapes` 绑定契约新例 | G2 |
| `tests/test_vllm_capabilities.py` | 修改 | worker 环境解析正整数边界 | G4 |

<p align="center">表 5　GeneSim 仓文件改动清单</p>

| 文件路径 | 改动类型 | 改动内容 | 对应目标 |
|----------|----------|----------|----------|
| `README.md` | 修改 | 计数口径与 PIM 服务契约说明 | G3 |
| `src/ir/model_ir.py` | 修改 | `moe_hit_fraction` 字段、纯度契约注释 | G2 |
| `src/ir/trace_ir.py` | 修改 | `Request.execution_envelope` 唯一真源 | G4 |
| `src/main.py` | 修改 | summary 落盘 M2 四键 | G3 |
| `src/pim/capacity.py` | 修改 | 峰值与执行包络交叉断言 | G4 |
| `src/scheduler/gene_sim_scheduler.py` | 修改 | M2 资格与分解、物理组、exact 组级、读侧契约 | 全部 |
| `src/vpu/vpu.py` | 修改 | PIM 固定/行项服务契约、profile 原料 | G2/G3 |
| `tests/sim/test_compiler_placement.py` | 修改 | 错配矩阵、注册表、三入口负例 | G4 |
| `tests/sim/test_cost_sidecar.py` | 修改 | 双测点分解新例 | G3 |
| `tests/sim/test_main.py` | 修改 | M2 四键落盘用例 | G3 |
| `tests/sim/test_moe_execution_cost.py` | 修改 | exact 折算、全命中、纯度对照 | G2 |
| `tests/sim/test_pim_capacity.py` | 修改 | 执行包络同源三例 | G4 |
| `tests/sim/test_pipeline_execution.py` | 修改 | 包络、物理组、组级契约黄金值 | G3 |

### 5.3 核心函数清单
　　理解本次改动所需的核心函数见表 6。

<p align="center">表 6　核心函数清单</p>

| 函数/类 | 位置 | 改动类型 | 作用 | 调用方 |
|---------|------|----------|------|--------|
| `step_wave_batched()` | `runtime/executor.py:298` | 修改 | 分组切块、几何断言、prefill 预检 | `run_one_step` |
| `run_one_step()` | `runtime/executor.py:481` | 修改 | 波准入容量规划与跨 wave 摊平 | `run_decode_loop` |
| `_valid_rows_of()` | `runtime/kernels.py:999` | 新增 | 专家链命令运行期有效行数 `k_e` | 各链内核 |
| `_retain_victim()` | `backend/vllm_worker.py:618` | 修改 | 原子换影子快照、作废重放凭证 | `PIMWorker` 抢占 |
| `concurrency_payload()` | `genesim_bridge/placement_export.py:855` | 修改 | v4 九字段与五条派生写侧终检 | 导出主链 |
| `_resolve_exported_moe_execution()` | `genesim_bridge/placement_export.py:959` | 新增 | MoE 语义三方同源写侧收敛 | 导出主链 |
| `dispatch_ops()` | `gene_sim_scheduler.py:9013` | 修改 | 物理组凑组与 exact 组级分流 | `_execute_pipeline` |
| `_apply_exact_dispatch_billing()` | `gene_sim_scheduler.py:657` | 修改 | 组级双行数 exact 计费 | `dispatch_ops` |
| `_validate_concurrency_block()` | `gene_sim_scheduler.py:6282` | 修改 | 读侧 schema、派生核对、登记 | `_load_compiler_placement` |
| `_service_factor()` | `genesim/src/vpu/vpu.py:317` | 新增 | PIM 固定/行项服务契约因子 | `execute`/`execute_profile` |

### 5.4 数据结构与接口变更
　　为了表达「每行查询 token 数」与「符号形状」两个语义，已有 `ExecutionContext` 缺少包络执行开关，导致静态 B 通信行数被错误收缩。因此新增 `envelope_shapes` 字段与 `bound_shape_tokens` 属性（`backend/hal_numpy.py:42`、`backend/hal_numpy.py:498`）。

```python
envelope_shapes: bool = False   # 为真时符号形状与通信行数按编译包络，不随 num_tokens 收缩
```

　　默认 `False` 等价于改动前行为，B=1 路径调用方无需改动；静态 B 批量执行由 `execute_plan` 显式置位。

　　为了跨仓共享编译几何，v4 并发块从八字段扩为九字段（`genesim_bridge/placement_export.py:855`），新增 `batch_size` 与 `prefill_seq_len`，均从 `CompiledModel` 派生：

```python
{"num_request_slots", "num_parallel_slots", "act_pool_slots", "kv_pool_slots",
 "blocks_per_request", "kv_slot_tokens", "max_seq", "batch_size", "prefill_seq_len"}
```

　　旧 v4 产物缺任一字段在 GeneSim 加载时即拒绝并指引重新导出，读侧调用方需按九字段消费。

　　为了分流 exact 的固定项与行项，`Operator` 新增运行期字段 `moe_hit_fraction`（`genesim/src/ir/model_ir.py:135`，默认 1.0、不参与序列化），与既有 `moe_cost_fraction` 配对被 `_service_factor` 消费；GeneSim 侧另新增 `Request.execution_envelope()`（`genesim/src/ir/trace_ir.py:47`）作为单请求执行包络唯一真源，C4 核对与容量链共用并交叉断言。两者默认值均等价旧行为，非 exact 路径调用方无需改动。

## 六、验证

### 6.1 验证环境
代码基线：编译器 `pengcheng`@`497d1e6`、GeneSim `pengcheng`@`3e1259a`，均含 round01–round20 未提交修复；运行环境：编译器 Python 3.10.20、torch 2.9.1+cpu、transformers 4.57.6（`env-pytorch.sh`），GeneSim 项目 `.venv`（`uv run`）Python 3.12.3、torch 2.14.1+cpu（环境读数来自 round21 实测记录）。

### 6.2 验证命令与结果
　　为了验证总体目标，本文采用证据适用性核对加分层复用的方法。首先通过 git 层核对确认两仓源码与测试自 round21 验证后零变化，使 round20 的测试证据保持适用；然后复用 round20 修复完成后的主链回归（覆盖 exact 对拍、EP/PP、多请求、组执行、sidecar 契约、跨仓端到端）与定向组（覆盖 v4 几何矩阵、注册表、包络与组级计费）；循环启动前的基线验证仅作为修复链起点。全量回归、7B、CEVA/GC 与真硬件按需求边界不执行。各验证项的命令与证据状态见表 7。

<p align="center">表 7　验证命令与结果</p>

| 验证项 | 命令 | 结果 | 结论 | 证据状态、来源、基线与环境 |
|--------|------|------|------|----------------------------|
| 两仓净改动核对 | `git diff HEAD` 哈希与统计 | GeneSim 哈希与 round21 记录一致；编译器代码 `+593/-127`、测试 `+2304/-44` 与记录逐字一致，差异仅 `docs/decisions.tsv` +43（过程日志） | 通过 | 本次实际验证；基线两仓 HEAD 加未提交修复 |
| 未提交状态核对 | `git status` | 两仓全部修复保持未提交 | 通过 | 本次实际验证；同上 |
| 编译器主链回归 | pytest 七文件（见下方命令块） | 77 项通过（680.65s）、失败 0 | 通过 | 复用已有验证；round20 修复完成后执行，来源 `implement` 7.3/8；本轮核对代码未变 |
| 编译器定向组 | `test_sidecar_concurrency` 等 | 13+329 项通过、失败 0 | 通过 | 复用已有验证；同上 |
| GeneSim 定向组 | `run.sh --test` 三件套 | 188+95+40 项通过、失败 0 | 通过 | 复用已有验证；同上 |
| 循环前基线 | 设计文档 §三 命令 | 编译器 16 项、GeneSim 53+40+159 项通过 | 通过 | 复用已有验证；仅作起点，不证明当前修复 |
| 全量 pytest、7B、CEVA/GC、真硬件、predictor 存量 | — | 未执行 | 未执行 | 仅核对实现但未执行；需求边界禁止（request §四） |

　　复现命令如下（第一组为本轮实际执行的 git 核对；后三组为 round20 实际执行的测试命令，本轮核对代码未变后复用其结果，未重复执行）：

```bash
# git 层核对（本次实际验证）
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler && git diff HEAD | sha256sum
cd /data/fjg/pengcheng/flagOS/genesim && git diff HEAD | sha256sum

# 编译器主链七文件（复用 round20 结果）
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source /data/fjg/pengcheng/flagOS/flagOS-installed/pytorch/env-pytorch.sh
python -m pytest tests/test_moe_exact_dispatch.py tests/test_moe_ep.py tests/test_multi_request_decode.py tests/test_group_execution.py tests/test_sidecar_concurrency.py tests/test_multi_batch_pipeline.py tests/test_ir_cost.py -q

# 编译器定向组（复用 round20 结果）
python -m pytest tests/test_sidecar_concurrency.py -q
python -m pytest tests/test_placement_export.py tests/test_compile_batch_size.py tests/test_multi_batch_pipeline.py tests/test_genesim_simulation.py -q

# GeneSim 定向组（复用 round20 结果）
cd /data/fjg/pengcheng/flagOS/genesim
./run.sh --test compiler_placement
./run.sh --test pipeline_execution
./run.sh --test config_loader
```

### 6.3 验收标准对照
　　逐条对照需求文档第三节验收判据的结果见表 8。

<p align="center">表 8　验收标准对照</p>

| 验收标准（来自需求文档） | 验证方法 | 结论 | 证据 |
|--------------------------|----------|------|------|
| 数值：与单请求/HF 参考 token 级一致 | 静态 B 双分支 HF 逐字对拍、多请求主等式 | 满足 | 表 7 主链与定向组 |
| 内存：窗口不冲突、KV 不多算、缓冲无违例 | 影子生命周期、单行波推迟、槽隔离用例 | 满足 | 表 7 中 `test_preemption` 等定向组 |
| 成本：合并只省 (B−1)×固定项、事件恰好一次 | 包络黄金值、组级锚点、资源账对账 | 满足 | `TestPimServiceCostContract` 18 项 |
| 契约：缺块缺字段、超槽、超包络、超宽必失败 | 错配矩阵与三入口负例 | 满足 | `test_sidecar_concurrency` 与 `compiler_placement` |
| 回归：最小复现常驻、修复只跑受影响测试 | 45 项负例常驻、逐轮定向回归 | 满足 | `implement` 4.2 与 7.3 |

### 6.4 评审情况
　　本需求共进行 21 轮评审：round01–round20 确认 45 项问题（严重 13、高 16、中 12、低 4），其中 round09 与 round17 两轮报告后未单独闭合、并入下一轮落地；round21 终审 0 项问题。各轮核心问题及最终状态见表 9。

<p align="center">表 9　评审问题与修复状态</p>

| 轮次 | 核心问题 | 修复状态 | 最终证据 |
|------|----------|----------|----------|
| r01 | 通信错裁行、组宽漏 B、M2 误并等 7 项 | 已修复 | R1–R7 常驻测试 |
| r02 | predictor 绕过 C3–C5；静态 B 越声明窗口 | 已修复 | R8/R9 负例红灯后绿灯 |
| r03 | C4 序列真源错位；无系数标量误并 | 已修复 | R10/R11 |
| r04 | 影子恢复未拷贝、C5 缺 B 真源等 5 项 | 已修复 | R12–R16 |
| r05 | m<B 包络计费（Q3 定案）；decode 绕过编排 | 已修复 | R17–R19 |
| r06 | 包络计费依附合并开关（m=1 漏影子） | 已修复 | R20 |
| r07 | 跨仓凑组口径分裂；并发字段静默转型 | 已修复 | R21–R23 |
| r08 | PIM profile 重复计固定项；NumPy 整型落盘失败 | 已修复 | R24–R26 |
| r09 | prefill 包络未跨仓等 2 项（未闭合） | 并入 round10 | — |
| r10 | 重放凭证未作废；prefill 包络；缓存键缺身份 | 已修复并闭环 | R27–R30 |
| r11 | 无块产物包络退配置 m | 已修复 | R31/R32 |
| r12 | B=1 prefill 越界旁路；序列参数整型绕开 | 已修复 | R33/R34 |
| r13 | 单行波绕过 KV 预留；prefill 超 max 穿透 | 已修复 | R35/R36 |
| r14 | 专家链按包络行数执行 | 已修复 | R37 行数对账 |
| r15 | 组级固定项重复计费；silu 缓存键随 `k_e` 增长 | 已修复 | R38/R39 锚点 |
| r16 | 影子路由扩大命中并集；开关残留清扫 | 已修复 | R40/R41 黄金值修正 |
| r17 | MoE 语义三方错配外流（未闭合） | 并入 round18 | — |
| r18 | MoE 语义写侧收口；注册表跨产物残留 | 已修复并闭环 | R42/R43 |
| r19 | 非 MoE IR 自声明提前置空 | 已修复 | R44 矩阵用例 |
| r20 | v4 并行宽派生关系缺失 | 已修复 | R45 错配矩阵 |
| r21 | 终审复核 | 通过 | round21 报告 0 项 |

　　当前未修复 0 条；跨轮重复问题（如 round02→round15 的缓存键链、round12/13→round20 的派生关系追加模式）已按最终结果合并核对，复发链在 `implement` 1.3 逐轮记录。

## 七、与设计的差异
　　本节记录最终实现与设计文档及评审修改思路的出入及原因，逐条对照结果见表 10。差异多为语义澄清或等价实现取舍，其中两条口径由用户定案后落地。

<p align="center">表 10　与设计的差异</p>

| 设计条目 | 设计方案 | 最终实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| design §二 C5 | 未区分 C3/C5 宽度口径 | C3 驻留宽、C5 执行宽分开 | 驻留与执行是两个概念 | 否（语义澄清） |
| round01 问题 3 | 缓存键含逐成员签名 | 未追加签名 | 同 ΣTq 已完备 | 否（等价取舍） |
| round01 问题 4 | 必要时多形状分解 | 双测点线性求解 | 产物已携双测点 | 否（落在选项内） |
| round03 问题 1 | 包络按历史+输出整估 | 峰值精确到 −1 | 与容量链逐字对齐 | 否（语义澄清） |
| round04 问题 2 | m<B 口径先设计定案 | 先落硬边界，Q3 定案后 round05 实现 | 新口径需定案 | 是（用户定案） |
| round04 问题 2 | 旧 v4 限制或登记二选一 | 缺字段即拒绝、不升 v5 | 升版会静默丢核对 | 否 |
| round14 问题 1 | 全链成员一律截断 | 四类真实链内核截断 | 视图与门控不在命令集合 | 否（落在选项内） |
| round14 问题 1 | 编译内核同样按 `k_e` 截断 | 部分命中回退镜像 | 改工具链超审计范围 | 否（落在选项内） |

## 八、当前遗留问题
　　本节汇总当前尚未关闭的边界类事项，均为验证边界而非代码缺口，逐条状态见表 11。

<p align="center">表 11　当前遗留问题</p>

| 编号 | 问题描述 | 影响范围 | 来源 | 状态 |
|------|----------|----------|------|------|
| L1 | v3 单点实测标量无法分解固定/行项 | exact 计费与 M2 合并被明确 RuntimeError，其余旧口径 | `implement` 5.1 K1 / Q1 | 已规避 |
| L2 | 7B 长跑、CEVA/GC、真硬件未执行 | 结论限 CPU 假后端与定向用例 | request §四 / Q2 | 未关闭 |
| L3 | predictor `test_collect`/`test_dataset` 存量失败 | 未归因于本范围提交 | request §四边界 | 单列未归因 |

　　除上述边界外无已知代码缺口。已核对：45 项评审问题全部修复且终轮 0 项新增，表 7 全部已执行验证项通过，表 1 五项核心目标全部完成。

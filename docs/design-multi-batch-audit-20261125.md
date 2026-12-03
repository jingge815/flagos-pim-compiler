# 技术设计文档：多 batch「真支持」证据级审计
> 文档编号：design-multi-batch-audit-20261125  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-multi-batch-audit-20261125.md（G0–G7、R1–R6、E1–E7）  
> 关联项目：flagos-pim-compiler、genesim  
> 选型底稿：docs/arena/multi-batch-audit/select.md（base=candidate-02-deepseek，融合清单见文末选型记录）

> **编辑记录（S3 执行前补全，显著标记）**：本稿原为 S2 arena 移植合成的产物，2026-11-25 16:00 因 API 限额中断于 §4.6（截断版备份在 `test-results/multi-batch-audit-20261125/meta/design-truncated-backup-20261125.md`）。S3 开工前按 select.md 的选型结论（base=candidate-02-deepseek + 已并入 §4.3 的两条 glm 移植）把缺失的 §4.7–§七从 base 候选稿移植补全，只做编号衔接与「设计阶段数字改标预期参考」两类适配；补全内容不代表新的设计决策。

## 一、设计概述

### 1.1 需求背景回顾
　　三个仓各自都有「多 batch 已支持」的表面证据：编译器侧有执行并行 Phase 1（每请求激活窗口/块表窗口/wave 并发）与混批策略层，genesim 侧有多请求离散事件仿真，调度套件还有水位/抢占/retain 旋钮。老板要求逐条确认多 batch 是否「真的实现」，每条要证据，不支持的作为严重问题记录。本轮只做证据级审计：不加功能、不修问题，只裁决加最小探针，产出 `docs/review-multi-batch-20261124-round01.md`——7 个子问题 × 全链路各阶段的结论矩阵、每格证据块、严重问题清单与修复点推荐。

### 1.2 设计目标
　　把 G0–G7 与 R1–R6 落成一套可重复执行的审计流程：先钉死可复核性基线并冻结判据，再按静态盘点、编译期探针、仿真期探针、管线载体真仿真四层执行 E1–E7，最后用机器可检查的反向验收证明「每个结论都能被第二个人重放」。设计完成后，实施者不需要再做方案判断，只需按 §6 的任务 DAG 执行命令、把产物填进证据索引并成稿。

### 1.3 设计范围
- 包含范围：七子问题 × 七阶段的结论矩阵模板与预注册判据；E1–E7 的实验设计、命令、产物与判定公式（含管线载体真仿真臂）；最小原型探针与三路线推荐；严重问题清单与修复点推荐；CLAUDE.md「禁止擅自新增功能」条款草案；审计报告成稿与反向验收脚本。  
- 不包含范围：新增任何产品功能；修复审计发现的 bug（只记录并给修复点）；论文调研类 rider；调度套件提交；CEVA 链路；任何 git commit；修改 CLAUDE.md 或三仓源码。  

　　需求覆盖对照如下，正文各节按此表落点。

| 需求 | 含义 | 本文落点 | 最终证据位置 |
| --- | --- | --- | --- |
| G0 | 只裁决加最小探针，不加功能不修问题 | §1.3、§4.11、§5.1 | 探针清单与回滚记录 |
| G1 | 全链路打通 | §4.3、§4.8 | 矩阵 Q1 行（含管线载体臂） |
| G2 | 评估模型收益与代价 | §4.5、§4.7 | 矩阵 Q2 行、E5 |
| G3 | 优化真实现 | §4.3、§4.5、§4.7 | 矩阵 Q3 行 |
| G4 | KV/内存/排布器/算子编译器 | §4.3、§4.6、§4.8 | 矩阵 Q4 行 |
| G5 | genesim 对不同 batch 评估并给瓶颈 | §4.5、§4.7 | 矩阵 Q5 行、E3 |
| G6 | 多 batch 评估准确性 | §4.7 | 矩阵 Q6 行、E5 |
| G7 | 三仓同步与单 batch 硬编码 | §4.8 | 矩阵 Q7 行、E6 |
| R1 | 可复核性基线与证据协议 | §4.1 | `meta/baseline.json` |
| R2 | 结论矩阵与 batch 分轴 | §4.2 | `evidence/index.json` |
| R3 | E1–E7 全部真实执行 | §4.3–§4.9 | `experiments/*` |
| R4 | 严重问题清单与修复推荐 | §4.10 | 报告 §4–§5 |
| R5 | 最小原型探针 | §4.11 | `probes/` |
| R6 | CLAUDE.md 条款草案 | §4.13 | 报告附录 |

## 二、现状基线

　　为解决「有机制无证据」的问题，先把当前代码的能力边界钉死：已有的是请求级并发（wave/窗口/槽池/连续准入）与逐阶段可落盘产物；尚不支持的是张量 batch 维（A 轴）与编译器并发参数到 genesim 的接口传递（B 轴跨仓）。以下结论全部来自本轮实际读码与实测，`file:line` 为当前 commit（flagos-pim-compiler `405a064`、genesim `766e525`）。设计阶段另做了一组可行性实测（§2.5–§2.6），只作可执行性依据与「预期参考」，不作为审计结论；Phase C 会在审计自有根目录重跑一遍。

### 2.1 基线与可复核性现状
　　三仓 commit 已核实：编译器 `405a06481ff6…`、genesim `766e5256b78c…`、installers `33b677563cd5…`。编译器仓执行 `python -c "from genesim_bridge.paths import describe; print(describe())"` 返回**格式化字符串**（`genesim_bridge/paths.py:252`），共 18 行：12 个路径键加 6 个 PIM 默认值；需求文档写的「12 个键」只数了路径键。genesim 侧 `PIM_COMPILER_ROOT` 探测在 `genesim/scripts/refine_ir_with_flagtree.py:100-116`：环境变量优先，否则按相对布局回退，找不到报错。被文档称为「逐节点对拍器」的 `tests/assert_node_matches_ref.py` 实测是 0 字节空文件（`git log --follow` 只有初始提交 `f8ac5c6`），对拍职能实际由执行器层测试承担（§4.4），这直接改变 E2 的设计。

### 2.2 张量 batch 维结构性恒 1
　　编译链从图输入到算子编译请求都没有 batch 维。预填充导出用 `torch.arange(seq_len).unsqueeze(0)` 造 `[1, T]`，动态维只有第 1 维 `T`；解码导出直接给 `tensor([[0]])`，batch 恒 1（`runtime/compile.py:426-438`）。执行器把 token 列表包成 `[1, len(ids)]`（`runtime/executor.py:451-453`）。放置导出向算子编译器发 `arg_shapes=[(1, local_in), (local_out, local_in)]`，注释明说 M=1 是 decode 口径（`genesim_bridge/placement_export.py:213-224`）；B 路每份 trace 只覆盖 1 个查询 token（`placement_export.py:262` 的 `_BPATH_TRACE_TOKENS = 1`）。成本提取的两个代表点固定为 `(Tq=seq_len, Tp=0)` 与 `(Tq=1, Tp=seq_len)`（`genesim_bridge/cost_extractor.py:575-576`），`ShapePoint` 只有 `tq/tp` 两个字段（`genesim_bridge/op_classify.py:106-119`）。genesim 侧把 `scheduler.execution_microbatch_size` 钉死为 1，非 1 直接抛「cross-request tensor batching is not implemented」（`src/scheduler/gene_sim_scheduler.py:6788-6800`，配置校验在 `src/config_loader.py:737-746`）。因此当前系统的「多 batch」语义是**请求间并发**，不是把 B 折进 GEMM 的 M 维；后文把前者记为 B 轴、后者记为 A 轴，另加 C 轴（流水 micro-batch）与 D 轴（权重复用），矩阵每格必须写明覆盖哪几根轴。

### 2.3 请求间并发机制与 KV/内存规划
　　编译器把并发做成「窗口 + 槽池」：`compile_llama2` 接受 `num_request_slots`、`act_pool_slots`、`num_parallel_slots`、`kv_pool_slots`、`block_table_slots`，激活窗口池默认 8（`PIM_ACT_POOL_SLOTS` 可覆盖），并发宽度取 `min(4, 池深, 请求槽)`；KV 物理槽池自动定容为 `num_request_slots × 每请求块数 + 1`（null 块），且每台 DPU 的块表有 `block_table_slots` 份（`runtime/compile.py:498-511`、`:533-556`）。执行器按 FCFS 把活跃请求切成 wave，wave 内每请求用自己的激活窗口与块表窗口并发执行（`runtime/executor.py:295-384`）。vLLM worker 另有一套启动期/每步旋钮：`PIM_KV_POOL_SLOTS`、`PIM_KV_WATERMARK`、`PIM_KV_RETAIN`、`PIM_WIDTH_POLICY/COSTS`（`backend/vllm_worker.py:188-205`、`:239-244`），其中水位与 retain 只存在于 worker，genesim 无对应机制——请求一旦 active 必须跑完 `output_length` 个 forward（`gene_sim_scheduler.py:8235-8249`）。

　　内存规划把每台 DPU 的 MRAM 分成权重、KV、激活三区：`DPUPlan.weight` 是权重名到 offset 的映射，`kv_base` 是权重区末址，`act_base` 是 KV 区末址，`total` 是三区末端；`plan_dpu` 依次打包权重、建 KV 布局、贪心复用激活区，并把「三区 + 内核 tile」与预算比较，超限直接抛（`memory/mem_planner.py:73-90`、`:418-499`）。KV 布局的字节公式是 `block_table_slots × block_table_bytes + pool_slots × slot_bytes`，其中 `slot_bytes = 2 × 层数 × 本 DPU KV 头数 × align_up(slot_tokens × head_dim × dtype, align)`，`blocks_per_request = ceil(max_seq / slot_tokens)`（`memory/kv_layout.py:65-109`）。三区字节只在导出脚本里以文本打印（`scripts/export_pp_placement.py:64-82`），`run_full_pipeline.py` 不落盘内存 plan 文件；这决定了 E1 编译层的证据要么从导出 stdout 抓取，要么用 API 探针直读（§4.3 第 1 步）。placement sidecar 是跨仓的唯一结构化握手：版本 3，顶层键为 `version/source_ir/ir_num_operators/model_id/ir_fingerprint/requires_pimir/operators/hw_budget/collectives/fused_activations`（`genesim_bridge/placement_export.py:944-1012`），per-op 只有 `device_hint/op_type/shards/semantic_role/weight` 等，**没有任何 batch、请求数或并发字段**——这是 §2.5 要实测的断链点。

### 2.4 成本模型与评估面
　　`ir_cost.py` 的三处公式是 E5 的手算基准：tile 级 `tt.dot` 记 `2·M·K·N`（`genesim_bridge/ir_cost.py:305-315`），算子级 `pim.matmul` 记 `2·m·k·n`（`:345-354`），`pim.paged_attn` 记 `4·tokens·hist·head_dim + 5·tokens·hist`（`:356-366`）。三个公式都没有 batch 系数。genesim 侧 predictor 的请求级特征确实含 `log_group_count`、`log_effective_max_inflight_requests`、`log_execution_microbatch_size`（`src/predictor/dataset.py:83-98`），但 `execution_microbatch_size` 恒为 1，且没有张量 batch 维特征；`src/predictor/runtime.py:596-600` 同样把 `cross_request_tensor_batching` 写死为 `False`。

### 2.5 侧车与 IR 的 B 吞噬：设计阶段实测
　　为确认「B 是否穿到跨仓产物」，设计阶段在真实 llama2-7B、tp8_pp1 下做了单变量扫描：`num_request_slots = act_pool_slots = B ∈ {1,4}`，其余编译参数固定（`prefill_seq_len=16`、`max_seq=64`、8 DPU、4 tasklet），走与 `scripts/export_pp_placement.py` 相同的编译与导出路径（探针与产物在 `test-results/design-probe-multi-batch-20261125/e1/`，仅作预期参考）：

| 指标（每 DPU） | B=1 | B=4 | 关系 |
| --- | --- | --- | --- |
| 权重区字节（`plan.kv_base`） | 1,914,446,080 | 1,914,446,080 | 不变（D 轴成立） |
| KV 区字节（`act_base - kv_base`） | 5,242,944 | 17,826,048 | 3.4000×；Δ = 12×1,048,576 + 3×64 |
| 激活区字节（`total - act_base`） | 1,188,352 | 4,753,408 | 4.0× |
| KV 物理槽数 | 5 | 17 | `B×4 + 1`（null 块） |
| 块表份数 | 1 | 4 | 每请求一份 |
| placement sidecar sha256 | `2f8e9191…` | `2f8e9191…` | **完全相同** |
| placed IR sha256 | `b4eee5fb…` | `b4eee5fb…` | **完全相同** |

　　三区字节逐字节对账成立：B=4 的 KV 增量 12,583,104 = 12 个槽 × 1,048,576 + 3 份块表 × 64，全部能按请求粒度解释；权重区完全不变，说明 D 轴在规划层是真的。与此同时，**内存规划变了而 sidecar 与 placed IR 一个字节都没变**：编译器把 B 用在了自己的内存蓝图里，却没有把任何一个并发参数写进跨仓产物。genesim 只能从 trace 请求数与 `scheduler.max_inflight_requests` 自己造一个 B，无法知道这份放置是按 B=1 还是 B=4 规划的内存。这是 Q7「静默错配风险」的直接实测证据，也是 §4.11 推荐 sidecar 路线的依据。

### 2.6 设计阶段可行性实测汇总
　　下列数字证明验证方案可执行、命令可复跑；它们不是审计结论，且因已知答案而只作「预期参考」（见 §4.2 的预注册污染规则）。Phase C 会把同样的命令重跑到 `test-results/multi-batch-audit-20261125/` 并登记进证据索引。

| 实验 | 命令（摘要） | 实测结果 | 产物 |
| --- | --- | --- | --- |
| E1 小模型计划扫描 | `e1/mem_plan_scan.py` | 12.9s；B=1→4：权重 103,552 不变，KV 8,256→20,736（2.51×），激活 4.0× | `e1/mem_plan_scan.json` |
| E1 真实 B 扫描 | `e1/real_scale_b_scan.py {1,4}` | 1m05/1m02；sidecar/IR sha 相同，三区见 §2.5 | `e1/scan_b{1,4}/` |
| E1 等效链路 | 导出 → `refine --ir-level oplevel` → `run.sh --config` | 导出 1m06s；精化 39s；仿真 6–9s | `e1/chain/` |
| E2 多请求对拍 | `pytest test_multi_request_decode.py test_parallel_requests.py -q` | 24 passed，219.70s，token 逐字相等 | `e7/e2_multi_request_tests.log` |
| E3 并发定档 | `chain_b{1,4,4_serial}.yaml` + 时间线统计 | T1=1.9676s，T4=2.0336s，T4/T1=1.0335；串行对照 7.8705s（4.0×） | `e1/chain/results_*` |
| E4 旋钮 | `execution_microbatch_size=2` / `prefill_decode_overlap=true` / `PIM_ACT_POOL_SLOTS={1,4}` | microbatch=2 被配置校验拒绝；overlap 与基线同为 2.0336s；ACT_POOL 使激活区 4×、权重不变 | `configs/`、`e1/env_knob_probe.json` |
| E5 手算 | `e5/ir_cost_probe.py` | 2MNK=32,768 相等；paged_attn=33,088 相等；同工异形两组同为 67,108,864 | `e5/ir_cost_probe.json` |
| E6 静态 | grep 三仓 | contracts 无 batch 字段；编译器仅 1 处 `batch=1` 注释；installers 无 batch 代码 | `e6/` |
| E7 盘点 | `pytest --collect-only -k …` | 32 例命中，含 9 例仅词面相关 | `e7/` |
| 回归 | 快速子集 / genesim 自检 | 32 passed（243.71s）；pipeline_execution/scheduler/config_loader 全过 | `e7/fast_subset.log` |
| E5 predictor | `simulation_backend: predictor` | `FileNotFoundError: checkpoints/predictor/best_model.pt`；工作区无该权重 | `configs/chain_b4_predictor.yaml` |

　　另有三项对设计有直接影响的实测：其一，`summary.json` **不落盘** `scheduler_semantics` 与 `max_observed_inflight_requests`（`src/main.py:333-353` 只写选定的扁平字段；`gene_sim_scheduler.py:9909-9921` 的字段停留在内存 results 里），E3/E4 的并发证据必须读 `request_metrics.json` 与 `timeline.json`；其二，默认无 sidecar 的启发式放置下 T4/T1=3.996，同一 genesim 在编译器放置产物 + oplevel 成本下 T4/T1=1.0335；进一步用同一份精化 IR 只去掉 sidecar，T4/T1 回到 3.9947，**翻转来自放置而非成本口径**，E3 必须钉死放置来源并跑三臂隔离；其三，`prefill_decode_overlap` 在放置与未放置两条链上都与基线逐位相同，是只在 legacy `schedule_batch` 消费的死旋钮（`gene_sim_scheduler.py:135-138`、`:3763-3796`）。

## 三、总体设计

### 3.1 总体设计概述
　　审计要解决的不是「有没有代码」，而是「代码机制是否在产物层闭环」。当前不足有三类：其一，代码引用可以讲出任何故事，单靠读码无法排除「有函数但没接线」；其二，同一配置下「测不到差异」与「没有差异」不可区分，必须有正控；其三，报告一旦允许事后补判据，结论就不可信。因此技术路线是**分层证据栈**：用静态盘点缩小怀疑面，用预注册冻结判据，用由便宜到贵的四层实验（预检轨 → 计划级/编译层探针 → 带放置产物的等效链路真仿真 → 管线载体真仿真）产出可复跑证据，用双源交叉与反向验收堵住「全绿无 diff」的假支持。

　　对七个子问题的方法映射：Q1 全链路用「真实放置产物 + oplevel 精化 IR + genesim 真跑」的等效链路加一次管线载体真仿真裁决，而不是用测试通过代替；Q2/Q6 用 E5 的手算、同工异形与 predictor 特征面对查；Q3 用 E1 的权重区不变（D 轴）、E3 的 T4/T1（B/C 轴）与 A 轴缺件推断；Q4 用三区公式、KV 布局与算子编译请求的 M 维逐段核对；Q5 用不同 B 的 makespan/throughput 与是否有 batch 维搜索入口；Q7 用跨仓接口两侧对查表加 sidecar 字节比对。

#### 3.1.1 候选形态对比
　　开工前比较三套审计执行形态，逐条对比如下。

| 维度 | 形态甲：全量重跑式 | 形态乙：分层证据栈（选定） | 形态丙：测试驱动式 |
| --- | --- | --- | --- |
| 做法 | 每个矩阵格都用 llama2 全量流水线重跑一次 | 静态盘点 + 编译层探针 + 等效链路与管线载体各一条 B=1/B>1 真仿真 | 以现有 pytest/genesim 测试通过作为每格证据 |
| 证据强度 | 高，但慢且大量格无对应产物 | 高：每格有产物/命令/file:line，双源交叉 | 低：需求明确禁止「测试通过」替代端到端证据 |
| 时间 | 数十次 7B 编译与仿真，8 小时以上 | 核心约 4 小时 + 管线臂时间盒上限 3 小时 | 最快 |
| 主要风险 | 超时后无声缩水；缓存污染 | 需要预注册与正控纪律 | 把函数级测试误读为全链路支持 |
| 结论 | 放弃：违反「禁止反复跑 llama2 慢用例」且收益低；仅吸收其「载体至少真跑一次」为一个时间盒臂 | **采用** | 放弃：与裁决规则直接冲突 |

　　形态乙的代价是要求审计者先写判据再跑实验；这正好满足需求的反向验收（判据未预注册即审计失败），不是额外负担而是验收前提。

#### 3.1.2 B 轴映射的两套候选
　　「B」在原需求里没有唯一定义，必须先钉死映射，否则扫描结果不可解释。比较两套映射后选定第二套。

| 方案 | B 的定义 | 能回答什么 | 缺陷 |
| --- | --- | --- | --- |
| 甲：CLI 请求数 | `run_full_pipeline --max-requests B` | 只改 `trace.num_requests`（`:1892-1893`），是观测窗口截取（`src/scheduler/base_scheduler.py:116-117`） | 不进编译图、sidecar、内存规划；用它扫描会把「B 没穿」误判为「B 无收益」 |
| 乙：双层 B（选定） | 编译层 `B_compile = num_request_slots = act_pool_slots`；仿真层 `B_sim = trace 请求数 + scheduler.max_inflight_requests` | 分别回答「编译器是否为 B 规划」与「仿真器是否兑现 B 的并发」 | 需要两个实验臂，报告必须写清是哪一层 |

　　两套映射的差别本身就是 Q7 的答案素材：CLI 只有 `B_sim` 的间接入口（`--max-requests` 只改 trace 观测量，`max_inflight` 只在配置里），`B_compile` 只存在于函数参数与环境变量，缺一个从命令行到编译器的接线。§4.3 第 3 步的管线载体臂使用 `--max-requests` 作 `B_sim` 的载体入口，让它承担「需求点名的载体在 B>1 下端到端真跑」的证据，不把它当 `B_compile` 的扫描旋钮——两层 B 各自的判据不变。

#### 3.1.3 框架与数据流
　　下图区分既有组件（`[既有]`）与新增审计产物（`[新增]`）。审计不修改任何既有组件，只在黑盒边界上调用并把产物落到自有根目录。

```
[既有] HF Llama-2-7B
   └─ torch.export（[1,T] 固定 batch=1）
        └─ graph/comm/memory/runtime 编译（三区、KV 槽池、ExecutionPlan）
             ├─ scripts/export_pp_placement.py → placed.ir + placement.json + 三区 stdout
             ├─ genesim_bridge/ir_cost + refine_ir_with_flagtree (oplevel) → 精化 IR + 成本 sidecar
             ├─ genesim run.sh（trace + sim config）→ summary/request_metrics/timeline
             └─ scripts/run_full_pipeline.py（--max-requests B，含 pimir 精化与 FlagTree）
                  → artifacts/ 四件套 + *_pimir.yaml + pim_traces_pimir/ + results_pimir/
[新增] test-results/multi-batch-audit-20261125/
   ├─ meta/{baseline.json, prereg.md, prereg.sha256}
   ├─ evidence/index.json          # 格 → 命令/产物/diff/sha256
   ├─ experiments/E1..E7/          # 本轮一手产物（含 e1/pipeline/ 管线臂）
   ├─ probes/                      # 探针脚本与回滚说明
   └─ gate_report.json             # 反向验收机器结论
[新增] docs/review-multi-batch-20261124-round01.md   # 唯一 tracked 交付物
```

### 3.2 与现有逻辑的衔接
　　审计不需要在既有流程里插入代码；它把三仓当成三个黑盒，按「编译 → 精化 → 仿真」的既有阶段串起来，数据只通过文件流动。编译阶段的入口是 `scripts/export_pp_placement.py`（`main()` 在 `:167-234`，内部调用 `compile_llama2` 与 `export_placement_to_genesim`）；它打印三区容量但不落盘，所以审计用 API 探针直读（§4.3 第 1 步）。精化阶段的入口是 genesim 的 `scripts/refine_ir_with_flagtree.py`，`--ir-level oplevel` 纯 CPU 可用（`:141-144`），`PIM_COMPILER_ROOT` 指向编译器仓（`:100-116`）。仿真阶段的入口是 `genesim/run.sh --config` 与 `--trace --fixed`（`scripts/trace_generator.py:181/195`）。管线载体的入口是 `scripts/run_full_pipeline.py`（`main()` 在 `:2841`，`--max-requests`/`--run-name`/`--log-dir`/`--num-stages` 见 `:2804-2838`），运行目录按 `<log-dir>/llama2_7b_tp{tp}_pp{pp}_<run-name>` 派生（`run_directory`，`:1970-1985`），产物分列 `artifacts/`、`*_pimir.yaml`、`pim_traces_pimir/`、`results_pimir/`（`step_e_simulate`，`:2138-2162`）。四个入口都是既有 CLI，审计只新增配置副本与包装脚本。

　　等效链路的调用示例如下，管线载体臂的命令见 §4.3 第 3 步。命令里的 `ROOT` 是审计根，`configs/*.yaml` 由 `probes/e1/gen_chain_configs.py` 从 `conf/sim.yaml` 派生（只改 §4.6 列出的键）：

```bash
ROOT=/data/fjg/pengcheng/flagOS/flagos-pim-compiler/test-results/multi-batch-audit-20261125
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
# 1) 编译 + 放置 + 三区 stdout
python scripts/export_pp_placement.py --num-stages 1 --out-dir "$ROOT/e1/real_b1"
# 2) 精化（genesim 自带 .venv；oplevel 不需 GPU）
cd ../genesim
PIM_COMPILER_ROOT=/data/fjg/pengcheng/flagOS/flagos-pim-compiler uv run python \
  scripts/refine_ir_with_flagtree.py \
  --ir models/llama2_7b.ir --out-ir "$ROOT/e1/chain/cost.ir" \
  --sidecar "$ROOT/e1/chain/cost_ext.json" --seq-len 16 --ir-level oplevel \
  --placement "$ROOT/e1/real_b1/llama2_7b_tp8_pp1_placement.json"
# 3) trace + 真仿真（B=1 与 B=4 各一次，独立目录）
./run.sh --trace --fixed --num_requests 4 --input_len 16 --output_len 1 --output "$ROOT/traces/b4.trace"
./run.sh --config "$ROOT/configs/chain_b4.yaml"
```

　　这条链路与 `run_full_pipeline.py` 的 A→A2→B/C/D→E 顺序一致（`step_a_model_ir:184`、`step_a2_refine_pimir_ir:304`、`step_bcd_export:1661`、`step_e_simulate:2138`），区别只在于审计用 B 可调的包装脚本替代了没有 B 参数的 CLI 主入口；这是需求明确允许的「等效链路」。精化档位选 `oplevel` 而不是 `pimir`：pimir 需要 GPU 与 FlagTree 的 PIM pass（`refine_ir_with_flagtree.py:174-180`），而 E1 的 batch 判据不依赖 kernel 级产物；管线载体臂（§4.3 第 3 步）会真实走一遍 pimir 档补上这条链，时间盒允许时等效链路再补一次 `--measure-kernel-tiles` 的 pimir 导出作旁证，补不上就显式标注，不拿 oplevel 冒充 FlagTree 全链。

### 3.3 模块划分与职责边界
　　审计本身由七个职责单元组成，全部以脚本或文档形式存在，互不侵入产品代码。基线单元只负责采集 commit/路径/环境并写 `baseline.json`；预注册单元只负责把判据与预期写死并生成 sha256；探针单元分 E1–E5 五组（E1 内含预检、编译层、等效链路、管线载体四步），各自只写自己目录下的产物；静态单元负责 E6 的 grep 与跨仓接口对查；盘点单元负责 E7 的测试分类；综合单元只读前六者的产物，生成矩阵、问题清单与报告；门禁单元只读报告与证据索引，不参与写作。边界规则有两条：其一是**产品仓零改动**，所有探针脚本、配置副本、临时 sidecar 都落在 gitignored 的审计根目录，回滚就是删根目录；其二是**报告只做索引**，任何结论必须指向证据索引里的产物，散文不构成新证据。

　　容易重叠的职责在这里明确归属：三区字节的解释归探针单元（E1 第 1 步），矩阵里只引用不重算；「旋钮是否死」的判定归 E4，E3 的 T4/T1 定档只引用 E4 的旋钮值，不重复下结论；「三仓同步」的接口对查归 E6，Q7 行的裁决由综合单元做，E6 不直接给 verdict。这样避免同一事实在两个单元里各写一半、口径漂移。

## 四、模块详细设计

　　审计涉及七个职责单元，依赖关系是「基线 → 静态/盘点 → 预注册 → 探针 → 综合 → 成稿 → 门禁」，数据只通过审计根目录下的文件流动。下面按功能点展开：每个功能点先说明要解决的问题与现有不足，再给出产物格式、命令与判定方法，最后把需求编号和真实代码位置落在正文里。

### 4.1 可复核性基线与证据协议
　　没有基线，任何结论都只对审计者本人成立。现有材料已经够用但没有被固定成文件：三仓 commit 可以现查，`paths.json` 可以现读，`PIM_COMPILER_ROOT` 有既有的环境变量优先/相对布局回退逻辑（`genesim/scripts/refine_ir_with_flagtree.py:100-116`），但没有任何一处把「本轮用的到底是哪个 commit、哪份路径、哪个 Python、哪个产物根」一次写死。本功能点新增 `meta/baseline.json`，在 Phase A 第一件事生成，之后所有证据块只许引用这个根下的产物。

　　`baseline.json` 的字段固定为：`created_at`、`compiler_commit`、`genesim_commit`、`installers_commit`、`git_status_porcelain`（三仓各一份，证明开工时无未提交源码改动）、`paths_describe`（`describe()` 的原样字符串）、`pim_compiler_root_source`（`env` 或 `fallback` 及其解析值）、`python_version`、`torch_version`、`triton_version`、`artifact_root`、`trace_seed`（固定 0）、`cold_hot`。生成命令必须能从空 shell 独立执行：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
git rev-parse HEAD; git -C ../genesim rev-parse HEAD; git -C ../flagOS-installers rev-parse HEAD
python -c "from genesim_bridge.paths import describe; print(describe())"
```

　　证据协议有三条硬规则，写进报告第一节并作为门禁检查项：其一，证据块里的 `command` 必须是从 `cd` 与 `source` 开始的完整命令，不依赖审计者的 shell 状态；其二，证据块只许引用 `artifact_root` 下的文件，路径中出现 `.pytest-tmp-`、`test-results/full-pipeline` 或设计阶段探针根 `design-probe-multi-batch-20261125` 等历史目录即判失败（后者登记为禁读对象，其数字只作 §2.6 的预期参考）；其三，每个数值结论至少两个来源（内存 plan 字节、trace 事件、产物字段三选二），单一来源只能记「线索」。这三条分别对应 R1 的「基线字段齐全」「一手材料」「双源交叉」。

### 4.2 结论矩阵与判据冻结
　　矩阵是交付物的骨架，但「多 batch」是笼统词，不先分轴就会得到笼统结论。本设计把轴固定为四根：A 算子内 batching（B 折进 GEMM 的 M 维）、B 请求间并发、C 流水 micro-batch、D 权重复用（权重区不随 B 增长）。矩阵列固定为全链路的七个阶段：S1 图编译与切分、S2 内存分配、S3 KV cache 管理、S4 算子编译、S5 编排器与执行器、S6 genesim 调度仿真、S7 genesim 评估模型。每个格子必须写三选一结论并注明覆盖的轴；只覆盖部分轴一律按「部分支持」处理并写明缺哪根。

　　下表是 Phase B 要冻结的矩阵骨稿，每格给出该格的判定对象；具体数值判据、预期与理由写进 `meta/prereg.md`，冻结后不得修改。

| 子问题 | S1 图编译 | S2 内存分配 | S3 KV 管理 | S4 算子编译 | S5 编排器 | S6 仿真调度 | S7 评估模型 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 全链路 | 图产物是否随 B 变 | 三区公式与容量 | 槽池/块表是否随 B | 算子请求 M 维 | B>1 是否真跑通 | 是否消费放置产物 | 输出是否含 B 指标 |
| Q2 收益/代价 | 图级复用是否表达 | 权重区是否恒定 | KV 容量代价 | 成本是否含 B 项 | 抢占/等待计数 | 资源竞争/同步等待 | 特征面是否含 B |
| Q3 优化 | 单图权重复用 | D 轴是否成立 | 槽池复用 | 是否有 batch kernel | wave/流水 | T4/T1 | 是否有 B 维搜索 |
| Q4 KV/内存/排布/算子 | 切分标注 | planner 并发参数 | 布局是否支持 B | M=1 是否硬编码 | per-request 窗口 | 容量校验随 B | B 覆盖度 |
| Q5 不同 B 评估 | B 是否有入口 | 计划是否随 B | 槽池是否随 B | 成本是否随 B | B 是否可控 | B 扫描输出 | 瓶颈/最优配置 |
| Q6 评估准确性 | 是否有 B 项 | 是否有 B 项 | KV 项是否正确 | 2MNK 手算 | 墙钟 vs 仿真 | 物理界 | predictor 误差 |
| Q7 三仓同步 | `[1,T]` 硬编码 | 参数是否接线 | 默认单请求槽 | `M=1`/`traceTokens=1` | 旋钮跨仓 | sidecar 无 B | installers 无 batch |

　　判据冻结用「双文件 + 哈希」实现：`meta/prereg.md` 写全部数值判据（含 E1/E3/E5 的默认阈值、偏差解释公式、正控设计、每格预期与理由），`meta/prereg.sha256` 存其哈希；终稿把该哈希原样抄进报告并附全文副本，门禁脚本重算不一致即判「判据被事后修改」。针对设计阶段已做过探针的事实，预注册必须遵守**反污染规则**：判据一律用公式与阈值表述，设计阶段实测数字（如 kv_ratio、T4/T1 的具体值）只作「预期参考」录入预测-实测对照表，不得原样复制为「预测」；Phase C 在全新根目录的重跑结果才是实测，与预期参考不符时照实记录、禁止事后拟合。

　　矩阵还固定一条反向证据规则：若某功能为真则必然存在的工件——例如每请求各自的 KV handle/块表索引、per-request 状态字段、B 折进 M 的算子编译请求——在产物中找不到，即作为反向证据记入对应格。这条规则让「没找到支持证据」不再等于「无法判断」，而是可以判「假支持」的正面材料；§2.5 的 sidecar 无并发字段就是它的第一个实例。每格的数值判据至少包含四项：判定对象、阈值或公式、所需产物、预期与理由。以 E1 的 KV 判据为例，预注册不写「b=4 的 KV 一定 ≥4×」，而写「`kv_bytes(B) = block_table_slots(B)×block_table_bytes + pool_slots(B)×slot_bytes`，其中 `pool_slots = B×blocks_per_request + 1`；实测值与公式逐字节相等即通过，原始比值只作展示」。这样既保留需求给的 ≥4× 默认阈值作参考，又不会把 null 块与块表份数造成的 3.40× 误判为断链。

### 4.3 B 扫描差分：从预检到管线载体的四步阶梯
　　E1 要裁决「权重复用」（权重区不随 B）与「KV 管理」（KV 区随 B），但 B 在两层有不同含义，且现有 CLI `scripts/run_full_pipeline.py` 没有编译侧 batch 参数（argparse 全 12 项，`:2804-2838`），唯一请求数旋钮 `--max-requests` 只写仿真配置的 `trace.num_requests`（`:2822-2824`、`:1892-1893`），`--skip-simulation` 在写配置之前就返回（`:2909-2927`）。本功能点把 E1 组织成成本递增的四步：第 0 步预检轨最便宜地复现断链；第 1 步在编译层做单变量扫描，KV/权重两判据在此落数；第 2 步用等效链路做 B=1/B>1 真仿真与三臂放置隔离；第 3 步让需求点名的管线载体本身真跑 B>1。对应 R3 的 E1 与 G1/G3/G4。

　　第 0 步是起飞前预检轨，全流程最便宜的断链复现，把「`--max-requests` 在 skip 路径下完全不生效、B 不进任何编译产物」变成可重放证据块：用 skip 快速档分别以 `--max-requests 1/4` 跑两次，grep 踪迹表并做归一化 diff。skip 档跑到 sidecar 覆盖校验即返回、不产 trace 与仿真配置（`:2909-2927` 实测行为），所以踪迹表只对编译产物做，B 在 trace/配置侧的可见性由第 2/3 步产物确认：

```bash
ROOT=/data/fjg/pengcheng/flagOS/flagos-pim-compiler/test-results/multi-batch-audit-20261125
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python scripts/run_full_pipeline.py --max-requests 1 --skip-simulation \
  --run-name mb01pre1 --log-dir "$ROOT/e1/pipeline"
python scripts/run_full_pipeline.py --max-requests 4 --skip-simulation \
  --run-name mb01pre4 --log-dir "$ROOT/e1/pipeline"
for R in "$ROOT/e1/pipeline/llama2_7b_tp2_pp4_mb01pre1" "$ROOT/e1/pipeline/llama2_7b_tp2_pp4_mb01pre4"; do
  for f in artifacts/llama2_7b_tp2_pp4_placement.json artifacts/llama2_7b_pimir.ir \
           artifacts/llama2_7b_tp2_pp4_placed.ir artifacts/llama2_7b_pimir_extensions.json; do
    grep -ciE "num_request|batch|max_inflight|parallel_slots" "$R/$f"; done; done   # 预期全 0
# 归一化 diff 两档 artifacts/ 四件套：预期逐字节一致（--max-requests 在 skip 路径完全不生效）
```

　　门的规则：四件编译产物 grep 全零且两档 diff 为空，即证实「B 在编译边界被吞、skip 路径下 `--max-requests` 完全不生效」，断点定位在 `run_full_pipeline.py:1892-1893`（只写 `trace.num_requests`）与 `export_pp_placement.py:192-195`（主链不传并发参数）；任一产物出现踪迹或 diff 非空，说明设计阶段断言被推翻，先重做扫描设计再继续，不许硬跑后面的贵实验。

　　第 1 步编译层探针不改仓内任何文件，只包装既有 API 做 `B_compile` 的单变量扫描。原有调用是 `export_pp_placement.py:192-195` 的 `compile_llama2(model, strategy, prefill_seq_len, max_seq, hw, hardware)`，并发参数走默认（恒 1）；目标探针在同一调用上补两个参数并保持其余不变：

```python
# 原有（scripts/export_pp_placement.py:192-195）
compiled = compile_llama2(model, strategy, prefill_seq_len=PREFILL_SEQ_LEN,
                          max_seq=MAX_SEQ, hw=hw, hardware=hardware)
# 目标（probes/e1/real_scale_b_scan.py）
compiled = compile_llama2(model, strategy, prefill_seq_len=PREFILL_SEQ_LEN,
                          max_seq=MAX_SEQ, hw=hw, hardware=hardware,
                          num_request_slots=B, act_pool_slots=B)
```

　　编译层产物固定为四项：`mem_plan.json`（每 DPU 的 `weight/kv/act/total/pool_slots/block_table_slots/blocks_per_request/slot_bytes/block_table_bytes`）、`placed.ir`、`placement.json`、以及两者的 sha256。判定时先跑 `B∈{1,4}` 两档（时间允许加 B=2），再按 §4.2 的公式逐字节对账；权重区 `|Δ|≤1%` 判 D 轴成立，KV 区与公式相等判 KV 管理随 B 有效，三区之和与 `total` 相等判守恒。另做容量核对：把 B 推到 `kv_pool_slots` 超预算的档位，`plan_dpu` 必须抛错（`memory/mem_planner.py:470-484`），若静默接受则记「无效 plan 被当有效」的假支持形态；同时记录窗口池是否被 `compile.py:536-541` 无告警收窄。

　　第 2 步仿真层（等效链路）只动 trace 与配置：`run.sh --trace --fixed --num_requests {1,4} --input_len 16 --output_len 1` 生成两份固定形状 trace，配置里只改 `trace.path/num_requests` 与 `scheduler.max_inflight_requests`，其余（`model.ir_path`、`compiler_placement_file`、`pipeline_record_timeline`）保持一致，命令见 §3.2。判定依据是 `summary.json` 的 `completed_requests/total_time_s`、`request_metrics.json` 的 admission/finish、以及 `timeline.json` 的 compute 事件；E3 的三臂放置隔离（§4.5）复用同一批 IR 与 sidecar，不另起链路。

　　第 3 步管线载体真仿真臂（各 90 分钟时间盒）让需求点名的 `run_full_pipeline` 本身被 B>1 真跑，强化 G1 与快速端到端验收格：

```bash
python scripts/run_full_pipeline.py --max-requests 1 --run-name mb01b1 --log-dir "$ROOT/e1/pipeline"
python scripts/run_full_pipeline.py --max-requests 4 --run-name mb01b4 --log-dir "$ROOT/e1/pipeline"
python scripts/run_full_pipeline.py --num-stages 2 --skip-simulation --run-name mb01ctl \
  --log-dir "$ROOT/e1/pipeline"   # 正控：切分必变项，sidecar diff 必须非空
```

　　diff 对象取 run_dir 下的落盘产物：`artifacts/` 四件套、`*_pimir.yaml`、`pim_traces_pimir/*.trace`、`results_pimir/summary.json`。预注册预期：四个编译产物归一化后逐字节一致（B 不进编译，与第 0 步预检和 §2.5 实测同向）；yaml 的 `num_requests`、trace 条数、summary 的 `completed_requests/total_time_s` 有差异。时间盒规则：argparse 帮助标注全量约十几分钟，90 分钟是上限；超盒时 B=1/B>1 各一次真仿真的硬性要求已由第 2 步满足，本臂显式标注「降级」并保留已产出产物，不算审计失败。本臂走 pimir 精化档（含 FlagTree），恰好补上等效链路 olevel 档不覆盖的算子编译链；其 `total_time_s` 只作交叉参考，E3 的定量结论以第 2 步三次重复中位为准。四步共用的纪律：diff 前归一化（`python -m json.tool --sort-keys` 或 `jq -S`，剥绝对路径/时间戳/run id，归一化脚本与原始文件一起落盘）；任何「不变」结论前先正控（`--num-stages` 1→4 或 4→2、或 `--seq-len` 16→32，同一 diff 工具必须报出非空差异，报不出即测量坏，先修测量再裁决；设计阶段已用 `--num-stages 4` 真实导出验证该正控有效，35.5s、224/224 算子不同、sha256 不同）。

### 4.4 B>1 数值对拍
　　E2 要回答的是「B>1 时数值是否正确」，不是性能。需求原写的 `tests/assert_node_matches_ref.py` 实测是 0 字节空文件（§2.1），所以本功能点把 oracle 落到真正承担对拍职能的执行器测试：`tests/test_multi_request_decode.py` 用 2/4/8 个请求跑同一 wave，逐 token 与单独运行对齐（`test_two_requests_match_individual_runs:119`、`test_batch8_full_pool_no_conflict:304`）；`tests/test_parallel_requests.py` 用 4 请求同 wave、两种 KV 槽大小验证同一断言，并额外检查未用窗口不被写（`:144-196`）；可选的 7B 慢用例 `tests/test_concurrency_llama2_7b.py::test_two_requests_decode_in_parallel` 同时检查 token 一致与同 DPU 命令区间重叠。执行命令与预期结果写入证据块：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -m pytest tests/test_multi_request_decode.py tests/test_parallel_requests.py -q
# 预期：全过；dtype=float16；token 逐字相等（容差 0）；失败位置按 request_id 记录
```

　　B>1 的「张量 batch」没有实现，因此不存在可跑的张量 batch 数值 oracle；这属于缺件推断：若 A 轴为真，必然存在 B 折进 M 的算子编译请求与相应测试，当前两者都找不到。该缺口记入 Q1/Q7 对应格，不伪造一个 oracle。E2 的证据只归属「数值正确」，不外溢为并发或性能结论；报告里必须把这句话写在 E2 证据块首行。

### 4.5 并发定档与三臂放置隔离
　　E3 要区分「请求被准入但资源串行」与「请求真的并发/流水」。现有 `timeline.json` 默认不产出（`scheduler.pipeline_record_timeline` 默认 False，`gene_sim_scheduler.py:6598-6601`），必须显式开启；事件字段含 `request_index/request_id/forward_step/start_s/finish_s`（`:8560-8583`）。本功能点定义四个指标，按重要性排序：`T4/T1` 是定档依据；`request_window_overlap`（同一 forward_step 内 ≥2 请求的活跃窗口重叠占比）是描述量；`per_request_finish_spread` 是补充；`resource_concurrency_factor = Σ compute busy / union compute busy` 只用于解释资源并行度，不能单独证明请求并发。

　　定档规则按需求预注册：`T4/T1 ≥ 3.5` 判实质串行，`≤ 1.5` 判实质并发/流水，中间值报重叠系数与 per-request 摘录。设计阶段的实测已经暴露一个必须写进预注册的陷阱：同一 genesim 在**无编译器放置产物**的启发式配置下 T4/T1=3.996、overlap=1.0（窗口重叠但资源饱和），在**编译器放置产物 + oplevel 成本**下 T4/T1=1.0335、overlap=1.0；只看 overlap 会把两者都读成「并发」。为把「放置」与「成本口径」两个因素分开，E3 至少跑三臂：oplevel 精化 IR + sidecar、oplevel 精化 IR 无 sidecar、pimir 精化 IR 无 sidecar（历史默认链路）；设计阶段实测同一份精化 IR 只去掉 sidecar 就从 1.0335 翻回 3.9947，说明翻转来自放置而非成本口径。Q3/Q5 的结论以第一臂为主，另两臂只用于解释差异来源。因此 E3 的证据块必须同时给出放置来源（`compiler_placement_file` 路径或「无」）、IR 是否精化、T4/T1、overlap、per-request finish，并在结论里说明「并发与否由 T4/T1 定档，overlap 只解释形态」。

　　物理界 sanity 与 E3 同批做：b=4 相对 b=1 的加速比不得超过 `min(请求数, DPU 数)`；仿真时长必须落在 `[ΣFLOPs/峰值吞吐, 串行上界]` 区间。设计阶段实测串行臂/并发臂 = 7.8705/2.0336 = 3.870×，≤ min(4,8)，在界内；串行臂恰为 T1 的 4.0×，说明事件模型没有凭空加速。

### 4.6 编排旋钮有效性
　　E4 要把「旋钮有没有接线」查到底，但旋钮分属两仓，必须分两层测。genesim 层选四个：`scheduler.max_inflight_requests`（并发准入）、`scheduler.execution_microbatch_size`（张量 microbatch）、`scheduler.prefill_decode_overlap`（legacy 混批）、`scheduler.pipeline_record_timeline`（时间线开关，兼作正控）。编译器层选四个：`PIM_ACT_POOL_SLOTS`（`runtime/compile.py:503-504`）、`PIM_KV_POOL_SLOTS`（`backend/vllm_worker.py:188-189`）、`PIM_KV_WATERMARK` 与 `PIM_KV_RETAIN`（`backend/vllm_worker.py:197-205`）。每个「输出不变」结论前必须先用同一链路改一个必变项（`max_inflight` 从 1 到 4 在放置链上必须改变 T4；`pipeline_record_timeline` 开关必须改变产物文件集合），正控不过则测量坏。

　　审计臂的配置只改 `max_inflight_requests` 与 `pipeline_record_timeline` 两处，其余键原样继承 `conf/sim.yaml`；这个「原有/目标」差异也是证据块必须展示的内容：

```yaml
# 原有（genesim/conf/sim.yaml:22-36）
scheduler:
  max_inflight_requests: 128
  execution_microbatch_size: 1
  # pipeline_record_timeline 不在文件里，代码默认 False
# 目标（审计臂 chain_b4.yaml）
scheduler:
  max_inflight_requests: 4
  execution_microbatch_size: 1
  pipeline_record_timeline: true
```

　　编译器层的四个旋钮不启动 vLLM 引擎：`PIM_ACT_POOL_SLOTS`/`PIM_KV_POOL_SLOTS` 用导出链的环境变量扰动看三区与 sidecar 是否变化；`PIM_KV_WATERMARK`/`PIM_KV_RETAIN`/`PIM_WIDTH_*` 用 grep 定位读取点，再用现有 worker 单测（`tests/test_preemption.py`、`tests/test_sched_policy.py`）确认错误路径，但单测通过只作「读取点存在」的辅证，不充当端到端证据。极值与非法值注入按需求做：`execution_microbatch_size=2` 预期在配置校验处报错（`config_loader.py:737-746`）；`PIM_KV_WATERMARK=-1` 预期在 worker 初始化处报错（`vllm_worker.py:199-200`）；`PIM_WIDTH_POLICY=bogus` 预期在 worker 处报错（`:240-243`）。旋钮回显单独查：genesim 的 `max_inflight_requests` 在内存 results 里有 `configured/effective/max_observed` 三项（`gene_sim_scheduler.py:9911-9918`），但 `summary.json` 不落盘（`main.py:333-353`），回显只能从 config 与 request_metrics 反推；编译器旋钮在 sidecar 里没有任何回显（§2.5 的字节相同证明）。设计阶段实测：`prefill_decode_overlap=true` 与基线逐位相同，`execution_microbatch_size=2` 被拒绝，`PIM_ACT_POOL_SLOTS=1→4` 使激活区 4× 而权重不变；这些观察写进预注册的预期表，Phase C 重跑确认。

### 4.7 代价模型手算与同工异形

　　E5 有两把刀。第一把是手算对拍：对 `pim.matmul` 的 `tensor<4x64>x<64x64>`，`analyze_ir` 必须等于 `2·4·64·64 = 32,768`；对 `pim.paged_attn` 的 `tokens=1, head_dim=128, 块表首维 4 × slotTokens 16 = hist 64`，必须等于 `4·1·64·128 + 5·1·64 = 33,088`。两个公式分别对应 `genesim_bridge/ir_cost.py:345-354` 与 `:356-366`。第二把是同工异形：B=1×seq128 与 B=4×seq32 总 token 相同、权重相同，分别过 `ir_cost` 必须给出**完全相同**的 flops（设计阶段实测两组均为 67,108,864，仅作预期参考）；完全相同即 batch 维未被建模，比「有没有 B 项」更本质。若结果只是纯 B 乘子、没有干扰/等待/带宽竞争项，判「线性外推式假支持」。

　　探针实现有一个已踩过的坑必须写进设计：`analyze_ir` 按行累加，四个 `pim.matmul` 若写在同一行只会被计一次（设计阶段第一次跑就得到 1/4 的 16,777,216）。因此同工异形的 IR 必须一算子一行，探针脚本落盘前自检「行数 = 算子数」。手算与同工异形的命令与预期如下，收尾抽查 E5 时直接重放：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python test-results/multi-batch-audit-20261125/probes/e5_ir_cost_probe.py
# 预期：matmul 32768 相等；paged_attn 33088 相等；同工异形两组各 67108864 相等
```

　　predictor 与 simulator 的交叉核对在本工作区**不可执行**：`predictor.checkpoint_path` 指向 `checkpoints/predictor/best_model.pt`，该文件与 `checkpoints/` 目录都不存在；把 `simulation_backend` 切成 `predictor` 直接 `FileNotFoundError`（`src/predictor/runtime.py:154/356`）。按需求「实验跑挂本身就是裁决证据」处理：记录失败命令与错误栈，E5 的 predictor 侧降级为**特征面静态核查**（`REQUEST_FEATURE_NAMES` 含 `log_effective_max_inflight_requests` 与 `log_execution_microbatch_size`，但后者恒 1，且无张量 batch 维；`dataset.py:83-98`），并在报告里显式标注「降级」，不许无声缩水。Q6 的「评估是否准确」因此只能对 pipeline simulator 下结论，predictor 的行为准确性记为不可验证。

　　Q5 的「给出瓶颈/最优配置」单独核查：仿真器能对给定 B 输出瓶颈指标（stage underfill、blocking/resource-wait bubble、communication ratio，`gene_sim_scheduler.py:9850-9889`），但没有以 B 为维度的搜索入口；`src/autotune/` 的 placement_space/runner 只搜放置移动，grep `batch/inflight/num_request` 无命中。因此 Q5 的结论按两段写：能评估给定 B（有输出）与能给最优 B（无入口）分开裁决，不能把「能跑不同 B」写成「能自动选最优 B」。

### 4.8 静态硬编码扫描与跨仓接口对查

　　E6 的目标不是列 grep 命中，而是回答「每个跨仓接口两侧是否对 B 有同一套假设」。扫描模式固定为 `batch_size=1`、`bs=1`、`B=1`、`batch=1`、`[1, T]`、`unsqueeze(0)`、`M=1`、`Tq=1`、`num_requests`、`max_inflight`、`microbatch`，范围是编译器 `contracts/graph/comm/memory/runtime/backend/genesim_bridge/scripts`、genesim `src/scripts/conf`、installers（排除 vendored FlagTree/FlagGems）。设计阶段的扫描结果（预期参考）：编译器侧唯一命中是 `op_classify.py:316` 的注释「单 head（batch=1）」；`contracts/` 全目录对 `batch/num_request/concurren` 零命中；installers 无任何 batch/multi-batch 代码。命中本身不是结论，必须回到接口表逐项判「是否存在 / 是否单值假设」。

　　接口对查表固定五行，每行两侧各查一遍：

| 接口 | 编译器侧 | genesim 侧 | 本次要记录的事实 |
| --- | --- | --- | --- |
| `contracts/PIMTensorSpec` | `TensorShardDetail.local_shape`、`RedistributeEdge.shape`，无 batch 字段（`pim_tensor_spec.py:29-44/68-83/122-139`） | 只经 sidecar 间接消费 | shape 首维是否被当成 batch |
| placement sidecar | 版本 3 顶层键（`placement_export.py:944-1012`） | `_load_compiler_placement` 消费 | 有无并发字段；B=1/B=4 是否字节相同 |
| genesim ModelIR | `refine_ir_with_flagtree` 回填系数 | `model_ir.py` 按 `Tq/Tp` 符号消费 | 有无 batch 维；`local_input_shapes` 首维语义 |
| `PIM_COMPILER_ROOT`/`paths.json` | `paths.json` 为唯一真源 | `refine_ir_with_flagtree.py:100-116` | 两侧解析是否同一仓 |
| sim config `scheduler.*` | 不读 | `config_loader.DEFAULTS` 与 `sim.yaml` 合并 | 哪些键是主路径死键 |

　　设计阶段已经拿到两条硬事实（预期参考）：sidecar 与 placed IR 在 B=1/B=4 下 sha256 完全相同（§2.5）；`prefill_decode_overlap/adaptive_chunking` 只在 legacy `schedule_batch` 消费（`gene_sim_scheduler.py:135-138` 读取、`:3763-3796` 使用），`comm_overlap/chunk_size_target_ms` 读取后无任何消费者，主路径 `_execute_pipeline` 四个键都不读。E6 的产物是 `experiments/E6/interface_table.md` 与 `static_hits.json`，前者每行写「batch 维是否存在 / 是否被单值假设 / 两侧是否一致」，后者只存 grep 原始命中供复核。

### 4.9 测试覆盖盘点

　　E7 要防止「绿了」被读超额。用 `pytest --collect-only -k "batch or multi_request or preemption"` 收集到 32 例（设计阶段实测 32/2400，5.7s），逐例分三类并附一行「它实际断言了什么」。分类规则：断言跨「编译→算子编译→genesim」产物的是 B>1 全链路；只断言执行器/worker/策略模块内部的是单模块函数级；只是词面含 batch/batched 的是无关。设计阶段盘点结果（预期参考）：`test_multi_request_decode.py` 14 例与 `test_preemption.py` 6 例是执行器/worker 层（单模块）；`test_comm_plan.py` 3 例的 batched 指 DMA 传输批处理、`test_opt_passes.py` 4 例的 batched 指 tile 级矩阵乘、`test_sched_sim.py` 3 例是独立策略模拟器、`test_vllm_sampling.py`/`test_vllm_capabilities.py` 各 1 例只碰 batch 字面（无关）；`tests/test_parallel_requests.py`（不在 `-k` 命中内）与 `test_concurrency_llama2_7b.py` 的执行器并发用例单独补入。**tests/ 中不存在 B>1 编译→算子编译→genesim 全链路测试**；这个空缺本身写进 Q1/Q7 的证据块，作为「测试通过不等于端到端支持」的直接材料。

### 4.10 严重问题清单与修复点推荐

　　矩阵的结论要汇聚成可行动的问题清单。报告固定每条问题六字段：编号与严重级（P0 阻断老板结论 / P1 部分断链 / P2 卫生类）、一句话结论、断点 `file:line`、最小复现命令、影响、修复点推荐（只推荐不实施）。P0 的判据是「能让老板据以否定多 batch 结论」的事实，例如 A 轴结构性缺失、sidecar 把 B 吞掉导致仿真与编译内存计划错配；P1 是「功能在某一段断链但其他段可用」，例如编译器并发参数没暴露到 CLI、旋钮只在 worker 不在 genesim；P2 是文档/可观测性/测试分类问题，例如 `assert_node_matches_ref.py` 实为空文件、`summary.json` 不落盘 `max_observed_inflight_requests`。

　　设计阶段基于基线可预判的高价值问题有六条（Phase C 必须逐条用本轮产物确认或推翻，不许直接抄）：P0-1 跨仓 sidecar/IR 不含 B，编译内存计划与仿真 B 静默错配（§2.5 已实测）；P0-2 张量 batch 维结构性恒 1（`compile.py:429-438`、`placement_export.py:218/262`、`gene_sim_scheduler.py:6788-6800`）；P0-3 文档宣称的逐节点对拍器为 0 字节；P1-1 `--max-requests` 只写 trace 且 skip-simulation 下完全不生效；P1-2 编译器并发参数只到函数/环境变量，`export_pp_placement` CLI 不暴露；P1-3 水位/retain/宽度旋钮只在 vLLM worker，genesim 无抢占机制。每条都要附「最小复现步骤」与「预测-实测对照」，预测来自 `prereg.md`，实测来自 Phase C。

### 4.11 最小原型探针与三路线推荐

　　R5 要求只在发现差距时做最小探针定位修复点，不实施完整修复。三条候选路线是 contracts、sidecar、sim config，各配一个最便宜的单变量扰动：contracts 路线用静态探针构造一个带 batch 维的 `TensorShardDetail.local_shape`，只跑类型/消费者 grep，记录会断的调用点；sidecar 路线复制一份 placement JSON 注入 `"concurrency": {"num_request_slots":4,...}`，只重跑 genesim 仿真不重编译，看输出是否变化、是否被拒；sim config 路线直接改 `scheduler.max_inflight_requests`，已验证在放置链上有效（7.87→2.03s，预期参考）。探针不改源码：sidecar 副本与 config 副本都在审计根目录，`PIM_*` 用进程级环境变量，回滚即删除副本/取消变量。

　　设计阶段的观察已经足以给出推荐（预期参考，仍须由 Phase C 探针观察确认）：sim config 路线能改变仿真 B 但不能让仿真知道编译内存计划是按几个请求槽规划的；contracts 路线要把 B 穿到 `local_shape` 与所有消费者，改动面最大且超出本轮范围；sidecar 路线只需在版本 3 的顶层加一个 `concurrency` 块（`num_request_slots/act_pool_slots/kv_pool_slots/block_table_slots/max_seq/slot_tokens`）并在 genesim 加载处做严格核对，就能把 §2.5 的静默错配变成启动即报错。因此推荐 sidecar 路线，探针只做到「注入字段→观察被忽略/被拒」为止，不写产品代码。每条探针在 `probes/spikes.md` 记录改动文件（均为副本）、目的、观察与回滚命令。

### 4.12 审计报告成稿与反向验收

　　报告固定十节：一 可复核性基线；二 结论矩阵（7×7）；三 每格证据块；四 严重问题清单；五 修复点推荐；六 预测-实测对照表；七 证据清单表（结论→产物→生成命令）；八 本审计自身可能错在哪；九 待确认事项；十 附录（CLAUDE.md 条款草案）。每格证据块用同一模板：`轴 / 判据编号 / 命令 / 输出摘录（5–10 行）/ file:line / diff 或产物路径 + sha256 / 双源核对 / 结论`。报告正文只做索引，不复述产物全文；任抽一格，复制其命令必须能独立复现该格证据。

　　反向验收由 `probes/check_report.py` 机器执行，检查项固定：报告存在且十节齐全；矩阵 7×7=49 格，每格 verdict 属于三值；每个「支持/部分支持」格有证据块且命令、产物、file:line 三要素齐全；每个「全绿」格有 diff 产物（全绿无 diff 即失败）；每个「不变」结论有正控引用；所有产物路径存在于 `artifact_root`、sha256 匹配、且不含 `.pytest-tmp-`；`prereg.md` 哈希与报告内抄录一致；报告不含「测试通过即支持」类表述（关键词检查）。原有的验收是人工读报告，无法防「全绿无 diff」；目标验收把上述规则变成非零退出码与 `gate_report.json`，Phase D 必须跑到 `ok: true` 才交稿。

### 4.13 仓规条款草案

　　R6 的边缘 rider 只在报告附录起草条款，不改 CLAUDE.md。草案措辞为：「**禁止擅自新增功能**：任何超出当前需求文档明确范围的功能、参数、配置项、兼容分支与对外接口都不得加入；发现必须补的缺口，先写进需求/审计文档并请示，不得以『顺手』『以后会用』为由先行实现。适用范围覆盖代码、脚本、配置与文档；唯一例外是需求文档明确列出的最小原型探针，且必须可回滚、逐条记录改动文件与回滚方式。」动机写「本轮审计已出现『机制在但没接线』的假支持形态，新增功能会进一步扩大未验证面」。验收方式是 `git diff CLAUDE.md` 为空、草案文本存在于报告附录。

## 五、改动汇总

　　本设计涉及三个仓的**零源码改动**：flagos-pim-compiler、genesim、flagOS-installers 的产品代码一行不动，唯一 tracked 的新增文件是审计报告本身（以及本设计稿与需求稿）；所有探针、配置副本与实验产物都落在 gitignored 的 `test-results/multi-batch-audit-20261125/` 下。这样既满足「两仓只读审计 + installers 只读扫描」的硬边界，也让回滚退化为删除一个目录。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
| --- | --- | --- | --- | --- |
| `docs/review-multi-batch-20261124-round01.md` | 新增 | 审计报告：基线、7×7 矩阵、证据块、问题清单、修复推荐、预测-实测、证据清单、自省、待确认、附录 | 全仓只读结论，下游评审与修复的依据 | P0 |
| `docs/design-multi-batch-audit-20261125.md` | 补全 | S2 合成稿截断于 §4.6，S3 前从 base 候选稿移植补全 §4.7–§七（见文首编辑记录） | 设计基准自洽，不参与运行时 | P0 |
| `docs/implement-multi-batch-audit-20261125.md` | 新增 | 实施进展文档：基线、任务清单、验证结果、偏差与待确认 | 过程记录 | P0 |
| `test-results/multi-batch-audit-20261125/**` | 新增（gitignored） | 基线 JSON、预注册与哈希、E1–E7 产物、探针脚本、日志、门禁报告 | 审计证据的唯一真源 | P0 |
| `test-results/multi-batch-audit-20261125/probes/spikes.md` | 新增（gitignored） | 三条路线探针的逐文件改动、观察与回滚命令 | 修复点推荐依据 | P1 |

　　明确不改的文件：`contracts/**`、`runtime/**`、`memory/**`、`genesim_bridge/**`、`backend/**`、`scripts/export_pp_placement.py`、`scripts/run_full_pipeline.py`、genesim 的 `src/**`、`conf/sim.yaml`、`run.sh`、`CLAUDE.md`、`tests/**`。行为改动为零，因此不存在「改动前后产出完全一致」的回归对象；验证重点是**环境未破坏**与**证据可复跑**。

### 5.2 新增/修改的数据结构

　　新增四个纯审计侧数据结构，均不进入产品运行时。`meta/baseline.json` 的字段见 §4.1，默认值无运行时语义。`evidence/index.json` 是报告与产物的唯一索引，字段为：`cells`（数组，每项含 `cell_id`（如 `Q3/S5`）、`question`、`stage`、`verdict`（三值之一）、`axes`（A/B/C/D 子集）、`criteria_id`、`commands`（可复制粘贴的完整命令）、`artifacts`（相对 `artifact_root` 的路径）、`diffs`、`sources`（双源名称）、`sha256`（路径到哈希）、`notes`）；`experiments`（E1–E7 的产物目录与摘要）；`generated_at`。`meta/prereg.md` 是冻结的判据全文，`meta/prereg.sha256` 是其哈希；报告里的 `判据哈希` 字段必须与它一致。`gate_report.json` 由 `probes/check_report.py` 生成，字段为 `ok`、`checks`（每项 name/ok/detail）、`failures`。这些结构的默认值语义是「不存在即未完成」，不改变任何既有行为。

### 5.3 接口变更

　　产品接口零变更。审计新增的是一组**外部调用契约**，全部走既有 CLI，不 import 产品内部函数（除只读探针包装 `compile_llama2` 外）：

| 调用 | 输入 | 输出 | 用途 |
| --- | --- | --- | --- |
| `scripts/export_pp_placement.py --num-stages N --out-dir D` | 模型目录、路径键 | `*_placed.ir`、`*_placement.json`、三区 stdout | E1 编译层、正控 |
| `probes/e1_real_scale_b_scan.py B` | B、固定编译参数 | `mem_plan.json`、sidecar/IR 哈希 | E1 单变量 B 扫描 |
| `genesim/scripts/refine_ir_with_flagtree.py --ir … --ir-level oplevel --placement …` | 骨架 IR、放置 sidecar、seq-len | 精化 IR、成本 sidecar | E1 等效链路、E5 |
| `genesim/run.sh --trace --fixed --num_requests N …` | N、input/output 长度 | `.trace` | E1/E3 输入 |
| `genesim/run.sh --config C` | 审计配置副本 | `summary.json`、`request_metrics.json`、`timeline.json` | E1/E3/E4/E5 |
| `python -m pytest tests/ -q -k "batch or multi_request or preemption"` | 无 | 通过计数与耗时 | 回归门禁 |
| `./run.sh --test pipeline_execution` 等 | 无 | 通过计数与耗时 | genesim 自检 |

## 六、实施计划

### 6.1 阶段划分与依赖

　　Phase A 静态盘点（约 0.5 小时）：T1 基线与根目录、T2 E6 静态扫描与接口表、T3 E7 测试盘点。Phase B 预注册（约 0.5 小时）：T4 写 `prereg.md` 并冻结哈希，含每格判据、E1/E3/E5 阈值、正控设计、预期与理由。Phase C 执行（约 2–3 小时，另加管线载体臂时间盒）：T5 E1 预检轨与编译层扫描（预检 2 次 skip 档、扫描 2×1 分钟）、T6 E1/E3 等效链路真仿真（导出 1 分钟 + 精化 40 秒 + 仿真 3×10 秒）、T6b E1 管线载体真仿真臂（各 90 分钟时间盒，`run_full_pipeline` 全量，见 §4.3 第 3 步）、T7 E2 对拍（4 分钟）、T8 E3 时间线分析（秒级）、T9 E4 旋钮矩阵（约 2 分钟）、T10 E5 手算与同工异形（秒级）、T11 R5 三路线探针（约 10 分钟）。Phase D 成稿（约 1 小时）：T12 矩阵与问题综合、T13 报告成稿、T14 门禁与反向验收、T15 CLAUDE.md 条款草案（可在 Phase B 后任意时点并行）。llama2_7b 慢用例（约 2.5 小时）不在任何阶段内；若时间盒内管线臂未完成，降级为等效链路真仿真并显式标注（B=1/B>1 各一次真仿真的硬性要求由 T6 满足），不许无声缩水。

### 6.2 任务拆分与并行化分析

　　任务单元从 §5.1 拆到文件/函数粒度，依赖与共享状态如下。「共享可变状态」一列是并行的唯一硬约束：写同一文件/同一产物目录的任务必须串行。

| 任务 | 产物（写） | 依赖 | 共享可变状态 | 回归级别 |
| --- | --- | --- | --- | --- |
| T1 基线与根目录 | `meta/baseline.json` | 无 | `meta/` 单写者 | L0 |
| T2 E6 静态扫描 | `experiments/E6/` | T1 | 无 | L0 |
| T3 E7 测试盘点 | `experiments/E7/` | T1 | 无 | L0 |
| T4 预注册冻结 | `meta/prereg.md/.sha256` | T2,T3 | `meta/` 单写者，冻结后只读 | L0 |
| T5 E1 预检轨+编译层扫描 | `experiments/E1/preflight/`、`experiments/E1/scan_b{1,4}/` | T4 | `scan_b*` 目录各写各的；GPU/CPU 无共享 | L2 |
| T6 E1/E3 等效链路 | `experiments/E1/chain/`、`traces/`、`configs/` | T5 | `chain/` 与 `pim_traces/` 单写者（先跑 B1 预热缓存，再跑 B4） | L2 |
| T6b E1 管线载体臂 | `experiments/E1/pipeline/` | T4 | `run_full_pipeline` 独立 `--log-dir`/`--run-name`，不与 T5/T6 共享产物 | L2 |
| T7 E2 对拍 | `experiments/E2/` | T4 | pytest 临时目录隔离 | L1 |
| T8 E3 时间线分析 | `experiments/E3/` | T6 | 只读 T6 产物 | L0 |
| T9 E4 旋钮矩阵 | `experiments/E4/` | T6（正控链） | 每臂独立 results/config，`pim_traces` 只读 | L2 |
| T10 E5 手算/同工异形 | `experiments/E5/` | T4 | 无 | L0 |
| T11 R5 三路线探针 | `probes/spikes.md` | T9 | `probes/` 单写者 | L2 |
| T12 矩阵与问题综合 | `evidence/index.json`（初稿） | T5–T11 | `evidence/` 单写者 | L0 |
| T13 报告成稿 | `docs/review-multi-batch-20261124-round01.md` | T12 | 报告单写者，最后写 | L0 |
| T14 门禁 | `gate_report.json` | T13 | 只读报告与索引 | L0 |
| T15 条款草案 | 报告附录 | T4 | 与 T13 同文件，必须串行并入 | L0 |

```text
T1 → {T2, T3} → T4
T4 → {T5, T6b, T7, T10, T15}
T5 → T6 → {T8, T9}
T9 → T11
{T5, T6, T6b, T7, T8, T9, T10, T11} → T12 → T13 → T14
```

　　探针脚本内部再按函数单元拆分，例如 `e1_real_scale_b_scan.py:main`（编译与导出）、`e3_timeline_stats.py:stats`（时间线定档）、`check_report.py:check_*`（门禁各项）；同一脚本内的函数共享进程状态，必须串行，不纳入并行分析。合并顺序按拓扑序：T1→T2/T3→T4→T5→T6→T6b→T7/T8/T9/T10→T11→T12→T13→T14；T15 的草案在 T4 后写、在 T13 合并（同一文件，串行）。可并行的只有 T2 与 T3（不同目录）、T7 与 T5（不同输入）、T10 与 T5/T6（纯 CPU 秒级）；T5/T6/T9 都碰 `pim_traces/` 缓存，虽可各自建目录，但为冷/热口径一致，建议串行执行并在证据块标注冷/热。

### 6.3 每阶段的回归门槛

　　L0（每任务后）文档/静态检查：JSON 可解析、sha256 可复算、路径存在、矩阵格数正确、预注册哈希未变。L1（Phase A/C 每日）快速子集 `python -m pytest tests/ -q -k "batch or multi_request or preemption"` 必须 32 passed（基线 243.71s，与需求记录的 266.77s 同量级；允许机器负载带来的耗时波动，但不得新增失败）；genesim `./run.sh --test pipeline_execution`、`--test scheduler`、`--test config_loader` 全过。L2（Phase C 每臂）真仿真：`summary.json` 的 `completed_requests` 等于 trace 请求数、`total_time_s>0`、`pim_capacity_fits=true`；B=1 与 B>1 各至少一次不带 `--skip-simulation` 的真跑。L3（禁止）llama2_7b 慢用例（约 2.5 小时）不在本轮反复跑；只允许在时间盒充裕时一次性跑 `test_concurrency_llama2_7b.py`，跑不动就降级并标注。需要查方案原文时只按 `docs/spec-index.md` 的行号表定点读 `docs/spec.md`，不整篇读；CEVA 链路本轮不碰。

## 七、验证与测试方案

　　验证分三层：单元层验证审计自己的产物格式与判定脚本（不碰产品）；集成层重放 E1/E5 的收尾抽查并跑两仓回归；验收层按需求的反向验收规则做机器检查。三层的共同判据是「命令可复制、结果可复现、产物可索引」，而不是「测试通过」。本机无 GPU（`baseline.json` 的 `gpu_available=false`）：管线载体臂的精化档位由 `scripts/run_full_pipeline.py:85-96` 的 `_refine_ir_level()` 自动落到 oplevel，与本设计等效链路同档，报告按实际档位记录，不冒充 pimir。

### 7.1 单元测试清单

　　审计侧的单测对象是 `probes/check_report.py` 与各探针脚本的判定函数。用 `python -m pytest` 或直接脚本自检均可，用例与预期如下。

| 用例 | 操作 | 预期 |
| --- | --- | --- |
| 矩阵完整性 | 构造一份缺 `Q4/S6` 格的报告草稿，跑 checker | `ok=false`，`failures` 含 `missing_cell:Q4/S6` |
| 三值校验 | 把某格 verdict 改为「支持」但无证据块 | `ok=false`，含 `support_without_evidence` |
| 全绿无 diff | 所有格 verdict=支持、均无 diff 路径 | `ok=false`，含 `all_green_without_diff` |
| 不变无正控 | 某格写「权重区不变」但无正控引用 | `ok=false`，含 `no_positive_control` |
| 预注册哈希 | 篡改 `prereg.md` 一个字符后跑 checker | `ok=false`，含 `prereg_hash_mismatch` |
| 历史目录 | 证据路径写成 `.pytest-tmp-r17/x.json` | `ok=false`，含 `historical_artifact` |
| E1 公式 | 跑 `e1_compare_b_scan.py` | `ok=true`，`kv_delta_matches_formula=true` |
| E5 手算 | 跑 `e5_ir_cost_probe.py` | 三个 `equal=true` |
| 同工异形行数自检 | 把四个 matmul 写一行再跑 | 脚本报 `op_count_mismatch` 并非零退出 |

### 7.2 集成验证

　　以下命令为收尾抽查的重放模板（命令本身一字不改；预期一栏的数字全部来自设计阶段试跑，按 §4.2 反污染规则只作**预期参考**，Phase C 在审计根目录的重跑结果才是实测）。设计阶段实跑根是 `test-results/design-probe-multi-batch-20261125/`（登记为禁读产物根，其数字不进证据块）；Phase C 把同一批脚本复制到 `test-results/multi-batch-audit-20261125/probes/` 并只把 `ROOT` 换成审计根。E1 收尾抽查命令与预期：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python test-results/multi-batch-audit-20261125/probes/e1_compare_b_scan.py
# 预期参考：weight_equal=true, kv_delta_matches_formula=true,
#          kv_delta=12*slot_bytes + 3*block_table_bytes, sidecar_sha_equal=true,
#          placed_ir_sha_equal=true, ok=true（具体数值以本轮 mem_plan.json 为准）
```

　　E5 收尾抽查命令与预期：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python test-results/multi-batch-audit-20261125/probes/e5_ir_cost_probe.py
# 预期参考：matmul_4x64x64 手算 2·4·64·64=32768 == ir_cost 32768；
#          paged_attn 手算 4·1·64·128+5·1·64=33088 == 33088；
#          same_work_two_shapes B1_seq128 == B4_seq32（flops 完全相同）
```

　　等效链路真仿真与 E3 定档（`chain_*` 配置由 `probes/e1_gen_chain_configs.py` 生成）：

```bash
ROOT=/data/fjg/pengcheng/flagOS/flagos-pim-compiler/test-results/multi-batch-audit-20261125
cd /data/fjg/pengcheng/flagOS/genesim
./run.sh --config "$ROOT/configs/chain_b1.yaml"
./run.sh --config "$ROOT/configs/chain_b4.yaml"
./run.sh --config "$ROOT/configs/chain_b4_serial.yaml"
./run.sh --config "$ROOT/configs/chain_noside_b1.yaml"
./run.sh --config "$ROOT/configs/chain_noside_b4.yaml"
python3 "$ROOT/probes/e3_timeline_stats.py" \
  "$ROOT/experiments/E1/chain/results_chain_b1/timeline.json" \
  "$ROOT/experiments/E1/chain/results_chain_b4/timeline.json" \
  "$ROOT/experiments/E1/chain/results_chain_b4_serial/timeline.json" \
  "$ROOT/experiments/E1/chain/results_chain_noside_b1/timeline.json" \
  "$ROOT/experiments/E1/chain/results_chain_noside_b4/timeline.json"
# 预期参考：放置链 T4/T1 ≈ 1.03（实质并发档），串行臂 ≈ 4.0×T1（实质串行档）；
#          无 sidecar 臂 T4/T1 ≈ 4.0（翻转来自放置而非成本口径）；具体数值以本轮产物为准
```

　　放置来源的对照（证明 E3 必须钉死放置，预期参考）：pimir 精化 IR、无 sidecar 的启发式配置下 T4/T1≈3.996 判串行，且 `max_inflight` 1→4 对总时长几乎无影响；oplevel 精化 IR 只去掉 sidecar 时 T4/T1≈3.9947；这与放置链的 ≈1.03 形成对照，必须在报告 Q3/Q5 格里同时给出。

　　回归与环境未破坏：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -m pytest tests/ -q -k "batch or multi_request or preemption"
# 预期参考：32 passed, 2368 deselected（基线 243.71s / 266.77s）
python -m pytest tests/test_multi_request_decode.py tests/test_parallel_requests.py -q
# 预期参考：24 passed
cd /data/fjg/pengcheng/flagOS/genesim
./run.sh --test pipeline_execution; ./run.sh --test scheduler; ./run.sh --test config_loader
./run.sh --test trace_ir; ./run.sh --test trace_generator
# 预期参考：全部全过

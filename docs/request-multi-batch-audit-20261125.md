# 需求文档：多 batch「真支持」证据级审计
> 文档编号：request-multi-batch-audit-20261125  
> 创建日期：2026-11-25  
> 关联项目：flagos-pim-compiler（审计主体与文档落点）、genesim（被审计仓）

## 一、需求背景与目标

　　三个仓各自都有「多 batch 已支持」的表面证据：编译器侧有执行并行 Phase 1（每请求激活窗口/块表窗口/wave 并发）与混批策略层，genesim 侧有多请求离散事件仿真（FCFS 连续准入、资源互斥交织），调度套件还有水位/抢占/retain 旋钮。但这些机制是否真的互相打通、评估模型是否真建模了 batch 维、旋钮是否真能影响仿真输出，从来没有被逐条以可复跑证据裁决过——老板的要求正是逐条确认多 batch 是否「真的实现」，每条要证据，不支持的作为严重问题记录。本轮是证据级审计：不加功能、不修问题，只裁决加最小探针。

　　核心目标（原始需求原文逐字保留，作为后续设计、编码、评审各阶段的唯一目标基准，不得擅自扩大或缩小范围）：

> 任务：多 batch「真支持」证据级审计。不加功能、不修问题——本轮只裁决 + 最小探针。
>
> 背景：老板要求逐条确认多 batch 是否"真的实现"，每条要证据，不支持的作为严重问题记录。
>
> 产出：flagos-pim-compiler/docs/review-multi-batch-20261124-round01.md
> （若已存在同前缀文档，取下一个空闲 round 号。文档格式：结论矩阵表
> （7 个子问题 × 全链路各阶段）+ 每格的证据块（命令、输出摘录、file:line、
> diff 产物路径）+ 严重问题清单 + 修复点推荐。）
>
> 裁决对象（七个子问题，逐条给结论）：
> 1) 全链路打通：图编译→算子编译→genesim，含内存分配、KV cache 管理、编排器；
> 2) 评估模型是否建模了多 batch 收益（并行/流水/权重复用）与代价（抢占/资源竞争/同步等待）；
> 3) 优化是否真做了（权重复用、流水、多 batch 并行）；
> 4) KV cache / 内存管理 / 排布器 / 算子编译器在多 batch 下是否有效支持；
> 5) genesim 能否对不同 batch 做评估并给出瓶颈/最优配置；
> 6) 多 batch 评估是否准确（代价模型是否真含 batch 项）；
> 7) 三仓功能是否同步，有无某环节单 batch 硬编码。
>
> 裁决规则：每条结论只能是三种之一——
>   支持（附可复跑实验证据）/ 部分支持（指明断点环节与 file:line）/ 不支持或假支持（严重问题）。
> 代码引用只能作为实验设计依据，不得单独充当结论。禁止用"测试通过"替代端到端证据——
> 需区分"函数级单模块测试"与"B>1 下全链路真的跑通"。

　　在原文基础上把核心目标编号细化为 G0–G7（不改语义）：G0 只裁决加最小探针，不加功能不修问题；G1–G7 依次对应上述七个子问题；产出物、文档格式与三种结论规则同原文。本轮为无人值守执行：影响需求成立且无法确认的假设一律写入第八节「待确认事项」，按最接近核心目标的保守解释继续，不向用户提问。

　　需求文档编写前已按「技术断言先验证再采信」对两仓做了只读核实，基线为 flagos-pim-compiler @405a064、genesim @766e525（与 dev-flow flow-state 记录一致）。与实验设计直接相关的实测事实：其一，系统级「多 batch」当前语义是多请求并发（编译器侧窗口/泳道/请求槽，genesim 侧 trace 多请求加仿真交织），张量 batch 维在编译链路上结构性恒 1（`runtime/compile.py:429-438` 图输入 `[1, T]`、decode 导出 batch=1；`genesim_bridge/placement_export.py:213-218` 算子编译请求 M=1、`:262` `_BPATH_TRACE_TOKENS=1`；genesim 侧 `gene_sim_scheduler.py:6788-6798` 强制 `execution_microbatch_size=1`，非 1 直接抛「cross-request tensor batching is not implemented」）；其二，审计产出文档名 `review-multi-batch-20261124-round01.md` 当前空闲（docs/ 无同前缀文档），按原文取 round01；其三，第五节全部验收命令本轮已实测可执行且全绿。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按审计交付物组织，自底向上递进：R1 先钉死可复核性基线（没有它一切结论不可信）；R2 是核心目标本身的载体——结论矩阵；R3 的 E1–E7 实验是矩阵每格结论的证据来源；R4 把发现汇聚为严重问题清单与修复点推荐；R5 用最小探针定位差距的修复路径但不实施；R6 是预算内的边缘 rider。

**R1（P0）可复核性基线与证据协议**

　　审计的凭据是「除了审计者之外别人也能证明结果是对的」，所以开工前第一件事是把可复核性基线钉死成审计报告的第一节。现状是基线材料已就绪：两仓 commit 哈希已核（405a064 / 766e525），`python -c "from genesim_bridge.paths import describe; print(describe())"` 实测可用（输出 12 个键，含 genesim_root、flagtree_prefix、llama2_7b_model_dir），genesim 侧 `PIM_COMPILER_ROOT` 探测逻辑在 `genesim/scripts/refine_ir_with_flagtree.py:100-116`（env 优先、按相对布局回退、找不到报错）。需求是审计报告第一节固定包含：三仓 `git rev-parse HEAD`、genesim 侧实际生效的 `PIM_COMPILER_ROOT` 指向、`paths describe()` 输出、本轮专有产物根目录；并且证据只取本轮一手材料（原始 trace、sidecar、ExecutionPlan、内存 plan 文件、命令原始输出），旧 review 文档、README/spec.md 的陈述性结论、历史测试产物一律只作线索不作证据。每个证据块的重放命令必须可复制粘贴独立执行（含 source PyTorch 环境），diff/trace 原始产物文件是唯一真源、报告散文只做索引。本文采用「基线字段齐全、任抽一格可独立重放」进行验收：验收人从矩阵任取一格，复制其命令在本机执行，结果与该格证据一致。

**R2（P0）七子问题结论矩阵与 batch 分轴**

　　矩阵是核心目标的直接载体，但「多 batch」是笼统词，不拆轴就会出笼统结论。现状的初步实测画像（只作实验设计依据、不作结论）：A 轴（算子内 batching，B 折进 GEMM 的 M 维）三处证据均指向不存在——`ir_cost.py:315/354/366` 的 flops 公式为 2MNK 系（无 B 系数）、成本代表点 `ShapePoint` 只有 tq/tp 两个字段（`genesim_bridge/op_classify.py:107-115`）、genesim `execution_microbatch_size` 强制为 1；B 轴（请求间并发）两仓各有机制但互不相通（编译器窗口/泳道在 `runtime/executor.py:295-384`，genesim 交织在 `gene_sim_scheduler.py:8603-8756`，两份 sidecar 均无并发字段）；C 轴（流水 micro-batch）genesim 有 pipeline 后端与 stage 指标、编译器有 PP 切分；D 轴（权重复用）正是 E1 要裁决的对象。需求是先分轴再裁决：每格结论必须写明覆盖 A/B/C/D 哪几根轴，只覆盖部分轴按「部分支持」处理并指明缺哪根；矩阵为 7 个子问题 × 全链路各阶段，每格三选一结论（支持/部分支持/不支持或假支持），附证据块或断点 file:line；每格数值判据在跑实验前预注册进报告草稿（含 E1/E3/E5 的默认阈值），Phase B 定稿后不得再改；关键判据至少两源一致（内存 plan 字节、trace 事件、产物字段三选二）；若某功能为真则必然存在的工件（如多请求各自的 KV handle/索引、per-request 状态字段）在产物中找不到，构成反向证据记入对应格。本文采用「格格自足（只读该格即可完成复核）+ 判据冻结无事后修改痕迹」进行验收，判据冻结后修改即审计失败。

**R3（P0）E1–E7 必做实验**

　　七个实验是矩阵的证据来源，全部真实执行、不用历史产物、先便宜后贵。各实验的已核实设计依据如下（这些实测修正直接影响实验设计，详见第七节）。E1：`run_full_pipeline.py` 无编译侧 batch/B 参数，唯一请求数旋钮 `--max-requests`（`:2822-2824`）只写仿真配置的 `trace.num_requests`（`:1892-1893`），trace 由管线内部按 `--num_requests --seed 0` 生成（`:1860-1863`）；而 `trace.num_requests` 只是观测窗口截取（`src/scheduler/base_scheduler.py:116-117` 的 `Trace.limit`），真正的并发度旋钮是 `scheduler.max_inflight_requests`（默认 128）。因此 b 扫描的「B」应映射为 trace 请求数与/或 max_inflight_requests，且起飞前必须先确认 B 真的穿到产物（在 genesim IR / sidecar / trace 至少一处 grep 到 batch 或请求数踪迹，三处皆无则先定位吞点）；图切分标注、通信计划表、三区 offset、ExecutionPlan 是编译期内存对象不单独落盘，逐阶段 diff 以落盘产物（`*_placed.ir`、`*_placement.json`、pim_traces/、results/）为对象；等效链路可由 `refine_ir_with_flagtree.py`（`--ir-level` choices 含 oplevel，`:48-52`）、`export_pp_placement.py` 与 genesim `run.sh --trace --synthetic --num_requests` 组合（`scripts/trace_generator.py:181/195` 两参数实测存在），组合方式写入证据块；正控可用 `--num-stages` 或 `--seq-len`（改一个必变项确认 diff 能检出差异）。E2：`tests/assert_node_matches_ref.py` 是 0 字节空文件（自初始提交 f8ac5c6 即空，见第七节第 1 条），「等效对拍」须落到实际承担对拍职能的现有测试：`test_parallel_requests.py`（4 请求并发 token 与单跑逐字一致）、`test_multi_request_decode.py`（混批 wave 与逐个执行一致）、`test_executor_llama2_7b.py`（单请求 logits 容差 max<0.2/mean<0.02）；B>1 下应跑多请求 token 级对拍并记录 dtype/容差与失败位置，此证据只归属数值正确，不外溢为并发/性能结论。E3：genesim 逐 step 时间线 `results/timeline.json` 默认关闭（`scheduler.pipeline_record_timeline` 不在 sim.yaml 也不在 DEFAULTS，`gene_sim_scheduler.py:6598` 默认 False），必须显式开启；事件含 request_index/request_id/forward_step/start_s/finish_s（`:8349-8366`/`:8561-8583`），另有 `request_metrics.json` 与 summary 的 `max_observed_inflight_requests`。E4：编译器侧旋钮（`PIM_KV_WATERMARK`、`PIM_KV_RETAIN`、`PIM_WIDTH_POLICY/PIM_WIDTH_COSTS`，`backend/vllm_worker.py:197-243`）与 genesim 侧旋钮（`scheduler.max_inflight_requests`、`execution_microbatch_size` 等）分属两仓，两份 sidecar 均无并发字段——旋钮是否穿链路到 genesim 输出正是裁决对象，实验须分两层（genesim 自身旋钮、编译器旋钮跨仓传播）并先做正控再下「不变」结论。E5：手算基准为 `2MNK`（`ir_cost.py:315/354`）与 paged_attn 的 `4·tokens·hist·head_dim + 5·tokens·hist`（`:366`），IR 符号维只有 Tq/Tp/Tp+Tq（`cost_extractor.py:367-374`，未知符号直接抛错）；predictor 特征含 `log_group_count`/`log_effective_max_inflight_requests`（`src/predictor/dataset.py:83-98`）但无张量 batch 维。E6：contracts/ 全目录 grep batch/num_requests/并发字段为零命中（`pim_tensor_spec.py:68-83` 无 shape 字段，shape 在 `TensorShardDetail.local_shape` `:30-36` 与 `RedistributeEdge.shape` `:138`，均无独立 batch 维）；跨仓接口（contracts 数据结构与 node.meta、sidecar JSON 字段、ModelIR 字段、PIM_COMPILER_ROOT/paths.json 相关键）每个接口在两侧各查一遍「batch 维是否存在、是否被单值假设」，两侧不一致记静默错配风险。E7：`test_multi_request_decode.py`、`test_parallel_requests.py`、`test_preemption.py` 均为执行器/worker 层多请求测试（非编译→算子编译→genesim 全链路），逐个分类并附一行「它实际断言了什么」。需求是七个实验按第九节附原文的完整判据执行：E1 预注册默认判据为 KV cache 区字节数随 B 增长（b=4 的 KV 区 ≥ 4×b=1，偏差需能按请求粒度解释）、权重区字节数不随 B 增长（|Δ|≤1% 视为不变）、三区字节守恒对账、b=1/b=4 均核 per-DPU 计划字节不超容量（超容被静默接受即假支持形态）；E3 判据 T4/T1 ≥ 3.5 判实质串行、≤ 1.5 判实质并发/流水、中间报重叠系数（同一 step 内 ≥2 请求 active 的 step 占比）；E5 两把刀为手算对拍与同工异形（B=4×seq_len/4 vs B=1×seq_len 总 token 相同，两组完全相同即 batch 维未被建模，纯 B 乘子无干扰/等待/带宽竞争项即线性外推式假支持），另做物理界 sanity（仿真时长落在 [ΣFLOPs/峰值吞吐， 串行上界] 区间、b=4 相对 b=1 加速比不超过请求数与 DPU 数约束）；E4 探针用极值/非法值注入并记录旋钮值是否在任何产物/日志回显；实验跑挂本身就是裁决证据不是障碍。本文采用「七个实验全部有本轮一手产物 + 产物落本轮专有根目录（严禁读取 .pytest-tmp-* 等历史目录既有产物）+ 预注册判据在草稿可查」进行验收。

**R4（P0）严重问题清单与修复点推荐**

　　矩阵的结论汇聚成可行动的问题清单。现状是尚无该清单（本轮才产出），已知的高价值形态是「假支持」——名义上有机制但产物层证据断链（例如旋钮不穿链路、无效 plan 被静默接受、测试通过但只覆盖函数级）。需求是按 P0（阻断老板结论）/ P1（部分断链）/ P2（卫生类）三级列严重问题，每条附最小复现步骤与断点 file:line；另附修复点推荐（只推荐不实施）与预测-实测对照表（预注册预期 vs 实测）+ 证据清单表（结论 → 产物路径 → 生成命令）。本文采用「每条问题可按复现步骤独立重现、每格结论可在证据清单表索引到产物」进行验收；找到假支持是本轮最有价值的结果，不算失败。

**R5（P1）最小原型探针（spike）**

　　发现差距时只做最小探针定位修复点，不实施完整修复。现状是 batch 维穿链路的候选路径有三条：contracts 数据结构（`PIMTensorSpec`/`TensorShardDetail` 无 batch 维）、placement sidecar JSON（无并发字段）、genesim sim config（`scheduler.*` 键）。需求是每条路配一个最便宜的单变量扰动实验探一次（例如只改 sidecar 的 batch 字段、只重跑 genesim 仿真不重编译，看输出动不动；只改 sim config 对应项同理），基于观察推荐一条路径；探针改动逐文件记录并附回滚方式。本文采用「探针改动有逐条记录（文件+目的+回滚命令）且未实施完整修复」进行验收。

**R6（P2）边缘 rider：CLAUDE.md 条款起草**

　　老板关心「禁止擅自加新功能」落到仓规。现状是编译器仓 CLAUDE.md 已有「先搜索再写」「最小实现」等六条代码量约束，但没有显式的「禁止擅自加新功能」条款。需求是起草该条款措辞（含动机与适用范围）放入审计文档附录，用户批准后才写入 CLAUDE.md；本轮 CLAUDE.md 保持零改动。本文采用「措辞草案存在于审计文档附录 + `git status` 显示 CLAUDE.md 未修改」进行验收。

### 2.2 核心流程

　　执行分四个相位，顺序由信息依赖决定。Phase A 先做静态盘点（E6/E7）：静态结论最便宜，且 E1–E5 的探针设计直接消费它们（例如 E6 发现的断点环节决定 E1 起飞前检查在哪些文件 grep 踪迹、E7 的测试分类决定 E2 用哪个对拍器）；随后 Phase B 把每格数值判据与各实验预期结果、理由写入报告草稿并冻结，防止事后拟合；Phase C 执行 E1–E5，先便宜后贵——先合成小算例、先 `--skip-simulation` 验接线，再上全量真仿真，llama2 级重实验设时间盒，盒内未完成降级为合成算例并显式标注「降级」，禁止无声缩水；最后 Phase D 成稿，收尾做反向验收自检（见第五节第 3 项）。CEVA 链路本轮完全不碰（范围外且与共享资源冲突）。

### 2.3 边界定义

　　包含范围：两仓只读审计、E1–E7 实验、结论矩阵与严重问题清单、最小原型探针（可回滚）、CLAUDE.md 条款起草（不写入）、审计文档成稿。本期不做（非目标，均另行安排）：新增功能；修复审计发现的 bug（只记录加探针推荐修复点）；9 篇 OS 论文粗读；4 篇 MoE-PIM 论文调研；vLLM 0.31 调研；Torch-FL 借鉴分析；调度套件提交（老板已给判据：全部测试过即可提交，等用户指令）。硬边界：不碰 `/data/fjg/flagOS` 原环境（本副本独立于原环境，一切操作限于 `/data/fjg/pengcheng/flagOS`）；不 git commit（一切改动保持未提交，交用户审，含探针与文档本身）；CEVA 共享槽位不使用（`--run-name` 唯一性规则因此本轮天然满足）；原型探针最小化、逐条记录改动文件与回滚方式；历史行为不算问题——本轮只裁决当前代码是否真支持，不做性能优化；性能数字一律不含编译时间；`docs/spec.md` 禁整篇读（按 `docs/spec-index.md` 行号表用 `Read(offset, limit)` 定点读）。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　两仓代码一律只读（本轮为验证已完成只读 grep/读码，后续各阶段同样只读），唯一的写动作是最小探针 spike 与审计产物落盘。探针候选落点即 batch 维三条候选路：`contracts/pim_tensor_spec.py`（`:30-36` TensorShardDetail.local_shape、`:68-83` PIMTensorSpec、`:138` RedistributeEdge.shape，均无 batch 维）、`genesim_bridge/placement_export.py`（sidecar 字段集 `:935-1052`，无 batch/请求数/并发字段）、genesim `conf/sim.yaml` 与 `src/config_loader.py`（`scheduler.max_inflight_requests`/`execution_microbatch_size` 等）。探针不得触碰 `contracts/` 真源字段约定而不记录——按仓规改字段前先 grep 调用方，探针阶段只做临时扰动并完整回滚。审计产物统一落本轮专有根目录（审计文档第一节登记），严禁读取 `.pytest-tmp-depproof` 等 8 个历史 `.pytest-tmp-*` 目录的既有产物（工作区现存的未跟踪目录即该规则的对象）；编译器侧 `.opcompiler_cache/`、`test-results/` 与 genesim 侧 `results/`、`traces/` 等生成产物按各仓 .gitignore 不提交。

2. **潜在技术风险与应对**

　　最大风险是「测不到差异」被误判为「没有差异」：任何无差异/不变结论（E1 权重区、E4 旋钮）成立前必须先用同一链路正控（改 `--num-stages` 或 seq-len，diff 必须报出差异），报不出即测量坏，先修测量再裁决。其次是 B 未传播：E1 起飞前在 genesim IR / sidecar / trace 至少一处 grep 到 batch 或请求数踪迹，三处皆无即 B 被吞（这本身已是「不支持」证据）。第三是缓存污染：`.opcompiler_cache` 与 genesim trace 编译缓存（`test_unchanged_input_reuses_the_cached_trace` 锁定的复用机制）会让「重跑」读旧产物，须区分冷/热运行并标注，b 扫描各组用独立产物目录。第四是比错文件：编译期四件套（切分标注、通信计划、三区、ExecutionPlan）是内存对象不落盘，diff 只对落盘产物做，不得拿中间变量当产物。第五是时间噪声：既有文档实测同配置墙钟漂移可达 ±20%，故每组 ≥3 次取中位数并报极差、墙钟只在同批内可比。第六是 NumpyBackend 的 GIL 上限：既有实测显示并行加速上限约 1.4×、P8 可能比 P4 慢 13–20%，E3 的预注册预期应预设这一形态而非把它当异常推翻结论。

## 四、非功能需求

　　可复现性是第一非功能需求：证据只取一手材料、每个证据块格格自足、重放命令含环境加载可独立执行、diff 原始产物是唯一真源。计时卫生：性能数字绝不含编译时间（既有文档明确记录过「计时段被冷缓存算子编译污染」的事故）；每组配置 ≥3 次取中位数并报极差；可控随机源固定种子（trace 生成管线内部已用 `--seed 0`，实验须显式记录所用种子）；区分冷/热运行并标注。预注册纪律：每格判据跑实验前写入草稿，Phase B 冻结后修改即审计失败；预测与实测不符必须显式记录，禁止事后拟合。兼容性：本轮不改变任何运行时行为（只读 + 可回滚探针），两仓快速回归与 genesim 相关测试在本轮结束时须与开工时同样全绿。文档语言为中文（专有名词与代码标识符保留原文）。

## 五、验收标准

　　本需求是审计类需求，验收标准是证据等级（可复跑命令 + 产物 diff + 数值 oracle），不是功能列表；按仓归类的验证命令清单如下，标注适合频繁跑与只适合最终阶段跑的项。compiler 仓命令前须先加载 PyTorch 环境：`source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"`。

| 仓 | 命令 | 频率 | 本轮实测基线（2026-11-25） |
| --- | --- | --- | --- |
| flagos-pim-compiler | `python -m pytest tests/ -q -k "batch or multi_request or preemption"` | 频繁（快速子集，可反复跑） | 32 passed、2368 deselected，266.77s（@405a064） |
| genesim | `./run.sh --test pipeline_execution` | 频繁 | 48 tests 全过，5.5s |
| genesim | `./run.sh --test scheduler` | 频繁 | 17 tests 全过 |
| genesim | `./run.sh --test config_loader` | 频繁 | 39 tests 全过 |
| genesim | `./run.sh --test trace_ir` / `--test trace_generator` | 频繁 | 34 / 1 tests 全过 |
| genesim | `./run.sh --test pipeline_semantics` / `--test dataset`（predictor） | E5 涉及 predictor 交叉核对时 | 未在本轮跑（按需） |
| flagos-pim-compiler | `ls docs/review-multi-batch-20261124-round01.md` + 结构检查 | 最终阶段 | 文档尚不存在（round01 空闲，待审计产出） |
| flagos-pim-compiler | 从审计文档证据块任抽一格复制命令重放 | 最终阶段（收尾至少抽查 E1 diff 与 E5 手算对拍各一次） | 待审计产出 |
| genesim | `./run.sh --test sim` 全量 | 最终阶段一次（非必要不跑 `all`，其含 dramsim3/upmem 外部子工具） | 未在本轮跑 |

1. **回归判据（频繁跑）**

　　上表「频繁」行即回归门禁。compiler 快速子集当前基线 32 passed（266.77s），审计期间任何时点重跑不得出现新增失败；genesim 相关目标（pipeline_execution、scheduler、config_loader、trace_ir、trace_generator）各自全过（实测均为秒级，适合反复跑）。禁止反复跑 llama2_7b 慢用例（约 2.5 小时）——探路一律用小模型/短 seq/单文件测试。

2. **快速端到端验收**

　　B=1 与 B>1 各至少一次真仿真（run_full_pipeline 不带 `--skip-simulation`，或等效链路完整跑到 genesim 仿真出 summary/timeline），不许只靠 `--skip-simulation` 的接线验证下结论；`--skip-simulation` 只用于探路阶段验接线（实测行为：跑到 sidecar 为止并做 `validate_sidecar_contract(strict_pimir=True)` 后返回，`run_full_pipeline.py:2918-2927`）。真仿真的输出须落本轮专有产物目录并被矩阵证据块索引。

3. **逐项验收条件（按 E1–E7 与反向验收规则）**

　　文档门禁：`docs/review-multi-batch-20261124-round01.md` 存在，含 7 子问题 × 各阶段结论矩阵、每格证据块（命令/输出摘录/file:line/diff 产物路径）、严重问题清单、修复点推荐。证据可复跑：文档内每条实验命令在本机可重跑且结果一致，收尾至少抽查 E1 diff 与 E5 手算对拍各一次。E1–E7 全部真实执行且产物可索引到证据清单表；E1 的 KV/权重区两判据、三区守恒与容量核对有数值记录；E3 有量化定档（T4/T1 与重叠系数）而非「看起来重叠」；E4 每个「不变」结论有正控背书且记录了旋钮回显情况；E5 手算对拍追到系数 file:line、同工异形两组的异同有记录；E6 跨仓接口两侧对查表；E7 每测试附「它实际断言了什么」。反向验收（交付前自检，任一不满足按审计失败重做）：若结论是「全绿」，每个格子必须附 diff 产物，全绿但无 diff 背书即审计失败；任一「无差异/不变」型结论无正控背书即审计失败；任抽一格其重放命令必须能独立复现该格证据；判据未预注册、或冻结后被修改（草稿痕迹可查）即审计失败。

4. **性能判据**

　　一切性能数字（E1 各阶段产物大小、E3 时长与重叠系数、E5 代价数值）不得包含编译时间；每组配置 ≥3 次取中位数并报极差；固定种子并记录；冷/热运行分别标注；墙钟只在同批内可比；仿真时长须过物理界 sanity（落在 [ΣFLOPs/峰值吞吐, 串行上界] 区间，b=4 相对 b=1 加速比不超过请求数与 DPU 数的约束）。

5. **不回归判据（无效验收情形）**

　　以下情形即使其余项全过也判验收失败：source PyTorch 环境后快速子集出现本轮之前不存在的失败（环境被破坏）；任何仓出现 git commit（应保持未提交）；审计读取了历史目录（`.pytest-tmp-*` 等）的既有产物充当本轮证据；CLAUDE.md 被修改（rider 条款未经用户批准）；CEVA 链路被触碰；以「测试通过」「文档说支持」「代码里有该机制」单独充当矩阵任一格结论；以历史产物冒充本轮实验产物。

## 六、调研补充信息

　　本轮为内部代码审计，未做外部网络调研；可借鉴信息全部来自项目既有文档，且按锐化稿规定只作线索不作证据（旧 review 文档与 README/spec.md 的陈述性结论不进证据块）。与实验设计直接相关的既有文档及其适用前提：`docs/mixed-batch-wave-20261117.md`（M3 混批策略层：plan_wave 纯函数、容量查询背压、KV 感知准入；bench tiny 8 请求 3 次中位 P1 5768 / P4 4280（0.74×）/ P8 4830（0.84×）——数字属 NumpyBackend 单进程 GIL 环境，仅作 E3 预注册预期参考）；`docs/executor-parallel-phase1-20261026.md`（每请求窗口/块表窗口/bind_plan 平移/泳道隔离五机制；串行 27758ms vs 并发 19913ms、吞吐 ×1.39——同前提）；`docs/executor-parallel-bottleneck-20261102.md`（GIL 上限约 1.4×、墙钟漂移 ±20%、DPU 忙碌率口径须配合进程核数解读——E3 结果解读纪律的直接来源）；`docs/kv-global-block-table-20261025.md`、`docs/kv-block-annotation-20261030.md`、`docs/kv-auto-capacity-20261102.md`（KV 块表/槽池几何与自动定容——E1 的 KV 区守恒与容量核对判据的几何依据）；`docs/design-ir-cost-20261012.md`（成本链路设计：通信边补齐、区间倍率、融合计费——E5 的系数 file:line 追踪地图）；`docs/scheduling-levers-20261120.md` 与 `docs/sched-suite-20261120.md`（旋钮归属表与调度套件——E4 旋钮清单及非目标「调度套件提交」的所指，其 2026-11-23 状态注记还记录了一个与本需求无关的既有失败用例 `test_genesim_simulation.py::test_checked_in_qwen3_standalone_products_match_the_compiler_default`，属 MoE 工作线，审计判「环境未破坏」时应与本次基线对照而非当新增失败）；`docs/spec-index.md`（spec.md 定点读行号表，已实测其「阶段范围」节给出当前状态总览）。

## 七、本轮实测对既有结论的修正

1. 根目录 CLAUDE.md 与编译器仓 CLAUDE.md 均描述 `tests/assert_node_matches_ref.py` 为「按 placement 把分片合并回完整张量、与单卡 PyTorch 逐元素对齐」的逐节点对拍器。实测该文件是 0 字节空文件（`ls -la` 确认，`git log` 显示自初始提交 f8ac5c6 起仅 init 触碰），对拍职能实际由 `test_executor_llama2_7b.py`（单请求 logits 容差）、`test_parallel_requests.py`/`test_multi_request_decode.py`（多请求 token 级与单跑对齐）承担。E2 的「等效对拍」据此落到后者，需求原文的技术断言按实测修正。  
2. 需求原文 E1 写「跑 run_full_pipeline b∈{1,4}」。实测 `run_full_pipeline.py` 无编译侧 batch/B 参数（argparse 全 12 项，`scripts/run_full_pipeline.py:2804-2838`），唯一请求数旋钮 `--max-requests` 只写仿真配置 `trace.num_requests`（`:1892-1893`），不进编译图、sidecar 与内存规划；且 genesim 侧 `trace.num_requests` 语义是观测窗口截取（`src/scheduler/base_scheduler.py:116-117`），并发度真旋钮是 `scheduler.max_inflight_requests`（`conf/sim.yaml:30`，默认 128）。B 扫描须按「等效链路」定义（trace 请求数与/或 max_inflight_requests），此为实验设计依据的修正，不改变 E1 的两个核心判据。  
3. 需求原文 E4 列的「水位、抢占、retain」旋钮。实测它们全部位于编译器仓 vLLM worker 层（`PIM_KV_WATERMARK`/`PIM_KV_RETAIN`/`PIM_WIDTH_POLICY`，`backend/vllm_worker.py:197-243`），genesim 仿真侧无任何 preemption/watermark/retain 机制（请求一旦 active 必须跑完 output_length 个 forward，`gene_sim_scheduler.py:8241-8253`）；genesim 侧可调旋钮是 `scheduler.*` 键。E4 的「改设置→diff genesim 输出」因此必须分两层设计（genesim 自身旋钮、编译器旋钮跨仓传播），后者预期断链恰是子问题 7 的实质、待实验裁决。  
4. 「多 batch」的语义现状：实测两仓张量 batch 维结构性恒 1（`runtime/compile.py:429-438` 图输入 `[1, T]` 与 decode 导出 batch=1、`runtime/executor.py:451-453` 每请求输入恒 `[1, len(ids)]`、`genesim_bridge/placement_export.py:213-218/262` 算子编译请求 M=1 与 `_BPATH_TRACE_TOKENS=1`、`genesim_bridge/cost_extractor.py:576` decode 代表点 Tq=1、genesim `execution_microbatch_size` 强制为 1），并发一律建模为窗口/泳道/请求槽/trace 多请求。这是分轴 A 的初步画像（支持实验设计，不作最终结论，仍由 E1/E5 实验裁决）。  
5. E3 依据的逐 step 时间线 `results/timeline.json` 默认不产出（`scheduler.pipeline_record_timeline` 不在 sim.yaml 也不在 DEFAULTS，`gene_sim_scheduler.py:6598` 默认 False），E3 前必须显式开启该配置项，否则只能靠 `request_metrics.json` 的 admission/finish 区间近似。  
6. genesim 侧 `scheduler.prefill_decode_overlap`/`adaptive_chunking`/`comm_overlap`/`chunk_size_target_ms` 四个键被读取（`gene_sim_scheduler.py:135-138`）但仅被 legacy `schedule_batch` 路径消费（主仿真走 `_execute_pipeline`，legacy 路径只有 tests/sim/test_scheduler.py 调用）——E4「死旋钮」的头号候选，须由实验证实后定论；同时实测 `sim_llama2_7b_flagtree.yaml` 无 scheduler 段，scheduler 键靠 config_loader DEFAULTS 兜底，E4 改设置时要注意配置文件与 DEFAULTS 的合并行为。  
7. 需求原文 E7 预设「tests/ 下有 batch 相关测试待分类」。实测三个多请求测试均为执行器/worker 层（`test_multi_request_decode.py`、`test_parallel_requests.py` 验证多请求窗口并发 token 与单跑一致；`test_preemption.py` 验证 vLLM 引擎级抢占恢复语义对拍），tests/ 中不存在「B>1 编译→算子编译→genesim 全链路」测试——该空缺本身即矩阵的证据对象。另实测快速子集 `-k "batch or multi_request or preemption"` 命中 32 例全绿、genesim 相关目标全绿，作为「环境未破坏」判据的当前基线。

## 八、待确认事项

1. 修复优先级排序：审计产出 P0/P1/P2 严重问题清单后，各条修复的先后顺序留给用户决定，审计只给推荐。  
2. 是否升 round：若本轮发现需复审的差距，是否开 `review-multi-batch-*-round02` 留给用户决定。  
3. 是否提交：本轮一切改动（审计文档、探针、rider 草案）保持未提交，用户明示后才 commit；探针是否回滚也一并由用户定。  
4. CLAUDE.md「禁止擅自加新功能」条款措辞：草案写入审计文档附录后，须用户批准才写入仓 CLAUDE.md（本轮零改动）。  
5. 审计产出文档名固定为 `review-multi-batch-20261124-round01.md`（日期 20261124 早于本轮实际日期 2026-11-25，按需求原文照用不改名）；如需统一为创建日命名，留用户裁决。  
6. 调度套件提交：老板已给判据（全部测试过即可提交），等用户指令，本轮不动；其文档记录的既有失败用例（MoE 工作线的 qwen3 产物过期）是否顺带处理也留给用户。  
7. E2「等效对拍」的具体替代对象（`test_parallel_requests.py` token 级、`test_executor_llama2_7b.py` logits 容差或 7B 并发 slow 用例）：按「先便宜后贵」默认用 token 级多请求对拍，是否加跑 7B 级对拍由执行阶段按时间盒自定，若降级须显式标注。

## 九、附原始需求描述

（一）原始需求描述（原样照录）：

【说明】本 prompt 已通过 /pstack:sharpen 四问深化，S0 锐化阶段只做查漏补缺、
保持结构与判据不变，不要推翻重写；如无实质补充则原文放行。

任务：多 batch「真支持」证据级审计。不加功能、不修问题——本轮只裁决 + 最小探针。

背景：老板要求逐条确认多 batch 是否"真的实现"，每条要证据，不支持的作为严重问题记录。
产出：flagos-pim-compiler/docs/review-multi-batch-20261124-round01.md
（若已存在同前缀文档，取下一个空闲 round 号。文档格式：结论矩阵表
（7 个子问题 × 全链路各阶段）+ 每格的证据块（命令、输出摘录、file:line、
diff 产物路径）+ 严重问题清单 + 修复点推荐。）

裁决对象（七个子问题，逐条给结论）：
1) 全链路打通：图编译→算子编译→genesim，含内存分配、KV cache 管理、编排器；
2) 评估模型是否建模了多 batch 收益（并行/流水/权重复用）与代价（抢占/资源竞争/同步等待）；
3) 优化是否真做了（权重复用、流水、多 batch 并行）；
4) KV cache / 内存管理 / 排布器 / 算子编译器在多 batch 下是否有效支持；
5) genesim 能否对不同 batch 做评估并给出瓶颈/最优配置；
6) 多 batch 评估是否准确（代价模型是否真含 batch 项）；
7) 三仓功能是否同步，有无某环节单 batch 硬编码。

裁决规则：每条结论只能是三种之一——
  支持（附可复跑实验证据）/ 部分支持（指明断点环节与 file:line）/ 不支持或假支持（严重问题）。
代码引用只能作为实验设计依据，不得单独充当结论。禁止用"测试通过"替代端到端证据——
需区分"函数级单模块测试"与"B>1 下全链路真的跑通"。

必做实验（全部真实执行，不用历史产物）：
E1 B 扫描差分：b∈{1,4}（时间允许加 b=2）跑 run_full_pipeline 或等效链路，
   逐阶段 diff：图切分标注、通信计划表、内存 offset 三区、ExecutionPlan、
   placement sidecar、genesim IR、trace。两个判据直接裁决"权重复用"与"KV 管理"：
   KV cache 区字节数必须随 B 增长；权重区字节数必须不随 B 增长。
E2 数值 oracle：B>1 下跑 tests/assert_node_matches_ref 等效对拍（分片合并 vs 单卡 PyTorch）。
E3 并发检验：读 genesim trace/step_stats 逐 step 时间线，确认 b=4 时多请求是真并发/流水
   （时间线重叠）还是被串行化。这是子问题 2/3/5 的直接证据。
E4 旋钮有效性：挑 2-3 个编排/运行时设置（水位、抢占、retain 等），改设置→diff genesim
   输出；输出不变 = 死旋钮 = 严重问题（老板第 7 条：设置可能被编译器/模拟器定死）。
E5 代价模型探针：合成小算例手算 2MNK×B 与 ir_cost 输出对拍；同一 IR 下 predictor 与
   simulator 交叉核对。发现异常不许用"模型就是这样"收场，追到系数为止。
E6 静态扫描：三仓 grep batch=1 / num_requests / 单请求 shape 假设；
   contracts/ 的 PIMTensorSpec shape 是否含 B 维。
E7 测试覆盖盘点：tests/ 下 batch 相关测试逐个分类——B>1 全链路 / 单模块函数级 /
   与多 batch 无关（仅碰巧含该词）。

计时卫生：性能数字绝不含编译时间；每组配置 ≥3 次取中位数并报极差。

发现差距时的处理：只做最小原型探针（spike）定位修复点——例如 batch 维度穿链路走
contracts、sidecar 还是 sim config 三条路，用最便宜的可区分实验探一次，基于观察推荐
一条；不实施完整修复。修复优先级排序、是否升 round、是否提交，全部留给用户决定。

边缘 rider（预算内完成，不喧宾夺主）：
- 起草仓库 CLAUDE.md 的「禁止擅自加新功能」条款，给出措辞；用户批准后才写入。
- 明确不做（另行安排）：9 篇 OS 论文粗读、4 篇 MoE-PIM 论文、vLLM 0.31 调研、
  Torch-FL 借鉴分析、调度套件提交（老板已给判据：全部测试过即可提交，等用户指令）。

反向验收：若结论是"全绿"，文档必须每个格子附 diff 产物；全绿但无 diff 背书 = 审计失败，
按审计失败重做。找到假支持是本轮最有价值的结果。

要求：
- 实验能定的选择，写成"由下游原型验证并在结果中给出推荐"；
- 产品/偏好类无法用实验定的选择，显式列为"需用户拍板"；
- 原始需求中的技术断言保持原文，不要自行编造或"修正"现状。

（二）锐化后的任务说明（原样照录，与（一）冲突处以（一）的核心目标为准）：

【说明】本 prompt 为 /pstack:sharpen 四问深化后的终稿。深化只做查漏补缺：七个子问题、三种裁决结论、E1–E7、rider 与反向验收的结构与判据全部保持不变，新增深化点（预注册、正控、batch 分轴、双源交叉、可复核性协议）已并入对应小节，不单列。执行阶段照稿执行：不推翻、不中途改判据、不扩范围；本稿未覆盖的情形一律按「最小探针 + 如实记录」处理。

任务：多 batch「真支持」证据级审计。不加功能、不修问题——本轮只裁决 + 最小探针。默认姿态是证伪：审计者的职责是把每条「支持」尽力打成「部分支持/不支持」，打不掉才放行；找到假支持是本轮最有价值的结果。

背景：老板要求逐条确认多 batch 是否"真的实现"，每条要证据，不支持的作为严重问题记录。
产出：flagos-pim-compiler/docs/review-multi-batch-20261124-round01.md
（若已存在同前缀文档，取下一个空闲 round 号。文档格式：结论矩阵表
（7 个子问题 × 全链路各阶段）+ 每格的证据块（命令、输出摘录、file:line、
diff 产物路径；格格自足——只读该格即可完成复核）+ 严重问题清单
（P0 阻断老板结论 / P1 部分断链 / P2 卫生类，每条附最小复现步骤）
+ 修复点推荐 + 预测-实测对照表 + 证据清单表（结论 → 产物路径 → 生成命令）
+「本审计自身可能错在哪」一节：测量不灵敏、B 未传播、缓存污染、比错文件、
时间噪声，各附已采取的对抗措施。）

开工前先钉死可复核性基线（报告第一节，也是"除了你和我之外证明结果是对的"的凭据）：
- 三仓 commit 哈希（git -C <子仓> rev-parse HEAD）、genesim 侧实际生效的
  PIM_COMPILER_ROOT 指向、paths describe() 输出、本轮专有产物根目录
  （严禁读取 .pytest-tmp-* 等任何历史目录的既有产物）；
- 证据只取本轮一手材料：原始 trace / sidecar / ExecutionPlan / 内存 plan 文件、
  命令原始输出。不取任何被消化过的二手结论——旧 review 文档、README/spec.md
  的陈述性结论、历史测试产物一律只作线索不作证据；
- 每个证据块的重放命令必须可复制粘贴独立执行（含 source PyTorch 环境）；
  diff/trace 原始产物文件是唯一真源，报告散文只做索引——验收人不信任
  审计者行文，也能任抽一格重放核对。

裁决对象（七个子问题，逐条给结论，原文照录）：
1) 全链路打通：图编译→算子编译→genesim，含内存分配、KV cache 管理、编排器；
2) 评估模型是否建模了多 batch 收益（并行/流水/权重复用）与代价（抢占/资源竞争/同步等待）；
3) 优化是否真做了（权重复用、流水、多 batch 并行）；
4) KV cache / 内存管理 / 排布器 / 算子编译器在多 batch 下是否有效支持；
5) genesim 能否对不同 batch 做评估并给出瓶颈/最优配置；
6) 多 batch 评估是否准确（代价模型是否真含 batch 项）；
7) 三仓功能是否同步，有无某环节单 batch 硬编码。

先做 batch 语义分轴，再裁决（防笼统结论）：
"多 batch"至少拆四根轴——A 算子内 batching（B 折进 GEMM 的 M 维：tiling、
算术强度、权重单次装载）；B 请求间并发（多请求各持 KV、调度交织、抢占/水位/
retain）；C 流水 micro-batch（各 stage 在飞数与 bubble）；D 权重复用（权重区
不随 B 增长）。矩阵每格结论必须写明覆盖哪几根轴；只覆盖部分轴按部分支持处理
并指明缺哪根。

裁决规则：每条结论只能是三种之一——
  支持（附可复跑实验证据）/ 部分支持（指明断点环节与 file:line）/ 不支持或假支持（严重问题）。
- 预注册：每格的数值判据在跑实验前写进报告草稿（含下文 E1/E3/E5 给出的默认
  阈值），Phase B 定稿后不得再改；预测与实测不符必须显式记录，禁止事后拟合。
- 正控优先：任何"无差异/不变"结论（E1 权重区、E4 旋钮）成立前，必须先用同一
  链路证明测量本身能检出差异——改一个必变项（如 seq-len 或 --num-stages），
  diff 必须报出差异；报不出 = 测量坏，先修测量再裁决。严格区分"测不到差异"
  与"没有差异"。
- 双源交叉：关键判据至少两源一致才定论（内存 plan 字节、trace 事件、产物字段
  三选二）。
- 代码引用只能作为实验设计依据，不得单独充当结论；git 考古（batch 功能何时、
  带着什么测试进来）同样只作设计依据。禁止用"测试通过"替代端到端证据——需
  区分"函数级单模块测试"与"B>1 下全链路真的跑通"。
- 缺件推断：若某功能为真则必然存在的工件（如多请求各自的 KV handle/索引、
  per-request 状态字段）在产物中找不到，构成反向证据，记入对应格。

必做实验（全部真实执行，不用历史产物；先便宜后贵——E6/E7 静态盘点先行，其
结论用于设计 E1–E5 的探针；实验跑挂本身就是裁决证据，不是障碍）：

E1 B 扫描差分：b∈{1,4}（时间允许加 b=2）跑 run_full_pipeline 或等效链路
   （可先 --skip-simulation 验接线；等效链路可由 refine_ir_with_flagtree
   （--ir-level oplevel 纯 CPU 可用）、export_pp_placement、genesim
   run.sh --trace --synthetic --num_requests 组合，组合方式写入证据块），
   逐阶段 diff：图切分标注、通信计划表、内存 offset 三区、ExecutionPlan、
   placement sidecar、genesim IR、trace。
   - 起飞前检查：先确认 b=4 的 B 真的穿到了产物——在 genesim IR / sidecar /
     trace 至少一处 grep 到 batch 或请求数踪迹；三处皆无 → B 在某环节被吞，
     先定位吞点（这已是"不支持"证据），不做后续解读。
   - diff 前归一化：键排序（jq -S 或 json.tool）、剥时间戳/绝对路径/随机 ID，
     只留语义差异；归一化步骤本身入产物。
   - 两个判据直接裁决"权重复用"与"KV 管理"（预注册默认值，Phase B 冻结）：
     KV cache 区字节数必须随 B 增长（b=4 的 KV 区 ≥ 4×b=1，偏差需能按请求
     粒度解释）；权重区字节数必须不随 B 增长（|Δ|≤1% 视为不变，超出即断链）。
   - 附带守恒与容量检查：三区字节与总量对账；b=1/b=4 两档均核 per-DPU 计划
     字节不超容量——b=4 超容而 plan 被静默接受 = 假支持形态（无效 plan 被当
     有效），记严重问题。
E2 数值 oracle：B>1 下跑 tests/assert_node_matches_ref 等效对拍（分片合并 vs
   单卡 PyTorch），记录 dtype/容差与失败位置所属的合并路径。此证据只归属
   "数值正确"，不得外溢为并发/性能结论。
E3 并发检验（量化，不接受"看起来重叠"）：读 genesim trace/step_stats 逐 step
   时间线。判据（预注册默认值，Phase B 冻结）：以 b=1 单请求时长 T1 与 b=4 总
   时长 T4 之比定档——T4/T1 ≥ 3.5 判实质串行，≤ 1.5 判实质并发/流水，中间
   报重叠系数（同一 step 内 ≥2 请求 active 的 step 占比）+ per-request 时间线
   摘录。这是子问题 2/3/5 的直接证据。
E4 旋钮有效性：挑 2-3 个编排/运行时设置（水位、抢占、retain 等），改设置→
   diff genesim 输出。
   - 先正控：同链路改一个已知必变项，确认 diff 会动，"不变"才有意义。
   - 探针用极值/非法值注入：把旋钮设到极端或越界值——被静默接受且输出不变，
     死旋钮证据更强；同时记录旋钮值是否在任一产物/日志中回显（回显缺失即旁证）。
   - 输出不变 = 死旋钮 = 严重问题（老板第 7 条：设置可能被编译器/模拟器定死）。
E5 代价模型探针（两把刀）：
   - 手算对拍：合成小算例手算 2MNK×B 与 ir_cost 输出对拍；同一 IR 下 predictor
     与 simulator 交叉核对。
   - 同工异形：B=4×seq_len/4 vs B=1×seq_len（总 token 与权重均相同）分别过
     ir_cost / predictor / simulator——两组完全相同 → batch 维根本未被建模
     （比"有没有 B 项"更本质的否定证据）；若差异只是纯 B 乘子、无任何干扰/
     等待/带宽竞争项 → 判"线性外推式假支持"，记严重问题。
   - 物理界 sanity：仿真时长须落在 [ΣFLOPs/峰值吞吐, 串行上界] 区间，b=4 相对
     b=1 的加速比不得超过请求数与 DPU 数的约束。越界 = 模型错。
   - 发现异常不许用"模型就是这样"收场，追到系数（file:line）为止。
E6 静态扫描：三仓 grep batch=1 / num_requests / 单请求 shape 假设（模式含
   batch_size=1、bs=1、B=1、shape 首维硬编码 1、单值 seq_len 假设）；
   contracts/ 的 PIMTensorSpec shape 是否含 B 维。跨仓接口逐个过：contracts/
   数据结构与 node.meta 约定、placement sidecar JSON 字段、GeneSim ModelIR
   字段、PIM_COMPILER_ROOT / paths.json 相关键——每个接口在两侧各查一遍
   "batch 维是否存在、是否被单值假设"，两侧不一致记静默错配风险（子问题 7
   的实质）。
E7 测试覆盖盘点：tests/ 下 batch 相关测试逐个分类——B>1 全链路 / 单模块函数级
   / 与多 batch 无关（仅碰巧含该词）。每个测试附一行"它实际断言了什么"，
   防止"绿了"被读超额。

执行顺序与时间盒：Phase A 静态（E6/E7）→ Phase B 预注册（判据与各实验预期
结果、理由写入草稿并冻结）→ Phase C 执行（E1–E5，先合成小算例后全量）→
Phase D 成稿。llama2_7b 级重实验设时间盒；盒内未完成 → 降级为合成算例并显式
标注"降级"，禁止无声缩水。CEVA 链路本轮完全不碰（范围外 + 共享资源冲突）。

计时卫生：性能数字绝不含编译时间；每组配置 ≥3 次取中位数并报极差；可控随机源
固定种子；区分冷/热运行并标注。

发现差距时的处理：只做最小原型探针（spike）定位修复点——batch 维度穿链路走
contracts、sidecar 还是 sim config 三条路，各配一个最便宜的单变量扰动实验探
一次（例如：只改 sidecar 的 batch 字段、只重跑 genesim 仿真不重编译，看输出动
不动；只改 sim config 对应项同理），基于观察推荐一条；不实施完整修复。修复
优先级排序、是否升 round、是否提交，全部留给用户决定。

边缘 rider（预算内完成，不喧宾夺主）：
- 起草仓库 CLAUDE.md 的「禁止擅自加新功能」条款，给出措辞；用户批准后才写入。
- 明确不做（另行安排）：9 篇 OS 论文粗读、4 篇 MoE-PIM 论文、vLLM 0.31 调研、
  Torch-FL 借鉴分析、调度套件提交（老板已给判据：全部测试过即可提交，等用户指令）。

反向验收（交付前自检，任一不满足按审计失败重做）：
- 若结论是"全绿"，文档必须每个格子附 diff 产物；全绿但无 diff 背书 = 审计失败。
- 任一"无差异/不变"型结论无正控背书 = 审计失败。
- 任抽一格，其重放命令必须能独立复现该格证据；复现不了 = 审计失败。
- 判据未预注册、或冻结后被修改（草稿痕迹可查）= 审计失败。

要求：
- 实验能定的选择，写成"由下游原型验证并在结果中给出推荐"；
- 产品/偏好类无法用实验定的选择，显式列为"需用户拍板"；
- 原始需求中的技术断言保持原文，不要自行编造或"修正"现状。

（三）补充要求（原样照录）：

本任务是审计类需求：验收标准=证据等级（可复跑命令+产物 diff+数值 oracle），不是功能列表。
需求文档的"验收"一节按 E1-E7 实验清单与反向验收规则写；需用户拍板的项
（修复优先级、round 升级、是否提交、CLAUDE.md 条款措辞）一律放"待确认事项"。

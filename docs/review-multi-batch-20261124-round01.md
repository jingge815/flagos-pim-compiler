# 审计报告：多 batch「真支持」证据级审计（round01）
> 文档编号：review-multi-batch-20261124-round01  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-multi-batch-audit-20261125.md（G0–G7、R1–R6、E1–E7）  
> 关联设计文档：docs/design-multi-batch-audit-20261125.md  
> 关联实施文档：docs/implement-multi-batch-audit-20261125.md  
> 判据哈希：`1be8340121eb9f0d5290843e721f004d50595e0d8a2454fd923d7b686abd9058`（meta/prereg.sha256，Phase B 冻结后未改动）  
> 产物根：/data/fjg/pengcheng/flagOS/flagos-pim-compiler/test-results/multi-batch-audit-20261125（下文相对路径均在此根下；历史目录 .pytest-tmp-*、design-probe-multi-batch-20261125、full-pipeline 为禁读对象，本报告证据块零引用）  
> 证据协议：每个证据块的 command 可从 cd+source 起独立复制执行；diff/trace 原始产物是唯一真源，本报告散文只做索引；关键数值至少两源一致（内存 plan 字节 / trace 事件 / 产物字段）。

## 一、可复核性基线

　　三仓 commit 与环境：flagos-pim-compiler `405a06481ff630d7c0a745ea58d51b8d55337d81`、genesim `766e5256b78c1787430017e6af7222ba395008b2`、flagOS-installers `33b677563cd59b3dd4db556d98b8c6a10dea0f69`。开工时 genesim 与 installers 工作区干净；编译器仓未提交改动仅限审计流程文档（decisions.tsv、docs/arena/、request/design/flow-state/progress）。Python 3.10.20、torch 2.9.1+cpu、triton 3.5.1、**CUDA 不可用**（`gpu_available=false`，管线精化档位因此自动落 oplevel，见 `meta/baseline.json`）。`paths describe()` 输出 18 行（12 个路径键 + 6 个 PIM 默认值），完整原文在 `meta/baseline.json` 的 `paths_describe` 字段。genesim 侧 `PIM_COMPILER_ROOT` 实际生效指向编译器仓根（等效链路精化命令显式传入 env 值）。

　　本轮专有产物根：`test-results/multi-batch-audit-20261125/`（gitignored）。B 的双层映射（预注册 §1）：编译层 `B_compile = num_request_slots = act_pool_slots`；仿真层 `B_sim = trace 请求数`（配 `scheduler.max_inflight_requests`）。计时卫生：仿真墙钟不含编译时间；chain_b1/chain_b4 各 3 次重复取中位数（极差 0）；trace 种子固定 0；各臂独立产物目录（冷跑，genesim trace 编译缓存按输出路径隔离）。

　　重放任一格的公共前缀：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
```

## 二、结论矩阵（7 子问题 × 7 阶段）

　　轴标注：A 算子内 batching（B 折进 GEMM 的 M 维）/ B 请求间并发 / C 流水 micro-batch / D 权重复用。三值结论：支持 / 部分支持 / 不支持或假支持。每格括号内为覆盖的轴；证据块编号（EB-x）见第三节。

| 子问题 | S1 图编译 | S2 内存分配 | S3 KV 管理 | S4 算子编译 | S5 编排器 | S6 仿真调度 | S7 评估模型 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q1 全链路 | 部分支持（B 轴被动） | 支持（B/D 轴） | 支持（B 轴） | 不支持或假支持（A 轴缺） | 支持（B/C 轴） | 支持（B/C 轴） | 部分支持（B 轴） |
| Q2 收益/代价 | 部分支持（D 轴） | 支持（D 轴） | 支持（B 轴） | 不支持或假支持（无 B 项） | 部分支持（B 轴） | 部分支持（B 轴） | 部分支持（B 轴） |
| Q3 优化真实现 | 部分支持（D 轴） | 支持（D 轴） | 支持（B 轴） | 不支持或假支持（A 轴） | 支持（B/C 轴） | 支持（B/C 轴） | 不支持或假支持（无搜索） |
| Q4 KV/内存/排布/算子 | 支持（B 轴） | 支持（B 轴） | 支持（B 轴） | 不支持或假支持（A 轴） | 支持（B 轴） | 部分支持（B 轴） | 部分支持（B 轴） |
| Q5 不同 B 评估 | 不支持或假支持（无入口） | 支持（B 轴） | 支持（B 轴） | 不支持或假支持（成本不随 B） | 部分支持（B 轴） | 支持（B 轴） | 部分支持（两段） |
| Q6 评估准确性 | 不支持或假支持 | 不支持或假支持 | 支持（KV 项正确） | 不支持或假支持 | 不支持或假支持 | 支持（物理界过） | 不支持或假支持 |
| Q7 三仓同步/硬编码 | 不支持或假支持（[1,T]） | 部分支持（不出仓） | 不支持或假支持（跨仓断） | 不支持或假支持（M=1） | 不支持或假支持（旋钮断） | 不支持或假支持（sidecar 无 B） | 不支持或假支持（installers 无） |

　　矩阵非全绿，反向验收「全绿必须每格附 diff」的前置条件不触发；但每个「不变/相同」型结论格（Q3/S2 权重不变、Q7/S6 sidecar 相同、Q2/S2 等）均有正控背书（EB-1-PC1、EB-4-PC3/PC4），无一格「无差异」结论缺正控。

## 三、证据块（格格自足：只读该格即可复核）

　　约定：`ROOT` = `test-results/multi-batch-audit-20261125`；所有命令含 source PyTorch 环境；产物 sha256 见 `evidence/index.json` 与 `evidence/artifact_inventory.json`。每块按「轴/判据/命令/输出摘录/file:line/diff 或产物/双源/结论」组织。

### EB-1 E1 预检轨（Q1/S1、Q5/S1、Q5/S5、Q7/S1；判据 C-E1-PRE）

- 轴：B_compile 与 B_sim 均不进编译产物。命令与门禁脚本输出：`experiments/E1/preflight/preflight.json`。命令：`run_full_pipeline.py --max-requests {1,4} --skip-simulation --run-name mb01pre{1,4}`（完整命令见 index.json cells[Q1/S1].commands）。  
- 输出摘录：四件编译产物（placement.json / pimir.ir / placed.ir / oplevel_extensions.json）归一化 diff 全部 `identical-after-normalize`；grep 踪迹表仅 2 处命中且均为审计根目录名 `multi-batch-audit` 的字面 "batch"（两档同文）。  
- file:line：`scripts/run_full_pipeline.py:1892-1893`（`--max-requests` 只写 `trace.num_requests`）、`:2804-2838`（argparse 12 项无并发参数）、`:2909-2927`（skip 路径在写仿真配置前返回）。  
- 判读注记（预测-实测差异，如实记录）：预注册门「命中数全 0」因审计根目录名含 "batch" 字面误报 2 处；实质断言（无并发字段踪迹 + 产物逐字节一致）成立，判读依据已写入 preflight.json 的 `gate_interpretation` 字段，prereg 冻结文本未改。  
- 双源：产物 sha256（mb01pre1/pre4 四件套）+ 归一化 diff。结论：**`--max-requests` 在 skip 路径完全不生效、B 在编译边界被吞**（P1-1）。

### EB-2 E1 编译层 B 扫描（Q1/S2、Q1/S3、Q2/S2、Q2/S3、Q3/S2、Q3/S3、Q4/S2、Q4/S3、Q5/S2、Q5/S3、Q6/S3、Q7/S2；判据 C-E1-KV/W/CONS/SIDE）

- 轴：B 轴（编译层）、D 轴。命令：`for B in 1 2 4; do python probes/e1/real_scale_b_scan.py $B; done && python probes/e1/compare_b_scan.py`（真实 llama2-7B，prefill_seq_len=16、max_seq=64、8 DPU、num_stages=1）。  
- 输出摘录（每 DPU，dpu0）：B=1 权重 1,914,446,080 / KV 5,242,944 / 激活 1,188,352 / pool 5 / bt 1；B=2 KV 9,437,312 / pool 9 / bt 2；B=4 KV 17,826,048 / pool 17 / bt 4。`compare_b_scan.json`：weight_equal=true、kv_delta_matches_formula=true、kv_delta=12,583,104（=12×1,048,576+3×64，全部可按请求粒度解释）、kv_ratio=3.4000073、sidecar_sha_equal=true、placed_ir_sha_equal=true、total_check 全 true。`formula_check_b124.json`：三档 KV 字节与 `bt_slots×64 + pool_slots×1,048,576` 逐字节相等、pool=B×4+1、守恒成立。  
- file:line：`memory/kv_layout.py:84-108`（slot_bytes/blocks_per_request/kv_allocated_bytes 公式）、`runtime/compile.py:533-549`（自动定容）。  
- 双源：内存 plan 字节（compiled.mem_plans 直读）+ 产物公式对账 JSON。结论：**KV 区随 B 增长且公式逐字节正确（支持）；权重区完全不随 B（D 轴成立）；sidecar/placed IR 三档 sha 全同（B 不出仓，Q7/S2 静默错配）**。

### EB-3 E1 超容探针（Q4/S2；判据 C-E1-CAP）

- 命令：`python probes/e1/capacity_probe.py`。产物：`experiments/E1/capacity_probe.json`。  
- 输出摘录：显式 `kv_pool_slots=20000` → `ValueError: dpu0 内存超限: peak=22,920,309,568（三区 22,887,154,496 + 内核 tile 33,155,072） > 可用预算=8,522,825,728`；B=4096 自动定容模式 → pool_slots 静默封顶 1628（需求 16,385）、无告警、plan 被接受。  
- file:line：`memory/mem_planner.py:483-485`（超限抛错）、`runtime/compile.py:541-544`（`min(request_capacity, _max_slots(probe))` 静默封顶）。  
- 结论：**显式超订阅被正确拒绝（容量校验有效）；自动模式把 B 静默收缩且无告警（P2-1，观测性缺口）**。无效 plan 被静默接受的「假支持」形态未发生。

### EB-4 E4 正控与 genesim 旋钮矩阵（Q2/S6、Q4/S6、Q7/S5；判据 C-E4-*）

- 命令：`for c in chain_b4 chain_b4_serial chain_b4_overlap_on chain_b4_timeline_off chain_b4_microbatch2 chain_b4_predictor chain_noside_b4 chain_noside_b4_inflight1; do ./run.sh --config ROOT/configs/$c.yaml; done`（genesim 自带 .venv）。产物：`experiments/E1/chain/arm_summary.json`、`experiments/E4/worker_knob_readpoints.md`、`experiments/E4/sim_*.log`。  
- 输出摘录（total_time_s）：chain_b4=2.0336、chain_b4_serial（max_inflight 1）=7.8705（PC3 正控：旋钮有效）、chain_b4_overlap_on=2.0336 且 request_metrics/timeline/summary/op_type/efficiency 五文件与基线**逐位相同**（死旋钮）、chain_b4_timeline_off：timeline.json 消失（PC4 正控：开关有效）、microbatch2 → `scheduler.execution_microbatch_size must be 1; true tensor microbatch execution is not implemented.`（配置校验拒绝）、predictor → `FileNotFoundError: checkpoints/predictor/best_model.pt`、noside 链 max_inflight 1→4：0.15265 vs 0.15244（几乎不变）。  
- file:line：`gene_sim_scheduler.py:6793-6800`（microbatch 强制 1）、`:8234-8253`（请求 active 后无抢占）、`:135-139`（legacy 旋钮读取点）、`backend/vllm_worker.py:197-243`（水位/retain/宽度，本机无 vllm 不可执行）。  
- 双源：sim summary + 产物文件集合/逐位 sha。结论：**max_inflight 有效（正控）；prefill_decode_overlap 是死旋钮（P1-4）；execution_microbatch 非 1 三层拒绝；水位/retain/宽度旋钮跨仓断链且本机不可执行（P1-3）**。

### EB-5 E4 编译层 env 旋钮（Q2/S5、Q7/S5；判据 C-E4-C1）

- 命令：`python probes/e4/env_knob_probe.py`（tiny 4 层 Llama）。产物：`experiments/E4/env_knob_probe.json`。  
- 输出摘录：PIM_ACT_POOL_SLOTS 1→4：激活区 4928→19712（4.0×）、权重 103552 不变、kv_pool_slots 2 不变、kv 8256→8448（块表自动跟随窗口池）；与真实规模参数级扫描（EB-2 的 act 4.0×）交叉印证。  
- file:line：`runtime/compile.py:396`（env 读取）、`backend/vllm_worker.py:170-172`（worker 层 env 读取）。  
- 结论：**编译层并发旋钮真实接线（激活区/块表随动、权重不变）；旋钮值在跨仓产物中零回显**。

### EB-6 E1/E3 等效链路与三臂隔离（Q1/S6、Q3/S6、Q4/S6、Q5/S6、Q6/S6；判据 C-E3-T/ARM/REP）

- 命令（genesim 仓）：refine（oplevel + scan_b1 placement）→ trace 生成（`--trace --fixed --num_requests {1,4} --input_len 16 --output_len 1 --seed 0`）→ `e1_gen_chain_configs.py` → `./run.sh --config`。产物：`experiments/E1/chain/{cost.ir,cost_ext.json,arm_summary.json}`、`experiments/E3/e3_timeline_stats.json`。  
- 输出摘录：臂一（oplevel IR+放置 sidecar）T1 中位 1.967620s、T4 中位 2.033600s（各 3 次重复，极差 0.00e+00），T4/T1=1.0335 ≤1.5 判实质并发/流水；串行臂（max_inflight=1）7.8705s=4.0×T1 ≥3.5 判实质串行；臂二（同 IR 无 sidecar）T4/T1=3.9947；臂三（历史 pimir IR 无 sidecar）T4/T1=3.9961——**翻转来自放置而非成本口径**。overlap：臂一/臂二均为 1.0，但并发因子 49.349（臂一）vs 1.005（臂二）区分「真资源并行」与「窗口重叠但资源串行」。per-request finish：臂一 1.9677/1.9897/2.0116/2.0336（交错），串行臂 1.9676/3.9352/5.9029/7.8705（精确等距）。  
- file:line：`gene_sim_scheduler.py:8603-8626`（FCFS 连续准入）、`:8560-8583`（timeline 事件字段）。  
- 双源：summary total_time_s + timeline 事件重算。结论：**genesim 在编译器放置产物下真实并发执行 4 请求（B 轴/C 轴）；无放置时同一引擎退化为资源串行——放置产物是并发的决定因素**。

### EB-7 物理界 sanity（Q6/S6；判据 C-E3-PHYS）

- 产物：`experiments/E3/physical_sanity.json`、`experiments/E3/flops_floor_check.json`。  
- 输出摘录：加速比 T1×4/T4=3.870 ≤ min(4,8)=4；串行臂/并发臂=3.870；仿真时长 2.0336s ∈ [ΣFLOPs/峰值吞吐=0.1365s（1.109e11 FLOP / 8.127e11 FLOP/s，峰值按 8 设备×8 cluster×4 multiplier×2 FLOP/MAC/0.63ns 推导）, 串行上界 7.8705s]。  
- 结论：**事件模型无凭空加速、无越界**。

### EB-8 E1 管线载体臂（Q1/S1、Q1/S5、Q3/S5、Q5/S5；判据 C-E1-PIPE）

- 命令：`run_full_pipeline.py --max-requests {1,4} --run-name mb01b{1,4}`（全量真仿真）+ `probes/e1_pipeline_compare.py`。产物：`experiments/E1/pipeline_compare.json`、两运行目录（artifacts/、results_pimir/）。  
- 输出摘录：四件编译产物归一化后逐字节一致（placed.ir 与 pimir.ir 原始 sha 即相同；placement/extensions 仅内嵌路径不同）；sim 侧 completed_requests 1→4、processed_tokens 795→2929、total_time_s 395.77→848.29；sim 配置 `trace.num_requests` 1→4（归一化 yaml 的唯一语义差异）。  
- 偏差注记：本机无 GPU，精化档位由 `scripts/run_full_pipeline.py:85-96` 自动落 **oplevel**（设计 §4.3 预期 pimir，预测-实测表记录）；`total_time_s` 只作交叉参考（E3 定量以等效链路 3 次中位为准）。  
- 结论：**需求点名的管线载体在 B_sim=4 下端到端真跑通（图编译→算子编译 oplevel→genesim 仿真）**。

### EB-9 PC1/PC2 正控（Q4/S1 及全部「不变」结论的背书）

- 命令：PC1 `export_pp_placement.py --num-stages {1,2}`；PC2 `run_full_pipeline.py --num-stages 2 --skip-simulation`。产物：`experiments/E1/posctrl_result.json`、`experiments/E1/pc2_result.json`。  
- 输出摘录：PC1 sidecar sha `2f8e9191…`→`3e029e87…`、224/224 算子条目全变；PC2（管线链）sidecar sha `09ce637d…`→`9d5c5ade…`。  
- 结论：**同一 diff 工具链能检出已知必变项——全部「无差异」结论有效**。

### EB-10 E2 数值 oracle（Q1/S5、Q3/S5、Q4/S5；判据 C-E2-ORACLE）

- 命令：`python -m pytest tests/test_multi_request_decode.py tests/test_parallel_requests.py -q`。产物：`experiments/E2/e2_multi_request_tests.log`。  
- 输出摘录：**24 passed in 217.48s**；断言内容=多请求（2/4/8）同 wave 并发生成 token 与单独运行**逐字一致（容差 0）**、未用窗口零写入、块表窗口独立；dtype=float16（`tests/test_multi_request_decode.py:53`）。  
- 证据归属限定：**此证据只归属「B>1 数值正确」，不外溢为并发/性能结论**。另：`tests/assert_node_matches_ref.py` 实测 0 字节空文件（P0-3）。

### EB-11 E5 代价模型手算与同工异形（Q2/S4、Q3/S4、Q5/S4、Q6/S4、Q2/S7、Q4/S7、Q6/S7；判据 C-E5-H/SW/PRED）

- 命令：`python probes/e5_ir_cost_probe.py`。产物：`experiments/E5/ir_cost_probe.json`、`experiments/E5/pc5_opcount_oneline.log`。  
- 输出摘录：`pim.matmul tensor<4x64>x<64x64>` 手算 2·4·64·64=32,768 == analyze_ir 32,768（`ir_cost.py:345-354`）；`pim.paged_attn` 手算 4·1·64·128+5·1·64=33,088 == analyze_ir 33,088（`:356-366`）；同工异形 B=1×seq128 vs B=4×seq32（总 token 与权重相同）两组 flops **完全相同（67,108,864）**。PC5：四个 matmul 写同一行时 analyze_ir 只计 16,777,216（1/4）——`analyze_ir` 按行累加的坑实测复现，探针的行数自检为必要防线。predictor 臂：`FileNotFoundError: .../checkpoints/predictor/best_model.pt`（降级为特征面静态核查：`src/predictor/dataset.py:83-98` 有 log_group_count/log_effective_max_inflight_requests/log_execution_microbatch_size、无张量 batch 维）。  
- 结论：**三个公式均无 batch 系数；同工异形两组完全相同 = batch 维根本未被建模（Q6 的直接否定证据）；predictor 行为不可验证（显式降级标注）**。

### EB-12 E6 静态扫描与接口对查（Q7 全行、Q3/S7、Q6/S1/S2；判据 C-E6-INT）

- 命令：`python3 probes/e6_static_scan.py`。产物：`experiments/E6/static_hits.json`（170 命中）、`experiments/E6/interface_table.md`（五行两侧对查，行号全部本轮核实）。  
- 输出摘录：contracts 全目录 `batch/num_request/concurren` 零命中；编译器唯一字面 batch 是注释（`op_classify.py:316`）；installers 零命中；genesim `src/autotune/` 零命中；genesim 模型导出帮助函数硬编码 `batch_size=1`（`src/ir/model_ir.py:3021/3633`）。  
- 结论：**跨仓接口（contracts/sidecar/ModelIR/PIM_COMPILER_ROOT/sim config）两侧对 B 的假设一致地「无 batch 维」或一致断链（详见表）**。

### EB-13 E7 测试覆盖盘点（Q1/Q7 空缺证据；判据 C-E7-CLS）

- 命令：`python -m pytest tests/ --collect-only -q -k "batch or multi_request or preemption"`。产物：`experiments/E7/test_inventory.md`、`collect_only.txt`、`test_assert_extract.txt`。  
- 输出摘录：32/2400 收集；分类 = B>1 全链路 **0 例** / 单模块函数级 30 例（含补充）/ 词面无关 9 例；每例一行「实际断言」。  
- 结论：**tests/ 无任何 B>1 编译→算子编译→genesim 全链路测试——快速子集全绿不构成端到端多 batch 证据（反向验收的直接材料）**。

### EB-14 R5 三路线探针（Q7/S6、修复点推荐依据）

- 产物：`probes/spikes.md`（逐文件改动+回滚）、`experiments/R5_probe/injection_result.json`。  
- 输出摘录：sidecar 注入 `concurrency` 块后 genesim 接受 sidecar 且输出与基线**逐位相同**、无回显（加载点唯一：`gene_sim_scheduler.py:575`）；sim config 路线能改仿真 B 但不知编译内存计划；contracts 路线把 B 穿进 `local_shape` 会与 `comm/plan.py:87-94` `_global_shape` 的 shard_dim 求和语义冲突（静默算错风险）。  
- 结论：**推荐 sidecar 路线（顶层 `concurrency` 块 + 加载处严格核对）；探针未实施完整修复，改动全部为审计根内副本**。


## 四、严重问题清单

　　每条六字段：编号与严重级 / 一句话结论 / 断点 file:line / 最小复现命令 / 影响 / 预测-实测对照。P0=阻断老板结论，P1=部分断链，P2=卫生类。六条预注册候选全部经本轮产物确认，另增四条本轮发现。

| 编号 | 级 | 结论 | 断点 | 最小复现 | 影响 | 对照 |
| --- | --- | --- | --- | --- | --- | --- |
| S-P0-1 | P0 | 跨仓 sidecar/placed IR 不含任何 B/并发字段：编译器按 B 规划的内存蓝图与 genesim 自造的仿真 B **静默错配**——B_compile=1/2/4 产物 sha 全同，注入并发字段被静默忽略 | `genesim_bridge/placement_export.py:936-941`（顶层键集无并发字段）；`gene_sim_scheduler.py:575-645`（加载侧无并发消费） | `python probes/e1/real_scale_b_scan.py {1,4}` + `compare_b_scan.py`（sidecar_sha_equal=true）；`./run.sh --config ROOT/experiments/R5_probe/config_inj_b4.yaml`（输出逐位相同） | 老板若以「多 batch 已支持」为前提读仿真数字，仿真的 B 与编译内存计划无关，结论不成立 | 预期=断链；实测=断链+注入零效果（更强） |
| S-P0-2 | P0 | 张量 batch 维（A 轴）结构性恒 1：图输入 `[1,T]`、decode `[[0]]`、算子编译 M=1、trace 1 token、microbatch 强制 1、同工异形两组 flops 完全相同 | `runtime/compile.py:429-438`、`genesim_bridge/placement_export.py:213-224/262`、`gene_sim_scheduler.py:6793-6800`、`genesim_bridge/ir_cost.py:305-366` | `python probes/e5_ir_cost_probe.py`（同工异形 equal=true）；EB-12 静态扫描 | 「把 B 折进 GEMM」意义上的多 batch 完全不存在；若老板问的是这一义，答案是「没有」 | 预期=支持断言；实测=确认 |
| S-P0-3 | P0 | 两仓 CLAUDE.md 宣称的逐节点对拍器 `tests/assert_node_matches_ref.py` 是 0 字节空文件（自初始提交 f8ac5c6 即空） | `tests/assert_node_matches_ref.py` | `wc -c tests/assert_node_matches_ref.py` → 0 | 文档可信度问题；对拍职能实际由 executor 层测试承担（EB-10） | 预期=空文件；实测=确认 |
| S-P1-1 | P1 | `--max-requests` 只写 `trace.num_requests`，且 `--skip-simulation` 路径下完全不生效（四件套归一化 diff 空） | `scripts/run_full_pipeline.py:1892-1893`、`:2909-2927` | EB-1 预检轨命令 | 编译产物与请求数脱钩；用 CLI 扫「B」会误判 | 预期=不生效；实测=确认（grep 门 2 处字面误报已判读） |
| S-P1-2 | P1 | 编译器并发参数（num_request_slots/act_pool_slots/kv_pool_slots）只到函数参数与环境变量，`export_pp_placement` CLI 不暴露 | `scripts/export_pp_placement.py:87-118`（argparse 无并发项） | grep argparse；EB-2 用探针脚本直调 API | B_compile 无法从命令行扫描 | 预期=确认；实测=确认 |
| S-P1-3 | P1 | 水位/retain/宽度旋钮只在 vLLM worker 层且本机 vllm 不可 import（错误路径不可执行）；genesim 无抢占——请求一旦 active 必须跑完 | `backend/vllm_worker.py:197-243`、`gene_sim_scheduler.py:8234-8253` | `python -c "import vllm"` → ModuleNotFoundError；EB-4 | 「抢占/水位」评估只在引擎层存在，仿真层无法表达这些代价 | 预期=确认；实测=确认（叠加环境不可执行） |
| S-P1-4 | P1 | `scheduler.prefill_decode_overlap` 是死旋钮：读取点在 legacy `schedule_batch`，主路径 `_execute_pipeline` 不消费；开/关输出五文件逐位相同 | `gene_sim_scheduler.py:135-139`（读）、`:3763-3796`（legacy 消费） | `./run.sh --config ROOT/configs/chain_b4_overlap_on.yaml` 与 chain_b4 对比 sha | 配置项存在但不影响输出=假支持形态 | 预期=死旋钮；实测=逐位相同（确认） |
| S-P2-1 | P2 | KV 槽池自动定容静默封顶无告警：B=4096 需要 16,385 槽只给 1,628，plan 照常产出 | `runtime/compile.py:541-544`（`min(request_capacity, _max_slots(probe))`） | `python probes/e1/capacity_probe.py` | 大 B 下内存蓝图与请求规模静默失配（规划层不报错） | 预期=超容抛错；实测=自动档静默封顶 + 显式档正确抛错（两形态分离） |
| S-P2-2 | P2 | `summary.json` 不落盘 `max_observed_inflight_requests`/scheduler 语义字段（只在内存 results），16 个臂的 summary 全部无 inflight 回显 | `src/main.py:333-353`、`gene_sim_scheduler.py:9909-9921` | 读任一 results_*/summary.json | 旋钮效果无法从产物复核（可观测性缺口） | 预期=不落盘；实测=确认 |
| S-P2-3 | P2 | tests/ 无 B>1 编译→算子编译→genesim 全链路测试（快速子集 32 例中全链路 0 例） | tests/（EB-13 盘点） | `pytest --collect-only -k "batch or multi_request or preemption"` | 「绿了」不能读作端到端支持 | 预期=0 例；实测=0 例 |

## 五、修复点推荐（只推荐，不实施；优先级留给用户）

1. **sidecar 并发块（对应 S-P0-1，最高性价比）**：在 placement sidecar 版本 3 顶层加 `concurrency` 块（`num_request_slots/act_pool_slots/kv_pool_slots/block_table_slots/max_seq/slot_tokens`），并在 genesim `_load_compiler_placement`（`gene_sim_scheduler.py:575`）加严格核对（缺块或与配置矛盾即报错）。依据：R5 探针实测注入被静默忽略、加载点唯一、`contracts` 路线改动面大且引入 `_global_shape` 静默错配风险（`probes/spikes.md`）。  
2. **编译器并发参数暴露 CLI（对应 S-P1-2）**：给 `export_pp_placement.py` 增 `--num-request-slots/--act-pool-slots`（透传 `compile_llama2`），使 B_compile 可从命令行扫描。  
3. **自动封顶告警（对应 S-P2-1）**：`runtime/compile.py:541` 封顶发生时打 warning（观测性改动，不改行为）。  
4. **summary 回显（对应 S-P2-2）**：`src/main.py` 把内存 results 里的 configured/effective/max_observed_inflight 落盘 summary（字段已存在，只差写出）。  
5. **死旋钮处置（对应 S-P1-4）**：`prefill_decode_overlap/adaptive_chunking/comm_overlap/chunk_size_target_ms` 要么接入 `_execute_pipeline` 要么从 sim.yaml/DEFAULTS 移除——二选一，避免假支持形态继续累积。  
6. **全链路测试补位（对应 S-P2-3）**：补一条「B=4 编译→oplevel 精化→genesim 真仿真 completed=4」的集成测试（可复用本轮 probes 脚本逻辑；llama2 级可降级 tiny 模型）。  
7. **A 轴（张量 batch）是否立项**：S-P0-2 表明该义的多 batch 不存在。是否投入（contracts batch 维 + 算子编译 M 维 + 成本公式 B 项）属产品决策，留给用户。  

## 六、预测-实测对照表

　　预测全部来自冻结的 `meta/prereg.md`（§2–§9 与 §8 矩阵预期）；设计阶段数字只作预期参考列。不符项如实列出，禁止事后拟合。

| 判据 | 预注册预期 | 设计阶段预期参考〔参〕 | 本轮实测 | 判定 |
| --- | --- | --- | --- | --- |
| C-E1-KV | kv_bytes 与公式逐字节相等；≥4× 仅作展示参考 | kv_ratio=3.4000073〔参〕 | 三档逐字节相等；kv_ratio(B4/B1)=3.4000073；ΔKV=12×1,048,576+3×64 | 符合 |
| C-E1-W | 权重区 \|Δ\|≤1% | weight 不变〔参〕 | 三档 \|Δ\|=0 | 符合 |
| C-E1-SIDE | sidecar/IR sha 三档相同 | 相同〔参〕 | 相同（2f8e9191…/b4eee5fb…） | 符合 |
| C-E1-PRE | grep 命中全 0 + diff 空 | — | **命中 2 处（审计根目录名字面 "batch"）+ diff 空** | **不符（判读后实质断言成立，判读依据入 preflight.json）** |
| C-E1-CAP | 超容必须抛 ValueError | — | 显式档抛错；**自动档静默封顶（新发现 P2-1）** | 部分不符（比预期多一个静默形态） |
| C-E3-T | 放置链 T4/T1≤1.5 并发档；串行臂≥3.5 | 1.0335 / 4.0〔参〕 | 1.0335 / 4.000（各 3 次中位，极差 0） | 符合 |
| C-E3-ARM | 翻转来自放置而非成本口径 | 3.9947/3.996〔参〕 | 3.9947 / 3.9961 | 符合 |
| C-E3-PHYS | 加速比 ≤ min(请求数,DPU 数)；时长在界内 | 3.87〔参〕 | 3.870；2.0336 ∈ [0.1365, 7.8705] | 符合 |
| C-E4-G1 | microbatch=2 被配置校验拒绝 | 被拒绝〔参〕 | 拒绝（消息点名 execution_microbatch_size must be 1） | 符合 |
| C-E4-G2 | overlap 死旋钮（逐位相同） | 逐位相同〔参〕 | 五文件逐位相同 | 符合 |
| C-E4-C1 | ACT_POOL 1→4 激活区 4×、权重不变；sidecar 不随动 | 4×〔参〕 | 4.0×；权重不变；kv +192（块表自动跟随窗口池——预注册未列，作为观察记录） | 符合（+新观察） |
| C-E4-ECHO | genesim/编译器旋钮产物零回显 | — | summary 无 inflight 键（16 臂）；sidecar 零回显 | 符合 |
| C-E5-H | 32768/33088 相等 | 相等〔参〕 | 相等 | 符合 |
| C-E5-SW | 同工异形两组完全相同 | 67,108,864〔参〕 | 两组均 67,108,864 | 符合 |
| C-E5-PRED | predictor FileNotFoundError→降级 | FileNotFoundError〔参〕 | FileNotFoundError（栈已录） | 符合 |
| C-E1-PIPE | 编译四件套归一化一致；sim 侧有差异 | — | 一致；completed 1→4、tokens 795→2929、395.77→848.29s | 符合 |
| 设计 §4.3 第 3 步 | 管线臂走 pimir 精化档（含 FlagTree） | — | **oplevel（无 GPU，`run_full_pipeline.py:85-96` 自动降级）** | **不符（如实记录；算子编译链仍真实走过 oplevel 档）** |
| prereg §8 Q1/S5 预期 | 部分支持（并发参数不暴露 CLI） | — | 支持（判据只问「B>1 是否真跑通」；CLI 缺失由 Q5/S1 与 S-P1-2 承载） | 预期偏保守（结论按判据改） |

## 七、证据清单表（结论 → 产物 → 生成命令）

| # | 结论 | 产物（相对 ROOT） | 生成命令要点 |
| --- | --- | --- | --- |
| 1 | B 在编译边界被吞、skip 下 --max-requests 不生效 | experiments/E1/preflight/preflight.json | run_full_pipeline --max-requests {1,4} --skip-simulation + 归一化 diff |
| 2 | KV 区随 B 公式逐字节、权重区不变、sidecar 三档 sha 同 | experiments/E1/scan_b{1,2,4}/mem_plan.json、compare_b_scan.json、formula_check_b124.json | real_scale_b_scan.py {1,2,4} + compare_b_scan.py |
| 3 | 显式超容抛错 / 自动封顶静默 | experiments/E1/capacity_probe.json | capacity_probe.py |
| 4 | 正控：测量可检出差异 | experiments/E1/posctrl_result.json、pc2_result.json | export_pp_placement --num-stages {1,2}；run_full_pipeline --num-stages 2 --skip-simulation |
| 5 | 管线载体 B=4 端到端真跑通 | experiments/E1/pipeline_compare.json + 两个运行目录 | run_full_pipeline --max-requests {1,4}（全量） |
| 6 | 三臂 T4/T1 定档与放置翻转 | experiments/E1/chain/arm_summary.json、experiments/E3/e3_timeline_stats.json | refine oplevel + run.sh --config chain_* |
| 7 | 物理界过界 | experiments/E3/physical_sanity.json、flops_floor_check.json | e3_timeline_stats.py + flops 对账脚本内嵌 |
| 8 | B>1 数值正确（仅数值） | experiments/E2/e2_multi_request_tests.log | pytest test_multi_request_decode.py test_parallel_requests.py |
| 9 | 死旋钮/拒绝/缺失权重 | experiments/E4/worker_knob_readpoints.md、sim_*.log、env_knob_probe.json | chain_b4_{overlap_on,timeline_off,microbatch2,predictor} + env_knob_probe.py |
| 10 | 代价模型无 batch 项（手算+同工异形+PC5） | experiments/E5/ir_cost_probe.json、pc5_opcount_oneline.log | e5_ir_cost_probe.py |
| 11 | 跨仓接口对查 | experiments/E6/interface_table.md、static_hits.json | e6_static_scan.py |
| 12 | 全链路测试 0 例 | experiments/E7/test_inventory.md、collect_only.txt | pytest --collect-only -k … |
| 13 | sidecar 注入被静默忽略 | experiments/R5_probe/injection_result.json、probes/spikes.md | config_inj_b4.yaml 仿真对比 |

## 八、本审计自身可能错在哪

- **测量不灵敏**：对抗=PC1/PC2 正控（224/224 算子变化、sidecar sha 变化）证明 diff 工具链能检出已知必变项；任何「不变」结论都有正控引用。  
- **B 未传播误读**：预检轨先确认 B 的踪迹再解读；trace 层 B_sim（trace.num_requests=1/4、completed=1/4）与编译层 B_compile 分开报告，不混用。  
- **缓存污染**：各臂独立 results/pim_traces 目录；chain 重复组 3 次结果逐位相同（range=0），说明同配置读缓存与冷跑无差异——冷/热标注意义有限但已记录。  
- **比错文件**：编译期四件套是内存对象不落盘，diff 只对落盘产物（artifacts/ 四件套、mem_plan.json、sidecar/IR）；从未拿中间变量当产物。  
- **时间噪声**：性能数字全部来自仿真事件模型的 total_time_s（不含编译时间）；3 次中位+极差；墙钟只在同批内可比；GIL 上限形态（约 1.4×）已在解读纪律中预设——本轮并发结论来自事件模型定档而非墙钟倍数，不受此限影响。  
- **审计者偏差**：预注册判据先于实验冻结（sha256=1be83401…）；grep 门的字面误报按预注册纪律如实记「不符」而非改判据；判据原文零修改。  
- **单源风险**：每个关键数值至少两源（内存 plan 字节+公式对账；summary+timeline 事件；产物 sha+注入探针）。唯一单源结论是 installers 零命中（静态 grep 单源，但其断言只是「无代码」，风险低）。  
- **精化档位**：管线臂与等效链路都是 oplevel 档；pimir 档（真 GPU 算子执行）未覆盖——E5 的公式对拍与档位无关（纯 IR 层），影响面限于「带 kernel tile 的算子编译链」，已在 EB-8 偏差注记。  

## 九、待确认事项

| # | 事项 | 说明 |
| --- | --- | --- |
| 1 | 修复优先级排序 | 第五节七条推荐只排了性价比，P0/P1/P2 修复先后由用户定 |
| 2 | 是否升 round02 | S-P0-1/S-P0-2 修复后建议复审；是否开 round02 由用户定 |
| 3 | 是否提交 | 本轮一切改动保持未提交（含探针、文档）；探针是否回滚由用户定（回滚方式见 probes/spikes.md） |
| 4 | CLAUDE.md「禁止擅自新增功能」条款 | 草案见第十节附录；须用户批准后才写入仓 CLAUDE.md（本轮 CLAUDE.md 零改动） |
| 5 | 审计文档名 | 沿用需求原文 `review-multi-batch-20261124-round01.md`（日期早于实际执行日）；是否改名由用户定 |
| 6 | A 轴立项与否 | 张量 batch 维（S-P0-2）是否投入研发属产品决策 |
| 7 | 设计稿补全方式追认 | 设计稿 §4.7–§七由 base 候选稿补全（S2 被 429 打断）；是否认可或重跑 S2 合成由用户定（详见 implement 文档偏差 D1） |

## 十、附录：CLAUDE.md「禁止擅自新增功能」条款草案（R6，未经批准不写入）

　　动机：本轮审计已出现「机制在但没接线」的假支持形态（死旋钮、静默封顶、sidecar 字段被忽略），新增未经验证的功能会进一步扩大未验证面。

　　草案措辞：

> **禁止擅自新增功能**：任何超出当前需求文档明确范围的功能、参数、配置项、兼容分支与对外接口都不得加入；发现必须补的缺口，先写进需求/审计文档并请示，不得以「顺手」「以后会用」为由先行实现。适用范围覆盖代码、脚本、配置与文档；唯一例外是需求文档明确列出的最小原型探针，且必须可回滚、逐条记录改动文件与回滚方式。

　　验收方式：`git diff CLAUDE.md` 为空（本轮已满足）+ 本附录存在草案文本。


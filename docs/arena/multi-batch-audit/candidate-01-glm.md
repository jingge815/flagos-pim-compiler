# 技术设计文档：多 batch「真支持」证据级审计
> 文档编号：design-multi-batch-audit-20261125（arena 候选 glm，文件按流程约定固定为 candidate-01-glm.md）
> 创建日期：2026-11-25
> 关联需求文档：docs/request-multi-batch-audit-20261125.md（G0–G7、R1–R6、E1–E7）
> 关联项目：flagos-pim-compiler（审计主体与文档落点，@405a064）、genesim（被审计仓，@766e525）

## 一、设计概述

### 1.1 需求背景回顾

　　需求原文任务是「多 batch 真支持证据级审计。不加功能、不修问题——本轮只裁决 + 最小探针」：逐条确认多 batch 是否真的实现，每条要证据，不支持的记严重问题。三仓各有表面证据（编译器 Phase 1 窗口/泳道/混批层，genesim 多请求离散事件仿真与 FCFS 准入，调度套件旋钮），但机制是否打通、评估模型是否真建模 batch 维、旋钮是否真影响输出，从未被逐条以可复跑证据裁决。产出物 `docs/review-multi-batch-20261124-round01.md`（实测该前缀空闲）：7 子问题 × 各阶段结论矩阵、每格证据块、严重问题清单、修复点推荐。

### 1.2 设计目标

　　把 G1–G7 全部落成可复跑的实验证据：E1–E7 真实执行且产物落本轮专有根目录，每格结论三选一并按 A/B/C/D 四根 batch 轴分轴陈述；发现差距只做最小探针定位修复点并推荐一条，不实施修复。两仓代码只读，唯一写动作是产物落盘、可回滚探针与审计文档。

### 1.3 设计范围

- 包含：两仓只读审计、E1–E7 全部真实执行、结论矩阵与问题清单、最小探针（可回滚）、CLAUDE.md 条款草案（不写入）、成稿与反向验收自检。  
- 不包含：新增功能、修 bug、论文调研类 rider、调度套件提交、CEVA（不碰）、git commit（一切未提交）。

## 二、现状基线

　　为裁决「多 batch 是否真支持」：编译器侧已有请求槽/激活窗口/块表窗口与 KV 自动定容，genesim 侧已有多请求离散事件仿真；结构性缺失的是张量 batch 维穿链路——图输入恒 `[1,T]`、sidecar 无 batch 字段、genesim 微批硬门闩恒 1。B 目前唯一进入仿真的通道是 `trace.num_requests`（观测窗口截取），并发度真旋钮是 `max_inflight_requests`。以下事实均按 file:line 实测核对，是实验设计的直接依据。

　　全链路调用链与 B 的传播路径（`scripts/run_full_pipeline.py`）：

```
main() :2841
 ├─ step_a_model_ir      → artifacts/llama2_7b.ir                   (model_parser, :184-200)
 ├─ step_zero_pu_mapping → artifacts/…_plan.json                    (:415-434，可选)
 ├─ step_bcd_export      → scripts/export_pp_placement.py           (:1678-1691)
 │    └─ compile_llama2(model, strategy, prefill_seq_len=16, max_seq=64, hw, hardware)
 │        ← 不传 num_request_slots → 恒 1     export_pp_placement.py:192-195、:55-56
 │  ├─ 图导出 [1,T]（Dim("T") 仅符号化第 1 维）、decode batch=1   compile.py:426-438、:227
 │  └─ sidecar/placed.ir → …_placement.json、…_placed.ir         (:201-203)
 ├─ step_a2_refine_pimir → llama2_7b_pimir.ir、…_extensions.json (:324-396)
 └─ step_e_simulate → {stem}_pimir.yaml + traces/ + pim_traces_pimir/ + results_pimir/ (:2138-2222)
      └─ --max-requests 只写 trace.num_requests                  (:1892-1893、:2822-2824)
```

　　编译器侧关键事实：

- `compile_llama2` 的 batch 相邻参数 `num_request_slots=1/kv_pool_slots=None/num_parallel_slots=None/block_table_slots=None/act_pool_slots=None`（`runtime/compile.py:372-390`），主链调用不传（`export_pp_placement.py:192`）——窗口/槽池机制未接入主链。
- 窗口与槽池：`window_pool = act_pool_slots 或 PIM_ACT_POOL_SLOTS 或 8`，`parallel_slots = min(num_parallel_slots or 4, window_pool, num_request_slots)`（`compile.py:498-506`）；块表自动取 window_pool（`:507-508`）；KV 自动定容 `pool = min(num_request_slots×bpr+1, cap)`（`:542-545`，+1 为 null 块）；装不下静默收窄（`:536-541`）；放不下满长请求才抛 ValueError（`:546-552`）。
- KV 区字节两源：`kv_allocated_bytes = bt_slots×bt_bytes + pool_slots×slot_bytes`（`memory/kv_layout.py:107-108`）与 `DPUPlan` 的 `act_base−kv_base`（`mem_planner.py:569-575`）；三区与内核 tile 同占 MRAM，超容一律抛 ValueError（`mem_planner.py:470-484、525-530`）。
- sidecar 无并发字段：顶层 `version/…/operators` + `hw_budget/moe_config/…`，per-op 有 `kernel_tile_n/placed_mram_bytes/pimir_path` 等；算子编译请求恒 M=1（`placement_export.py:213-218`），B 路 trace 单 token（`_BPATH_TRACE_TOKENS=1`，`:259-262`）；grep batch/request/parallel/slot 零命中。
- 环境旋钮全在 worker 层：`PIM_KV_WATERMARK/PIM_KV_RETAIN/PIM_WIDTH_POLICY/PIM_WIDTH_COSTS/PIM_PARALLEL_SLOTS/PIM_ACT_POOL_SLOTS/PIM_KV_POOL_SLOTS` 只在 `backend/vllm_worker.py:164-245` 读取消费，不进 sidecar、不进 genesim。
- 成本公式与契约：`pim.matmul` 2MNK（`ir_cost.py:315、354`），`pim.paged_attn` 为 `4·tokens·hist·head_dim+5·tokens·hist`（`:366`），入口 `analyze_ir`（`:557`），oplevel 档纯 CPU（`refine_ir_with_flagtree.py:44-52、73-78`）。contracts 三结构体形状均为裸 tuple 无 batch 维（`contracts/pim_tensor_spec.py:29-43、68-82、122-139`，grep batch 零命中）。执行器每请求输入恒 `[1,len(ids)]`（`executor.py:451-453`）；窗口物化/泳道 `(slot_index,dpu_id)`/`plan_wave` FCFS/容量背压（`executor.py:273-292、295-299、382-384`）；`bind_plan` 只平移激活与块表基址，`mram_offset` 永不平移（`binding.py:39-60`）。
- 测试基线：快速子集 32 例；`test_parallel_requests.py` **不在** `-k` 命中内（E7 须宽收集）；`tests/assert_node_matches_ref.py` 实测 0 字节，对拍由 `test_parallel_requests.py`/`test_multi_request_decode.py`（token 级逐字一致）与 `test_executor_llama2_7b.py`（容差）承担。
- 工作区已存在他人当日生成的 `test-results/design-probe-multi-batch-20261125/`（同形探针产物，晚于需求定稿）——按 R1 只作线索、禁作证据，本审计产物落全新根目录。

　　genesim 侧关键事实：

- 微批硬门闩三处：`execution_microbatch_size != 1` 在 `config_loader.py:737-749`（log_err）、`gene_sim_scheduler.py:6788-6800`（NotImplementedError "cross-request tensor batching is not implemented"）、`predictor/dataset.py:1981-1988`（ValueError）三层拒绝；sim.yaml:33 显式 1。
- 主仿真 `_execute_pipeline`（`:6584`）：FCFS 连续准入受 `max_inflight_requests`（默认 128，`sim.yaml:30`）约束（`:8603-8626`）；请求 active 后必须跑完 `output_length` 个 forward，无抢占/水位（`:8232-8253`）；资源按 resource_key 互斥（`:8428-8455、8713-8715`）；PIM 容量按 `max_concurrent_requests` 线性放大（`:6816-6820`）——并发度是 genesim 真实的 B 项。
- `pipeline_record_timeline` 默认 False（`:6598`）且不在 sim.yaml/DEFAULTS，靠 `config.get` 就地默认；config_loader 对未知键静默接受（`config_loader.py:516-530`）——写进配置副本即生效；timeline 事件含 `request_index/request_id/forward_step/start_s/finish_s`（`:8561-8583、8349-8366`），无生命周期事件，请求级时间线取 `request_metrics.json`（`admission_time_s/finish_time_s`，`:9317-9354`）。
- `max_observed_inflight_requests` 只在内存 dict `scheduler_semantics`（`:9909-9921`），**不落盘**。
- 死旋钮候选：`comm_overlap`/`chunk_size_target_ms` 全仓无消费点（`:137-138`）；`prefill_decode_overlap`/`adaptive_chunking` 只被 legacy `schedule_batch`（仅测试调用）消费；旧键 `scheduler.batch_size` 静默迁移为 `max_inflight_requests` 并告警（`config_loader.py:395-411`）。
- ModelIR 符号项 `{constant, Tq, Tp, Tp+Tq, Tq(Tp+Tq)}` 无 batch（`model_ir.py:32-48、86`）；请求规模靠运行期 `runtime_query_tokens` 绑定（`:136-138`）。
- predictor 特征 14 项含 `log_group_count`/`log_effective_max_inflight_requests`/`log_execution_microbatch_size`（恒 1），无张量 batch 维（`dataset.py:83-98`）。
- 输出与 trace（`main.py:333-419`）：`summary.json`（`total_time_s`）、`request_metrics.json`、`stage_metrics.json`（bubble/overlap/underfill，`:8923-9029`）、`timeline.json`（仅记录时）；入口 `./run.sh --config <file>`；trace 生成 `run.sh --trace --synthetic --num_requests N --seed S`（`trace_generator.py:180-195`），`num_requests` 为观测窗口截取（`base_scheduler.py:116-117`、`trace_ir.py:255`）；编译缓存 `compile_signature`（`:3504-3533`）日志 `(N compiled, M reused)`（`:3758-3759`），重跑复用须区分冷/热。
- 跨仓接口：`PIM_COMPILER_ROOT` 探测（`scripts/refine_ir_with_flagtree.py:100-116`）；`pimir_trace.py:110、494-495` 与 `ir_cost` 正则口径一致要求；sidecar 经 `compiler_placement_file` 进入 scheduler（`:142-147`）。

## 三、总体设计

### 3.1 候选形态比较与总体路线

　　执行形态有三种可行方案，差异在「证据从哪条链路取」与「每格判据用哪个最便宜的工具裁决」：

| 维度 | 甲：单管线驱动 | 乙：双轨证据链（选定） | 丙：静态扫描+测试复跑 |
| --- | --- | --- | --- |
| E1 B 扫描载体 | 只用 `--max-requests` 跑管线 | 管线轨（传播证据）+ `compile_llama2` API 轨（机制证据） | 不跑 |
| KV 区字节可观测性 | 不可观测（三区不落盘、sidecar 无该字段） | API 轨直读 `kv_allocated_bytes` 与 `DPUPlan` 两源 | 不可观测 |
| E5 两把刀 | 载体缺失（管线不暴露 ir_cost 单点） | `analyze_ir` 直调 + 手写 trace 仿真对照 | 不跑 |
| 单次成本 | 每次全管线数十分钟 | 管线仅 2-3 次，其余秒到分钟级 | 分钟级 |
| 裁决力 | 只能证「B 被吞」，无法证机制是否存在 | 被吞（链路层）与存在（机制层）分别裁决 | 无实验证据 |
| 与需求冲突 | E1/E5 判据无法落数 | 无 | 违反 R3「全部真实执行」 |

　　选定乙：管线轨保真实链路保真度（真仿真 B=1 与 B>1 各至少一次），API 轨用与管线完全相同的代码路径（`compile_llama2` 即 `export_pp_placement.py:192` 的入口；genesim 直跑消费管线产物）保证两轨同源，按「先便宜后贵」压缩昂贵实验。甲落选因 E1 的 KV 判据与 E5 两把刀无处落数且最贵；丙落选因违反 R3。

　　四相位流程（顺序由信息依赖决定，CEVA 全程不碰；任务号见 6.2 DAG）：

```
Phase A 静态盘点（只读 ~1h）：T1 E6 静态扫描 ∥ T2 E7 测试盘点
Phase B 预注册（~0.5h）：T3 判据/预期入草稿 → 冻结 criteria-frozen.md
Phase C 实验执行（先便宜后贵 ~5h）：T4 E1-c 预检 → T5/T6 E1-a 真仿真 B∈{1,4}（各 90min 时间盒）
  ∥ T7 正控 ∥ T8 E1-b API 轨 ∥ T9 E2 对拍 ∥ T10 E3 时间线 ∥ T11 E4 旋钮 ∥ T12 E5 两把刀
  → T13 R5 三路探针（依赖差距发现）
Phase D 成稿与反向验收（~1.5h）：T14 矩阵+问题清单 → T15 反向验收自检；T16 R6 条款随时
```

　　七子问题与实验的映射（每格三选一，覆盖轴 A 算子内 batching / B 请求间并发 / C 流水 micro-batch / D 权重复用）：

| 子问题 | 主证据 | 辅证据 |
| --- | --- | --- |
| G1 全链路打通 | E1-a b∈{1,4} 逐产物 diff + E1-c 踪迹表 | E6 接口对查表 |
| G2 评估模型收益/代价 | E3 T4/T1 定档+重叠系数、stage_metrics bubble | E5 同工异形、E4 死旋钮 |
| G3 优化真做了吗 | E1-b 权重区不变+窗口机制、E3 并发档位 | E7 逐测试分类 |
| G4 KV/内存/排布/算子编译器多 batch 支持 | E1-b KV 区随 B+容量探针、E1-a 产物恒 B=1 | E6 contracts/sidecar 对查 |
| G5 genesim 分 batch 评估与瓶颈 | E3 时间线+stage_metrics、E5 物理界 | E4 旋钮有效性 |
| G6 代价模型含 batch 项 | E5 手算对拍+同工异形三层 | E6 ModelIR 符号维表 |
| G7 三仓同步与单 batch 硬编码 | E6 三仓 grep+三处微批门闩、E4 跨仓断链 | E7 缺「B>1 全链路测试」空缺 |

### 3.2 与现有逻辑的衔接

　　审计不改变运行时行为，接入点全是既有产物与入口的「读取侧/副本侧」。管线轨用 `run_full_pipeline.py` 的 `--log-dir`/`--run-name`（`:2809-2830`）隔离产物，`--max-requests`（`:2822-2824`）是唯一 B 旋钮，`--skip-simulation`（`:2918-2927`）供快速档；API 轨 harness 复用 `test_multi_request_decode.py:33-39` 夹具与 `:75-84` 的 `_compile` 模式（同一 `compile_llama2` 路径），直读 `compiled.kv_specs[*]` 与 `compiled.mem_plans[*]`；genesim 直跑一律「复制配置→编辑副本→`./run.sh --config <副本>`→独立 results_dir」，`conf/sim.yaml` 与源码零改动。

### 3.3 模块划分与职责边界

- 四类工作产物：审计根目录（harness+产物）、审计文档、探针扰动记录、条款草案；harness 复用管线轨产物（T10-T12 用 T5/T6 的 IR/sidecar/trace），报告依赖全部实验，探针依赖差距发现。
- 边界：不新增仓内脚本——harness 全放 `test-results/audit-multibatch-round01/harness/`（gitignored，可整目录回滚）；`docs/review-multi-batch-20261124-round01.md` 是唯一新增仓内文件。
- 职责互斥：KV 字节判据只由 E1-b 落数、E1-a 只裁决传播断链；旋钮有效性只归 E4、E3 只做并发档位；「测试通过」只进 E7 分类，永不充当矩阵格结论。

## 四、模块详细设计

　　整体是一个纯审计流程：R1 基线为凭据、R2 矩阵为载体、E1–E7 为证据源、R5 探针为差距定位器、R6 为边缘 rider。数据流单向：静态实验（E6/E7）喂实验设计，预注册冻结喂全部实验，实验产物喂矩阵与问题清单，探针观察喂修复点推荐。以下功能点按执行顺序展开，每条给出命令、判据与产物路径。

### 4.1 可复核性基线登记（R1）

　　审计凭据是「除审计者外他人也能证明结果对」，第一个产物即报告第一节。基线材料分散（哈希在 flow-state、paths 输出临时跑），一次性钉进报告并登记专有根目录 `test-results/audit-multibatch-round01/`（gitignored），子目录 `00-baseline/ e1..e7/ probe/ harness/`。登记命令：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
git rev-parse HEAD; git -C ../genesim rev-parse HEAD          # 405a064… / 766e525…
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python -c "from genesim_bridge.paths import describe; print(describe())" > 00-baseline/paths_describe.txt
cd ../genesim && PIM_COMPILER_ROOT= uv run python -c \
  "import sys; sys.path.insert(0,'scripts'); from refine_ir_with_flagtree import _discover_bridge_root; print(_discover_bridge_root())" \
  > ../flagos-pim-compiler/00-baseline/pim_compiler_root.txt   # genesim 侧实际生效的编译器根
```

　　证据协议写死进报告：证据只取本轮一手材料（`design-probe-multi-batch-20261125/`、`.pytest-tmp-*` 等 8 个历史目录与共享 `results/`、`traces/` 禁读禁引）；证据块含「命令+输出摘录+file:line+diff 路径」四件、格格自足；重放命令含 source 可独立执行，diff 产物是唯一真源。判据冻结：Phase B 末复制判据草稿为 `00-baseline/criteria-frozen.md`，Phase D 校验报告判据节与其字节一致，不一致即审计失败。

### 4.2 B 扫描差分三轨（E1，R3）

　　E1 裁决「权重复用」（权重区不随 B）与「KV 管理」（KV 区随 B）两判据，并确认 B 是否穿到产物。管线无编译侧 B 参数、三区不落盘、sidecar 无并发字段，故拆三轨：预检轨确认 B 去向，管线轨裁决传播断链，API 轨裁决编译机制是否存在。

　　**E1-c 起飞前预检（先跑）**：快速档产 b=4 产物再 grep：

```bash
AUDIT=test-results/audit-multibatch-round01
source "$(python3 -c 'import json; print(json.load(open("paths.json"))["pytorch_env_script"])')"
python scripts/run_full_pipeline.py --max-requests 4 --skip-simulation \
  --run-name mb01pre --log-dir $AUDIT/e1/pipeline
R=$AUDIT/e1/pipeline/llama2_7b_tp2_pp4_mb01pre
for f in artifacts/llama2_7b_tp2_pp4_placement.json artifacts/llama2_7b_pimir.ir \
         artifacts/llama2_7b_tp2_pp4_placed.ir; do
  grep -ciE "num_request|batch|max_inflight|parallel_slots" $R/$f; done   # 预期 0 0 0
grep -n "num_requests" $R/*_pimir.yaml; grep -c "request" $R/traces/*.trace  # 预期命中
```

　　三处编译产物零命中、trace/仿真配置命中即证实「B 在编译边界被吞，只活在 trace/仿真配置」，断点 `run_full_pipeline.py:1892-1893`、`export_pp_placement.py:192-195`；皆无则先定位吞点。

　　**E1-a 管线轨真仿真（时间盒各 90 分钟）**：B=1 与 B>1 各至少一次真仿真：

```bash
python scripts/run_full_pipeline.py --max-requests 1 --run-name mb01b1 --log-dir $AUDIT/e1/pipeline
python scripts/run_full_pipeline.py --max-requests 4 --run-name mb01b4 --log-dir $AUDIT/e1/pipeline
python scripts/run_full_pipeline.py --num-stages 2 --skip-simulation --run-name mb01ctl --log-dir $AUDIT/e1/pipeline  # 正控
```

　　diff 只取落盘产物：`*_placement.json/_placed.ir/_pimir.ir/_extensions.json`、`*_pimir.yaml`、`traces/*.trace`、`results_pimir/summary.json`。`norm_json.py` 归一化：排序键、run 目录绝对路径换 `RUNDIR`、剥时间戳/随机 ID（存 `e1/normalize.md`）。预注册预期：前四个编译产物归一化后逐字节一致（B 不进编译）；`trace.num_requests`、trace 条数、summary 的 `completed_requests/total_time_s` 有差异；正控 `--num-stages 2` 的 sidecar diff 必须非空，否则先修测量再裁决。

　　**E1-b 编译 API 轨（`harness/e1_mem_scan.py`）**：tiny 夹具与测试同源（`test_multi_request_decode.py:33-39`），MAX_SEQ=512 使 `blocks_per_request=32`、槽池增长粒度清晰：

```python
MODEL_KWARGS = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=4, vocab_size=128)  # 同 tests 夹具
hw = HwBudget(mram_bytes=1 << 28, align=64, sys_reserve_bytes=1 << 20)
for b in (1, 2, 4):
    compiled = compile_llama2(model, strategy, prefill_seq_len=64, max_seq=512,
                              hw=hw, hardware=hardware, num_request_slots=b)
    for dpu_id, plan in compiled.mem_plans.items():
        spec = compiled.kv_specs[dpu_id]
        rows.append(dict(b=b, dpu=dpu_id,
                         weight_bytes=plan.kv_base,        # 权重区 [0, kv_base)
                         kv_bytes=spec.kv_allocated_bytes, # 源一 KVRegionSpec
                         kv_cross=plan.act_base-plan.kv_base, # 源二 DPUPlan
                         act_bytes=plan.total-plan.act_base,
                         pool_slots=spec.pool_slots,
                         bt_slots=spec.block_table_slots,
                         num_parallel_slots=compiled.num_parallel_slots,
                         total=plan.total))
```

　　预注册判据（写入冻结副本后才跑）：其一，KV 区随 B 增长且满足 `kv_bytes(b) = bt_slots×bt_bytes + min(b×32+1, cap)×slot_bytes`（`compile.py:542-545`），b=4/b=1 理论 ≈3.9×，粗判据 ≥4× 以「+1 null 块」按请求粒度解释；两源一致（`kv_allocated_bytes` == `act_base−kv_base`）；权重区三档相同（|Δ|≤1% 视为不变）；三区守恒且 total ≤ mram。其二，容量探针：`num_request_slots=4096`+`mram_bytes=1<<20` 必须抛 ValueError（`compile.py:546-552` 或 `mem_planner.py:525-530`）——不抛即「超容被静默接受」假支持。其三，记录 `window_pool/num_parallel_slots` 是否被 `:536-541` 无告警压缩。时间盒允许时加真 7B 单变量编译（换 `llama2_7b_model_dir()`、b∈{1,4}），超盒标注「降级」。

### 4.3 数值对拍（E2，R3）

　　需求原文指定的 `tests/assert_node_matches_ref.py` 是 0 字节空文件，等效对拍落到实际承担该职能的既有测试：

```bash
python -m pytest tests/test_parallel_requests.py tests/test_multi_request_decode.py -v \
  2>&1 | tee $AUDIT/e2/oracle.log
```

　　记录三件事：每用例断言什么（如 `test_four_requests_match_single_runs`：4 请求同 wave token 与单跑逐字一致，`test_parallel_requests.py:94`）；dtype 与容差（token 级相等，fp16 图）；失败所属合并路径。此证据只归属「数值正确」，不外溢为并发/性能结论。范围限制如实记录：这是执行器层 B>1 对拍，不是全链路对拍——后者当前不存在，空缺本身进 E7 与 G1 格；7B 级按时间盒自定（见待确认事项 1）。

### 4.4 并发定档（E3，R3）

　　E3 裁决 b=4 是真并发/流水还是被串行化。timeline 默认关闭且不在 DEFAULTS，须写进配置副本（未知键静默接受，`config_loader.py:516-530`）：

```bash
python $AUDIT/harness/e3_enable_timeline.py <b1_dir> <b4_dir>
# 复制运行配置 + scheduler.pipeline_record_timeline: true
# + results_dir 指 $AUDIT/e3/results_{b1,b4}_<i>/ + pim_traces 指回原目录（缓存复用）
cd ../genesim
for i in 1 2 3; do ./run.sh --config $AUDIT/e3/b4_tl.yaml; ./run.sh --config $AUDIT/e3/b1_tl.yaml; done
python $AUDIT/harness/e3_stats.py > $AUDIT/e3/stats.md
```

　　`e3_stats.py` 预注册判据：T1/T4 取 `total_time_s` 三次中位并报极差；T4/T1 ≥ 3.5 判实质串行、≤ 1.5 判实质并发/流水，中间报重叠系数——对 timeline 的 compute+transfer 事件按 `[start_s, finish_s)` 扫描线，系数 = ≥2 个不同 `request_index` active 的时间并集占比；双源：`request_metrics.json` 的 `admission..finish` 区间独立算一遍，不一致记入证据块。`max_observed_inflight_requests` 不落盘（`:9909-9921` 仅内存），在飞数由 request_metrics 区间重构——「应有工件缺失」按缺件推断记反向证据。预期：执行器 GIL 上限 ~1.4×（`docs/executor-parallel-bottleneck-20261102.md`）不适用于纯代价仿真，预期落并发或中间档；不符按对照表显式记录，不得事后拟合。

### 4.5 旋钮有效性（E4，R3）

　　E4 裁决「编排/运行时设置是否真影响 genesim 输出」，分两层先正控；改动全落配置副本，`conf/sim.yaml` 与源码零改动。

　　层一（`e4_make_configs.py` 生成副本、`./run.sh --config` 逐个跑、diff 落 `e4/`）：正控 b1 vs b4 已证 diff 会动。旋钮清单与预注册预期：

| 旋钮（副本键） | 取值 | 预注册预期 | 判据 |
| --- | --- | --- | --- |
| `max_inflight_requests` | 128→2→1 | 变（准入被压） | summary/request_metrics diff 非空 = 活旋钮 |
| `max_inflight_requests` | 0 与 -1 | 报错或静默接受（记录） | 静默且输出不变 = 死旋钮证据 |
| `execution_microbatch_size` | 4 | 硬门闩抛错 | 抛错即 G7 证据（`config_loader.py:737-749`） |
| `prefill_decode_overlap` 等 4 键 | true↔false / 1↔100 | 输出不变 | 正控背书下零 diff = 死旋钮 = 严重问题 |
| `scheduler.batch_size`（旧键） | 2 | 迁移为 max_inflight 并告警 | 输出变化+日志回显（`config_loader.py:395-411`） |

　　每档记录旋钮值是否在任一产物/日志回显（grep 配置副本、genesim.log、summary），回显缺失是旁证。层二（编译器旋钮跨仓传播）：

```bash
PIM_KV_WATERMARK=9999 PIM_KV_RETAIN=1 PIM_WIDTH_POLICY=cost_aware PIM_WIDTH_COSTS="1:100,4:1" \
  PIM_PARALLEL_SLOTS=8 PIM_ACT_POOL_SLOTS=3 PIM_KV_POOL_SLOTS=64 \
  python scripts/run_full_pipeline.py --skip-simulation --run-name mb01knob --log-dir $AUDIT/e4
```

　　预注册预期：编译产物与 b1 基线归一化后一致（前四者纯 worker 层、后三者只改内存蓝图不进 sidecar，`backend/vllm_worker.py:164-245` 背书），grep 产物确认旋钮零回显——「设置被编译器/模拟器定死」即 G7 实质，证实后记严重问题。层二正控复用 E1-a 的 `mb01ctl`。

### 4.6 代价模型两把刀（E5，R3）

　　E5 裁决「代价模型是否真含 batch 项」，两把刀都是合成小算例、纯 CPU 秒级；异常追到系数 file:line 为止，不许以「模型就是这样」收场。

　　第一刀手算对拍（`e5_ir_cost_probe.py`）：构造已知形状 IR 直调 `analyze_ir`（`ir_cost.py:557`）与手算逐位对账——`pim.matmul [128,4096]x[4096,4096]` 期望 `2×128×4096×4096`（系数 `:354`）；`pim.paged_attn` tokens=8、hist=512、head_dim=128 期望 `4·8·512·128+5·8·512`（`:366`）；逐元素算子按 `_tensor_numel` 计。输出四列：手算值/实测值/偏差/系数 file:line。

　　同工异形三层各做一次：ir_cost 层——`4×[32,K]x[K,N]` 与 `1×[128,K]x[K,N]` 两组 IR flops 总和完全相等（2MNK 对 M 线性、无每请求开销项）即「batch 维未被建模」的直接证据；ModelIR 层——符号项 `{constant, Tq, Tp, Tp+Tq, Tq(Tp+Tq)}` 无 batch（`model_ir.py:32-48`），对 placed IR 的 `flops_coeffs` 逐算子 grep 佐证；simulator 层——手写两条总 token 相同的 trace（4×(input=T/4, output=1) vs 1×(input=T, output=1)，格式按 `tests/sim/test_trace_ir.py` round-trip 契约），复用 b1 的 IR/sidecar/pim_traces 只换 `trace.path` 与 results_dir 跑两组：总时长完全相同 = 仿真层也未建模；差异只是 ≈4× 纯乘子、无等待/竞争项 = 判「线性外推式假支持」记严重问题。predictor 层只做特征表核对（14 项无张量 batch 维，`dataset.py:83-98`）。

　　物理界 sanity（预注册弱界为默认）：`T4 ≥ max(单请求时长)` 且加速比 `T1/T4 ≤ min(请求数, DPU 并行资源数)`；ΣFLOPs 对账两源（`analyze_ir` 按 token 展开之和 vs `op_type_metrics.json` 汇总），越界即模型错。conf 能派生单值峰值则加验 `ΣFLOPs/峰值 ≤ total_time_s`，否则按弱界执行并注明。

### 4.7 静态扫描与跨仓接口对查（E6，R3）

　　E6 最便宜、也是 E1–E5 探针设计的输入；三仓 grep（installers 只浅扫 FlagTree/FlagGems 的 PIM pass）：

```bash
PAT="batch_size *= *1|bs *= *1|B *= *1|batch *= *1|microbatch|num_requests|max_inflight|request_slot|parallel_slot"
grep -rniE "$PAT" --include="*.py" runtime/ graph/ comm/ memory/ backend/ contracts/ genesim_bridge/ scripts/ | tee $AUDIT/e6/compiler.txt
grep -rniE "$PAT" --include="*.py" ../genesim/src ../genesim/scripts ../genesim/conf | tee $AUDIT/e6/genesim.txt
grep -rni "batch" ../flagOS-installers/FlagTree --include="*.py" --include="*.cc" | tee $AUDIT/e6/installers.txt
```

　　命中逐条分类：真单 batch 硬编码（三处微批门闩、`_BPATH_TRACE_TOKENS=1`、M=1 编译请求）／无害同名词（DMA 合批、GNN mini-batch、`OpCompileRequest`）。跨仓接口两侧对查表（G7 实质），每行两侧各查「batch 维是否存在、是否被单值假设、两侧是否一致」：contracts 与 node.meta（无）↔ sidecar JSON（无并发字段）↔ ModelIR（Tq/Tp）↔ sim config scheduler.*（并发键只在 genesim 侧）↔ trace JSON 请求字段（只在 genesim 侧）↔ paths.json 12 键（无）；不一致即静默错配风险。

### 4.8 测试覆盖盘点（E7，R3）

　　E7 防「绿了」被读超额：收集两路合并：`pytest --collect-only -q` 全量 + 名称 grep `batch|request|parallel|wave|preempt|inflight|microbatch|slot`（`-k` 实测漏掉 `test_parallel_requests.py`）。每测试一行三元组（分类，实际断言什么，层级）：B>1 全链路（预期空缺，空缺进 G1/G7 格）／单模块函数级／无关（如 DMA 合批）。genesim 侧同法盘点（映射 `run.sh:190-229`），重点登记 `test_pipeline_execution.py` 多请求用例与 `test_scheduler.py:666` 缓存复用。产物 `e7/inventory.md`。

### 4.9 结论矩阵与问题清单（R2/R4）

　　矩阵为交付物主体：7 子问题 × 7 链路阶段（S1 图编译、S2 内存三区与 KV、S3 算子编译与 sidecar、S4 编排器/执行器、S5 genesim 仿真与调度、S6 成本与 predictor、S7 测试与三仓同步）共 49 格。每格：三选一结论 + 覆盖轴（A/B/C/D）+ 证据块编号 + 断点 file:line；不相交的格子填「不适用+一行理由」，行结论取最弱档。「代码里有机制但链路没接」不是支持——裁决规则的本意。

　　严重问题清单按 P0（阻断老板结论）/P1（部分断链）/P2（卫生类）分级，每条附最小复现步骤与断点 file:line；高价值形态是假支持（旋钮不穿链路、无效 plan 静默接受、测试只覆盖函数级、`max_observed_inflight_requests` 不落盘类「应有工件缺失」）。附三张表：预测-实测对照（不符必须显式记录）、证据清单（结论→产物→命令）、「本审计自身可能错在哪」（测量不灵敏→正控；B 未传播→预检轨；缓存污染→冷/热标注；比错文件→只 diff 落盘产物；时间噪声→中位+极差）。修复点推荐只推荐不实施。

### 4.10 三路最小探针（R5）

　　对「batch 维穿链路走哪条路」做三个最便宜的单变量扰动探针，一次探一条路，观察后推荐一条。不动仓内源码与 conf：扰动对象是审计根目录内的产物/配置副本，回滚统一为「删除或还原副本」，逐文件记录进 `probe/journal.md`（文件/目的/扰动/回滚命令）。

　　探针一（sidecar 路）：复制 b4 的 sidecar 加 `"num_requests": 4`，配置副本 `compiler_placement_file` 指向它、results_dir 指新目录，只重跑 genesim 不重编译——genesim 只读白名单字段，预期静默忽略，静默即该路「无原生接收点」。探针二（sim config 路）：副本加 `scheduler.batch_size: 4` 观察迁移/静默（`config_loader.py:395-411、516-530`），与 `execution_microbatch_size=4` 抛错并为一处观察——该路「有接收点但被硬门闩锁死」。探针三（contracts 路）：仅当一/二都无移动时执行，「若加 batch 维需动哪些字段」影响清单（纯读码+一次编译，不改真源）。推荐格式：一句基于观察的结论 + 依据 file:line。

### 4.11 CLAUDE.md 条款草案（R6）

　　现有 CLAUDE.md 有代码量六条硬约束但无禁加功能条款。本轮只起草放审计文档附录，CLAUDE.md 零改动（验收：`git status` 未修改）。草案要点：排在「控制代码量」节内与「先搜索再写」并列，覆盖动机（AI 辅助开发最易擅自扩面）与适用范围（含测试、脚本、文档；例外须明示授权），给正例（发现缺失能力先记录，等需求明确再实现）。

## 五、改动汇总

　　本设计对两个仓只读：flagos-pim-compiler 新增审计文档（唯一仓内新文件）与 test-results 下的审计产物树（harness 脚本与探针副本，gitignored 不入库）；genesim 仓零文件改动（一切 genesim 侧动作只消费审计根目录里的配置副本）。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
| --- | --- | --- | --- | --- |
| `docs/review-multi-batch-20261124-round01.md` | 新增 | 交付物：基线节、7×7 矩阵、证据块、问题清单、推荐、三表 | 只新增 | P0 |
| `test-results/audit-multibatch-round01/harness/*.py` | 新增（不入库） | norm_json / e1_mem_scan / e3_enable_timeline / e3_stats / e4_make_configs / e5_ir_cost_probe 等 | 仅审计根目录 | P0 |
| `test-results/audit-multibatch-round01/{e1..e7,probe,00-baseline}/` | 新增（不入库） | 实验产物、criteria-frozen.md、探针副本与 journal | 仅审计根目录 | P0 |
| `CLAUDE.md` | 不改动 | 条款草案只进审计文档附录 | 零 | P2 |

　　探针扰动全部发生在上表第三行目录内，两仓源码、contracts/、conf/sim.yaml、paths.json 零改动；产物按 .gitignore 不提交。

### 5.2 新增/修改的数据结构

　　无仓内数据结构变更。审计自有结构两个：证据块（命令/输出摘录/file:line/diff 路径四字段）与判据预注册表（格位、判据表达式、预期值、理由、冻结时间戳），只在审计文档与 criteria-frozen.md 中；`e1_mem_scan` 行结构见 4.2（十字段，两源 `kv_bytes`==`kv_cross` 才采信）。

### 5.3 接口变更

　　无。contracts 字段、sidecar 字段、sim config 键、paths.json 键零变更；探针若观察到「某接口应加 batch 维」，只进修复点推荐，不实施。

## 六、实施计划

### 6.1 阶段划分与依赖

　　四相位按信息依赖（A 静态→B 预注册→C 实验→D 成稿），重实验设时间盒：E1-a 真仿真各 90 分钟，超盒降级并显式标注「降级」。全程预估 8-10 小时；CEVA 零触碰。

### 6.2 任务拆分与并行化分析

　　任务单元清单（文件/函数粒度）与依赖 DAG：

| 任务 | 内容 | 依赖 | 可并行 |
| --- | --- | --- | --- |
| T0 | R1 基线登记 + 报告骨架 + 审计根目录 | — | — |
| T1 | E6 三仓 grep + 接口对查表 | T0 | ∥T2 |
| T2 | E7 测试盘点（两仓收集） | T0 | ∥T1 |
| T3 | 预注册：判据/预期/理由入草稿，冻结 criteria-frozen.md | T1,T2 | — |
| T4 | E1-c 预检（--skip-simulation b4 + grep 表） | T3 | — |
| T5/T6 | E1-a 真仿真 b1、b4（各 90min 时间盒） | T4 | 两者串行（共享缓存与机器负载） |
| T7 | E1-a 正控（--num-stages 2 快速档） | T4 | ∥T8/T9 |
| T8 | E1-b API 轨三区扫描 + 超容探针（纯 CPU） | T3 | ∥T7/T9 |
| T9 | E2 对拍测试复跑留证 | T3 | ∥T7/T8 |
| T10 | E3 timeline 注入重跑 ×3×2 + 定档统计 | T5,T6 | — |
| T11 | E4 两层旋钮（层一依赖 T6；层二独立） | T5,T6 | 层二∥T10 |
| T12 | E5 两把刀 + 物理界 | T3 | ∥T9-T11（复用 T5 产物） |
| T13 | R5 三路探针 + journal | T10-T12 | — |
| T14 | 矩阵填格 + 问题清单 + 三张表 | T8-T13 | — |
| T15 | 反向验收自检 + E1/E5 重放抽查 | T14 | — |
| T16 | R6 条款草案 | T0 | 随时 |

### 6.3 每阶段的回归门槛

　　Phase A/B 末与 Phase C 每个重实验（T5/T6/T10）后：快速子集 `python -m pytest tests/ -q -k "batch or multi_request or preemption"` 与 genesim `./run.sh --test pipeline_execution / scheduler / config_loader / trace_ir / trace_generator` 全绿（基线 32 passed），防扰动外溢。Phase D 收尾再跑 + `git status` 确认除审计文档外零改动、无 commit。

## 七、验证与测试方案

　　验证三层：harness 自检（单元层）、两仓回归与自检（集成层，环境未破坏）、文档门禁与重放抽查（验收层，证据可复跑）。

### 7.1 单元测试清单

- `norm_json.py`：含时间戳/绝对路径/键序差异的两样例归一化后 diff 为空、剥掉真实差异后非空（正控式自检）。
- `e1_mem_scan.py`：先跑 `num_request_slots=1` 断言 `pool_slots == min(33, cap)` 且 `kv_bytes == kv_cross`，不满足先修脚本再采数。
- `e5_ir_cost_probe.py`：手算与实测偏差 0（相对误差 <1e-9）；paged_attn 的 hist 由块表长度×槽长推导。
- `e3_stats.py`：对构造的全串行/全并行两条时间线，T4/T1 与重叠系数必须分别落 ≥3.5 与 ≤1.5 档。

### 7.2 集成验证

- 环境未破坏门：source PyTorch 环境后 `python -m pytest tests/ -q -k "batch or multi_request or preemption"` 保持 32 passed 不新增失败（MoE 既有失败不在本子集，按 sched-suite 注记对照）。
- genesim 自检：`./run.sh --test pipeline_execution`（48）/ `scheduler`（17）/ `config_loader`（39）/ `trace_ir`（34）/ `trace_generator`（1）全过；`sim` 全量只跑一次。
- 快速端到端：E1-a 已含 B=1 与 B>1 各至少一次真仿真；`--skip-simulation` 只用于预检/正控/层二（实测：跑到 sidecar 并 `validate_sidecar_contract(strict_pimir=True)` 返回，`run_full_pipeline.py:2918-2927`）。
- 计时卫生：性能数字不含编译时间；每组 ≥3 次中位并报极差；种子固定（`--seed 0`）；冷/热按 `(N compiled, M reused)` 标注；墙钟只同批可比。

### 7.3 验收标准

- 文档门禁：`docs/review-multi-batch-20261124-round01.md` 存在且含 7×7 矩阵、每格证据块、问题清单、推荐、三表与「可能错在哪」节。
- 证据可复跑：每条实验命令可重跑且结果一致；收尾抽查 E1 diff 与 E5 手算各一次（粘贴命令执行，比对证据数值）。
- 判据冻结可查：报告判据节与 `00-baseline/criteria-frozen.md` diff 为空。
- 反向验收（任一不满足即审计失败重做）：结论全绿时每格必须附 diff 产物；任一「无差异/不变」结论无正控背书即失败；任抽一格重放可独立复现该格证据；判据未预注册或冻结后被修改即失败。
- 边界守卫：两仓无新 commit；CLAUDE.md 未修改；CEVA 零触碰；历史目录产物未充当证据。

## 八、对需求文档的修正记录

1. 需求 R3 写「另有 request_metrics.json 与 summary 的 max_observed_inflight_requests」——实测该键只在内存 dict `scheduler_semantics`（`gene_sim_scheduler.py:9909-9921`），summary 不含它、不落盘。E3 在飞数改由 request_metrics 的 admission/finish 区间重构，并作缺件推断反向证据。
2. 需求以 `-k "batch or multi_request or preemption"` 32 例作测试基线——实测 `test_parallel_requests.py` 不在命中内（用例名不含这三词）。E7 改全量 collect + 名称 grep 并集；E2 仍可用但须显式点名文件。
3. 需求 §3.2 以 NumpyBackend GIL 上限 ~1.4× 作 E3 预期参考——保留参考地位，注明口径是编译器执行器（单进程线程池），genesim 纯代价仿真不共享该上限；E3 预期独立预注册，不混用。
4. 工作区存在他人当日生成的 `test-results/design-probe-multi-batch-20261125/`（晚于需求定稿）——按 R1「只取一手材料」登记为禁读对象，本设计产物落全新根目录。

## 九、待确认事项

1. E2 是否加跑 7B 级对拍（`test_executor_llama2_7b.py` 等 slow 用例）：默认只跑 token 级 tiny 对拍，7B 级按时间盒自定，降级显式标注（沿用需求待确认 7）。
2. E1-b 的 tiny 代表性：机制判据走同一 `compile_llama2` 路径结论可迁移；7B 数值幅度是否加测按盒决定（需求「或等效链路」已预留）。
3. E5 物理界峰值：conf 派生不出单值峰值时按预注册弱界执行并注明。
4. 修复优先级、升 round02、commit（含探针回滚）：留用户裁决，审计只推荐。
5. CLAUDE.md 条款措辞：用户批准后才写入（本轮零改动）。

### 方案取舍

　　考虑过三套形态：单管线驱动被否——内存三区不落盘且 sidecar 无并发字段，E1 的 KV/权重判据与 E5 两把刀无处落数，数十分钟每次的成本拖爆 B 扫描乘中位数；纯静态+测试复跑被否——违反 R3「全部真实执行」与 diff 背书。选定双轨证据链：管线轨保真实链路保真度，API 轨走同一条 `compile_llama2` 路径做单变量扫描，两轨同源使「链路没接」与「机制是否存在」分开裁决。genesim 统一「复制配置改副本 + ./run.sh --config」，零仓内改动、探针可回滚。

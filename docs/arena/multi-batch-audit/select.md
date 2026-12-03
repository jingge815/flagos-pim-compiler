# 设计裁判选型报告：多 batch「真支持」证据级审计
> 文档编号：select-multi-batch-audit-20261125  
> 创建日期：2026-11-25  
> 裁判对象：docs/arena/multi-batch-audit/candidate-01-glm.md、candidate-02-deepseek.md  
> 需求基准：docs/request-multi-batch-audit-20261125.md（G0–G7、R1–R6、E1–E7、反向验收）  
> 裁判方法：全文阅读两候选与需求文档，对关键设计结论做真实代码抽查（file:line 级共 21 组，见附录 A），评分全部基于文档内容与抽查结果，不凭印象。

## 一、评分表

| 标准 | candidate-01-glm | candidate-02-deepseek |
| --- | --- | --- |
| 1. 核心目标覆盖 | 5 | 5 |
| 2. 与真实代码契合 | 5 | 5 |
| 3. 可实施性 | 4 | 5 |
| 4. 风险与回退 | 5 | 5 |
| 5. 验证方案 | 4 | 5 |
| **总分** | **23** | **25** |

逐项理由（一句话，均有附录 A 抽查背书）：

1. **核心目标覆盖**。glm=5：G0–G7/R1–R6/E1–E7 逐条落位，直接采用需求点名的 `run_full_pipeline` 做 B=1/B>1 各一次真仿真，双轨设计补齐了「三区不落盘、sidecar 无并发字段」导致的 E1 KV/权重判据落点缺失，rider 与反向验收齐备。deepseek=5：需求覆盖对照表把 G/R 逐条映射到章节与证据位置，双层 B 映射（`B_compile=num_request_slots` 与 `B_sim=trace请求数+max_inflight`）比单一 B 更贴合「多 batch」的裁决对象，E1–E7 与两条 rider 全部有落点且走需求明确允许的等效链路。
2. **与真实代码契合**。glm=5：抽查 15+ 处 file:line 全部属实，含 `compile_llama2` 的槽池关键字参数与 `CompiledModel.kv_specs/mem_plans` 字段（其 E1-b API 轨 harness 可直接落地），`-k` 漏收 `test_parallel_requests.py` 的修正经用例名逐一核实。deepseek=5：抽查 20+ 处全部属实，且设计阶段实测数字与磁盘产物逐字节一致（`compare_b_scan.json` 的 kv_ratio=3.4000073、ΔKV=12,583,104、sidecar/placed IR sha 相同；`ir_cost_probe.json` 的 32768/33088/同工异形两组 67,108,864；predictor 权重缺失）。
3. **可实施性**。glm=4：T0–T16 任务 DAG 依赖与串行标注正确、命令具体到可直接开工，但全部 harness 未经设计阶段试跑、两次 90 分钟真仿真把总时长推到 8–10 小时，首次执行存在返工面。deepseek=5：探针脚本已存在于 `test-results/design-probe-multi-batch-20261125/` 且已跑通，Phase C 只换 ROOT 重跑（总量级约 4 小时），10 条需求修正记录每条附可复现依据，开工无未知数。
4. **风险与回退**。glm=5：六类测量风险（测不到差异/B 未传播/缓存污染/比错文件/时间噪声/GIL 上限）逐一给出对抗措施，全部改动落 gitignored 审计根目录、探针带 journal 回滚记录，回退即删目录。deepseek=5：用实测提前暴露并封堵三个非显然陷阱（E3 放置来源翻转需三臂隔离、overlap=1.0 可与资源串行共存、`analyze_ir` 按行累加漏计），predictor 不可执行给出显式降级路径，零源码改动、回滚删目录。
5. **验证方案**。glm=4：三层验证含 harness 正控式自检（构造全串行/全并行时间线定档）与判据字节级冻结校验，但反向验收以人工清单为主、未机器化，「格格自足」复核仍依赖执行者自律。deepseek=5：`check_report.py` 把反向验收变成带命名失败码的机器门禁（`all_green_without_diff`/`no_positive_control`/`prereg_hash_mismatch`/`historical_artifact` 等）叠加 `prereg.sha256` 与逐格证据索引 schema，是两案中对核心目标锁得最死的实现。

## 二、选定 base 候选

**选定 candidate-02-deepseek 为 base。** 其全部关键断言经代码抽查与磁盘产物核实为真、实验脚本已试跑通过因而可实施性风险最低，且用机器门禁把需求的反向验收落成可执行代码；唯一需在合成时对冲的是其预注册已被设计阶段观察「污染」（预期值即已知答案，如 kv_ratio=3.4000073、T4/T1=1.0335），须靠 Phase C 在全新根目录的重跑、双源交叉与正控保住证伪力——其设计稿已自带该承诺（§2「Phase C 会在审计自有根目录重跑一遍」）。

## 三、落选候选（glm）值得移植的强项

1. **§4.2 E1-a 管线轨真仿真臂**（`run_full_pipeline --max-requests {1,4}` 不带 `--skip-simulation`，各 90 分钟时间盒）：deepseek 只走等效链路（export_pp_placement → refine oplevel → run.sh --config），合成时补这一臂可让需求点名的载体本身被 B>1 真跑过，G1/快速端到端验收格的证据更硬。
2. **§4.2 E1-c 起飞前预检轨**（`--skip-simulation` 快速档 + 三处编译产物 grep 踪迹表 + 「三处皆无先定位吞点」门）：deepseek 修正记录 #2 断言了 `--max-requests` 在 skip 路径下完全不生效但未安排复现命令，折叠该预检可把这条断言变成可重放证据块，且是全流程最便宜的断链复现。

## 四、总裁决

两候选均达到可直接开工的高完成度且代码契合度满分，选定 deepseek 为 base（25/23），合成时移植 glm 的管线真仿真臂与 E1-c 预检轨即可开工。

## 五、待确认事项

无。两条执行注意（不改需求语义，供合成稿沿用）：其一，Phase C 产物必须落全新根目录 `test-results/multi-batch-audit-20261125/`，严禁直接引用 `design-probe-multi-batch-20261125/` 既有产物充当本轮证据；其二，预注册判据须在重跑前冻结成文，设计阶段数字只作「预期参考」录入预测-实测对照表，不得原样复制为「预测」。

## 附录 A：代码抽查记录（2026-11-25，compiler @405a064 / genesim @766e525）

| # | 断言（两候选共同或单独） | 抽查点 | 结果 |
| --- | --- | --- | --- |
| 1 | `tests/assert_node_matches_ref.py` 为 0 字节空文件、仅 init 触碰 | `ls -la`（0 字节）+ `git log --follow`（仅 f8ac5c6） | ✓ |
| 2 | prefill 导出 `[1,T]`、decode batch=1 | `runtime/compile.py:426-438`（`unsqueeze(0)`、`tensor([[0]])`） | ✓ |
| 3 | `compile_llama2` 槽池参数默认值；`CompiledModel` 有 `kv_specs`/`mem_plans` 字段 | `runtime/compile.py:372-390`、`:43-44` | ✓（glm 的 API 轨 harness 依赖属实） |
| 4 | window_pool=act_pool_slots或PIM_ACT_POOL_SLOTS或8；parallel_slots=min(4,池,请求槽)；块表自动取窗口池 | `runtime/compile.py:498-511` | ✓ |
| 5 | KV 自动定容 `min(B×blocks_per_request+1, cap)`、窗口静默收窄、装不下抛 ValueError | `runtime/compile.py:533-552` | ✓ |
| 6 | `kv_allocated_bytes = 块表份数×bt_bytes + 槽数×slot_bytes`；slot_bytes 公式 | `memory/kv_layout.py:84-108` | ✓ |
| 7 | 三区+内核 tile 超容抛 ValueError；weight=kv_base、kv=act_base−kv_base 两源 | `memory/mem_planner.py:470-484`、`:569-575` | ✓ |
| 8 | 算子编译请求恒 M=1（decode 口径注释） | `genesim_bridge/placement_export.py:213-224` | ✓ |
| 9 | 2MNK 两处 + paged_attn `4·t·h·d+5·t·h`，均无 batch 系数 | `genesim_bridge/ir_cost.py:305-315`、`:345-354`、`:356-366` | ✓ |
| 10 | `--max-requests` 只写 `trace.num_requests`；argparse 12 项；skip 后校验 sidecar 即返回 | `scripts/run_full_pipeline.py:1892-1893`、`:2804-2838`、`:2918-2927` | ✓ |
| 11 | 管线步骤行号 main:2841 / step_a:184 / step_a2:304 / step_bcd:1661 / step_e:2138 | grep 函数定义 | ✓ |
| 12 | 微批≠1 三层拒绝（NotImplementedError「cross-request tensor batching is not implemented」） | `gene_sim_scheduler.py:6788-6800`、`config_loader.py:737-749` | ✓ |
| 13 | `pipeline_record_timeline` 默认 False 且不在配置文件 | `gene_sim_scheduler.py:6598-6601` | ✓ |
| 14 | FCFS 连续准入受 max_inflight 约束；请求跑完 output_length 无抢占；PIM 容量按 max_concurrent_requests | `gene_sim_scheduler.py:8603-8626`、`:8232-8253`、`:6816-6820` | ✓ |
| 15 | `max_observed_inflight_requests` 只在内存 dict，summary 不落盘 | `gene_sim_scheduler.py:9909-9921`、`src/main.py:333-353`（json_outputs 无该键） | ✓ |
| 16 | `prefill_decode_overlap` 等四键在 `:135-138` 读取 | `gene_sim_scheduler.py:130-141` | ✓ |
| 17 | 执行器每请求输入 `[1, len(ids)]` | `runtime/executor.py:451-453` | ✓ |
| 18 | `PIM_KV_WATERMARK/RETAIN/WIDTH_POLICY` 只在 worker 层 | `backend/vllm_worker.py:197-243` | ✓ |
| 19 | contracts 无 batch 字段；`--ir-level` 含 oplevel「不需 GPU」 | `contracts/pim_tensor_spec.py`（grep batch=0）、`scripts/refine_ir_with_flagtree.py:44-56` | ✓ |
| 20 | `test_parallel_requests.py` 用例名不含 batch/multi_request/preemption（`-k` 漏收）；:94 用例名属实 | grep `def test_` | ✓ |
| 21 | deepseek 设计阶段实测产物存在且数字一致：`compare_b_scan.json`（weight_equal/kv_ratio=3.4000073/kv_delta=12,583,104/sidecar_sha_equal/placed_ir_sha_equal 均 true）、`ir_cost_probe.json`（32768/33088/两组 67,108,864）、chain 与 genesim 各结果臂目录、predictor 权重 `checkpoints/predictor/best_model.pt` 不存在（sim.yaml:260 指向它） | 直接读产物 JSON 与目录 | ✓（与 candidate-02 §2.5/§2.6/§7.2 逐字一致） |

# 多 batch 审计修复实施记录（2026-11-25）

对应需求 `docs/request-multi-batch-fix-20261125.md`、设计 `docs/design-multi-batch-fix-20261125.md`。
按确认后的任务 DAG（T1→T11）严格实施，每步先写测试再实现。全部改动未提交，等用户验收。

## 一、总览

审计 round01 的三条 P0 全部收口：

| 问题 | 修法 | 一句话 |
| --- | --- | --- |
| S-P0-1 编译↔仿真并发静默错配 | sidecar v4 并发契约 | 编译蓝图带并发字段落盘，genesim 加载时逐项核对，缺块/矛盾直接报错 |
| S-P0-2 张量 batch 维恒 1（A 轴 M1） | 静态 B 穿编译器+执行器 | 图输入 `[B,T]`/`[B,1]`，波内多请求合并成一次批量前向，与逐请求单跑 token 级逐字一致 |
| S-P0-3 空对拍器 | 删除+改文档 | `tests/assert_node_matches_ref.py` 删除，CLAUDE.md/README 改指真实判据 |

外加 4 条捆绑小修（CLI 透传、封顶告警、summary 回显、--max-requests 穿全链）。

## 二、改动清单

### 编译器仓（+485 / -89 已跟踪文件，另新增 560 行测试）

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `genesim_bridge/placement_export.py` | +34 | 新增 `concurrency_payload(compiled)`：并发契约 7 字段，只从 CompiledModel 提取；各 DPU KV 包络不一致就地报错 |
| `runtime/compile.py` | +40/-8 | 封顶 warning（带需求值/实际值双侧数值）；`CompiledModel.batch_size` 字段；`batch_size` 旋钮穿编译入口 |
| `runtime/executor.py` | +106 | `step_wave_batched` + `_exec_group_batched`：波内按 (相位，行长) 分组、影子行补齐、批量前向、只采样真实行；`run_one_step` 按 `batch_size>1` 路由 |
| `runtime/kernels.py` | +75/-41 | sdpa 逐行化：`bt_stride` 进 payload 地理信息，块表按 `bt_base + r*bt_stride` 寻址；KV 写、注意力、graph_mask 全部按行循环；`_paged_attention` 加 `table_addr` 参数；B=1 路径行为不变 |
| `backend/hal_numpy.py` | +5/-2 | `ExecutionContext.pos` 放宽为标量或逐行数组 |
| `genesim_bridge/ir_cost.py` | +11/-6 | matmul 前缀维展平进 M：flops = 2·(∏前缀维)·K·N，权值搬运只记一次 |
| `scripts/export_pp_placement.py` | +28 | `--num-request-slots/--num-parallel-slots/--act-pool-slots` 透传（原样传编译入口，不预截断） |
| `scripts/run_full_pipeline.py` | +107/-69 | `--max-requests` 穿编译并发；inflight 封顶 = min(模板, max_requests, sidecar 槽位)；编译驱动运行强制重生成包络内 trace；step_e placement 校验提前 |
| `tests/assert_node_matches_ref.py` | 删除 | 0 字节空文件 |
| `CLAUDE.md`、`tests/README.md`、`docs/spec.md` | 12 行 | 对拍判据改指 `test_parallel_requests` / `test_multi_request_decode` / `test_executor_llama2_7b` |
| `docs/decisions.tsv` | +17 | 本轮决策追加 |
| 新测试 5 个 | 560 行 | 见第五节 |

### genesim 仓（+300，纯新增）

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| `src/scheduler/gene_sim_scheduler.py` | +98 | v4 并发核对 C1-C4：缺块报错、`inflight > min(请求槽位, 激活槽位)` 报错、trace 长度超编译包络报错、v3 旧产物告警一次 |
| `src/main.py` | +15 | summary.json 落盘 configured/effective/max_observed 三个 inflight 读数 |
| `tests/sim/test_compiler_placement.py` | +147 | C1-C4 负例 + v3 告警回归 |
| `tests/sim/test_main.py` | +40 | summary 三键断言 |

## 三、关键实现

### 3.1 sidecar v4 并发契约

```
编译期（CompiledModel）──concurrency_payload()──▶ sidecar["concurrency"]
   num_request_slots / num_parallel_slots / act_pool_slots / kv_pool_slots /
   blocks_per_request / kv_slot_tokens / max_seq          （7 字段，无自报数值）
                                                    │
genesim load_compiler_placement ──▶ _validate_concurrency
   C1 缺块 → RuntimeError          C3 inflight 超槽位 → RuntimeError
   C2 v4 版本核对                  C4 trace 长度超编译包络 → RuntimeError
   C0 v3 旧产物 → 告警一次，数值仍核对
```

### 3.2 A 轴执行模型（Path A′）

静态 B 图只有 `[B,*]` 形状的计划，不存在单行计划，所以静态 B 模型恒走合并批路径：

```
run_one_step（batch_size>1）
 └─ 每个 wave → step_wave_batched
     └─ 按 (phase, prompt_len) 分组           # 同组才能共享一次前向的形状
         ├─ 影子行补齐到 batch_size           # replace() 浅拷贝，共享 KV 块表，
         │                                    # 重复写同值幂等，logits 丢弃
         ├─ decode：绑 [B,1] 输入，pos=[各row valid_len]，_window_plan
         ├─ prefill：绑 [B,T_max] 包络（0 填充+真实 token 在前缀），
         │           pos=arange(T_max)，整图按包络算，各row取自己 length-1 的 logits
         ├─ execute_plan 合并提交（单 lane，不引入新竞争）
         │    └─ sdpa：块表按 bt_base + r*bt_stride 逐行寻址，
         │             KV 写 k[r,head,t]，注意力按行回退
         └─ 只采样真实行（组内前 |group| 个），影子行丢弃
```

数值判据（主等式）：静态 B=4 合并执行 vs B=1 逐请求参考，token 级逐字一致。
合并 M 维 GEMM 与 M=1 GEMM 在 fp32 不逐位相同（BLAS 求和序），fp16 存储吸收后
argmax 无翻转，token 级判据成立——与既有「多请求逐字一致」验收口径同一把尺。

### 3.3 成本口径（S-P0-2 的判别刀）

合并形态 `[B,T,K]×[K,N]` 与 B 次循环 `[T,K]×[K,N]`：flops 相等，
搬运字节差 `(B-1)×权重字节`——合并少搬 B-1 遍权值，是批量化在成本模型里的
可观测证据，替换审计时「同工异形不可区分」的旧结论。

## 四、判据翻转清单核验

| 审计证据 | 原判据 | 翻转结果 | 实测 |
| --- | --- | --- | --- |
| EB-1 preflight 四件套 | 归一化 diff 空 | 编译产物随 B 变化 | `test_compile_batch_size.py` ✅ |
| EB-2 sidecar 三档 sha | 全同 | 三档互异+字段对账 | `test_sidecar_concurrency.py` ✅ |
| EB-3 capacity | 封顶静默 | warning 带双侧数值 | `test_auto_capacity.py` ✅ |
| EB-4 microbatch 拒绝 | 三层拒绝 | **不翻**（M2 边界，如实保留） | — |
| EB-10/13 全链路测试 | 0 例 | G7 集成 ≥1 例 | `test_multi_batch_pipeline.py` 2/2 ✅ |
| EB-11 同工异形 | 不可区分 | 合并 vs 循环 data_bytes 差 (B-1)×权值 | `test_ir_cost.py` 新刀 ✅ |
| S-P0-3 空文件 | 0 字节存在 | 删除，活文档/代码引用零命中 | grep ✅（命中仅历史审计文档） |
| S-P1-1 max-requests | 只进仿真配置 | 编译并发同步生效 | `test_cli_concurrency.py` ✅ |
| S-P2-1 静默封顶 | 无告警 | warning 带需求值/实际值 | 同 EB-3 ✅ |
| S-P2-2 summary | NOT-IN-SUMMARY | 三字段落盘 | genesim `test_main.py` + G7 ✅ |

以上 17 例翻转测试一次通过（86.84s）。

## 五、新测试一览

| 文件 | 行数 | 覆盖 |
| --- | --- | --- |
| `tests/test_sidecar_concurrency.py` | 106 | v4 契约：B∈{1,2,4} sidecar sha 互异、并发块逐字段对账、B=1 也带块 |
| `tests/test_cli_concurrency.py` | 49 | `--max-requests` → 编译并发参数映射 |
| `tests/test_compile_batch_size.py` | 100 | batch_size 进图：导出形状 [B,T]/[B,1]、计划随 B 变化 |
| `tests/test_group_execution.py` | 213 | 主等式 4 臂：等长批、混合行长（逐行 pos）、不满波影子补齐、B=1 不走合并路径 |
| `tests/test_multi_batch_pipeline.py` | 92 | 全链路：tiny 模型 → 编译 → oplevel 精化 → sidecar v4 → genesim 子进程仿真，completed=4 + summary 三键 |
| `tests/test_auto_capacity.py` | +28 | 封顶必现 warning |
| `tests/test_ir_cost.py` | +32 | 前缀维展平 + 成本判别刀 |
| `tests/test_genesim_simulation.py` | +61 | inflight 封顶三档 + trace 重生成monkeypatch |
| `tests/test_kernels.py` | 2 处 | sdpa fixture 补 `bt_stride` 契约字段 |

## 六、偏差记录（设计文档 vs 实现）

| # | 偏差 | 理由 |
| --- | --- | --- |
| D1 (T4) | CLI 透传为原样传递+日志，不做预截断 | 预截断会与编译期封顶双重作用，封顶 warning 的数值就失真了 |
| D2 (T5) | 写侧 kwarg 用 `compiled: CompiledModel` 整体，不是设计草案的散装 concurrency dict | 数值只从蓝图提取、不接受调用方自报（`concurrency_payload` docstring 即契约） |
| D3 (T6) | v3 告警范围收窄到 `version==3` 精确匹配；无 version 的 legacy 产物静默 | 审计确认存量产物无 version 字段，全部告警会淹日志 |
| D4 (T8) | **Path A′**：设计 4.3「不满波回退逐请求 legacy 路径」在静态 B 图上不可能（只有 [B,*] 计划）；改为恒走合并批 + 影子行补齐 + prefill 按包络绑定；接口名 `step_wave_batched`（贴既有 `step_wave`），非设计的 `execute_plan_group` | 静态 B 图结构决定的唯一可行路径；影子行共享块表幂等写，语义无损 |
| D5 (T8) | 数值判据落在 token 级（fp32 合并 GEMM 与 M=1 不逐位同，fp16 吸收后 argmax 0/800 翻转） | 与需求验收口径一致（token 级逐字），低于它的逐位一致本就不成立 |
| D6 (T10) | 「B=4 编译」口径 = 4 个并发请求经 `--max-requests` 映射 `num_request_slots=4`；张量 B 不进 genesim（M2 边界，`execution_microbatch_size=1`） | genesim 仿真语义仍是一请求一前向，张量 microbatch 属 M2 |
| D7 (T10) | 编译驱动运行强制重生成包络内 trace；step_e placement 校验提前到 prepare 之前；sim_ir 增加模板 `model.ir_path` 兜底 | 旧链路的 trace 长度骑在静默 max_seq 错配上（审计 C4 场景），强制包络内是有意变更；校验提前保证拒绝类行为无子进程副作用 |
| D8 (G7) | tiny 模型 hidden=128（非审计先例的 64） | 算子编译 `dynamic_quant` 按 groupSize=128 分组，64 不整除编不出 pim mlir |
| D9 (T10/T11) | trace 强制重生成条件起初写宽（无 trace 配置的普通运行也被强制生成），全量回归暴露 `test_placement_export` 2 例失败后收窄：仅「placement 给定」或「配置指了 trace 但文件不在」两种情形重生成，普通运行交回 genesim 缺省链路 | 全量回归的价值所在：单文件测试都绿的组合行为，全量才暴露 |

## 七、已跑测试

| 范围 | 命令 | 结果 |
| --- | --- | --- |
| T8 主等式+sdpa 回归 | `pytest tests/test_group_execution.py tests/test_kernels.py ...` | 100 passed |
| T9 成本 | `pytest tests/test_ir_cost.py` | green |
| T10 集成 | `pytest tests/test_multi_batch_pipeline.py` | 2 passed（28s） |
| 判据翻转 | 4 个翻转测试文件 | 17 passed（87s） |
| 编译器全量回归 | `pytest tests/ -q`（不含 slow） | 2402 passed / 12 skipped / 2 failed（2:07:10）。2 个失败是 D9 的条件写宽所致，收窄后复跑 `test_placement_export.py` 71/71、`test_genesim_simulation.py + test_multi_batch_pipeline.py` 246/246 全绿 |
| genesim 全套件 | `./run.sh --test all` | sim/checker 等全绿；predictor 2 个套件失败为**存量问题**（stash 后干净 HEAD 复测同样失败）：`test_collect` 的 Llama-7B IR 规范指纹（3780 op）落后于早前已提交的 model_parser 改动（现 3781 op、GEMM 224→225）；`test_dataset` 断言 schema v7 而代码已升 v8。均不在本轮改动范围，如实记录待单独修复 |

## 八、当前不足与边界

1. **M2 未做**：genesim 真 microbatch（合并形态作为事件进仿真时间线）本轮不做，
   完成判据预案与 2–3 天工作量估计见设计文档第七节，待用户决策。
2. **EB-4 不翻**：genesim microbatch 三层拒绝保持，是有意保留的 M2 边界。
3. **历史仿真数字口径变更**：编译驱动运行现在强制重生成包络内 trace，与审计期
   产出的仿真数字不可直接对比（旧数字骑在静默的 max_seq 错配上）。
4. **性能未测**：合并批的性能收益（少搬 B-1 遍权值）在成本模型里有判别刀，但
   真7B 墙钟对比不在本轮范围（需求边界：性能不回归是约束不是目标）；EB-3 的
   封顶告警翻转以微型模型单测证明（告警路径与模型规模无关），审计期 7B 实测
   （B=4096 封顶、显式 20000 报错）未重复跑。
5. **predictor 存量失败**：`test_collect`（IR 规范指纹过期）与 `test_dataset`
   （schema v7/v8）在干净 HEAD 上同样失败，属早前已提交改动留下的过期常量，
   建议单独开一轮修。
6. **影子行的写放大**：不满波时影子行会重复写自己那份 KV 与激活（幂等但多干活），
   Numpy 后端无感，真硬件上若有影响需要在 M2 或编排层优化。
7. **opcompiler 缓存一次性失效**：编译路径改动使 `.opcompiler_cache` 全量失效，
   全量回归里 `test_opcompiler_e2e_llama2_7b` 冷编译 3 个策略约 1 小时（回归总时长
   2:07:10，远超平时的 ~22 分钟）。缓存重建后下次回归恢复常态；这也是排查时
   一度误判为「卡死」的原因。

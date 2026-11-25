# 实施台账：开关清理（switch-removal，2026-11-24）

完整改动清单、逐文件说明与验证证据见 docs/switch-removal-20261124.md（同一
次改动的主记录，本文只列台账与判据对照）。

## 台账

- flagos-pim-compiler 提交 9ec1478：58 文件，+730/−1799（含删除
  scripts/bench_moe_dispatch.py、tests/test_prefill_buckets.py、
  docs/vllm-prefill-buckets-20261101.md；新增 docs/switch-removal-20261124.md）。
- genesim 提交 0cc7c08：12 文件，+122/−349。
- 文档同步：spec-index/TODO/IR.md/vllm-backend/vllm-integration 更新，
  11 份现役文档加状态注记，3 处断链修复（vllm-0.31→031 ×2、
  gml-expand-phases 死链删除）。

## 验收判据对照

| 判据（request） | 结果 | 证据 |
| --- | --- | --- |
| 全量常规回归 0 failed | ✅ | 2386 passed, 12 skipped, 4 deselected（tests/ -q -m "not slow"，2026-11-24 干净复跑） |
| 被删符号零残留 | ✅ | 两仓 grep 清零（含 docs/ 外活手册 tests/README.md，历史文档与 process 记录除外） |
| 一致性 | ✅ | resolve_moe_execution 唯一解析点；sidecar/IR 指纹一致（保鲜闸用例）；CEVA 边界用例通过 |
| 两 bug 根因修复 | ✅ | 引擎级用例钉住（test_vllm_engine_reuses_cached_prefix、slow 的 test_long_prompt_chunked_matches_whole）；2026-11-25 评审后新增图层级机制断言 test_opt_passes.py::test_tile_symbolic_rows_never_sliced_and_new_nodes_carry_exprs（不依赖引擎参数） |
| 共享产物刷新 | ✅ | 主链 exact 重跑（run 目录 qwen3_moe_tp4_pp2_exact_dispatch_qwen3_4l_exact_refresh_20261124）；保鲜闸转绿；E 阶段仿真 [SUCCESS] |
| 文档同步 | ✅ | 见 docs/switch-removal-20261124.md「文档同步」一节 |
| 提交 | ✅ | 9ec1478 / 0cc7c08；修复保持未提交 |

## 工作区待提交清单（2026-11-25 评审 round01–03 修复登记）

保持未提交、等裁决后一并处理的内容：
- `docs/review-switch-removal-20261125-round01/02/03.md`（评审报告；
  round03 结论 0 严重/0 高/1 中/0 低，问题 1 已修复，全目标闭合）
- 三轮评审确认问题的修复（逐条对照见下节 7.1 表）：round01 问题 1–3、
  round02 问题 1、round03 问题 1；两仓工作区代码改动见 git status
- round03 问题 1 修复触碰的活文档：`tests/README.md` 三行改写、
  `docs/switch-removal-20261124.md` 文档同步表补录 tests/README.md 行与
  残留清扫口径
- 9 份未跟踪过程文档（本任务 request/design/implement + true-dyn-graph 链 5 份 + decisions.tsv）——是否按仓惯例入库待用户裁决

## 待确认事项

1. 问题 4（评审 round01）的两项裁决：a) CLAUDE.md 的 paths.local.json→paths.json
   口径改动与 README.md:230-276 旧口径二选一收敛；b) 9 份未跟踪过程文档是否入库。
   未裁决前不动 CLAUDE.md/README，其余问题已修复。

## 评审问题修复记录

> 关联评审文档：docs/review-switch-removal-20261125-round01.md、-round02.md、
> -round03.md（本轮依据 round03；其唯一新问题为问题 1，round01/02 问题此前已处理）

### 7.1 问题确认与修复清单

三轮共用一张表，round01/02 行按其评审文档与工作区修复现状回填：

| 问题编号 | 来源 | 严重性 | 确认结果 | 根本原因 | 修复状态 | 修复方式 | 同类问题排查 | 涉及文件 | 验证 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1-1 | round01 | 中 | 成立 | CEVA 分支改「export_gml 自解析」时只删参数与转发调用，机制外壳（死赋值、宣称防线的注释、配套 monkeypatch）遗留 | 已修复 | 删 run_full_pipeline.py 死赋值与失效注释、删 test_ceva_export.py 失效 monkeypatch | run_ceva 调用点全仓唯一，无其他入口 | scripts/run_full_pipeline.py、tests/test_ceva_export.py | test_ceva_windows 边界用例 + round02 抛错式 monkeypatch 实跑（复用 round01/02 验证） |
| r1-2 | round01 | 低 | 成立 | 语义清扫按符号名 grep 只覆盖代码引用，注释/报错文案/示例/测试假件的语义层残留 | 已修复 | 逐处按现行机制改写（桶→包络措辞、model_ir exact 单口径、删 fake 属性与失效示例引用）；墓碑注释统一「已于 2026-11-24 移除」 | 清扫文件范围仍按扩展名+docs/ 枚举，docs/ 外活手册漏扫——同根因 round03 复发（r3-1），本轮以 git 跟踪文件全集口径闭合 | backend/vllm_worker.py、genesim src/ir/model_ir.py 等 9 处 | 全量回归（复用）+ round03 逐项复核在位 |
| r1-3 | round01 | 低 | 成立 | 反例未沉淀为机制级断言，钉住依赖引擎用例参数恰好越过 wram 预算 | 已修复 | test_opt_passes.py 新增图层级机制用例（round02 按 r2-1 升级） | 回退实验四点全钉住（round03 实跑） | tests/test_opt_passes.py | test_tile_symbolic_rows_never_sliced_and_new_nodes_carry_exprs（全文 134 passed，round03 实跑） |
| r1-4 | round01 | 低 | 成立 | CLAUDE.md/README paths 口径单点改未同步 + 9 份过程文档入库未裁决，提交面与台账缺对照 | 待用户裁决 | 不自行决定；登记于「待确认事项」与工作区待提交清单 | — | CLAUDE.md、README.md、9 份未跟踪过程文档 | — |
| r2-1 | round02 | 低 | 成立 | 机制用例 float32 构图，_widen 守的 f16 提升链不出现，钉住仍依赖引擎参数 | 已修复 | 用例改 float16 构图 + 机制式断言（凡源携带表达式的分块新节点必须携带），slice/_to_copy/linear/add/cat 五类全覆盖 | 分块新建节点类型已全枚举，无其他入口 | tests/test_opt_passes.py | 同 r1-3 用例（回退实验逐点失败，round03 实跑） |
| r3-1 | round03 | 中 | 成立（本轮复核：test_prefill_buckets.py 已随 9ec1478 删除、活代码九符号 grep 零命中、test_moe_dispatch 当前 19 用例） | 清扫与文档同步清单按扩展名/目录枚举，tests/README.md 是 docs/ 外、非代码扩展名的 git 跟踪活手册，落在两类范围交集之外（r1-2 同根因在 docs/ 外的复发） | 已修复 | 191 行 test_prefill_buckets 整行删除；194 行排错项改指 backend/hal_numpy.py 的 gate 门控与跳过写零；197 行用例数 22→19、覆盖描述按当前 19 条用例改写、排错项改指 _expert_provenance 层域与设备路由表 k_e；主记录「文档同步」表补录该行与残留清扫口径 | 两仓 git 跟踪文件全集 grep（不限扩展名，本轮实际验证）：活文档残留仅此三行，其余命中均为删除声明本身、带注记历史文档或过程记录；两仓根 README、genesim README/ARCH/conf 零命中 | tests/README.md:191/194/197、docs/switch-removal-20261124.md | 残留 grep 修复前 3 命中→修复后 0（见 7.3，本次实际验证） |

### 7.2 未修复问题与实现取舍说明（本轮新增）

- tests/README.md 首行「102 个测试文件、1597 条用例」为存量漂移：基线
  d7819298 实际已有 123 个测试文件，先于本次删除即失真，不属 r3-1 根因
  范围，未夹带修复（建议后续单独做一次全表用例数刷新）。
- 194 行 test_architectures 用例数 25 与当前 30 同为存量漂移（基线即 30，
  本次未改其用例数），评审仅点名排错项，故只改排错项。
- round01 问题 4（r1-4）两项裁决维持待用户决定，见「待确认事项」。

### 7.3 回归测试结果

历轮趋势：round01→03 全量常规回归 2386 passed/12 skipped/4 deselected
（代码未变，复用 2026-11-24 两次跑通结论与 round03 抽验 270 用例）。

- 执行命令（本轮改动仅文档，按昂贵测试例外通道采用最接近的可执行检查——
  残留 grep，修复前后各一次）：
  `git grep -nE "PIM_DYN_SHAPE|PIM_RUNTIME_MODE|PIM_MOE_DISPATCH|PIM_PREFILL_SEQ_LENS|prefill_seq_lens|prefill_bucket|bench_moe_dispatch|开关 A/B" -- tests/README.md`
- 执行结果：修复前 3 命中（191/194/197 三行）；修复后 0 命中；4.6 表结构
  核对通过（每行 5 列，tests/README.md 净 -1 行）。无任何测试读取
  tests/README.md（grep 核实），本轮未触及被测代码路径，不重复跑 round03
  评审在相同代码状态已实跑的测试（270 用例 + genesim moe_execution_cost
  19 OK + 保鲜闸 1 passed，均按「复用已有验证」采信）。

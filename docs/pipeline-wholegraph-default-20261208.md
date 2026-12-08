# 主链缺省切整图单链（pipeline-wholegraph-default，2026-12-08）

## 一、改了什么

`run_full_pipeline.py` 的模式开关翻转：整图单链（自产骨架 → 单次编译 →
整图仿真 → compare_whole_graph 六组对账）成为缺省行为；旧链（step_a 调
genesim model_parser → a2 精化 → results_pimir 旧仿真腿 → 可选 A/B）改由
显式 `--legacy` 启用。`--whole-graph` 保留为无害别名（显式传等价缺省），
与 `--legacy` 互斥，同传直接参数报错。

顺带解决 L6（整图模式模型编译两遍）：`_emit_self_skeleton` 进程内编译一遍
+ bcd 子进程再编译一遍，合并为单次编译。

## 二、L6 方案与理由

选「bcd 进程内复用 [A] 的编译产物」而不是序列化缓存或重排步骤：

- 编译产物 `compiled` 是进程内 Python 对象（GraphModule + 规划结果），
  没有跨进程序列化契约；落盘缓存是投机代码。
- [0] PU 映射在 bcd 之前消费骨架 IR，步骤无法重排，[A] 的编译省不掉，
  只能省 bcd 的那遍。
- 实现面最小：`export_pp_placement.main` 的编译后段落本来就和加载/编译
  无耦合，抽成 `export_compiled(compiled, strategy, ...)` 供 CLI 与主链
  两条入口共用（两个真实消费方，非预造抽象）；`step_bcd_export` 拿到
  `build`（[A] 填入的 compiled/strategy/hw/hardware）就走进程内导出，
  空值走原子进程路径，旧链零改动。

进程内导出用的 strategy 就是编译时那份（放置钉层与编译同源自洽），
Cluster 映射仍按 [0] 方案带；`measure_kernel_tiles=True` 与整图开关
同子进程路径的硬编码一致。

## 三、文件清单

| 文件 | 改动 | 内容 |
| --- | --- | --- |
| `scripts/run_full_pipeline.py` | 修改 | parse_args 加 `--legacy`（与别名互斥）；main 以 `whole_graph = not args.legacy` 驱动全部模式分支，`self_build` 字典把 [A] 的编译产物穿到 bcd；`_emit_self_skeleton`/`step_a_model_ir`/`step_bcd_export` 加 `build` 参数；模块 docstring 更新用法 |
| `scripts/export_pp_placement.py` | 修改 | main 的编译后段抽成 `export_compiled`（融合清单打印、放置导出、条目统计），main 与主链共用；CLI 行为不变 |
| `tests/test_genesim_simulation.py` | 修改 | `_whole_graph_main` 支持模式开关参数；缺省单链/别名等价/--legacy 旧链/互斥报错四条主链用例；L6 编译一次用例（真模型 + compile_llama2 计数桩：step_a 后恰 1 次、bcd 进程内收到同一份 compiled、零子进程）；两个旧链 skip-simulation 命名空间补 `legacy=True` |
| `tests/test_multi_batch_pipeline.py` | 修改 | 子进程命令加 `--legacy`（该套件钉住旧链 results_pimir 的多 batch 语义） |
| `docs/pipeline-wholegraph-default-20261208.md` | 新增 | 本文档 |

## 四、已实施的测试

- 新用例四条全绿：缺省单链（无 a2、仅 e:whole、跑对账）、别名等价、
  --legacy 旧链（有 a2、e:pimir、无对账）、互斥 SystemExit。
- L6：`compile_llama2` 计数桩包真实现，1 层真模型 step_a 后恰 1 次编译；
  bcd 收到同一份 compiled 对象（is 同一）、`emit_whole_graph=True`、
  `_run` 零次 export_pp_placement 子进程调用。
- `tests/test_genesim_simulation.py` 252 passed（1 skip 是共享 models 产物
  缺失的环境性跳过，见不足 2）；`tests/test_multi_batch_pipeline.py`
  2 passed；`tests/test_whole_graph.py` + `tests/test_skeleton_emit.py`
  26 passed。
- 端到端：tiny dense 缺省（运行号 flip_default_20261208b）六组对账全
  PASS、日志零 export_pp_placement 子进程、运行目录无 a2/results_pimir；
  `--legacy`（运行号 flip_legacy_20261208）旧链跑通。
- L6 同构：与 T1a 双编译路径的 run（t1a_dense_20261207b）对比，放置 IR
  指纹一致（2b29327a46e01be4），两份整图 mlir 逐字节相同。
- 全量回归 `python -m pytest tests/ -q` 待用户提交前跑。

## 五、当前不足

1. 进程内 bcd 的导出打印走主链 stdout，不再落 bcd_export.log（该日志仅
   子进程路径存在）；需要翻旧账时看运行目录 artifacts 与 e_sim 日志。
2. `test_checked_in_qwen3_standalone_products_match_the_compiler_default`
   现按环境跳过：paths.json 的 genesim_root 指向主副本，其共享 models
   产物已被产物束迁移清掉（compiler_placement_file 契约已删）。同因，
   不带 GENESIM_ROOT 跑 multi_batch 会撞主副本 genesim 的契约不兼容；
   本仓测试与 e2e 需 GENESIM_ROOT 指向本 worktree 的 genesim。

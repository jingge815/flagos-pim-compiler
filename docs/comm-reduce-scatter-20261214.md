# 通信原语扩充：reduce_scatter（2026-12-14）

## 概述

通信词表从 5 类扩到 6 类，新增 `reduce_scatter`：部分和（`Placement("partial")`）直达分片（`Placement("shard")`）——归约与按切分维散分一步完成，免掉 `all_reduce` 的全量副本回写或 `all_gather`+`local_slice` 两跳。这是 `docs/transfer-merge-overlap-survey-20261208.md` §4.2「all_reduce 改 reduce-scatter 式分解」的目标原语（单次归约省 37% 总线字节）。

其余教科书原语推演后均已被现有 5 类覆盖，未新增：`broadcast` ≡ replicate 源 `all_gather`（只收一份+回写）；`reduce` ≡ `all_reduce` 目标为 host；`gather` ≡ `all_gather` 目标为 host/单台；`send_recv` ≡ `all_to_all` 的 1:1 段；`barrier` ≡ `wait_for`/整图 `after` 锚。

## 修改文件（编译器仓，+100 / -13）

| 文件 | 改动 |
| --- | --- |
| `contracts/pim_tensor_spec.py` | `RedistributeEdge.type` Literal 加 `reduce_scatter` |
| `contracts/exec_plan.py` | `Command.op` Literal 加 `host_reduce_scatter`（host 命令标签，HAL 按 `dpu_id is None` 派发） |
| `graph/spec_prop.py` | `_edge_type` 守卫放开 partial→shard，命中返回 `reduce_scatter` |
| `comm/plan.py` | `CommType` 加新值；`_segment`/`_entry_of_edge` 的 `reduce` 字段带上 `reduce_scatter`；段生成走既有 collect+writeback 通用路径（partial 源全量收集 + shard 目标分片回写），无新生成器 |
| `comm/lowering.py` | 抽 `_reduce_sum` 公共执行体（两个真实实现才抽）；`all_reduce` 委托，新 `reduce_scatter` 同体不同类型检查 |
| `runtime/exec_plan_gen.py` | `_REDISTRIBUTE_OP` 映 `host_reduce_scatter`；`_REDISTRIBUTE_FN` 映执行函数 |
| `opcompiler_bridge/whole_graph_emitter.py` | 类型注释补新值；发射扫描本就含 `local_slice` 外全部边，新类型自动流出 |

## 修改文件（genesim 仓，+47 / -1）

| 文件 | 改动 |
| --- | --- |
| `src/ir/whole_graph.py` | 新增 `WHOLE_GRAPH_COMM_TYPES` 冻结副本（6 值）并在 `load_whole_graph` 解析 collective 时校验，未知 type 直接抛（此前 `comm_type` 是无校验自由字符串）；词表与 `comm/plan.py` 的 `CommType` 互钉 |
| `tests/sim/test_whole_graph.py` | `reduce_scatter` 解析、未知 type 抛错、词表互钉三个用例 |

## 关键结构

- `RedistributeEdge.type`：布局转换 → 通信类型的唯一推断点在 `graph/spec_prop.py::_edge_type`。
- `reduce_scatter` 段构成：收集段 = 每台一段全量部分和（带 `reduce`）；回写段 = 每台只落自己的分片 `global_range`。
- genesim 整图链对新类型零改动即可计费：COMM 节点按 `nbytes` 过账，回写字节天然是全量归约的 1/N。

## 已实施测试

- 编译器：`tests/test_spec_prop.py`（partial→shard 推断）、`tests/test_comm_plan.py`（收集全量+分片回写段构成）、`tests/test_comm_lowering.py`（SDK 数值对拍 + 双向类型拒绝）；连同 `test_exec_plan_gen.py` 共 109 通过；周边回归 `test_moe_dispatch`/`test_moe_ep`/`test_whole_graph`/`test_placement_export` 等 175 通过。
- genesim：`./run.sh --test whole_graph` 44 通过。

## 当前不足

- 尚无策略请求 partial→shard：现有切分策略不产生该转换，`_edge_type` 新分支对存量图零影响；把行并行输出改为 `reduce_scatter` 落地是策略层改造，另行立项。
- genesim 旧链 `src/config_loader.py` 的 `COLLECTIVE_EDGE_TYPES`（现 all_gather/scatter）未加新类型：`placement_export.py` 也未导出它，见了应当报「不受支持」，待策略选它时两处同改。
- `gene_sim_scheduler.py` 的 MOE_DISPATCH 静态成本校定只认 `all_reduce` 条目；MoE 累加归约若改走 `reduce_scatter`，该校定需同步。
- 行收缩（`clamped_entry`）对 `reduce_scatter` 沿用通用路径，未单测覆盖。

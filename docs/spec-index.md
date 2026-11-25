# 技术方案索引

`docs/spec.md` 是完整技术方案（2494 行），**不要整篇读**。按下表用 `Read(offset, limit)` 只读需要的一节。

| 章节 | 起始行 | 内容 | 对应目录 |
| --- | --- | --- | --- |
| 三、整体方案 | 61 | 总体流程、三大组件职责、接口契约、架构图 | 全仓 |
| 3.3 接口契约 | 85 | 图层↔算子编译器双向接口、图层→编排器单向蓝图 | `contracts/` |
| 问题 1 图拆分 | 159 | 白名单 + 连通分组、device/part_id 打标 | `graph/partition.py` |
| 问题 2 切分传播 | 275 | DeviceMesh、placement 推导、redistribute 边识别 | `graph/spec_prop.py` |
| 切分策略调优 | — | TP/PP/混合的表达与遍历（**方案外扩展**，见 `docs/split-pp-20260830.md`） | `graph/strategy.py`、`runtime/compile.py` |
| 问题 3 redistribute 下沉 | 605 | 编译期通信计划表 + 运行时 DMA 序列 | `comm/` |
| 问题 4 GeneSim 接入 | 829 | 从 TTIR / pim mlir 抽 flops、data_bytes | `genesim_bridge/` |
| 问题 5 算子实现 | 1079 | ttir→pim mlir（**在 FlagTree 仓，不在本仓**） | — |
| 问题 6 主机编排 | 1248 | ExecutionPlan 生成 + 解释 + 解码循环 | `runtime/` |
| 问题 7 KV cache | 1660 | build_kv_layout（编译期）+ update/read_tile/mask（运行时） | `memory/kv_layout.py` |
| 问题 8 内存管理 | 1919 | 权重/KV/激活三区 offset 规划、容量校验 | `memory/mem_planner.py` |
| 六、实施阶段 | 2157 | 三阶段总览、并行分组、实施步骤与验证标准、里程碑 | 排期 |
| 附录 A 布局推演 | 2358 | Shard/Replicate/Partial 手推数值 —— **问题 2 的验收基准** | `tests/` |
| 附录 B redistribute 实例 | 2429 | 从编译期计划表到运行时 DMA 的完整下降实例 —— **问题 3 的验收基准** | `tests/` |

## 阶段范围（2026-11-24 更新）

**第 1 阶段已完成并大幅超出**。当前实际状态：

- **对齐基线**：Llama-2-7B / Qwen2 / Qwen3-MoE（dense + MoE），NumpyBackend 上
  prefill + 完整 decode 与 HF 逐 token 对齐（token 级，非仅 logits 容差）。
- **动态图是唯一编译路径**（2026-11-16 起落地，2026-11-24 删静态回退）：单张符号 T
  的 prefill 图 + 运行期形状绑定 + 窗口运行期物化（`runtime/materialize.py`）。
  静态按桶编译路径与 `PIM_DYN_SHAPE` / `PIM_RUNTIME_MODE` 开关已删除，见
  `docs/switch-removal-20261124.md`。
- **MoE 只剩 exact_dispatch**（2026-11-19 拍板精确行数，2026-11-24 删 dense_sim /
  dynamic_dispatch 两路与 `PIM_MOE_DISPATCH` 开关）：行级 gather/scatter、设备路由表、
  `PIM_KV_*` 之外另有 EP/PP 宿主集与 acc 归约；见 `docs/moe-exact-dispatch-20261117.md`。
- **切分**：TP/PP/混合（`docs/split-pp-20260830.md`）、执行并行多窗口
  （`docs/executor-parallel-phase1-20261026.md`）、激活区紧凑复用。
- **调度套件**（2026-11-20）：弹性选宽（fill/greedy/cost_aware）、低水位、抢占 KV
  retain 影子恢复，见 `docs/sched-suite-20261120.md`。
- **vLLM 0.14 集成**：块表唯一真源、分块 prefill、前缀缓存、抢占、采样、指标、
  自动定容（台账见 `TODO.md`，状态注记在文首）。
- **成本与仿真**：GeneSim 成本桥接（问题 4）、GNN predictor、autotune、
  CEVA/GML 链路（dense Llama-2 W4A8，`docs/techdoc-ceva-llama2-7b-20261104.md`）。

**仍未实现**：真硬件 `hal_vendor`（G4）、多进程服务形态（G6）、运行期设备端分配器
（G2.3 只出设计）。异步 dispatch 经 D1 剖析证伪（保序约束下无收益），不再排期。

## 实施步骤（`docs/spec.md:2204` 展开）

| 步 | 内容 | 硬件依赖 |
| --- | --- | --- |
| 0 ∥ | NumpyBackend 假后端 + DMA 三件套 | 无 |
| 1 | 编译期链：问题 1 → 2 → 8 | 无 |
| 1-D ∥ | GeneSim TTIR 接入（不依赖其他组件） | 无 |
| 2 | 问题 3 redistribute→DMA + 问题 7 编译期 KV 布局 | 无 |
| 3 | 问题 6 编排器总装，prefill 一步对齐 | 无 |
| 4 | 问题 7 KV runtime，完整 decode 循环对齐 | 无 |
| 5 ∥ | 问题 5 上真硬件，hal_numpy→hal_vendor | 需 SDK |

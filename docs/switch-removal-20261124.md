# 开关清理：动态图唯一化 + exact_dispatch 唯一化（2026-11-24）

## 改了什么

三个「方便回退旧版本」的开关，在新链路通过全部测试后删除，各只保留一条代码路径：

| 开关 | 之前 | 之后 |
| --- | --- | --- |
| `PIM_DYN_SHAPE` | 缺省静态按桶编译，=1 走动态符号 T 图 | 动态图是唯一路径，开关与静态桶路径整体删除 |
| `PIM_RUNTIME_MODE` | =static 时动态产物运行期回退静态包络执行 | 逃生门删除，执行统一走事件调度器（EventScheduler） |
| `PIM_MOE_DISPATCH` | 2=exact / 1=dynamic / 0=dense 三选一 | 只保留 exact_dispatch，dense/dynamic 两路发射与计费删除 |

连带清理的死代码与死配置：

- `PIM_PREFILL_SEQ_LENS`（多桶表）：它只服务于静态桶路径，路径删除后失去作用，
  一并删除。`PIM_PREFILL_SEQ_LEN`（编译包络 T_max）保留。
- `NumpyBackendConfig.moe_dispatch` 运行期 A/B 覆盖通道（dense/dispatch 切换）：
  dense 语义删除后无意义，字段与 `_apply_moe_execution` 一并删除，gate 门控机制
  本身保留（exact 的零命中专家跳过仍靠它）。
- `scripts/bench_moe_dispatch.py`：以 dense/exact A/B 为目的的基准脚本，随 dense
  删除。`scripts/policy_arms/*.json` 里的 `PIM_DYN_SHAPE` 键清理。
- genesim 侧：`ModelIR` 的 `MOE_EXECUTION_MODES` 三值校验收紧为只认
  `exact_dispatch`；`default_moe_execution()`（环境变量读取）与
  `build_from_hf_config` 的 `moe_execution` 参数删除；调度器 `_moe_expert_fraction`
  （dynamic 命中并集计费）删除，`_moe_dependency_fraction` 收敛为行占比口径；
  `--moe-execution` CLI 从 `model_parser` 删除。
- `run_full_pipeline.py` / `export_gml.py` / `export_pp_placement.py` /
  `model_parser.py` 四个脚本的 `--moe-execution` CLI 全部删除；执行语义由
  `resolve_moe_execution` 在编译入口解析成唯一值后随 CompiledModel / sidecar /
  IR 下发，各处一致性核对保留（IR↔主链、sidecar↔主链、IR↔sidecar）。
- CEVA 边界：`require_supported_moe_execution` 从「拒 exact」改为「非空即拒」，
  即 MoE 模型不落 CEVA（M0-① 结论不变）；`bundle.json` 清单里永远为空的
  `moe_execution` 字段删除。

## 顺手修掉的动态图真 bug

删除静态路径后，vLLM 引擎测试（B 路算子编译）暴露了动态图遗留的两处缺陷，
M1 落地时它们只被执行器级测试覆盖过：

1. **图级分块的 M 维静态切片与符号 T 冲突**：行窗口按包络切成 [0:32]+[32:48]，
   运行期 T=20 时第二块切出负段（`tensor<-12x1x64xf16>`，triton-opt 直接报错）。
   修复：`_tile_plan` 检测输出行数维是否依赖符号 T，是则 M 维不进分块候选，
   只切 N、K（预算仍超限时按既有设计边界交给 A 路 tt.dot）。
   位置：`graph/opt_passes.py::_m_extent_is_symbolic`。
2. **分块创建的新节点不携带形状表达式**：切片、分段 linear、cat/add 重装节点
   只有包络 val 没有 `SHAPE_EXPR_META_KEY`，运行期绑定跳过它们，包络 (48) 与
   绑定 (20) 的张量在逐元素算子处相撞。修复：`_annotate` / `_slice_arg` /
   `_widen` 统一继承源节点的表达式；被静态切片的维（N/K）在继承时置 None。
   位置：`graph/opt_passes.py`。

## 关键结构变化

- `CompiledModel` 契约瘦身：删除 `compile_mode`、`prefill_seq_lens`、
  `prefill_plans`、`prefill_cmd_ids`、`decode_plans` 五个字段。编译产物只保留
  窗口 0 计划 + 窗口模板（`prefill/decode_window_template`），其余窗口运行期
  由 `runtime/materialize.py` 物化。
- `execute_plan` 删除 `mode` 参数与静态全量提交分支，统一走 EventScheduler；
  `runtime/shape_bind.py` 的 `runtime_static_mode` / `dynamic_shape_enabled`
  两个环境变量开关删除，绑定本体（`bind_command_shapes`）不变。
- `exec_plan_gen` 删除 `MOE_EXECUTION_MODES` 枚举与 `moe_execution_default()`，
  新增常量 `EXACT_DISPATCH = "exact_dispatch"`；dense dispatch 发射器
  `_emit_moe_dispatch`（布尔掩码门控版）删除，exact 的 dispatch v2 是唯一发射路。

## 已实施的测试

- 编译器：`test_dynamic_shape_compile`（改为对拍 HF 贪心）、`test_chunked_prefill`、
  `test_multi_request_decode`、`test_dynamic_moe_binding`（对拍 HF）、
  `test_comm_row_clamp`、`test_runtime_materialize`、`test_preemption`、
  `test_prefix_cache`、`test_moe_dispatch`（exact-only 重写）、
  `test_moe_exact_dispatch`（dense 参照系换 HF）、`test_moe_ep`（exact-only）、
  `test_ceva_export` / `test_ceva_windows` / `test_architectures` /
  `test_engine_static_compat`（D0 静态契约测试删除，保留依赖推导部分）、
  `test_auto_capacity`。`test_prefill_buckets.py` 整文件删除（桶机制已不存在）。
- genesim：`moe_execution_cost`（dense/dynamic 计费口径用例删除，exact 口径保留）、
  `model_ir` / `model_parser` / `main` / `pipeline_execution` / `compiler_placement` /
  `scheduler` / `vpu`。
- 全量常规回归（`pytest tests/ -q -m "not slow"`）与 genesim 逐文件测试在收尾时跑通。

## 文档同步（2026-11-24 同日完成；tests/README.md 由 2026-11-25 评审 round03 补扫）

| 文档 | 处理 | 原因 |
| --- | --- | --- |
| `docs/vllm-prefill-buckets-20261101.md` | **删除** | prefill 桶机制整体删除，文档全文失效 |
| `docs/spec-index.md` | 「阶段范围」重写为当前状态（动态图唯一、exact 唯一、调度/CEVA/预测器落地清单与未做项） | 原文停在「第 1 阶段固定 shape」 |
| `docs/vllm-backend-20261023.md` | 环境变量表 `PIM_PREFILL_SEQ_LEN` 行改写为包络口径 | 桶表行失效 |
| `docs/vllm-integration-20261102.md` | 台账「prefill 分桶」行标注已删除 | 同上 |
| `TODO.md` | 文首加 2026-11-24 状态块；分桶两行标注已删除 | 台账口径停在 2026-11-02 |
| `genesim/docs/IR.md` | `moe_execution` 字段说明改为 exact_dispatch | 字段取值清单过时 |
| `docs/dynamic-graph-20261113.md`、`docs/techdoc-dyn-graph-20261116.md`、`docs/materialize-window-pool-20261116.md`、`docs/moe-exact-dispatch-20261117.md`、`docs/moe-exact-genesim-20261118.md`、`docs/m0-ceva-probe-20261118.md`、`docs/m4b-ceva-window-variants-20261118.md`、`docs/qwen3-moe-final-20261112.md`、`docs/vllm-chunked-prefill-20261101.md`、`docs/vllm-fused-prefill-20261101.md`、`docs/sched-suite-20261120.md` | 文首加统一「2026-11-24 状态更新」注记，指向本文件 | 机制现役但文中含静态基线/多模式/开关用法的历史描述 |
| `backend/vllm_compat.py:16`、`docs/vllm-031-gap-20261102.md:10` | 死链 `docs/vllm-0.31-gap-…` 修正为实际文件名 `docs/vllm-031-gap-…` | 文件名两处拼写不一致 |
| `opcompiler_bridge/oplevel_emitter.py:28` | 删除指向不存在的 `docs/gml-expand-phases-20260918.md` 的引用 | git 历史中从未存在该文件 |
| `tests/README.md` | 4.6 表删除 `test_prefill_buckets` 整行；`test_architectures` / `test_moe_dispatch` 排错项改指现行机制（gate 门控与跳过写零在 `backend/hal_numpy.py`、层域与设备路由表 `k_e` 在 `runtime/exec_plan_gen.py`）；`test_moe_dispatch` 用例数与覆盖描述按当前 19 条改写 | 测试目录活手册仍编目已删机制与开关，此前漏同步（round03 评审发现并补） |

request/design/implement/review-* 过程记录按原样保留：它们记录的是当时的设计与
评审结论，属于工作流产物链，不随机制演进回改。删除类改动的残留清扫范围是
git 跟踪文件全集：代码扩展名与活文档（tests/README.md、两仓根 README、
docs/ 无日期活文档、genesim IR.md/ARCH.md）并列成检查项，带日期历史文档与
过程记录豁免——按扩展名或目录枚举会漏掉 docs/ 之外的活手册，本行即由此漏扫。

## 回归与产物刷新（2026-11-24）

- 全量常规回归 `pytest tests/ -q -m "not slow"`：**2386 passed, 12 skipped,
  4 deselected**（两次全量跑通；首轮的 87 个失败为排查过程中并发跑测试的缓存
  干扰与本文列出的适配点，逐一修复后干净复跑只剩 1 个，为动态默认宽度
  min(4, 池深, num_request_slots) 取代旧静态默认 2 的断言，已同步）。
- 动态默认宽度从静态时代的 `min(2, …)` 变为 `min(4, 池深, num_request_slots)`
  （`runtime/compile.py`），`test_auto_capacity` 断言已同步。
- `genesim/models/` 的 qwen3_moe 共享产物（pimir/sidecar/placed ir/plan 六件）
  以 exact 语义重跑主链刷新（`--model-dir /data2/pengcheng-work/Qwen3-30B-A3B-4L
  --num-stages 2 --max-requests 1 --skip-simulation`，运行目录
  `test-results/full-pipeline/qwen3_moe_tp4_pp2_exact_dispatch_qwen3_4l_exact_refresh_20261124/`），
  保鲜闸 `test_checked_in_qwen3_standalone_products_match_the_compiler_default` 转绿。
- 刷新后的共享产物跑了独立 E 阶段仿真（`./run.sh --config conf/sim_qwen3_moe_pimir.yaml`，
  10 个合成请求）exact 计费端到端：`[SUCCESS] Simulation finished.`。

## 当前不足

- 动态图下 vLLM 引擎路径此前从未被默认覆盖，全量回归是首次以动态为默认
  跑通（含 test_auto_capacity 的引擎级用例）。
- spec.md（方案书）不涉及这三个开关与桶机制，无需回改；它对问题 5（真硬件）
  的描述仍是规划态。

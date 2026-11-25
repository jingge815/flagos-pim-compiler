# 设计：开关清理（switch-removal，2026-11-24）

决策记录（实施细节与完整清单见 docs/switch-removal-20261124.md）：

| 决策 | 取舍 |
| --- | --- |
| 动态图唯一化 | 删 `compile_llama2(dynamic=)` 与 `prefill_seq_lens` 参数；CompiledModel 删 compile_mode/prefill_seq_lens/prefill_plans/prefill_cmd_ids/decode_plans 五字段；execute_plan 删 mode 参数与静态分支；prefill_bucket 改为 check_prefill_length 包络防线；手搓蓝图（无模板）回退窗口 0 计划 |
| 并发默认宽 | 动态路径默认 `min(4, 池深, num_request_slots)` 取代静态时代 min(2,…)；PIM_ACT_POOL_SLOTS/auto_pool 收缩语义保持不变 |
| MoE 唯一语义 | exec_plan_gen 常量 EXACT_DISPATCH；dense 布尔掩码 dispatch 发射器删除；hal 删 moe_dispatch A/B 覆盖；gate 机制保留（exact 零命中跳过仍用） |
| genesim 计费 | ModelIR 校验收紧；_moe_expert_fraction（命中并集）删除，依赖边统一行占比；parse builder 删 moe_execution 参数；--moe-execution CLI 删除 |
| CEVA 边界 | require_supported_moe_execution 非空即拒；bundle 清单删除恒空字段 |
| 分块×符号 T 修复 | _m_extent_is_symbolic：输出 shape_exprs 判行数维符号化则 M 不进候选；_annotate/_slice_arg/_widen 继承表达式，静态切片维置 None |
| 产物刷新 | 主链 --skip-simulation 重跑 4L Qwen3-MoE（exact）刷新 genesim/models 六件；E 阶段独立仿真验证 |
| 提交 | 两仓各自提交（9ec1478 / 0cc7c08），修复迭代期间的修复保持未提交 |

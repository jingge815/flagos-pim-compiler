# decode 动态批大小实现记录（2026-12-02）

## 目标与范围

把 `batch_size > 1` 的 decode 从固定 `B_max` 行执行改为在 `1..B_max` 内按真实请求数执行，去掉 decode 影子行。prefill 仍按 `[B_max, T_max]` 包络执行，显存、KV 块表窗口和激活窗口仍按 `B_max` 预留。

本次只覆盖 Numpy 后端、编译执行计划和 GeneSim 成本契约；不改变 B=1 路径，不包含动态 prefill，也不宣称真实硬件已支持。

## 字段与所有权

| 字段 | 含义 | 维护位置 |
| --- | --- | --- |
| `CompiledModel.batch_size` | 编译资源包络 `B_max` | `runtime/compile.py` |
| `CompiledModel.decode_dynamic_batch` | 当前产物是否使用动态 decode | `runtime/compile.py` |
| `ExecutionContext.num_tokens` | 符号 `T` 的实际值及 KV 写入长度 | `backend/hal_numpy.py` |
| `ExecutionContext.batch_size` | 本次 decode 的实际 `B` | `backend/hal_numpy.py` |
| `concurrency.decode_dynamic_batch` | 跨仓执行语义声明 | `genesim_bridge/placement_export.py`、`gene_sim_scheduler.py` |

旧 version 4 的 `placement_sidecar.json` 没有 `decode_dynamic_batch` 时按静态 decode 处理。当前编译器写出的产物显式携带该字段；`B_max>1` 时为 `true`，B=1 时为 `false`。

## 执行流程

```text
编译：prefill 动态 T / 静态 B_max
      decode 固定 T=1 / 动态 B（范围 1..B_max）
                    ↓
导出：按 B_max 取整节点元数据，保留 ShapeExpr.dim("B")
                    ↓
运行：真实请求按 B_max 切块
      decode 绑定实际 B，不复制首行
      prefill 仍复制首行补足 B_max
                    ↓
内核与通信：按实际 B 求值形状和可截行的通信条目
                    ↓
GeneSim：decode 线性项按实际行数；prefill 保持 B_max×T_max 包络
         固定项每次物理服务仍只计一次
```

`torch.export` 会给不同占位符上的同一个逻辑动态维分配不同内部符号，并可能产生额外辅助符号。`runtime/compile.py` 收集所有显式声明维的符号并统一映射到 T 或 B，不再要求整个导出只有一个范围符号；没有运行期绑定来源的辅助符号仍按包络常量处理。

## 主要修改

- `runtime/compile.py`：decode 导出动态 B；`capture_shape_exprs` 同时支持逻辑维 T/B；资源包络仍取 `B_max`。
- `runtime/executor.py`：`_exec_group_batched` 只在静态 prefill 或旧静态 decode 中补影子；新 decode 传实际 B。
- `runtime/scheduler.py`、`runtime/shape_bind.py`：按形状环境绑定 T/B，不再只支持 T。
- `runtime/exec_plan_gen.py`：通信行数按形状环境求值；主机算子的符号字面参数按实际 B 重算；依赖 B 且可安全截行的非专家主机通信结果也按实际行数返回。
- `runtime/kernels.py`：注意力位置统一按实际 batch 展开，兼容动态单行列表和原有单请求标量。
- `backend/hal_numpy.py`：执行上下文和全局绑定路径都保存实际 B，并统一暴露 `bound_shape_env`。
- `comm/plan.py`：动态通信轴识别 T/B。
- `genesim_bridge/placement_export.py`：写出并校验 `decode_dynamic_batch`。
- `genesim/src/scheduler/gene_sim_scheduler.py`：兼容旧 version 4；动态 decode 的可合并、精确分派和逐行服务均按真实行数计费，静态 prefill 不变。

## 验证

已完成的测试：

- `tests/test_compile_batch_size.py`：12 项通过，覆盖 B=2 多辅助符号导出、B_max 资源约束和动态 B 表达式。
- GeneSim `pipeline_execution`：98 项通过，覆盖动态 decode 实际行成本、逐行服务无影子、MoE exact 实际专家行成本，以及静态 prefill 包络不变。
- GeneSim `compiler_placement`：189 项通过，覆盖新字段类型、新旧 version 4 兼容和注册表重建。
- GeneSim 完整 simulator 测试：45/45 个测试文件通过。
- 编译器动态形状、多请求、MoE exact、通信和并发契约相关测试：103 项通过。
- `tests/test_kernels.py`：32 项通过。
- `tests/test_dynamic_moe_binding.py` 与 `tests/test_shape_binding.py`：13 项通过，覆盖动态 T 主机包络不被动态 B 绑定误收缩。
- 并发、抢占与多请求端到端补充测试：46 项通过。
- 编译器完整 `tests/`：首次运行覆盖约 53%，无失败、仅有跳过，但一小时工具上限触发超时；正在从 45% 位置分三段重叠续跑，尚不能记为全量通过。

## 限制

- prefill 仍有影子行；不同长度 prefill 仍按实际长度分组。
- 峰值显存不随实际 B 降低，因为设备资源按 `B_max` 静态规划。
- 当前数值证据来自 CPU/tiny 模型和 Numpy 后端；尚未运行 7B、CEVA/GC 或真实硬件。
- 动态 decode 减少无效行，不等价于所有算子都按行数线性加速；固定成本与逐行注意力仍按各自执行语义计算。

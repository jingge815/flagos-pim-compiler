# 设计：多 batch 与 MoE exact dispatch 提交审计（2026-11-26）

## 一、方法

采用“提交链 + 当前净效果”双层审计：先按 `git log --reverse` 和 `git show` 理解每个提交，再在当前 HEAD 沿真实入口检查最终代码。净 diff 会掩盖中途修复，因此 exact、窗口、调度、sidecar 和 M2 至少各抽查一个引入提交及后续修复提交。

执行分为五个工作包：

1. W1 exact 数值与内存：`contracts`→`runtime/kernels.py`→`runtime/exec_plan_gen.py`→`memory`→PP/EP。
2. W2 多 batch 执行：`runtime/materialize.py`→窗口池→wave/KV→静态 B→vLLM 调度。
3. W3 跨仓契约：导出侧 `CompiledModel`/sidecar 与 GeneSim 加载、C1–C5、IR 指纹和 exact 元数据对查。
4. W4 GeneSim M2：分组、合并算子、成本对账、事件完成、transfer、时间线和 summary。
5. W5 修复收敛：每个确认问题先最小复现，再 grep 同类入口，根因修复、定向测试并更新实施文档。

## 二、重点不变量

- exact：每专家只处理自己的 `k_e` 行，零命中不提交工作；PP/EP 只访问宿主段，归约无竞态；compact 地址复用不跨生命周期。
- 静态 B：真实行与影子行严格区分；只对真实行采样和推进；每行 position、块表和 KV 长度独立；prefill 补齐不暴露给注意力。
- 多 wave：后波准入看到前波 KV 预留；不同窗口激活/块表不冲突；调度策略只改性能，不改 token。
- sidecar：数值只从编译蓝图派生，仿真端不信任调用方自报；C1–C5 在实际运行入口统一执行。
- MoE 语义三方同源：v4 导出且 `compiled` 存在时，以 `compiled.moe_execution or None` 为唯一编译真源；独立参数和 IR 声明必须与蓝图一致，MoE 只接受 `exact_dispatch`，任何三方错配或已删除语义都在写盘前拒绝。`compiled=None` 的 v3 及非 MoE 合法路径保持兼容。
- M2：只允许同资源、同 op、同 phase、同 tq 的不同请求合并；固定成本一次，线性成本按成员求和；exact MoE 不进入该路径。
- M2 包络计费（用户 2026-11-26 定案）：静态 B>1 时，不足 B 人的组也按 B 包络计线性成本，包含编译器实际执行的影子行；固定项仍只计一次。
- 静态 B prefill 物理形状：保留编译器 `[B,prefill_seq_len]` 的完整包络执行。sidecar 必须从 `CompiledModel` 增传 `prefill_seq_len`，GeneSim 的合并、逐行、exact、PIM trace repetitions、最终 profile 和资源账统一按 `B×prefill_seq_len` 计费；decode 与 B=1 动态 T 不变。

## 三、验证方案

优先使用当前 HEAD 已有证据：编译器 16 个相关 pytest 通过；GeneSim `pipeline_execution` 53、`config_loader` 40、`compiler_placement` 159 通过。代码被修复后，仅重跑受影响测试。

可用命令：

```bash
cd /data/fjg/pengcheng/flagOS/flagos-pim-compiler
source /data/fjg/pengcheng/flagOS/flagOS-installed/pytorch/env-pytorch.sh
python -m pytest tests/test_group_execution.py tests/test_compile_batch_size.py \
  tests/test_sidecar_concurrency.py tests/test_ir_cost.py -q

cd /data/fjg/pengcheng/flagOS/genesim
./run.sh --test pipeline_execution
./run.sh --test config_loader
./run.sh --test compiler_placement
```

新发现优先写 tiny/纯函数/假 HAL 探针或单元测试。禁止全量 pytest、7B 长跑、CEVA/GC 和真硬件验证。报告必须区分实际运行、复用已有证据和仅读码推断。

## 四、交付

每轮生成 `review-multi-batch-exact-20261126-roundNN.md`；修复就地更新 `implement-multi-batch-exact-20261126.md`；循环通过后生成技术文档。所有修复保持未提交，评审角色不得修改 docs 以外文件。

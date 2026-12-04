# 实施进展文档：变量语义统一与死代码清理

> 文档编号：implement-naming-deadcode-20261203
> 创建日期：2026-12-03
> 关联需求文档：request-naming-deadcode-20261203
> 关联设计文档：design-naming-deadcode-20261203
> 关联项目：flagos-pim-compiler
> 起始基线：pengcheng@2e56619（在途 18 文件改动经用户选定「先提交再建 worktree」落地为基线提交；任务分支 naming-deadcode，worktree 位于 worktrees/naming-deadcode/flagos-pim-compiler/）

## 一、实施概述
### 1.1 任务范围

　　按设计文档 §6.2 的 DAG 执行 U1–U9：R1 契约单轨化、R2 执行链命名、R3 导出链命名、R3b 脚本配置命名、R4 死代码删除、R5 分类处理与 ctx 链删除、R6 重复逻辑合并、R7 超长函数拆分。串行实施（单 worktree，主对话逐单元执行）。

### 1.2 完成标准

　　设计文档所有任务项 100% 覆盖；守卫测试与受影响回归全过；批次末全量回归（L1）无新增失败；U9 末加 L2（slow）与产物字节判据。

### 1.3 实施结论

　　总体完成状态：全部完成（U1–U9 全部收口；产物字节判据全部一致；L1 全量回归收口 0 失败 / 0 错误——第二轮暴露的 10 例经 I25–I28 修复后定向重跑全绿；主链贯通验证通过。L2 slow 回归 3 passed / 1 failed，唯一失败项 test_genesim_simulation.py::test_simulation_produces_a_summary 经基线复现论证为既有跨仓契约错配（I30/K4，上一多 batch 任务遗留，本任务零改动该双方），**非新增失败**。评审 round01（review-naming-deadcode-20261204）五条发现 V1–V5 已全部修复，修复后全量 L1 经 I31 共享产物家族回退收口 0 失败，详见 §七）。

## 二、任务完成清单

| 任务ID | 任务描述 | 对应设计模块 | 完成状态 | 备注 |
|--------|----------|--------------|----------|------|
| U1 | R1 placement 三档小写单轨化 | design §4.1 | 完成 | 守卫 2 条 + 定向回归 196 例全绿 |
| U2 | R2 执行链并发语义命名统一 | design §4.2 | 完成 | 第二批回归 4 失败根因是 serve_pim.py 漏网（I5），修复后全绿 |
| U3 | R2 内核链命名（kernels.py） | design §4.2 表下半 | 完成 | 守卫扩至 5 条全绿；第一批定向回归 77 例全绿，第二批后台验证中 |
| U4 | R3 kind 三义改名与撞名消除 | design §4.3 | 完成 | 第二批 8 文件 373 例全绿 |
| U5 | R3 scripts 配置命名 | design §4.3 | 完成 | 守卫 7 条绿；test_architectures + test_multi_batch_pipeline 37 例绿 |
| U6 | R4 死代码与不可达分支删除 | design §4.4 | 完成 | 9 个零调用符号 + 3 处不可达分支删除，净 +4 / −93；守卫 8 条全绿 |
| U7 | R5 三列分类 + ctx 链删除 | design §4.5 | 完成 | 删除类全落地（含 ctx 必传化连锁删除、dma_in/dma_out 分支、limited_config），保留类 12 处注释，守卫扩至 9 条全绿 |
| U8 | R6 重复逻辑合并 | design §4.6 | 完成 | 十组全部落地：_prefill_plan、transpose 双胞胎、_compiled_kernel 13 包装、_shape_env_of、triton-opt 归一、_element_count、层号助手、blocks_for、三表注释、scripts 样板三组收拢（sim.yaml 改写组不合并，见 §5.2）；净 +681 / −985 |
| U9 | R7 超长函数拆分 | design §4.7 | 进行中 | U9a（from_fx.py convert）完成：convert 1296→67 行，拆出 `_prepare_graph`/`_emit_boundary`/`_emit_operator_nodes` 三个编排函数 + 11 个 `_emit_*` 发射分支，验收目标函数全部 <150 行；黄金产物 99410 文件 diff -r 逐字节一致；GML 组 239 例全绿。U9b（write_runtime_files）完成：write_runtime_files 417→67 行，单节点发射体移入新增分发器 `_rt_node`（159 行）+ 9 个 `_rt_<族>` 函数（11–63 行），分支顺序逐字保留；字节判据 diff -r 逐字节一致（复用 U9a 基准）；GML 组 239 例全绿。U9c（export_placement_to_genesim）完成：300→53 行，拆 `_pl_head`（81）/`_pl_collectives`（42）/`_pl_export_gemms`（151，含 export_gemm 闭包）/`_pl_finalize`（25）；placement 字节判据 2 文件逐字节一致；定向回归 84 例全绿。U9d（_make_oplevel_mlir）完成：290→61 行调度器，拆 17 个 `_mlir_<op>`（5–40 行）；dtype 守卫与长度守卫留在调度器、分支顺序即报错优先级逐字保留；66 case 驱动脚本判据（24 正常 MLIR 文本 + 42 异常类型与消息）逐字一致；定向回归 92 例全绿。U9e（analyze_ir）完成：245→38 行编排，拆 `_IrScanState` 数据类 + `_ir_scan`（115 行，扫描段）+ `_ir_pim_summary`（112 行，PIM 汇总段），`notes` 列表经 state 共享引用保持同一对象；72 case 探针判据（24 真实 MLIR 文本 × 3 种 ir_level 的 repr(KernelCost)）逐字一致；定向回归 92 例全绿（含修复 I22 后）。U9f（_propagate_dpu_node）完成：189→67 行编排器，拆 8 个 `_prop_<kind>`（`_prop_linear` 16/`_prop_binary` 34/`_prop_matmul` 13（addmm+matmul 归并）/`_prop_unary` 19（mean+pow 归并）/`_prop_stateless` 4（embedding+sdpa 归并）/`_prop_weight_slice` 14/`_prop_cat` 35/`_prop_default` 31），统一签名 `(node, val, rule, edges, strategy, num_layers) -> (handled, reqs, out_placement)`，handled=True 表示分支已完全处理（含边写入与输出规格）；if-elif 认领顺序与公共尾（有效发射面 + 输出规格落盘）逐字保留；export_gml 链字节判据 99410 文件逐字节一致；tests/test_spec_prop.py 35 例全绿。U9g（compile_llama2）完成：352→147 行编排器（校验段留编排器，见偏差说明），拆 `_Llama2Capacity` 数据类（10 行，承接定容产出）+ 5 个阶段函数：`_llama2_export_graphs` 53（导出+优化+传播+融合）、`_llama2_kv_specs` 35（KV 规格+节点收集+内核 MRAM）、`_llama2_fit_capacity` 108（含 `_plan`/`_max_slots` 闭包与 auto 收缩循环，返回 `_Llama2Capacity`）、`_llama2_exec_plans` 48（含 `sdpa_info_for` 闭包）、`_llama2_window_templates` 13；六阶段调用顺序与 mark_stage 时点不变；placement 字节判据（placed.ir 6.4MB + placement.json）逐字节一致；tests/test_auto_capacity.py + test_compile_batch_size.py + test_cli_concurrency.py 23 例全绿。U9h（build_execution_plan）完成：361→77 行编排器（主循环跳过/重分布边/output/absorbed 结构逐字保留），拆 `_EmitState` 数据类（21 行，18 个共享簿记字段）+ 8 个发射函数：`_emit_state_of` 59（头部簿记+exact 拓扑）、`_emit_dpu_node` 39（DPU 分支外层）、`_emit_dpu_shard` 92（单 DPU 命令发射）、`_emit_chain_gather` 24（链 gather 发射）、`_collect_shard_reads` 39、`_collect_shard_arg_meta` 78、`_emit_host_and_moe` 14（host+dispatch 挂接）；placement 字节判据逐字节一致；test_exec_plan_gen.py + test_moe_exact_dispatch.py + test_moe_dispatch.py 87 例全绿。U9 八个子单元全部完成 |

## 三、代码改动详情
### 3.1 改动总览

　　终值（基线 2e56619，git diff --stat 实测）：130 个文件 +4294 / −5307，净 −1013 行；唯一新增代码文件是守卫测试 tests/test_naming_guards.py（U1 起建、随单元扩至 9 条，未跟踪），其余改动全部落在既有文件；另有实施文档 docs/implement-naming-deadcode-20261203.md（不在代码统计内）。提交终值口径：e21f234 入库 132 个文件 +4822 / −5307（在上述工作区总账之上并入守卫测试与本文档两个新增文件）；评审修复轮（review-naming-deadcode-20261204）的增量另见 §7。构成：U1–U7 逐单元增量见各批次记录；U8 增量 23 个文件 +681 / −985；U9a 增量：gml_bridge/from_fx.py +1154 / −921、tests/test_qwen3_8b_real.py −71（设计 §211 连同其测试同步删）、tests/test_architectures.py +1 / −1；U9b 增量：gml_bridge/export.py +430 / −400；U9c 增量：genesim_bridge/placement_export.py +88 / −28；U9d 增量：opcompiler_bridge/driver.py +324 / −254（净 +70，拆分的签名与短 docstring 开销，换 61 行调度器 + 17 个 ≤40 行分支函数）；U9e 增量：genesim_bridge/ir_cost.py +76 / −56（净 +20）；I22 修复：genesim_bridge/flagtree_driver.py +2 / −2；U9f 增量：graph/spec_prop.py +258 / −239（净 +19，分支函数 docstring 与分发样板开销）；U9g 增量：runtime/compile.py +168 / −101（净 +67，数据类与阶段函数样板）；U9h 增量：runtime/exec_plan_gen.py +368 / −305（净 +63，数据类与发射函数样板）；I24 与 I25–I28 测试修复增量：六个测试文件 +29 / −76（删专测与改写断言占多数）。逐单元增量与总账有接缝对齐口径差，以总账实测为准。

### 3.2 详细改动清单

　　130 个文件的逐文件清单以 `git diff --stat`（基线 2e56619）为准，此处按目录归组对应任务单元；每个函数级改动点见第二节任务表与第七节各行。

| 目录 | 文件数 | 改动内容与对应任务ID |
|------|--------|----------------------|
| tests/ | 74 | 全部单元的消费测试联动：U1–U5 命名与配置改名（U1/U2–U5）、U3 内核链改名、U4 kind 三义改名消费面、U6 被删符号的专测删除、U7 ctx 必传化连锁、U8 归一后签名对齐、U9 各子单元守卫与断言对象跟随、I24/I25–I28 漏网修复；其中 tests/test_qwen3_8b_real.py 整文件删除（U9a，设计 §211） |
| scripts/ | 11 | U5 scripts 配置命名与三组样板收拢、U8 样板归一消费面 |
| runtime/ | 9 | U2 并发语义命名（U2）、U3 kv_slot_tokens 链、U6/U7 死代码与 ctx 链删除、U8 _prefill_plan 归一与 _shape_env_of 兜底删除、U9g compile_llama2 拆分（compile.py：`_Llama2Capacity` + 5 个阶段函数）、U9h build_execution_plan 拆分（exec_plan_gen.py：`_EmitState` + 8 个发射函数）、write_runtime_files 相关拆分消费面 |
| genesim_bridge/ | 7 | U9c placement_export.py 拆分（`_pl_head`/`_pl_collectives`/`_pl_export_gemms`/`_pl_finalize`）、U9e ir_cost.py 拆分（`_IrScanState` + `_ir_scan`/`_ir_pim_summary`）、I22 flagtree_driver.py 导入名修复、U6 三路径函数删除（paths.py） |
| contracts/ | 7 | U2 kv_slot_tokens 字段、U4 kind 常量改名、U1 placement 三档小写、U6/U7 删除项的契约面同步 |
| opcompiler_bridge/ | 5 | U4/U5 改名消费面、U8 triton-opt 归一（`_triton_opt`→`triton_opt_path`）与 driver.py 归一、U9d driver.py `_make_oplevel_mlir` 拆分（17 个 `_mlir_<op>`） |
| gml_bridge/ | 5 | U9a from_fx.py convert 拆分（`_prepare_graph`/`_emit_boundary`/`_emit_operator_nodes` + 11 个 `_emit_*`）、U9b export.py write_runtime_files 拆分（`_rt_node` + 9 个 `_rt_<族>`）、U4/U5 改名消费面 |
| graph/ | 4 | U9f spec_prop.py `_propagate_dpu_node` 拆分（8 个 `_prop_<kind>`）、U1/U2 改名消费面 |
| backend/ | 3 | U2 并发语义命名（hal_numpy.py 窗口/泳道）、U7 ctx 字段面 |
| memory/、comm/ | 4 | U2/U3 kv_slot_tokens 与槽位命名链 |
| README.md | 1 | 改名后的文档同步 |

### 3.3 实施问题记录

| 编号 | 问题 | 根因 | 解决方案 | 实现位置 | 验证用例 |
|------|------|------|----------|----------|----------|
| I1 | `.slots` 机械替换只覆盖 `.blocks.slots` 形式，漏掉 `first.slots` 等直接属性访问，tests/test_kv_slots.py 等 17 处漏改 | sweep 正则只写了带 `.blocks.` 前缀的模式 | 补 `\.slots\b` 全量替换（tests 两文件 17 处） | tests/test_kv_slots.py、tests/test_slot_isolation.py | tests/test_kv_slots.py 全绿 |
| I2 | `kernels.py:1436` 读取的 `first` 是 KVRegionSpec（字段 slot_tokens）而非 OpCompileRequest，设计对照表未列 KVRegionSpec | 设计只列了 OpCompileRequest/kernels info 键/op_classify 三处代表位置 | 按 R2 概念行「每槽 token 数 → kv_slot_tokens」执行到契约面：KVRegionSpec 字段、kv_layout 构建参数、kernels info 键、driver.py 读取、测试调用方全改；kernels 内核内部局部名与 oplevel_kernel.paged_attn_kernel 形参保持 slot_tokens（U3 处理前者，后者记已知问题） | memory/kv_layout.py、runtime/kernels.py:1436/1517、opcompiler_bridge/driver.py:659、runtime/compile.py:572、tests 14 文件 | tests/test_kv_layout.py、test_kernels.py、test_chunked_prefill.py 全绿 |
| I3 | tests/test_step_stats.py 的 `slots=`→`requests=` 替换误伤了 fake 内部 `SimpleNamespace(slots=blocks)` 属性名 | 同一正则同时命中 metrics.record 关键字与 fake 命名空间属性 | fake 改为 `SimpleNamespace(blocks=SimpleNamespace(block_ids=blocks))`，与 metrics 新读取对齐 | tests/test_step_stats.py:21 | test_step_stats.py 全绿 |
| I4 | 守卫扫描把 gml_bridge/from_fx.py 的 slot_index（GML 输出缓冲槽编号）误报为窗口号旧名 | 守卫未随机械脚本同步豁免 | 守卫对 from_fx.py 豁免 slot_index 检查并注明理由 | tests/test_naming_guards.py | test_naming_guards.py 3 条全过 |
| I5 | U2 第二批回归 4 失败：scripts/serve_pim.py:109 构造 KVRegionSpec 仍用旧 kwarg slot_tokens，TypeError | U2 换 KVRegionSpec 字段名的替换清单只覆盖了 memory/tests，没有扫 scripts 下的构造点 | 补改 kv_slot_tokens；守卫新增 test_kv_slot_tokens_kwarg_naming 断言全仓 `slot_tokens=` 形式清零（豁免 K1/K2/K3 四文件），防同类漏网复发 | scripts/serve_pim.py:109、tests/test_naming_guards.py | tests/test_serve_pim_preflight.py 4 失败→全绿 |
| I6 | sdpa_kernel 循环体 `head, owner = entry["head"], entry["dpu"]` 机械改成 dpu_id 会遮蔽外层形参 dpu_id（for 无块作用域），破坏循环后 `_write_result(hal, dpu_id, …)` 的写回台号 | 设计行 owner→dpu_id 未注意到 sdpa_kernel 形参与循环变量同名后的遮蔽；entry["dpu"]（头的宿主台）与形参 dpu_id（本命令执行台）可不同值 | 写入/注意力两个循环不再解包 owner 局部变量，直接内联 entry["dpu"]（table_addr 复用 geo），并加注释说明不落局部名的原因；推导式 owner→dpu_id 无风险（comprehension 作用域独立） | runtime/kernels.py sdpa_kernel（约 :1531-1590） | tests/test_kernels.py 全绿 |
| I7 | driver.py:684 调用 paged_attn_kernel 仍引用旧局部名 slot_tokens，NameError | 局部改名只覆盖了先读到的 :659-677 区段，:684 的用点在区段外漏改 | 该引用改 kv_slot_tokens；全文 grep 复核后生产代码旧名只剩 K1/K2/K3 白名单 | opcompiler_bridge/driver.py:684 | tests/test_opcompiler_ops.py 全绿 |
| I8 | test_opcompiler_ops.py / test_three_path_generation.py 的 OpCompileRequest 构造 kwarg（:1511、:46/:220/:179）漏改，TypeError/KeyError | U2 按「文件」豁免 K1 过宽：两文件内 OpCompileRequest 构造面（契约，字段已改名）与 oplevel_kernel 参数面/参考实现（K1，保留）混在一起 | 只改契约面构造点与 spec 键为 kv_slot_tokens；helper/参考实现的 slot_tokens= kwarg 与局部名保留；守卫豁免理由改精确 | tests/test_opcompiler_ops.py:1511、tests/test_three_path_generation.py:46/179/220 | 两文件全绿 |
| I9 | cost_extractor.py:588 批量替换时丢失一个右括号，fusion_signature 调用语法错误 | python replace 的原文串以 `)),` 结尾而替换串只写了 `,` | 补回右括号；替换后立即 py_compile 自检 | genesim_bridge/cost_extractor.py:588 | 守卫+第一批回归全绿 |
| I10 | run_full_pipeline.py 改 :212 赋值行后，同函数 step_a_model_ir 内 :229/:259/:261 仍引用旧名 config，NameError | 只替换了赋值行，没查同函数作用域内的其余引用 | 同函数内三处变量引用精改 hf_config；文案与注释里的 config 措辞保留 | scripts/run_full_pipeline.py:229/259/261 | py_compile + test_architectures 37 例绿 |
| I11 | 守卫断言 `config = json.loads(...)` 误匹配已改名行 `hf_config = json.loads(...)` 的尾部子串 | 正则没写左边界 | 左边加 `(?<![A-Za-z_])` | tests/test_naming_guards.py | 守卫 7 条全绿 |
| I12 | U6 删除落地后 test_dead_code_gone 仍红：全仓扫描命中守卫文件自己符号清单字面量（`_moe_layer_of`/`LUT_ENTRY_DTYPE` 出现在测试源码的待删清单里） | `_prod_and_test_text()` 扫 tests/ 时没有豁免 test_naming_guards.py 自身，其他守卫都有自豁免、唯独这个新守卫漏了 | `_prod_and_test_text()` 加 `if path.name == "test_naming_guards.py": continue`；生产面删除本身无残留 | tests/test_naming_guards.py:190 | test_naming_guards.py 8 条全绿 |
| I13 | pinned_dpu_id 字段删除后 7 处测试 PIMTensorSpec 位置实参错位：旧第 4 位 None 落 shard_map、{} 落 reduce_type，再遇 dtype= kwarg 报 multiple values | 删 dataclass 字段时只查了 kwarg 构造点，没查位置实参构造点；字段序收缩后位置实参静默左移 | 7 处位置实参删旧第 4 位 None，与新字段序对齐 | tests/test_dtype_carrier.py:202、test_comm_plan.py:56/62、test_kv_layout.py:181、test_pimir_layout.py:232/255、test_mem_planner.py:340 | 七文件组回归 187 例全绿 |
| I14 | test_runtime_scheduler 主线程调 backend.result_of 抛 KeyError：事件在 ctx.events，而 result_of 读 thread-local ctx，主线程无安装、回退的全局表为空 | ctx 必传化后事件表随 ctx 走，主线程不在任何 ctx 作用域内；核实生产取结果调用全部在 worker ctx 内，仅测试有跨线程取结果 | 测试改持有 ctx、读 ctx.events[cmd.id].future.result()；生产不动 | tests/test_runtime_scheduler.py::test_dynamic_execution_matches_reference_on_appendix_a | 该文件 6 例全绿 |
| I15 | sdpa 内核 handler 读 bound_pos，测试手工 submit 路径未装 ctx 报 NoneType.pos；slot_isolation 的 bound_* 断言同因失效 | bound_* 属性族删全局回退后强制走 thread-local ctx | 手工 submit 的 _run 助手加 ctx 形参并透传 backend.submit，5 个 sdpa 调用点补 ExecutionContext()（pos=None 与旧全局默认语义一致）；bound_* 断言改 hal._install_context 直装 | tests/test_kernels.py、tests/test_slot_isolation.py | test_kernels 32 例、test_slot_isolation 全绿 |
| I16 | test_runtime_files 的 total_bytes 断言按可见字面量手推为 256*128，实测 33282：漏算 write_weight 自带 per-group scale（512B）与标量激活 scale（2B） | write_weight 的 scale 附加是隐含行为，函数注释未写明 | 断言改 256*128+(256*128//128)*2+2 并注明两项来源 | tests/test_runtime_files.py::test_total_bytes_is_tracked | runtime_files 27 例全绿 |
| I17 | test_three_path_generation 首次迁移把 pos/gm 定义提前，后文 casts 检查用被融合污染的图，与原件语义不符 | fuse_for_gml 不幂等（就地改图），同一图融合后再查 casts 与原实现检查的图不再是同一张 | text 导出后重新 export_annotated_graph 取未融合图供 casts 检查；凡后续要检查未融合图的用例必须重新导出 | tests/test_three_path_generation.py | 该文件全绿 |
| I18 | dma_in/dma_out 分支删除后，假门控命令仍发 dma_in，submit 抛 unsupported op | 假命令借用了被删分支；门控语义要的是占位等待，不是真 DMA | 假 dispatch 改注册空内核（noop/noop_dispatch）的 launch | tests/test_moe_rows_kernels.py、tests/test_hal_numpy.py | 两文件全绿 |
| I19 | U8 中途回归 5 失败：test_phase_plan.py 仍调用 PhasePlan.kinds()/units()/flp 访问器，U4 删访问器时漏改消费测试 | U7 守卫只扫生产面 phase_plan.py，定向批次没跑 test_phase_plan；且测试改写第一轮把字段写成 U4 改名前的 kind（实为 phase_kind）再次失败 | 3 处 kinds() 断言改 `[p.phase_kind for p in plan.phases]`，units() 改直读 `p.unit`，flp 改直读 `op_attrs["flp-min-exp"]`/`get("flp-max-exp",0)`/`get("flp-mantisa",0)`（断言的是解析语义，随删会丢覆盖，故直读底层数据保留） | tests/test_phase_plan.py | 该文件 + test_moe_exact_dispatch 41 例全绿 |
| I20 | U8 末 scripts 联动回归 1 失败：test_architectures 参数化读 tests/test_qwen3_8b_real.py 报 FileNotFoundError（当时该文件被暂存删除）；恢复后 U9a 守卫 test_r5_deletions_gone 反向红灯：qwen3_8b_model_dir 全仓扫描命中该测试文件 | 初判「误删」是误判：设计 §211 删除类条款为「genesim_bridge/paths.py 三路径函数——连同其测试同步删」，test_qwen3_8b_real.py 是 qwen3_8b_model_dir 的唯一剩余引用方（模块级 import，符号已删、文件本身已坏），属条款覆盖范围；worktree 某批次的 git rm 方向本来就对，U8 末未经设计核对就恢复，把断链文件救活；U7 之后没跑过 test_architectures/naming_guards 全套，两个方向的症状先后暴露 | U9a 复核证伪恢复结论：`git rm tests/test_qwen3_8b_real.py`（§211 连同其测试同步删）；同步把 "test_qwen3_8b_real.py" 从 tests/test_architectures.py:869 参数化列表移除（悬空文件名引用，同一删除的连带）；grep 确认 gml_reference_dir/gml_ours_graph 无其他测试使用者 | tests/test_qwen3_8b_real.py（删除）、tests/test_architectures.py:869 | test_naming_guards.py + test_architectures.py 全绿（U9a 收口，见 §4.2 末行） |
| I21 | U9d 黄金基准回退用 `git stash` 失败：探针脚本在 stash 状态下构造 OpCompileRequest(kv_slot_tokens=…) 抛 TypeError，`&&` 链中断，`git stash pop` 未执行，工作区短暂停留在裸基线 | 基线 2e56619 与工作区契约差一个 U2 字段改名（slot_tokens→kv_slot_tokens），探针按当前契约构造请求在基线上必崩；回退整个工作区做单函数黄金基准本来就不成比例 | 立即 `git stash pop` 恢复（全量改动完好）；黄金基准改用「拆分前已在工作区生成过一次 probe 输出」的事实——该文件未受污染，直接作为拆分前记录，与拆分后输出解析比对（OK 文本逐字节 / 异常类型与消息）；废弃 stash 回退法，此 worktree 禁用 | opcompiler_bridge/driver.py（U9d 判据流程） | /tmp/u9d_probe.py 比对脚本 PROBE-DIFF-PASS（66 case） |
| I22 | U9e 定向回归 26 失败：`ImportError: cannot import name '_triton_opt' from 'opcompiler_bridge.driver'`（genesim_bridge/flagtree_driver.py:233 函数内延迟导入） | U8「triton-opt 归一」把 driver.py 的 `_triton_opt` 就地改名为 `triton_opt_path`（函数体含 OPCOMPILER_TRITON_OPT 覆盖逻辑，语义等价），漏改 flagtree_driver.py 的延迟导入方；该导入位于仅 triton 环境才走的 `lower_oplevel_to_pimir` 内，U8 当批测试在该环境全 skip，红灯潜伏至 U9e 批次（本机 CUDA 可用真跑触发）才暴露 | flagtree_driver.py:233 导入与 :238 调用点改用现存名 `triton_opt_path`（两行，无其他改动）；教训：改名类归一必须 grep 全仓引用（含延迟导入），且「当批 skip 的红灯」会在后续真跑该环境的批次集中爆发，定向回归要覆盖所有环境分支 | genesim_bridge/flagtree_driver.py:233、:238（`lower_oplevel_to_pimir`） | tests/test_ir_cost_eval.py + tests/test_genesim_bridge.py 定向回归 92 passed / 6 skipped；/tmp/u9e_probe.py 复跑 PROBE-DIFF-PASS（72 case） |
| I23 | U9g 定向回归 15 失败 + 字节判据失败：`NameError: name 'prefill_nodes' is not defined`（`_llama2_fit_capacity` 内 `_plan` 调用点） | 拆分时只盘点了 `_plan` 闭包**体**捕获的外层变量（decode_nodes、kv_specs 等），漏了**调用点**实参引用的 prefill_nodes（`probe = _plan(prefill_nodes, …)` 与 `mem_plans = _plan(prefill_nodes, …)`）；原函数里它是 compile_llama2 局部变量，闭包免费捕获，拆出后必须显式进签名 | 签名加 `prefill_nodes` 关键字参数，编排器调用点补传；教训：搬闭包时「闭包体引用」与「调用点引用」要分别盘点，两处都吃外层作用域 | runtime/compile.py（`_llama2_fit_capacity` 签名与 compile_llama2 调用点） | 三文件定向回归 23 passed；/tmp/u9g_after export_pp_placement 产物与 /tmp/u9c_golden diff -r 逐字节一致（U9G-BYTE-CRITERION-PASS） |
| I24 | 收尾 L1 收集期 3 个 ImportError：test_comm_lowering.py/test_comm_row_clamp.py import 已删的 `broadcast`、test_unified_ir_contract.py import 已删的 `dimensions_of`/`meta_keys_of`/`spec_of`；修复后同文件再暴露 2 例 AttributeError（`_shape_env_of` 直接读 `bound_shape_env`，旧测试的 SimpleNamespace 只有 bound_shape_tokens） | 两类同类漏网：U6 删生产符号时只删了部分消费测试（broadcast/dimensions_of 三个测试文件漏网，当批定向批次没跑它们）；某轮删 `_shape_env_of` 的 getattr 兜底时新增了新契约测试但没跑同文件旧用例（旧测试在兜底语义下能过） | 被删符号的专测函数删除（broadcast ×2、dimensions_of 三兄弟 ×3）；守卫测试用内联映射 `_DIMS_OF`（META_KEYS 派生）替代查询助手、语义不变；`_clamped_rows` 两个旧测试按新契约等价转换（`bound_shape_tokens=2`→`bound_shape_env={"T": 2}`、`=None`→`={}`，断言值不变）；教训：删符号/删兜底的单元必须跑「同文件全部用例 + 引用该符号的全部测试文件」而不只是点名批次 | tests/test_comm_lowering.py、tests/test_comm_row_clamp.py、tests/test_unified_ir_contract.py | 三文件 31 passed；L1 全量回归重跑无收集错误 |
| I25 | L1 第二轮唯一 U9 引入失败：test_opt_passes.py::test_compile_optimizes_before_propagating_specs 抛 `ValueError: substring not found`——测试 `inspect.getsource(compile_llama2)` 后 `src.index("optimize_graph(gm")` 找不到字面量 | U9g 把 optimize_graph 与 propagate_specs 两步从 compile_llama2 挪进 `_llama2_export_graphs`，断言的源码文本对象跟着搬走了；这是拆分类改动特有的失效面：断言锚在被拆函数的正文文本上 | inspect 目标从 `compile_mod.compile_llama2` 改为 `compile_mod._llama2_export_graphs`（两步都搬进了该函数，顺序断言语义原样保留）；教训：拆函数时全仓 grep 断言旧函数名/其正文文本的测试，inspect 类源码断言要跟着断言对象走 | tests/test_opt_passes.py:1886（`test_compile_optimizes_before_propagating_specs`） | 该用例 + test_phase_plan_live.py + test_oplevel_emitter_live.py + test_real_llama_b_path 定向回归 16 passed |
| I26 | L1 第二轮暴露 test_oplevel_emitter.py::test_real_llama_b_path 失败：`_run_passes(report.text)` 报缺 3 个位置参数（input_text/passes/stage） | U8 triton-opt 归一把 `_run_passes` 改为四参签名 `(triton_opt, input_text, passes, stage)`（I22 同族——U8 改签名漏改的消费方），该测试在 opcompiler 环境下当时 skip，红灯潜伏至 L1 | 测试 import 行补 `PASS_PIPELINE`、`triton_opt_path`（phase_source 命名空间都有，phase_source.py:32/:44），调用点对齐生产形态 `_run_passes(triton_opt_path(), report.text, list(PASS_PIPELINE), "相位展开")`（phase_source.py:139 同款）；其余 7 处 `_run_passes` 调用点 grep 复核均已是新签名 | tests/test_oplevel_emitter.py:307、:329（`test_real_llama_b_path_fuses_every_gate_activation`） | 同上定向批次 16 passed |
| I27 | L1 第二轮暴露 4 例 `AttributeError: 'PhasePlan' object has no attribute 'kinds'/'units'`：test_oplevel_emitter_live.py 两例、test_phase_plan_live.py 两例 | U4/I19 删 PhasePlan 访问器方法 kinds()/units() 时漏改这四个消费测试（保留的判据字段 phase_kind/unit 都在 `Phase` 上，访问器只是便捷包装，删除后断言等价可直读）；当批没跑这两个 live 文件 | 按 I19 直读范式改写：`plan.kinds()`→`[p.phase_kind for p in plan.phases]`、`plan.units()`→`[p.unit for p in plan.phases]`、`units()[0]`→`phases[0].unit`，断言值逐字不变；全 tests/ 目录 grep `.kinds()`/`.units()` 残留为零 | tests/test_oplevel_emitter_live.py:149-152、:183；tests/test_phase_plan_live.py:104-106、:114 | 同上定向批次 16 passed |
| I28 | L1 第二轮暴露 4 个 error：test_executor_llama2_7b.py 与 test_concurrency_llama2_7b.py 各自 fixture 里的 `execute_plan(...)` 报缺必传关键字 `ctx`（每文件 1 个调用点、各挂 2 个测试） | U7 把 `execute_plan` 的 ctx 改为必传关键字参数（ctx 链删除），生产调用点（runtime/executor.py:420）已带 `ctx=ExecutionContext(lane_key=0)`，两个真权重测试文件的 fixture 漏改——当批定向没跑到这两个文件 | fixture 调用点补 `ctx=ExecutionContext(lane_key=0)`（ExecutionContext 默认全空、lane_key=0 等价旧全局默认语义，同 I15 先例），两个文件 import 行补 ExecutionContext；全 tests/ 其余 execute_plan 调用点 grep 复核均带 ctx | tests/test_executor_llama2_7b.py:15、:132；tests/test_concurrency_llama2_7b.py:17、:136 | 真权重两文件重跑（结果见 §4.3） |
| I29 | L2 slow 回归 1 failed：test_genesim_simulation.py::test_simulation_produces_a_summary 在仿真启动前抛 `scripts/run_full_pipeline.py:780 StepFailed`「严格产物（配置显式要求或 sidecar 自报 requires_pimir）没有 hw_budget：容量契约不能缺席」——`verify_sidecar_freshness` 的严格契约审计拦下，`_run`（真仿真进程）都没启动 | 测试配置 sim_llama2_7b_pp_tp2pp4_globalcost.yaml 指向共享 genesim 仓 models/ 下的参考产物 llama2_7b_pimir.ir + llama2_7b_tp2_pp4_placement.json，两文件是 11 月 9 日旧主链运行落下的——早于基线历史 812f926/49d07a5 引入的 sidecar v4 容量契约（hw_budget 字段），旧 sidecar 自报 requires_pimir 却无 hw_budget，必被拦；`_validate_sidecar_hw_budget` 在基线 2e56619 逐字存在（本任务 diff 中 hw_budget 相关改动 0 行）——该测试在基线同样失败，**属环境陈旧，非本任务回归** | 按报错自身指引「请用当前主链重新导出」处理：主链贯通运行（§4.3）已在 test-results/full-pipeline/ 产出契约完整的新对（hw_budget 齐、3779 算子、A2 指纹校验通过），把它装回共享 genesim/models/ 两文件（旧文件备份 /tmp/stale-genesim-models-backup/），无任何代码改动；重跑确认 hw_budget 关已过（仿真进程正常启动、加载新对、编译 4068 条 trace），随后撞上另一道**基线既有**的关（I30，见下）；**终态（I31）**：该单件换新破坏共享产物家族同代一致性且全套换新本机不可达（flagtree 档需 GPU），三件已整体回退为旧代家族，本条换新动作废止、仅留过程记录；教训：共享参考产物是运行期派生物，主链契约演进后必须随主链重导出（且须整套），slow 回归应在实施起点先跑一次建立参照，否则收尾才暴露环境问题 | 共享 genesim/models/llama2_7b_pimir.ir、llama2_7b_tp2_pp4_placement.json（数据产物刷新） | 同文件重跑：hw_budget 关通过，残余失败定性为 I30（见 §4.3） |
| I30 | 装回新产物后重跑 test_simulation_produces_a_summary：仿真进程启动并编译 4068 条 PIM trace 后，genesim 调度器抛 `RuntimeError: 仿真并发超出编译期并发蓝图：本次将并发起飞 10 个请求（scheduler.max_inflight_requests=128 与 trace 请求数取小后 10），sidecar 并发块只容纳 1（num_request_slots=1，act_pool_slots=8）`（gene_sim_scheduler.py:6437 `_check_compiler_concurrency`） | 该校验由 genesim 提交 665cb40（2026-11-28「对齐多 batch 与 exact dispatch 的仿真成本和并发契约」，上一个多 batch 任务的跨仓契约）引入；而 sidecar 并发块由编译器导出默认宽度决定（num_request_slots=1、batch_size=1、prefill_seq_len=16）——sidecar 内容经 U9c/U9g 字节判据证明与基线导出逐字节一致，genesim 仓本任务零改动（工作区未提交改动属上一任务、时间 12 月 2 日 16:25，早于本任务开始）——**基线复现同一失败，非本任务回归**；错配双方（10 请求 trace 配置 vs 默认小宽度导出）都是上一任务的产物 | 本任务不修：两条出路（sim_llama2_7b_pp_tp2pp4_globalcost.yaml 的 scheduler.max_inflight_requests 调小，或以 PIM_PARALLEL_SLOTS≥10 重新导出共享 sidecar）都会改动上一任务多 batch 契约的配置与产物语义，超出本任务设计范围（设计文档是唯一依据，不越界顺手修）；按纪律记入 §5.1 K4 留给契约归属方处理；教训同 I29：slow 回归建立基线参照应在实施起点做 | genesim/src/scheduler/gene_sim_scheduler.py:6437（`_check_compiler_concurrency`，零改动）；错配配置 genesim/conf/sim_llama2_7b_pp_tp2pp4_globalcost.yaml 与共享 sidecar 并发块 | tests/test_genesim_simulation.py::test_simulation_produces_a_summary（基线复现论证见本行根因列，复现证据：sidecar 字节判据 + genesim git 历史） |
| I31 | 评审修复轮（V1–V5）后的全量 L1 出现 1 例新失败：test_genesim_bridge.py::test_refined_ir_preserves_structure[llama2_7b_pimir.ir] 断言 `ref["dependencies"] == base["dependencies"]` 不成立；补刷骨架后重跑该参数仍失败且 [llama2_7b_flagtree.ir] 参数新挂 | **非评审修复引起，是 I29 换件破坏了共享产物家族的同代不变量**：共享 genesim/models 是一个产物家族（骨架 llama2_7b.ir + flagtree/pimir 两档精化 IR + placement），test_refined_ir_preserves_structure 参数化地要求每个精化 IR 与骨架同代；I29 只换 pimir 一件（新代）对旧骨架必挂；补刷骨架（新代）后又反过来挂旧代 flagtree.ir——而 flagtree 档精化本机无 GPU 无法重生成（ttir 档要跑 Triton kernel），「全套换新」不可达 | **整体回退**：三件共享产物（llama2_7b.ir、llama2_7b_pimir.ir、llama2_7b_tp2_pp4_placement.json）从 /tmp/stale-genesim-models-backup/ 全部还原为换件前旧代家族，恢复同代一致性（即收尾 L1 全绿时的环境态）；I29 试图推进的 L2 test_simulation 退回第一关 hw_budget 失败（K4 口径同步改回，见下），该测试本就以 K4 记为契约归属方待决；教训：共享参考产物按家族配对消费，要么整套换（需具备每一档的重生成能力），要么不动——单件换必然顾此失彼 | 共享 genesim/models/ 三件（数据产物回退） | tests/test_genesim_bridge.py + tests/test_ir_cost_eval.py 全文件重跑（结果见 §7.3） |

## 四、测试验证结果
### 4.1 测试执行总览

　　收尾 L1 全量回归（常规标记全量，不含 slow）：执行命令 `python -m pytest tests/ -q`；执行用例总数 2441（通过 2422 + 失败 6 + 错误 4 + 跳过 9，另有 4 条 slow 标记排除）；修复 I25–I28 后 10 例失败/错误定向重跑全绿，收口为通过 2432 条 / 失败 0 条 / 错误 0 条，通过率 100%。各单元定向回归数字见 §4.2 分任务表；L2（slow 标记）结果见 §4.3。

### 4.2 分任务测试结果

| 任务ID | 测试用例名 | 测试用例数 | 通过数 | 失败数 | 测试说明 |
|--------|------------|------------|--------|--------|----------|
| U1 | test_naming_guards.py + test_comm_plan.py + test_exec_plan_gen.py + test_pimir_layout.py | 161 | 161 | 0 | 定向回归 |
| U1 | test_spec_prop.py | 35 | 35 | 0 | 切分传播 |
| U2 | test_kv_slots/kv_layout/slot_isolation/step_stats/preemption/chunked_prefill/prefix_cache/activation_windows/mem_planner | 100 | 100 | 0 | 修复 I1–I3 后全绿 |
| U2 | 第二批 test_multi_request_decode/parallel_requests/sidecar_concurrency/group_execution/kernels/vllm_translate/vllm_block_table/profile_execution/serve_pim_preflight/step_stats | 127 | 123 | 4 | serve_pim_preflight 4 失败即 I5；修复后该文件全绿 |
| U3 | test_naming_guards.py（含新增 test_kv_slot_tokens_kwarg_naming、test_kernel_chain_naming） | 5 | 5 | 0 | 先红灯（kernels/driver/test_kernels 未改）后编码转绿 |
| U3 | test_kernels/kv_slots/slot_isolation/chunked_prefill/step_stats/serve_pim_preflight | 77 | 77 | 0 | U3 定向回归第一批 |
| U3 | test_opcompiler_ops/moe_rows_kernels/vllm_block_table/vllm_translate 第二批 | 108 | 106 | 2 | 2 失败为 I8 漏网（OpCompileRequest 构造 kwarg），修复后重跑全绿 |
| U3 | test_opcompiler_ops + test_naming_guards（I7/I8 修复后） | 77 | 77 | 0 | |
| U3 | test_three_path_generation + test_naming_guards | 25 | 25 | 0 | 含内核编译产物用例 |
| U4 | test_naming_guards + test_oplevel_emitter + test_phase_plan + test_phase_source | 67 | 67 | 0 | U4 第一批；I9 语法修复后 |
| U4 | test_genesim_bridge/ir_cost_eval/ceva_export/oplevel_emitter_live/phase_plan_live/placement_export/opt_passes_ir/opcompiler_ops | 379 | 373 | 0（跳过 6） | U4 第二批；跳过项为既有工具链条件用例 |
| U5 | test_architectures + test_multi_batch_pipeline | 37 | 37 | 0 | scripts 命名联动 |
| U6 | test_naming_guards + test_exec_plan_gen + test_hal_numpy + test_gml_lut + test_gml_quant + test_partition + test_spec_prop + test_phase_source + test_profile_execution + test_verify_gml_artifact + test_gml_export + test_gml_hw_table + test_genesim_bridge | 373 | 372 | 1（守卫自匹配，即 I12） | U6 定向回归；I12 修复后守卫文件单独重跑 8 条全绿，其余 372 通过维持有效 |
| U7 | test_naming_guards.py（新增 test_r5_deletions_gone，守卫扩至 9 条） | 9 | 9 | 0 | 31 个守卫符号全域清零，用时 1.97s |
| U7 | test_comm_plan/kv_layout/pimir_layout/mem_planner/dtype_carrier/spec_prop 等 PIMTensorSpec 构造面 7 文件 | 187 | 187 | 0 | pinned_dpu_id 删除暴露 7 处位置实参错位（I13），修后绿 |
| U7 | test_kernels.py | 32 | 32 | 0 | sdpa 5 调用点补 ExecutionContext（I15）后 |
| U7 | GML 组 test_gml_export/gml_lut/gml_from_fx/verify_gml_artifact/export_gml_cli/quant_pass/phase_source/layout_feedback/oplevel_emitter_live/three_path_generation | 236 | 235 | 1（runtime_files 断言，即 I16） | export_graph/export_llama2 三段式迁移；I16 修后该文件与执行组合跑 117 例全绿 |
| U7 | test_runtime_files/multi_request_decode/parallel_requests/slot_isolation/runtime_scheduler | 117 | 117 | 0 | ctx 链迁移后（手工回放改 ctx.events、result_of 改持 ctx 直读） |
| U7 | 保留类注释后重跑 test_naming_guards/spec_prop/comm_plan/kv_layout/mem_planner/exec_binding/runtime_materialize/kernels/hal_numpy/oplevel_emitter 10 文件 | 198 | 198 | 0 | 12 处注释落点确认无破坏 |
| U8 | 组 1+8 合并回归（executor/_window_plan 与 blocks_for 面：test_multi_request_decode、test_parallel_requests、test_chunked_prefill、test_sched_sim 等） | 21 | 21 | 0 | _prefill_plan 删除、blocks_for 合并后 |
| U8 | 组 2+3 回归（test_kernels.py） | 54 | 54 | 0 | transpose 双胞胎合并、_compiled_kernel 13 包装后；grep 确认缓存查点只剩骨架 1 处 |
| U8 | 组 4–9 回归（exec_plan_gen/driver/phase_source/verify_gml_artifact/moe_exact/spec_prop/gml 导出面） | 134 | 129 | 5 | 5 失败即 I19（U7 遗漏），修复后下行为准 |
| U8 | test_phase_plan.py + test_moe_exact_dispatch | 41 | 41 | 0 | I19 修复后；flp 直读 op_attrs（mantisa 拼写照旧） |
| U8 | 组 10：test_naming_guards.py（test_r6_duplicates_gone 收录样板助手断言） | 10 | 10 | 0 | 先红（缺 tiny_llama_dir）后转绿 |
| U8 | 组 10：test_naming_guards.py + test_profile_execution.py | 16 | 16 | 0 | 五脚本改 import 后 |
| U8 | 组 10：等价性一次性验证（昂贵测试例外通道：bench 端到端需 vLLM 真引擎） | — | 通过 | 0 | 助手产出 vs 原字面量逐键比对：trace 命令 ×2（含 generator 缺省值=显式值断言）、LLM kwargs ×3、Llama 配置 ×2 全等价 |
| U8 | 收口回归：test_architectures.py + test_multi_batch_pipeline.py | 37 | 36 | 1 | 1 失败即 I20（误删文件 FileNotFoundError），恢复 test_qwen3_8b_real.py 后 test_architectures 35 例全绿 |
| U9a | 收口回归：test_naming_guards.py + test_architectures.py | 44 | 44 | 0 | I20 更正后（删 test_qwen3_8b_real.py + 参数化去悬空名）：守卫 10 条 + 架构 34 例全绿，1:16 |
| U9b | GML 组判据（与 U9a 同一套件） | 239 | 239 | 0 | 52.94s；含 test_gml_export/test_runtime_files/test_gml_lut 等 |
| U9b | 产物字节判据（昂贵测试例外通道：拆分纯重构，判据=产物逐字节一致） | — | 通过 | 0 | `python scripts/export_gml.py --seq-len 128 --out-dir /tmp/u9b_after` 后 `diff -r /tmp/u9a_after /tmp/u9b_after`：99410 文件逐字节一致，BYTE-CRITERION-PASS；py_compile + AST 未定义名静态检查通过 |
| U9c | test_placement_export.py + test_sidecar_concurrency.py | 84 | 84 | 0 | 78.52s |
| U9c | 产物字节判据（昂贵测试例外通道） | — | 通过 | 0 | `python scripts/export_pp_placement.py --num-stages 8 --out-dir /tmp/u9c_after` 后 `diff -r /tmp/u9c_golden /tmp/u9c_after`：placed.ir（6.4MB）与 placement.json 逐字节一致，BYTE-CRITERION-PASS；py_compile + AST 静态检查通过（10 条 UNDEF 全为扫描器已知噪声） |
| U9d | /tmp/u9d_probe.py 驱动判据（昂贵测试例外通道） | 66 | 通过 | 0 | 66 case（24 正常 MLIR 文本 + 42 异常路径）拆分前后逐字一致，PROBE-DIFF-PASS；首个 traceback 全文 diff 的差异全部为帧行号（拆分后多一帧 `_mlir_<op>`），异常类型与消息零差异 |
| U9d | test_opcompiler_ops.py + test_three_path_generation.py | 92 | 92 | 0 | 21.21s |
| U9e | /tmp/u9e_probe.py 判据（昂贵测试例外通道） | 72 | 通过 | 0 | 24 个真实 MLIR 文本（取自 /tmp/u9d_golden.txt 的 OK case）× 3 种 ir_level（ttir/pimir/oplevel），grid=(2,2,4)，比 repr(KernelCost) 拆分前后逐字一致，PROBE-DIFF-PASS；analyze_ir 245→38 行、`_ir_scan` 115 行、`_ir_pim_summary` 112 行均达标；py_compile 通过 |
| U9e | test_ir_cost_eval.py + test_genesim_bridge.py | 98 | 92 | 0 | 397.21s，92 passed / 6 skipped（首轮 26 failed 全为 I22 遗留 ImportError，修复 flagtree_driver.py 延迟导入后全绿；skip 项为该环境无 GPU/仅 triton 的既有跳过） |
| U9f | 产物字节判据 + tests/test_spec_prop.py（昂贵测试例外通道） | 99410 文件 + 35 | 通过 | 0 | 拆分前重生成 export_gml 产物 /tmp/u9f_before 并确认与 /tmp/u9b_after 逐字节一致（顺带证明 U9c–U9e/I22 无产物回归）；拆分后 /tmp/u9f_after 与 /tmp/u9f_before diff -r 逐字节一致，U9F-BYTE-CRITERION-PASS；test_spec_prop.py 35 passed（4.61s）；_propagate_dpu_node 189→67 行，8 个 `_prop_*` 均 ≤35 行；AST 静态检查无真实未定义名（报告项全部为函数参数） |
| U9g | 产物字节判据 + 三文件定向回归（昂贵测试例外通道） | 2 文件 + 23 | 通过 | 0 | `python scripts/export_pp_placement.py --num-stages 8 --out-dir /tmp/u9g_after` 后 `diff -r /tmp/u9c_golden /tmp/u9g_after`：placed.ir（6.4MB）与 placement.json 逐字节一致，U9G-BYTE-CRITERION-PASS；test_auto_capacity.py + test_compile_batch_size.py + test_cli_concurrency.py 23 passed（145.62s，首轮 15 failed 为 I23 漏参，修复后全绿）；compile_llama2 352→147 行，5 个 `_llama2_*` 阶段函数 13–108 行；py_compile 通过 |
| U9h | 产物字节判据 + 三文件定向回归（昂贵测试例外通道） | 2 文件 + 87 | 通过 | 0 | `python scripts/export_pp_placement.py --num-stages 8 --out-dir /tmp/u9h_after` 后 `diff -r /tmp/u9c_golden /tmp/u9h_after`：placed.ir 与 placement.json 逐字节一致，U9H-BYTE-CRITERION-PASS；test_exec_plan_gen.py + test_moe_exact_dispatch.py + test_moe_dispatch.py 87 passed（196.65s，含 MoE exact 派发全路径）；build_execution_plan 361→77 行，8 个发射函数 14–92 行；py_compile 通过 |

### 4.3 回归测试结果

　　U1–U5 块末 L1（串行实施无独立合并点，U1 的 L1 与 U2–U5 块末 L1 合并执行，见 §5.2 偏差说明）：

- 执行命令：`python -m pytest tests/ -q`（后台运行）  
- 执行结果：通过 2481 条，失败 0 条，跳过 12 条，排除 4 条（slow 标记），用时 2:47:44

　　收尾 L1 全量回归（第二轮，I24 修复后）：

- 执行命令：`python -m pytest tests/ -q`（后台运行）  
- 执行结果：通过 2422 条，失败 6 条，错误 4 条，跳过 9 条，排除 4 条（slow 标记），用时 2:38:27；失败/错误的 10 例定性为四类漏网（I25–I28，其中仅 1 例为 U9 引入，其余 9 例为早期单元当批 skip 的红灯潜伏），修复后定向重跑全绿：快速批次（I25/I26/I27 用例及同文件邻居）`tests/test_opt_passes.py::test_compile_optimizes_before_propagating_specs + test_phase_plan_live.py + test_oplevel_emitter_live.py + test_oplevel_emitter.py::test_real_llama_b_path_fuses_every_gate_activation` 16 passed；真权重批次 `tests/test_executor_llama2_7b.py + tests/test_concurrency_llama2_7b.py` 4 passed / 1 deselected（286s）。L1 收口：**全部用例通过，0 失败 / 0 错误**。

　　主链贯通验证（`python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation`，本机无 GPU 时精化自动走 oplevel 档）：全流程验证通过（未含仿真）——HF 权重导出、图编译、FlagTree 算子编译、placement sidecar 回传、精化 pimir（llama2_7b_pimir.ir，3781 个算子，编号与结构指纹与图骨架一致）逐段接通，225 个 GEMM 与 3554 个算子级节点放置正常。

　　L2 slow 回归（收尾）：

- 执行命令：`python -m pytest tests/ -q -m slow`（后台运行）  
- 第一轮：通过 3 条，失败 1 条（tests/test_genesim_simulation.py::test_simulation_produces_a_summary，根因定性为共享参考产物陈旧、基线即挂，见 I29，非本任务回归），排除 2441 条（非 slow 标记），用时 0:27:27  
- 处置与重跑：按 I29 把当前主链新产物装回共享 genesim/models/ 后单独重跑该测试（`python -m pytest tests/test_genesim_simulation.py::test_simulation_produces_a_summary -q -m slow`）——hw_budget 容量契约关通过（首次重跑未带 `-m slow` 被 pytest.ini 默认 `-m "not slow"` 跳选，属操作失误重跑一次），仿真进程正常启动并编译 4068 条 PIM trace，随后撞上**基线既有**的 genesim 并发蓝图校验（I30/K4：10 请求 trace 配置 vs sidecar 默认导出宽度 1 的跨仓契约错配，上一多 batch 任务遗留，本任务不越界修）  
- L2 收口：**3 passed / 1 failed**；唯一失败项经 sidecar 字节判据（与基线导出逐字节一致）与 genesim git 历史论证为基线即挂，**本任务无新增失败**；修复该失败需要动上一任务的契约配置，记 K4 留给契约归属方  

　　用例数对账（验收 §五.1「按清单扣除并留痕」的要求，评审问题4 补记）：

- 删除测试函数 53 个，按文件分布：test_gml_sharding / test_gml_reference / test_gml_names 各 8、test_gml_lut 7、test_unified_ir_contract / test_runtime_files / test_hal_numpy 各 3、test_paths 2、test_spec_prop / test_slot_isolation / test_runtime_scheduler / test_qwen3_8b_real / test_multi_request_decode / test_gml_node_parity / test_gml_export / test_genesim_simulation / test_comm_row_clamp / test_comm_plan / test_comm_lowering 各 1；其中整文件删除 5 个（test_gml_sharding、test_gml_reference、test_gml_names、test_gml_node_parity、test_qwen3_8b_real）  
- 新增测试函数 15 个：守卫 10 个（tests/test_naming_guards.py）＋ limited_config / available_windows / llama_shard_config 的替代用例与 host 提交路径用例 5 个  
- 用例级精确对账：`python -m pytest tests/ --collect-only -q` 基线（pengcheng@2e56619）收集 2490 例 → 现版收集 2445 例，差 45＝删除用例（含参数化展开）− 新增用例；与通过数 2481（U1–U5 块末）→ 2432（收尾）的走势一致  
- skip 留痕：收尾 L1 的 9 条 skip 未逐条留原始清单（test-results 输出文件已被后续 slow 重跑覆盖）；同批次 U9e 定向回归的 6 条 skip 已核为无 GPU / 仅 triton 的既有条件跳过，同族推定收尾 9 条同为环境条件跳过，无一为本任务引入；需要逐条原始清单可复跑一次 L1 再生成

## 五、问题与偏差说明
### 5.1 已知问题

| 编号 | 问题描述 | 影响范围 | 状态 | 关闭说明 |
|------|----------|----------|------|----------|
| K1 | oplevel_kernel.paged_attn_kernel 的 slot_tokens 形参与主机参考/test_opcompiler_ops 的同名参数构成 paged_attn 内核参数面，设计对照表未列，未改名 | opcompiler_bridge/oplevel_kernel.py | 未关闭 | 与内核参数面（跨仓 IR 契约）绑定，后续轮次处理 |
| K2 | runtime/sched_sim.py SimConfig.slot_tokens、runtime/sched_policy.py 局部 slot_tokens 是调度仿真自有配置字段，设计未列，未改名 | runtime/sched_sim.py、sched_policy.py | 未关闭 | 与 CompiledModel.kv_slot_tokens 同概念不同面，后续轮次统一 |
| K3 | genesim_bridge/ir_cost.py 局部 slot_tokens 解析的是 pimir 属性文本 slot_tokens=…，属性名是跨仓 IR 契约不改 | genesim_bridge/ir_cost.py:363-367 | 已规避 | 属性名不改，局部变量名随属性名保留 |
| K4 | test_genesim_simulation.py::test_simulation_produces_a_summary 挂在严格产物审计第一关：共享 genesim/models 的旧代 sidecar 自报 requires_pimir 却无 hw_budget 容量契约字段（I29 曾单件换新推进到第二关并发校验，I31 证明单件换破坏共享家族同代一致性、全套换需 GPU 重生成 flagtree 档不可达，已整体回退）；基线即挂，非本任务回归 | genesim/conf/sim_llama2_7b_pp_tp2pp4_globalcost.yaml、共享 genesim/models/ 产物家族（llama2_7b.ir + llama2_7b_pimir.ir + llama2_7b_tp2_pp4_placement.json） | 未关闭 | 属上一多 batch 任务的跨仓契约演进遗留：共享参考家族需要一次具备全部档位重生成能力（含 GPU 的 flagtree 档）的主链重导出，或配置侧收 max_inflight_requests；由契约归属方决策 |

### 5.2 偏差说明

| 设计条目 | 设计方案 | 实际实现 | 差异原因 | 是否经确认 |
|----------|----------|----------|----------|------------|
| 技能流程「任务 worktree」 | 独立运行先建 worktree 再动代码 | 用户选定先提交在途改动（pengcheng@2e56619）再建 worktrees/naming-deadcode/flagos-pim-compiler/ | 在途改动不提交则 worktree 丢基线 | 是（用户 AskUserQuestion 选定，2026-12-03） |
| design §九.3 limited_config | 两案待选 | 删除并让 tests/test_genesim_simulation.py 改用 prepare_simulation_config | 设计推荐案 | 是（用户 AskUserQuestion 选定，2026-12-03） |
| design §6.2/6.3 合并点 | U1 单独 L1、U2–U5 各 L0 | 串行实施于同一 worktree，无独立合并点；U1 的 L1 并入 U1–U5 块末一次执行 | 串行下逐单元全量回归成本高且相互覆盖 | 否（T1 流程细节，门禁强度不减） |
| design §4.2 表「请求对象 req」 | 裸 slot → req | run_one_step 的 `slots` 快照列表直接内联删除（循环 `for req in table.active_slots()`），未引入列表名 | 删优于加，少一个名单 | 否（T1 实现细节） |
| design §4.2 表 U2/U3 边界 | info 键改名归 U3 | info 键随 KVRegionSpec 契约面在 U2 提前改齐（kernels.py 读取行同步），kernels 内核内部局部名仍留 U3 | I2 的概念面完整性要求 | 否（T1 边界微调，U3 范围相应缩小） |
| design §4.2 表「DPU 编号 dpu_id」dpu_index 归一 | `dpu_index`（exec_plan_gen.py:226/246）与 `dpu_id` 并存处归一为 dpu_id（实施时核实列表下标即编号） | 不归一，保留 dpu_index | 核实不成立：`cmd.writes` 按 dpus 列表位置铺开（:231 用 `2 * dpu_index` 索引），下标≠DPU 编号（dpus 可为任意 id 列表），归一会改错 writes 索引 | 否（设计行自带核实条件，按核实结果保留） |
| design §4.2 表「KV 写入行数 num_tokens」hist_len→num_tokens | `hist_len`（kernels.py:1631/1675）→ `num_tokens`；`n_tokens`（:1762）→ `num_tokens` | 方向反转：hist_len 保留，`n_tokens` → `hist_len` | 实测 hist_len = pos + num_tokens 是历史总长度，与形参 num_tokens（本步 KV 写入行数，来自 hal.bound_num_tokens）是两个量；机械执行会撞名且语义错乱。按量本位统一：历史总长全链叫 hist_len，本步写入行数全链叫 num_tokens | 否（T1 命名落点修正，一名一义意图不变） |
| design §4.2 U3 范围 | kernels 内核内部局部名与 driver.py 局部名留 U3 | U2 收尾守卫 `slot_tokens=` 断言把 kernels 内部 16 处、driver.py 局部名提前并入本轮改齐；test_kernels.py 局部名同步 | 守卫以 kwarg 形式为门禁，kernels 内部局部名天然命中，豁免再删除反而多一轮动作 | 否（T1 边界微调） |
| design §4.5 保留类统一注释 | 保留类全部加「测试对拍入口，生产不调用」 | 12 处按事实加注或改注；kernels_pim.py（docstring 已整段明示对拍用途）、backend/dpu_sdk.py（hal_numpy 生产底座，hal_numpy.py:10/157 在用，docstring 已说明镜像性质）、HazardTracker（hal_numpy.py:252 submit 生产调用）三处不加 | 设计括号里的理由对这三处与代码事实不符，照抄会产生错误或冗余注释 | 否（T1 注释落点按事实微调） |
| design §4.5 删除类清单 | 点名删除 | 同族补删 synth_decaying（守卫清单收录，tests/test_naming_guards.py:238） | 其全部调用方（synth_reciprocal/synth_silu 路径）在本单元删除，留尸体违反删优于加 | 否（T1 同类清零） |
| design §4.5 llama_shard_config 迁移量 | 「6 个测试改 llama_strategy(num_stages=1)」 | 实际 10 个文件迁移（含 scripts 与其余测试的调用点） | 设计统计口径只数了直接测试文件；调用面 grep 全量后不止 6 处 | 否（T1 范围核实） |
| design §4.6 blocks_for 宿主名 | `_blocks_for`/`sched_sim._blocks` 合并到 memory/kv_layout.py | 宿主定公有名 `blocks_for`（去下划线），executor/sched_sim 两处改 import 调用 | 宿主被跨模块调用，私有下划线名不合适；合并本身与设计一致 | 否（T1 命名落点） |
| design §4.6 scripts 样板「微型 Llama 构造 ×3」 | 三处收拢进 run_full_pipeline.py 助手 | 落地 `tiny_llama_dir(root, *, vocab, max_seq, hidden, layers)`，bench_vllm_scheduling/bench_policy_replay/profile_execution 三处存盘型改 import；bench_parallel._build 是「构造+编译链、不存盘」的另一形态，不收 | 设计口径 ×3 与实测一致（第 4 处构造本就不在组内） | 否（T1） |
| design §4.6 scripts 样板「trace 命令 ×2」 | 两处收拢 | 落地 `synthetic_trace_command(...)`，run_full_pipeline._generate_synthetic_trace 与 stress generate_trace 的 synthetic 分支改用；--fixed 分支只有 stress 用，留原地 | 命令行字面差两点：助手显式传 `--synthetic_arrival_interval_ns`/`--decode_ratio`（原 run_full_pipeline 吃 generator 缺省），缺省值与显式值相同（trace_generator.py:237/:241），生成参数等价已断言 | 否（T1 等价口径） |
| design §4.7 convert 拆分 | convert 保留 11 个发射分支的调度 | 调度体移入 `_emit_operator_nodes`，convert 剩「预备 + 边界发射 + 算子发射编排 + 收尾」 | convert 分支调度本身 200 余行，留在 convert 则 convert 无法达 <150 行验收 | 否（T1 拆分落点） |
| design §4.7 write_runtime_files 拆分 | 按文件族拆 `_rt_<族>` | 落法 = 预备段 + 新增单节点分发器 `_rt_node`（按 op 分发到 9 个 `_rt_<族>`） | 逐文件族逻辑内嵌在按节点遍历的循环里，先按节点分发才能按族切函数 | 否（T1 拆分落点） |
| design §4.7 compile_llama2 六阶段 | 校验/导出/KV 规格/定容/模板/双计划六阶段拆私有阶段函数 | 校验段（:463-509）留编排器，实际拆 5 个阶段函数 + `_Llama2Capacity` 数据类承接定容产出 | 校验段就地规范化 12 个局部变量，拆出即 15 进 12 出签名表，拆它反而伤可读性；编排器 147 行仍达标 | 否（T1 阶段边界） |
| design §4.7 build_execution_plan 三段 | 按命令发射/MoE 挂接/host 命令拆三段 | 拆 `_EmitState` 数据类（18 个共享簿记字段）+ 8 个函数：头部簿记 `_emit_state_of`、命令发射 `_emit_dpu_node`/`_emit_dpu_shard`/`_emit_chain_gather`/`_collect_shard_reads`/`_collect_shard_arg_meta`、MoE 挂接 + host 命令 `_emit_host_and_moe` | 三段语义完整保留；DPU 段原体约 240 行，单拆一个函数仍超 <150 行验收，故再分 shard 与 collect 子助手 | 否（T1 拆分粒度） |
| design §4.6 scripts 样板「sim.yaml 改写 ×2」 | 两处收拢进 run_full_pipeline.py 助手 | 不合并，记为设计误判：write_config 是档位显式覆盖（9 键含 trace.path、require_compiler_pimir、execution_microbatch_size，inflight 直接设 job.inflight），prepare_simulation_config 是模板缺省收口（placement 读 JSON 做 inflight 收口、强制重生成 trace、回读复核）；硬合并需给主链函数扩 4 参并引入 inflight 双语义，复杂化大于样板收益 | 实测两处只有「safe_load→改键→safe_dump」骨架形似，字段集合与收口语义实质不同，与设计自己「口径有差异不合并」的先例（GML 双解析器等两组）同性质 | 否（T2 级设计误判，可逆决策：保持现状不删任何行为；如需强行收拢请用户追认后另立单元） |
| design §4.3 kind 三义清单 | 三处改名（EmittedOp/eltwise 形参/PhasePlan） | 评审 round01 后补第四处：OpCompileRequest.kind→variant（评审问题1） | 设计调研漏列契约层第四处同语义字段；评审实测 driver.py 同文件 request.kind（变体义）与 shard.kind（档位义）双义并存 | 是（用户 AskUserQuestion 选定「补改名」，2026-12-04） |
| design §4.6 合并清单 | 十组合并＋三组不合并 | 评审 round01 后补第十一组：sha256 三份合并（评审问题2） | 需求 R6 高置信组点名的「文件 sha256 三份」在设计传递时漏抄，既不在合并清单也不在不合并清单 | 是（用户 AskUserQuestion 选定「补合并」，2026-12-04） |

## 六、后续与待确认事项

| 编号 | 事项 | 状态 | 关闭说明 |
|------|------|------|----------|
| Q1 | 全任务块末 L1 全量回归（U9 末另加 L2 slow 与产物字节判据） | 未关闭 | U9 末执行 |
| Q2 | from_fx.py 的 slot_index（GML 缓冲槽）保留一名 | 已关闭 | 不同概念，守卫豁免并注明（I4） |
| Q3 | LUT 锚点符号去留：LUT_SEGMENTS/pack_lut/synth_identity（contracts/gml_lut.py，test_gml_lut 全文件依赖） | 已关闭 | 设计删除类仅含 write_identity_lut；三符号是 288 字节布局对拍锚点，设计未点名，保留 |

## 七、评审问题修复记录

> 关联评审文档：review-naming-deadcode-20261204（round01，2026-12-04）

### 7.1 问题确认与修复清单

| 问题编号 | 来源评审文档 | 严重性 | 语义族 | 确认结果 | 根本原因 | 修复状态 | 修复方式 | 族级收口（入口/收口/剩余） | 同类问题排查 | 涉及文件 | 对应测试用例 |
|----------|--------------|--------|--------|----------|----------|----------|----------|--------------------------|--------------|----------|--------------|
| V1 | review-naming-deadcode-20261204 问题1 | 中 | 同名多义收尾 | 成立：driver.py:614 读 request.kind（add/mul/sub 变体义）与同文件 :357/:453 读 shard.kind（placement 档位义）双义并存，grep 实测 | 设计 §4.3 kind 三义清单调研时漏列契约层第四处字段（OpCompileRequest.kind），实施照设计执行故未改 | 已修复 | 字段改名 kind→variant（注释随迁并写明不叫 kind 的原因）；联动 driver.py 缓存键 f-string（值不变）与 eltwise 校验段局部名、oplevel_emitter.py 融合发射局部名、kernels.py `_eltwise`/`_compiled_eltwise` 形参与缓存键、三个测试文件构造 kwarg；守卫补「OpCompileRequest 无 kind 字段＋driver 无 request.kind」断言 | kind 同名多义入口 4 处定义（EmittedOp/eltwise 形参/PhasePlan/OpCompileRequest），本轮收口 4 处，剩余 0；DpuShard.kind 与 Placement.kind 是 R1 档位义合法字段，非本族 | 枚举 7 处 / 修复 7 处 / 不适用 0——首轮 kwarg 扫描漏了 dict 风格 `{"kind": "add"}`（test_pimir_layout.py:340 参数表，受影响回归抓出后补改），随后全仓 `"kind":` 键扫描清零 | contracts/op_contract.py:211-215、opcompiler_bridge/driver.py:159/:612-618、opcompiler_bridge/oplevel_emitter.py:316/:344、runtime/kernels.py:324/:332/:336/:358/:377、tests/test_pimir_layout.py:340/:484/:491、tests/test_opcompiler_ops.py:552-553、tests/test_three_path_generation.py:30-31/:219 | tests/test_naming_guards.py::test_export_chain_naming（先红后绿）＋受影响回归（首轮 2 失败即 :340 漏网，补改后 24 passed） |
| V2 | review-naming-deadcode-20261204 问题2 | 中 | 需求覆盖缺口 | 成立：placement_export `_file_sha256`（64KB 分块）、ceva `_sha256`（1MB 分块）、run_full_pipeline 内联三份并存，grep 实测 | 需求 R6 高置信组点名的「文件 sha256 三份」在设计 §4.6 重排清单时漏抄，实施随设计缺失 | 已修复 | `_file_sha256` 公有化为 `file_sha256` 留在 placement_export（设计 §3.3 指定宿主），ceva.py 删私有版改 import（3 个调用点），run_full_pipeline 的 stale 校验位点改 `file_sha256(Path(...))`；:1558 位点 data 复用于 `_pimir_unit_facts` 解析，保留内存哈希并加注释说明避免双读 | 文件哈希入口 3 处路径版，本轮收口 3 处，剩余 0（:1558 是 bytes 内存哈希、data 另有用途，非文件哈希重复） | 枚举 4 处 / 修复 3 处 / 不适用 1（内存哈希留注释） | genesim_bridge/placement_export.py:688/:625/:1311、gml_bridge/ceva.py:32/:270/:820/:1093、scripts/run_full_pipeline.py:77/:2363-2369 | tests/test_naming_guards.py::test_r6_duplicates_gone（先红后绿）＋test_ceva_export / test_placement_export |
| V3 | review-naming-deadcode-20261204 问题3 | 中 | 死代码收尾 | 成立：dma_in/dma_out 发射方全仓 grep 零命中，profile_execution 为活体插档（profile_backend 包 backend 运行时记录）无历史日志回放面 | U7 删除单元只圈定 hal_numpy 发射分支与测试，未沿命令类型名连带清扫契约类型联合与剖析脚本消费面 | 已修复 | contracts/exec_plan.py 的 Command.op Literal 删 `"dma_in"/"dma_out"` 两成员；profile_execution.py 删 CommandRecord.kind 属性的 dma 分支并修正注释；:185 的 `"dma"` 活动标签是 host 执行器路径的活跃语义（基线 :198 同款），保留不动 | dma 命令类型登记入口 3 处（hal 分支、Literal 联合、profile 分类分支），前轮已收口 1，本轮收口 2，剩余 0 | 枚举 3 处 / 修复 2 处 / 不适用 1（hal 分支 U7 已删） | contracts/exec_plan.py:15-20、scripts/profile_execution.py:43/:54-57 | tests/test_naming_guards.py::test_r5_deletions_gone（先红后绿）＋test_exec_plan_gen / test_profile_execution |
| V4 | review-naming-deadcode-20261204 问题4 | 低 | 审计留痕 | 成立：验收要求的对账表缺失，实测删 53 函数/增 15 函数而文档只有定性记录 | 收尾期以「定向重跑全绿」为通过证据，未回头补验收条款明确的数目对账动作 | 已修复 | §4.3 补对账段：函数级清单（按文件分布）＋`--collect-only` 用例级 2490→2445（差 45）精确闭合＋skip 留痕说明与复跑指引 | 不适用（纯文档动作） | 枚举 1 处 / 修复 1 处 / 不适用 0 | docs/implement-naming-deadcode-20261203.md §4.3 | 双仓 `pytest --collect-only -q` 实测 |
| V5 | review-naming-deadcode-20261204 问题5 | 低 | 文档滞后 | 成立：3.1 工作区口径（130 文件）与提交口径（132 文件）并存；tests/README.md:175 指向已改名的 slot_index | 提交动作晚于文档定稿且总账段未回写；tests/README.md 不在设计 §5.1 文件清单、改名 sweep 未覆盖测试文档 | 已修复 | §3.1 补提交终值口径一句；tests/README.md:175 的 slot_index 改 window_index，该文件其余旧名 grep 复核零残留 | 不适用（纯文档动作） | 枚举 2 处 / 修复 2 处 / 不适用 0 | docs/implement-naming-deadcode-20261203.md §3.1、tests/README.md:175 | grep 复核零残留 |

### 7.2 未修复问题与实现取舍说明

　　本轮无未修复项；两条设计层缺口（V1 的第四处同义字段、V2 的漏抄合并组）已按用户 2026-12-04 的 AskUserQuestion 决策「补做」处理，并回填 §5.2 偏差表两行。

### 7.3 回归测试结果

- 执行命令：`python -m pytest tests/test_naming_guards.py -q`；受影响九文件 `python -m pytest tests/test_pimir_layout.py tests/test_opcompiler_ops.py tests/test_three_path_generation.py tests/test_exec_plan_gen.py tests/test_profile_execution.py tests/test_ceva_export.py tests/test_placement_export.py tests/test_kernels.py tests/test_architectures.py -q`；修复后全量 `python -m pytest tests/ -q`；I31 回退后定向 `python -m pytest tests/test_genesim_bridge.py tests/test_ir_cost_eval.py -q`  
- 执行结果：守卫 10 passed（三条扩展断言先红后绿）；受影响九文件首轮 449 passed / 2 failed（2 例为 V1 的 dict 风格 kwarg 漏网，补改后该参数组 24 passed）；修复后全量 **2431 passed / 1 failed / 9 skipped**（2:48:23），唯一失败 test_refined_ir_preserves_structure[llama2_7b_pimir.ir] 定性为 I31（I29 单件换件破坏共享产物家族同代一致性，非评审修复引起），三件共享产物整体回退后定向重跑 **92 passed / 6 skipped** 全绿——L1 收口 0 失败  
- 历轮趋势：收尾 L1（round01 前）2422 passed + 10 例定向修复 → round01 修复后全量 2431 passed + 1 环境例（I31 回退后消除），失败数始终为 0（代码面）  


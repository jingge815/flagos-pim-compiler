# 技术设计文档：生产代码变量语义统一与死代码清理

> 文档编号：design-naming-deadcode-20261203  
> 创建日期：2026-12-03  
> 关联需求文档：request-naming-deadcode-20261203（docs/request-naming-deadcode-20261203.md）  
> 关联项目：flagos-pim-compiler  

**速览**
　　这次要给编译器代码做一次大扫除：同一个概念在代码里有好几个名字（最严重处一个函数里 8 个名字），还有一批永远不会被执行的死代码和一堆重复粘贴、长达上千行的函数。做法是分两批：第一批把每个概念统一成一个名字、删掉确认无用的代码，程序行为一点不变；第二批合并重复逻辑、拆短超长函数，行为等价但逐项独立验证。改完代码能被人和 AI 快速读懂、能下断点调试，正确性由仓库现成的全量回归测试和逐字节产物对比证明。

## 一、设计概述

### 1.1 需求背景回顾

　　本仓是存算一体（PIM，计算单元自带存储的芯片架构）大模型推理编译器，验证判据是与单卡 PyTorch 逐 token 对齐。2026-11-25 至 12-02 的多 batch 并发与 MoE 精确派发快速迭代在代码里积累了两类债：变量语义混用（同一概念多名、同名不同义）与死代码冗长（零调用函数、不可达分支、重复逻辑、超长函数）。需求文档 docs/request-naming-deadcode-20261203.md 据此立了七个功能点：R1 placement 三档取值单轨化、R2 执行链命名统一、R3 导出链撞名消除、R4 死代码删除、R5 仅测试引用函数分类、R6 重复逻辑合并、R7 超长函数拆分，前五项 P0、后两项 P1。

### 1.2 设计目标

　　按需求确认的四项决策落地：范围是生产代码九个包加 scripts（tests 仅联动）；改动分 P0/P1 两批；仅测试引用的函数按文档依据三列分类；契约层变更纳入 P0 且 placement 大小写统一方向为向小写对齐（依据：MLIR 属性实际下发小写取值，见需求文档第六、七节）。全程行为不变（P0）/行为等价（P1），厂商格式产物逐字节不变。

### 1.3 设计范围

- 包含范围：contracts、graph、comm、memory、runtime、backend、genesim_bridge、gml_bridge、opcompiler_bridge 九包与 scripts 目录的 R1–R7 全部改动，及 tests 目录联动修改。  
- 不包含范围：tests 自身清理、genesim 仓与 FlagTree 仓改动、「共用一词」（placement 文件与成本扩展文件共用一个英文词）的标识符级跨仓改名、文档化刻意保留项（需求 §2.3）。  

## 二、现状基线

　　为解决「读码时需要在多个名字之间做人工映射、死代码误导维护、超长函数难以调试」的问题，本轮需要先摸清现有代码里每类债务的真实分布。已有能力方面：仓库已有完整的回归网（102 个测试文件、1597 条用例，`python -m pytest tests/ -x -q` 约 22 分钟）、产物级判据测试（GML/pimir/placement 文件）、以及源码扫描型守卫测试先例（tests/test_flagtree_ods_hygiene.py 扫描源码模式）；尚不支持的是：没有 lint 或静态检查配置（`.flake8`、`pyproject.toml`、`ruff.toml` 均不存在），死代码只能人工 grep 发现，也没有任何「一概念一名」的机器守卫。

　　设计阶段逐点复核后的关键现状如下（行号来自实际读取，与需求文档一致或为其细化）。

　　契约层档位双轨：`contracts/pim_tensor_spec.py:11` 的 `Placement.kind`（图侧放置规格，frozen dataclass，字段序 `kind/dim/reduce_type`）取值大写，`validate`（:15-26）逐档校验；`contracts/op_contract.py:116-117` 的 `PLACEMENT_KINDS`/`PARTIAL_REDUCES`（下发侧档位与归约方式集合）取值小写，`DpuShard`（下发载体，:122 起）`__post_init__` 用它校验；两文件之间当前**零 import**（op_contract 只依赖标准库），唯一的运行时粘合是 `runtime/exec_plan_gen.py:460` 的 `str(getattr(...)).lower()`。`contracts/graph_meta.py` 转出口层无档位相关名字（grep 零命中），R1 不触碰它。生产大写档位字面量 71 处、tests 66 处；小写生产 21 处、tests 26 处。

　　执行链命名（R2 主战场）：`runtime/executor.py:478-567` 的 `run_one_step`（解码单步主循环）里 `slots`/`pending`/`max_windows`/`batch_size`/`width`/`waves`/`wave`/`rows` 八名并存，其中 `max_windows`（:505）是 `compiled.num_parallel_slots` 的纯别名，`rows`（:548）是摊平后的待执行集合却传给了参数名叫 `wave` 的 `step_wave_batched`（:298）；`runtime/compile.py:603-607` 把参数 `num_parallel_slots` 改名局部 `parallel_slots` 再在字段回填处（:772）用回来；`backend/vllm_worker.py:596/606` 的 `computed` 与 `slot.valid_len` 同表达式比较同一个量；`slot` 一词在 executor.py 内就有六义（`KVBlockTable.slots`:61 物理块号、`RequestTable._slots`:119 请求映射、裸名 `slot`:144 请求对象、`slot_index`:190 窗口号、`request_slot`:91 请求槽号、`kv_pool_slots`:116 槽池容量）。git 考古：`wave`/`plan_wave` 由提交 2138cf4（「混批 wave 组合提取 plan_wave 策略」，M3 里程碑）刻意引入，是设计术语不是意外产物——保留为「按并发宽切出的执行组」的规范名。

　　ctx 链（R5 的连锁删除单元）：`execute_plan`（executor.py:575）生产三处调用全部传 `ctx`，`ctx is None` 全局路径（:596-599）仅 4 个测试文件触发；该路径独占 `backend/hal_numpy.py` 的全局绑定字段族 `_bound_envelope_shapes`/`_bound_num_tokens`/`_bound_batch_size` 与 `reset_events`/`bind_inputs` 入口，全仓相关引用 34 处。

　　kind 三义（R3 主实证）：`opcompiler_bridge/oplevel_emitter.py:96` 的 `EmittedOp.kind`（"dq"/"softmax"/"rope"/"normalize"，算子大类，`EmitReport.by_kind` 按它过滤）、`opcompiler_bridge/oplevel_kernel.py:347` 的 `eltwise_kernel(kind=...)`（"add"/"mul" 等，运算变体，形参只进 Python f-string 拼出 `#pim.activation<{kind}>` 属性文本——改形参名不改发射字节）、`opcompiler_bridge/phase_plan.py:150` 的 `PhasePlan.kind`（"absmax"/"exp"/"reciprocal" 等，相位语义）。三处共约 21 个引用点。

　　死代码（R4/R5 主清单）：全仓零调用 9 函数 + 1 死参数（需求 §R4 全列，已逐项 grep 验证）；不可达分支 `graph/spec_prop.py:400-404`（外层 :400 已对同条件抛 `_unsupported_layouts`，内层 `NotImplementedError` 永不可达）与空分支 `:1338-1339`（`if dst_dpus is not None: pass`）；`address_waits`/`address_wait_gaps`（runtime/dependency.py:56-94）由提交 3a2fc2c（「事件驱动调度器与地址依赖 shadow」）引入，最终调度器的地址依赖逻辑落在 scheduler.py 自身实现内，这两个辅助从未被接线（scheduler.py 零调用）。

　　重复与超长（R6/R7 主清单）：`_prefill_plan`（executor.py:434-442）与 `_window_plan(compiled, "prefill", i)`（:445-453）逐行等价；kernels.py 13 个 `_compiled_*` 包装（如 `_compiled_eltwise`:305）重复「查 `_COMPILED_KERNEL_CACHE`→`compile_op`→`ToolchainUnavailable` 置 None→`load_kernel`→入缓存」骨架；`transpose_kernel`（:1165）与 `transpose_int_kernel`（:1188）仅 order 来源不同、其余 14 行逐行相同；shape-env 推导三份中 `exec_plan_gen._shape_env_of`（:684-689）与 `backend/hal_numpy.py:500-516` 的 `bound_shape_env` 属性语义重合，而 `runtime/scheduler.py:78-97` 的 `_shape_env` 的 ctx 分支因线程局部语义（提交线程未安装 ExecutionContext，:83-85 注释明示）无法复用 hal 属性——真正可合并的只有前两处。超长函数头部 8 个与需求 §R7 一致（最大 `gml_bridge/from_fx.py:977` 的 `convert` 1290 行）。

## 三、总体设计

### 3.1 总体设计概述

　　要解决的核心问题是：在不改变任何行为的前提下，把「一名多义、一义多名、死代码、重复块、超长函数」五类债务一次性回收，并留下机器可查的守卫防回潮。技术路线是「契约先行、家族横切、grep 门禁、产物字节判据」：先让契约真源单轨化（R1），再按证据家族跨文件重命名（R2/R3），随后删除（R4/R5），最后做行为等价的合并与拆分（R6/R7）；每个改动单元以「grep 残留清零 + 受影响回归 + 产物字节对比」三重门禁收口。

　　改动单元组织方式比较了两套候选形态：

- 候选 A（选定）：按证据家族横切——每个功能点内每个家族是一个改动单元，跨文件 grep 驱动替换，单元间按文件交集串行。同质、可 grep 验收、可独立回退。  
- 候选 B（落选）：按文件纵切——每个文件一次性改尽所有问题。同文件会混入 R1–R5 多类改动，review 与回退困难，且违反 R1 先行约束（R2/R3 触碰的行与 R1 字面量重叠）。落选理由：交叉 hunks 不可回退。  

　　R6 骨架合并的实现形态也比较了两套：

- 候选 A（选定）：kernels.py 内模块级普通函数 `_compiled_kernel(key, build)`（输入缓存键与构造闭包，输出已加载内核或 None），13 个包装保留各自 `compile_op` 请求构造。调用点显式，与现有函数式风格一致。  
- 候选 B（落选）：`@compiled_kernel` 装饰器。装饰器隐式改变函数签名语义，且 13 处的缓存键构成各异（含 `ctx`、shape、dtype 维度），装饰器参数化成本高于收益。落选理由：隐式魔法超过收益。  

　　关键子问题与对应方法：档位双轨（R1）→ 小写单轨 + 集合常量上移基础层；一名多义（R2/R3）→ 对照表驱动的机械重命名 + 撞名函数改专名；死代码（R4/R5）→ 三列分类 + 连锁删除单元；重复块（R6）→ 行为一致组直接合并、口径分叉组先定口径；超长函数（R7）→ 发射分支/阶段切私有函数，编排保留。

　　总体流程如下（新增=守卫测试与共享助手，修改=既有文件，原有=回归网）：

```
P0 批次
  U1 契约单轨化(R1) ──┬─> U2 执行链命名(R2a) ─> U3 内核链命名(R2b) ─┬─> U6 死代码删除(R4)
                      └─> U4 导出链命名(R3a)                        │
                          └─> U5 脚本配置命名(R3b) ─────────────────┴─> U7 分类处理(R5, 含ctx链删除)
P1 批次
  U8 重复逻辑合并(R6, 依赖 U6/U7 收缩后的形态) ─> U9 超长函数拆分(R7)
全程：每单元 grep 门禁 + 受影响回归；批次末全量回归；P1 批次末加 slow 用例与产物字节对比
```

### 3.2 与现有逻辑的衔接

　　本设计不新增运行时能力，全部改动落在既有流程的原位：R1 改契约定义与全仓字面量，触点在编译入口 `runtime/compile.py::compile_llama2`（编译主入口，:424 起）到下发载体 `DpuShard.to_payload`（contracts/op_contract.py:187）的既有数据流上，payload 键与值域不变（`kind` 字符串本就小写下发）；R2/R3 是标识符替换，不触碰任何数据流；R4/R5 删除的符号全部生产零调用；R6/R7 合并与拆分的函数体逐字搬运。接入点只有一处新增逻辑：两个守卫测试加入 tests 目录（见 7.1），随全量回归常驻。实施前置条件：工作区 18 个文件的在途改动先落地为基线（需求待确认事项 1，需用户下令提交）。

### 3.3 模块划分与职责边界

　　涉及模块及职责：contracts（契约真源，R1 主场、R5 删预留字段）、graph/comm/memory（图编译与规划，R1 字面量 + R4/R5 删除）、runtime/backend（执行链，R2 主场 + ctx 链删除）、genesim_bridge/gml_bridge/opcompiler_bridge（导出链，R3 主场 + R4/R5/R6/R7）、scripts（R3b + R6 样板合并）、tests（联动 + 两个新守卫）。依赖方向不变：contracts 是被依赖方，不允许新增反向 import；R6 共享助手一律放在既有被依赖最多的模块（`_compiled_kernel` 在 runtime/kernels.py、`file_sha256` 在 genesim_bridge/placement_export.py、层号解析在 graph/moe_exact.py、`_element_count` 保持 gml_bridge/export.py），不新增共享模块。职责边界：守卫测试只扫「已定案的单轨约定」（档位字面量、集合同源），不做通用 lint——通用 lint 属于引入新工具链，超出本轮范围。

## 四、模块详细设计

　　整体按功能点组织，各功能点内的改动互相独立、可单独回退；依赖关系见 §6.2。以下每节给出该功能点的定案设计与可执行的改动说明。

### 4.1 placement 三档取值单轨化（R1，P0）

　　为解决契约真源自身两套大小写的问题，把档位集合常量上移到基础契约文件并全仓换小写。现有 `contracts/pim_tensor_spec.py`（图侧基础规格）与 `contracts/op_contract.py`（下发载体）零 import 关系，且 op_contract 的 `DpuShard` docstring 自述「Placement 维的下发载体」——集合常量应住在基础层，由上层引用，而不是反向。

　　原有/目标关键代码对比如下（pim_tensor_spec.py 侧）：

```python
# 原有
class Placement:
    kind: Literal["Shard", "Replicate", "Partial"]
    def validate(self) -> None:
        if self.kind == "Shard": ...

# 目标
PLACEMENT_KINDS = frozenset({"shard", "replicate", "partial"})
PARTIAL_REDUCES = frozenset({"sum", "mean"})

class Placement:
    kind: Literal["shard", "replicate", "partial"]
    def validate(self) -> None:
        if self.kind not in PLACEMENT_KINDS:
            raise ValueError(f"unsupported placement kind: {self.kind}")
        if self.kind == "shard": ...
```

　　差异在：常量定义从 op_contract.py:116-117 迁入本文件顶部，`Literal` 与全部分支判断换小写，档位合法性改查集合（错误行为不变，仍是 ValueError）。`contracts/op_contract.py` 删除本地定义改为 `from contracts.pim_tensor_spec import PLACEMENT_KINDS, PARTIAL_REDUCES`，并把 :108-112 注释改写为实况（「三处一条契约」改为：本集合是真源，FlagTree pim pass 按 `#pim.placement` 属性的小写取值校验，改名需同步 mlir_layout 发射与 pass 预期）。`runtime/exec_plan_gen.py:460` 的粘合行简化（getattr 默认值与 `.lower()` 都是双轨遗迹）：

```python
# 原有
kind = str(getattr(spec.placement, "kind", "Shard")).lower()
# 目标
kind = spec.placement.kind
```

　　其后 `:462` 的报错文案「placement 是 Shard 但…」同步改「placement 是 shard 但…」。其余 71 处生产字面量（comm/plan.py 8 处、graph/spec_prop.py 含 `REPLICATE = Placement("Replicate")`:35 约 30 处、其余散布）与 66 处 tests 字面量按 `grep -rn '"Shard"\|"Replicate"\|"Partial"'` 清单机械替换。`DpuShard.to_payload`/`from_payload` 与 MLIR 发射零改动（值域本就是小写）。对应需求 R1。

### 4.2 执行链并发语义命名统一（R2，P0）

　　为解决同数据流多名与 slot 一词六义，按下表执行机械重命名。选词原则（需求 §R2 已立）：同一概念只留一名，投影词以标准词为词根；`wave` 是 M3 刻意设计的执行组术语（git 考古 2138cf4），保留；`num_parallel_slots`/`batch_size`/`valid_len` 是 CLAUDE.md 方案术语，保留；裸名 `slot` 收窄为「KV 物理槽」专用。

| 概念（统一名） | 现名 → 动作 | 代表位置 |
| --- | --- | --- |
| 请求对象 `req` | 裸参数/循环变量 `slot`（RequestSlot 型）→ `req` | executor.py:144/334/375/499 等，tests 联动 |
| 窗口号 `window_index` | `slot_index` → `window_index`（全仓 50 处）；binding.py `block_slot` → `window_index` | executor.py:190/383/453、binding.py:35 |
| KV 物理块号 `block_ids` | `KVBlockTable.slots` → `block_ids`（22 处 `.blocks.slots`） | executor.py:61/76/82、kv_layout.write_block_table 形参 |
| 窗口数上限 `num_parallel_slots` | 局部别名 `max_windows`（executor.py:505）删除，直用 `compiled.num_parallel_slots`；compile.py:603 局部 `parallel_slots` 改名遮蔽为 `num_parallel_slots` | compile.py:603/772 |
| 本步并发宽 `width` | 不变（vllm_worker/metrics/sched_policy 已用此名） | executor.py:508 |
| 执行组 `wave`/`waves` | 不变；`step_wave_batched` 内分组 dict `groups` → `phase_groups`（:338，按相位+长度分组，与 wave 是两个概念） | executor.py:338/349 |
| 待执行集合 `runnable` | `rows`（executor.py:548，摊平后的收窄结果）→ `runnable`；`_exec_group_batched` 内 `rows`（:375，补影子后的执行行）保留——它是批次矩阵行的真投影 | executor.py:548 |
| vLLM 已算长度 `vllm_computed` | `computed`（vllm_worker.py:596/606）→ `vllm_computed`；`RequestSlot.reset(computed=)`（executor.py:100）→ `computed_len` | vllm_worker.py:596 |
| 每槽 token 数 `kv_slot_tokens` | `OpCompileRequest.slot_tokens`（contracts/op_contract.py:229）→ `kv_slot_tokens`；kernels.py:1436 info 键 `"slot_tokens"` → `"kv_slot_tokens"`；op_classify.py:486 局部同步 | op_contract.py:229 |
| DPU 编号 `dpu_id` | `owner`（kernels.py 注意力/KV 段 32 处）→ `dpu_id`；`dpu_index`（exec_plan_gen.py:226/246）与 `dpu_id` 并存处归一为 `dpu_id`（实施时核实列表下标即编号） | kernels.py:1442/1539 |
| KV 写入行数 `num_tokens` | `hist_len`（kernels.py:1631/1675）→ `num_tokens`；`n_tokens`（:1762）→ `num_tokens`；kernels.py:1560 局部 `slot` → `kv_slot` | kernels.py:1616-1762 |

　　关键段落的原有/目标对比如下（run_one_step 窗口数与待执行集合段）：

```python
# 原有
max_windows = getattr(compiled, "num_parallel_slots", 1)
...
rows = [slot for wave in waves for slot in wave]
step_wave_batched(compiled, hal, rows, causal_mask_of, sample_fn=sample_fn)

# 目标
num_parallel_slots = getattr(compiled, "num_parallel_slots", 1)
...
runnable = [req for wave in waves for req in wave]
step_wave_batched(compiled, hal, runnable, causal_mask_of, sample_fn=sample_fn)
```

　　差异：别名消除（读 `run_one_step` 不再需要确认 `max_windows` 是什么）、待执行集合与批次行两个投影各归其名（`runnable` 只在编排层，`rows` 只在 `_exec_group_batched` 行级层），`step_wave_batched` 形参 `wave` 同步改 `requests`（它收到的是摊平集合不是单个 wave，docstring 同步）。注意两条不动清单：`payload["mram_offset"]` 等命令 payload 字典键是内核编译缓存键的一部分（CLAUDE.md 明示），一个都不改；`ExecutionContext(lane_key=...)` 的 `lane_key` 是泳道术语，不改。对应需求 R2。

### 4.3 导出链命名统一与撞名消除（R3，P0）

　　为解决同包同词三义与跨模块同名异型，定案三组改名加两组注释级统一。`kind` 三义全部复合化/专名化，不留裸 `kind`：

| 结构 | 原字段 → 新字段 | 语义 | 联动 |
| --- | --- | --- | --- |
| `EmittedOp`（oplevel_emitter.py:96） | `kind` → `category`；`EmitReport.by_kind` → `by_category`（:110） | 算子大类 dq/softmax/rope/normalize | 本包 + tests 引用 |
| `eltwise_kernel` 形参（oplevel_kernel.py:347） | `kind` → `variant` | 运算变体 add/mul/sub | f-string 引用同步；发射的 `#pim.activation<...>` 文本逐字节不变 |
| `PhasePlan`（phase_plan.py:150） | `kind` → `phase_kind` | 相位语义 absmax/exp/reciprocal | 本包 + tests 引用 |

　　同名异型两处：`opcompiler_bridge/oplevel_emitter.py:119` 的 `_shape_of`（从 FX 节点元数据取输出形状元组）改名 `_node_shape_of`，消除与 `gml_bridge/from_fx.py:223` 的 `_shape_of`（形状格式化字符串）的跨模块撞名；`genesim_bridge/placement_export.py:103` 的 `_export_seq_len`（判断边是否按导出序列长度线性计字节）改名 `_edge_export_seq_len`，让 `gml_bridge/from_fx.py:402` 的 `_export_seq_len`（导出图序列长度真源）独占此名。成本扩展与 placement 两类附件在同一函数的参数并存（`genesim_bridge/cost_extractor.py:542-551` 的 `export_costs_to_genesim(sidecar_path=..., placement_sidecar=...)`）：形参改名 `cost_ext_path` 与 `placement_file`，调用方 scripts/run_full_pipeline.py 与 scripts/refine_ir_with_flagtree.py 同步；「共用一词」的其余标识符（`SIDECAR_VERSION`、`audit_sidecar_coverage` 等）维持不动（需求待确认 2 默认）。配置双义：`scripts/run_full_pipeline.py` 的 HF 配置 dict 局部 `config`（:126/:212）→ `hf_config`、其 SimpleNamespace 包装 `cfg`（:129）→ `model_cfg`、yaml dict `config`（:1856）→ `sim_yaml`、仿真配置文件名 `config`（:2977）→ `sim_config_name`；`scripts/export_pp_placement.py:215` 的 `cfg` → `hf_config`；`scripts/stress_genesim_multi_batch.py:195` 的 `cfg` → `sim_yaml`。量化双轨只做注释级统一：`gml_bridge/runtime_files.py:176` 的 `write_activation_scale`（Python 侧 scale 写出厂商 `input_sf_*.bin`）函数 docstring 补一行「scale 与厂商字段 sf 是同一量的两种叫法，文件名为厂商契约不改」，删除重复零点函数后（§4.5）零点只走 `write_zero_point` 一条路。对应需求 R3。

### 4.4 死代码与不可达分支删除（R4，P0）

　　为解决零调用符号与永假分支误导维护，按需求 §R4 清单全量删除，删除前每项重跑 grep 复核调用方计数（防清单过时）。9 个零调用函数、1 个死参数（`genesim_bridge/env.py:11` 的 `prepare_triton_env` 删 `pim` 形参，调用方 `scripts/refine_ir_with_flagtree.py:76` 同步删实参）照单执行；`backend/hal_numpy.py:189` 的 `register_plan` 删除时连同其独占字段 `self._plan`（全仓零读）一并删。两处分支的原有/目标对比如下（graph/spec_prop.py）：

```python
# 原有（:400-405，外层已抛错，内层永不可达）
if x_kind == y_kind == "Shard" and x_spec.placement.dim != y_spec.placement.dim:
    raise _unsupported_layouts(node, x_spec, y_spec)
if x_kind == y_kind == "Shard":
    if x_spec.placement.dim != y_spec.placement.dim:
        raise NotImplementedError("Shard 维不一致的逐元素运算需 all_to_all，…")

# 目标（R1 小写化后；内层删除，行为完全等价）
if x_kind == y_kind == "shard" and x_spec.placement.dim != y_spec.placement.dim:
    raise _unsupported_layouts(node, x_spec, y_spec)
if x_kind == y_kind == "shard":
    out = x_spec.placement
    ...
```

```python
# 原有（:1338-1341，空分支占位）
if dst_dpus is not None:
    pass
elif (dst.target is torch.ops.aten._to_copy.default and SPEC_META_KEY in dst.meta):
    dst_dpus = tuple(sorted(dst.meta[SPEC_META_KEY].shard_map))
else:
    dst_dpus = _dpus_of_node(dst, strategy, num_layers)

# 目标（反转条件，语义逐行等价）
if dst_dpus is None:
    if dst.target is torch.ops.aten._to_copy.default and SPEC_META_KEY in dst.meta:
        dst_dpus = tuple(sorted(dst.meta[SPEC_META_KEY].shard_map))
    else:
        dst_dpus = _dpus_of_node(dst, strategy, num_layers)
```

　　`scripts/verify_gml_artifact.py:74-75` 的 `dims == "unknown"` 分支删除（上游 `from_fx._require_shape` 已保证不产 unknown，对照 `gml_bridge/export.py:1381` 同函数无此分支）。对应需求 R4。

### 4.5 仅测试引用函数按依据分类处理（R5，P0）

　　为解决「注释声称的用途与实际使用不符」与被取代旧路径残留，把需求 §R5 清单落成三列定案。保留类（文档依据明确，加一行注释「测试对拍入口，生产不调用」）：`format_spec_report`/`format_fusions`/`format_comm_plan`/`format_kv_layout`/`format_mem_plan`（CLAUDE.md 中间产物可打印要求）、`backend/dpu_sdk.py` 厂商 C API 镜像方法族、`runtime/kernels_pim.py` 三算子镜像（docstring 明示对拍用途）、`runtime/binding.py::bind_plan`（运行期物化等价锚点，同步修正 materialize.py:3 过时注释）、`runtime/kernels.py::tasklet_linear_kernel` 与 `HazardTracker`（hal 语义组件，测试在用）、`runtime/executor.py::run_decode_loop`（5 测试文件 + 剖析脚本的对拍入口）、`backend/hal_numpy.py::query`/`push_xfer`（hal 检查与传输接口完整性）、`opcompiler_bridge/oplevel_emitter.py::EmitReport.skipped`（conftest 与测试断言在消费）。删除类（被取代或无依据，连同其测试同步删）：`write_identity_lut`、`write_activation_zero_point`（零点归一 `write_zero_point`）、`_rewrite_seq_axis`（纯转发壳）、`synth_silu`（pwla_table 取代）、`synth_reciprocal`/`decode_reciprocal`/`lut_placeholder`、`gml_bridge/sharding.py` 整模块、`gml_bridge/export.py::export_llama2`/`export_graph`、`genesim_bridge/paths.py` 三路径函数、`count_mnemonics`、`unpack_fp16_from_high_half`、`gml_field_inventory.field_families_by_op`、`PhasePlan.flp`/`units()`/`kinds()`、`comm/plan.py::plan_cost`+`HostStarCostModel`+`CommCost`、`memory/kv_layout.py::decode_mask`、`comm/lowering.py::broadcast`、`graph/strategy.py::stage_of_dpu`/`layers_of_dpu`、`graph/spec_prop.py::llama_shard_config`（6 个测试改 `llama_strategy(num_stages=1)`）、`contracts/unified_ir.py::spec_of`/`meta_keys_of`/`dimensions_of`（3 个测试改直读 `node.meta[SPEC_META_KEY]`）、contracts 三预留字段 `PIMTensorSpec.pinned_dpu_id`（pim_tensor_spec.py:73）/`PwlaParams.activation_mode`（pwla.py:47）/`CommSegment.dst_ready_after`（comm/plan.py:32）——三者构造点全传默认值、无读取方，删除前逐项 grep 复核。

　　连锁删除单元（ctx 链）：`execute_plan` 形参 `ctx` 改必传（executor.py:575 签名去默认值），删 `:596-599` 全局分支；随后删 `backend/hal_numpy.py` 的 `reset_events`、`bind_inputs`、`_bound_envelope_shapes`/`_bound_num_tokens`/`_bound_batch_size` 字段族及 `bound_shape_env`/`bound_shape_tokens`/`bound_num_tokens` 属性里的全局回退分支（相关引用全仓 34 处，grep 驱动）；`runtime/scheduler.py:84-88` 的 `self.ctx is None` 分支随之删除（ctx 改必传后构造即非 None）；4 个以无 ctx 方式调 `execute_plan` 的测试文件补 `ctx=ExecutionContext()`。`runtime/dependency.py` 的 `address_waits`/`address_wait_gaps` 删除（git 考古 3a2fc2c 确认为未接线辅助，机制本体在 scheduler.py）。`backend/hal_numpy.py:284-313` 的 `dma_in`/`dma_out` 分支删除（生产无发射方，仅测试手工构造，测试同步删）。待确认类一项：`scripts/run_full_pipeline.py::limited_config`——推荐删除并把 `tests/test_genesim_simulation.py` 改用 `prepare_simulation_config`，若该测试意图是测降级路径本身则保留，见 §九。对应需求 R5。

### 4.6 重复逻辑合并（R6，P1）

　　为解决同一骨架多份拷贝的分叉风险，合并需求点名的四个优先组与三个顺延组，口径有差异的两组明确不合并。优先组一，`_prefill_plan` 删除（executor.py:434-442），两处调用（:273、:412）改 `_window_plan(compiled, "prefill", slot_index)`——原函数是 `_window_plan` 的特化复制品，删除后窗口计划只有一个入口。优先组二，transpose 双胞胎合并：两个注册内核名不动（分发表按名派发），公共体提取为 `_transpose_run(hal, dpu_id, cmd, x, order)`：

```python
# 原有（transpose_kernel 与 transpose_int_kernel 各 14 行，仅 order 来源不同）
def transpose_kernel(hal, dpu_id, cmd):
    args = _read_tensor_args(hal, dpu_id, cmd)
    x, order = args[0], tuple(args[1])
    fn = _compiled_view("transpose", [tuple(x.shape), order], ctx=_ctx_of(cmd))
    ...  # 回退/命中/写回 12 行

# 目标
def _transpose_run(hal, dpu_id, cmd, x, order):
    fn = _compiled_view("transpose", [tuple(x.shape), order], ctx=_ctx_of(cmd))
    ...  # 原回退/命中/写回 12 行逐字搬运

def transpose_kernel(hal, dpu_id, cmd):
    args = _read_tensor_args(hal, dpu_id, cmd)
    _transpose_run(hal, dpu_id, cmd, args[0], tuple(args[1]))

def transpose_int_kernel(hal, dpu_id, cmd):
    args = _read_tensor_args(hal, dpu_id, cmd)
    _transpose_run(hal, dpu_id, cmd, args[0], _swap_order(args[0].ndim, args[1], args[2]))
```

　　优先组三，13 个 `_compiled_*` 包装骨架提取为 `runtime/kernels.py` 模块级 `_compiled_kernel(key, build)`（查 `_COMPILED_KERNEL_CACHE`→未命中调 `build()`→`ToolchainUnavailable` 返回 None→`load_kernel`→入缓存；以 `_compiled_eltwise`:305 全文为提取范本），各包装只留缓存键构造与 `OpCompileRequest` 构造闭包。优先组四，shape-env：`exec_plan_gen._shape_env_of`（:684-689）在 U7 ctx 链删除后全局回退已死，收缩为 `return dict(hal.bound_shape_env)` 一行；`scheduler._shape_env` 保留 ctx 分支不合并（提交线程无 ExecutionContext 的线程局部语义，:83-85 注释即设计依据）。顺延组合并：`_run_passes` 两份统一到 `opcompiler_bridge/driver.py`（`_triton_opt` 公有化为 `triton_opt_path`，统一吃 `OPCOMPILER_TRITON_OPT` 覆盖——分叉口径定为「都吃覆盖」，phase_source.py:145 改 import）；`_element_count` 在 U6 删掉 unknown 分支后两份语义一致，`scripts/verify_gml_artifact.py` 改 import `gml_bridge/export.py:1381` 版；权重路径层号解析四份同款提取 `graph/moe_exact.py::layer_of_weight(name)`/`expert_of_weight(name)` 两个助手，spec_prop.py:260/:320 与 moe_exact.py 内部三处改调用（层号正则版 `_STACK_LAYER_RE` 若覆盖 split 版覆盖不了的字段名变体，实施时以测试为准保留正则实现为助手内部实现）；scripts 样板四组（微型 Llama 构造 ×3、vLLM 构造样板 ×3、trace 命令 ×2、sim.yaml 改写 ×2）收拢进 `scripts/run_full_pipeline.py` 可 import 助手，`stress_genesim_multi_batch.py` 与 `bench_*.py` 改 import（先例：stress 已 import run_full_pipeline 的 verify 函数）。明确不合并两组及理由：GML 双解析器（`ceva._parse_gml` token 流 vs `gml_structure_check.parse_blocks` 括号深度——鲁棒性语义不同，合并有引入解析差异的风险）；`write_io_info` 双口径（`export.py:313` repr 版与 `ceva.py:670` 手拼版——读取侧只认后者，口径有意不同）。`_blocks_for` 与 `sched_sim._blocks` 的 ceil-div 重复一并合并到 `memory/kv_layout.py`（executor 与 sched_sim 都已依赖该包）。三张算子分类表（`MNEMONIC_OF`/`_OPLEVEL_CANONICAL`/`_BPATH_PIMIR_SEMANTICS`）注释声明跨仓互钉，保持分立不加同步机制。对应需求 R6。

### 4.7 超长函数拆分（R7，P1）

　　为解决单函数多职责难以断点调试的问题，对头部 8 个函数按「发射分支/阶段切私有函数、编排与顺序不动、对外签名不动」拆分，私有函数命名用各模块既有前缀（gml 发射用 `_emit_`、运行时文件用 `_rt_`、放置用 `_pl_`、mlir 用 `_mlir_<op>`、传播用 `_prop_<kind>`）。定案清单：`gml_bridge/from_fx.py::convert`（1290 行）按 11 个发射分支拆 `_emit_boundary`/`_emit_rope_tables`/`_emit_mask`/`_emit_kv_cache`/`_emit_outputs`/`_emit_op_fields` 等，convert 保留分支调度与收尾；`gml_bridge/export.py::write_runtime_files`（417 行）按文件族拆 `_rt_<族>`；`genesim_bridge/placement_export.py::export_placement_to_genesim`（300 行）拆头部/主体/并发校验三段；`opcompiler_bridge/driver.py::_make_oplevel_mlir`（290 行）按 15 个 `request.op` 分支拆 `_mlir_<op>`；`genesim_bridge/ir_cost.py::analyze_ir`（245 行）拆逐指令分析与汇总两段；`graph/spec_prop.py::_propagate_dpu_node`（193 行）按 8 个算子分支拆 `_prop_<kind>`；`runtime/compile.py::compile_llama2`（352 行）按校验/导出/KV 规格/定容/模板/双计划六阶段拆私有阶段函数；`runtime/exec_plan_gen.py::build_execution_plan`（361 行）按命令发射/MoE 挂接/host 命令拆三段。其余 38 个超长函数本轮不动（需求默认头部 8 个，见 §九）。每项拆分独立成单元，拆完即跑产物字节判据。对应需求 R7。

## 五、改动汇总

　　全部改动只涉及 flagos-pim-compiler 一个仓库：contracts 与 graph/comm/memory 是契约与图编译侧（R1 字面量、R5 删预留与入口函数），runtime/backend 是执行链（R2 重命名、ctx 链与死代码删除、R6 内核骨架合并），三个 bridge 与 scripts 是导出链（R3 命名、R4/R5 删除、R6 样板合并、R7 拆分），tests 全程联动。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
| --- | --- | --- | --- | --- |
| contracts/pim_tensor_spec.py | 修改+删除 | `PLACEMENT_KINDS`/`PARTIAL_REDUCES` 迁入；Literal 与 validate 小写；删 `pinned_dpu_id` 字段 | 全仓档位字面量、spec_prop 构造点 | P0 |
| contracts/op_contract.py | 修改+删除 | import 档位集合；:108-112 注释改实况；`slot_tokens`→`kv_slot_tokens`；删注释性死定义 | driver、op_classify、tests | P0 |
| contracts/gml_lut.py、gml_quant.py、partition_plan.py、pwla.py、unified_ir.py | 删除 | 零调用 5 项 + 仅测试 7 项（§4.4/4.5 清单） | 对应测试文件 | P0 |
| comm/plan.py | 修改+删除 | 大写字面量 8 处；删 `dst_ready_after`、`plan_cost`/`HostStarCostModel`/`CommCost` | mem_planner、tests | P0 |
| comm/lowering.py | 删除 | 删 `broadcast` | 测试 | P0 |
| graph/spec_prop.py | 修改+删除 | 大写约 30 处；删 :400-405 内层、:1338-1341 空分支、`llama_shard_config`、`format_spec_report` 加注释；层号解析改调用助手 | 切分传播全链、6 测试文件 | P0 |
| graph/strategy.py、moe_exact.py、opt_passes.py 等 | 修改+删除 | strategy 删 `stage_of_dpu`/`layers_of_dpu`；moe_exact 新增层号/专家号助手；其余包大写清零 | tests | P0 |
| memory/kv_layout.py | 修改+删除 | 删 `decode_mask`；`write_block_table` 形参随 `block_ids` 改名；新增 `_blocks_for` 公有化宿主 | executor、sched_sim | P0 |
| runtime/executor.py | 修改 | §4.2 表全部改名；`ctx` 必传 + 删全局分支；删 `_prefill_plan`；`run_decode_loop`/`available_windows`（删）/`run_one_step` 注释 | 全部执行测试 | P0 |
| runtime/compile.py | 修改 | `parallel_slots` 别名消除；档位相关字面量（grep 驱动） | 编译链 | P0 |
| runtime/kernels.py | 修改+删除 | §4.2 内核段改名；`tasklet_linear_kernel` 加注释；U8：`_compiled_kernel` 提取、transpose 合并、info 键改名 | 内核测试、路由测试 | P0 |
| runtime/exec_plan_gen.py | 修改+删除 | :460 简化；删 `_moe_layer_of`；`_shape_env_of` 收缩；`dpu_index` 归一 | 计划生成测试 | P0 |
| runtime/scheduler.py、binding.py、dependency.py、sched_sim.py、materialize.py | 修改+删除 | scheduler 删 ctx-None 分支；binding `block_slot`→`window_index`；dependency 删两辅助；materialize.py:3 注释修正 | 调度测试 | P0 |
| backend/hal_numpy.py | 修改+删除 | 删 `register_plan`/`wram_ptr`/`_plan`/`reset_events`/`bind_inputs`/`_bound_*`/`dma_in`/`dma_out` 分支；`query`/`push_xfer` 加注释 | hal 测试 | P0 |
| backend/vllm_worker.py | 修改 | `computed`→`vllm_computed`；窗口号变量随 U2 | vLLM 集成测试 | P0 |
| backend/dpu_sdk.py、kernels_pim.py、hal_vendor.py | 修改 | 保留项加「测试对拍入口」注释；hal_vendor 不动 | 无 | P0 |
| genesim_bridge/placement_export.py | 修改 | `_export_seq_len`→`_edge_export_seq_len`；`_file_sha256`→公有 `file_sha256` | run_full_pipeline、ceva | P0/P1 |
| genesim_bridge/cost_extractor.py、ir_cost.py、op_classify.py、env.py、paths.py | 修改+删除 | cost_extractor 两形参改名+注释混排修；删 `count_mnemonics`/`pim` 死参/三路径函数；op_classify 局部随 `kv_slot_tokens` | 脚本、tests | P0 |
| gml_bridge/from_fx.py、export.py、ceva.py、runtime_files.py、sharding.py、phase_data.py | 修改+删除 | from_fx 删 `_rewrite_seq_axis` + U9 拆 convert；export 删 `export_llama2`/`export_graph`/`write_runtime_files` 拆分、`_element_count` 成为唯一实现；ceva 删 `graph_dir_of`（内联）/`unpack_fp16_from_high_half`、sha256 改 import；runtime_files 删两函数+注释；sharding.py 整删 | GML/CEVA 测试 | P0/P1 |
| opcompiler_bridge/oplevel_emitter.py、oplevel_kernel.py、phase_plan.py、phase_source.py、driver.py | 修改+删除 | kind 三义改名（§4.3）；删 `phase_count`/`flp`/`units`/`kinds`；`_run_passes`/`triton_opt_path` 归一 driver；U9 拆 `_make_oplevel_mlir` | 算子编译测试 | P0/P1 |
| scripts/run_full_pipeline.py、verify_gml_artifact.py、refine_ir_with_flagtree.py、profile_execution.py、bench_*.py、gml_field_inventory.py、stress_genesim_multi_batch.py、export_pp_placement.py | 修改+删除 | config 双义改名（§4.3）；删 unknown 分支/`limited_config`（待确认）/死参实参/`overlap_matrix`/`field_families_by_op`；样板合并；`file_sha256` 改 import | 脚本自测、tests | P0/P1 |
| tests/（约 40 个文件） | 修改+删除 | 66 处大写字面量；50 处 `slot_index`；ctx-less 调用 4 文件；被删函数引用同步；新增守卫测试 | 回归网 | P0 |
| tests/test_naming_guards.py | 新增 | 档位小写扫描守卫 + 集合同源守卫（§7.1） | 常驻回归 | P0 |

### 5.2 新增/修改的数据结构

　　新增数据结构仅一个：`contracts/pim_tensor_spec.py` 顶部的两个模块级 frozenset（`PLACEMENT_KINDS`、`PARTIAL_REDUCES`），值域与 op_contract 现值逐字相同，op_contract 改为 import——默认行为等价于改动前。修改的数据结构：`Placement.kind` 的 Literal 取值改小写（合法值集合不变、仅拼写）；`PIMTensorSpec` 删 `pinned_dpu_id` 字段（contracts/pim_tensor_spec.py:73）——它的三个构造点（graph/spec_prop.py 的 `_host_spec`/`_dpu_spec`/`_weight_spec`，全传 None）用**位置实参**且字段排在 `dtype` 之前，单删字段会静默错位，故删字段的同时同步删三处构造实参；`PIMTensorSpec.validate` 不读它、全仓无其他读取方，风险封闭在 spec_prop 单文件；`OpCompileRequest.slot_tokens`→`kv_slot_tokens` 为关键字字段（默认 None），全部构造点按关键字传参，grep 驱动无错位风险；`EmittedOp.kind`→`category`、`PhasePlan.kind`→`phase_kind` 均为关键字/具名字段，无位置构造风险（实施时 grep 复核）。

### 5.3 接口变更

　　签名级变更五处，均为收窄或改名：`execute_plan(ctx=...)` 由可选变必传（生产三处已全传，4 个测试文件补参）；`prepare_triton_env()` 删 `pim` 形参（调用方 1 处同步）；`export_costs_to_genesim` 两形参改名（关键字调用方 2 处同步）；`step_wave_batched` 形参 `wave`→`requests`（7 处引用按位置/关键字同步）；`DpuShard`/`Placement` 构造协议不变（值域拼写统一）。其余全部为模块内部标识符改名，不影响任何跨模块签名。对外产物（GML 文本、pimir 属性、placement/成本扩展文件、CEVA 输入、payload 键）零变化。

## 六、实施计划

### 6.1 阶段划分与依赖

　　实施前置：在途 18 文件改动落地为基线（用户下令提交）+ 基线全量回归留档（`test-results/pytest-latest.md`）。P0 批次顺序 U1→U2/U3/U4/U5→U6→U7；P1 批次 U8→U9。每单元完成后立即跑受影响回归并记录净增删行数（CLAUDE.md 要求），批次末全量回归。

### 6.2 任务拆分与并行化分析

| 单元 | 内容（对应 §4 节） | 主要文件 | 前置 | 并行性 |
| --- | --- | --- | --- | --- |
| U1 | R1 契约单轨化 | pim_tensor_spec/op_contract/comm/graph/runtime + tests 66 处 | 基线 | 无（先行） |
| U2 | R2 执行链命名（executor/compile/vllm/binding/op_contract.slot_tokens/op_classify） | §4.2 表上半 | U1（compile.py、exec_plan_gen 同文件） | 与 U3/U4/U5 可并行 |
| U3 | R2 内核链命名（kernels owner/长度链/info 键、exec_plan_gen dpu_index） | §4.2 表下半 | U1 | 与 U2 文件不相交，可并行 |
| U4 | R3 kind 三义 + 撞名 + cost_extractor 形参 + 量化注释 | opcompiler_bridge 三文件、from_fx、placement_export、cost_extractor | U1 无关，可与 U2/U3 并行 | 可并行 |
| U5 | R3 config/cfg 双义 | scripts 五文件 | 无 | 可并行 |
| U6 | R4 死代码删除 + 两分支 | §4.4 清单（跨 12 文件） | U1–U5 之后（重命名后再删，调用方计数才准） | 单元内按文件并行 |
| U7 | R5 三列分类 + ctx 链删除 | §4.5 清单（executor/hal/scheduler/tests） | U2（同文件）、U6 | ctx 链与删除类可内部分两波 |
| U8 | R6 合并（八组） | executor/kernels/export/verify_gml_artifact/driver/moe_exact/placement_export/sched_sim + scripts | U6（unknown 分支删后 `_element_count` 才同义）、U7（ctx 链删后 `_shape_env_of` 才收缩） | 组间按文件并行 |
| U9 | R7 拆分（头部 8 函数） | from_fx/export/placement_export/driver/ir_cost/spec_prop/compile/exec_plan_gen | U4（同文件 hunks）、U8 | 函数间可并行，同文件串行 |

　　共享可变状态检测（串行硬约束）：U1 与 U2/U3/U6 共享 exec_plan_gen.py、spec_prop.py、compile.py——U1 必须先合并；U2 与 U7 共享 executor.py、hal_numpy.py——U7 在 U2 后；U3 与 U8 共享 kernels.py——U8 在 U3 后；U4 与 U9 共享 from_fx.py、driver.py——U9 在 U4 后；U6 与 U8 共享 verify_gml_artifact.py——U8 在 U6 后。合并顺序即上表拓扑序，每个单元一个合并点。

### 6.3 每阶段的回归门槛

　　U1 合并点：L1（全量 `python -m pytest tests/ -x -q`）。U2–U5 各合并点：L0（各单元受影响测试文件，按 tests/README.md 文件索引选取）。U6、U7 合并点：L1。U8 合并点：L1 + 产物字节判据（GML/pimir 相关测试）。U9 合并点：L1 + L2（`python -m pytest tests/ -q -m slow`）+ 产物字节判据。全程用例数不得低于基线减去被删测试的登记数。

## 七、验证与测试方案

　　验证分四层：单元层用受影响测试文件快速定位（每个改动单元合并前必过）；集成层用全量回归与端到端接线脚本兜住跨模块影响（批次末）；产物层用既有字节级判据测试证明「产出完全一致」（重构类需求的最高判据）；守卫层用两个新增源码扫描测试把单轨约定固化为常驻断言，防止回潮。

### 7.1 单元测试清单

　　新增 tests/test_naming_guards.py 两个用例，仿照 tests/test_flagtree_ods_hygiene.py 的源码扫描写法：

```python
def test_placement_kind_lowercase_only():
    """生产九包+scripts 不得再出现大写档位字面量。"""
    # 扫 contracts/ graph/ comm/ memory/ runtime/ backend/ genesim_bridge/
    # gml_bridge/ opcompiler_bridge/ scripts/ 的 .py 源码文本，
    # 断言 '"Shard"'、'"Replicate"'、'"Partial"' 零命中，命中即列出文件:行号。

def test_placement_kinds_single_source():
    """档位集合只有 pim_tensor_spec 一份定义，op_contract 是引用。"""
    from contracts import op_contract, pim_tensor_spec
    assert op_contract.PLACEMENT_KINDS is pim_tensor_spec.PLACEMENT_KINDS
    assert op_contract.PARTIAL_REDUCES is pim_tensor_spec.PARTIAL_REDUCES
```

　　既有回归按单元选取：U1 跑 tests/test_spec_prop.py、test_comm_plan.py、test_exec_plan_gen.py、test_pimir_layout.py；U2 跑 tests/test_multi_request_decode.py、test_parallel_requests.py、test_slot_isolation.py、test_sidecar_concurrency.py、test_executor_llama2_7b.py（logits 容差判据 max<0.2 / mean<0.02）；U3 跑 tests/test_kernels.py、test_moe_rows_kernels.py；U4 跑 tests/test_opcompiler_ops.py、test_oplevel_emitter_live.py；U6/U7 跑 tests/test_hal_numpy.py、test_runtime_scheduler.py、test_unified_ir_contract.py 及各被删符号对应文件；U8 跑 tests/test_gml_export.py、test_verify_layers.py；U9 全量。

### 7.2 集成验证

　　每个批次末：`python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation`（跨三仓接线，不跑仿真）确认编译主链贯通。产物字节判据依赖既有测试（tests/test_gml_export.py、test_ceva_export.py、test_pimir_layout.py 对产物文本的逐字节/结构断言）——这些测试通过即证明重构未改变任何外部产物。U9 批次末另跑 `python -m pytest tests/ -q -m slow`（GeneSim 端到端仿真）。

### 7.3 验收标准

　　对应需求 §五逐项：R1——生产与 tests 大写档位字面量 grep 零命中 + `PLACEMENT_KINDS is` 同源断言通过；R2——§4.2 表逐行 grep 复核「同函数双名指同物」清零，token 级一致判据通过；R3——`grep -n "kind" opcompiler_bridge/*` 仅剩 `category`/`variant`/`phase_kind`/payload 键，`_shape_of`/`_export_seq_len` 各只剩一处定义；R4——11+3 项清单逐项 grep 零命中；R5——三列清单落定、删除类零命中、保留类注释到位、limited_config 有结论；R6——四个优先组 + 三个顺延组单一实现 grep 确认、两组不合并理由在案；R7——8 个函数拆分后均 <约 150 行且产物字节判据通过。全程每单元报净增删行数，预估净删超 1500 行。

## 八、对需求文档的修正记录

1. 需求 R1 说「`PLACEMENT_KINDS`（contracts/op_contract.py:115）成为唯一档位集合真源，pim_tensor_spec 从那里 import」。实测修正：改为集合常量**上移到 pim_tensor_spec.py**，op_contract 反向 import。依据：两文件当前零 import 关系（contracts/op_contract.py 仅依赖标准库），`DpuShard` docstring 自述是「Placement 维的下发载体」（上层），基础层不应依赖上层。  
2. 需求 R6 说 shape-env「三份互为复制」应合并。实测修正：`runtime/scheduler.py:78-97` 的 `_shape_env` 因线程局部语义（提交线程未安装 ExecutionContext，:83-85 注释明示）无法复用 hal 属性，**不合并**，仅删其 ctx-None 死分支；真正合并的是 `exec_plan_gen._shape_env_of`（收缩为一行调 `hal.bound_shape_env`，且依赖 U7 ctx 链先行删除）。  
3. 需求 R4 说 `verify_gml_artifact.py` unknown 分支「中置信」可删。实测维持删除并升级依据：`gml_bridge/from_fx.py:387-399` 的 `_require_shape` 已改为直接抛错、明说不产 unknown，同函数在 `gml_bridge/export.py:1381` 无此分支，删除安全。  

## 九、待确认事项

1. 实施前置：在途 18 文件改动需先提交落地为基线（CLAUDE.md 规定提交需用户明确下令），或另行确认基线处理方式。  
2. 「共用一词」的标识符级跨仓改名（`SIDECAR_VERSION`、`sidecar_path` 残余引用等）维持需求默认：本轮不改，仅消除同函数并存。  
3. `scripts/run_full_pipeline.py::limited_config` 判定：推荐删除并让 tests/test_genesim_simulation.py 改用 `prepare_simulation_config`；若该测试意图是测降级配置路径本身，则保留并加注释。  
4. `format_*` 五个打印函数维持需求默认：不加生产开关，仅加「测试对拍入口」注释。  
5. R7 拆分范围维持需求默认：头部 8 个函数，其余 38 个超长函数留待后续轮次。  
6. 候选落选记录：改动单元按文件纵切（落选，交叉 hunks 不可回退）；`_compiled_*` 骨架用装饰器实现（落选，隐式签名魔法超过收益）。  

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |
| --- | --- | --- |
| PIM | 存算一体（Processing-in-Memory），计算单元自带存储的芯片架构 | 速览 |
| 对拍 | 把编译器输出与单卡 PyTorch 输出逐条比对找差异的验证手段 | 1.1 |
| contracts/ | 全仓字段约定的唯一真源目录 | 1.1 |
| placement | 张量在多台 DPU 之间的放置方式，三档：shard 切分/replicate 复制/partial 局部和归约 | 1.1 |
| 档位双轨 | 同一三档取值在两份契约文件里大小写不同，靠运行时 lower() 粘合的现状 | 二 |
| DpuShard | 放置决策随请求下发的载体结构（contracts/op_contract.py） | 二 |
| payload | 执行命令携带的参数字典；`payload["mram_offset"]` 是内核编译缓存键，禁改 | §4.2 |
| wave | 按并发宽切出的执行组（M3 里程碑设计的术语，git 提交 2138cf4） | 二 |
| 窗口（window） | 每份并发请求独占的激活与块表内存缓冲 | §4.2 |
| ctx（ExecutionContext） | 一次执行的上下文（输入值、事件表、泳道），执行必须携带 | 二 |
| 泳道（lane） | 同一请求内部命令严格排队的执行通道，键为 lane_key | §4.2 |
| FX（torch.fx） | PyTorch 导出的函数级中间图，from_fx.py 把它翻译成 GML | 二 |
| GML | 厂商图描述格式 | 1.1 |
| pimir | 厂商 PIM 方言的 MLIR 中间表示，`#pim.placement` 是其放置属性 | 二 |
| 相位（phase） | 硬件引擎一次遍历的执行单元（PhasePlan 结构） | §4.2 |
| mnemonic | pim 方言算子名（如 pim.matmul），GeneSim 成本侧的算子身份 | §4.2 |
| pwla | 分段线性近似的量化查表方案（取代旧 silu 查找表） | §4.5 |
| HazardTracker | hal_numpy 里记录访存冲突（冒险）的组件 | §4.5 |
| 影子行 | 批次执行里为凑满包络 B 复制的占位行，不采样只撑形状 | §4.2 |
| grep 门禁 | 用全文检索断言「旧名字/死符号零残留」的机械验收步骤 | 3.1 |
| 产物字节判据 | 重构前后生成的厂商格式文件逐字节相同 | 3.1 |
| L0/L1/L2 | 回归分级：受影响文件 / 全量常规 / 全量+slow 慢用例 | §6.2 |

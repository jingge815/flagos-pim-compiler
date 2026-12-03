# 需求文档：生产代码变量语义统一与死代码清理

> 文档编号：request-naming-deadcode-20261203
> 创建日期：2026-12-03
> 关联项目：flagos-pim-compiler（/data/fjg/pengcheng/flagOS 工作区）

**速览**
　　这个仓库是一个把大模型推理编译到「存算一体芯片」上的编译器（芯片里每个计算单元自己带存储，编译器要提前规划好数据怎么切、放哪、怎么搬）。最近连续几轮功能快速迭代（多请求并发、MoE 精确派发、动态形状编译）在代码里积累了两类债：一是同一个概念用好几个不同名字（最严重处一个解码主循环函数里就有 8 个名字指同一批请求，还有两处名字一样但含义不同、靠猜上下文区分）；二是永远不会被执行的代码（没有任何调用方的函数、永远走不到的分支、重复粘贴的逻辑块，最长的单个函数 1290 行）。本轮分两档清理：第一档把每个概念统一成一个名字、删掉确认无用的代码，程序行为一点不变；第二档合并重复逻辑、拆短超长函数，行为等价但逐项独立验证。改完的效果是代码能被人和 AI 快速读懂、能下断点调试，正确性由仓库现成的全量回归与逐 token 对拍测试证明。

## 一、需求背景与目标

　　本仓的验证判据是与单卡 PyTorch 逐 token 对齐：任何编译器改动都必须在数值上不改变输出，这是全部重构工作的前提。项目规范（flagos-pim-compiler/CLAUDE.md）早已规定命名必须与方案术语一致（`part_id`、`dpu_id`、`placement`、`valid_len`），并明令「已有 `batch` 时不得再引入 `wave` 或 `group` 指同一概念」，但这条规则管住了新增代码，没有回收存量——2026-11-25 至 12-02 的多 batch 并发与 MoE 精确派发迭代中，同一数据流上的概念在每个文件里各自起名，累积到今天需要专门一轮回收。

　　2026-12-03 由三路子代理对全部生产代码（contracts、graph、comm、memory、runtime、backend、genesim_bridge、gml_bridge、opcompiler_bridge 九个包加 scripts 目录，约 4 万行）做了通读清点，主对话抽检 5 组关键断言全部属实。实测结论：变量语义混用家族 16 个（其中约 10 个有「同一函数内交替」或「撞名实害」级证据）；全仓零调用的确认死代码 9 个函数加 1 个死参数；生产零调用、仅测试引用的函数与模块约 22 项；不可达或空分支 6 处；重复逻辑块 21 组；超过 80 行的多职责函数 46 个，最大者 `gml_bridge/from_fx.py:977` 的 `convert`（负责把编译器内部图逐节点翻译成厂商 GML 文本的函数）达 1290 行。

　　本轮目标按用户确认的决策执行：范围是生产代码全仓（tests 目录约 5.5 万行只在改名联动时同步修改，不做测试自身的清理）；改动分两档，P0 档做重命名统一与死代码删除（行为不变），P1 档做重复逻辑合并与超长函数拆分（行为等价，逐项独立验证）；生产零调用、仅测试引用的函数按文档依据分类处理；契约层（contracts 目录，全仓字段约定的唯一真源）的变更纳入 P0，其中 placement 三档取值的大小写统一方向已由跨仓实测定案为向小写对齐（依据见第七节修正 1）。

　　核心思路是「契约先行、一概念一名、删优于加、产物零变化」：先让 contracts 目录的档位真源单轨化，再按家族重命名执行链与导出链，随后删除确认死代码并对仅测试引用的函数逐项定夺，P1 档最后做。全程不动 genesim 仓与 FlagTree 仓，不改任何数值语义，厂商格式产物——GML 文本（厂商图描述格式）、pimir 属性（厂商 PIM 方言中间表示里的放置标注）、placement 与成本扩展文件（交给仿真器的放置清单与成本附件）——保持逐字节不变，这些既是约束也是验收判据。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按「从契约到模块、从命名到删除、从 P0 到 P1」递进组织：R1 先统一契约真源，R2、R3 分别清理执行链与导出链的命名，R4、R5 处理死代码，R6、R7 是行为等价的第二档。

**R1（P0）placement 三档取值单轨化**

　　张量在多台 DPU（设备端计算单元）之间怎么放，全仓有三个档位：按维切开（shard）、整份复制（replicate）、各持局部和再归约（partial）。这个概念是全仓最基础的契约之一，但两份契约文件各写了一套大小写不同的取值，是全部命名违例里层级最高的一处。

　　现状：`contracts/pim_tensor_spec.py:11` 的 `Placement.kind` 字段用大写 `Literal["Shard", "Replicate", "Partial"]`（图侧放置规格的档位定义），其 `validate` 与 `graph/spec_prop.py`（切分传播）、`comm/plan.py`（通信计划表）共 71 处生产代码用大写字面量比较；而 `contracts/op_contract.py:115` 的 `PLACEMENT_KINDS`（下发侧档位集合，frozenset）与 `DpuShard.kind`（下发载体）用小写 `{"shard", "replicate", "partial"}`，`contracts/mlir_layout.py:148`（把放置决策翻译成 pimir 属性文本的函数）按小写判断并直接发射 `kind = {shard.kind}` 到 `#pim.placement` 属性。两套取值之间唯一的粘合点是 `runtime/exec_plan_gen.py:460` 的 `.lower()` 调用（执行计划生成时把图侧档位转小写）。`contracts/op_contract.py:110` 的注释声称「三处逐字对应，是一条契约」，与大小写不一致的事实相矛盾（该注释还引用了 FlagTree 中不存在的枚举名，见第七节）。tests 目录大写字面量 66 处、小写 26 处。

　　需求：全仓统一到小写。`contracts/pim_tensor_spec.py` 的 `Literal` 与 `Placement.validate` 改为小写取值；`PLACEMENT_KINDS`（contracts/op_contract.py:115）成为唯一档位集合真源，`pim_tensor_spec.py` 引用它而不再自写取值；删除 `runtime/exec_plan_gen.py:460` 的 `.lower()` 粘合；71 处生产字面量与 66 处测试字面量机械替换；`contracts/op_contract.py:108-112` 的过时注释同步修正。对外可见的 `#pim.placement` 属性文本本来就是小写，此改动对外部产物零影响。

　　本文采用「生产与 tests 的大写档位字面量 grep 零命中、`python -m pytest tests/ -x -q` 全绿、GML 与 pimir 产物相关测试（tests/test_gml_export.py、tests/test_pimir_layout.py、tests/test_ceva_export.py）字节级判据通过」进行验收。

**R2（P0）执行链并发语义命名统一（runtime 与 backend）**

　　这是用户主诉「变量使用混乱」最强的实证所在地：解码主循环里同一批并发请求有 8 个名字，读一个函数要在五个文件之间来回确认哪些名字是同一个东西。

　　现状四组。其一，`runtime/executor.py:478-567` 的 `run_one_step`（解码单步主循环）内 `slots`、`pending`、`max_windows`、`batch_size`、`width`、`waves`、`wave`、`rows` 八个名字指同一批请求的不同投影；`executor.py:548` 把 `waves` 摊平改名 `rows` 传给 `step_wave_batched`（按并发组批量执行一步的函数，executor.py:298），其参数叫 `wave`，函数内立刻重组为 `groups`，切片再传给 `_exec_group_batched`（executor.py:356）又改名 `rows`。其二，`runtime/compile.py:601-605` 把参数 `num_parallel_slots`（并发窗口数上限）改名局部变量 `parallel_slots`，`compile.py:768` 再改回字段名。其三，`backend/vllm_worker.py:606` 的条件 `computed < slot.valid_len`——同一个表达式里，`computed`（vLLM 返回的已算完 token 数）与规范名 `valid_len`（请求已合法产出的 token 数）是同一个量的两个名字。其四，`slot` 一词六义：KV 物理块号列表（`KVBlockTable.slots`，executor.py:61）、请求映射表（`RequestTable._slots`，executor.py:119）、请求对象参数名 `slot`、窗口号 `slot_index`（executor.py:190）、请求槽号 `request_slot`（executor.py:91）、KV 物理槽号 `physical_slot`（runtime/kernels.py:1539）；其中 `kernels.py:1560` 的 `slot = physical_slot(owner, r, block)`（int 槽号）与 executor.py 全篇 `slot: RequestSlot`（对象）完全撞名且同处一条 KV 写入数据流。另有注意力内核一条调用链上的地址五名轮换 `k_off→base→plane_off→table_addr→offset`（kernels.py:1407-1762），以及 `owner` 与 `dpu_id` 并存（kernels.py 注意力段 32 处 `owner` 实为持有 KV 区域的 dpu_id）。

　　需求：设计阶段产出一张「一概念一名」对照表后实施，原则有三条。第一，同一数据流内一个概念只允许一个名字；同一概念的不同投影（数量、列表、单个对象）允许派生词，但必须以标准词为词根（如窗口数 `num_windows` 与窗口 `window`）。第二，`slot` 一词收窄到单一含义，其余改用方案术语词根（窗口 `window`、物理槽 `physical_slot`、请求槽按编译期契约名）。第三，重命名只改标识符与必要注释，不改任何计算顺序与数值；CLAUDE.md「已有 `batch` 不得引入 `wave`/`group` 同义新词」的既有规则同样约束本轮选词。对照表落定前不在文档里锁定具体新名。

　　本文采用「对照表入 docs 且覆盖全部四组实证、逐家族 grep 复查『同函数内双名指同物』清零、`python -m pytest tests/ -x -q` 全绿、tests/test_parallel_requests.py 与 tests/test_multi_request_decode.py 的 token 级一致判据通过」进行验收。

**R3（P0）导出链命名统一与撞名消除（bridge 与 scripts）**

　　导出链把编译器内部表示翻译成三种外部产物（GeneSim 仿真器的成本与放置文件、厂商 GML 文本、算子编译请求），这条链与厂商格式和仿真器契约贴得最近，命名债的形态从「一名多义」升级为「同名撞名」。

　　现状五组。其一，`kind` 在 opcompiler_bridge 同一个包里承载三种不同结构字段：算子大类 `"dq"/"softmax"/"rope"`（opcompiler_bridge/oplevel_emitter.py:96）、运算变体 `"add"/"mul"/"sub"`（opcompiler_bridge/oplevel_kernel.py:349）、相位语义 `"absmax"/"exp"/"reciprocal"`（opcompiler_bridge/phase_plan.py:150）——三个定义在同一包内互相 import 的情况下并存，读 `op.kind` 与 `kind=` 是两个概念。其二，节点名一族 8 名（`name`/`label`/`fx_name`/`pim_fx_name`/`func`/`node_name`/`previous_name`/`original_name`，横跨 GML 层、FX 层（torch.export 导出的函数级中间图）与 MLIR 函数层），且已造成同名异型实害：`gml_bridge/from_fx.py:223` 的 `_shape_of` 返回字符串 `"1x64x56x56"`，`opcompiler_bridge/oplevel_emitter.py:119` 的 `_shape_of` 返回元组，后者 import 了前者所在模块，from_fx.py:126 的 docstring 自己写明「不要叫 `_shape_of`——重名会互相覆盖」；`_export_seq_len` 也在 `genesim_bridge/placement_export.py:103`（判断边是否按导出序列长度计字节）与 `gml_bridge/from_fx.py:402`（记录导出图用的序列长度）双定义异义。其三，`run_full_pipeline.py`（端到端流水线脚本，3030 行）同一文件内 `config` 两义——`:126`、`:212` 是 HF 模型配置 dict，`:2977` 是仿真配置文件名字符串，`:1856` 又是 yaml dict；`cfg` 在 `export_pp_placement.py:215` 指 HF 配置、`run_full_pipeline.py:129` 指命名空间包装、`stress_genesim_multi_batch.py:195` 指 yaml，三处两义。其四，量化参数双轨：Python 侧统一 `scale`/`zero_point`，GML 文件侧统一 `sf`/`zp`，`gml_bridge/runtime_files.py:176-193` 的 `write_activation_scale`（参数 scale）写出的文件名却是 `input_sf_*.bin`，同文件还有 `write_activation_zero_point`（:193，按消费者加槽位写零点）与 `write_zero_point`（:324，按给定文件名写）两个零点函数并存。其五，「成本扩展文件」与「placement 文件」两种不同附件在参数名中共用一词：`genesim_bridge/cost_extractor.py:542-551` 的 `export_costs_to_genesim` 同时有 `sidecar_path`（成本文件）与 `placement_sidecar`（放置文件）两个参数；该词还延伸到跨仓契约（genesim 仓的 v4 并发契约沿用此称呼），故标识符级改名列为待确认事项（第八节），本轮先消除同函数并存与注释混排（cost_extractor.py:244 与 :484 两种所指混用）。

　　需求：`kind` 按承载结构分别改名（新名设计阶段定，原则是同包内同名词不得出现在两种结构的字段上）；`_shape_of` 与 `_export_seq_len` 同名异型合并或改名消除撞名；`config`/`cfg` 按域改名（如 HF 配置与仿真配置各自专名）；量化参数建立单一换名规则——厂商文件侧字段名 `sf`/`zp` 是外部契约不动，Python 侧统一 `scale`/`zero_point`，转换点集中一处并加一行注释说明对应关系。

　　本文采用「同包同名词多义 grep 清零、同名异型函数清零、`python -m pytest tests/ -x -q` 全绿、GML 与 CEVA 产物字节级判据（tests/test_gml_export.py、tests/test_ceva_export.py）通过」进行验收。

**R4（P0）确认死代码与不可达分支删除**

　　死代码的直接代价是误导：读者会以为被取代的旧路径还在生效，为不存在的分支维护心智。本仓没有任何 lint 或静态检查配置（`.flake8`、`pyproject.toml`、`ruff.toml` 均不存在），死代码只能靠人工发现，存量只会越积越多。

　　现状两组。全仓零调用（生产与测试均无调用方，grep 全仓验证）：`runtime/exec_plan_gen.py:84` 的 `_moe_layer_of`（按层标记找 MoE 层号）、`backend/hal_numpy.py:189` 的 `register_plan`（计划注册方法，其写入的字段全仓无人读）、`backend/hal_numpy.py:217` 的 `wram_ptr`（WRAM 指针查询方法）、`contracts/gml_lut.py:121` 的 `synth_exp`（指数查找表合成）与 `:154` 的 `eval_lut`（查找表求值）、`contracts/partition_plan.py:116` 的 `PartitionPlan.clusters_of_stage`（按流水段取连通簇）、`contracts/gml_quant.py:193` 的 `LUT_ENTRY_DTYPE`（查找表条目类型常量）、`scripts/profile_execution.py:89` 的 `ProfileResult.overlap_matrix`（重叠度矩阵字段）、`opcompiler_bridge/phase_source.py:92` 的 `PhaseSource.phase_count`（相位计数方法），外加一个死参数——`genesim_bridge/env.py:11` 的 `prepare_triton_env(pim: bool = False)`（准备 Triton 子进程环境变量）函数体从不读 `pim`，而调用方 `scripts/refine_ir_with_flagtree.py:76` 还在认真传 `pim=args.ir_level == "pimir"`。不可达与空分支：`graph/spec_prop.py:400-404` 的内层 raise（第 400-401 行已对同条件抛错，402-404 的 `NotImplementedError` 永远走不到）、`graph/spec_prop.py:1338-1339` 的 `if dst_dpus is not None: pass` 空分支、`scripts/verify_gml_artifact.py:74-75` 的 `dims == "unknown"` 分支（上游 `_require_shape` 已改为直接抛错，中置信）。

　　需求：逐项删除；删除前对每一项重新 grep 复核调用方计数（防止通读清单漏报或过时）；`prepare_triton_env` 改签名并同步调用方；随删的还有被删除项专用的过时注释（如 `runtime/materialize.py:3` 声称静态路径仍走 `bind_plan` 的注释，该函数生产零调用，注释已过时，见第七节修正 2）。

　　本文采用「清单逐项 grep 零命中、`python -m pytest tests/ -x -q` 全绿、每次改动附净增删行数报告（CLAUDE.md 既有要求）」进行验收。

**R5（P0）仅测试引用函数按依据分类处理**

　　「生产零调用、仅测试引用」是死代码判定里最需要逐项定夺的一档：有些是文档明确要求的对拍入口，有些是被新路径取代后忘了删的旧壳，不分类一刀切会把两类混在一起。实测约 22 项（完整清单在设计阶段落定，此处列代表）。

　　现状三类。文档依据明确的保留类：`format_spec_report`（graph/spec_prop.py:1387）等 5 个 print 格式化函数（CLAUDE.md 要求关键中间产物能打印）、`backend/dpu_sdk.py` 的厂商 C API 镜像方法族（`dpu_load`、`dpu_launch` 等 10 个，镜像完整性是接口的设计意图）、`runtime/kernels_pim.py` 的三个算子镜像（模块 docstring 明示按算子级名字供算子编译对拍）。被取代或无依据的删除类：`gml_bridge/runtime_files.py:253` 的 `write_identity_lut`（生产已走融合查找表路径）、`gml_bridge/runtime_files.py:193` 的 `write_activation_zero_point`（生产零点全走 `write_zero_point`）、`gml_bridge/from_fx.py:504` 的 `_rewrite_seq_axis`（docstring 自述纯转发旧名）、`contracts/gml_lut.py:108` 的 `synth_silu`（生产 silu 表已改走 pwla_table，pwla 是分段线性近似的量化表方案）、`gml_bridge/sharding.py` 整模块（仅一个测试文件引用，生产链完全不 import）、`gml_bridge/export.py:436` 的 `export_llama2` 与 `:90` 的 `export_graph`（生产导出已改走 `export_gml.py` 的组合入口且注释明示刻意绕开）、`genesim_bridge/paths.py` 的三个站点路径函数（`qwen3_8b_model_dir`、`gml_reference_dir`、`gml_ours_graph`，生产零调用）、`scripts/run_full_pipeline.py:1998` 的 `limited_config`（主链已用 `prepare_simulation_config`）、`genesim_bridge/ir_cost.py:807` 的 `count_mnemonics`、`gml_bridge/phase_data.py:84` 的 `unpack_fp16_from_high_half`（docstring 称用于回读校验但生产零调用）、`contracts/comm` 侧整块未接生产的成本模型（`comm/plan.py:376-391` 的 `HostStarCostModel`、`CommCost`、`plan_cost`）。存疑待定类（每项需给出接线、删除或加注释标记三种结论之一）：`runtime/binding.py:39` 的 `bind_plan`（运行期物化逐字节等价的测试锚点）、`runtime/dependency.py:56` 的 `address_waits` 与 `address_wait_gaps`（注释声称的运行期 shadow 校验从未接线）、`runtime/kernels.py:156` 的 `tasklet_linear_kernel`（HazardTracker 冒险记录路径在生产内核中的唯一调用者，生产零触发）、`runtime/executor.py:611` 的 `run_decode_loop`（5 个测试文件与性能剖析脚本的对拍入口）、`runtime/executor.py:570` 的 `available_windows`、`backend/hal_numpy.py:455` 的 `query` 与 `:237` 的 `push_xfer` 方法、`execute_plan` 的 ctx=None 全局路径（executor.py:596，生产三处调用全部传 ctx）、`backend/hal_numpy.py:284-313` 的 `dma_in`/`dma_out` 分支（无生产发射方）、`memory/kv_layout.py:267` 的 `decode_mask`、`comm/lowering.py:243` 的 `broadcast`、`graph/strategy.py:135-140` 的 `stage_of_dpu` 与 `layers_of_dpu`、`contracts/unified_ir.py` 的 `spec_of`/`meta_keys_of`/`dimensions_of` 三入口函数。

　　需求：设计阶段把三项分类落成三列清单；删除类连同其测试同步删；保留类加一行注释注明「测试对拍入口，生产不调用」以免下轮再被当成死代码；存疑类每项结论留痕到本轮的实施文档。判定依据统一为：docstring 或 CLAUDE.md 有明确用途记载的保留；被更晚路径取代的删除；用途记载与实际使用不符的进存疑类。

　　本文采用「三列清单入 docs、删除类 grep 零命中、存疑类逐项有结论记录、保留类注释到位、`python -m pytest tests/ -x -q` 全绿」进行验收。

**R6（P1）重复逻辑合并**

　　重复逻辑块是死代码的前身：两份相同代码迟早只改其中一份，分叉后就成了新的语义混用源。实测 21 组，其中三组体量最大且行为完全一致，优先合并。

　　现状三档。行为完全一致的高置信组：`runtime/executor.py:434-442` 的 `_prefill_plan` 与 `:445-453` 的 `_window_plan(compiled, "prefill", i)` 逐行等价的特化版本；`runtime/kernels.py:1165` 与 `:1188` 的 `transpose_kernel`/`transpose_int_kernel` 双胞胎（仅 order 来源不同，编译、回退、写回三段完全相同）；kernels.py 里 13 个 `_compiled_*` 缓存包装函数重复「查缓存→编译→工具链不可用置 None→加载→入缓存」同一骨架（:305、:567、:599、:695、:774、:819、:879、:1026、:1139、:1360、:1470、:1729、:1842）；shape-env 推导三份（`runtime/scheduler.py:78-97` 与 `runtime/exec_plan_gen.py:684-689` 互为复制，`backend/hal_numpy.py:501-517` 为真源）；文件 sha256 三份（`genesim_bridge/placement_export.py:688` 64KB 分块、`gml_bridge/ceva.py:216` 1MB 分块、run_full_pipeline.py 两处内联）；`_element_count` 两份（`gml_bridge/export.py:1381` 非数字抛错、`scripts/verify_gml_artifact.py:73` unknown 返 0——口径有差异，合并前需先统一口径）；GML 文本解析器两套（`gml_bridge/ceva.py:64` token 流解析、`scripts/gml_structure_check.py:35` 括号深度解析）；opcompiler_bridge 的 `_run_passes` 两份加 triton-opt 路径解析两份（`opcompiler_bridge/driver.py:397` 与 `phase_source.py:145`，且行为已分叉——driver 版吃 `OPCOMPILER_TRITON_OPT` 环境变量覆盖、phase_source 版不吃，合并前需决策统一行为）；权重路径层号/专家号解析四份同款（graph/spec_prop.py:260、:320、graph/moe_exact.py:61、:85、:148）。脚本样板组：微型 Llama 模型构造三份、vLLM 构造加环境样板三份、GeneSim trace 命令拼接两份、sim.yaml 配置改写两份。合并时不预造抽象——这里每组都是真实的两个以上实现，符合 CLAUDE.md 引入共享函数的门槛；共享函数放在被引用最多次的模块，不做新包。

　　需求：按「行为完全一致的先合并、口径有分叉的先定口径再合并」排序，逐组合并；`_run_passes` 与 `_element_count` 这类行为分叉组，在设计文档中先写明统一口径再动手；每组合并独立成一个改动单元，合并后跑受影响测试。

　　本文采用「合并项 grep 确认单一实现、口径分叉组的设计决策留痕、批末 `python -m pytest tests/ -q -m slow`（GeneSim 端到端仿真慢用例）一次全绿、GML 与 pimir 产物字节级判据通过」进行验收。

**R7（P1）超长函数拆分**

　　超长函数是前两项债务的放大器：一个函数里塞多个职责，变量重名与重复逻辑都发生在函数体内，拆开之后 R2、R3 的命名统一成果才稳固。实测超过 80 行的多职责函数 46 个。

　　现状头部（行数为起止行）：`gml_bridge/from_fx.py:977-2266` 的 `convert` 1290 行，单函数含 11 个发射分支（边界缓冲、RoPE 表、mask 边界、KV cache、出口、逐算子字段等）；`gml_bridge/export.py:455-871` 的 `write_runtime_files` 417 行（30 余个分支的运行时文件分派）；`genesim_bridge/placement_export.py:1058-1357` 的 `export_placement_to_genesim` 300 行；`opcompiler_bridge/driver.py:545-834` 的 `_make_oplevel_mlir` 290 行（15 个 `if request.op ==` 分支）；`genesim_bridge/ir_cost.py:560-804` 的 `analyze_ir` 245 行（成本分析主循环）；`graph/spec_prop.py:1064-1252` 的 `_propagate_dpu_node` 约 193 行（按算子类型 8 个大分支的切分传播）；`runtime/compile.py:424-775` 的 `compile_llama2` 352 行（校验、双图导出、KV 规格、自动定容、窗口模板、双计划的编译主入口）；`runtime/exec_plan_gen.py:868-1228` 的 `build_execution_plan` 361 行。

　　需求：按发射分支或阶段切出私有函数，不改变执行顺序、不改变数值、不改对外函数签名；`convert` 的 11 个发射分支是最优先项；拆分后每个函数回归 CLAUDE.md 的可读性条款（单一职责、关键区域分段注释）；拆分粒度在设计文档定，不追求一次性拆完 46 个——先拆影响可读性判断最重的头部。

　　本文采用「拆分项行数对照表、`python -m pytest tests/ -x -q` 全绿、批末 slow 用例一次全绿、产物字节级判据通过」进行验收。

### 2.2 核心流程

　　实施分两个批次，批次内改动单元各自独立、可单独回退。批次一是全部 P0 功能点，顺序为 R1 契约单轨化先行——因为 R2、R3 的重命名会触到档位字面量，契约先单轨化能避免两轮改动落在同一批行上；R1 完成并跑受影响回归后，R2 与 R3 并行推进（两者文件集不相交），随后 R4 与 R5 做删除与分类（删除动作必须在重命名之后，因为重命名会改变调用方计数的 grep 结果，先删后改会让 R4 的复核计数失真）。每个改动单元完成后立即跑受影响测试（按 tests/README.md 的文件索引选），批次末跑一次全量常规回归。批次二是全部 P1 功能点，R6 与 R7 按清单逐项独立：改一项、跑受影响测试、记一行净增删行数，批末跑一次 slow 用例与全量回归。

　　有一个实施前置条件必须在批次一之前完成：当前工作区有 18 个文件的在途未提交改动（多 batch 与 MoE 精确派发的修复，加 350 行删 161 行）。重命名与死代码删除会和在途改动搅在同一批文件里，不先落地就无法对账。用户没有明确说「提交」本仓不准 commit（CLAUDE.md 既有规则），因此实施启动前需要用户先对在途改动下令提交或另行确认基线，这一点列入待确认事项。

### 2.3 边界定义

　　本轮包含：九个生产代码包与 scripts 目录的变量语义统一（R1-R3）、确认死代码删除（R4）、仅测试引用函数分类（R5）、重复逻辑合并（R6）、超长函数拆分（R7），以及 tests 目录因上述改动产生的联动修改（字面量替换、改名引用同步、被删函数的测试同步删除）。

　　本轮不包含：tests 目录自身的清理与重构；genesim 仓与 FlagTree 仓的任何改动；文档化刻意保留项的删除——具体为 `PART_ID_META_KEY`（contracts/unified_ir.py:92，契约注释显式声明保留以免误删）、`PLACEMENT_FEEDBACK_ATTRS` 与 `LAYOUT_FEEDBACK_ATTRS`（contracts/ir_payloads.py:223、:153，跨仓改名守卫）、`backend/hal_vendor.py` 的占位实现（CLAUDE.md 明示的换后端不换数值双实现抽象）、`contracts/graph_meta.py` 兼容转出口层、`scripts/export_gml.py:393` 的 `--orchestrate` 报错参数（文档声明的有意残留，防止旧命令静默走错路径）；「成本扩展文件」与「placement 文件」共用一词的标识符级改名（牵连 genesim 仓跨仓契约，列为待确认）；不改任何数值语义与执行顺序；厂商格式产物（GML 文本、pimir 属性文本、placement 与成本扩展文件、CEVA 输入）保持逐字节不变。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　R1 触及全仓：contracts 两份契约文件、graph/comm 的 71 处生产字面量、runtime 粘合点、tests 的 66 处字面量；其中 `contracts/graph_meta.py` 是兼容转出口层（12 个既有 import 点未迁移），改动前需 grep 确认该层是否转口档位相关名字，若有则转出口同步改而 import 点不动。R2 集中在 runtime 与 backend 的 12 个文件，tests 目录约 20 个文件有符号引用需联动。R3 集中在三个 bridge 包与 scripts 的 8 个脚本，tests 约 30 个文件联动。R4、R5 的删除面约 25 个生产符号加它们的测试引用。R6、R7 触及 kernels.py、from_fx.py、export.py、run_full_pipeline.py 等体量最大的文件，是全部功能点里单文件改动行数最大的部分。预估净删行数超过 1500 行（死代码加重复合并），精确数字以实施期逐项报告为准。

2. **潜在技术风险与应对建议**

　　最大的流程风险是在途未提交改动与本轮改动混流，应对是实施前置条件（2.2 节）。最大的技术风险是重命名选词撞上保留词——`slot` 收窄后若新词与 `window`、`physical_slot` 既有语义重叠，会制造新的混用家族，应对是对照表先行并在设计阶段评审词根。其次是 R1 的大面积字面量替换（137 处），机械但量大，应对是逐目录 grep 复查加全量回归，且该改动只改字面量不改逻辑，出错形态单一（validate 抛错），回归能兜住。再次是回归时长：常规全集约 22 分钟、slow 用例更长，应对是改动单元只跑受影响测试、批次末才全量。最后是 P1 行为分叉组（`_run_passes`、`_element_count`、`write_io_info` 双口径）——合并它们之前必须先定统一口径，否则会把两个有意的行为差异合并成一个错误行为，应对是这类组在设计文档单列决策记录，口径未定不合并。

## 四、非功能需求

　　可复现：所有验收都基于仓库现成命令（第五节），结果落 `test-results/pytest-latest.md`。可审计：R2、R3 每个家族一份改名对照表，R4、R5 一份删除与分类清单，每改动单元报净增删行数，全部汇入本轮的 docs 文档（按 CLAUDE.md 的 `docs/<module>-日期.md` 约定）。兼容性：不改对外产物字节、不动跨仓契约字段（`SIDECAR_VERSION` 等版本常量、v4 并发契约字段、GML 字段名）；对拍判据（多请求 token 级逐字一致、logits 容差 max<0.2 / mean<0.02）在批次末复核一次。可维护性：本轮同时沉淀「命名对照表」为后续开发的一概念一名参照，避免债再度累积。

## 五、验收标准

1. **回归判据**

　　回归命令沿用仓库验证命令清单原文（flagos-pim-compiler/CLAUDE.md 与 tests/README.md）：`python -m pytest tests/ -x -q`（默认全集，pytest.ini 排除 slow 标记，约 22 分钟，102 个测试文件 1597 条用例）；慢用例 `python -m pytest tests/ -q -m slow` 仅在 P1 批次末与 R1 完成后各跑一次。当前基线为本轮启动前的一次全量绿灯记录（实施前置条件落地后即取），之后每个批次末复跑对比，通过条件是失败数为零且用例数不低于基线（R4、R5 同步删除的测试用例数按清单扣除并留痕）。

2. **快速端到端验收**

　　每个批次末除 pytest 外加跑一次结构级端到端：`python scripts/run_full_pipeline.py --num-stages 4 --skip-simulation`（跨三仓接线验证，不跑仿真）确认编译主链在重构后仍然贯通；grep 结构检查三条——大写档位字面量零命中、已删符号零命中、同名异型函数零命中，三条命令与结果记入实施文档。

3. **逐项验收条件**

　　R1：生产与 tests 大写档位字面量 grep 零命中，`PLACEMENT_KINDS` 单一真源，粘合 `.lower()` 删除。R2：四组实证（八名循环、纯别名、同表达式双名、slot 六义与撞名）逐一在对照表中有归属，逐家族 grep 复查清零。R3：`kind` 三义、`_shape_of`/`_export_seq_len` 撞名、`config` 双义、量化参数双轨四组清零。R4：9 个函数、1 个死参数、3 处不可达与空分支逐项删除且 grep 零命中。R5：三列清单落定，删除类零命中，保留类注释到位，存疑类逐项留痕。R6：优先组（`_prefill_plan`、transpose 双胞胎、13 个缓存包装骨架、shape-env 三份）grep 确认单一实现。R7：`convert` 完成拆分且行数对照表记录。

4. **性能判据**

　　本轮是纯重构，不设性能提升指标，设不劣化约束：R7 的拆分不得改变计算顺序与内存分配模式；R6 的合并不得引入新的每步开销（共享函数必须是纯提取，不加分支）。判据是运行时路径的测试耗时与批内对比无明显退化（同一测试文件改动前后耗时对比记录在实施文档），以及 slow 用例的仿真汇总数值与基线一致。

5. **不回归判据**

　　必须保持的既有行为：多请求 token 级逐字一致（tests/test_parallel_requests.py、tests/test_multi_request_decode.py）；logits 容差判据（tests/test_executor_llama2_7b.py，max<0.2 / mean<0.02）；GML 与 pimir 产物逐字节不变（tests/test_gml_export.py、tests/test_pimir_layout.py）；CEVA 链路产物不变（tests/test_ceva_export.py）；DPU 独立地址空间隔离（tests/test_slot_isolation.py）。无效验收情形：任何一项以「测试文件被跳过」代替通过——依赖缺失的 SKIP 需在实施文档说明原因，不得计入绿灯。

## 六、调研补充信息

　　本轮未做外部网络调研，全部结论来自仓内与相邻仓的代码实测。跨仓核查一项：为定 R1 的大小写统一方向，对 FlagTree 源码（/data/fjg/pengcheng/flagOS/flagOS-installers/FlagTree）做了三层 grep——枚举名 `PlacementKind`/`PartialReduce` 在 FlagTree 全部 Python 源码零命中；本仓 `contracts/mlir_layout.py:148` 发射的 `#pim.placement` 属性文本取值直接来自小写的 `shard.kind`；FlagTree pim pass 的校验报错文本（contracts/mlir_layout.py:160 注释引用的 "set reduce to sum or mean"）证实 pass 侧接受小写取值。该结论的适用前提是 pim pass 的取值集合以报错文本与现有通过用例为准；若厂商后续版本改用枚举对象，需重新核对。

## 七、本轮实测对既有结论的修正

1. `contracts/op_contract.py:108-112` 注释声称「三档与统一 IR 的 Placement.kind 以及 FlagTree 的 PlacementKind / PartialReduce 枚举逐字对应——三处是一条契约」。实测：其一，大小写并不对应（pim_tensor_spec 大写、op_contract 小写，靠 exec_plan_gen.py:460 的 `.lower()` 粘合）；其二，FlagTree 源码中不存在名为 `PlacementKind` 或 `PartialReduce` 的枚举（grep 全部 Python 源码零命中），实际的跨仓契约是 pim pass 对 `#pim.placement` 属性小写取值的文本校验。依据见第六节核查记录。R1 实施时须同步修正该注释。  
2. `runtime/materialize.py:3` 注释声称「静态路径仍在编译期物化全部窗口（bind_plan）」。实测：`bind_plan`（runtime/binding.py:39）生产代码零调用，静态多窗口物化已由模板物化路径替代，该函数目前仅作为运行期物化逐字节等价的测试锚点存活。依据是 grep 全仓调用方计数加 `runtime/materialize.py` 通读。R5 实施时按存疑类定夺并修正注释。  

## 八、待确认事项

1. 在途未提交改动的基线落地：18 个文件加 350 行删 161 行的多 batch 修复尚未提交，本轮实施须以干净基线开始。按 CLAUDE.md 规则提交需用户明确下令，请指示提交或另行确认基线处理方式。  
2. 「成本扩展文件」与「placement 文件」共用一词的标识符级改名（`sidecar_path`、`SIDECAR_VERSION`、`audit_sidecar_coverage` 等）牵连 genesim 仓的 v4 契约称呼，属跨仓变更，本轮默认不改（仅消除同函数并存与注释混排），是否立项单改请定夺。  
3. `format_*` 五个打印函数生产入口均未接线（仅测试调用），CLAUDE.md 要求关键中间产物能打印——是否在 R5 中顺带给编译入口加可选打印开关，还是维持仅测试可用并加注释，请定夺（默认后者）。  
4. R5 存疑类约 15 项的逐项结论（接线、删除、加注释标记）在设计文档中列出后需过目确认，尤其是 `bind_plan`（测试锚点）与 `address_waits`（未接线的校验）这类「注释声称的用途与实际不符」项。  
5. R7 拆分粒度（46 个超长函数中本轮拆哪些、拆到什么粒度）在设计文档定，头部 8 个为默认范围。  

## 九、附原始需求描述

> 阅读项目代码，梳理代码逻辑。我发现项目中有些地方变量使用混乱，一些具有类似语义的变量交替出现，造成代码逻辑的繁冗与混乱，同时部分代码存在冗长的情况，可以考虑死代码消除。你结合项目的背景，使用~/.claude/skills/requirement-doc先编写需求文档，需要包含背景、目标、验证三个模块。

## 十、附：术语表

| 术语 | 白话解释 | 首次出现章节 |
| --- | --- | --- |
| PIM | 存算一体（Processing-in-Memory），计算单元自带存储的芯片架构 | 速览 |
| DPU | 本项目指设备端的计算单元，每台有独立内存地址空间 | 一 |
| MRAM/WRAM | DPU 上的两级存储（主存/暂存），偏移规划的对象 | 速览（R4 wram_ptr 处展开） |
| 对拍 | 把编译器输出与单卡 PyTorch 输出逐条比对找差异的验证手段 | 速览 |
| token 级一致 | 两个模型对同一输入逐个生成的字完全相同，最严的数值判据 | 一 |
| contracts/ | 全仓字段约定的唯一真源目录（PIMTensorSpec、ExecutionPlan 等） | 一 |
| placement | 张量在多台 DPU 之间的放置方式（切分/复制/归约三档） | R1 |
| ExecutionPlan | 编译期产出的静态执行计划，运行时照它执行 | 速览 |
| spec_prop | 切分传播（graph/spec_prop.py），把放置决策沿计算图传开 | R1 |
| pimir | 厂商 PIM 方言的 MLIR 中间表示，`#pim.placement` 是其放置属性 | R1 |
| GML | 厂商图描述格式，gml_bridge 负责生成 | 速览 |
| CEVA | 厂商仿真链路，吃 GML 与权重二进制文件 | R3 |
| FX（torch.fx） | PyTorch 导出的函数级中间图，from_fx.py 把它翻译成 GML | R3 |
| MoE | 混合专家模型，按 token 派发到不同专家网络 | 速览 |
| KV cache | 注意力计算缓存的历史 token 中间结果，占设备内存大头 | R2 |
| pwla | 分段线性近似（piecewise-linear approx）的量化查表方案 | R5 |
| HazardTracker | hal_numpy 里记录访存冲突（冒险）的组件 | R5 |
| window（窗口） | 并发执行时每份请求独占的激活与块表内存窗口 | R2 |
| sidecar | 代码中的既有命名，实际混指 placement 文件与成本扩展文件两种附件（本轮待定夺） | R3 |
| GML 文本字节级不变 | 重构前后生成的厂商格式文件逐字节相同，重构不改产物的判据 | 四 |

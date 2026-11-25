# 代码评审报告：删除三个回退开关，动态图与 exact_dispatch 成为唯一路径（switch-removal）

> 文档编号：review-switch-removal-20261125-round01  
> 创建日期：2026-11-25  
> 关联需求文档：docs/request-switch-removal-20261124.md  
> 关联设计文档：docs/design-switch-removal-20261124.md  
> 关联实施文档：docs/implement-switch-removal-20261124.md  
> 评审范围：flagos-pim-compiler d7819298..9ec1478 + 工作区未提交改动；genesim 40e80c15..0cc7c08 + 工作区未提交改动  

## 一、评审概述

　　本次评审逐文件读取两仓提交区间的完整 diff（flagos-pim-compiler 58 文件 +730/−1799、genesim 12 文件 +122/−349，净 −1069/−227 与自述一致），对照 request/design/implement 三份基准文档、两仓 CLAUDE.md 纪律与提交说明逐项核验。未发现严重/高级问题：三组开关在代码级删除彻底（契约五字段与 prefill_bucket 全链路 grep 清零）、执行语义由 resolve_moe_execution 单点解析并同源下发、CEVA 边界改为「非空即拒」且三条新用例钉住、execute_plan 统一 EventScheduler 后两条 ctx 路径与删除前 dynamic 臂逐行等价、两个顺带 bug 修复经回退实验证实为根因级且被常规回归内的引擎级用例钉住。共列出 4 个问题（1 中 3 低），全部属于删除后的语义层清扫残留、测试钉住方式与工作区收敛，不影响功能正确性。前几轮（true-dyn-graph round01）五个历史问题的根因修复经抽查均未被本次改动破坏：多 wave KV 准入的跨 wave 累计预留仍在（runtime/executor.py:349-358 与配套 multiwave 红测）、tiled×exact 组合拒绝保留并随语义唯一化收紧、CEVA 缺省防线从「主链透传」迁移为「export_gml 自解析」后仍被 test_cli_ceva_moe_fails_before_calibration 钉住——但其转发机制的赋值外壳残留为本轮问题 1。总体结论：两仓提交可保持原样，问题 1-4 建议下一轮修复收敛后一并提交。

## 二、修改建议

### 问题1（中）: CEVA 分支死赋值残留，导致死代码未删
**问题说明**：标准是 CLAUDE.md「删优于加、发现被替代的旧路径直接删掉」与 request 功能清单第 3 条「精简死代码（孤儿导入、死字段、失效 CLI 与测试）」。实际是 scripts/run_full_pipeline.py:2855 `moe_execution = _resolve_moe_execution(model_dir)` 在 main 的 CEVA 分支赋值后无任何读取：run_ceva 签名已收口为两参（moe_execution 不再透传）、该分支在 2875 行前返回，后续对 moe_execution 的使用（2879 行起）全部属于非 CEVA 主路径；其上 2853-2854 行注释仍宣称「缺省语义（现为 exact）也要过 CEVA 边界防线」，而该防线实际已迁至 export_gml 内部自解析。配套测试 tests/test_ceva_export.py:1482-1483 仍 monkeypatch `_resolve_moe_execution`，按其结果仍参与流程的方式书写，实际该返回值已被丢弃。  
**根本原因**：本处是 true-dyn-graph round01 问题 3 修复（主链解析后无条件透传 moe_execution 到导出边界）的机制外壳。本次改为「export_gml 自己 resolve」时按「删参数与转发调用」清理，未按「删机制」清理，解析赋值、宣称防线的注释与配套测试 patch 三件外壳全部遗留。同一根因不再影响其它路径（run_ceva 全仓调用点唯一），但「删调用点不删机制」的清理方式是共性问题来源。  
**涉及文件**：scripts/run_full_pipeline.py:2853-2855（死赋值与失效注释）；tests/test_ceva_export.py:1482-1483（失效 monkeypatch 与「另有用例锁定」注释）。  
**修改思路**：删除 run_full_pipeline.py:2853-2855 的注释与赋值整段；同步删除 test_ceva_export.py:1482-1483 的 monkeypatch，把「语义解析走真模型目录的路径另有用例锁定」的指向改为实际钉住新边界的 tests/test_ceva_windows.py::test_cli_ceva_moe_fails_before_calibration。修复方式是删掉整段机制残留，不是保留赋值再解释它为何无害。  

### 问题2（低）: 活代码残留已删机制描述，导致口径误导
**问题说明**：标准是 request 验收判据「两仓活代码（代码/测试/脚本/策略 JSON/模板注释）对四个被删符号零残留」与 CLAUDE.md「注释描述当前功能」的规范。实际是代码引用虽清零，语义层残留多处：backend/vllm_worker.py:123-129 注释与用户可见报错文案仍写「不能超过最长 prefill 桶 / 超过最长 prefill 桶」，而桶机制已删、同一防线在 runtime/executor.py:268-270 的文案已是「超过 prefill 编译包络」；genesim/src/ir/model_ir.py:415-417 是删句留下的残段（「exact_dispatch 表示命中的专家按精确行数执行（命中并集 × T 包络），exact_dispatch 表示按运行期精确行数 Σk_e 执行」——把已删 dynamic_dispatch 的口径错安在 exact 头上且 exact 出现两次），2412-2413 仍枚举「全专家、命中并集还是精确行数」三模式；scripts/profile_execution.py:756-757 与 tests/test_multi_request_decode.py:243 注释仍按桶机制描述；scripts/check_implement_evidence.py:36 文档示例引用已删除的 scripts/bench_moe_dispatch.py；tests/test_runtime_scheduler.py:42 fake HAL 的 `self.moe_dispatch = True` 属性已无任何读取方；另 tests/test_moe_exact_dispatch.py:3、genesim/src/ir/model_ir.py:28、genesim/tests/sim/test_moe_execution_cost.py:5 三处墓碑注释在活代码点名 PIM_MOE_DISPATCH，按「零残留」的严格口径仍属残留。  
**根本原因**：删除彻底性的收敛手段是按符号名 grep（PIM_DYN_SHAPE 等九个符号），只覆盖代码引用；注释、报错文案、文档示例、测试假件与残句这类「语义层引用」不在 grep 命中范围内。同一根因影响两仓所有以被删机制（桶、dense/dynamic 模式、A/B 覆盖通道）措辞的活代码文本。  
**涉及文件**：backend/vllm_worker.py:123-129；genesim/src/ir/model_ir.py:415-417、2412-2413；scripts/profile_execution.py:756-757；scripts/check_implement_evidence.py:36；tests/test_multi_request_decode.py:243；tests/test_runtime_scheduler.py:42；tests/test_moe_exact_dispatch.py:3；genesim/src/ir/model_ir.py:28；genesim/tests/sim/test_moe_execution_cost.py:5。  
**修改思路**：按现行机制逐处改写（「桶」→「prefill 编译包络 T_max」，报错文案与 executor.py:268 对齐；model_ir 残段重写为 exact 单口径「按运行期精确行数 Σk_e 执行，权重常数项按命中并集」；删除 fake 属性与失效示例引用）。墓碑注释统一处理：要么去掉开关名只留日期与事实，要么全仓一致接受为历史标记，二选一后两仓同口径执行，避免半数文件留名半数不留。  

### 问题3（低）: bug 修复缺机制级断言，导致钉住易失
**问题说明**：标准是 request 验收判据「顺带发现的动态图真 bug……根因级修复并沉淀常驻测试」与 implement 台账「两 bug 根因修复，test_moe_dispatch / test_opt_passes 覆盖」。实际是修复本身正确且确有常驻用例钉住（见验证边界：回退任一修复都复现文档记载的崩溃，钉住用例为常规回归内的 test_prefix_cache.py::test_vllm_engine_reuses_cached_prefix 与 slow 标记的 test_chunked_prefill.py::test_long_prompt_chunked_matches_whole），但实施台账的归因不准确——test_moe_dispatch.py 本次无任何表达式/分块断言，test_opt_passes.py 仅改 1 行断言字符串（propagate_specs(prefill_gm) 的源码索引适配），两文件都不钉住这两个修复；且现有钉住完全依赖引擎用例的包络参数恰好越过 wram 预算（hidden 64、包络 48 时 linear 工作集 69,632B > 65,536B 才触发分块），test_opt_passes 没有图层级断言（符号 M 不进分块候选、分块子块携带形状表达式），一旦默认 wram 或用例参数调整，钉住会无声消失。  
**根本原因**：修复以「引擎用例转绿」验收，反例没有沉淀为机制级断言；台账归因沿用了旧测试文件名而未核对实际断言内容。  
**涉及文件**：tests/test_opt_passes.py（缺机制级用例）；docs/implement-switch-removal-20261124.md:23（归因表述）。  
**修改思路**：在 test_opt_passes.py 增一条图层级用例：构造携带 T 表达式且超预算的 linear，跑 tile_graph 后断言「激活上不存在切行维（dim < ndim-1）的 slice 节点」与「分块新建的 linear/add/cat 节点均携带 SHAPE_EXPR_META_KEY」（即本轮验证脚本 /tmp 落下的两个断言，可参照其构造方式）。该断言不依赖引擎参数，参数变化也不会失效；同时修正台账归因为「引擎级 prefix_cache/chunked 用例钉住，新增机制级断言」。  

### 问题4（低）: 工作区改动超出待裁决口径，导致提交面不净
**问题说明**：标准是本轮评审约定「工作区未提交改动应为空；若有，一并评审」与 request 验收判据「提交落在两仓 HEAD（9ec1478 / 0cc7c08），修复保持未提交等裁决」。实际是 flagos-pim-compiler 工作区有两类超出该口径的内容：其一，CLAUDE.md 有与本需求无关的未提交修改（paths.local.json → paths.json 的环境口径改写、tests/ 职责行改写），且与已提交的 README.md:230-276（仍写「站点路径写到 paths.local.json」）相互矛盾——改了 CLAUDE.md 单点未同步 README；其二，9 份未跟踪 docs（本任务与 true-dyn-graph 两条任务链的 request/design/implement/review 过程文档及 decisions.tsv）未入库，而仓惯例是过程文档入库（已跟踪同类文件 57 份），本次仅主记录 docs/switch-removal-20261124.md 进了 9ec1478。genesim 工作区为空，符合口径。  
**根本原因**：工作区副本的环境口径迁移只改了 CLAUDE.md 单点；过程文档提交被留待用户裁决，但「待提交清单」未在 implement 台账登记，提交面与台账之间没有对照物。  
**涉及文件**：CLAUDE.md（未提交修改）；README.md:230-276（口径未同步）；docs/ 下 9 份未跟踪过程文档；docs/implement-switch-removal-20261124.md（缺待提交清单）。  
**修改思路**：CLAUDE.md 口径改动与 README.md 二选一收敛（同步改 README，或还原 CLAUDE.md 等裁决后统一处理）；评审轮结束后把 9 份过程文档按仓惯例与用户裁决一并入库，并在 implement 台账登记「工作区待提交清单」一节，使「保持未提交」的内容可对照。  

## 三、核心目标完成情况

| 需求目标 | 状态 | 证据 | 缺口或外部阻塞 |
| --- | --- | --- | --- |
| 删除 PIM_DYN_SHAPE/PIM_RUNTIME_MODE，只留动态图路径 | 已完成 | compile_llama2 单张符号 T 图（runtime/compile.py:424-445）、CompiledModel 删五字段、execute_plan 删 mode 参数统一 EventScheduler（runtime/executor.py:386-412）、shape_bind 两开关函数删除；契约字段与 prefill_bucket 全仓 grep 清零（本次实际验证）；test_dynamic_shape_compile 40 用例对拍 HF 全绿 | 无 |
| 删除 PIM_MOE_DISPATCH，只留 exact_dispatch（两仓同步） | 已完成 | resolve_moe_execution 只认 exact_dispatch（runtime/exec_plan_gen.py:55-81）、dense 发射器 _emit_moe_dispatch 删除、NumpyBackendConfig.moe_dispatch 与 _apply_moe_execution 删除、gate 机制保留（hal_numpy.py:241-253）；genesim MOE_EXECUTION_EXACT 收紧校验、_moe_expert_fraction 删除、--moe-execution CLI 三处删除 | 无 |
| 其余开关保留、死代码精简 | 部分完成 | PIM_PREFILL_SEQ_LEN/PIM_ACT_POOL_SLOTS/PIM_PARALLEL_SLOTS/PIM_KV_* 等保留核对；bench_moe_dispatch.py 与 test_prefill_buckets.py 删除 | run_full_pipeline CEVA 分支死赋值与语义层残留未清（问题 1、2） |
| 全量常规回归 0 failed、genesim 受影响目标全绿 | 已完成 | 复用已有验证（2386 passed/12 skipped/4 deselected，基线 9ec1478/0cc7c08，文档登记两次全量跑通）；本轮抽验 test_dynamic_shape_compile+test_runtime_materialize（40 passed）、test_moe_dispatch+test_moe_ep（24 passed）、test_placement_export+test_ceva_windows（80 passed）、test_moe_exact_dispatch+test_chunked_prefill（24 passed/2 deselected slow）、test_prefix_cache（4 passed）、test_auto_capacity（5 passed）；genesim moe_execution_cost（19 OK）、model_ir（80 OK）全部可复现 | 全量数字未整轮复跑（按最小验证纪律） |
| 被删符号零残留 | 部分完成 | 两仓活代码（py/json/sh/yaml）对九个被删符号 grep 零命中；「QWEN」类误匹配不存在（QWEN3_*_MODEL_DIR 为无关模型路径变量） | 注释/报错文案/示例的语义层残留（问题 2） |
| 一致性：单点解析、同源下发、CEVA 非空即拒、计费对齐 | 已完成 | resolve_moe_execution 唯一解析点，值经 CompiledModel→sidecar/IR 下发且三向一致性核对保留（placement_export.py:958-970、run_full_pipeline.py:205/1751/2211）；require_supported_moe_execution 非空即拒（ceva.py:1027-1034）配三条边界新用例；genesim 计费只剩 exact 口径（k_e 行占比 + 权重常数项按命中并集），moe_execution_cost 19 用例通过 | 无 |
| 两个顺带 bug 根因级修复并沉淀常驻测试 | 已完成 | 回退实验证实根因级：置 _m_extent_is_symbolic 为 False 复现 tensor<-12x1x64xf16>、去掉表达式继承复现 (1,48,32)×(1,20,32) 相撞；修复下分块触发（22 slice 节点）且 plen 3/8/12 与 HF 逐 token 一致；钉住用例 test_vllm_engine_reuses_cached_prefix 在常规回归内（本次实际验证 4 passed） | 无机制级断言、台账归因不准（问题 3） |
| genesim/models 共享产物刷新 + E 阶段仿真 | 已完成 | 保鲜闸 test_checked_in_qwen3_standalone_products_match_the_compiler_default 本轮实跑通过；E 阶段 [SUCCESS] 复用文档登记 | 无 |
| 文档同步（活文档更新、失效删除、注记统一） | 已完成 | 11 份状态注记逐份核对在位（qwen3-moe-final 的注记在文首属性行后第 9 行）；vllm-0.31-gap 与 gml-expand-phases 断链全仓 grep 清零；spec-index 阶段范围重写、TODO 状态块、IR.md 取值口径、vllm-prefill-buckets 删除核对；净行数 −1069/−227 与 diff 一致 | 无 |
| 提交落两仓 HEAD、修复保持未提交 | 部分完成 | 9ec1478/0cc7c08 与提交说明及 diff 内容一致（逐文件核对） | 工作区另有无关 CLAUDE.md 修改与 9 份未跟踪过程文档（问题 4） |

## 四、验证边界

| 验证项或命令 | 证据状态 | 结果 | 来源、代码基线与环境 |
| --- | --- | --- | --- |
| 两仓被删符号残留 grep（九符号 + 契约五字段 + prefill_bucket，py/json/sh/yaml） | 本次实际验证 | 代码级零命中；仅 3 处墓碑注释点名 PIM_MOE_DISPATCH；QWEN 类误匹配不存在 | 基线 9ec1478/0cc7c08 + 工作区；grep -rn 含排除 test-results/.opcompiler_cache 等 |
| 一次性验证脚本 /tmp/rev_switch_tiling_check.py（wram=512 逼出分块 + 符号 T + 短 prompt 对拍 HF） | 本次实际验证 | slice 8/cat 4 分块触发；符号 M 无静态切；15 个 linear 全带表达式；plen 3/8/12 token 与 HF 贪心一致 | 基线 9ec1478；pytorch env（torch 2.9.1+cpu），CPU |
| 回退实验 /tmp/rev_pin_check.py（monkeypatch 模拟撤销两修复，包络 48、T=20） | 本次实际验证 | 撤销修复 1 复现 tensor<-12x1x64xf16>（与文档记载一致）；撤销修复 2 复现 (1,48,32)×(1,20,32) 逐元素相撞；包络 48 分块触发（22 slice 节点） | 同上；脚本经 sys.path 指向本仓，未修改仓内文件 |
| pytest 子集六批（见「核心目标完成情况」回归行） | 本次实际验证 | 177 passed / 2 deselected（slow）全绿 | 基线 9ec1478 + 工作区（仅 CLAUDE.md/docs 非代码改动）；pytorch env，CPU |
| 保鲜闸 test_checked_in_qwen3_standalone_products_match_the_compiler_default | 本次实际验证 | 1 passed | 同上 |
| genesim ./run.sh --test moe_execution_cost、model_ir | 本次实际验证 | 19 OK、80 OK | 基线 0cc7c08，工作区为空；genesim .venv |
| 全量常规回归（pytest tests/ -q -m "not slow"） | 复用已有验证 | 文档登记 2386 passed/12 skipped/4 deselected（2026-11-24 两次跑通） | docs/switch-removal-20261124.md；基线 9ec1478/0cc7c08，其后两仓代码零改动（工作区仅 CLAUDE.md 与未跟踪 docs）；本轮子集抽验全部可复现，支持采信 |
| E 阶段独立仿真（conf/sim_qwen3_moe_pimir.yaml，10 合成请求） | 复用已有验证 | 文档登记 [SUCCESS] Simulation finished | 同上；产物对应 genesim/models 六件，保鲜闸本轮转绿支持适用性 |
| 主链刷新产物（qwen3_moe_tp4_pp2_exact_dispatch_…20261124 run 目录） | 复用已有验证 | 文档登记刷新完成 | 同上；未重跑主链（最小验证纪律） |
| test_natural_prompt_llama2_7b（手搓蓝图、无窗口模板回退） | 仅核对实现但未执行 | 代码路径核对：_prefill_plan/_window_plan 模板缺失时退回 compiled.prefill.plan / getattr(compiled, phase).plan（executor.py:270-292）；CompiledModel 保留 prefill_seq_len 字段；execute_plan 签名兼容 | 7B 用例按纪律不重跑；该用例无 slow 标记、依赖 paths.json 的 llama2_7b_model_dir，包含在复用的全量回归结论内 |
| CEVA 全流程实跑（run_ceva_pipeline.sh） | 仅核对实现但未执行 | 边界行为由 test_ceva_windows 三条新用例实跑钉住（含在 80 passed 批次）；export_gml 边界先 resolve 再拒、export_ceva_bundle 第一句拒绝核对 | CEVA 资源与共享环境约束，不实跑 |

　　未覆盖范围及其限制：全量回归与 E 阶段仿真为复用证据，本轮以关键子集抽验支持采信，未整轮复跑；7B 手搓蓝图用例、CEVA 全流程、FlagTree 编译链仅核对实现未执行。上述缺口不影响本轮结论——所列 4 个问题均有独立的本次实际验证证据（grep、diff 逐行核对、回退实验、一次性验证脚本与六批 pytest）支撑，其中回退实验与验证脚本为评审期新建的一次性产物，未落在仓内。

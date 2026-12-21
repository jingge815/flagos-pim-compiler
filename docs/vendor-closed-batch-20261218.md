# 单颗 SMPU 厂商链真多 batch 实现说明（2026-12-18，2026-12-19 修订）

## 目标与范围

　　本文对应需求 R7 与设计文档 4.8、4.9 节，记录单颗 SMPU 厂商链上组大小 `G=2、4、8、16` 的合批解码档从导出、厂商编译分析、派生代价表到八条泳道出数的完整过程与实测结果。12-18 版把组大小放在 GML 帧轴但把 G 行折进注意力头平面，得到 `nh*G` 个逐头节点；厂商分析器同时看到帧数与重复头节点，注意力周期随 G 近似平方增长，且整图包装器在 DQ 相位缓冲尺寸校验处失败。12-19 参照 L2A 文档与厂商 GML 口径改为标准帧轴 batch：帧轴首维是 G，映射维与头节点数保持 nh，缓存形状 `[G, nh, S, hd]`。四档均重新导出、通过厂商整图 GC 编译与 L2A 分析，重新生成解码原始表与派生表，八条泳道已在标准帧轴方案下按基准系数与敏感性系数重跑并产出最终读数；表内数字均为补齐预填充沿用系数后的最终重跑结果。旧平面布局的 bundle、原始表与派生表归档在 `/data2/jgfeng_data2/comm-mb-gpu-20261218/vendor_vcb/` 下的 `bundles_planes_v1` 与 `tables_planes_v1`，旧泳道汇总已被本轮重跑结果替换，仅旧仿真子目录留档，不再使用。

## 帧轴方案与代码数据流

　　L2A 的 GML 四维张量规范维度是 `[frames, maps, height, width]`，`networkx2L1Dumps.py` 取 `maps/height/width = dims[1]/dims[2]/dims[3]`，分析器按 `sequence_num_of_frames = dims[0]` 展开任务并在 `util.parse_analyzer_json()` 中按实际根帧数补乘。12-18 版把组内请求折进 `maps` 维，每个请求复制一套 nh 头节点，分析器按帧轴再乘一次，造成注意力档平方放大。本次把 G 放在帧轴 `dims[0]`，`dims[1]` 仍是头维且逐头节点只有 nh 个；激活与边界写 `Gx1x1xD`，注意力缓存 `GxnhxSxhd`，掩码 `Gx1x1xS`，cos/sin `Gx1x1xhd`，位置仍 `3x1xnhx1`；动态量化 `original_shape` 为 `[G, 1, 1, D]`、`output_shape_by_group` 为 `[G, 1, 1, groups, group]`；IO_info 的三维激活还原成 `[G, 1, D]`。逐头 MatMul 记录 `group_attention_data_num=nh`，与参考单行图一致。

```text
CompileSlots(batch_rows=G, tokens=1)
   │ 行数与帧数分离：帧轴首维 G，每帧 1 个查询行，头数 nh
   ▼
gml_bridge/ceva.py、from_fx.py、export.py：标准 batch 包装、帧轴维度、DQ 形状、IO 形状
   │ 32 个逐头节点（G=2/4/8/16 均为 32），缓存 Gx32x1024x128
   ▼
scripts/export_gml.py --ceva-decode-rows G → /data/fjg/ceva/bundles/vcb<G>
   ▼
厂商 compile_gml.py（GC + test_app）与 main_l2a（750 MHz，--layer_by_layer False）
   ▼
scripts/export_phase_costs.py → llama2_7b_vendor_phase_decode_b<G>.json
   ▼
scripts/derive_closed_batch_vendor_table.py → llama2_7b_vendor_phase_in256_pp1_b<G>.json
   ▼
phase_mapping / vendor_phase_costs → 八条 vclosedbatch 泳道
```

　　本轮的代码要点如下。`_LayerBody.project()` 与 `finish()` 按输入批维 B 推导 reshape，Q/K 为 `[B,T,nh,hd]`、V 为 `[B,nh,T,hd]`；批维泛化的 `DecodeLayer.forward()` 接受 `hidden [G,1,H]`、`key/value [G,nh,S,hd]`、`cos/sin [G,1,1,hd]`、`mask [G,1,1,S]`，`index_copy` 沿序列维写入当前槽，注意力走标准 batch 维。单请求与合批复用同一 `DecodeLayer`，不再保留重复的合批子类。`batched_decode_spec()` 的 I/O 契约为 hidden `[G,1,H]`、缓存 `[G,nh,S,hd]`、位置 `[3,1,nh,1]`、掩码 `[G,1,1,S]`，`slots.tokens=1`、`slots.batch_rows=G`。`_slot_dims()`、`_split_out_dims()` 与 `_dq_rewrite_shapes()` 按 `batch_rows` 作首维、`tokens` 作第三维；掩码命名统一为 `mha_masking_headN`，`apply_vendor_conventions(heads=slots.heads)` 让 `group_attention_data_num` 固定为 nh。`_io_shape_from_edge()` 把 `Gx1x1xD` 的 rank3 边还原成 `[G,1,D]`。

　　关键结构体与字段如下。

| 位置 | 字段 | 含义 |
|---|---|---|
| `contracts/compile_slots.py` | `batch_rows` | 帧轴组大小 G，单请求与预填充为 1 |
| 同上 | `tokens` | 每帧查询行数，decode 为 1、预填充为 prompt 长度 |
| 同上 | `attention_planes` | KV 缓存总平面数 `heads * batch_rows`，供 `kv_cache_elems` 与 `kv_new_elems` 计数 |
| `gml_bridge/from_fx.py` | `_dq_rewrite_shapes()` | DQ 的 `original_shape`、分组形状与输出边按 `Gx1xTxD` 生成 |
| `gml_bridge/export.py` | `_io_shape_from_edge()` | rank3 激活 `Gx1x1xD` 还原为 `[G,1,D]`，非法 maps 维直接抛错 |
| `genesim_bridge/phase_mapping.py` | `frames_batch` | 从 DQ 形状识别帧轴组大小；`_dims_domain_ok`/`_bijective_match` 兼容厂商标注帧维的缓冲形状 |
| `genesim_bridge/vendor_phase_costs.py` | `extract_stage_shape()` | 从 `dims[0]`（帧轴）或 `dims[2]`（预填充查询轴）提取 `query_tokens` |
| `../genesim/src/scheduler/gene_sim_scheduler.py` | `calibration_source` | 目标档沿用设备对齐系数的标定来源记录 |
| 同上 | `analyzer_cycles`、`m1_sha256` | 目标档绑定到新派生表与新 M1 摘要的核对字段 |

## 改动清单

| 文件 | 改动 | 说明 |
|---|---|---|
| `gml_bridge/ceva.py` | `project()`/`finish()` 按批维推导，删除重复 `BatchedDecodeLayer` 与未用 `transpose_v` 参数，统一由批维泛化的 `DecodeLayer` 导出，`batched_decode_spec()` 首维 G、头数 nh，厂商约定头数传 `slots.heads` | 标准帧轴 batch 契约 |
| `gml_bridge/from_fx.py` | `_split_out_dims`、`_slot_dims`、`_dq_rewrite_shapes` 帧轴化；缓存边 `GxnhxSxhd`；Q reshape 折进 RoPE；掩码标签匹配 `mha_masking_headN` | GML 形状与标签 |
| `gml_bridge/export.py` | `_io_shape_from_edge` 还原 `[G,1,D]`；DQ/softmax/mask/KV 元素数乘 `tokens*batch_rows` | 运行时文件与 IO 口径 |
| `graph/kv_dma_pass.py` | K/V 追踪穿过 `reshape`，Q 的布局算子折进 RoPE 且保护通向 KV DMA 的 K 路径 | 保留 K/V 两条 DMA 边 |
| `graph/split_heads.py` | 掩码节点改名 `mha_masking_head{head}` | 厂商与相位映射共用标签 |
| `contracts/compile_slots.py` | `batch_rows`、帧轴口径与 KV 元素数 | 编译期几何真源 |
| `genesim_bridge/phase_mapping.py` | 帧轴 `dims[0]` 查询提取、`frames_batch` 形状域、逐头切分兼容 | 新 GML 映射到完整 IR |
| `genesim_bridge/vendor_phase_costs.py` | `extract_stage_shape` 从帧轴取查询数 | 阶段形状带组大小 G |
| `examples/tune/phase_bench_smpu_vclosedbatch{2,4,8,16}.yaml` 及 `_f747` | 目标记录更新为新原始表的 `analyzer_cycles` 与 `m1_sha256`；`calibration_source` 保留沿用来源 | 八份合批配置 |
| `tests/test_ceva_export.py` | 合批契约、层等价、DQ/IO 形状、Q 吸收、掩码标签与逐头节点数用例 | 本仓回归 |
| `tests/test_phase_mapping.py`、`tests/test_vendor_phase_costs.py` | 帧轴形状域与阶段形状用例 | 本仓回归 |

## 厂商编译与分析结果

　　四档均用 `scripts/export_gml.py --ceva-reference <厂商 GML 根> --use-opcompiler --stage decode --layer-index 0 --ceva-decode-rows G` 导出解码层 0 图到 `/data/fjg/ceva/bundles/vcb<G>`。厂商整图 GC 编译器通过既有 `/data/fjg/ceva/scripts/compile_gml.py` 调用，四档全部成功，未改动 `/data/fjg/ceva` 下任何脚本或配置：

| 组大小 | GC 编译 | 编译耗时 | 逐头节点数 | 缓存形状 | IO 激活形状 |
|---:|---|---:|---:|---|---|
| 2 | 成功 | 105 秒 | 32 | `2x32x1024x128` | `[2, 1, 4096]` |
| 4 | 成功 | 28 秒 | 32 | `4x32x1024x128` | `[4, 1, 4096]` |
| 8 | 成功 | 33 秒 | 32 | `8x32x1024x128` | `[8, 1, 4096]` |
| 16 | 成功 | 111 秒 | 32 | `16x32x1024x128` | `[16, 1, 4096]` |

　　编译产物在 `/data2/jgfeng_data2/comm-mb-gpu-20261218/vendor_vcb_frames/gc/vcb<G>`，清单记录 Registry 与输入摘要。分析使用与既有 M1 相同的 `main_l2a.py --layer_by_layer False` 路线，在 750 MHz 下运行，输出在 `/data2/jgfeng_data2/comm-mb-gpu-20261218/vendor_vcb_frames/runs/vcb<G>_l2a750`；`export_phase_costs.py` 使用对应 profile JSON 与 main.log，`--allow-formula` 汇总成解码原始表。四档原始表均有 422 个厂商层、`coverage.gaps=0`，映射统计为 mapped 205、replicated 6355、absorbed 32、view 259、formula 1；派生表均为 844 个 `vendor_phases`、6852 个算子，不再出现按请求复制的重复逐头层。

| 组大小 | 原始表 | 原始表引擎周期合计 | 每 token 周期 | 派生表 `vendor_phases` | 派生表算子数 |
|---:|---|---:|---:|---|---:|
| 1（参照） | 单行基准表 | 1,043,458 | 1,043,458 | — | — |
| 2 | `decode_b2.json` | 1,169,598 | 584,799 | 844 | 6,852 |
| 4 | `decode_b4.json` | 1,421,593 | 355,398 | 844 | 6,852 |
| 8 | `decode_b8.json` | 2,106,046 | 263,256 | 844 | 6,852 |
| 16 | `decode_b16.json` | 4,211,848 | 263,240 | 844 | 6,852 |

　　round04 复核确认四份旧包清单未带 `decode_rows` 且 `generation_digest` 相同；已用当前导出器按 `decode_rows=G` 重新导出四份清单，新摘要依次为 `0f760914…`、`4c19f3b2…`、`b5212b55…`、`c97fb5b0…` 两两不同。重出时先逐文件核对运行时目录 3125 个文件的 SHA-256 与既有产物完全一致，`input_digest()` 仍等于对应 GC 清单的 `input_sha256`（`c47120cd…`、`5fa54eb9…`、`a7ded487…`、`0bd8f687…`），因此保留已验证编译产物，只刷新包清单、原始表与派生表来源元数据；派生表顶层 `gml_bundle` 现指向各自 `vcb<G>` 包，底表预填充来源完整保存在 `provenance.derivation.prefill_base_provenance`。

　　与 12-18 版旧平面布局相比，G=2/4/8/16 的每层解码分析周期从 1,544,638/3,217,561/9,993,086/38,013,448 降到 1,169,598/1,421,593/2,106,046/4,211,848；每 token 周期随组大小递减并在 G=8 与 G=16 稳定在约 263,000，分析器不再出现头平面重复引起的平方放大。原始表与派生表位于 `/data/fjg/flagOS/genesim/models/`，`provenance.staged_profiles` 绑定新 profile 摘要与 bundle 摘要，`provenance.derivation` 记录组大小、底表与解码来源表。

## 设备对齐系数登记

　　按 R7 用户裁决不跑设备仿真，G 行解码档仍沿用单行标定系数 0.5760366852331383；来源记录绑定 1 行、1024 槽、int8 形状，设备周期 19,234,242.8、分析器周期 1,043,458 与 32 个分析副本，证据文件为 `/data2/jgfeng_data2/ywci/ceva-runs/t7_750_dev_kv1024/run/performance_counters.txt`。敏感性变体沿用 2112 槽档标定系数 0.7474663697939948，来源记录绑定 1 行、2112 槽、int8 形状，设备周期 31,569,870.0、分析器周期 1,319,870 与 `prompt2048_grouped_20261212` 的分段计数文件。八份配置的 `vendor_device_factors.decode` 目标记录已回填新原始表的 `analyzer_cycles` 与 `m1_sha256`（G=2/4/8/16 分别为 1,169,598/1,421,593/2,106,046/4,211,848 与新 profile 摘要），系数、目标形状、硬件与负载字段不变，`calibration_source` 保留完整来源记录。

　　评审 round01 指出八份配置原先只登记了 `decode` 一档，派生表登记的 `prefill` 活跃档会被模拟器静默按 1.0 缩放，导致 TTFT 与总时延失真。现已为八份配置补齐 `vendor_device_factors.prefill` 目标记录：形状为 `query_tokens=G*256`、`kv_slots=256`、`dtype=int8`，`analyzer_cycles` 取派生表预填充档周期总量 `2620437×G`，`m1_sha256` 取派生表预填充档摘要 `956d4ca8…`，系数沿用 256 行档的 3.113998，`calibration_source` 指向该 256 行档完整标定记录。调度器同时改为非空系数表必须覆盖本次代价表全部活跃档位；主流程重跑已完成，八条泳道 TTFT 随组大小线性增长，G=2 为 0.178 秒，G=4、8、16 分别为 0.356、0.712、1.425 秒；解码 TPOT 与聚合吞吐沿用同一解码档，与补齐前一致。

## 泳道结果

## 厂商链假设与适用范围

　　厂商链读数建立在以下四项假设之上，报告与技能必须原样披露，不得把近似值当定值：

| 项目 | 假设内容 | 影响 |
|---|---|---|
| 预填充合成 | G×256 行预填充周期由 256 行底表逐算子乘组大小 G 线性合成，未经 G×256 行大图编译验证 | 只影响 TTFT 与端到端吞吐，不影响按解码阶段聚合吞吐选最优组 |
| 预填充系数 | `vendor_device_factors.prefill.factor` 3.113998 沿用 256 行档设备标定 | TTFT 与端到端绝对值 |
| 解码系数 | `decode.factor` 0.576 与 0.747 分别沿用单行 1024 槽与 2112 槽标定，未做 G 行设备仿真，绝对值不确定度约 30% | G=16 解码聚合 249.4（0.576）与 193.2（0.747），相对 120.23 倍率为 2.07 与 1.61 |
| 最优组边界 | 两个系数下最优 G=16；G=8 与 G=16 解码聚合只差约 0.4% 与 0.3%，处于平台 | 绝对差不能读成精确优势，内存优先可选 G=8 |
| 输出头范围 | G 行合批只导出编译分析解码第 0 层图；输出头 `lm_head` 不计入本厂商相位代价，不单独导出或编译，沿用底表映射 | 与基线 1 行厂商链统计范围一致，三份报告均按此披露 |

　　八条泳道的配置分别挂在 `examples/tune/phase_bench_smpu_vclosedbatch{G}.yaml` 与 `_f747` 变体，输出目录在 `test-results/ceva-phase-bench/smpu-vclosedbatch-{G}` 与 `smpu-vclosedbatch-{G}-f747`。解码阶段聚合吞吐按各组 `decode_tokens` 之和除以总时延减平均 TTFT 计算，聚合产物 `aggregate.json` 的 `decode_aggregate_tokens_per_s` 列是唯一来源；不再使用单组 `group_size / average_mean_tpot_s` 公式。下表为补齐预填充系数后的最终重跑读数，生成批次为 2026-12-19 标准帧轴重跑，八条泳道均使用新配置且包含预填充沿用系数。

| 组大小 | 系数 | 总时延(s) | TPOT(ms) | TTFT(s) | 输出词元(tok/s) | 解码聚合(tok/s) | 容量占用(GB) | 容量合规 | 生成批次 | 含预填充系数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 2 | 0.576 | 1.618 | 11.3 | 0.178 | 158.2 | 176.5 | 3.570 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 4 | 0.576 | 2.536 | 17.2 | 0.356 | 201.9 | 233.1 | 3.771 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 8 | 0.576 | 4.803 | 32.2 | 0.712 | 213.2 | 248.4 | 4.173 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 16 | 0.576 | 9.573 | 64.2 | 1.425 | 213.9 | 249.4 | 4.976 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 2 | 0.747 | 2.032 | 14.6 | 0.178 | 126.0 | 137.0 | 3.570 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 4 | 0.747 | 3.164 | 22.1 | 0.356 | 161.8 | 180.9 | 3.771 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 8 | 0.747 | 5.987 | 41.5 | 0.712 | 171.0 | 192.6 | 4.173 | 是 | 2026-12-19 标准帧轴重跑 | 是 |
| 16 | 0.747 | 11.942 | 82.8 | 1.425 | 171.5 | 193.2 | 4.976 | 是 | 2026-12-19 标准帧轴重跑 | 是 |

　　两个系数下四档容量规划都不超过单颗 SMPU 的 8 GB 上限；单颗对比报告第4章按模型预算口径列出 G=2、4、8、16 容量占用为 5.94、6.14、6.54 与 7.34 GB（以 5.842 GB 为基准每请求加 0.100 GB KV），本表容量列为运行时权重、KV 与激活常驻视图 3.570 至 4.976 GB。解码聚合吞吐随组大小上升并在 G=8 与 G=16 接近平台。按用户裁决以解码阶段聚合吞吐最大者为最优，两个系数下均为 G=16：基准系数 249.4 tok/s，为 120.23 tok/s 的 2.07 倍；0.747 变体 193.2 tok/s，为 1.61 倍。G=8 与 G=16 的聚合吞吐分别只差 0.4% 与 0.3%，处于同一平台，若按内存占用优先可选 G=8（4.17 GB）；G=4 为 G=16 的 0.93 倍（0.747 变体 0.94 倍），G=2 为 0.71 倍（0.71 倍）。每 token 分析周期在 G=8 与 G=16 相同（约 263,000），与该平台一致；TPOT 随组大小近似线性增长，TTFT 随预填充线性倍数增长，输出吞吐在 G=8 之后基本持平，因此端到端输出吞吐最优也在 G=8 到 G=16 之间。

　　旧拟合链 closedbatch 参照泳道只作历史留档，不与厂商链读数混算；12-18 版平面布局的八条泳道读数已被本轮标准帧轴结果替代。

## 已知问题与偏差

| 编号 | 问题 | 影响 | 当前处理 |
|---|---|---|---|
| K1 | 旧平面布局使分析器按帧数叠加重复头节点，注意力周期随 G 近似平方增长 | 合批吞吐随组变大反而下降 | 已关闭：标准帧轴布局保持逐头节点为 nh，四档分析周期近线性增长，八条泳道重跑 |
| K2 | 旧平面布局下整图包装器 `test_app` 在 DQ 相位缓冲尺寸处失败并崩溃 | 只能用直接 main_l2a 路线 | 已关闭：标准帧轴布局四档均通过 `compile_gml.py` 整图 GC 编译，未修改 `/data/fjg/ceva` 脚本 |
| K3 | 设计 4.8 的 lm_head G 行图未单独导出编译，模拟器 IR 与厂商档位模型没有输出投影消费路径 | 输出头覆盖 | 已关闭：设计 4.8 修订为 G 行合批只导出解码层 0 图，输出头不计入本厂商相位代价；G 行 lm_head 导出分支与 CLI 组合已拒绝 |
| K4 | G 档设备对齐系数沿用 1 行与 2112 槽标定，未做设备仿真 | 绝对时延不确定度约 30% | 按 R7 裁决执行，配置记录显式登记 `calibration_source` |
| K5 | 合批大图冷缓存编译耗时随组大小平方增长，根因在 `runtime/exec_plan_gen._deps_of` 逐条扫描依赖 | 冷缓存取证等待时间 | 未改动既有执行计划生成逻辑；本轮八条泳道复用已有编译缓存，厂商整图 GC 编译四档 28–111 秒 |
| K6 | G=32 按 KV 线性外推约 8.93 GB 超过单颗 8 GB | 候选范围 | 按 R7 裁决不补编 |
| K7 | G=8 与 G=16 聚合吞吐差距小于 0.5% | 最优组边界 | 按严格最大值报 G=16，同时列出 G=8 平台读数供内存优先场景参考 |
| K8 | 预填充系数漏挂使旧一轮 TTFT 与总时延失真，八份配置已补齐 prefill 记录 | 合批泳道表格与报告数字 | 已关闭：八条泳道按补齐配置重跑，TTFT 随 G 线性增长，表内数字已刷新 |

　　偏差有三项。一是组大小 G 的 GML 表达按用户 12-19 指示参照 L2A 文档从“折进头平面”改为“标准帧轴 batch”（帧轴首维 G、头数不变），设计文档 4.8 已同步修订。二是沿用 `calibration_source` 显式登记沿用系数，原设计只规定 `vendor_device_factors` 完整标定记录。三是输出头 `lm_head` 不计入本厂商相位代价，G 行合批只导出解码层 0 图，设计 4.8 与技能命令已按此修订，输出头沿用底表映射。

## 测试记录

- 实施阶段历史全量（早于评审 round01 修复，不代表当前工作区）：`python -m pytest tests/ -q -p no:cacheprovider` 2973 例通过、11 例跳过、0 失败，耗时 3283.49 秒。当前工作区 2026-12-19 round03 定向回归（代码基线 c48ac62 加未提交改动）：`tests/test_placement_export.py` 89 例、`tests/test_export_pp_placement_budget.py` 17 例、`tests/test_hardware_profile.py` 64 例、`tests/test_ceva_export.py` 113 例、`tests/test_phase_mapping.py` 53 例、`tests/test_vendor_phase_costs.py` 84 例共 420 例全部通过；新增 `test_bundle_generation_identity_includes_decode_rows` 覆盖合批解码行数进入生成摘要与清单、跨行数部分重导拒绝；`test_batched_decode_keeps_head_nodes_and_frames_batch` 覆盖逐头节点数、`group_attention_data_num` 与头编号上界，`test_batched_decode_layer_matches_per_request_decode` 校验标准 batch 层与逐条 decode 等价。  
- 厂商证据：四档 bundle 位于 `/data/fjg/ceva/bundles/vcb{2,4,8,16}`，整图 GC 编译清单位于 `/data2/jgfeng_data2/comm-mb-gpu-20261218/vendor_vcb_frames/gc/vcb<G>/gmls/compile_manifest.json`，L2A 分析与原始 profile 位于 `.../vendor_vcb_frames/runs/vcb<G>_l2a750` 与 `/data/fjg/ceva/env/gc_w20/python/raw_profilers/`；四份新原始表与派生表在 `/data/fjg/flagOS/genesim/models/` 且均 gaps=0；旧平面产物归档在 `vendor_vcb/bundles_planes_v1` 与 `vendor_vcb/tables_planes_v1`。  
- 最终工作区全量回归（历史记录，2026-12-19 round03 前）：本仓 `python -m pytest tests/ -q -p no:cacheprovider` 3009 通过、11 跳过、0 失败，耗时 3193.56 秒；模拟器仓 `python -m pytest tests/ -q --noconftest -p no:cacheprovider -n 4 --ignore=tests/predictor` 1878 通过、1 跳过、0 失败。当前 2026-12-20 定向回归：本仓主链 493 通过、1 取消选择、0 失败（164.90 秒），模拟器仓主链 801 通过、0 失败（87.15 秒），小图 66 项全部通过。  
- 昂贵测试例外：G 行图编译与分析依赖厂商工具链，以真实编译输出与原始 profile 为唯一来源；未用线性外推替代缺失档位的原始周期。

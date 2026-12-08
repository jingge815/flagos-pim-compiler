# 整图模式自产骨架（skeleton-emit，2026-12-07）

## 一、改了什么

整图模式（`--whole-graph`）的主链第 [A] 步不再 subprocess 调 genesim 的
`scripts/model_parser.py`，改由编译器仓从编译产物 `compiled.prefill_gm` 自产
与 genesim 骨架同 schema 的图骨架 IR。对应技术文档 L4 遗留（彻底去仿真器
前端依赖）与 design-pimmlir-graph-p2 §4.6 的单一整图产链方向。旧链模式
（不带 `--whole-graph`）保持原样，仍走 model_parser。

同日 T1a（predictor-real 设计 §4.2 / 需求 R1）补齐骨架成本：注意力按
hf_config 头数逐头展开（每头一条 PAGED_ATTN，GQA 的 kv 头号 = q 头号整除
分组大小），每层另合成一个 QUANT（层输入 → QUANT → 注意力归一，系数
flops=4*hidden/token、bytes=2*hidden*element）与 K、V 各一个 MEM_COPY
（接切分后的 k/v 生产者，bytes=2*kv_size*element，对每个逐头注意力发
零字节顺序边「缓存写完才能读」）。系数公式与 genesim 模板
（`src/ir/model_ir.py`）逐项一致。

逐头化暴露了一个层号解析缺陷：`_node_layer` 只对 linear 节点取得到
`nn_module_stack` 层号，层首的注意力归一 RMSNORM 原被 running_layer 错并进
上一层组，与正确归层的 QUANT 之间形成跨层反向边（genesim 整图 stage 视图
直接拒绝）。修复：QUANT 触发时按归一权重身份（layers.N.input_layernorm）
把该 RMSNORM 的层号一并修正。

```
旧链：  HF config → genesim model_parser → 骨架 IR
整图：  HF 权重 → compile_llama2 → prefill_gm → skeleton_emit → 骨架 IR
```

## 二、文件清单

| 文件 | 改动 | 内容 |
| --- | --- | --- |
| `genesim_bridge/skeleton_emit.py` | 新增（505 行；T1a 后 578 行） | FX 图 → 骨架 IR 的发射器；T1a 加逐头注意力、QUANT/MEM_COPY 合成锚与层号修正 |
| `scripts/run_full_pipeline.py` | 修改 | `_emit_self_skeleton` 进程内编译并发射；`step_a_model_ir` 加 `whole_graph` 分支；`main` 透传并发参数 |
| `tests/test_skeleton_emit.py` | 新增 | U1 用例 7 条（schema/身份、FX 序、依赖、_pl_head、genesim 加载往返、MoE）；T1a 加 GQA 逐头与量化/写回两条 |
| `tests/test_genesim_simulation.py` | 修改 | U2 用例 2 条（整图不调 model_parser、旧链仍调） |

## 三、发射器怎么做（genesim_bridge/skeleton_emit.py）

一遍 FX 走查，锚点分类成 genesim 算子类型（词表与
`genesim_bridge/op_classify.py` 的 `MNEMONIC_OF` 对齐）：

| FX 目标 | 骨架算子 | 说明 |
| --- | --- | --- |
| `aten.linear.default` | GEMM | 权重名解析出 (层, semantic_role, expert_id)；分块 lm_head 的 250 个副本按 (层,身份,专家) 折叠为一个逻辑 GEMM |
| `aten.embedding.default` | GATHER | 权重取词表宽 |
| `aten.scaled_dot_product_attention` | PAGED_ATTN | 规范形状 `[[Tq,D],[Tp+Tq,D]]→[[Tq,D]]` |
| 与归一权重相乘的 `mul` | RMSNORM | 整条 norm 链（to/pow/mean/add/rsqrt/两乘）折进一个算子，宽度取末维 |
| rotate_half 的 `cat` | ROPE | 形状 `[H, Tq, D]` |
| `topk` | MOE_ROUTE | 每层一个，host 落点 |
| `view/reshape/transpose/mul/add/silu` | RESHAPE/TRANSPOSE/VECTOR_MUL/VECTOR_ADD/SILU | 形状归一后直译 |

分类判定是触达式的：mul/add 的实参生产链一两跳内碰到 rsqrt/mean/pow、
位置编码 getitem 或 MoE 路由目标（where/scatter/topk 一族），就算模式内部
不进骨架。形状归一规则：去 batch 前导维（等于编译包络 B），等于
`prefill_seq_len` 的维记符号 `Tq`。

依赖分三类：激活边按 FX 数据流回溯到最近锚算子；GEMM/RMSNORM 的权重边带
`resident_bytes_coeffs`（图上权重的真实字节，步骤 [0] 的容量核算吃这份）；
`model.input` 的 host 边。模型身份字段全部与编译配置同源，`model_fingerprint`
复用 `genesim_bridge/ir_fingerprint.fingerprint_ir`，`model_id` 沿用
`{model_type}:{指纹前16}` 命名式。边界算子 MODEL_INPUT/MODEL_OUTPUT 与输出头
按模板惯例并入首/末层组。

## 四、主链接线（scripts/run_full_pipeline.py）

`_emit_self_skeleton` 在进程内加载模型并按 `export_pp_placement` 的同一套
参数（`PREFILL_SEQ_LEN=16`/`MAX_SEQ=64`/`NUM_TASKLETS=4`/并发旋钮）编译一次，
发射骨架落 artifacts 目录。代价是整图模式模型编译两遍（[A] 一遍、[B+C+D]
子进程一遍），tiny 模型秒级，7B 级会多花一遍编译时间（已知问题）。
`step_a_model_ir` 的整图分支完全不触碰 genesim 仓；其后的身份校验
（moe_execution、投影身份、lm_head 词表宽、参数量×dtype、MoE 身份、专家
GEMM 数）与旧链共用同一段代码。

## 五、已实施的测试

- `tests/test_skeleton_emit.py`（U1）：dense 夹具 29 个分类 FX 节点 + 3
  合成锚 + 2 边界 = 34 算子，GEMM 角色序、依赖权重边、`_pl_head` 全部校验、
  genesim `ModelIR.load` 往返、MoE（2 层 4 专家：MOE_ROUTE 逐层、专家 GEMM
  24 个带 expert_work、moe_config 对账）。
- T1a 新增两条：GQA 夹具（2 层 4Q/2KV，tp2）断言 PAGED_ATTN=8、
  (q_head_id, kv_head_id) 按 q//2 连续正确、QUANT 逐层归层且依赖不跨层
  反向；dense 夹具断言 QUANT=1/MEM_COPY=2、模板系数、层输入边（GATHER →
  QUANT → 层首 RMSNORM）、写回接切分生产者、每个逐头注意力各一条 K/V
  零字节顺序边（tensor_id 形如 layer.0.k_cache.{kv}）。
- `tests/test_genesim_simulation.py`（U2）：整图模式 step_a 只调
  `_emit_self_skeleton`、`_run` 零调用；旧链模式仍调 model_parser 且不触碰
  自产路径。
- 端到端（U3）：tiny dense（tp4pp2，4 请求）与小 MoE
  `/tmp/tiny_qwen3moe_h128`（tp1pp2，4 请求）各跑一轮 `--whole-graph`，
  六组对账全 PASS；整图文件节点全部来自自产骨架（类型零错位、模板实例数
  逐一致），运行目录无 `a_model_parser.log`。T1a 后重跑同两轮仍全 PASS
  （dense 运行号 t1a_dense_20261207b、MoE 运行号 t1a_moe_20261207）。
- 全量回归 `python -m pytest tests/ -q`（T1a 定向回归已过，全量待跑）。

## 六、当前不足

1. 整图模式模型编译两遍（见第四节），7B 级耗时翻倍的那一遍留给后续把
   [A] 与 [B+C+D] 合并成单次编译。
2. 形状归一按数值识别序列维：`prefill_seq_len` 与 heads/head_dim 撞数的
   配置分不出语义（如 seq=4 且 heads=4），发射前应避开撞数配置。
3. MoE 专家的逐元素乘（silu(gate)×up）未带 expert_id/moe_cost_role，整图
   里该节点按全行计费，不随 k_e 行占比折减。
4. `_node_layer` 只对 linear 节点取得到层号；层首注意力归一的层号已按
   权重身份修正，但若未来层首出现其它无层号锚点（现架构没有），
   running_layer 仍可能把其错并进上一层组。
5. 自产骨架里 GEMM/RMSNORM 等锚点的 flops/data 系数仍为空（成本走整图
   pimir 分析）；只有 T1a 合成的 QUANT/MEM_COPY 带模板系数。

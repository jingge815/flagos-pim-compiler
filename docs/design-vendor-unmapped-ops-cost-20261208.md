# 技术设计文档：vendor phase 域内未映射算子的代价计价与对账
> 文档编号：design-vendor-unmapped-ops-cost-20261208  
> 创建日期：2026-12-08  
> 关联需求文档：request-vendor-unmapped-ops-cost-20261208  
> 关联项目：flagos-pim-compiler、genesim

**速览**
模拟器估算芯片跑大模型的时间时，有 292 个小步骤在厂商实测数据里找不到对应记录，就改用自己另一套老办法来算。老办法用的是另一个时钟频率和另一套内存参数，把这批大多只整理数据排布的小步骤算得偏贵几十倍，多出来的时间占单颗芯片生成每个词时间的一半以上。这次给每个小步骤写明计价依据，厂商有实测记录的直接用记录，只整理数据排布的记零，其余按真实读写量和计算量折算。改完单颗芯片生成每个词的时间与厂商自己的仿真器对得上，缺依据时模拟器直接报错。

## 一、设计概述

### 1.1 需求背景回顾

　　需求文档记录的问题出在 phase 域评测上，它是用 CEVA 的 GS 编译器和 L2A 分析器给出的逐相位周期数给算子计价的评测路线。Llama 2 7B 在单颗 SMPU 的泳道里有 6852 个算子，SMPU 指单颗 DPU 芯片，泳道指一条独立配置的评测运行；其中 6528 个拿到厂商周期，其余 292 个落到 genesim 自带的旧模型，按 750 MHz 时钟和逐元素周期表计价。两个带宽点的对照把这批算子的贡献分离出来，解码每 token 7.5 毫秒、首 token 1.16 秒，占单颗 SMPU 两项指标的 55% 与 95%。甲方用厂商设备仿真器的计数反推得到约 62 tok/s，与报告的 74 tok/s 对不上，差额全部来自这批算子。

### 1.2 设计目标

　　让每个算子的代价都有可审计的来源。厂商图里有对应层的用厂商周期；没有对应层的视图类算子记零；其余按净搬运字节除以统一片内带宽、加计算周期乘时钟折算，净搬运字节指算子真实搬动的字节减去相邻厂商层已计入的字节。带宽与时钟只从 vendor 通道的配置取，vendor 通道即 genesim 里消费 sidecar 的计价路径。缺依据时装载报错，并用厂商设备仿真器的每 token 周期数做对账验收，对账指把模拟器周期总数与设备仿真器计数逐项比对。

### 1.3 设计范围

- 包含范围：算子到厂商层的映射规则、sidecar 契约、genesim 的装载与执行计价、代价来源账目、对账脚本，以及泳道重跑与报告同步，sidecar 是导出给 genesim 的厂商相位代价档案，文件形如 `llama2_7b_vendor_phase_in256_pp1.json`。  
- 不包含范围：pimir 域旧模型本身、设备对齐系数重标、厂商 lm_head 图的分析器周期采集，pimir 域指用 FlagTree 算子编译产物加 genesim 自建代价模型的另一条评测路线。  

## 二、现状基线

　　为解决"没有厂商层的算子按什么计价"这个问题，已有代码把算子分成厂商层、被吸收、结构性家族、域外四类，并对厂商层做了覆盖完整性门禁，门禁指不满足条件时直接报错的检查；后两类的计价交给旧模型，其时钟与内存参数和 vendor 通道不是同一组。

　　映射程序跳过一批类型。`genesim_bridge/phase_mapping.py` 把 IR 算子对到厂商图层，IR 指 genesim 的模型算子表 `refined.ir`。该文件第 32 到 34 行的 `NON_GML_OP_TYPES` 列出九类被排除的算子，第 675 与 690 行在两个循环里跳过它们，第 694 到 698 行把实测块之外的算子交给 `_out_of_domain` 登记，原有代码见 4.3 与 4.4。

　　契约只认三种 join。`contracts/vendor_phase.py` 是 sidecar 契约的唯一真源，join 是条目里记录算子如何对到厂商层的字段。第 21 行的 `JOINS` 限定 join 为 name_id、signature、absorbed，absorbed 表示算子被融合进主算子；第 262 到 281 行要求非 absorbed 条目覆盖全部登记档位，档位即 decode 与 prefill 两个编译形状；第 64 到 77 行的 `OperatorPhaseCost` 是算子条目，字段为 op_id、op_type、gml_node_id、gml_label、vendor_layers、join、stages。

　　实测数据给出三个事实。其一，单颗 SMPU 泳道的 sidecar 里 coverage 记录 non_gml 291、域外 1、gaps 为 0，coverage 是 sidecar 的映射覆盖统计，gaps 是映射失败清单；仿真清单的台账记录模型算子 6852、映射 6528，台账是写进 `run_manifest.json` 的消费统计；291 个被跳过的算子里唯一的非视图类是 32 个 QUANT，唯一的域外算子是编号 6850 的末尾 RMSNORM。其二，IR 的 QUANT 紧接在每块开头的 RMSNORM 之前；厂商 decode 图里块首 `RMSNorm_params_25` 之后、三个投影之前只有一组量化层 `dynamic_quantization_params_24`，四相位合计 1189 周期，现已按 0.331、0.331、0.337 的份额拆给三个投影 GEMM。其三，末尾 RMSNORM 与块内 RMSNORM 形状相同，同形状厂商 RMSNorm 层的计算周期 decode 均为 1112、prefill 均为 71168。

　　genesim 用一份镜像集合做分区。`src/scheduler/gene_sim_scheduler.py` 的 `_vendor_phase_partition` 从第 3821 行起把当前 IR 的算子分成 vendor、absorbed、non_gml、out_of_domain、missing 五类，第 3870 到 3878 行与第 3890 到 3896 行允许 non_gml 与域外两类不带条目，`_validate_vendor_phase_partition` 在第 3933 到 3949 行对 missing、缺档、状态不一致任一非空即抛错。

　　回退发生在执行入口。`src/vpu/vpu.py` 第 358 到 379 行的 `execute()` 依次尝试厂商周期、静态相位轨迹、运行时轨迹，前两者为空就走旧模型，原有代码见 4.6。

　　两条链路的参数不同。旧模型读 `conf/ceva_64core_4e.yaml` 第 117 行的 `clock_period_ns: 1.3333333333` 与第 164 到 167 行的周期表；vendor 通道的时钟来自 sidecar 自带的 1.3333 ns，带宽来自硬件参数档案 `contracts/profiles/ceva_64core_4e.json` 的 `vendor_phase_scaling.ddr_bandwidth_gbs`，当前值 800。按旧模型，单个视图算子 decode 约 27 微秒、prefill 约 4 毫秒，视图算子指只改张量形状或切分方式、不搬数据的算子。

　　`genesim/tests/sim/test_vendor_phase.py` 第 1311 行的 `TestVendorStructuralOldChainBilling` 记录了评审 round03 问题 5 的裁决：曾按类型把这批算子全局清零，评审以"没有独立层不等于物理成本为零"为由要求逐类归属证据确认前不清零；本设计逐类给出证据。

## 三、总体设计

### 3.1 总体设计概述

　　现有机制的不足是代价证据只有"厂商层周期"一种形态，拿不到周期的算子只能二选一，要么交给旧模型，要么报错。技术路线是把计价规则写进产物，由导出端逐算子写明来源与依据，genesim 只消费规则、不自行推断，时钟与带宽参数收敛到 vendor 通道的出口。

　　候选形态比较了三套。方案甲在 genesim 的 `execute()` 里按算子类型直接返回零，改动最小，但依据只在代码里，产物看不出依据，正是 round03 否决的形态。方案乙由导出端在算子条目里写计价规则，视图类记 view，公式类记 formula，genesim 装载时校验并落值，执行时按规则返回，缺规则即报错。方案丙重构 IR，按厂商图直接产出逐头张量，从根上去掉视图算子，但要改编译器的切分传播与内存规划，代价大且难回退。本设计选方案乙。

　　关键子问题与方法如下。QUANT 被跳过，把块首那组量化层的份额从三个投影 GEMM 整体移给 QUANT，总周期不变。视图类算子落到旧模型，导出端写 view 规则并附逐类证据，genesim 返回零。末尾 RMSNORM 在实测块外，以同类型同形状的已映射算子为参考写 formula 规则。带宽与时钟两套并存，公式秒数在执行时由 `scheduler.vendor_phase_scaling` 与 sidecar 自带周期算出。回退不可见，分区门禁把每个算子归入且只归入一类，执行入口对无依据的算子报错，台账按来源计数。正确性证明，用对账脚本核对厂商周期总和与设备仿真器计数、泳道每 token 时间与逐算子之和。整体流程如图 1 所示。

```
IR + 厂商 profile + 放置
        ▼
phase_mapping.map_operators（修改）→ export_phase_costs
        → sidecar（schema v3）→ check_vendor_reconciliation.py（新增，对账）
        ▼
gene_sim_scheduler._load_vendor_phase
        （vendor_ops 落 vendor_phase_cycles 原有；规则条目落 cost_rule 新增；
          分区门禁改为四类闭合，修改）
        ▼
vpu.execute：厂商周期 → cost_rule → vendor 通道报错 / 旧模型（修改）
```

图 1　计价规则从导出到执行的数据流

### 3.2 与现有逻辑的衔接

　　接入点在导出链的映射阶段与仿真链的装载阶段。现有流程是 `scripts/run_phase_bench.sh` 第 64 到 82 行的两段式，先跑 `tune_pipeline.py` 缓存编译产物，再由 `scripts/export_phase_costs.py` 调 `phase_mapping.map_operators` 产出 sidecar；`tune/steps.py` 第 757 到 762 行把 sidecar 路径写进 genesim 配置的 `scheduler.vendor_phase_file`，genesim 在 `run()` 第 6113 行调用 `_load_vendor_phase`。

　　接入步骤为：`map_operators` 增加关键字参数 `allow_formula`，导出脚本增加命令行开关；装载时在给 vendor_ops 落周期之后把规则条目落到 `Operator.cost_rule`，并把各 PIMVPU 的 `vendor_strict` 置真；`execute()` 在厂商周期之后、静态相位之前取规则时延。调用示例如下，导出命令的输入与 `run_phase_bench.sh` 第 99 到 104 行相同：

```bash
python scripts/export_phase_costs.py <原有输入参数> --allow-formula
python scripts/check_vendor_reconciliation.py --lane test-results/ceva-phase-bench/strategy-pp1-b1
```

### 3.3 模块划分与职责边界

　　主仓四个模块参与。`contracts/vendor_phase.py` 定义 sidecar 契约与结果包验收契约；`genesim_bridge/phase_mapping.py` 负责映射与规则条目的产生，"用哪种规则"的判断只在这里做；`scripts/export_phase_costs.py` 负责多档合并、校验与落盘，只透传开关；`scripts/check_vendor_reconciliation.py` 是新增的对账脚本，只读泳道产物。

　　genesim 三个模块参与。`src/ir/model_ir.py` 的 `Operator` 增加 `cost_rule`；`src/scheduler/gene_sim_scheduler.py` 负责分区门禁、规则落值与台账；`src/vpu/vpu.py` 的 `execute()`、`execute_profile()`、`estimate()` 三个入口按规则返回时间。

　　边界上，genesim 不复制导出端的分类判断，只校验规则与算子类型的一致性；旧模型的周期表仍被张量并行的归约估算与清单的 `cost_model_timing` 记录读取，只是不再参与 vendor 通道的算子计价。容易重叠的是量化层的归属，按份额进投影 GEMM 与整份进 QUANT 写在同一段代码的两个分支里。

## 四、模块详细设计

　　整体问题涉及主仓的映射与导出、genesim 的装载与执行三个环节。数据沿 sidecar 从主仓流向 genesim，计价依据由主仓产生、genesim 消费。

### 4.1 逐类归属证据

　　零代价要有据可查，先把每类算子的物理搬运与厂商字节账目逐类对上，证据取自厂商 decode 图的 profile，即分析器导出的逐层周期与字节记录。结论如表 1，规则条目的证据文本取自第四列。

| 算子类型 | 每块数量 | 物理搬运 | 厂商字节账目的出处 | 规则 |
|---|---|---|---|---|
| RESHAPE | 1 | 0，只改形状 | q_proj 输出 8192 B 覆盖整个张量 | view |
| TRANSPOSE | 1 | 0，布局由逐头层直接读取决定 | 逐头 RoPE 层各读本头切片 | view |
| SPLIT | 3 | 0，逐头切片由消费层直接读取 | matmul1 与 matmul2 的权重 131072 B 是本头 K、V 缓存 | view |
| MEM_COPY | 2 | 写入 K、V 行 | k_proj 输出 8192 B、v_proj 输出 4096 B 已含两行写入 | view |
| CONCAT | 1 | 0，32 个头的输出直接作 o_proj 输入 | o_proj 输入 4096 B 等于 32 头乘 128 B | view |
| GATHER 与输入输出节点 | 全模型 3 | 0，厂商图不含 embedding 层 | 厂商 InputBinCreator 在图外生成 embedding | view |
| QUANT | 1 | 读 16512 B、写 7168 B | 块首 `dynamic_quantization_params_24` 四相位 1189 周期 | vendor |
| 末尾 RMSNORM | 全模型 1 | 读 8192 B 与权重 4096 B、写 8192 B | 在 lm_head 图内，无分析器周期；同形状层计算周期 decode 1112 | formula |

表 1　逐类归属证据与计价规则

　　QUANT 的归属需要单独说明。IR 的 QUANT 排在块首 RMSNORM 之前，厂商图里这次量化排在块首 RMSNorm 之后，两者是同一次物理操作；其周期现已全额拆给三个投影 GEMM，直接再给 QUANT 会重复计价，所以要把份额整体移过来，总周期不变。

### 4.2 块首量化层整份归 QUANT

　　为解决 QUANT 被跳过后按旧模型计价的问题，需要修改映射程序的量化层归属规则。`phase_mapping.py` 第 574 到 640 行是 DQ 组归属，DQ 组指厂商图里一次动态量化的四个相位层，gml 指厂商图的文本文件；现规则只按消费算子拆分份额，而 QUANT 在第 675 与 690 行被 `NON_GML_OP_TYPES` 提前跳过。该改动对应需求 R1，关键代码对比如下：

```python
# 原有（phase_mapping.py:32-34）
NON_GML_OP_TYPES = frozenset({
    "MODEL_INPUT", "MODEL_OUTPUT", "GATHER", "QUANT", "SPLIT",
    "MEM_COPY", "RESHAPE", "TRANSPOSE", "CONCAT"})

# 目标（集合改名去掉 QUANT；DQ 组循环体开头新增分支，循环头与 consumers 两行不变）
VIEW_OP_TYPES = frozenset({
    "MODEL_INPUT", "MODEL_OUTPUT", "GATHER", "SPLIT",
    "MEM_COPY", "RESHAPE", "TRANSPOSE", "CONCAT"})
        quant_op = _block_head_quant(node_id)
        if quant_op is not None:
            for name in node_layers[node_id]:
                op_layers[quant_op].append((dict(vendor_phases[name]), 1.0))
            op_join[quant_op] = "signature"   # 节点、标签、认领与出队的登记同既有 DQ 归属
            continue
```

　　差异有两处。集合改名并去掉 QUANT。新增内部函数 `_block_head_quant`，输入 DQ 组的 gml 节点号，按 gml 边找出该组的上游节点，若上游是已映射的 RMSNorm 节点且 IR 中对应 RMSNORM 算子的前一个算子是 QUANT，就返回这个 QUANT 的编号，否则返回 None。命中时 DQ 组的每个相位层以份额 1.0 挂到 QUANT 上，join 取 signature，不再拆给消费算子；未命中的 DQ 组维持原规则。改后 decode 档 QUANT 为 1189 周期，q、k、v 投影回到 58170、58170、59260 周期，其余 31 块的 QUANT 由同构复制覆盖。

### 4.3 视图算子的零代价条目

　　为解决视图类算子落到旧模型按元素计价的问题，需要让它们带上零代价规则。`map_operators` 第 667 到 691 行的两个循环现在对视图类直接 continue，genesim 分区把它们计入 non_gml 并放行。该改动对应需求 R2 与 R3，两个循环的分支同形：

```python
# 原有（phase_mapping.py:690-691）
        if op["op_type"] in NON_GML_OP_TYPES:
            continue

# 目标
        if op["op_type"] in VIEW_OP_TYPES:
            _operators[str(op_id)] = _rule_entry(
                op_id, op["op_type"], "view", VIEW_PRICE[op["op_type"]])
            continue
```

　　差异是从"无条目"变为"带 view 规则的条目"。`_rule_entry` 是新增的内部函数，产出 `gml_node_id` 为 None、`vendor_layers` 与 `stages` 为空的条目，join 与 `price` 由调用方给出；view 的 `price` 是 `{"source": "view", "net_bytes": 0, "evidence": 证据文本}`，证据文本取自模块级常量 `VIEW_PRICE`。coverage 的 `non_gml_ops` 改名 `view_ops`，值从 291 变为 259，减少的 32 个是 QUANT。

### 4.4 实测块外算子按同型参考公式计价

　　为解决末尾 RMSNORM 被登记为域外、没有代价证据的问题，需要在导出端给它写公式规则。`phase_mapping.py` 第 694 到 698 行现在只登记原因；本机 lm_head 图的产物目录如 `/data/fjg/ceva/bundles/r8_full/llama_lm_head` 只有 runtime_files，没有分析器周期。该改动对应需求 R1 与 R7，关键代码对比如下：

```python
# 原有（phase_mapping.py:694-695）
        if position is None:
            _out_of_domain(op_id, op["op_type"], "不在实测 decode block 图域内；…")
            continue

# 目标
        if position is None:
            rule = _formula_rule(op, allow_formula)
            if rule is None:
                _gap(op_id, op["op_type"],
                     "不在实测 decode block 图域内，且无同型参考算子"
                     "（或未开 --allow-formula）")
                continue
            _operators[str(op_id)] = _rule_entry(
                op_id, op["op_type"], "formula", rule)
            continue
```

　　差异是实测块外的算子要么带公式条目，要么进 gaps。`_formula_rule` 是新增的内部函数，输入域外算子与开关，在已汇总的条目里找类型、输入形状、输出形状都相同的已映射算子，取编号最小的一个作参考；对每个档位产出三项，净字节等于参考层输入输出字节加权重字节，计算周期等于参考条目聚合的 compute_cycles，参考键等于参考条目在该档的 phase 键；再加 `"source": "formula"` 与非空的 `basis` 说明。没有同型参考或 `allow_formula` 为假时返回 None。对末尾 RMSNORM，参考是编号 3 的块首 RMSNORM，decode 档净字节 20480、计算周期 1112，prefill 档 4198400 与 71168。`_out_of_domain` 与 `out_of_domain_ops` 随之删除，coverage 新增 `formula_ops`。

### 4.5 契约扩展与版本递增

　　为让 genesim 能读到新条目，需要扩展契约。`contracts/vendor_phase.py` 第 21 行的 `JOINS`、第 64 到 77 行的 `OperatorPhaseCost` 与第 262 到 281 行的档位覆盖检查是改动点，genesim 第 3964 行的镜像 `joins` 与第 4103 到 4138 行同步。该改动对应需求 R3 与 R7，关键代码对比如下：

```python
# 原有（contracts/vendor_phase.py:21, 264-265）
JOINS: Tuple[str, ...] = ("name_id", "signature", "absorbed")
        if entry.get("join") == "absorbed":
            continue

# 目标
JOINS: Tuple[str, ...] = ("name_id", "signature", "absorbed",
                          "view", "formula")
        _check_price(op_id, entry, vendor_phases, staged_stages)
        if entry.get("join") in ("absorbed", "view", "formula"):
            continue
```

　　差异是新增两种 join 与一个字段。`OperatorPhaseCost` 末尾新增 `price`，默认 None；`SCHEMA_VERSION` 从 v2 递增为 v3，genesim 第 3981 与 3984 行的字面量同步。新增校验函数 `_check_price`：view 条目须无档位、无引用；formula 条目须无档位、无引用，`basis` 为非空字符串，`price.stages` 的键等于登记档位集合，每档的净字节为非负整数、计算周期为有限非负数、参考键非空且都在该档的 `vendor_phases` 里。genesim 的 `_validate_vendor_phase_contract` 镜像同一套检查。

### 4.6 genesim 落值与公式秒数

　　为让规则进入执行，需要在装载时落值并在执行时折算。`gene_sim_scheduler.py` 第 3336 到 3361 行只给 vendor_ops 落周期，`vpu.py` 第 659 到 711 行的 `_vendor_phase_metrics` 在第 699 到 702 行从 `scheduler.vendor_phase_scaling` 读带宽与频率。该改动对应需求 R2 与 R4，关键代码对比如下：

```python
# 原有（vpu.py:365-368；gene_sim_scheduler.py:3361 处循环只遍历 vendor_ops）
        vendor = self._vendor_phase_metrics(op)
        if vendor is not None:
            return vendor[0]
        metrics = self._static_phase_metrics(op)

# 目标
            annotated += 1
        for op_id in partition["rule_ops"]:
            entry = sidecar["operators"][str(op_id)]
            operators[op_id].cost_rule = {"source": entry["join"], "stages": {
                stage: {"engine_cycles": term["compute_cycles"] * device_factors.get(stage, 1.0),
                        "memory_bytes": term["net_bytes"], "cycle_period_ns": cycle_period_ns,
                        "query_tokens": stage_shapes[stage]["query_tokens"],
                        "compile_ddr_bandwidth_gbps": stage_compile_bw[stage]}
                for stage, term in ((entry.get("price") or {}).get("stages") or {}).items()}}
        # vpu.py execute()
        vendor = self._vendor_phase_metrics(op)
        if vendor is not None:
            return vendor[0]
        rule_latency = self._rule_latency(op)
        if rule_latency is not None:
            return rule_latency
        if self.vendor_strict and getattr(op, "cost_rule", None) is None:
            raise RuntimeError(f"op{op.op_id}({op.op_type}) 既无厂商周期也无计价规则，vendor 通道禁止回退旧模型")
        metrics = self._static_phase_metrics(op)
```

　　差异是装载多一段、执行多两条路径。装载段把条目折成算子上的规则，档位表里 engine_cycles 存计算周期乘设备对齐系数，memory_bytes 存净字节，设备对齐系数是把分析器周期修正到设备仿真器实测的比值，其余三项与厂商周期落值取法相同，视图与被吸收条目的档位表为空。`_rule_latency` 是 vpu 新增的内部函数：视图返回 0，被吸收算子与无规则算子返回 None 以走原路径，公式按运行时查询长度经 `select_vendor_stage` 选档后返回净字节除以带宽加计算周期除以频率。带宽取 `scheduler.vendor_phase_scaling.ddr_bandwidth_gbs`，缺省为该档编译点带宽，编译点指分析器导出周期时的硬件假设，即 750 MHz 与 121.5 GB/s。`select_vendor_stage` 增加一个可选的表参数；`execute_profile()` 与 `estimate()` 在厂商周期检查之后同样先取规则时延。`vendor_strict` 是 `PIMVPU` 的新属性，默认 False 等价于改动前行为，`_load_vendor_phase` 在分区门禁通过后把它置真。

### 4.7 分区门禁与代价来源账目

　　为解决回退不可见，需要把分区改成四类闭合并登记来源。`gene_sim_scheduler.py` 第 3870 到 3896 行现在允许 non_gml 与域外两类不带条目，第 4228 到 4296 行的两个台账函数只有一个 `non_gml_ops` 计数。该改动对应需求 R3 与 R7，关键代码对比如下：

```python
# 原有（gene_sim_scheduler.py:3870-3871, 3890-3891）
            if op.op_type in _VENDOR_NON_GML_OP_TYPES:
                non_gml += 1
            ...
            if not _in_measured_block(op_id):
                out_of_domain += 1

# 目标
            join = entry.get("join") if isinstance(entry, dict) else None
            if op.op_type in _VENDOR_VIEW_OP_TYPES:
                view += 1
                if not (join in ("view", "absorbed") and not has_evidence):
                    inconsistent.append(f"op{op_id}({op.op_type}) 是视图类算子，须带 join='view' 条目且无档位")
                continue
            ...  # formula 条目的算子计入 formula_ops 后 continue
            # 以下为台账函数的返回值
            "applied_fields": {"vendor_phase_cycles": applied, "cost_rule": len(partition["rule_ops"])},
            "price_source": {"vendor": len(partition["vendor_ops"]), "view": view,
                             "formula": len(formula_ops), "absorbed": absorbed},
```

　　差异是四类互斥闭合。视图类算子必须带 view 条目，被吸收的可以带 absorbed 条目；带 formula 条目的算子归入公式类，不得同时带厂商档位；QUANT 不再豁免，缺条目进入 missing，触发第 3933 到 3949 行的既有报错。`_in_measured_block`、域外计数与台账键 `non_gml_ops` 一并删除，镜像集合 `_VENDOR_NON_GML_OP_TYPES` 改名 `_VENDOR_VIEW_OP_TYPES`。分区返回值新增 `rule_ops`，即带 view、formula、absorbed 条目的算子编号。台账新增 `price_source` 四类计数。主仓 `contracts/vendor_phase.py` 第 686 行的 `verify_phase_results_contract` 是结果包验收，新增一条核对：`price_source` 四类计数为非负整数且之和等于 `coverage.model_operators`。

### 4.8 与厂商设备仿真器对账

　　为让计价正确性由外部真值证明，需要新增对账脚本。该改动对应需求 R5。新增 `scripts/check_vendor_reconciliation.py`，入口参数只有泳道根目录。脚本读泳道的结果目录定位：调优与策略泳道取 `best.json` 的 `paths.sim_dir`，扫描泳道取 `sweep.jsonl` 里唯一成功点的 `sim_dir`。再读结果目录下 `results/` 里的 `run_manifest.json` 与 `summary.json`，从清单的 `resolved_config` 取设备系数记录与带宽参数，从 `vendor_phase_consumption` 取台账与 sidecar 路径。三项核对如表 2，任一项超差退出码为 1。

| 核对项 | 期望值 | 容差 | 数据来源 |
|---|---|---|---|
| 代价来源闭合 | 四类计数之和等于模型算子数 | 相等 | 清单的 price_source 与 coverage |
| 厂商周期对账 | 全部算子 decode 档 engine_cycles 之和乘系数等于 device_cycles 19234242.8 | 2% | sidecar 的 operators 与设备系数记录 |
| 每 token 时间 | 厂商周期折算秒数加公式秒数等于 average_mean_tpot_s | 5% | summary.json 与 sidecar |

表 2　对账脚本的三项核对

　　第三项只对单个计算 DPU、单请求的泳道成立：多层流水把算子分到多个 DPU 后，每 token 时间还含跨级搬运，由链路与并行度决定。清单的 `execution_graph.expanded_shards` 不为 0、完成请求数不为 1，或有效放置里除 0 号主机 VPU 外的计算 DPU 多于一个时跳过该项。

## 五、改动汇总

　　涉及两个仓库。主仓改契约、映射、导出三个模块，新增对账脚本，冻结重放包的快照随导出结果刷新；genesim 改 IR 数据结构、调度器装载与 VPU 执行三个模块。tune 与泳道 yaml 不改，sidecar 内容摘要变化后仿真缓存自然失效。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |
|----------|----------|--------------|----------|--------|
| `contracts/vendor_phase.py` | 修改 | 版本递增为 v3；`JOINS` 与 `OperatorPhaseCost` 扩展；新增 `_check_price`；结果包验收增 price_source 闭合核对 | 主仓校验 | P0 |
| `genesim_bridge/phase_mapping.py` | 修改 | 集合改名去 QUANT；增 `_block_head_quant`、`_rule_entry`、`_formula_rule` 与 `VIEW_PRICE`；删 `_out_of_domain`；增 `allow_formula` | 导出产物 | P0 |
| `scripts/export_phase_costs.py` | 修改 | 增 `--allow-formula`；合并公式条目的各档；缺档检查与摘要打印同步 | 导出命令 | P0 |
| `scripts/run_phase_bench.sh`、`scripts/run_full_pipeline.py`、`tests/data/vendor_phase_gt_v2/replay.sh` | 修改 | 导出命令加 `--allow-formula`；重放脚本补频率参数 | 三处导出入口 | P0 |
| `scripts/check_vendor_reconciliation.py` | 新增 | 表 2 的三项核对 | 验收与报告附录 | P0 |
| `tests/test_phase_mapping.py`、`tests/test_vendor_phase_costs.py`、`tests/test_compare_phase_eval.py`，新增 `tests/test_check_vendor_reconciliation.py` | 修改、新增 | 用例见 7.1 | 主仓回归 | P0 |
| `tests/data/vendor_phase_gt_v2/` 的快照、`SHA256SUMS`、`environment.md` | 修改 | 重生成快照，刷新摘要并补版本记录 | 冻结重放基线 | P0 |
| `genesim/src/ir/model_ir.py` | 修改 | `Operator` 增 `cost_rule`；`select_vendor_stage` 增可选表参数 | IR 与执行 | P0 |
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | 镜像集合改名；分区四类闭合并返回 `rule_ops`；落 `cost_rule`；置 `vendor_strict`；台账与契约镜像同步 | vendor 通道装载 | P0 |
| `genesim/src/vpu/vpu.py` | 修改 | `PIMVPU` 增 `vendor_strict`；三个入口增规则路径；新增 `_rule_latency` | 算子执行 | P0 |
| `genesim/tests/sim/test_vendor_phase.py` | 修改 | 夹具与用例见 7.1 | genesim 回归 | P0 |
| `docs/techdoc-vendor-unmapped-ops-cost-<日期>.md` | 新增 | 实施后的技术说明 | 交付文档 | P1 |

### 5.2 新增/修改的数据结构

　　`OperatorPhaseCost` 新增 `price: Optional[Dict[str, Any]] = None`，None 表示由厂商周期计价或被吸收，语义与改动前一致，旧条目只多出一个值为 null 的键。view 形态为 `{"source": "view", "net_bytes": 0, "evidence": str}`，formula 形态为 `{"source": "formula", "basis": str, "stages": {档位: {"net_bytes": int, "compute_cycles": float, "reference": [phase 键]}}}`。

　　genesim `Operator` 新增 `cost_rule: Optional[Dict[str, Any]] = None`，放在字段末尾，None 表示没有规则，序列化结果与改动前一致；有值时为 `{"source": join 取值, "stages": 档位表}`。

　　coverage 的 `non_gml_ops` 改名 `view_ops`、删除 `out_of_domain_ops`、新增 `formula_ops`。清单台账删除 `non_gml_ops`，`applied_fields` 增 `cost_rule` 计数，新增 `price_source`。

### 5.3 接口变更

　　`map_operators` 与 `build_sidecar` 增加关键字参数 `allow_formula`，默认 False，不传时实测块外的非视图算子进 gaps，导出以非零码退出。导出命令行增 `--allow-formula`。sidecar 的 `schema_version` 变为 `vendor-phase-v3`，新旧版本互读都因版本号不同而报错，两仓须同次合入。

## 六、实施计划

### 6.1 阶段划分与依赖

　　第一阶段改主仓契约与映射并补用例，产出新 sidecar；第二阶段改 genesim 装载与执行并补用例；第三阶段重导 sidecar、重跑泳道、对账与报告，对应需求 R6。三个阶段串行，第二阶段依赖第一阶段的字段名，第三阶段依赖前两阶段合入。

### 6.2 任务拆分与并行化分析

　　任务单元、依赖与回归级别如表 3。写同一文件的单元必须串行，这是并行的唯一硬约束；T6 与 T7 分别写调度器与 VPU，在 T5 之后可并行。

| 单元 | 文件 | 依赖 | 并行组 | 合并点回归 |
|---|---|---|---|---|
| T1 | `contracts/vendor_phase.py`，`tests/test_compare_phase_eval.py` | 无 | A | L0 |
| T2 | `genesim_bridge/phase_mapping.py`，`scripts/export_phase_costs.py`，`tests/test_phase_mapping.py`，`tests/test_vendor_phase_costs.py` | T1 | B | L0 |
| T3 | 三处导出入口，`tests/data/vendor_phase_gt_v2/` 的快照与校验和 | T2 | C | L0 |
| T4 | `scripts/check_vendor_reconciliation.py`，`tests/test_check_vendor_reconciliation.py` | T1 | D | L0 |
| T5 | `genesim/src/ir/model_ir.py` | T1 | E | L0 |
| T6 | `genesim/src/scheduler/gene_sim_scheduler.py` | T5 | F | L1 |
| T7 | `genesim/src/vpu/vpu.py` | T5 | F | L1 |
| T8 | `genesim/tests/sim/test_vendor_phase.py` | T6、T7 | G | L1 |
| T9 | sidecar 重导、42 条泳道重跑、对账、报告重生成 | T3、T4、T8 | H | L2 |

表 3　任务单元、依赖与回归级别

　　依赖与合并顺序按表 3；契约用例与导出用例同在 `tests/test_vendor_phase_costs.py`，全部放在 T2 内改。

### 6.3 每阶段的回归门槛

　　第一阶段每次合并跑 `tests/` 下与本设计相关的四个测试文件，并执行 `bash tests/data/vendor_phase_gt_v2/replay.sh` 到 self-check 通过。第二阶段跑 genesim `./run.sh --test` 与主仓 `python -m pytest tests/ -q -k "not llama2_7b"`，再跑单颗 SMPU 单请求泳道，每 token 时间与逐算子厂商周期之和相差不超过 5%。第三阶段跑 `python -m pytest tests/ -q -k "llama2_7b"`、`python scripts/run_full_pipeline.py --num-stages 4` 与 genesim `./run_all.sh` 确认 pimir 域逐位不变，再重跑全部泳道与报告。

## 七、验证与测试方案

　　验证分三层。单元层锁定契约、映射规则与公式秒数的算术，用合成数据；集成层锁定装载门禁与执行路径，用 genesim 的最小图夹具；端到端层锁定泳道数字与对账，用真实 sidecar 与泳道产物。

### 7.1 单元测试清单

　　主仓 `tests/test_phase_mapping.py` 改 6 例、增 3 例，mini 夹具的 DQ 组上游要先改成块首 `RMSNorm_params_20`。`test_multi_phase_layer_reduces_to_base_label` 的 DQ 相位层断言改到 op 2；`test_dq_group_attributed_to_consumer` 改名 `test_block_head_dq_group_goes_to_quant`，断言 op 2 的 decode engine_cycles 为 40.0、q、k、v 三个 GEMM 回到 100、200、200；`test_semantic_role_join` 断言 gate 为 150.0；`test_non_gml_ops_not_gaps` 改名 `test_view_ops_carry_view_entries`，断言 op 0 与 op 1 的 join 为 view、`coverage.view_ops` 等于 2；`test_unmeasured_op_is_explicit_out_of_domain` 改名 `test_out_of_block_rmsnorm_gets_formula_entry`，断言 op 38 的 join 为 formula、decode 档 compute_cycles 为 25.0、net_bytes 为 1024，gaps 为空；`test_coverage_counts` 断言 mapped_ops 16、view_ops 2、formula_ops 1。新增三例：`test_view_types_outside_block_carry_view_entries` 向 IR 追加五种视图算子并断言条目 join 为 view；`test_formula_requires_allow_flag` 断言 `allow_formula=False` 时 op 38 进 gaps 且原因含 `--allow-formula`；`test_formula_needs_same_signature_reference` 把 op 38 的输入形状改成 `[Tq, 128]` 后断言进 gaps。

　　主仓 `tests/test_vendor_phase_costs.py` 的 `TestSidecarSchema` 增 6 例：`test_view_entry_accepted` 与 `test_formula_entry_accepted` 断言新条目通过校验，`test_view_entry_with_tiers_rejected`、`test_formula_entry_missing_tier_rejected`、`test_formula_reference_dangling_rejected`、`test_formula_without_basis_rejected` 断言四类畸形条目被拒；`TestExportCli` 增 `test_cli_formula_requires_allow_flag`，断言不带开关时退出码为 1，带开关时退出码为 0 且 `coverage.formula_ops` 等于 1。`tests/test_compare_phase_eval.py` 增 `test_new_side_price_source_missing_rejected` 与 `test_new_side_price_source_not_closed_rejected`。`tests/test_check_vendor_reconciliation.py` 用合成产物写 8 例：`test_consistent_lane_passes` 退出码 0，`test_cycle_mismatch_fails` 把 decode 周期总和改动 5%，`test_tpot_mismatch_fails` 把每 token 时间改动 10%，后两例退出码为 1，`test_price_source_not_closed_fails` 让四类计数之和偏离模型算子数，`test_sidecar_digest_mismatch_fails` 篡改清单登记的摘要，`test_multi_shard_lane_skips_tpot_check` 与 `test_multi_stage_lane_skips_tpot_check` 断言分片数不为 0 或计算 DPU 多于一个时跳过第三项，`test_sweep_lane_reconciles_via_sweep_jsonl` 断言没有 best.json 的扫描泳道按单点记录定位结果目录。

　　genesim `tests/sim/test_vendor_phase.py` 的 `_NON_GML_TYPES` 改名 `_VIEW_TYPES` 并去掉 QUANT，`_complete_partition` 同步补 view、formula 与 QUANT 条目。第 1311 行的 `TestVendorStructuralOldChainBilling` 改为 `TestVendorStructuralRuleBilling`，沿用 `_structural_ir` 夹具，写 6 例：`test_view_ops_return_zero_and_counted` 断言 op 4、6、7 执行返回 0.0、台账 `price_source` 的 view 等于 4；`test_view_op_without_entry_rejected` 删 op 4 条目后断言装载报错且信息含 op4；`test_quant_without_entry_is_missing` 断言 QUANT 缺条目时报"没有实测档位"；`test_formula_seconds_follow_bandwidth_and_clock` 给 op 5 写公式条目，计算周期 100、净字节 2048，断言 800 GB/s 下时延等于 2048 除以 800e9 加 100 除以 750e6；`test_bandwidth_change_scales_bytes_term_only` 断言带宽改成 400 后字节项翻倍而计算项不变；`test_op_without_evidence_raises_in_vendor_channel` 断言 `vendor_strict` 为真的 VPU 执行无规则算子时抛出含"禁止回退"的 RuntimeError。`TestVendorPhasePartition` 的 `_full_sidecar` 增 QUANT、view、formula 条目，`test_legal_exemptions_accepted` 改名 `test_closed_partition_accepted`，`test_out_of_domain_entry_rejected` 改为 `test_formula_entry_with_vendor_tiers_rejected`，`test_partition_derived_ledger` 断言 `price_source` 为 vendor 7、view 1、formula 1、absorbed 1。`TestContractParityWithCompiler` 的语料增 view 与 formula 的正例各 1 条、反例 3 条。

### 7.2 集成验证

　　合入后在主仓根目录依次执行：`python scripts/run_phase_bench.sh 1out128` 与 `python scripts/run_phase_bench.sh 1b1`；用编译点带宽的临时配置跑一次单颗 SMPU 泳道；对每条泳道执行 `python scripts/check_vendor_reconciliation.py --lane <泳道根目录>`，预期退出码 0；`bash tests/data/vendor_phase_gt_v2/replay.sh`，预期 self-check 通过；最后跑 pimir 域的 `python scripts/run_full_pipeline.py --num-stages 4` 与 genesim `./run_all.sh`，预期总时延与吞吐逐位不变。

### 7.3 验收标准

　　单颗 SMPU 单请求泳道在编译点带宽下每 token 时间 25.6 毫秒上下 5%，800 GB/s 下 8.1 毫秒上下 5%、首 token 时延 0.1 秒以内；清单 `vendor_phase_consumption` 的 `price_source` 为 vendor 6560、view 259、formula 1、absorbed 32，对账脚本退出码 0；`python -m pytest tests/ -q -k "not llama2_7b"` 不低于 2730 通过且无失败，`python -m pytest tests/ -q -k "llama2_7b"` 48 通过，genesim `./run.sh --test` 全部通过；42 条泳道全部成功或为预期的容量拒绝，报告两级校验零错误。带宽参数改为 400 时公式条目的字节项翻倍、计算项不变，厂商周期的计算分量也不变，作为 R4 的验收。

## 八、对需求文档的修正记录

1. 需求文档初稿的 R1 称厂商 decode 图每层有 8 个量化层、周期 656 到 1411，需按位置挑一层给 QUANT。实测一个 block 内有 37 组量化层共 148 个相位层；与 IR 的 QUANT 对应的是块首 RMSNorm 之后、三个投影之前的 `dynamic_quantization_params_24`，四相位合计 1189 周期，且已拆给三个投影 GEMM。修正为把该组份额整体移给 QUANT，总周期不变。  
2. 需求文档初稿的 R1 称末尾 RMSNORM 采集 lm_head 图 profile 后映射，验收写 stages 带厂商周期。实测本机 lm_head 图产物只有 runtime_files，没有分析器周期。修正为按同型参考公式计价，条目在 `price` 里带计算周期与净字节，stages 为空。  
3. 需求文档初稿的 R1 与逐项验收条件以 `coverage.non_gml_ops` 减少 33 作判据。实测旧账目的 `non_gml_ops` 是 291，含 259 个视图类算子与 32 个 QUANT，加域外 1 个共 292。QUANT 改为厂商周期后该集合只剩视图类算子，键改名 `view_ops`，值为 259；末尾 RMSNORM 计入 `formula_ops`，两类合计 260，比 292 减少 32。需求文档的 33 是算术笔误，已按实测改为 32。  
4. 需求文档初稿的 R4 要求配置快照里旧模型相关参数被标注为未消费。实测 `pim.clock_period_ns` 还被 `gene_sim_scheduler.py` 第 15160 行的归约估算与清单的 `cost_model_timing` 记录读取，不能整体标为未消费。修正为台账 `price_source` 四数之和等于模型算子数，旧模型不再参与算子计价。  
5. 需求文档初稿的 R4 称公式计价部分的时间随带宽按同一比值变化。公式条目的字节项随带宽同比变化、计算项不变，末尾 RMSNORM 的字节项占比不到 5%。验收取字节项同比变化、计算项不变。  
6. 需求文档初稿把 R7 开关位置留给设计决定。设计把开关放在导出命令 `--allow-formula`，不设装载端开关，公式条目只在导出时产生。  
7. 需求文档初稿三称改 `tune/steps.py` 会让泳道缓存失效。设计不改 tune 与泳道 yaml，缓存失效来自 sidecar 内容摘要变化。  
8. 实测 IR 没有 lm_head 的矩阵乘算子，末尾 RMSNORM 之后直接是 MODEL_OUTPUT，厂商 lm_head 图的权重读取不在任何算子的代价里。  

## 九、待确认事项

1. 方案丙重构 IR、按厂商图直接产出逐头张量，本次落选，是否另立项由用户决定。  
2. MEM_COPY 已裁决取零并登记证据，与保守按 20 纳秒计每 token 相差不超过 0.6 微秒。  
3. lm_head 矩阵乘不在 IR 里导致的代价缺失，是否纳入下一轮范围。  
4. 换模型时出现既无厂商层、又无同型参考的非视图算子，本次仍报错并进 gaps，算力项假设的录入入口是否另立需求。  
5. 对账容差取周期数 2%、泳道时间 5%，依据是层间重叠，若甲方要求更严需重标设备系数。  
6. 重跑后报告的版本日期与命名，建议沿用 2026-12-08。  

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |
|---|---|---|
| phase 域 | 用厂商工具链给出的逐相位周期数给算子计价的评测路线 | 一 |
| 相位 | 厂商编译器把一个算子的执行切成的阶段，每阶段有实测周期 | 一 |
| GS 编译器、L2A 分析器 | 厂商的图编译器与周期分析工具 | 一 |
| 设备对齐系数 | 把分析器估算周期修正到设备仿真器实测周期的比值，decode 0.576、prefill 3.114 | 一 |
| pimir 域 | 用 FlagTree 算子编译产物加 genesim 自建代价模型的另一条评测路线 | 一 |
| 旧模型 | genesim 自带的算子代价模型，按内核轨迹与逐元素周期表在 750 MHz 下算时间 | 一 |
| IR | genesim 的模型算子表，文件名 `refined.ir` | 二 |
| sidecar | 导出给 genesim 的厂商相位代价档案，文件形如 `llama2_7b_vendor_phase_in256_pp1.json` | 一 |
| join | sidecar 条目里记录算子如何对到厂商层的字段 | 二 |
| OperatorPhaseCost | sidecar 里一个算子的映射条目 | 二 |
| coverage | sidecar 里记录映射覆盖情况的统计 | 二 |
| gaps | coverage 里的映射失败清单，非空即导出失败 | 二 |
| 档位 | decode 与 prefill 两个编译形状 | 二 |
| gml | 厂商图的文本文件 | 四 |
| DQ 组 | 厂商图里一次动态量化的四个相位层 | 四 |
| 视图算子 | 只改张量形状或切分方式、不搬数据的算子 | 二 |
| 净搬运字节 | 算子真实搬动的字节减去相邻厂商层已计入的字节 | 一 |
| 门禁 | 不满足条件时直接报错而不是悄悄继续的检查 | 二 |
| 台账 | 写进 run_manifest 的 vendor 相位消费统计 | 二 |
| 对账 | 把模拟器周期总数与厂商设备仿真器的计数逐项比对 | 一 |
| 编译点 | 厂商分析器导出周期时的硬件假设，750 MHz、121.5 GB/s | 四 |
| 泳道 | 一条独立配置的评测运行 | 一 |

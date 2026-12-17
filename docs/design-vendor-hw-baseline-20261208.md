# 技术设计文档：CEVA 硬件评测基准修正与 32 核流水实验
> 文档编号：design-vendor-hw-baseline-20261208  
> 创建日期：2026-12-08  
> 关联需求文档：docs/request-vendor-hw-baseline-20261208.md  
> 关联项目：flagos-pim-compiler、genesim、ceva-perf-ana、ceva-single-dpu-perf  

**速览**
　　厂商指出上一版报告的主频、算力峰值、片内带宽和量化位宽写错了：主频应为 750 MHz，整数峰值是 49.152 TOPS，片内带宽是 0.8 TB/s，激活和 KV 都应按 8 位整数。这次把这些数字收拢成一份硬件基准，代码、两个报告生成 skill 和报告都从这份基准取数，旧值再出现就报错。另加一个固定 32 颗芯片、流水级数为 2、4、8 的实验，回答流水深度与芯片数量混在一起的问题。

## 一、设计概述

### 1.1 需求背景回顾

　　需求文档指出，项目已在 Llama 2 7B 上完成多轮 CEVA 性能瓶颈分析，厂商在复核两份报告后提出四类问题：主频 1250 MHz 应为 750 MHz；8192 个乘加单元属于 8 位整数网格而不是 16 位浮点网格，当前四 Engine 配置的整数峰值是 49.152 TOPS、浮点峰值是 12.288 TFLOPS；单颗 SMPU 片内带宽是 0.8 TB/s 而不是 2 TB/s；量化应按权重 INT4、激活 INT8、KV INT8 计算。厂商还要求在硬件基准修正后，测量固定 32 颗芯片、不同流水级数下的性能。

　　`docs/request-vendor-hw-baseline-20261208.md` 的 R1 至 R6 把这四类问题拆成主频统一、峰值与带宽统一、W4A8 与 KV INT8 贯通、32 核流水实验、两个 skill 与模板同步、数据重跑与报告更新六个功能点。本文按这六个功能点给出可落地的字段、函数、文件与验证方案。

### 1.2 设计目标

　　设计目标是让同一颗 SMPU 的主频、峰值、片内带宽和量化位宽在硬件配置档案、厂商相位代价表、模拟器、报告脚本、两个报告生成 skill 与两份报告之间只有一份定义。所有报告数字由这份定义和厂商原始产物推导，旧值 1250 MHz、81.9、2 TB/s、FP16 KV 在生成端或消费端被显式拒绝。32 核实验在同一芯片数下比较 2、4、8 级流水，报告能分开回答流水深度与芯片数量的影响。

### 1.3 设计范围

- 包含范围：CEVA 硬件基准字段与派生公式、主频与激活位宽的生成端和消费端校验、KV INT8 的容量与 roofline 核算、32 核三份泳道配置与编排、两个 skill 的参考文件与模板单元格、重跑顺序与报告更新。  
- 不包含范围：编译器数值链路与模型数学、1e 单 Engine 分析的既有行为、厂商 GS 工具链内部算法、并行任务 `docs/design-vendor-unmapped-ops-cost-20261208.md` 的未映射算子计价改造。  

## 二、现状基线

　　当前链路已经能把厂商 GS 编译器与 L2A 分析器的逐层周期和字节导入模拟器，再由模拟器按相位累加时延，但硬件数字分散在厂商配置、硬件配置档案、模拟器配置、相位代价表、报告脚本和报告模板六处，彼此没有一致性约束。厂商相位代价表由 `genesim_bridge/vendor_phase_costs.py` 的 `collect_phase_costs()` 从 M1 配置生成，`_hardware_context()` 把 `configuration.frequency` 换算成 `cycle_period_ns`；模拟器 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_load_vendor_phase()` 把逐算子周期写进 `Operator.vendor_phase_cycles`；执行时 `genesim/src/vpu/vpu.py` 的 `_vendor_phase_metrics()` 用代价表自带的 `cycle_period_ns` 乘以周期数得到时延。这条链路目前不检查代价表频率是否等于产品主频，也不区分代价表的激活位宽与编译器的元素宽度。

　　现状的关键数字与位置如下表所示，表中同时给出问题。

| 项目 | 当前值 | 位置 | 问题 |  
|---|---|---|---|  
| 厂商编译点频率 | 1250 MHz | `env/gc_w13/python/naive_runner/cnnha_upd_b.cfg:15`、`env/gc_w13/L2A/hw_cfg/l2a_2m/cnnha.cfg:15` | 厂商确认是配置错误，产品为 750 MHz |  
| 相位代价表周期 | 0.8 ns | `genesim/models/llama2_7b_vendor_phase_in256_pp32.json` 的 `provenance.configuration.cycle_period_ns` | 与产品 750 MHz 的 1.3333 ns 不一致 |  
| 档案编译点证据 | 1250 MHz | `contracts/profiles/ceva_64core_4e.json:417` | 与同一文件第 235 行的 `pim.clock_period_ns=1.3333` 并存 |  
| 模拟器编译点证据 | 1250 MHz | `genesim/conf/ceva_64core_4e.yaml:301` | 与第 339 行的 1.3333 ns 并存 |  
| 乘加网格含义 | 8192 标成 FP16 | `contracts/profiles/ceva_64core_4e.json:241-246` | TDF 的 8192 是每 Engine 的 INT8 乘加，FP16 每 Engine 是 2048 |  
| 权重位宽证据 | `weight_bit_count=8` 说成 W4A8 一致 | `contracts/profiles/ceva_64core_4e.json:452-458` | 线性层逐层字节实测 4 位，lm_head 8 位，全局键不能当权重位宽 |  
| 激活位宽 | 代价表 `float16`、2 字节每元素 | 相位代价表 `staged_profiles.shape.dtype` | 报告写成 8 位激活，实际是 W4A16 |  
| 片内带宽 | 2 TB/s | 报告模板表 1、`scripts/dimm_roofline_sweep.py:12` | 客户确认是 0.8 TB/s |  
| KV 位宽 | 512 KiB 每 token | 报告第 3 章、`scripts/dimm_roofline_sweep.py:56` | 厂商确认 KV 也按 INT8，应为 256 KiB 每 token |  
| 32 核流水配置 | 只有 `num_dpus=pp` 的纯流水 | `examples/tune/phase_bench_strategy_pp2.yaml` 等 | 没有固定 32 核、只变流水级数的配置 |  

　　核心代码如下所示。`_vendor_phase_metrics()` 的第 659 至 716 行用代价表自带的周期换算时延，`_validate_vendor_phase_run_domain()` 的第 3412 至 3430 行明确不比较频率，`CevaProfile` 只记录 Engine 数、目标名和本地内存，`dimm_roofline_sweep.py` 的基准档是 32 TB/s 与 1024 FP8 TFLOPS。

```python
# genesim/src/vpu/vpu.py:665-671（现状：用代价表周期换算）
total_cycles = float(entry["engine_cycles"])
latency = total_cycles * float(entry["cycle_period_ns"]) * 1e-9
```

```python
# genesim/src/scheduler/gene_sim_scheduler.py:3412-3420（现状：频率不做比较）
"""... GS 1250 MHz 与产品 750 MHz 是既定分域（vendor 周期用
sidecar 自带 cycle_period_ns 换算），此处不做频率比较。..."""
```

```python
# contracts/hardware_profile.py:79-92（现状：CEVA 字段不含乘加网格与位宽）
@dataclass(frozen=True)
class CevaProfile:
    engines_per_core: int
    target_name: str
    local_memory_bytes: int
```

```python
# scripts/dimm_roofline_sweep.py:34-37（现状：2 TB/s 目标档）
BASE = {"host_gbs": 51.2, "internal_tbs": 32.0, "fp8_tflops": 1024.0}
```

## 三、总体设计

### 3.1 总体设计概述

　　要解决的问题是同一硬件事实在六个位置各有各的写法，而且没有校验。技术路线是把“原始量”和“派生量”分开：硬件配置档案只记录可以从厂商 TDF 与客户条件直接核对的原始量，即每 Engine 的 INT8 乘加数、每 Engine 的 FP16 乘加数、Engine 数、时钟周期、片内带宽、激活位宽与 KV 位宽；峰值算力由 `HardwareProfile` 的派生属性按统一公式计算，报告脚本只读派生属性，不再各自写绝对值。这样 TDF 或客户条件变化时只改原始量，公式和引用点不动。

　　对于问题一，采用“单一起点加双端门禁”的方法：`CevaProfile` 新增原始量字段，生成端 `collect_phase_costs()` 在读取 M1 时校验频率等于期望值，消费端 `_validate_vendor_phase_run_domain()` 在装载代价表时校验 `1e3 / hardware.frequency_mhz` 等于 `pim.clock_period_ns`、代价表 dtype 的字节数等于 `ceva.activation_bits / 8`。对于问题二，采用派生属性 `fp16_peak_tflops`、`int8_peak_tops`、`int4_peak_tops`、`fp8_peak_tflops`，所有脚本从这些属性取数。对于问题三，采用 KV 8 位核算开关，在容量表与 roofline 里只缩放 KV 字节，不改编译器 KV 张量的数值类型。对于问题四，采用三份固定 32 核、流水级数 2、4、8 的泳道配置，复用既有放置与代价表导出流程。对于问题五，两个 skill 各放一份同内容的基准文件，模板单元格直接改值。对于问题六，按“改配置、重编、重导、重标、重跑、重写报告”的顺序执行。

　　设计前比较过三套形态。方案一是在 `CevaProfile` 直接写绝对峰值字段 `fp16_tflops`、`int8_tops`、`int4_tops`、`fp8_tflops` 和 `on_die_bandwidth_gbs`，报告直接读；优点是实现最快，缺点是 TDF 变化时要手工改五处，公式不可审计，且与 `engines_per_core`、`multipliers` 重复。方案二是只写原始量、峰值由派生属性计算；优点是一处定义、公式可复算，缺点是要改 `CevaProfile` 字段、JSON 与测试。方案三是不改代码，只在两个 skill 的基准文件里写死新值；优点是改动最小，缺点是代码与报告会继续漂移，无法用测试验收。本文采用方案二，方案一作为后续需要绝对字段时的兼容入口，方案三不采用。

　　数据流如下图所示，图中标出新增与修改的位置。

```text
厂商 TDF（32K INT8 / 8K FP16 每 SMPU）
        │
        ▼
CevaProfile 原始量（int8_macs_per_engine、fp16_macs_per_engine、
                   engines_per_core、activation_bits、kv_bits、
                   on_die_bandwidth_gbs）        ← 新增字段
        │
        ├── HardwareProfile 派生属性（fp16_peak_tflops、int8_peak_tops、
        │   int4_peak_tops、fp8_peak_tflops）     ← 新增属性
        │        ├── 报告脚本：tokens_target_roofline、dimm_roofline_sweep
        │        └── 两个 skill 的基准文件与模板
        │
        └── genesim_overrides 下发 ceva.*，供调度器校验
                 │
厂商 M1（frequency、cycle_period_ns、engine_count）
        │
        ▼
相位代价表（逐层周期与字节）  ← 生成端校验 750
        │
        ▼
_load_vendor_phase / _validate_vendor_phase_run_domain  ← 消费端校验频率与激活位宽
        │
        ▼
_vendor_phase_metrics（按代价表周期换算时延，公式不变）
```

### 3.2 与现有逻辑的衔接

　　现有入口分为两段。第一段是静态输入，`scripts/export_phase_costs.py` 调用 `genesim_bridge/vendor_phase_costs.py` 的 `collect_phase_costs()` 读取 M1 配置与逐层数据，生成相位代价表 JSON；第二段是运行，`genesim/src/scheduler/gene_sim_scheduler.py` 的 `_load_vendor_phase()` 装载代价表并按算子落值，`genesim/src/vpu/vpu.py` 的 `_vendor_phase_metrics()` 在执行时取时延。设计在这两段各加一个检查点，不改变现有的数据流与执行顺序。

　　第一处检查点放在 `collect_phase_costs()` 读取 `configuration` 之后、生成 `hardware_context` 之前，由 `_hardware_context()` 接收期望频率并比较。第二处检查点放在 `_load_vendor_phase()` 调用 `_validate_vendor_phase_run_domain()` 时，用本次运行的 `pim.clock_period_ns` 与 `ceva.activation_bits` 比较代价表的频率与 dtype。调用示例如下，`export_phase_costs.py` 新增 `--expected-frequency-mhz` 参数，`_load_vendor_phase()` 的调用位置不变。

```python
# scripts/export_phase_costs.py（目标：生成端传期望频率）
collect_phase_costs(..., expected_frequency_mhz=args.expected_frequency_mhz)
```

```python
# genesim/src/scheduler/gene_sim_scheduler.py（目标：消费端校验）
self._validate_vendor_phase_run_domain(sidecar, path)
```

### 3.3 模块划分与职责边界

　　本设计涉及五个部分。`contracts/hardware_profile.py` 负责原始量、派生峰值与字段校验，是唯一公式来源。`contracts/profiles/*.json` 与 `genesim/conf/*.yaml` 负责把原始量写成可读的配置，是运行时的输入。`genesim_bridge/vendor_phase_costs.py` 与 `genesim/src/scheduler/gene_sim_scheduler.py` 负责生成端与消费端的两道门禁。`scripts/` 下的 roofline、DIMM 扫描与容量表负责按派生值出数。两个 skill 与模板负责把同一组值写进报告，不参与运行。

　　职责边界上，峰值公式只在 `HardwareProfile` 里实现一次，脚本与 skill 不各自写公式；频率与激活位宽的校验只在生成端与消费端各实现一次，脚本不重复校验；KV 8 位只在容量核算与 roofline 里缩放，编译器 KV 张量仍按 FP16，避免改变数值链路。容易重叠的是“峰值”和“容量”：报告脚本需要峰值，容量表需要 KV 字节，两者都从 `HardwareProfile` 与 `phase_capacity_table.py` 的 `--kv-bits` 取，不在报告正文手算。

## 四、模块详细设计

　　本节按六个功能点展开，先写硬件基准字段与派生公式，再写生成端与消费端门禁，随后写 KV 8 位核算、32 核实验、skill 与模板同步、重跑顺序。每个功能点给出问题、现状、目标代码位置与关键差异。

### 4.1 硬件基准字段与派生峰值

　　为解决峰值写法分散的问题，需要修改 `contracts/hardware_profile.py` 的 `CevaProfile`。它现在只记录 `engines_per_core`、`target_name`、`local_memory_bytes`，没有乘加网格与位宽。新增字段 `int8_macs_per_engine`、`fp16_macs_per_engine`、`on_die_bandwidth_gbs`、`activation_bits`、`kv_bits`，默认值分别为 8192、2048、800.0、16、16。乘加与带宽默认值取当前四 Engine 配置的 TDF 值；`activation_bits` 与 `kv_bits` 默认 16，是为了让旧 JSON 不带这两个键时仍按 16 位激活与 16 位 KV 校验，保持改动前行为。新 JSON 必须显式写出这些键并在 `parameter_sources` 登记来源，当前四 Engine 配置写 8。`multipliers` 字段保持 8192 不变，它继续表示旧 pimir 链路每 PU 的乘加网格，不参与新报告峰值，避免改变非厂商路径的数值。

　　派生峰值放在 `HardwareProfile` 上，因为公式需要 `clock_period_ns`。`fp16_peak_tflops` 等于 `fp16_macs_per_engine` 乘 `engines_per_core` 乘 2 乘 `1e3 / clock_period_ns` 除 1e12；`int8_peak_tops` 用 `int8_macs_per_engine` 同理；`int4_peak_tops` 等于 4 乘 `int8_peak_tops`；`fp8_peak_tflops` 等于 `int8_peak_tops`。四倍与一倍的倍率是工程假设，写成模块常量 `INT4_PER_INT8 = 4` 与 `FP8_PER_INT8 = 1`，并在 `parameter_sources` 说明待厂商确认。`int4_peak_tops` 与 `fp8_peak_tflops` 只用于报告附录与设计目标对照，`tokens_target_roofline.py` 的核数条件仍用 FP16 与 INT8 两个已确认峰值，不依赖 4 倍与 1 倍假设。对应需求 R2，代码位于 `contracts/hardware_profile.py:79` 与 `:95`。

关键代码对比如下：

```python
# 原有
@dataclass(frozen=True)
class CevaProfile:
    engines_per_core: int
    target_name: str
    local_memory_bytes: int

# 目标
@dataclass(frozen=True)
class CevaProfile:
    engines_per_core: int
    target_name: str
    local_memory_bytes: int
    int8_macs_per_engine: int = 8192
    fp16_macs_per_engine: int = 2048
    on_die_bandwidth_gbs: float = 800.0
    activation_bits: int = 16
    kv_bits: int = 16

    @property
    def int8_macs_per_smpu(self) -> int:
        return self.int8_macs_per_engine * self.engines_per_core

    @property
    def fp16_macs_per_smpu(self) -> int:
        return self.fp16_macs_per_engine * self.engines_per_core
```

差异在新增字段与两个派生属性：`int8_macs_per_smpu` 为 32768，`fp16_macs_per_smpu` 为 8192；`multipliers` 不动，旧路径仍按 8192 计算；激活与 KV 位宽默认 16，旧档案按原行为校验。`to_json()` 要输出新字段，`build_profile()` 的未知键校验会自动接受它们，`_validate_ceva()` 要检查 `int8_macs_per_engine` 与 `fp16_macs_per_engine` 为正整数、`activation_bits` 与 `kv_bits` 在 `{4, 8, 16}` 内、`on_die_bandwidth_gbs` 为正数。`_COMPILE_FIELDS` 不包含 `ceva`，所以新字段不改变编译摘要，只改变 `profile_sha256` 与运行时配置。

### 4.2 主频与激活位宽的双端门禁

　　为解决相位代价表继续使用 0.8 ns 或 16 位激活的问题，需要同时改生成端与消费端。生成端 `genesim_bridge/vendor_phase_costs.py` 的 `_hardware_context()` 当前直接从 `configuration["frequency"]` 取频率，没有任何期望值比较；消费端 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_validate_vendor_phase_run_domain()` 当前只校验 Engine 数与 `pim.compile.bytes_per_element`，不校验频率，也不区分激活位宽。两处都要改，只改一处会留下绕过路径。

　　生成端的 `_hardware_context()` 增加可选参数 `expected_frequency_mhz`，`collect_phase_costs()` 把它透传，`scripts/export_phase_costs.py` 新增 `--expected-frequency-mhz` 参数并在调用时传入 750。之所以放在这里，是因为 M1 是代价表的唯一频率来源，早失败比在模拟器装载时失败更容易定位。消费端的 `_validate_vendor_phase_run_domain()` 增加两段判断：第一段用 `1e3 / hardware["frequency_mhz"]` 与 `self.config.get("pim.clock_period_ns")` 比较，容差 1e-6；第二段用 `self.config.get("ceva.activation_bits", 16) // 8` 替代原来的 `element_bytes` 做 dtype 字节比较。对应需求 R1 与 R3，代码位于 `genesim_bridge/vendor_phase_costs.py:248` 与 `genesim/src/scheduler/gene_sim_scheduler.py:3412`。

关键代码对比如下：

```python
# 原有（消费端只按编译器元素宽度校验 dtype，不校验频率）
element_bytes = self.config.get("pim.compile.bytes_per_element")
...
if dtype_bytes != element_bytes:
    raise RuntimeError(...)

# 目标（频率与厂商激活位宽分开校验）
period_ns = 1e3 / float(hardware["frequency_mhz"])
clock_ns = float(self.config.get("pim.clock_period_ns"))
if abs(period_ns - clock_ns) > 1e-6:
    raise RuntimeError(
        f"vendor phase sidecar {path.name} 的编译周期 {period_ns} ns 与本次"
        f"运行时钟 {clock_ns} ns 不一致：请按产品主频重新导出。")
activation_bytes = int(self.config.get("ceva.activation_bits", 16)) // 8
...
if dtype_bytes != activation_bytes:
    raise RuntimeError(
        f"vendor phase sidecar {path.name} 的 {stage} 档精度 "
        f"{shape.get('dtype')!r}（{dtype_bytes} 字节/元素）与本次运行的"
        f"ceva.activation_bits={activation_bytes * 8} 不一致。")
```

差异有两处：频率从“不比较”变成“必须等于产品时钟”，激活位宽从“等于编译器元素宽度”变成“等于厂商激活位宽”。`pim.compile.bytes_per_element` 仍为 2，继续服务编译器数值链路与 `tune/calibration.py` 的元素宽度检查，不被 W4A8 影响。

　　主频改动还会使 `vendor_device_factors` 失效，因为两份系数记录绑定了 1250 MHz 的 M1 摘要与设备计数。`_vendor_device_factors()` 现有校验会拒绝旧记录，这是预期行为，不需要改代码；设计上把“重新推导 decode 与 prefill 系数”放进重跑阶段，用 750 MHz 设备仿真计数除以新的分析器周期。

### 4.3 KV INT8 的容量与 roofline 核算

　　为解决容量表与 roofline 仍按 16 位 KV 计算的问题，需要修改 `scripts/phase_capacity_table.py`、`genesim_bridge/placement_export.py` 的 `validate_tensor_pu_capacity()`、`memory/mem_planner.py` 的 `tensor_pu_usage()`、`scripts/dimm_roofline_sweep.py` 与 `scripts/tokens_target_roofline.py`。编译器内存规划仍按 FP16 生成 KV 张量，只有容量核算与 roofline 按 KV 8 位缩放，不改数值链路。

　　容量侧新增 `--kv-bits` 参数，默认 16 以保持旧行为，新报告传 8。`tensor_pu_usage()` 增加 `kv_bits: int = 16`，在汇总逐请求字节时对 `tensor_key.startswith("kv:")` 的分配乘 `kv_bits / 16`；`validate_tensor_pu_capacity()` 同样增加 `kv_bits`，用缩放后的请求字节与 `profile.tensor_pu_memory_bytes` 比较。`phase_capacity_table.py` 把 `args.kv_bits` 传给这两个函数，并在表头标注“KV 8 位”。对应需求 R3，代码位于 `memory/mem_planner.py:580`、`genesim_bridge/placement_export.py:993` 与 `scripts/phase_capacity_table.py:80`。

关键代码对比如下：

```python
# 原有（KV 请求字节不缩放）
usage = tensor_pu_usage(allocations, profile.tensors_per_cluster,
                        concurrency=concurrency)
if stats["total_bytes"] > profile.tensor_pu_memory_bytes:
    raise ValueError(...)

# 目标（只缩放 KV 分配的请求字节）
usage = tensor_pu_usage(allocations, profile.tensors_per_cluster,
                        concurrency=concurrency, kv_bits=kv_bits)
if stats["total_bytes"] > profile.tensor_pu_memory_bytes:
    raise ValueError(...)
```

差异只在 KV 分配的请求字节：`tensor_key` 以 `kv:` 开头的分配从 16 位折算到 8 位，权重、内核 tile 与激活不变；默认 16 位时结果与改动前逐字节一致。

　　roofline 侧，`scripts/dimm_roofline_sweep.py` 把 `BASE.internal_tbs` 从 32 改成 12.8，`BASE.fp8_tflops` 从 1024 改成 786.432，`kv_bytes` 末尾乘数从 2 改成 1，`pre_bytes` 里的 KV 项从 2 改成 1，`INTERNAL_LEVELS` 改为 `(3.2, 6.4, 12.8, 25.6, 51.2, 102.4)`，`FP8_LEVELS` 以 786.432 为基准按 0.25 到 8 倍取六档，输出表头加一句“设计变量为假设值，不是当前器件规格”。`FP16_PER_FP8=0.25` 保持，因为 49.152 乘 0.25 等于 12.288，与新峰值一致。`scripts/tokens_target_roofline.py` 把单一 `bytes_per_element` 拆成 `linear_bits`、`lm_head_bits`、`activation_bits`、`kv_bits` 四个参数，权重按线性层参数与 lm_head 参数分别乘位宽，KV 按 `kv_bits / 8` 乘每 token 元素数，TP 归约字节按激活位宽折算；第 224 行的帮助文字由 202.5 改成 121.5。新增的位宽参数默认 `None`，未显式传入时回退到 `bytes_per_element`，旧调用行为不变。对应需求 R2 与 R3，代码位于 `scripts/dimm_roofline_sweep.py:34` 与 `scripts/tokens_target_roofline.py:78`。

关键代码对比如下：

```python
# 原有（单一元素宽度同时表示权重、KV 与激活）
weights = params * bytes_per_element
kv_per_token = 2 * kv_heads * head_dim * bytes_per_element * layers

# 目标（按部署位宽分开）
weights = (linear_params * linear_bits + lm_head_params * lm_head_bits) / 8
kv_per_token = 2 * kv_heads * head_dim * (kv_bits / 8) * layers
allreduce_bytes = concurrency * layers * 2 * hidden * (activation_bits / 8) * 2
```

差异在三个字节计算：权重不再用统一元素宽度，KV 用 8 位，TP 归约用激活位宽。`model_param_count()` 需要新增一个返回线性层参数与 lm_head 参数的拆分函数，旧调用保持返回总参数量。

### 4.4 32 核流水实验

　　为解决流水深度与芯片数量混在一起的问题，需要新增三份配置并扩展 `scripts/run_phase_bench.sh` 的策略分支。`graph/strategy.py` 的 `llama_strategy()` 已支持 `num_dpus=32`、`num_stages=2、4、8`，张量并行宽度 16、8、4 都是 2 的幂且能整除隐藏维与中间维，不需要改策略算法。缺的是配置、代价表命名与编排。

　　三份配置命名为 `phase_bench_32c_tp16_pp2.yaml`、`phase_bench_32c_tp8_pp4.yaml`、`phase_bench_32c_tp4_pp8.yaml`，都使用 `contracts/profiles/ceva_64core_4e.json`、`phase_bench_64r_in128_pad256_out64.json` 轨迹与 `weight_residency`。`run_phase_bench.sh` 的 `run_strategy` 增加 `32c2`、`32c4`、`32c8` 三个分支，分别指向配置、输出目录与独立的 `sidecar_name`；代价表按 `tp16_pp2`、`tp8_pp4`、`tp4_pp8` 命名，按新放置逐策略重导，并在 `STAGE_TASKS` 增加 `[strategy32c]="strategy:32c2 strategy:32c4 strategy:32c8"`。对应需求 R4，代码位于 `scripts/run_phase_bench.sh:30` 与 `examples/tune/`。

关键代码对比如下：

```bash
# 原有（只有纯流水分支，num_dpus 等于流水级数）
*) pp="$1"; config="phase_bench_strategy_pp${pp}.yaml"
   root="test-results/ceva-phase-bench/strategy-pp${pp}";;

# 目标（32 核固定，流水级数 2/4/8）
32c2) pp="32c2"; config="phase_bench_32c_tp16_pp2.yaml"
      root="test-results/ceva-phase-bench/strategy-32c-tp16-pp2"
      sidecar_name="tp16_pp2";;
32c4) pp="32c4"; config="phase_bench_32c_tp8_pp4.yaml"
      root="test-results/ceva-phase-bench/strategy-32c-tp8-pp4"
      sidecar_name="tp8_pp4";;
32c8) pp="32c8"; config="phase_bench_32c_tp4_pp8.yaml"
      root="test-results/ceva-phase-bench/strategy-32c-tp4-pp8"
      sidecar_name="tp4_pp8";;

# 代价表名不再由 pp 直接拼；tp2c 的既有分支保留
if [[ -n "${sidecar_name:-}" ]]; then
    sidecar="${gs}/models/llama2_7b_vendor_phase_in256_${sidecar_name}.json"
elif [[ "$pp" == "tp2c" ]]; then
    sidecar="${gs}/models/llama2_7b_vendor_phase_in256_${pp}.json"
else
    sidecar="${gs}/models/llama2_7b_vendor_phase_in256_pp${pp}.json"
fi
```

差异在 `num_dpus` 固定 32，`num_stages` 取 2、4、8，`tp_width` 分别为 16、8、4；输出目录与代价表名带上 `32c` 与 `tp` 前缀，避免与纯流水 `strategy-pp2` 混淆；`run_strategy` 的 `local` 声明补 `sidecar_name=""`，新增分支放在 `*)` 之前，`tp2c` 的既有分支保留。容量上先用 `phase_capacity_table.py --num-dpus 32 --num-stages 2 4 8 --kv-bits 8` 核算；该脚本现在的 `--pp` 同时表示 DPU 数与流水级数，只能算纯流水，需要把 `--pp` 改为可选，增加 `--num-dpus`（默认取 `--pp`）与 `--num-stages`（默认取 `--pp`）。确认 B=64 下三档都通过 8 GB 门禁。

### 4.5 两个 skill 与模板同步

　　为解决报告生成入口仍带旧值的问题，需要改两个 skill 的参考文件、配置与模板。`ceva-perf-ana` 的阶段 0 与阶段 5、`ceva-single-dpu-perf` 的阶段 1 与阶段 6 都要读同一份基准文件；模板 docx 的相关单元格直接改值，避免成稿时再抄旧值。

　　基准文件放在 `ceva-perf-ana/references/smpu-hardware-baseline.md` 与 `ceva-single-dpu-perf/references/smpu-hardware-baseline.md`，内容一致，记录每 SMPU 的 32K INT8 与 8K FP16 乘加、FP16 12.288 TFLOPS、INT8 49.152 TOPS、INT4 196.608 TOPS、FP8 49.152 TFLOPS、片内 0.8 TB/s、编译点 121.5 GB/s、激活与 KV INT8、per-tensor scale 默认值，以及旧值清单。`ceva-perf-ana/references/template-map.md` 的 2.1 节改为按基准文件必改，全文同步清单加入硬件标准一行；`references/experiments.md` 的第 10 条 `--per-core-bandwidth-gbs` 从 202.5 改 121.5，并在 GC 编译步骤加 750 MHz 前置检查。`ceva-single-dpu-perf` 的 `config.toml` 与 `config.example.toml` 的 `quant` 改成“INT4权重，INT8激活与KV”。

　　模板 docx 的单元格用 python-docx 的 `set_text()` 改，保留第一个 run 的格式。`面向CEVA的模拟器性能瓶颈分析报告-20261204.docx` 表 1 的单颗 SMPU 行分两列改：项目给定列由“8 GB；2 TB/s 片内；51.2 GB/s 主机；64 FP8 TFLOPS”改成“8 GB；0.8 TB/s 片内；4 Engine × 8192 INT8 MAC；750 MHz；FP16 12.288 TFLOPS、INT8 49.152 TOPS”，本报告评测条件列保留“800 GB/s 片内折算、Host↔SMPU 0.27/0.12 GB/s 查表峰值、FP16 12.288 TFLOPS/INT8 49.152 TOPS”；DIMM 与整机目标行若保留 32/128 TB/s、1024/4096 FP8 TFLOPS 与 51.2 GB/s 主机，统一标成 1 GHz 设计目标，若改按当前器件折算则写 12.8/51.2 TB/s、786.432/3145.728 FP8 TFLOPS，主机口用 0.27/0.12 GB/s 查表峰值；`单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204-new.docx` 表 2 的计算行由“4 Engine × 8192 FP16 MAC/Engine，编译点1250 MHz，FP16峰值81.9 TFLOPS”改成“4 Engine × 8192 INT8 MAC/Engine，750 MHz，FP16 12.288 TFLOPS、INT8 49.152 TOPS”，访问路径行的 202.5 改 121.5、片内 800 GB/s 改 0.8 TB/s；表 1 的模型与精度行由“FP16 KV；线性算子与注意力按 FP16 计算”改成“激活与 KV INT8；线性算子与注意力按 INT8 计算”；对照平台 RK1828 是 INT4 权重、FP16 激活，与本报告 INT4 权重、INT8 激活与 KV 跨量化，写作规则要求不再写“同形正面对照”。对应需求 R5，代码位于两个 skill 的 `references/` 与 `xinfangzhou-resource/` 的两份模板。本轮分析已先行创建两个基准文件、修改两个 SKILL.md 与 `config*.toml` 的 `quant` 默认值；正式实施时核对并纳入 5.1 清单，模板 docx 仍待修正。

### 4.6 重跑与报告更新

　　为解决旧代价表与旧系数被继续使用的问题，需要按固定顺序重跑。`scripts/run_phase_bench.sh` 的基线阶段会读取新代价表；`_vendor_device_factors()` 会拒绝旧系数；`test-results/ceva-phase-bench/` 的 40 条旧泳道结果不能与新配置混用。重跑顺序是：先在厂商工作区把 `frequencyOfNPM` 改成 750，按 W4A8 重编 prefill 与 decode 图；再用新 M1 导出全部策略的代价表；然后用 750 MHz 设备仿真重新推导两个设备对齐系数并回填档案与泳道配置；随后重跑 40 条泳道、B=32 一条与 32 核三条泳道；KV INT8 后 pp1 的 B=32 从预期被拒变为可跑，`run_phase_bench.sh` 的 `all` 说明与排除清单只保留 B=64，B=32 纳入主跑或单独阶段；最后用聚合产物重写两份报告，旧报告保留为历史版本。

　　报告侧只改生成器与模板，不直接改旧 docx。新版报告在第 5.2 节说明主频、峰值、带宽、精度四项的修正，附录参数表按新基准列 121.5 GB/s、750 MHz、INT4 196.608 的假设与 FP8 49.152 的假设。对应需求 R6，代码位于 `scripts/run_phase_bench.sh`、`scripts/harvest_phase_results.py`、`scripts/aggregate_ceva_bench.py` 与两个 skill 的成稿流程。

## 五、改动汇总

　　本设计涉及两个代码仓库与两个 skill 目录。flagos-pim-compiler 修改硬件配置结构、三份硬件配置档案 JSON、多个脚本与对应测试，并新增三份 32 核泳道配置；genesim 修改五份配置、调度器的校验与执行器的输入周期；两个 skill 修改参考文件、配置与模板。厂商工作区的 `cnnha*.cfg` 属于外部依赖，只改活动副本。

### 5.1 文件级改动清单

| 文件路径 | 改动类型 | 改动内容简述 | 影响范围 | 优先级 |  
|---|---|---|---|---|  
| `contracts/hardware_profile.py` | 修改 | `CevaProfile` 新增五个原始量字段与两个派生属性；`_validate_ceva` 校验；`to_json` 输出 | 档案加载、派生峰值、genesim 覆盖 | R1/R2/R3 |  
| `contracts/profiles/ceva_64core_4e.json` | 修改 | `ceva` 新增字段；改 1250 证据、202.5 锚点、`weight_bit_count` 证据 | 主评测配置 | R1/R2/R3 |  
| `contracts/profiles/ceva_128core_4e.json` | 修改 | 同步上述字段与证据 | 128 核镜像 | R1/R2/R3 |  
| `contracts/profiles/ceva_64core_1e.json` | 修改 | 同步字段与 750 证据，activation_bits 与 kv_bits 保持 16，1e 分析行为不变 | 1e 分析 | R1/R2 |  
| `genesim/conf/ceva_64core_4e.yaml` | 修改 | 镜像新字段与 750 证据，activation_bits 与 kv_bits 写 8 | 主评测运行 | R1/R2/R3 |  
| `genesim/conf/ceva_64core_1e.yaml` | 修改 | 镜像新字段，activation_bits 与 kv_bits 保持 16 | 1e 运行 | R1/R2 |  
| `genesim/conf/ceva_128core_4e.yaml` | 修改 | 镜像新字段，activation_bits 与 kv_bits 写 8 | 128 核运行 | R1/R2/R3 |  
| `genesim/conf/ceva_128core_1e.yaml` | 修改 | 镜像新字段，activation_bits 与 kv_bits 按 1e 分析保持 16 | 128 核 1e 运行 | R1/R2 |  
| `genesim/conf/ceva_single_core_4e.yaml` | 修改 | 镜像新字段，按单颗 SMPU 报告写 8 | 单颗 SMPU 运行 | R1/R2/R3 |  
| `genesim_bridge/vendor_phase_costs.py` | 修改 | `_hardware_context` 增加期望频率校验并透传 | 代价表生成 | R1 |  
| `scripts/export_phase_costs.py` | 修改 | 新增 `--expected-frequency-mhz` 并在生成前校验 | 代价表导出 | R1 |  
| `genesim/src/scheduler/gene_sim_scheduler.py` | 修改 | `_validate_vendor_phase_run_domain` 增加频率与激活位宽校验 | 代价表装载 | R1/R3 |  
| `genesim/src/vpu/vpu.py` | 不改 | 继续按代价表周期换算，确认输入为 1.3333 ns | 执行时延 | R1 |  
| `genesim/src/config_loader.py` | 修改 | `ceva` 默认块加入五个新键；`_validate_ceva` 校验位宽；按需把 `ceva.activation_bits`、`ceva.kv_bits` 加入必填来源清单 | 配置装载 | R1/R2/R3 |  
| `scripts/tokens_target_roofline.py` | 修改 | 帮助文字改 121.5；权重、KV、激活位宽拆开 | 目标反推 | R2/R3 |  
| `scripts/dimm_roofline_sweep.py` | 修改 | 基准改 12.8 TB/s、786.432 FP8、KV 1 字节；档位重排；输出标明假设值 | 单条 DIMM 设计变量 | R2/R3 |  
| `scripts/phase_capacity_table.py` | 修改 | 新增 `--kv-bits`、`--num-dpus`、`--num-stages`，`--pp` 改为可选 | 容量表 | R3/R4 |  
| `genesim_bridge/placement_export.py` | 修改 | `validate_tensor_pu_capacity` 增加 `kv_bits` | 容量门禁 | R3 |  
| `memory/mem_planner.py` | 修改 | `tensor_pu_usage` 按 `kv:` 分配缩放请求字节 | 容量统计 | R3 |  
| `examples/tune/phase_bench_32c_tp16_pp2.yaml` | 新增 | 32 核、2 级流水、TP16 | 32 核实验 | R4 |  
| `examples/tune/phase_bench_32c_tp8_pp4.yaml` | 新增 | 32 核、4 级流水、TP8 | 32 核实验 | R4 |  
| `examples/tune/phase_bench_32c_tp4_pp8.yaml` | 新增 | 32 核、8 级流水、TP4 | 32 核实验 | R4 |  
| `scripts/run_phase_bench.sh` | 修改 | 增加 32c2/32c4/32c8 分支与阶段映射；KV INT8 后 B=32 的排除清单调整 | 泳道编排 | R4/R6 |  
| `examples/tune/phase_sweep_clks*.yaml` | 修改 | 耦合带宽改 533.3/800/1066.7，档位重排 | 时钟扫描 | R1 |  
| `tests/test_hardware_profile.py` | 修改 | 新字段、派生峰值、默认值等价性 | 契约回归 | R1/R2/R3 |  
| `tests/test_vendor_phase_costs.py` | 修改 | 750/1.3333 夹具与 1250 拒绝用例 | 生成端回归 | R1 |  
| `tests/sim/test_vendor_phase.py` | 修改 | 频率与激活位宽门禁用例 | 消费端回归 | R1/R3 |  
| `tests/sim/test_config_loader.py` | 修改 | `ceva` 新字段默认值与位宽校验 | 配置装载回归 | R1/R2/R3 |  
| `tests/test_tokens_target_roofline.py` | 修改 | 位宽拆分与 121.5 输出 | roofline 回归 | R2/R3 |  
| `tests/test_dimm_roofline_sweep.py` | 修改 | 12.8 TB/s、KV 1 字节 | DIMM 扫描回归 | R2/R3 |  
| `tests/test_strategy.py` | 修改 | 32/2/4/8 组合 | 策略回归 | R4 |  
| `tests/test_placement_export.py` | 修改 | `kv_bits` 缩放 | 容量回归 | R3 |  
| `ceva-perf-ana/references/smpu-hardware-baseline.md` | 新增（本轮已先行创建） | 750 MHz 基准表与旧值清单 | 报告生成 | R5 |  
| `ceva-perf-ana/SKILL.md`、`references/template-map.md`、`references/experiments.md` | 修改（本轮已先行修改） | 读基准、旧值清零、121.5 与 750 前置检查 | 报告生成 | R5 |  
| `ceva-single-dpu-perf/references/smpu-hardware-baseline.md` | 新增（本轮已先行创建） | 同上 | 报告生成 | R5 |  
| `ceva-single-dpu-perf/SKILL.md`、`references/template-map.md`、`config*.toml` | 修改（本轮已先行修改） | 读基准、旧值清零、量化默认值、对照平台跨量化 | 报告生成 | R5 |  
| `xinfangzhou-resource/面向CEVA的...-20261204.docx` | 修改 | 表 1 单颗行分两列改；DIMM/整机目标行标 1 GHz 设计目标或按 16×/64× 折算 | 报告模板 | R5 |  
| `xinfangzhou-resource/单颗SMPU与Orin-Nano...-new.docx` | 修改 | 表 1 量化行改 INT8；表 2 计算与访问路径行改 750 MHz、121.5 GB/s、0.8 TB/s；对照平台跨量化 | 报告模板 | R5 |  
| `env/gc_w13/python/naive_runner/cnnha_upd_b.cfg`、`env/gc_w13/L2A/hw_cfg/l2a_2m/cnnha.cfg` | 修改 | `frequencyOfNPM=750` | 厂商编译 | R1/R6 |  

### 5.2 新增/修改的数据结构

　　`CevaProfile` 新增 `int8_macs_per_engine`、`fp16_macs_per_engine`、`on_die_bandwidth_gbs`、`activation_bits`、`kv_bits` 五个字段，默认值分别为 8192、2048、800.0、16、16。乘加与带宽默认值取 TDF 值；激活与 KV 位宽默认 16，旧 JSON 不带这些键时行为与改动前一致；当前四 Engine 配置显式写 8，并在 `parameter_sources` 登记来源。`HardwareProfile` 新增 `fp16_peak_tflops`、`int8_peak_tops`、`int4_peak_tops`、`fp8_peak_tflops` 四个只读属性，`ceva` 为 `None` 时访问直接报错，非 CEVA 配置不消费。

　　`tensor_pu_usage()` 与 `validate_tensor_pu_capacity()` 新增 `kv_bits: int = 16`，默认 16 等价于改动前；`phase_capacity_table.py` 新增 `--kv-bits`，默认 16。`roofline_analysis()` 的 `bytes_per_element` 保留为兼容参数，新增 `linear_bits`、`lm_head_bits`、`activation_bits`、`kv_bits` 四个参数，默认值为 `None`，未显式传入时回退到 `bytes_per_element`，旧调用行为不变。

### 5.3 接口变更

　　`CevaProfile.to_json()` 的输出新增五个键，`build_profile()` 的未知键校验不拒绝它们；旧 JSON 不带这些键时按默认值构造。`HardwareProfile.genesim_overrides()` 的 `ceva` 块会带上五个新键，genesim 的 `Config` 通过 `ceva.activation_bits` 与 `ceva.kv_bits` 读取；未声明的旧配置按默认值 16 处理，保持旧行为；只有显式写 8 的档案才按 W4A8 校验。

　　`collect_phase_costs()` 新增关键字参数 `expected_frequency_mhz=None`，默认不校验，旧调用保持行为；`scripts/export_phase_costs.py` 的 `--expected-frequency-mhz` 默认 750，新评测显式传 750。`validate_tensor_pu_capacity(profile, compiled, *, concurrency=None, kv_bits=16)` 与 `tensor_pu_usage(allocations, tensors_per_cluster, *, concurrency=None, kv_bits=16)` 新增关键字参数，默认 16，旧调用不变。`roofline_analysis()` 的新位宽参数默认 `None`，未传时回退到 `bytes_per_element`；`bytes_per_element` 也缺省时按 2 字节。

## 六、实施计划

### 6.1 阶段划分与依赖

　　实施分七个阶段。第一阶段改硬件配置结构与三份 JSON、五份 YAML，跑契约测试；第二阶段改生成端频率校验与导出脚本；第三阶段改消费端频率与激活位宽校验；第四阶段改 roofline、DIMM 扫描与容量表；第五阶段新增 32 核配置与编排；第六阶段同步两个 skill 与模板；第七阶段在厂商 750 MHz、W4A8 数据到位后重跑并重写报告。前六个阶段可在一周内完成，第七阶段依赖厂商重编与设备仿真，时间由厂商决定。

### 6.2 任务拆分与并行化分析

　　任务单元按文件与函数拆分如下。T1 是硬件配置结构与档案，包含 `contracts/hardware_profile.py` 的 `CevaProfile`、派生属性与校验，三份硬件配置档案 JSON、五份模拟器 YAML、`genesim/src/config_loader.py` 的 `ceva` 默认块与校验，以及 `tests/test_hardware_profile.py`。T2 是生成端门禁，包含 `genesim_bridge/vendor_phase_costs.py` 的 `_hardware_context`、`scripts/export_phase_costs.py` 的参数与 `tests/test_vendor_phase_costs.py`。T3 是消费端门禁，包含 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_validate_vendor_phase_run_domain` 与 `tests/sim/test_vendor_phase.py`。T4 是报告脚本，拆成 T4a `tokens_target_roofline.py`、T4b `dimm_roofline_sweep.py`、T4c `phase_capacity_table.py` 加 `placement_export.py` 加 `mem_planner.py` 与各自测试。T5 是 32 核实验，包含三份 YAML、`run_phase_bench.sh`、`tests/test_strategy.py` 与 KV INT8 后 B=32 的排除清单调整。T6 是两个 skill 与模板。T7 是厂商重编、设备校准、代价表重导、泳道重跑与报告重写。

　　依赖关系是 T1 最先完成，T2、T3、T4、T5、T6 都依赖 T1 的字段与派生属性；除 T5 的容量验收依赖 T4c 外，彼此没有接口依赖，可以并行。T2 与 T3 分别写 `vendor_phase_costs.py` 与 `gene_sim_scheduler.py`，不共享文件；T4a、T4b、T4c 分别写三个脚本，T4c 还写 `placement_export.py` 与 `mem_planner.py`，与 T4a、T4b 不冲突；T5 写 `run_phase_bench.sh` 与三份新 YAML，它的容量验收依赖 T4c 的 `phase_capacity_table.py` 32 核参数，合并顺序上 T4c 先于 T5 验收；T6 只写 skill 目录与模板。T7 依赖 T2、T3、T4、T5、T6 全部完成，并且依赖厂商提供 750 MHz、W4A8 的 M1 与设备计数。

　　共享可变状态集中在 T1 写的契约、三份硬件配置档案 JSON 与五份模拟器 YAML；T2、T3、T4、T5、T6 只读不写，因此可以在 T1 合并后并行。合并顺序按拓扑序：先合并 T1，再并行合并 T2、T3、T4、T5、T6，最后做 T7。T4c 与 T3 都涉及“激活位宽”概念，但 T3 在调度器校验、T4c 在容量统计，代码不重叠；实现时统一使用 `ceva.activation_bits`，避免两个名字。

### 6.3 每阶段的回归门槛

　　T1 合并点跑 `python -m pytest tests/test_hardware_profile.py -x -q` 与 genesim `pytest tests/sim/test_config_loader.py -x -q`，级别 L1。T2 与 T3 合并点跑 `python -m pytest tests/test_vendor_phase_costs.py -x -q` 与 genesim `pytest tests/sim/test_vendor_phase.py -x -q`，级别 L1。T4 合并点跑 `python -m pytest tests/test_tokens_target_roofline.py tests/test_dimm_roofline_sweep.py tests/test_placement_export.py -x -q`，级别 L1。T5 合并点跑 `python -m pytest tests/test_strategy.py -x -q`，级别 L0 加 L1。T6 合并点跑两个 skill 的 `check_report.py` 与 `check_report_docx.py` 旧值用例，级别 L0。T7 完成后跑主仓全量 `python -m pytest tests/ -x -q` 与 genesim 全量，级别 L2，再跑 40 条泳道、B=32 一条与 32 核三条泳道，最后出报告。

## 七、验证与测试方案

　　验证分三层。单元测试验证字段、派生公式、门禁与脚本计算；集成验证验证从 M1 到代价表到模拟器的装载链路；端到端验证验证 750 MHz、W4A8、KV INT8 下的泳道与报告。每层都给出可执行的命令与预期结果。

### 7.1 单元测试清单

| 测试文件 | 用例名 | 操作步骤 | 预期结果 |  
|---|---|---|---|  
| `tests/test_hardware_profile.py` | `test_ceva_peak_derived_from_tdf` | 用 4 Engine、8192 INT8、2048 FP16、1.3333 ns 构造档案，读四个派生属性 | FP16 12.288、INT8 49.152、INT4 196.608、FP8 49.152 |  
| `tests/test_hardware_profile.py` | `test_old_profile_without_new_fields_uses_defaults` | 用旧 JSON 构造档案 | 加载成功，activation_bits 与 kv_bits 为 16，派生值与显式写字段一致 |  
| `tests/test_hardware_profile.py` | `test_invalid_activation_bits_rejected` | 把 `activation_bits` 设为 12 | 构造抛错并指出合法取值 |  
| `tests/test_vendor_phase_costs.py` | `test_expected_frequency_mismatch_rejected` | M1 频率 1250，期望 750 | `collect_phase_costs` 抛错并指出频率 |  
| `tests/test_vendor_phase_costs.py` | `test_expected_frequency_match_accepted` | M1 频率 750，期望 750 | 生成 `cycle_period_ns=1.3333` 的代价表 |  
| `tests/sim/test_vendor_phase.py` | `test_sidecar_frequency_must_equal_product_clock` | 装载 1250 MHz 代价表到 750 MHz 配置 | 抛错并指出周期不一致 |  
| `tests/sim/test_vendor_phase.py` | `test_sidecar_activation_bits_must_equal_ceva_field` | 装载 float16 代价表到 `activation_bits=8` 配置 | 抛错并指出激活位宽 |  
| `tests/sim/test_vendor_phase.py` | `test_default_activation_bits_16_accepts_float16` | 不写 `activation_bits`，装载 float16 代价表 | 装载成功，行为与改动前一致 |  
| `tests/test_tokens_target_roofline.py` | `test_w4a8_kv8_byte_split` | 传 linear 4、lm_head 8、activation 8、kv 8 | 权重、KV、激活三项与手算一致 |  
| `tests/test_dimm_roofline_sweep.py` | `test_base_is_12p8_tbs_and_kv_is_one_byte` | 跑默认基准 | 基准 12.8 TB/s、KV 每元素 1 字节 |  
| `tests/test_strategy.py` | `test_32core_pp2_pp4_pp8_tp_widths` | 构造 32/2、32/4、32/8 | `tp_width` 为 16、8、4 |  
| `tests/test_placement_export.py` | `test_kv_bits_scales_only_kv_request_bytes` | 同图用 16 位与 8 位核算 | 8 位请求字节为 16 位的一半，权重不变 |  

### 7.2 集成验证

　　集成验证从一份 750 MHz、W4A8 的 M1 开始，依次跑 `scripts/export_phase_costs.py --expected-frequency-mhz 750` 生成代价表，检查 `provenance.configuration.frequency_mhz=750`、`cycle_period_ns=1.3333`、`staged_profiles.shape.dtype=int8`；再把代价表接到 `examples/tune/phase_bench_baseline.yaml` 的 `simulation.vendor_phase_file`，跑 `scripts/run_phase_bench.sh baseline`，检查模拟器装载不报频率或激活位宽错误，summary 能产出。随后用 1250 MHz 的旧代价表做反例，确认装载报错并指出周期不一致。

　　32 核集成验证先跑 `phase_capacity_table.py --num-dpus 32 --num-stages 2 4 8 --batch 64 --kv-bits 8` 确认三档通过 8 GB 门禁，再跑 `scripts/run_phase_bench.sh strategy32c` 的三条泳道，检查输出目录、代价表名与报告矩阵行都带 `32c` 与 `tp` 前缀，且流水级数分别为 2、4、8。

### 7.3 验收标准

　　验收按需求文档 R1 至 R6 逐项核对。R1 看旧 1250 代价表被拒绝、新 750 代价表按 1.3333 纳秒换算、设备系数用新 M1 重新推导。R2 看单颗 SMPU 规格行、roofline、DIMM 基准三处按 32K INT8 与 8K FP16 复算一致，旧值在正文清零。R3 看代价表 dtype 为 int8、线性层激活字节减半、KV 每 token 256 KiB、pp1 B=32 约 6.46 GB 可行、B=64 约 9.13 GB 不可行。R4 看三份 32 核配置能编译、容量通过、三条泳道跑完、报告表同时列 32 颗 SMPU 与 2、4、8 级流水。R5 看两个 skill 的基准文件存在且一致、旧值校验命中、模板 docx 不再出现旧值。R6 看新代价表与新系数身份可追、既有 40 条泳道除 pp1 的 B=64 外全部成功、另补 B=32 一条、新报告数字能指回聚合产物。

## 八、对需求文档的修正记录

　　对需求文档的修正：无。需求文档已按 TDF 把 81.9 与 49.15 归为 INT8，把 20.48 与 12.288 归为 FP16，本文沿用该结论。

　　本设计自身的修正记录：初稿曾考虑直接把 `pim.compile.bytes_per_element` 从 2 改成 1 来接收 W4A8 代价表，复核 `genesim/src/scheduler/gene_sim_scheduler.py` 与 `tune/calibration.py` 后发现该字段同时服务编译器元素宽度与校准检查，直接改会让 FP16 张量按 1 字节规划。修正为新增 `ceva.activation_bits`，只用于厂商相位通道的代价表校验，`pim.compile.bytes_per_element` 保持 2。另修正了 `roofline_analysis()` 新参数的默认值：初稿把四个位宽参数默认成 4、8、8、8，会让仍传 `bytes_per_element` 的旧调用改用 W4A8 计算；改为默认 `None`，未显式传入时回退到 `bytes_per_element`。

## 九、待确认事项

1. FP8 峰值按与 INT8 共用 32K 网格暂记 49.152 TFLOPS，若厂商确认 FP8 是 INT8 的 2 倍则改为 98.304，需要厂商给出 FP8 乘加数与时钟。  
2. INT4 峰值按 4 倍 INT8 暂记 196.608 TOPS，需要厂商书面确认倍率与累加器定义。  
3. KV 的量化缩放因子默认按张量取，若厂商编译产物按头取或按 token 按头取，报告只在容量拆分备注说明，增量小于 0.1% 或 1.6%，不改变结论。  
4. W4A8 与 KV INT8 是否同时覆盖 prefill 与 decode 两张图，KV 缩放因子是每层 K/V 各一个还是每头一个，需要厂商给出编译产物说明。  
5. 厂商反馈写“4 Engine 乘 8192 FP16 MAC/Engine”，与 TDF 的 8K FP16 总量差 4 倍，需要厂商确认是 TDF 写错还是反馈把 INT8 写成了 FP16；本文暂以 TDF 为准。  
6. 并行任务 `docs/design-vendor-unmapped-ops-cost-20261208.md` 的 R4 与验收数字仍按 1250 MHz、202.5 GB/s，需要先改成 750 MHz、121.5 GB/s 再实施。  
7. 设计取舍记录：未采用在档案直接写绝对峰值字段的方案，因为它把公式搬到配置里，TDF 变化时需要手工同步五处；未采用只改 skill 的方案，因为它无法用测试约束代码与报告的一致性。  

## 十、术语表

| 术语 | 白话解释 | 首次出现章节 |  
|---|---|---|  
| SMPU | CEVA 的执行单元，本文与单颗 DPU 同义 | 一 |  
| DPU | 模拟器的一个调度单元，对应一颗 SMPU | 一 |  
| Engine | SMPU 内部的计算引擎，当前为 4 个 | 一 |  
| MAC | 一次乘加运算，峰值按每次乘加两个操作折算 | 一 |  
| TFLOPS | 每秒万亿次浮点操作 | 一 |  
| TOPS | 每秒万亿次整数操作 | 一 |  
| INT4/INT8/FP16/FP8 | 4 位整数、8 位整数、16 位浮点、8 位浮点数值格式 | 一 |  
| W4A8 | 权重 4 位、激活 8 位的量化组合 | 一 |  
| KV cache | 推理时缓存的历史键值，避免重复计算 | 一 |  
| 相位代价表 | 厂商逐算子周期与字节的实测表，代码中称 sidecar | 二 |  
| 设备对齐系数 | 厂商设备仿真周期除以分析器周期的比值，用于修正相位代价表 | 二 |  
| GS 编译器 | 厂商图编译器 | 二 |  
| L2A 分析器 | 厂商逐层周期与字节分析器 | 二 |  
| M1 | 厂商 L2A 输出的配置与性能 JSON | 二 |  
| TDF | 厂商目标硬件描述文件 | 二 |  
| 编译点 | 厂商工具链导出周期时采用的硬件假设 | 二 |  
| 1e/4e | 单 Engine 与四 Engine 配置 | 二 |  
| 部署位宽 | 权重在器件上实际占用的位数 | 二 |  
| per-tensor scale | 整个张量共用一个量化缩放因子 | 二 |  
| per-head scale | 每个注意力头一个量化缩放因子 | 二 |  
| 流水长度 | 本文指流水并行级数 PP | 二 |  
| TP | 张量并行，把一个矩阵切到多颗芯片 | 二 |  
| 单 DIMM | 一条内存条，含 16 颗 SMPU | 二 |  
| roofline | 用算力上限与带宽上限估算性能下界的方法 | 一 |  

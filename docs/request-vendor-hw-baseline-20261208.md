# 需求文档：CEVA 硬件评测基准修正与 32 核流水实验
> 文档编号：request-vendor-hw-baseline-20261208  
> 创建日期：2026-12-08  
> 关联项目：flagos-pim-compiler、genesim、ceva-perf-ana、ceva-single-dpu-perf  

**速览**
　　厂商在 2026-12-08 指出上一版性能报告里有几处硬件数字写错了：主频写成 1250 MHz，实际产品是 750 MHz；把整数峰值写成了浮点峰值；单颗芯片的片内带宽写成 2 TB/s，实际是 0.8 TB/s；量化按 16 位激活和 16 位 KV 在算。这次要把这些数字统一成一套能逐项核对的基准，并把激活和 KV 都改成 8 位整数。改完后，下一次性能评测和两份报告都用同一套数字生成，旧值再出现就应报错。另外补一个实验，固定 32 颗芯片，只改变流水级数，看 2 级、4 级、8 级流水哪种更快。

## 一、需求背景与目标

　　本项目已经打通图编译、算子编译、厂商相位代价采集和模拟器推理评估的整条链路，并在 Llama 2 7B 上完成了多轮 CEVA 性能瓶颈分析，形成了面向 CEVA 的模拟器性能瓶颈分析报告和单颗 SMPU 与 Orin-Nano 端侧推理对比报告。厂商在复核这两份报告后提出四类问题：主频、量化位宽、片内带宽和一项新的流水实验。这些问题不是报告文字层面的笔误，而是会改变性能数字和工作量估算的评测基准错误，因此需要在代码、配置、报告模板和两个生成报告用的 skill 中同时修正，不能只改文档。

　　现状的核心矛盾是同一颗芯片存在多套互相冲突的硬件数字。`contracts/profiles/ceva_64core_4e.json` 第 417 行把厂商相位代价表的编译点记为 1250 MHz，第 235 行的 `pim.clock_period_ns` 却按 750 MHz 记成 1.3333 ns；`genesim/conf/ceva_64core_4e.yaml` 第 301 行与第 339 行镜像了同样的两套写法；厂商相位代价表文件 `genesim/models/llama2_7b_vendor_phase_in256_pp32.json` 的 `provenance.configuration.frequency_mhz` 是 1250、`cycle_period_ns` 是 0.8，而模拟器 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_validate_vendor_phase_run_domain` 在约第 3419 行的注释里明确写着两套时钟并存、不做频率比较。于是同一份报告的表 1 写 1250 MHz 下 81.9 TFLOPS，第 4.9 节的 roofline 又按 750 MHz 下 12.288 TFLOPS 计算，两个数字互相打架。

　　厂商这次给出的更正可以归成三条可直接落地的规则。第一，当前四 Engine 配置的主频是 750 MHz，1250 MHz 是配置错误，下一次性能评测生效。第二，四 Engine 每个 Engine 的 8192 个乘加单元属于 8 位整数网格，不是 16 位浮点网格；按厂商目标硬件描述文件 `NPM_SP100.tdf` 第 155 至 166 行，整颗 SMPU 是 32K 个 INT8 乘加和 8K 个 FP16 乘加，750 MHz 下分别是 49.152 TOPS 和 12.288 TFLOPS。第三，单颗 SMPU 的片内数据访问带宽是 0.8 TB/s，不是上一版报告目标规格行里的 2 TB/s。

　　本文要解决的就是把上述规则变成一条可审计的链路。核心思路是先从最原始的机器可读材料出发，即厂商目标硬件描述文件、厂商分析器输出的 M1 配置、相位代价表逐层字节和厂商设备仿真计数，重新算出硬件基准，再把这份基准写进一份唯一的基准表，由硬件配置档案、模拟器配置、报告生成 skill 和模板共同消费；同时在生成端和消费端各加一道校验，旧值 1250 MHz、81.9、2 TB/s、FP16 KV 一旦出现就失败，而不是像现在这样静默沿用。在此基础上补做 32 核固定、流水级数 2、4、8 的对比实验，回答上一版报告里流水深度与核心数混在一起、无法分清的问题。

## 二、核心功能需求

### 2.1 功能清单

　　功能点按从硬件基准到精度、从代码到 skill、从评测到报告的次序组织。前三点分别修正主频、峰值与带宽、量化位宽，第四点新增 32 核流水实验，第五点同步两个报告生成 skill 与模板，第六点完成数据重跑与报告更新。每个功能点都给出优先级、当前实测证据、修改要求和可复现的验收判据。

**R1 主频与编译点统一到 750 MHz**

　　本功能点优先级为 P0。厂商已确认 1250 MHz 是配置错误，产品主频是 750 MHz，但当前链路有三处仍按 1250 记录。厂商工作区的活动配置 `env/gc_w13/python/naive_runner/cnnha_upd_b.cfg` 第 15 行和 `env/gc_w13/L2A/hw_cfg/l2a_2m/cnnha.cfg` 第 15 行都写着 `frequencyOfNPM=1250`，厂商分析器由此在 M1 配置里输出 `configuration.frequency=1250`；`genesim_bridge/vendor_phase_costs.py` 的 `_hardware_context` 在第 248 至 263 行把该频率换算成 `cycle_period_ns=0.8` 写进相位代价表；模拟器 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_validate_vendor_phase_run_domain` 在约第 3419 行注明两套时钟并存且不做比较，`genesim/src/vpu/vpu.py` 的 `_vendor_phase_metrics` 在约第 659 至 716 行直接用代价表自带的 0.8 ns 换算时延。

　　修改要求是把厂商配置、M1 配置、硬件配置档案、模拟器配置和相位代价表全部统一到 750 MHz，并在生成端和消费端加校验。具体做法是先把活动 `cnnha*.cfg` 的 `frequencyOfNPM` 改成 750，重新跑厂商图编译和 L2A 分析，确认 M1 的 `configuration.frequency` 为 750、相位代价表的 `cycle_period_ns` 为 1.3333333333；再把 `contracts/profiles/ceva_64core_4e.json` 第 417 行的证据改成编译点与产品统一 750，`genesim/conf/ceva_64core_4e.yaml` 第 301 行同步，`ceva_128core_4e.json` 与对应的模拟器配置一并改；最后在 `_validate_vendor_phase_run_domain` 增加一条判断，要求 `1e3 / hardware.frequency_mhz` 与本次运行的 `pim.clock_period_ns` 在容差内相等，否则直接报错并指出需要重新导出，而不是继续用 0.8 ns 计费。

　　本文采用“旧代价表必须被拒绝、新代价表逐算子时延按 1.3333 ns 换算”进行验收。先构造一份 1250 MHz 的旧代价表，模拟器装载时应报频率不一致；再用 750 MHz 重新导出的代价表装载，`_vendor_phase_metrics` 返回的时延应等于周期数乘 1.3333 纳秒。`tests/test_vendor_phase_costs.py` 第 25、114、527、845 行和 `tests/sim/test_vendor_phase.py` 第 790 至 795 行、第 909 至 912 行的 1250 与 0.8 夹具要同步改成 750 与 1.3333，并补一条“1250 必须拒绝”的反例。

　　主频改动还会使现有设备对齐系数失效。两份系数记录 `vendor_device_factors.decode.factor=0.56442` 与 `vendor_device_factors.prefill.factor=3.0738025518262795` 绑定了 1250 MHz 的 M1 摘要和 1250 MHz 下的设备计数，750 MHz 重编后摘要变化，`genesim/src/scheduler/gene_sim_scheduler.py` 的 `_vendor_device_factors` 会拒绝旧记录。这是预期行为，必须在厂商 750 MHz 设备仿真跑完后重新推导两个系数并回填，不能把旧系数直接改个频率继续用。

**R2 统一峰值算力与片内带宽基准**

　　本功能点优先级为 P0。当前报告里的三套数字互相矛盾。`docs/面向CEVA的模拟器性能瓶颈分析报告-20261206.docx` 表 1 的“项目给定”行写“8 GB；2 TB/s 片内；51.2 GB/s 主机；64 FP8 TFLOPS”，`docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204.docx` 表 2 写“4 Engine × 8192 FP16 MAC/Engine，编译点 1250 MHz，FP16 峰值 81.9 TFLOPS”，而同一份瓶颈分析报告第 4.9 节的 roofline 用的是“每核 FP16 12.288 TFLOPS、INT8 49.152 TOPS”。`scripts/tokens_target_roofline.py` 第 38 至 44 行的常量已经按 750 MHz 的 8K FP16、32K INT8 写死，第 224 行的帮助文字却还写“202.5 GB/s=162B/cycle×1250MHz”。`scripts/dimm_roofline_sweep.py` 第 12 行与第 34 至 37 行把单条 DIMM 的基准写成 51.2 GB/s 主机、32 TB/s 片内、1024 FP8 TFLOPS，折算到单颗 SMPU 就是 2 TB/s 与 64 FP8 TFLOPS。

　　修改要求是把每颗 SMPU 的基准统一为：四 Engine 乘 8192 个 INT8 乘加，即 32K INT8 乘加和 8K FP16 乘加；750 MHz 下 FP16 为 12.288 TFLOPS、INT8 为 49.152 TOPS；INT4 按 4 倍 INT8 暂记 196.608 TOPS，FP8 按与 INT8 共用 32K 网格暂记 49.152 TFLOPS，这两个暂记值要在附录注明是工程假设并等厂商书面确认；片内数据访问带宽 0.8 TB/s；编译点 DDR 供给按 162 字节每周期乘 750 MHz 等于 121.5 GB/s。报告里的 2 TB/s、64 FP8 TFLOPS 以及由它们按 16 倍、64 倍折算的 DIMM 与整机带宽、算力行若保留，只能标成 1 GHz 设计目标，51.2 GB/s 主机也同样属于该设计目标，因为 64 约等于 32K 乘 2 乘 1.0 GHz，不是 750 MHz 当前器件规格；若改按当前器件折算，则单颗 0.8 TB/s、DIMM 12.8 TB/s、整机 51.2 TB/s，FP8 对应 49.152、786.432、3145.728 TFLOPS，主机口用 0.27/0.12 GB/s 查表峰值。

　　本文采用“公式可复算、旧值全文清零”进行验收。单颗 SMPU 规格行必须写成“4 Engine × 8192 INT8 MAC/Engine，32K INT8 MAC/SMPU、8K FP16 MAC/SMPU，750 MHz，FP16 12.288 TFLOPS、INT8 49.152 TOPS，容量 8 GB”；`scripts/tokens_target_roofline.py` 的 roofline 输出与本句逐项一致；`scripts/dimm_roofline_sweep.py` 的基准档改成 12.8 TB/s 片内、按 750 MHz 折算的峰值，并在输出里标明设计变量是假设值；`check_report.py` 与 `check_report_docx.py` 用旧值清单 1250、81.9、2 TB/s、FP16 KV 清零，5.2 节明确引述旧版历史的句子除外。

**R3 W4A8 与 KV INT8 精度贯通**

　　本功能点优先级为 P0。厂商要求权重 INT4、激活 INT8，并确认 KV 也按 INT8 计，但当前相位代价表实际是 16 位激活。`genesim/models/llama2_7b_vendor_phase_in256_pp32.json` 的 `staged_profiles` 里 `dtype` 是 `float16`，某 4096×4096 线性层的 `input_bytes` 为 4096、`output_bytes` 为 8192，对应 2 字节每元素；同层 `weights_bytes` 为 8388608，对应 4 比特每元素，所以当前是 W4A16，不是 W4A8。`docs/techdoc-ceva-perf-bottleneck-20261205.md` 第 203 行也明确写“当前黑盒域为 4 比特权重加 16 比特激活”，而 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261206.docx` 第 35 段却写“按线性层 4 位权重、8 位激活编译”，这是报告把 W4A16 误写成了 W4A8。`contracts/profiles/ceva_64core_4e.json` 第 452 至 458 行的 `vendor_phase.weight_bit_count` 又写“M1 configuration.weight_bit_count=8，与 W4A8 权重位宽一致”，而 M1 的全局值是 8、逐层线性权重实测是 4，这条证据自相矛盾，不能作为权重位宽依据。

　　修改要求分两步。第一步纠正事实，把上一版报告和相关文档里的“8 位激活”改成“当前为 16 位激活，下一次评测改为 8 位”，不能继续把 W4A16 的数字说成 W4A8。第二步在厂商按 W4A8 重新编译后，把激活与 KV 的 8 位精度贯通到代价表、容量和 roofline。厂商重新编译后，相位代价表 `staged_profiles.shape.dtype` 会变成 `int8`，逐层输入输出字节减半，KV 每 token 从 512 KiB 降到 256 KiB。模拟器现有的 `_validate_vendor_phase_run_domain` 在约第 3456 行用 `pim.compile.bytes_per_element` 校验代价表 dtype 的字节数，而编译器的 `bytes_per_element` 仍表示数值精度 2 字节，两者不是同一个概念，直接改成 1 会误伤编译器的浮点链路和 `tune/calibration.py` 的元素宽度检查。本文要求新增一个只属于厂商相位通道的激活位宽字段，用它校验代价表的 `dtype`，让 `pim.compile.bytes_per_element` 继续表示编译期数值精度。

　　容量与 roofline 也要按 KV INT8 重算。`scripts/phase_capacity_table.py` 的“KV 与激活”列现在按编译器实际的 FP16 张量计算，是保守上界；报告需要另加一个 KV 8 位核算，或在脚本增加 `--kv-bits 8` 参数，按 1 字节每元素核算。`scripts/dimm_roofline_sweep.py` 第 56 行的 `kv_bytes` 末尾乘 2、第 75 行 prefill 字节里的 KV 项乘 2，都要改成 1；`scripts/tokens_target_roofline.py` 第 93 行的 `kv_per_token` 要把权重字节、激活字节和 KV 字节拆开，不能再用单一的 `bytes_per_element` 同时表示三者。KV 减半后，单颗 SMPU 的 pp1 在 B=32 时从 9.132 GB 降到约 6.46 GB，由不可行变为可行；B=64 从 14.484 GB 降到约 9.13 GB，仍超 8 GB，仍不可行。报告第 3 章、表 7、表 12、表 13、表 14 和第 5.3 节中“B=32 与 B=64 被 KV 撑爆”的结论要改成“B=32 可行、B=64 仍超限”，单颗 SMPU 的 B 上限从 B 不超过 16 改为不超过 32。

　　本文采用“代价表 dtype 与字节、容量结论、报告标签三处一致”进行验收。厂商 W4A8 代价表装载后，`staged_profiles.shape.dtype` 为 `int8`，线性层 `input_bytes` 与 `output_bytes` 为 W4A16 的一半，KV 每 token 为 256 KiB；`phase_capacity_table.py --kv-bits 8` 输出的 pp1 B=32 合计在 6.4 至 6.5 GB 之间、B=64 在 9.1 GB 左右；单颗 SMPU 对比报告的表 1 模型行写“激活与 KV INT8”，表 2 写“INT8 49.152 TOPS”，不再出现 FP16 KV。

　　KV 的量化缩放因子按分组存储，分组粒度有三种常见取法。按张量取一个缩放因子最省存储，动态范围小的头精度略差；按头取缩放因子时 Llama 2 7B 约 2048 个，约 4 KiB 每请求，相对约 80 MiB 的 INT8 KV 不到 0.01%；按 token 按头取约 1.3 MiB 每请求，占 1.6%。三种取法对 tok/s 和 8 GB 容量结论的影响都可以忽略，本文默认按张量计入，并在附录备注若厂商编译产物按头取，增量小于 0.1%，结论不变。

**R4 32 核不同流水长度实验**

　　本功能点优先级为 P1。厂商要求在硬件基准修正完成后，测量同样 32 颗芯片、不同流水级数下的性能，例如 2 级乘 16 核、4 级乘 8 核、8 级乘 4 核。当前 `examples/tune/phase_bench_strategy_pp2.yaml`、`pp4.yaml`、`pp8.yaml` 的 `num_dpus` 分别等于 2、4、8，`num_stages` 也分别等于 2、4、8，测量的是“纯流水、每级一颗芯片”，核心数随流水级数变化，不是固定 32 核。上一版报告的流水深度表因此把核心数和流水级数混在一起，无法回答“pp8 最优是因为流水更深，还是因为用了更多芯片”。

　　修改要求是新增三份 32 核混合并行配置，`num_dpus` 固定为 32，`num_stages` 分别为 2、4、8，对应张量并行宽度 16、8、4，即 `tp16_pp2`、`tp8_pp4`、`tp4_pp8`。配置沿用 `contracts/profiles/ceva_64core_4e.json`、`phase_bench_64r_in128_pad256_out64.json` 轨迹和 `weight_residency` 权重部署位宽。`scripts/run_phase_bench.sh` 的 `run_strategy` 当前用流水级数直接拼配置文件名和代价表文件名，需要为 `32c2`、`32c4`、`32c8` 增加分支，代价表按新的放置逐策略重导，不能复用纯流水放置的代价表。报告模板的流水深度表增加三行，并注明“固定 32 核，只变流水级数”。

　　本文采用“三份配置能编译、容量可行、三条泳道能跑完、报告表能区分核心数与流水级数”进行验收。`graph/strategy.py` 的 `llama_strategy` 已支持 `num_dpus=32`、`num_stages=2、4、8`，张量并行宽度 16、8、4 都是 2 的幂且能整除隐藏维与中间维，不需要改策略算法；容量上 32 核乘 8 GB、B=64、pp2 的权重约 0.11 GB 每核、KV 约 0.17 GB 每核（INT8），均应通过 8 GB 门禁，先跑 `phase_capacity_table.py` 的 32 核模式确认，该脚本需要增加 `--num-dpus 32` 与 `--num-stages 2 4 8` 两个参数，并把 `--pp` 改为可选；三条泳道完成后，报告表应同时列出“SMPU 数 32”和“流水级数 2、4、8”，不能只列流水级数。

**R5 两个报告生成 skill 与模板同步**

　　本功能点优先级为 P0。`/home/jgfeng/.claude/skills/ceva-perf-ana` 和 `/home/jgfeng/.claude/skills/ceva-single-dpu-perf` 是后续生成两份报告的入口，模板 docx 仍带旧值。`ceva-perf-ana` 的模板 `xinfangzhou-resource/面向CEVA的模拟器性能瓶颈分析报告-20261204.docx` 表 1 有“2 TB/s 片内、64 FP8 TFLOPS”，`ceva-single-dpu-perf` 的模板 `xinfangzhou-resource/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204-new.docx` 表 2 有“4 Engine × 8192 FP16 MAC/Engine、编译点 1250 MHz、FP16 峰值 81.9 TFLOPS”，表 1 写“FP16 KV、线性算子与注意力按 FP16 计算”。基准文件、SKILL.md 引用与 `quant` 默认值已在本轮分析中先行修改，正式实施时纳入变更清单核对。

　　修改要求是把 750 MHz 基准写成两个 skill 的共享参考文件 `references/smpu-hardware-baseline.md`，内容包括每 SMPU 的 32K INT8 与 8K FP16 乘加、FP16 12.288 TFLOPS、INT8 49.152 TOPS、INT4 196.608 TOPS 暂记、FP8 49.152 TFLOPS 暂记、片内 0.8 TB/s、编译点 121.5 GB/s、激活与 KV INT8，以及旧值清单。`ceva-perf-ana` 的阶段 0 要求先读该文件，阶段 5 要求把 1250、81.9、2 TB/s、FP16 KV 加入 `--old-term`；`ceva-single-dpu-perf` 的阶段 1 要求读该文件，阶段 6 把旧值加入 `--old-terms`；`ceva-single-dpu-perf` 的 `config.toml` 与 `config.example.toml` 的 `quant` 改成“INT4权重，INT8激活与KV”。模板 docx 的表 1、表 2 单元格直接改成新基准，或在成稿时按基准文件覆盖并用旧值校验兜底。

　　本文采用“旧值清零、模板与基准一致”进行验收。两个 skill 的参考文件存在且内容一致；用旧模板出稿时，`check_report.py --old-term 1250 --old-term 81.9 --old-term "2 TB/s" --old-term "FP16 KV"` 应命中并失败，改成新基准后通过；模板 docx 的单颗 SMPU 规格行不再出现 1250、81.9、2 TB/s、FP16 KV。单颗 SMPU 对比报告还要把 Rockchip RK1828 的“INT4 权重、FP16 激活”与本报告“INT4 权重、INT8 激活与 KV”标成跨量化条件，不能再写“同形正面对照”。

**R6 数据重跑与报告更新**

　　本功能点优先级为 P1。主频和精度一改，现有相位代价表、设备对齐系数和全部泳道数据都失效。现有 7 份相位代价表，即 pp1、pp2、pp4、pp8、pp16、pp32 六份与 tp2c 对照一份，都是 1250 MHz、0.8 ns、16 位激活；两份设备对齐系数绑定 1250 MHz 的 M1 摘要；`test-results/ceva-phase-bench/` 下的 40 条泳道结果都基于旧表。上一版报告 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261206.docx` 和 `docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204.docx` 是历史产物，不应在原文件上静默改数。

　　修改要求是按固定顺序重跑。首先用 750 MHz、W4A8 和 KV INT8 的厂商配置重新编译 prefill 与 decode 两张图，产出新的 M1 与逐层字节；随后用新 M1 重新导出全部策略的相位代价表，包括 pp32、pp16、pp8、pp4、pp2、pp1 与 32 核的 tp16_pp2、tp8_pp4、tp4_pp8；然后用厂商设备仿真跑 750 MHz 下的 decode 与 prefill 计数，重新推导设备对齐系数并回填硬件配置档案与模拟器配置；再重跑全部泳道与 32 核实验，重新聚合、roofline 与容量表；最后按新数据重新生成两份报告，旧报告保留为历史版本并在新版对比章说明修正前后的差异。

　　本文采用“新旧身份可区分、重跑结果可追溯”进行验收。新代价表的 `provenance.configuration.frequency_mhz` 为 750、`cycle_period_ns` 为 1.3333、`staged_profiles.shape.dtype` 为 `int8`；设备对齐系数的 `m1_sha256` 与新的 M1 一致；既有 40 条泳道中除 pp1 的 B=64 按容量预期被拒外全部成功；KV INT8 后 pp1 的 B=32 从预期被拒变为可跑，另补一条 B=32 泳道，`scripts/run_phase_bench.sh` 的 `all` 排除清单只保留 B=64；新报告的数字逐项能指回 `test-results/ceva-phase-bench/` 的聚合产物，旧报告的 1250 MHz、81.9、2 TB/s、FP16 KV 不再出现在新报告正文。

### 2.2 核心流程

　　整条流程按“先定基准、再改生成端、再重编重标、最后重跑报告”的顺序执行，不能颠倒。首先把 750 MHz、TDF 派生的峰值、0.8 TB/s、W4A8 与 KV INT8 写成唯一基准表，并同步到硬件配置档案、模拟器配置、两个 skill 与模板；这一步只改标准与校验，不改任何性能数字。随后在厂商工作区把 `frequencyOfNPM` 改成 750，按 W4A8 重新编译 prefill 与 decode 图，确认 M1 的频率与精度字段，再用新 M1 重新导出相位代价表；如果跳过这一步直接改模拟器配置，模拟器仍会读到代价表自带的 0.8 ns，数字不会变。

　　在此基础上用 750 MHz 设备仿真重新推导 decode 与 prefill 的设备对齐系数，回填硬件配置档案与泳道配置。之所以必须先重标系数，是因为系数绑定 M1 摘要与设备计数，旧系数会被装载校验拒绝；这也正好防止把 1250 MHz 的标定结果套到 750 MHz 上。随后重跑 40 条泳道，补跑 KV INT8 放行的 B=32 一条，并新增 32 核的 tp16_pp2、tp8_pp4、tp4_pp8 三条泳道；聚合脚本按新产物重新生成矩阵、roofline 与容量表。最后用新数据改写两份报告，旧报告作为历史版本保留，新版在版本对比章说明主频、峰值、带宽、精度四项的修正。

### 2.3 边界定义

　　本次包含的范围是硬件基准表、主频与精度的生成端和消费端校验、容量与 roofline 的重算、32 核流水实验配置与泳道、两个报告生成 skill 与模板的同步，以及重跑后的两份报告。修改会触及 flagos-pim-compiler 的硬件配置档案、脚本与报告模板，genesim 的配置、调度器与执行器，以及两个 skill 的参考文件；厂商 GS 工具链的 `cnnha*.cfg` 属于外部工作区，本次只改活动副本并记录修改。

　　本次不包含数值正确性链路的改动，不修改模型数学、算子语义与对拍判据，也不改厂商工具链内部算法。1e 单 Engine 与 4e 四 Engine 的每 SMPU 总量按 TDF 都是 32K INT8 与 8K FP16，本文以当前 4 Engine 配置为主，1e 分析路径保持既有行为。并行任务 `docs/design-vendor-unmapped-ops-cost-20261208.md` 里的 R4 仍写“vendor 通道时钟统一用 1250 MHz”、验收数字按 202.5 GB/s 计算，与本需求冲突；该任务应先按 750 MHz 与 121.5 GB/s 重写，再实施，避免两个需求在同一工作区互相覆盖。

## 三、技术约束与依赖

1. **代码改动影响范围**

　　`contracts/profiles/ceva_64core_4e.json` 第 235 行的 `pim.clock_period_ns` 已是 1.3333，但第 417 行的 `vendor_phase.frequency_mhz` 证据仍写 1250、第 452 行的 `vendor_phase.weight_bit_count` 证据自相矛盾、第 459 行的 `vendor_phase_scaling` 证据仍按 202.5 GB/s 描述，需要逐条改写；`contracts/profiles/ceva_128core_4e.json` 是同一内容的镜像，必须同步。`genesim/conf/ceva_64core_4e.yaml` 第 30 行的 `vendor_phase_scaling`、第 301 行的 `vendor_phase.frequency_mhz`、第 331 行的 `vendor_phase.weight_bit_count`、第 339 行的 `pim.clock_period_ns` 是硬件配置档案在模拟器配置中的镜像，`ceva_64core_1e.yaml`、`ceva_128core_*.yaml` 与 `ceva_single_core_4e.yaml` 也要核对。

　　`genesim_bridge/vendor_phase_costs.py` 的 `_hardware_context` 负责从 M1 配置生成频率、周期、Engine 数、L1/L2 与 DDR 字节数，频率 750 后自动得到 1.3333 ns，不需要改公式，但要增加对 750 的期望校验，防止再次读到 1250 的 M1。`contracts/vendor_phase.py` 的 `validate_sidecar_schema` 已经保证同一份代价表的多档频率一致，但没有检查它与产品主频一致，需要在 `genesim/src/scheduler/gene_sim_scheduler.py` 的 `_validate_vendor_phase_run_domain` 补跨域比较。`genesim/src/vpu/vpu.py` 的 `_vendor_phase_metrics` 按代价表自带周期换算，公式不需要改，但它的输入会从 0.8 ns 变成 1.3333 ns，所有相位时延随之变化。

　　`contracts/hardware_profile.py` 的 `HardwareProfile` 目前只有 `clock_period_ns` 与 `vendor_phase_scaling` 两个与厂商相位通道相关的字段，没有“厂商相位通道激活位宽”字段。为 W4A8 需要新增一个可选字段，随 `genesim_overrides` 下发到 `ceva` 配置，并在 `_validate_vendor_phase_run_domain` 用它校验代价表 dtype；不要把 `pim.compile.bytes_per_element` 从 2 改成 1，因为它同时服务编译器数值链路与 `tune/calibration.py` 的元素宽度检查。`memory/mem_planner.py` 的 `weight_bytes` 已支持 `residency_bits` 权重常驻位宽，KV 与激活仍按张量 dtype 计算；KV 8 位需要新增一个容量核算参数或 `--kv-bits` 选项，不能直接改编译器 KV 张量的数值类型。

　　`scripts/tokens_target_roofline.py` 第 38 至 44 行的常量已按 750 MHz 的 8K FP16、32K INT8 写对，第 224 行的帮助文字仍是 202.5 与 1250，要改 121.5 与 750；第 92 至 104 行用单一 `bytes_per_element` 同时表示权重、KV 与激活，W4A8 下需要拆成三项。`scripts/dimm_roofline_sweep.py` 第 12 行与第 34 至 37 行的 32 TB/s、1024 FP8 TFLOPS、51.2 GB/s 基准，第 56 行 KV 乘 2、第 75 行 prefill KV 乘 2，都要改成 0.8 TB/s 单颗、按 16 颗折算 12.8 TB/s、KV 1 字节。`scripts/phase_capacity_table.py` 的 `--residency` 只覆盖权重，KV 与激活仍按 FP16，需要增加 KV 8 位核算；另外 `--pp` 同时表示 DPU 数与流水级数，只能算纯流水，需要增加 `--num-dpus` 与 `--num-stages` 以核算 32 核混合并行。`examples/tune/phase_sweep_clks500.yaml`、`clks750.yaml`、`clks1000.yaml` 的带宽耦合值 320、480、640 是按 800 乘 f 除 1250 算的，统一到 750 后应为 533.3、800、1066.7，`clks750` 会与基线重合，档位需要重排。

　　测试方面，`tests/test_vendor_phase_costs.py` 第 25、114、527、845 行的 1250 与 0.8 夹具、`tests/sim/test_vendor_phase.py` 第 790 至 795 行的 `_COMPILE_MHZ=1250`、`_COMPILE_BW=202.5` 与第 909 至 912 行“不做频率比较”的断言、`tests/test_compare_phase_eval.py` 第 122、304 行的 1250 期望，都要改成 750 与 1.3333，并补旧值拒绝用例。报告模板与两个 skill 的改动见 R5。

2. **潜在技术风险与应对建议**

　　第一个风险是主频改动使现有全部相位代价表与设备对齐系数失效。代价表的 `m1_sha256` 变化后装载校验会拒绝，设备系数无法投影，重跑会直接失败。应对是把“改配置、重编、重导、重标、重跑”写成固定顺序，在阶段门上检查 M1 频率与代价表 dtype，任何一步缺失就停，不允许用旧表加新配置混跑。

　　第二个风险是 W4A8 的精度字段与编译器数值类型混淆。若直接把 `pim.compile.bytes_per_element` 改成 1，编译器会按 1 字节规划 FP16 张量，容量与轨迹都会错；若不改，`int8` 代价表会被现有校验拒绝。应对是新增只属于厂商相位通道的激活位宽字段，编译器数值链路保持 2 字节，两个概念分开校验。

　　第三个风险是 KV INT8 改变容量结论。B=32 从不可行变为可行，会连带改变第 3 章容量表、第 4.5 节流水实验的可跑档位与第 5.3 节的瓶颈判断。应对是先用 `phase_capacity_table.py --kv-bits 8` 重算全档容量，再据此决定哪些泳道可以跑，报告中所有引用 B=32 的段落逐处核对。

　　第四个风险是 INT4 与 FP8 峰值是工程假设。INT4 按 4 倍 INT8 得到 196.608 TOPS，FP8 按与 INT8 共用网格得到 49.152 TFLOPS，两者都未获厂商书面确认。应对是把假设写进附录参数表并标注“待厂商确认”，roofline 同时给出假设值与保守值，结论不依赖单一倍率。

　　第五个风险是设计目标与当前器件规格混写。64 FP8 TFLOPS、2 TB/s、51.2 GB/s 是 1 GHz 设计目标，不是 750 MHz 当前器件。应对是把设计目标单列一栏或明确标注，当前规格行只写 49.152、0.8 TB/s 与查表主机峰值。

　　第六个风险是测试与历史报告被误改。把 1250 夹具全局替换成 750 会让“旧值必须拒绝”的反例消失；直接改 20261206 与 20261204 两份报告会让历史记录失真。应对是保留旧值测试夹具作为反例，历史报告不改正文，只在新版报告中说明修正。

## 四、非功能需求

　　可复现性要求新基准下的每一个数字都能由 TDF、M1、相位代价表字节与设备计数重新算出，同一份输入重复运行时延与容量逐位相同。基准表、导出脚本与模拟器校验必须使用同一组公式与容差，不能报告一套、代码一套。

　　可审计性要求每个硬件数字都带来源与适用前提。TDF 派生的峰值标 TDF 行号与公式，假设值标“工程假设，待厂商确认”，设计目标标“1 GHz 设计目标，非当前器件”，旧值标“已废弃”。报告附录参数表与 skill 的基准文件要保持同源，任何一处改动另一处同步。

　　兼容性要求 1e 单 Engine 分析路径、pimir 非厂商相位路径与 generic 硬件配置档案保持既有行为，旧相位代价表在 750 MHz 配置下显式拒绝而不是静默换算。历史报告与历史泳道产物保留原位，新版报告单独命名，不覆盖旧文件。

　　性能方面，新增校验只做常数次比较与一次除法，不引入可测的仿真开销；32 核实验的三条泳道与既有泳道共用编排与聚合脚本，不新建框架。文档方面，两个 skill 的基准文件、模板改动与旧值清单要在同一次改动内完成，不留“稍后补”。

## 五、验收标准

1. **回归判据**

　　flagos-pim-compiler 运行 `python -m pytest tests/ -x -q`，以改动前实际跑出的 pytest 基线为准，本次改动后新增与修改的用例全部通过，既有失败不增加。genesim 运行 `python -m pytest tests/sim/test_vendor_phase.py -x -q`，定向验证可加 `-n 0 --noconftest -p no:cacheprovider` 避免与同仓其他会话的 pytest 产物互相覆盖。涉及 1250 夹具的用例必须先红后绿，即先证明旧值会被拒绝，再证明新值通过。

2. **快速端到端验收**

　　在厂商工作区把 `frequencyOfNPM` 改成 750，按 W4A8 重编 prefill 与 decode 图，检查 M1 的 `configuration.frequency` 为 750；用新 M1 导出 pp32 相位代价表，检查 `cycle_period_ns` 为 1.3333、`staged_profiles.shape.dtype` 为 `int8`；把该表接到 `examples/tune/phase_bench_baseline.yaml` 的 `simulation.vendor_phase_file`，再跑 `scripts/run_phase_bench.sh baseline`，检查仿真能装载、不报频率或精度不一致，summary 能产出。快速验收不要求全量泳道，但要求从编译到仿真的最小链路走通。

3. **逐项验收条件**

　　R1 的验收是旧 1250 代价表被拒绝、新 750 代价表按 1.3333 纳秒换算、设备系数用新 M1 重新推导并回填。R2 的验收是单颗 SMPU 规格行、roofline、DIMM 设计变量基准三处都按 32K INT8 与 8K FP16 的 750 MHz 公式复算一致，旧值 1250、81.9、2 TB/s 在正文清零。R3 的验收是代价表 dtype 为 int8、线性层激活字节减半、KV 每 token 256 KiB、pp1 B=32 约 6.46 GB 可行、B=64 约 9.13 GB 不可行、报告标签写 INT8 激活与 KV。R4 的验收是三份 32 核配置能编译、容量通过、三条泳道跑完、报告表同时列 32 颗 SMPU 与 2、4、8 级流水。R5 的验收是两个 skill 的基准文件存在且一致、旧值校验命中、模板 docx 不再出现旧值。R6 的验收是新代价表与新系数身份可追、既有 40 条泳道除 pp1 的 B=64 外全部成功、另补 B=32 一条、新报告数字能指回聚合产物。

4. **性能判据**

　　主频从 1250 降到 750 后，厂商相位时延按 1.3333 纳秒换算，计算分量变为原来的 1.667 倍；DMA 分量按编译点 121.5 GB/s 与运行时 800 GB/s 的比值折算，比值从 3.95 变为 6.58。新报告不得用旧报告的 74.13 tok/s、13.489 ms 等数字等比缩放冒充新结果，所有性能数字必须来自 750 MHz 与 W4A8 的新泳道。32 核实验在同一 32 颗芯片、同一批量、同一输入输出形状下比较 2、4、8 级流水，报告给出总时延、全 token 吞吐、输出 token 吞吐与 TPOT 四项，并说明容量门禁是否限制了某些档位。

5. **不回归判据**

　　pimir 域与 1e 单 Engine 分析路径的既有行为不得改变，generic 硬件配置档案不消费 CEVA 专属字段，旧相位代价表在旧配置下仍可复现历史结果但不能进入 750 MHz 新配置。历史报告 `docs/面向CEVA的模拟器性能瓶颈分析报告-20261206.docx` 与 `docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204.docx` 不被覆盖，旧报告中的 1250、81.9、2 TB/s、FP16 KV 作为历史事实保留，只在新版报告与勘误说明中纠正。

## 六、调研补充信息

　　本地厂商资料给出了明确的目标级乘加数量。`/home/jgfeng/ceva/392111_E2E_Llama2_package/full_release_package/gc_release_package/vbu_targets/NPRM/m32k_vpu500_dtcm64_8m_1024k_4e/NPM_SP100.tdf` 第 155 至 166 行记录 4 个 Engine、32K INT8 MAC、8K FP16/BF16 MAC；同目录下的 m8k 单 Engine 为 8K INT8 与 2K FP16，m16k 双 Engine 为 16K INT8 与 8K FP16，m64k 八 Engine 为 64K INT8 与 32K FP16。每 Engine 的 INT8 恒为 8K、FP16 为 2K 或 4K，说明 TDF 的 INT8 数量是整颗 SMPU 的总量，不是每 Engine 的数量。该结论的适用前提是 TDF 与当前活动目标一致，若厂商更换目标文件需要重新核对。

　　按该结论，750 MHz 下 FP16 为 8K 乘 2 乘 0.75G 等于 12.288 TFLOPS，INT8 为 32K 乘 2 乘 0.75G 等于 49.152 TOPS，INT4 按客户给出的 200 INT4 TOPS 为 4 倍 INT8 等于 196.608 TOPS。厂商在 2026-12-08 的反馈里把“4 乘 8192”写成 FP16，与自家 TDF 的 8K FP16 冲突；本文以机器可读的 TDF 为准，把 81.9 与 49.15 归为 INT8，把 20.48 与 12.288 归为 FP16，并把这处冲突列入待确认事项。

　　片内带宽 0.8 TB/s 由客户在 2026-12-08 确认，适用于当前 750 MHz 器件；上一版报告的 2 TB/s 没有厂商来源，且与 0.8 TB/s 相差 2.5 倍，不能作为当前规格。64 FP8 TFLOPS 约等于 32K 乘 2 乘 1.0 GHz，属于 1 GHz 设计目标，报告若保留必须与当前规格分栏。

## 七、本轮实测对既有结论的修正

1. 原结论“单颗 SMPU 片内 2 TB/s”不成立，实测与客户确认是 0.8 TB/s，依据是 2026-12-08 客户答复与上一版报告自己使用的 800 GB/s 折算档。  
2. 原结论“FP16 峰值 81.9 TFLOPS”不成立，81.9 是 32K INT8 乘 2 乘 1.25 GHz 的整数峰值，FP16 在 1250 MHz 是 8K 乘 2 乘 1.25G 等于 20.48 TFLOPS，在 750 MHz 是 12.288 TFLOPS，依据是 TDF 第 161 与 166 行。  
3. 原结论“相位代价表按 8 位激活编译”不成立，现有代价表 `staged_profiles.shape.dtype` 是 float16、线性层输入输出按 2 字节每元素，实际是 W4A16，依据是 `genesim/models/llama2_7b_vendor_phase_in256_pp32.json` 与 `docs/techdoc-ceva-perf-bottleneck-20261205.md` 第 203 行。  
4. 原结论“1250 MHz 是 GS 编译点、750 MHz 只给旧链路”不成立，厂商确认 1250 是配置错误，下一次评测统一 750 MHz，依据是 2026-12-08 厂商反馈。  
5. 原结论“KV 按 FP16、B=32 不可行”在 KV 改 INT8 后不成立，pp1 B=32 从 9.132 GB 降到约 6.46 GB，变为可行；B=64 仍约 9.13 GB，仍不可行。  
6. 原结论“M1 weight_bit_count=8 与 W4A8 权重位宽一致”不成立，M1 的 8 是全局配置，逐层线性权重实测 4 比特、lm_head 8 比特，应以 `layer_weights_byte_count` 为准。  

## 八、待确认事项

1. FP8 峰值按与 INT8 共用 32K 网格暂记 49.152 TFLOPS，若厂商确认 FP8 是 INT8 的 2 倍则改为 98.304，需要厂商给出 FP8 乘加数量与时钟。  
2. INT4 峰值按 4 倍 INT8 暂记 196.608 TOPS，客户说法约 200 INT4 TOPS，需要厂商书面确认倍率与是否与 INT8 共用累加器。  
3. KV 的量化缩放因子默认按张量取，若厂商编译产物按头取或按 token 按头取，报告只在容量拆分备注说明，增量小于 0.1% 或 1.6%，不改变结论，但需要厂商给出实际格式。  
4. W4A8 与 KV INT8 是否同时覆盖 prefill 与 decode 两张图，KV 的缩放因子是每层 K/V 各一个还是每头一个，需要厂商给出编译产物说明。  
5. 厂商反馈写“4 Engine 乘 8192 FP16 MAC/Engine”，与 TDF 的 8K FP16 总量差 4 倍，需要厂商确认是 TDF 写错还是反馈把 INT8 写成了 FP16；本文暂以 TDF 为准。  
6. 并行任务 `docs/design-vendor-unmapped-ops-cost-20261208.md` 的 R4 与验收数字仍按 1250 MHz、202.5 GB/s，需要先改成 750 MHz、121.5 GB/s 再实施，否则会与本需求冲突。  

## 九、附原始需求描述

背景：
当前已完成存算一体编译器整体框架，同时进行了多轮的ceva性能瓶颈分析。当前硬件厂商提出一些硬件参数配置错误以及性能异常问题，需要进一步分析。

目标：
把当前硬件厂商提到的硬件参数配置错误或者性能异常问题确认和修复。
1）SMPU当前配置4 Engine x 8192 FP16MAC/Engine，编译点1250MHz,FP16 峰值 81.9TFLOPS (4x8192x2x1.25G);容量8GB，需要把其中的主频1.25G调整为750M，下次性能评测生效；
2）当前量化权重INT4,激活按照INT8算，下次性能评测生效；
3）测量同核心数不同流水长度的性能，例如：32核心，2*16，4*8，8*4，待ceva硬件拟合没问题后进行；
4）前一版的性能瓶颈分析书中单颗SMPU里面写的是2TB/s片内，存在问题。

思路：
涉及代码仓库：
 /data/fjg/flagOS/flagos-pim-compiler  图编译器代码仓库
/data/fjg/flagOS/genesim  模拟器代码仓库
/data/fjg/flagOS/flagOS-installers/FlagTree  算子编译器代码仓库

/data/fjg/ceva ， ceva硬件仿真器代码仓库

重点关注flagos-pim-compiler和genesim仓库中最近提交2-3个patch，也就是llama2 7b ceva性能瓶颈相关代码。尤其是：/data/fjg/flagOS/flagos-pim-compiler/docs/面向CEVA的模拟器性能瓶颈分析报告-20261206.docx，/data/fjg/flagOS/flagos-pim-compiler/docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261204.docx，他们所说的就是这些问题。

我后续准备利用：/home/jgfeng/.claude/skills/ceva-perf-ana，ceva-single-dpu-perf，这两个skills，来生成单颗SMPU以及面向CEVA的模拟器性能瓶颈分析报告进行调整。可能会修改/flagos-pim-compiler，genesim等实际开发代码仓库，也可能修改ceva-perf-ana，ceva-single-dpu-perf skills本身，或者skills参考的引用模板。

请仔细分析相关源码，看看怎么修改。

后续确认：
1）片内带宽就是 0.8 TB/s；
2）KV 也都是 INT8；
3）INT8 峰值按 49.15 TOPS/SMPU 确认；INT4 按 4 倍 INT8 暂记；FP8 按工程经验先定义；都按 750 MHz 计算。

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
| 相位代价表 | 厂商逐算子周期与字节的实测表，代码中称 sidecar | 一 |
| 设备对齐系数 | 厂商设备仿真周期除以分析器周期的比值，用于修正相位代价表 | 一 |
| GS 编译器 | 厂商图编译器 | 一 |
| L2A 分析器 | 厂商逐层周期与字节分析器 | 一 |
| M1 | 厂商 L2A 输出的配置与性能 JSON | 一 |
| TDF | 厂商目标硬件描述文件 | 一 |
| 编译点 | 厂商工具链导出周期时采用的硬件假设 | 一 |
| 1e/4e | 单 Engine 与四 Engine 配置 | 一 |
| 部署位宽 | 权重在器件上实际占用的位数 | 二 |
| per-tensor scale | 整个张量共用一个量化缩放因子 | 二 |
| per-head scale | 每个注意力头一个量化缩放因子 | 二 |
| 流水长度 | 本文指流水并行级数 PP | 二 |
| TP | 张量并行，把一个矩阵切到多颗芯片 | 二 |
| 单 DIMM | 一条内存条，含 16 颗 SMPU | 二 |
| roofline | 用算力上限与带宽上限估算性能下界的方法 | 一 |

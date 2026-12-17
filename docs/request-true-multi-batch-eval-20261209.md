# 需求文档：真多 batch（closed batch）评测接入

> 文档编号：request-true-multi-batch-eval-20261209
> 创建日期：2026-12-09
> 关联项目：flagos-pim-compiler、genesim、FlagTree（评估链）
> 关联文档：request-multi-batch-20261121、design-multi-batch-20261121、techdoc-merge-ceva-multi-batch-20261205、request-vendor-unmapped-ops-cost-20261208

## 一、背景与问题

　　现有性能评估报告里的「多 batch」实际是多个并发请求：每条请求各自成组、互不合并，batch 维只体现为同时排队的请求数。两个仓库 2026-11-26 提交的多 batch 支持引入了真正的 closed batch：等长请求在仿真准入时合成一个组请求，prefill 一次执行 [B,S]、decode 合并为 B 行，算子按相位逐档出 M=B 与 M=B×S 的真实编译产物，权重复用与流水重叠因此进入时间模型。但这条路径只接在 `run_full_pipeline.py` 的 pimir 域，CEVA 相位评测链（tune 入口）没有打开组大小开关，报告也没有真 batch 的读数。

　　用户 2026-12-09 明确三点要求：第一，确认 750 MHz 硬件仿真器口径下 genesim 的 decode/prefill 拟合系数、逐层与逐指令代价是否已随硬件参数更新；第二，若需要准确拟合，是否要重跑 CEVA 并更新系数与代价；第三，把真正的多 batch 开关打开，在性能评估报告中加入真多 batch 评测，并在 ceva 开头的技能中写明多 batch 的定义区分。本文覆盖第三点（前两点见同日核查记录）。

## 二、功能清单

**F1 评测入口打开 closed batch 开关**
- 优先级：P0。tune 配置新增 `model.batch_size`（缺省不写，行为与现路径逐字节一致）。给出时：放置与算子编译按该档出 M=B、M=B×S 的真实产物；仿真生效配置写 `scheduler.execution_microbatch_size=B`，由 genesim 按 closed batch 组执行。
- 载入期校验：请求数必须整除组大小，成员等长、等输出长度、初始 KV 相同，不满足在编译前直接报错。

**F2 真多 batch 泳道与读数**
- 优先级：P0。整机新增 closed batch 泳道 B=2、4、8、16、32（64 请求，分别 32、16、8、4、2 组），机器规模与基线一致（32 DPU、32 级流水）；单颗 SMPU 新增同名五档（32 请求，全部层在一颗上串行），这是权重复用直接兑现的粒度。两族各带一条同链的组大小 1 参照（fitted-64、smpu-fitted-b1），与既有并发请求档（batch-2 到 batch-128）并列。
- 代价口径：走算子编译器逐档产物加 750 MHz 拟合表，不挂厂商相位黑盒。原因：厂商 GS 相位档位按单槽（query_tokens=1 / 256）编译，B>1 组形状没有对应档位，接入会按契约直接报错；厂商批量档位需 CEVA 按 B 重编，列为后续工作。

**F3 报告与技能区分两类 batch**
- 优先级：P0。报告把「并发请求」与「closed batch」分节定义、分表呈现：并发请求档只增加排队与利用率，权重复用不生效；closed batch 档把 B 条等长请求合成一个执行单元，权重装载按 M=B 摊薄、KV 与激活按槽位放大。
- `ceva-perf-ana` 与 `ceva-single-dpu-perf` 两个技能加入真多 batch 评测要求与定义区分，后续评测必须两类都跑。 

**F4 750 MHz 口径核查记录**
- 优先级：P1。核查结论落盘：设备对齐系数、sidecar 逐层周期与厂商分析器产物的绑定关系；确认现有 B=1 评测无需重跑 CEVA，B>1 厂商档位需重编。

## 三、非功能需求

- 不写 `model.batch_size` 时生效配置与执行行为与原来一致；缓存键含源码摘要，代码改动后按既有设计换键重跑，不属于行为变化。
- 不引入投机开关：组大小只有一个入口，编译与仿真成对生效，不提供只开一侧的配置。
- 失败前置：组前提不满足在编译前报错，不把问题留到仿真准入。

## 四、验收标准

1. `python -m pytest tests/ -q -k "tune"` 全部通过；新增配置解析、组前提校验、导出批次与仿真开关用例。
2. closedbatch-2/4/8/16/32 五条泳道（64 请求）与 smpu-closedbatch-2/4/8/16/32 五条泳道（32 请求，单颗 SMPU）在真多 batch 路径下成功产出 summary.json 与 best.json；`batch_metrics.json` 出现且组数等于请求数除以 B；两条同链参照 fitted-64 与 smpu-fitted-b1 同样产出结果。
3. 报告新增真多 batch 表格与定义段，两类 batch 的读数并列；技能文档已更新。
4. 既有并发请求泳道的生效配置不写组大小（用例断言缺省为 1）。

## 五、不做的事

- 厂商相位黑盒的 B>1 档位（需 CEVA 按批量重编 GS 图并重跑分析器，另立任务）。
- 连续 batching、抢占、变长 padding。
- FlagTree 算子编译器本体改动：逐档产物沿用已提交的多 batch 能力，不新增编译特性。

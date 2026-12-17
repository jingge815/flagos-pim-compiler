# 实施进展文档：KV INT8 落到编译产物与运行时

> 文档编号：implement-kv-int8-runtime-20261210
> 创建日期：2026-12-10
> 关联需求文档：request-kv-int8-runtime-20261210
> 关联设计文档：design-kv-int8-runtime-20261210
> 关联项目：flagos-pim-compiler（主仓）

## 一、实施概述

　　把 KV INT8 从「只在容量账本里折算」做成实物：档案 `ceva.kv_bits` 为 8 时，KV 布局、三区偏移、常驻台账、执行计划都按每元素 1 字节，每层带一对标定出来的 K、V scale；运行时写入时量化、读出时反量化。容量账本里按位宽折算的做法随之删除。genesim 没有改动。

### 1.2 完成标准

- int8 档案下编译，KV 字节数是 2 字节口径的一半；16 位档案的产物逐字节不变。
- 运行时落盘的是 int8，读回按 scale 还原。
- 单颗 SMPU 合批组大小 32 档通过容量门禁并出数。

### 1.3 实施结论

　　五条需求全部完成，代码与测试已落地，两仓改动未提交。

## 二、任务完成清单

| 任务ID | 任务描述 | 完成状态 | 备注 |
|--------|----------|----------|------|
| K1 | KV 规格支持 int8 与每层 scale | 已完成 | `KVRegionSpec.kv_scales` 与校验 |
| K2 | 标定入口 `kv_scales_for_deployment` | 已完成 | 复用既有的固定语料标定 |
| K3 | 编译入口透传 scale，命令 payload 带类型与 scale | 已完成 | `compile_llama2(kv_scales=...)` |
| K4 | 运行时量化与反量化 | 已完成 | `kv_quantize`、`kv_dequantize`，`pim.kv_cache` 按 i8 编译 |
| K5 | 容量账本删除 `kv_bits` 折算 | 已完成 | 账本只记实物字节 |
| K6 | 三个编译入口按档案接线，KV 位宽进编译身份 | 已完成 | tune、旧单次链路、容量表脚本 |
| K7 | 组大小 32 档重跑与报告更新 | 已完成 | 12 条泳道全部出数，其余 11 条与落地前逐位相同；两份报告已重新生成，见第五节 |

## 三、代码改动详情

| 文件 | 改动 | 任务ID |
|------|------|--------|
| `memory/kv_layout.py` | `_NP_DTYPE` 加 int8；`KVRegionSpec.kv_scales` 与 `_validate_scales`；两个构造函数透传 `kv_scales`；`format_kv_layout` 打印类型与 scale | K1 |
| `quant/calibration.py` | 新增 `kv_scales_for_deployment` | K2 |
| `runtime/compile.py` | `compile_llama2` 新增 `kv_scales` | K3 |
| `runtime/kernels.py` | `sdpa_kv_info` 带 `kv_dtype`、`k_scale`、`v_scale`，scale 取自持有本层的 DPU；新增 `kv_quantize`、`kv_dequantize`；`sdpa_kernel` 读写分支 | K3、K4 |
| `memory/mem_planner.py` | `tensor_pu_usage` 删 `kv_bits` | K5 |
| `genesim_bridge/placement_export.py` | `validate_tensor_pu_capacity` 删 `kv_bits` | K5 |
| `contracts/hardware_profile.py` | `compile_profile_sha256` 加入 KV 部署位宽 | K6 |
| `tune/steps.py` | `_real_compile` 传 KV 宽度与 scale | K6 |
| `scripts/export_pp_placement.py`、`scripts/phase_capacity_table.py` | 同上；容量表删 `--kv-bits` | K6 |

## 四、测试验证结果

| 文件 | 新增或调整 | 判据 |
|------|-----------|------|
| `tests/test_kv_layout.py` | 新增 5 例 | int8 字节数减半、地址按 1 字节；缺 scale、scale 非正、浮点带 scale 被拒；scale 按层切分；int8 缓存落盘 1 字节 |
| `tests/test_quant_calibration.py` | 新增 1 例 | 16 位返回 None，8 位返回截到 fp16 的 scale，其它位宽报错 |
| `tests/test_kernels.py` | 新增 3 例（含流水并行下 scale 取自持有本层的 DPU），1 例的 payload 补 `kv_dtype` | 量化往返；int8 注意力内核落盘与读回；流水并行时 scale 取自持有本层的 DPU |
| `tests/test_executor_batch.py` | 新增 7 例 | 编译产物、scale 必填、B=1 与 B=2 对量化参考对齐、MRAM 行等于 fp16 运行时的同一行量化、两级流水各带本层 scale、正式导出链按 int8 规划 |
| `tests/test_mem_planner.py` | 新增 1 例，1 例参数化 | int8 台账记实物字节；与 genesim 的 KV INT8 审计相等 |
| `tests/test_placement_export.py` | 1 例替换 3 例 | 容量门只比实物字节 |
| `tests/test_hardware_profile.py` | 新增 1 例 | KV 位宽改编译摘要 |
| `tests/test_tune_steps.py` | 新增 1 例，3 例补标定替身 | 编译入口按档案传 KV 宽度与 scale |
| `tests/test_executor_llama2_7b.py` | 新增 1 例，两个夹具共用装载函数 | 7B 规模的 int8 对拍 |

- 快速全量回归：`python -m pytest tests/ -q -k "not llama2_7b" -p no:cacheprovider`，通过 2829 条、跳过 9 条（188 秒）；上一版 2807 条，多出的 22 条即上表新增。补上导出链用例后为 2830 条。
- 定向验证加 `--noconftest` 时不要跨文件合跑：conftest 里恢复梯度开关的夹具被关掉后，另一个文件留下的关闭梯度状态会改变 `torch.export` 的图，`tests/test_placement_export.py` 有一例因此报集合通信边数 8 而不是 6。带上 conftest 重跑通过，不是回归。
- 容量表在 7B 上重跑（六个流水深度、B=64、权重按部署位宽）：新代码不再折算，输出与 12-08 按 `--kv-bits 8` 折算记账保存的表逐字相同，pp1 的 B=64 仍是 9.132 GB 不可行。
- 7B 的 int8 用例：`tests/test_executor_llama2_7b.py` 里新增 1 例，判据是每一步上运行时相对量化参考的差不超过量化扰动的四分之一；实测比例为 prefill 的 mean 4%、max 2%，两个解码步的 mean 6% 与 7%、max 9% 与 10%。
- 7B 全量回归：`python -m pytest tests/ -q -k llama2_7b -n 4 -p no:cacheprovider`，49 条全部通过（3134 秒），其中 1 条是新增的 int8 对拍，其余 48 条走 2 字节 KV 的原路径，行为不变。

## 五、泳道与报告

　　KV INT8 落地后重跑了 12 条真多 batch 泳道（`scripts/run_phase_bench.sh closedbatch`），另抽查 1 条厂商相位泳道。读数如表 3 所示。

表 3　KV INT8 落地后的泳道读数

| 泳道 | 负载 | 总时延 s | 首 token 时延 s | 每 token 时延 ms | 输出 tok/s | 与落地前比 |
|------|------|----------|-----------------|------------------|------------|------------|
| `fitted-64`（整机参照） | 整机 64 请求，组大小 1 | 168.15 | 40.12 | 2019.8 | 24.36 | 逐位相同 |
| `closedbatch-2` | 整机，组大小 2 | 134.64 | 58.68 | 1199.7 | 30.42 | 逐位相同 |
| `closedbatch-4` | 整机，组大小 4 | 145.95 | 96.34 | 784.1 | 28.07 | 逐位相同 |
| `closedbatch-8` | 整机，组大小 8 | 236.51 | 171.65 | 1020.3 | 17.32 | 逐位相同 |
| `closedbatch-16` | 整机，组大小 16 | 424.88 | 322.10 | 1615.9 | 9.64 | 逐位相同 |
| `closedbatch-32` | 整机，组大小 32 | 801.80 | 623.46 | 2810.3 | 5.11 | 逐位相同 |
| `smpu-fitted-b1`（单颗参照） | 单颗 32 请求，组大小 1 | 1367.41 | 620.63 | 11850.8 | 1.50 | 逐位相同 |
| `smpu-closedbatch-2` | 单颗，组大小 2 | 1029.78 | 610.68 | 6650.8 | 1.99 | 逐位相同 |
| `smpu-closedbatch-4` | 单颗，组大小 4 | 861.71 | 606.22 | 4054.4 | 2.38 | 逐位相同 |
| `smpu-closedbatch-8` | 单颗，组大小 8 | 801.62 | 604.96 | 3120.5 | 2.55 | 逐位相同 |
| `smpu-closedbatch-16` | 单颗，组大小 16 | 785.72 | 606.30 | 2845.4 | 2.61 | 逐位相同 |
| `smpu-closedbatch-32` | 单颗，组大小 32 | 778.53 | 610.93 | 2660.3 | 2.63 | 新出数，落地前被容量门禁拒绝 |
| `batch-32`（抽查，厂商相位链） | 整机，并发 32 | 65.04 | 6.54 | 921.8 | 31.49 | 逐位相同 |

　　「逐位相同」指 `summary.json` 的全部字段相等。读数不变的原因是拟合链的算子编译产物里，读 KV 的矩阵乘本来就按 i8 计，本需求只改了 KV 的实物字节与容量门禁。落地前的泳道目录归档在 `test-results/ceva-phase-bench/_pre_kvint8_20261210/`。

　　组大小 32 是唯一由拒绝变为出数的档。编译期容量表如表 4 所示。

表 4　单颗 SMPU 组大小 32 的规划占用（32 个槽位）

| 分项 | 占用 GB |
|------|---------|
| 权重 | 3.50 |
| KV | 2.68 |
| 激活 | 0.58 |
| 内核 tile | 0.82 |
| 合计 | 7.58 |
| 预算 | 8.00 |
| 余量 | 0.42 |

　　单颗 SMPU 上，组大小 32 的每 token 时延比不合并的参照低 78%，总时延少 43%。与组大小 16 相比，每 token 时延只再降 6.5%，总时延只再少 0.9%，权重复用到组大小 8 封顶之后增益已经很小。

　　42 条厂商相位泳道没有重跑，只抽查了 `batch-32`。依据有两条：它们的 KV 槽数都是 1，计时不经过 INT8 的 KV；七张容量表用新代码重跑后与 12-08 保存的逐字相同。

　　两份报告已重新生成，文件名与版本标签仍是 20261209，证据里写明数据版本 2026-12-10。

| 报告 | 改动 | 校验 |
|------|------|------|
| `docs/面向CEVA的模拟器性能瓶颈分析报告-20261209.docx` | 概述里未能实测的从两处改为一处；2.2 节评测条件改为 KV 按 INT8 即每元素 1 字节规划；表 2 的 T10 行；4.6 节表 16 补上组大小 32 并加容量句；附录 A 的位宽行；附录 B 的容量表命令去掉已删除的 `--kv-bits`，16 位对照改用 1e 档案 | 底稿校验与成稿审计都是 0 错误 0 警告 |
| `docs/单颗SMPU与Orin-Nano端侧推理对比-llama2-7b-20261209.docx` | 第 5 节表 4 补上组大小 32；结论段改为容量放得下并给出规划占用；证据 [5] 补容量表的来源；第 1 节「本版有三处变化」改为四处 | 0 错误 0 警告 |

　　重新生成时顺带更正了主报告 3.2 节的一处数字：FP16 权重下 pp1 的「权重加内核 tile」原写 13.942 GB，那是含 KV 与激活的合计，改为权重与 tile 两项之和 13.757 GB，结论不变。

## 六、实施问题与偏差

| 编号 | 问题 | 根因 | 处置 |
|------|------|------|------|
| I1 | 流水并行下编译 7B 报 `KeyError`，层号取不到 scale | `sdpa_kv_info` 从第一台 DPU 的规格取 scale，而流水并行时每台 DPU 只持有部分层。小模型用例是纯张量并行、每台都有全部层，没有暴露 | scale 取自持有本层的 DPU；补内核单测与两级流水的小模型用例。由容量表脚本在 7B 上实跑时发现 |
| I2 | 小模型 int8 对拍在解码步差到 0.76 | 用例的顺序错误：先把新生成的 token 接进序列再算参考，参考多看了一步 | 先比参考再接 token |
| I3 | 小模型上「已分配字节减半」的断言不成立 | 一个 K 或 V 子块只有 128 字节，被对齐填充到 256 字节 | 断言改比不含填充的字节数；真实模型的子块是 40 KB，不受影响 |
| I4 | 小模型上落盘行与 PyTorch 参考行的量化结果不相等 | 运行时与 PyTorch 的 K、V 有 fp16 级差别，落在取整中点附近的元素整数码差 1 | 判据改成与同一运行时的 fp16 版本逐元素比：落盘行等于 fp16 落盘行按 scale 量化 |
| I5 | 7B 的 int8 输出对量化参考的逐元素差超过 max<0.2（prefill 最大 0.59） | 同 I4 的放大：scale 由少数 outlier 定，典型 K、V 元素只占约 6 个整数码，运行时与 PyTorch 的 fp16 微差落在取整中点附近就让整数码差 1；逐层比较落盘的 int8 码，第 0 层只有 0.07% 不同、越深越多，两侧平均码值相同 | 7B 用例改用相对判据：每一步上运行时相对量化参考的差（mean 与 max）不超过量化本身扰动的四分之一。实测比例：prefill 为 mean 4%、max 2%，两个解码步为 mean 6% 与 7%、max 9% 与 10%。逐元素的精确判据留在小模型 |
| I9 | 诊断脚本三次给出错误结论（解码步差到 35） | 脚本的错：torch 张量当 numpy 用；序列长度不齐不能存成数组；解码步的参考是整段序列的 logits，没取最后一个位置就与运行时广播相减 | 每次都回到保存下来的原始输出重算。教训是诊断脚本出错时数字看着也像真的，异常大的差值先怀疑量法 |
| I6 | 三个既有 tune 用例失败 | 它们用假模型走编译入口，现在会碰到真实标定（要读分词器） | 用例里给标定加替身，标定本身由单独的用例覆盖 |
| I8 | 12 条泳道发射后在编译入口全部失败，报 `export_placement_for_strategy() got an unexpected keyword argument 'kv_scales'` | tune 把 `kv_scales` 传给导出函数，而导出函数的签名里没有这个参数（只接进了 `compile_llama2`）。tune 用例把导出函数替换掉了，小模型用例直接调 `compile_llama2`，没有任何用例走过真实的导出路径 | 导出函数补上 `kv_scales` 并透传；新增走真实导出链的小模型用例（sidecar 的 KV 字节减半、规格带 scale）。失败的泳道目录清掉后重新发射 |
| I10 | 组大小 32 的泳道编译用了 2 小时 45 分 | `runtime/exec_plan_gen.py` 的 `_deps_of` 对每条重分布边逐一扫描同一地址上登记过的全部写命令，调用量随组大小平方增长。用组大小 8 的副本采样，`overlap` 被调用 28.6 亿次。组大小 4、8、16 的编译耗时约为 3、11、42 分钟，落地前那一轮是 4、15、49 分钟，属既有问题 | 本次不改：泳道在跑时不能动进入源码指纹的文件，改依赖表还会改执行计划的内容。列为后续事项 Q2 |
| I7 | 每次编译多一段标定时间 | 标定要在 7B 上跑 6 条短语的整模型前向，线程数少时慢：泳道脚本的线程数为 2，实测 56 秒；测试进程导入了 `runtime.kernels`、线程数被限成 1，实测 100 秒 | 接受：相对泳道全程（小时级）可以忽略 |

## 七、后续与待确认事项

| 编号 | 事项 | 状态 |
|------|------|------|
| Q1 | 两仓改动未提交 | 等用户下令 |
| Q2 | 合批图编译里的二次方依赖扫描（`_deps_of`） | 待用户裁决是否优化；优化后要重跑真多 batch 泳道确认读数不变 |
| Q3 | 厂商批量档，即组大小大于 1 的厂商 GS 图 | 未开始，需厂商工具链；补编后真多 batch 泳道按厂商来源重跑 |

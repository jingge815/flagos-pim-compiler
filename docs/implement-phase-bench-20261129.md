# 实施文档：phase 域六类瓶颈扫描矩阵与新性能评估报告

> 文档编号：implement-phase-bench-20261129
> 创建日期：2026-11-29
> 关联需求：request-ceva-perf-bottleneck-20261121（R3/R4/R5）；request-phase-op-eval-20261125（核心目标 6 端到端后的评估面）
> 关联裁决：implement-phase-op-eval-20261125.md Q10（本轮用户排期并拍板路线，见 1.1）
> 关联仓库：flagos-pim-compiler（main，未提交）、genesim（fjg-dev，未提交）；FlagTree 零改动

## 一、任务与裁决

Q10（当前 phase 域六类扫描矩阵）由用户于 2026-11-29 排期，三项裁决：

| 裁决点 | 用户拍板 | 含义 |
| --- | --- | --- |
| 基准路线 | 补编非 1024 prefill 档 + 设备校准 | 保住冻结基准 64 请求/输入 128/输出 256，报告与旧域可对照 |
| 黑盒扫描 | 参数化换算，显式实验模式 | Engine 内黑盒按时钟/带宽分量缩放，编译点恒等，默认关闭零回归 |
| 并行架构（19:20 修正） | **图编译层无 TP（tp=1）** | 单 DPU=1 Engine（量产 32K≈临时 4×8K 总算力），Tensor 并行由厂商编译器 Engine 内固化（sidecar 黑盒已含），图编译器只能做 PP。策略族=机器规模：基线 (64,64)、(32,32)、(16,16)；vendor 黑盒代价不按 1/num_parts 折算。此前多 TP 泳道（tp16_pp4 基线等）全部作废重跑 |

### 1.1 补编档位从 128 改为 256 的实测原因

输入 128 对应的 prefill=128 档被厂商 L1A 分析器拒绝：`ceva_test_app.analyze()` 退出码 1，
无错误详情（厂商 build_utils.py 的错误处理路径自身有 `ini_files_dir_primary` 未定义的
NameError，掩盖了真实原因）。同管线下 prefill=256 编译成功（266 秒），decode 图在
128 窗口也成功——拒绝是 prefill=128 形状特有的约束（疑与 seq<head_dim 约束或分组参数
相关，已列入厂商咨询清单）。因此基准负载为「输入 128 padding 到 256 执行」（固定形状
编译图的真实部署形态），decode 窗口沿用 1024 档（KV 最大 511 ≤ 1023）。

## 二、代码改动

### 2.1 vendor 黑盒参数化换算（两仓 + 契约）

- `contracts/hardware_profile.py`：新增可选画像字段 `vendor_phase_scaling`
  （{frequency_mhz, ddr_bandwidth_gbs} 至少一项；None=不换算）。未设置时
  `to_json` 不输出该键——既有画像 JSON 形态与内容摘要逐字节不变；
  `genesim_overrides()` 仅在设置时下发 `scheduler.vendor_phase_scaling`。
  换算档不进 `_COMPILE_FIELDS`：扫描点复用编译产物、只重仿真。
- `genesim/src/config_loader.py`：scheduler 新键装载校验（键集与正有限数）。
- `genesim/src/scheduler/gene_sim_scheduler.py`：装载时把逐档编译点 DDR 带宽
  （hardware_context 的 ddr_bytes_per_cycle×frequency，=202.5 GB/s）落进
  `Operator.vendor_phase_cycles` 的 `compile_ddr_bandwidth_gbps`；仅当换算启用
  时要求该锚点存在（旧 sidecar 固定黑盒路径不受影响）。
- `genesim/src/vpu/vpu.py`：`_vendor_phase_metrics` 按分量换算——
  `scale = (1-w_dma)×(1250MHz/f) + w_dma×(202.5GB/s÷BW)`，
  `w_dma = clamp(dma_cycles/engine_cycles, 0, 1)`。编译点严格恒等；TP 分片
  折算对 engine/dma 同除 num_parts，比值不变，换算语义在分片上保持。
- `genesim/src/ir/model_ir.py`：TP 分片携带 `compile_ddr_bandwidth_gbps`。
- 运行身份（影响计时的生效配置必须进身份树）：两仓镜像 schema v2→v3，新增
  `vendor_phase_timing`（frequency_mhz/ddr_bandwidth_gbs，未设置键登记 -1.0
  哨兵）。历史 v2 身份按世代拒比（既定语义）；GT v2 重放包 `--simulate` 用当前
  代码重放，数值与冻结基线一致（12.938 s / 159.689 全词元 tokens/s），证明
  默认路径零行为变化。

### 2.2 异窗口档位补编链路

- `gml_bridge/ceva.py`：`export_ceva_bundle`/`generation_digest` 增加 `max_seq`
  参数（进摘要，不同窗口的图不能混包）；`align_to_vendor`/`check_fields` 增加
  `seq_pair` 窗口感知比较——形状按位允许「我方=编译窗口、厂商=参考 1024」，
  标量整数（global_pooling_group_size 等随序列长度走的组大小）同规则，
  其余逐位严格相等（head_dim=128 与 seq=128 的值碰撞由按位判定避免）。
- `scripts/export_gml.py`：`--ceva-max-seq`（默认 1024；tp2 只支持 1024）。
- `scripts/export_phase_costs.py`：`--bundle` 可重复给出、与 `--profile-json`
  逐对成组（单 bundle 广播全部 pass，向后兼容）——补编异窗口档位时每个
  pass 用产出该 M1 的 bundle。
- `genesim/scripts/trace_generator.py` + `src/ir/trace_ir.py`：
  `--padded_query_len`（固定形状 prefill 请求的 padding 后执行 Tq）。

### 2.3 扫描矩阵基建

- `examples/tune/phase_*.yaml` 13 份：baseline/single/strategy×4/带宽/DDR/
  时钟等比/时钟恒定带宽/通信/HOST 带宽阶梯/路由模式。全部 4e 画像 +
  in256 双档 sidecar + 形状匹配负载。
- `scripts/run_phase_bench.sh`：阶段→任务单一映射（同 run_ceva_bench.sh 纪律）。
- `scripts/tokens_target_roofline.py`：`--per-core-bandwidth-gbs` 显式覆盖
  （phase 域用编译点 202.5，缺省保持旧链路拟合斜率口径）。
- `.gitignore`：`test-results/ceva-phase-bench/` 交付白名单（与 ceva-bench 同构）。

## 三、产物链（2026-11-29 现场）

| 步骤 | 命令 | 产物 |
| --- | --- | --- |
| @256 整包导出 | `python scripts/export_gml.py --ceva-max-seq 256 --ceva-reference <ref> --use-opcompiler --out-dir /data/fjg/ceva/bundles/ours_in256_20261129` | 65 图 complete=true |
| prompt@256 厂商编译 | 厂商工作区 `compile_gml.py bundles/ours_in256_20261129 runs/ours_in256_20261129 prompt/model_layers_0_prompt_v2` | M1 `profile_relay2gml_graph_29-11-114030_*.json` + main.log（266s 成功） |
| in256 sidecar | `export_phase_costs.py --bundle ours_20261126 --profile-json <decode M1> --main-log <decode M3> --bundle ours_in256_20261129 --profile-json <prefill256 M1> --main-log <prefill256 M3> --ir ... --placement ... --out genesim/models/llama2_7b_vendor_phase_in256.json` | 844 层 / 204 映射 / gaps 0；prefill 档 Σengine=2,620,437 cyc/层（≈@1024 的 256/1024，近线性） |
| 基准轨迹 | `trace_generator.py --fixed --num_requests 64/1 --input_len 128 --output_len 256 --is_prefill true --padded_query_len 256 --fixed_arrival_time_ns 0` | `traces/phase_bench_{64r,1r}_in128_pad256_out256.json` |
| 设备级校准 | 厂商工作区 `LM_LICENSE_FILE=27000@172.16.18.198 bash run_all.sh -n ours_in256_dev --gml-bundle bundles/ours_in256_20261129 -s 10 --token-check warn` | 进行中（约 12 小时级）；prompt 行 cycles → prefill@256 设备系数 |

## 四、测试

- 主仓：快速回归 **2577 passed / 9 skipped**（含新增：画像换算字段 3 例、
  多 bundle 配对 2 例、run_phase_bench 阶段分派 6 例）；GT v2 重放
  `--simulate` 数值一致（默认零回归的直接证据）。
- genesim：`test_vendor_phase`（新增 TestVendorPhaseScaling 9 例：编译点恒等/
  时钟/带宽/钳位/锚点缺失拒绝/身份哨兵）、`test_run_manifest`（v3 身份）、
  `test_config_loader`、`test_scheduler`、`test_hardware_profile` 全绿。
- 端到端冒烟（phase 域调优接线首次贯通，暴露并修复四处缺失）：
  - `vendor_phase_sha256` 不在 genesim `configured_artifact_hashes` 的
    `_ARTIFACT_PATH_FIELDS`（启动即拒）；
  - 不在 run_manifest 清单路径的 `_ARTIFACT_SNAPSHOT_ROLES`（仿真完成时
    拒）；
  - 不在 tune `HARDWARE_FIELDS` 扫描白名单（sweep 配置装载拒）；
  - `build_sim` 的 `overrides["scheduler"]` 整段覆盖丢掉画像下发的
    `vendor_phase_scaling`（契约校验「生效配置缺少…」拒载）——改为
    画像 scheduler 键并入本侧调度键（本侧值优先）。
- 单请求全链路（1r/输入128/补齐256/输出256）：vendor 标注 6528 算子、
  TP 展开 4672 分片，仿真 5m14s（257 前向），total_time_s=6.857、
  全词元 74.664 tokens/s、通信服务占比 35.3%。
- 策略泳道：pp8 首跑证明 vendor sidecar 的算子编译身份绑定随策略变化
  （224 算子 pimir 摘要不同），按两段式（缓存放置→重导 sidecar→复用
  编译缓存仿真）走通，pp8 sidecar 导出 gaps 0。
- 墙钟实测（矩阵规模依据）：phase 域 64r 单点约 5.6 小时（257 前向
  5m14s 折算），与旧域基线 9 小时（20:38→05:28）同量级——扫描矩阵
  必须点级并行（22 点同时跑）。
- 换算弹性冒烟（1r 单请求两点扫描）：DDR 供给 101.25→202.5→405 GB/s
  对应 total 7.471→6.857→6.551 s、吞吐 68.53→74.66→78.16 tok/s，
  单调性与幅度合理（DMA 分量主导 decode，通信占比 35% 封顶弹性）。

## 五、已知边界

- prefill=128 档被厂商分析器拒绝（1.1 节），列厂商咨询清单（含其错误处理
  NameError 掩码问题）。
- 参数化换算的适用边界：分量权重来自 sidecar 的 compute/dma 分解，设备系数
  乘在换算之前（比值不变）；换算在编译点恒等、不破坏设备标定锚点，但非编译
  点的换算值是模型外推（物理分量分解），非逐档厂商编译实测——报告按此声明。
- INT8 敏感档：Q10 既定裁决要求匹配精度的编译数据，本轮不缩放伪造；当前
  sidecar 域为 w4 权重+fp16 激活，精度档位差异列厂商咨询。
- 结构性算子（291 个 non-gml）沿用旧链路计费（round03 裁决），时钟/带宽扫描
  不改变其代价（genesim 侧 750 MHz 产品口径固定）。

## 六、待办

1. 设备级仿真完成后：prefill@256 设备系数回填 YAML/conf 镜像 → 全矩阵执行。
2. 汇总（aggregate --root ceva-phase-bench）+ roofline（--per-core-bandwidth-gbs
   202.5）+ techdoc 新报告。

## 七、矩阵执行与报告（2026-11-30 收尾）

- tp1 基线（32 DPU×32 级）：188.4 s / 全词元 173.93 / 输出词元 86.96 tok/s，
  访存 55.2%、通信 3.8%、利用率 7.5%；单请求 7.08 s / TPOT 22.5 ms / TTFT 1.35 s。
- 22 扫描点全部成功（aggregate --check-delivery 通过）：低带宽端物理单调
  （24→100 GB/s：236.1→133.8 s）；编译点以上平坦（DDR 五档 188.8~190.5 s）；
  时钟反常负敏感（500 MHz 等比最快 250.3 tok/s）；通信三子维度全部 ±2.7% 内。
- 策略：pp32>pp16>pp8 单调；tp2 对照 430.9 s（劣化 2.3×）；pp2(tp32) 容量不可行。
- 首要瓶颈判定：并发串行化（queue_wait 1498.8→336.5 s 崩落证据链、
  访存效率 0.13、单请求/饱和步长 15.4×），roofline 互证覆盖 138.8~244.9 含 100。
- 报告：docs/techdoc-ceva-perf-bottleneck-20261130.md（techdoc 技能，五部分+
  框架图+六表，数字逐项溯源落盘 JSON）。
- 中途修复三处：single 配置误继承 64r 轨迹（改 1r 重跑）；扫描配置残留 pp64
  sidecar 引用（统一 pp32）；bw24/bw50 误删目录（单独重启）。GT 模板链路段随
  读写分方向再生成，重放数字逐位不变，SHA256SUMS 连带重算。
- 最终回归：主仓 2583 passed / 9 skipped；genesim 受影响面全绿。

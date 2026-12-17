# 技术设计：CEVA性能评测口径闭合与补充实测

> 文档编号：design-ceva-perf-audit-20261210  
> 创建日期：2026-12-10  
> 关联需求：request-ceva-perf-audit-20261210

## 一、总体方案

以现有750 MHz厂商相位链为整机与单请求主数据来源，以带部署位宽的算子编译拟合链为closed batch数据来源。两条链分别标来源，不在同一绝对性能列中混比。新增prompt窗口走厂商重编与设备标定，带宽扫描复用当前基线sidecar，只改运行时带宽参数。

## 二、W4A8拟合轨迹

放置sidecar已有`weight_residency`策略。genesim在轨迹生成时为每个算子写`deployment_bits`：

| 字段 | 含义 |
|---|---|
| `weight` | GEMM权重部署位宽，线性层4、lm_head 8、其他默认16 |
| `activation` / `kv` | 从`ceva.activation_bits`与`ceva.kv_bits`读取，本轮均为8 |
| `weight_src2` / `activation_src2` / `kv_src2` | DMA指令的区间编码，用于选择对应位宽 |

PIMTrace的LOADN/STOREN求值只缩字节项，保留固定启动成本、循环成本与计算工作量。静态相位模板使用同一位宽；zone归因按各区实际部署字节重新归一；每token权重搬运由产物`n_extent×k_extent×element_bytes`再乘`weight/16`。`deployment_bits`进入轨迹编译签名，缺省不写时旧行为不变。

整机closed batch配置补齐`weight_residency`，避免只修正单颗SMPU一族。验收用手推小轨迹和真实decode_b2产物共同证明周期、字节与组执行同时变化。

## 三、prompt形状与系数

| 输入 | 输出 | prefill执行窗口 | decode KV窗口 | 复用策略 |
|---:|---:|---:|---:|---|
| 64 | 256 | 256 | 1024 | 有效输入64，复用in256双档sidecar与系数 |
| 128 | 128 | 256 | 1024 | 沿用现有主测试 |
| 256 | 64 | 256 | 1024 | 复用in256双档sidecar与系数 |
| 512 | 32 | 512 | 1024 | 新prefill图与新prefill系数 |
| 2048 | 64 | 2048 | 2112 | 新prefill、decode图及两档系数；4096槽在厂商Registry有L1 DMA边界错误，改用恰好覆盖2048+64的2112槽实测 |

每个新窗口生成32层图，组装成含prompt、decode、lm_head的完整65图包。厂商GC与L2A在750 MHz目标副本上运行，设备仿真产生计数后再导出sidecar。`apply_prefill256_factor.py --config`只回填指定配置，并按该配置引用sidecar的形状与相位周期核验，不允许把in256系数全局覆盖到其他窗口。

2048的prompt编译分为主运行与辅助运行以避开厂商内存管理器停滞。合并时逐图核对输入摘要、Registry摘要和GC环境；标定prompt选择辅助运行的M1，decode选择主运行的M1，记录完整图路径、内容摘要与缓存来源，禁止跨运行任取最新日志。主运行已有成功Registry的层不得在辅助队列重复编译；辅助父调度可暂缓以阻止重复任务入队，正在运行的子任务继续，未验证的图仍需补编。需要缩短编译时间时，可将后续图分入独立运行目录并行执行，GC槽、清单和中间产物互不共享；汇总只在各组成功后进行，并逐图核对输入与Registry摘要。并行度受厂商内存保护约束，触发后允许厂商重试但不提高阈值；本轮后续两组各2路，总计4路，避免与其他高内存任务叠加。用于标定的M1必须绑定同形状、同周期的真实来源，主辅逐相位台账一致才可作为代表。

`run_phase_bench.sh promptshapes`覆盖五档。新增档缺sidecar时直接失败，防止误走in256导出路径。

### 3.1 整段内存不足时的按层补测

若整段PACC进程无法完成，可把32层拆成独立进程组，每组只装载本组Registry。布局从实际Registry声明读取hidden、mask、中间缓冲与K/V尺寸，KV在组内重新编号并保持连续；组间传递hidden与各组KV快照。成功段原子替换有效快照，失败段不得覆盖上一有效状态。每组退出并确认内存释放后才能启动下一组，系统可用内存与任务进程树均须有独立看门狗。

分段`TIMER`只覆盖本组执行，不含装载、初始化和会话关闭。聚合产物命名为`segmented_performance_counters.txt`，配套元数据明确`layer_windowed_not_whole_run`，不能改名冒充整段计数。标定入口必须检查prompt恰好覆盖32层、每个decode位置恰好覆盖32层，并核对lm_head与token数量。512整段作为语义与成本参照，分段与整段的token、执行周期和边界开销分别登记；无法解释的成本差异不得据此更新系数或宣称整段等价。墙钟时间只用于资源分析，不作为设备性能。

## 四、带宽与固定核心实验

带宽档为24、50、100、200、400、800、1000 GB/s，全部继承当前基线轨迹、32×32纯流水与设备系数。800是当前产品规格，1000仅作敏感度上界。32核三档沿用已有策略专属sidecar，报告不与纯流水档混淆机器规模。

## 五、报告与技能

瓶颈报告按`ceva-perf-ana`流程解析模板、登记改动清单和证据索引，使用其`apply_to_docx.py`、`check_report.py`与`check_docx.py`。单颗报告按`ceva-single-dpu-perf`流程使用`new_report.py`复制模板并回写，再由`check_report_docx.py`校验。

两份报告共享泳道结果摘要。容量若一份含指令流、另一份只含运行时权重/KV/激活，必须在表题与正文说明，不能把两个预算数字当作矛盾。单颗报告的Registry制品负载预算逐窗口读取32层prompt与decode实际文件，阶段取峰后加lm_head、KV与预留；Registry已包含权重、指令与相关制品，不重复叠加整模型权重。该预算与原模型预算取较大值，超过8 GB时只报告有来源的仿真性能，不声称部署可行。所有百分比由脚本按新值减旧值后除以旧值计算，禁止手工保留负号错误。

## 六、验证

1. PIMTrace小轨迹：INT4权重与INT8激活的字节和周期按手推值，启动与计算不变。
2. closed batch：组大小2时32请求形成16组，decode_b2产物的tile_m为2，权重/token从FP16口径的四分之一计入。
3. 配置：五档prompt路径、五档轨迹、七档带宽和缺sidecar拒绝全部有单测。
4. 集成：逐泳道检查`summary.json`、`batch_metrics.json`、`run_manifest.json`、sidecar身份与设备计数。
5. 成稿：两份技能校验FATAL清零，全文回读并交叉核对同源数字。

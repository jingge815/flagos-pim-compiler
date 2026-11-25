# 需求：真正的动态计算图——运行期地址/数据感知 + 多 batch 调度

（2026-11-16 立项，用户批准计划 `~/.claude/plans/woolly-spinning-otter.md` 的
忠实转述；本文是评审基准的需求侧真源，与计划冲突时以计划为准。）

## 背景

D0-D2 已落地「静态蓝图 + 运行期形状绑定」的半动态体系（审计三轮通过，
提交 bdda5ab/f8b23d4）。两个核心限制：

1. MoE 走稠密-where：每 token 过所有专家再掩码清零；token 级 gather 无法
   在静态蓝图表达，大 batch 有 ~E/topk（如 16×）计算浪费。
2. 并发窗口数编译期锁死（num_parallel_slots），多 batch 调度被编译产物封顶。

## 目标

实现真正的动态计算图：数据（token 路由、实际行数）、地址（激活窗口、gather
缓冲）运行期才知道；既支撑 MoE 的动态分派，也支撑多 batch 调度。

## 七条拍板决策（2026-11-16）

1. 交付载体：动态路径走通 GeneSim 仿真 + CEVA 仿真（numpy 后端是数值真源
   但不停留在 numpy）。
2. MoE 语义：精确行数、无丢 token——每专家按运行期实际命中行数执行。
3. batch 先到 4，窗口池按 8 编译预留。
4. 图内控制流（beam/投机解码）不在本期。
5. 地址分配：统一步长槽池（L3 槽动态），不做运行期变长堆；变长需求出现时
   address_waits 是后手。
6. 调度归属：vLLM 组批，编排器接收映射到窗口槽并提供容量查询 API；内置
   最简 FCFS 默认策略。
7. offload 模式编译期按后端能力声明选（dense/dynamic/exact 各有编译期放置
   方案），不做运行期自动探测降级。

## 里程碑与验收（token 逐位口径）

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| M0 探路 | CEVA 两条前置确认（厂商 Gather 可行性；mram_offset 是否烧死） | 两份结论定 M4b 路线 |
| M1 窗口/地址物化 | bind_plan 挪到运行期；激活窗口池按 8 编译；运行期宽度 4 | 动态 4 请求 wave == 逐个执行；越池判据；静态逐字节不变 |
| M2 MoE 精确行数 | exact_dispatch 第三模式；行级内核；按 k_e 物化；scatter-back 取代 where；d2h 收缩解阻塞 | tiny 路由矩阵 + 4L 真实权重：三模式 token 逐位一致；零命中专家零提交 |
| M3 混批调度 | plan_wave 默认 FCFS；vLLM 契约三件（组批/容量查询/背压）；混批矩阵；batch 4 稳定、batch 8 probe | 混批（2 prefill+2 decode 变长）== 逐个执行；batch 8 全池无冲突不劣化 |
| M4a GeneSim | sidecar/IR 第三模式同步；expert_work 按 Σk_e 行计费 | 角色对拍扩展；容量三件套通过 |
| M4b CEVA | 窗口物化（烧死则 8 份变体图）；MoE exact 按 P1 结论落地或降级登记 | CEVA token-check 通过，或降级边界登记 |

## 双轨纪律与 fail-fast 防线（需求级约束）

- 静态路径逐字节不变；exact 默认不改变 dense/dynamic 两模式行为。
- fail-fast 直抛不兜底：窗口越界/越池/k_e 越界/行数缺失/GeneSim 指纹不匹配。
- 提交纪律：用户未明说不 commit；每笔独立可回退；净增删行数随报告。

## 后续扩充（立项后用户追加，属同一工作线）

- 紧凑缓冲共享化（2026-11-18 拍板立项并当日落地）。
- exact 转默认（2026-11-19 拍板：PIM_MOE_DISPATCH 缺省 1→2）。
- EP 专家并行 stretch（2026-11-20 完成；48L 负结果如实登记）。
- 小项：bench batch8 墙钟、段偏移工具、KV 感知准入、内核缓存去重（数据关闭）。

## 明确不在本期（边界）

CEVA runner 侧多请求改造（用户 2026-11-19 搁置）；真路由 trace 驱动 k_e
（取向待拍板）；EP 策略自动枚举；D3 图内控制流；运行期变长堆分配。

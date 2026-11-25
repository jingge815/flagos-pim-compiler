# 需求：删除三个回退开关，动态图与 exact_dispatch 成为唯一路径（switch-removal）

## 背景

多 batch 主任务（request-multi-batch-20261121）收口后，用户裁决：三个「方便回退
旧版本」的开关在新链路通过全部测试后删除，减少代码冗余。属于工作区
/data/fjg/pengcheng/flagOS（独立副本），不动原环境 /data/fjg/flagOS。

## 功能清单

1. 删除 `PIM_DYN_SHAPE` 与 `PIM_RUNTIME_MODE` 开关：只保留动态图编译代码路径
   （单张符号 T 图 + 运行期形状绑定 + 窗口运行期物化），静态按桶编译路径与
   运行期静态回退逃生门整体移除。
2. 删除 `PIM_MOE_DISPATCH` 开关：只保留 exact_dispatch，dense_sim /
   dynamic_dispatch 两条发射与计费路径移除（编译器与 genesim 两仓同步）。
3. 其余开关一律保留；注意代码一致性，精简死代码（孤儿导入、死字段、失效
   CLI 与测试）。

## 验收判据

- 全量常规回归（`pytest tests/ -q -m "not slow"`）0 failed；genesim 受影响
  目标全绿。
- 两仓活代码（代码/测试/脚本/策略 JSON/模板注释）对四个被删符号零残留。
- 一致性：执行语义单点解析、随 CompiledModel/sidecar/IR 下发；CEVA 边界对
  MoE 全入口拦截；genesim 计费口径与编译器 dispatch v2 对齐。
- 顺带发现的动态图真 bug（图级分块 M 维切片与符号 T 冲突、分块新节点不继承
  形状表达式）根因级修复并沉淀常驻测试。
- `genesim/models/` qwen3 共享产物以 exact 语义重跑主链刷新；独立 E 阶段
  仿真通过。
- 文档同步：活文档更新到当前状态，失效文档删除，状态注记统一；提交落在
  两仓 HEAD（9ec1478 / 0cc7c08），修复保持未提交等裁决。

## 边界

- 历史 request/design/implement/review 文档与版本里程碑不回改；spec.md 不涉及
  被删开关。
- genesim conf 存量死键、export_gml --orchestrate 报错项等既有问题不在本期。
- 不做多 batch / CEVA / FlagTree 任务线。

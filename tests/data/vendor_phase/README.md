# vendor phase 冻结样例（fixture 来源记录）

本目录的样例由真实厂商产物裁剪而来，供采集器/映射器单测逐字段断言。

- `profile_sample.json`：裁剪自 GS 编译器 profile JSON
  `/data/fjg/ceva/env/gc_w4/python/raw_profilers/profile_relay2gml_graph_29-10-070032_146132_137819537872192.json`
  （源文件 sha256 前 16 位 `29e3ae6256def8e5`）。仅保留 L2_Task_0/1/2/4/5 五个任务
  （覆盖单相层、DQ 四相层、MatMul、RoPE 厂商子算子段，共 9 层），每层 36 个字段
  原样保留；`number_of_task` 与各级 `*_total_*` 汇总键按保留任务机械重算，聚合
  残差与真实产物一致为 0。
- `main_log_sample.log`：裁剪自同次运行
  `/data/fjg/ceva/env/gc_w4/python/logs/cdnn_net_logger_29_06_59_35_266538/main.log`
  （源文件 sha256 前 16 位 `4050ab71562a947d`）头部 8 行原样保留，含
  `PYTHONHASHSEED: 0` 行与完整 L2A 命令行。

裁剪规则：不改任何字段名与数值，只做子集选择与汇总键重算。测试中的文件名
`profile_relay2gml_graph_29-10-070032_146132_137819537872192.json` 由用例在临时
目录复原（落盘文件名规则是证据链校验的一部分）。

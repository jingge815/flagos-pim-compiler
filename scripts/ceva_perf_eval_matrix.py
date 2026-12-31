#!/usr/bin/env python3
"""20261220 报告评测链路的核对矩阵：表号、附录 B 命令与表 21 证据索引。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

REPORT_DOCX = "docs/面向CEVA的模拟器性能瓶颈分析报告-20261220.docx"

# 表 2 的报告表格核对矩阵：27 个表号一一有行。
REPORT_MATRIX: Dict[str, Dict[str, Any]] = {
    "表 1": {
        "scripts": [],
        "commands": ["读取静态硬件参数与定义，无独立命令"],
        "inputs": [
            "contracts/profiles/ceva_64core_4e.json",
            "genesim/conf/ceva_64core_4e.yaml",
        ],
        "outputs": ["由 manifest 登记只读输入"],
        "metrics": [
            "clock_period_ns", "ceva.int8_macs_per_engine",
            "ceva.engines_per_core", "links.*.bandwidth_table",
            "scheduler.vendor_device_factors", "ceva.parameter_sources",
        ],
    },
    "表 1b": {
        "scripts": [],
        "commands": ["吞吐指标定义，无独立命令"],
        "inputs": ["同表 1 与各泳道 summary.json、aggregate.json"],
        "outputs": ["由 manifest 登记只读输入与聚合产物"],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_tokens_per_s", "throughput_output_tokens_per_s",
        ],
    },
    "表 2": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["scripts/run_phase_bench.sh 的 STAGE_TASKS"],
        "inputs": ["examples/tune/phase_*.yaml"],
        "outputs": ["各泳道目录"],
        "metrics": ["测试项、粒度、量化、负载与章节由配置及阶段表确定"],
    },
    "表 3": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["scripts/run_phase_bench.sh 各扫描阶段与 phase_sweep_*.yaml"],
        "inputs": ["泳道配置文件"],
        "outputs": ["各 sweep-* 目录"],
        "metrics": ["space.*", "sweep.*", "链路扫描档位"],
    },
    "表 4": {
        "scripts": ["scripts/phase_capacity_table.py"],
        "commands": [
            "python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 "
            "--batch 64 --residency --pad 256 --out <root>/capacity_w4_b64.md",
        ],
        "inputs": ["硬件参数文件、模型配置、放置数据"],
        "outputs": ["capacity_w4_b64.md 等"],
        "metrics": ["四项式公式、权重、算子分块暂存区、KV 与激活、合计、8 GB 门禁"],
    },
    "表 5": {
        "scripts": ["scripts/phase_capacity_table.py"],
        "commands": [
            "python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 "
            "--batch 64 --residency --pad 256 --out <root>/capacity_w4_b64.md",
        ],
        "inputs": ["<cfg>、硬件参数文件"],
        "outputs": ["capacity_w4_b64.md 与模型配置"],
        "metrics": ["参数量、层数、查询头与 KV 头、INT8 KV KiB/token"],
    },
    "表 6": {
        "scripts": ["scripts/phase_capacity_table.py"],
        "commands": [
            "python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 "
            "--batch 64 --residency --pad 256 --out <root>/capacity_w4_b64.md",
            "python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 "
            "--batch 64 --pad 256 --profile contracts/profiles/ceva_64core_1e.json "
            "--out <root>/capacity_fp16_b64.md",
            "python scripts/phase_capacity_table.py --num-dpus 32 "
            "--num-stages 2 4 8 --batch 64 --residency --pad 256 "
            "--profile contracts/profiles/ceva_32core_4e.json "
            "--out <root>/capacity_32c_kv8.md",
        ],
        "inputs": ["硬件参数文件、模型配置"],
        "outputs": [
            "capacity_w4_b32.md", "capacity_w4_b16.md",
            "capacity_w4_b1.md", "capacity_w4_b128.md",
            "capacity_fp16_b64.md", "capacity_32c_kv8.md",
        ],
        "metrics": ["每 SMPU 层数、权重、算子分块暂存区、KV 与激活、FP16 对照、合计、8 GB 门禁"],
    },
    "表 7": {
        "scripts": ["scripts/run_phase_bench.sh", "scripts/tune_pipeline.py"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh single",
        ],
        "inputs": [
            "phase_bench_baseline.yaml", "phase_bench_single.yaml",
            "冻结轨迹与 sidecar",
        ],
        "outputs": [
            "baseline/、single/ 下 best.json、sim/*/attempt-*/results/summary.json、"
            "aggregate.json 的 lane",
        ],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_tokens_per_s", "throughput_output_tokens_per_s",
            "communication_time_s", "memory_service_time_s",
            "pipeline_utilization",
        ],
    },
    "表 8": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["bash scripts/run_phase_bench.sh all"],
        "inputs": [
            "phase_bench_baseline.yaml", "phase_bench_strategy_pp16.yaml",
            "phase_bench_strategy_pp1_b1.yaml", "冻结轨迹与 sidecar",
        ],
        "outputs": ["aggregate.json 的 baseline、strategy-pp16、strategy-pp1-b1"],
        "metrics": ["throughput_output_tokens_per_s", "容量门禁与状态"],
    },
    "表 8b": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh strategy",
            "bash scripts/run_phase_bench.sh strategypp4",
            "bash scripts/run_phase_bench.sh strategypp2",
            "bash scripts/run_phase_bench.sh strategypp1b32",
            "bash scripts/run_phase_bench.sh strategypp1b16",
        ],
        "inputs": [
            "phase_bench_baseline.yaml", "phase_bench_strategy_pp16.yaml",
            "phase_bench_strategy_pp8.yaml", "phase_bench_strategy_pp4.yaml",
            "phase_bench_strategy_pp2.yaml", "phase_bench_strategy_pp1_b32.yaml",
            "phase_bench_strategy_pp1_b16.yaml",
        ],
        "outputs": [
            "aggregate.json 的 baseline、strategy-pp16、strategy-pp8、"
            "strategy-pp4、strategy-pp2、strategy-pp1-b32、strategy-pp1-b16",
        ],
        "metrics": ["total_time_s", "throughput_output_tokens_per_s"],
    },
    "表 9": {
        "scripts": ["scripts/run_phase_bench.sh", "scripts/tune_sweep.py"],
        "commands": [
            "bash scripts/run_phase_bench.sh comm",
            "bash scripts/run_phase_bench.sh commfree",
            "bash scripts/run_phase_bench.sh hostbw",
        ],
        "inputs": [
            "phase_sweep_commh05.yaml", "phase_sweep_commh2.yaml",
            "phase_sweep_commfree.yaml", "phase_sweep_hostbw*.yaml",
        ],
        "outputs": ["aggregate.json 的 sweep-*"],
        "metrics": [
            "total_time_s", "throughput_tokens_per_s",
            "throughput_output_tokens_per_s", "average_mean_tpot_s",
        ],
    },
    "表 10": {
        "scripts": ["scripts/run_phase_bench.sh", "scripts/tune_sweep.py"],
        "commands": [
            "bash scripts/run_phase_bench.sh bandwidth",
            "bash scripts/run_phase_bench.sh ddr",
            "bash scripts/run_phase_bench.sh clockscaled",
            "bash scripts/run_phase_bench.sh clockconst",
        ],
        "inputs": [
            "phase_sweep_bw*.yaml", "phase_sweep_ddr*.yaml",
            "phase_sweep_clks*.yaml", "phase_sweep_clkc*.yaml",
        ],
        "outputs": ["aggregate.json 的 sweep-*"],
        "metrics": ["memory_service_time_s", "total_time_s"],
    },
    "表 11": {
        "scripts": ["scripts/dimm_roofline_sweep.py"],
        "commands": [
            "python scripts/dimm_roofline_sweep.py --model-config <cfg> "
            "--out <root>/dimm_roofline.md",
        ],
        "inputs": ["<cfg>"],
        "outputs": ["dimm_roofline.md"],
        "metrics": ["TTFT ms", "TPOT ms", "输出tok/s", "解码受限资源"],
    },
    "表 12": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh single",
            "bash scripts/run_phase_bench.sh strategy",
            "bash scripts/run_phase_bench.sh strategypp4",
            "bash scripts/run_phase_bench.sh strategypp2",
            "bash scripts/run_phase_bench.sh strategypp1",
            "bash scripts/run_phase_bench.sh strategypp1b16",
            "bash scripts/run_phase_bench.sh strategypp1b32",
            "bash scripts/run_phase_bench.sh strategypp1b1",
            "bash scripts/run_phase_bench.sh tp2contrast",
        ],
        "inputs": ["策略配置、冻结轨迹、sidecar"],
        "outputs": [
            "aggregate.json 的 baseline、single、strategy-pp16、strategy-pp8、"
            "strategy-pp4、strategy-pp2、strategy-pp1-b32、strategy-pp1-b16、"
            "single-smpu-out128、strategy-tp2-contrast",
        ],
        "metrics": ["total_time_s", "throughput_tokens_per_s"],
    },
    "表 12b": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh strategy",
            "bash scripts/run_phase_bench.sh strategypp4",
            "bash scripts/run_phase_bench.sh strategypp2",
            "bash scripts/run_phase_bench.sh strategypp1b32",
        ],
        "inputs": ["同表 12 策略配置"],
        "outputs": [
            "aggregate.json 的 baseline、strategy-pp16、strategy-pp8、"
            "strategy-pp4、strategy-pp2、strategy-pp1-b32",
        ],
        "metrics": [
            "total_time_s", "throughput_output_tokens_per_s",
            "throughput_tokens_per_s",
        ],
    },
    "表 13": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["bash scripts/run_phase_bench.sh strategy32c"],
        "inputs": [
            "phase_bench_32c_tp16_pp2.yaml", "phase_bench_32c_tp8_pp4.yaml",
            "phase_bench_32c_tp4_pp8.yaml",
        ],
        "outputs": ["aggregate.json 的 strategy-32c-*"],
        "metrics": [
            "total_time_s", "throughput_tokens_per_s",
            "throughput_output_tokens_per_s", "average_mean_tpot_s",
        ],
    },
    "表 14": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh single",
            "bash scripts/run_phase_bench.sh batch",
        ],
        "inputs": [
            "phase_bench_baseline.yaml", "phase_bench_single.yaml",
            "phase_bench_batch2.yaml 至 phase_bench_batch128.yaml",
        ],
        "outputs": ["aggregate.json 的 baseline、single、batch-*"],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_output_tokens_per_s", "throughput_tokens_per_s",
        ],
    },
    "表 15": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["bash scripts/run_phase_bench.sh closedbatch"],
        "inputs": [
            "phase_bench_fitted64.yaml",
            "phase_bench_closedbatch2/4/8/16/32.yaml",
        ],
        "outputs": [
            "aggregate.json 的 fitted-64、closedbatch-*、batch_metrics.json",
        ],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_output_tokens_per_s",
            "weight_bytes_per_decode_token",
        ],
    },
    "表 15b": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["bash scripts/run_phase_bench.sh closedbatch"],
        "inputs": [
            "同表 15 与 phase_bench_smpu_fitted_b1.yaml、"
            "phase_bench_smpu_closedbatch2/4/8/16/32.yaml",
        ],
        "outputs": [
            "aggregate.json 的 fitted-64、closedbatch-*、smpu-fitted-b1、"
            "smpu-closedbatch-*",
        ],
        "metrics": [
            "throughput_output_tokens_per_s",
            "decode_aggregate_tokens_per_s",
        ],
    },
    "表 15c": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh pp2closedbatch",
            "bash scripts/run_phase_bench.sh closedbatch",
        ],
        "inputs": [
            "phase_bench_pp2_closedbatch4.yaml",
            "phase_bench_closedbatch4.yaml",
        ],
        "outputs": ["aggregate.json 的 pp2-closedbatch-4、closedbatch-4"],
        "metrics": [
            "total_time_s", "average_ttft_s",
            "throughput_output_tokens_per_s",
            "decode_aggregate_tokens_per_s",
        ],
    },
    "表 15d": {
        "scripts": ["scripts/run_phase_bench.sh", "scripts/tune_pipeline.py"],
        "commands": [
            "bash scripts/run_phase_bench.sh closedbatch",
            "python scripts/tune_pipeline.py --config "
            "examples/tune/phase_bench_closedbatch4_out256.yaml "
            "--output-dir <root>/closedbatch-4-out256",
        ],
        "inputs": [
            "phase_bench_closedbatch4.yaml",
            "phase_bench_closedbatch4_out256.yaml",
        ],
        "outputs": [
            "aggregate.json 的 closedbatch-4 与 "
            "<root>/closedbatch-4-out256/best.json、"
            "sim/*/results/summary.json",
        ],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_output_tokens_per_s",
            "decode_aggregate_tokens_per_s",
        ],
    },
    "表 16": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": ["bash scripts/run_phase_bench.sh closedbatch"],
        "inputs": [
            "phase_bench_smpu_fitted_b1.yaml",
            "phase_bench_smpu_closedbatch2/4/8/16/32.yaml",
        ],
        "outputs": [
            "aggregate.json 的 smpu-fitted-b1、smpu-closedbatch-* 与 "
            "batch_metrics.json",
        ],
        "metrics": [
            "total_time_s", "average_ttft_s", "average_mean_tpot_s",
            "throughput_output_tokens_per_s",
            "weight_bytes_per_decode_token",
        ],
    },
    "表 17": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh baseline",
            "bash scripts/run_phase_bench.sh strategypp16",
            "bash scripts/run_phase_bench.sh strategypp1b1",
        ],
        "inputs": [
            "phase_bench_baseline.yaml", "phase_bench_strategy_pp16.yaml",
            "phase_bench_strategy_pp1_b1.yaml", "冻结轨迹与 sidecar",
        ],
        "outputs": [
            "aggregate.json 的 baseline、strategy-pp16、strategy-pp1-b1",
        ],
        "metrics": [
            "throughput_output_tokens_per_s", "average_ttft_s",
            "average_mean_tpot_s",
        ],
    },
    "表 18": {
        "scripts": ["scripts/run_phase_bench.sh"],
        "commands": [
            "bash scripts/run_phase_bench.sh promptshapes",
            "bash scripts/run_phase_bench.sh singlesmpu",
        ],
        "inputs": [
            "phase_bench_prompt_in*.yaml", "phase_bench_1r_in*.json 轨迹",
        ],
        "outputs": [
            "aggregate.json 的 single-smpu-out128、prompt-in64-out256、"
            "prompt-in256-out64、prompt-in512-out32、prompt-in2048-out64",
        ],
        "metrics": [
            "average_ttft_s", "average_mean_tpot_s",
            "throughput_output_tokens_per_s",
            "pim_capacity_max_resident_bytes",
        ],
    },
    "表 19": {
        "scripts": [
            "scripts/harvest_phase_results.py", "scripts/aggregate_ceva_bench.py",
        ],
        "commands": [
            "python scripts/harvest_phase_results.py --root <root> -o "
            "<root>/matrix.md",
            "python scripts/aggregate_ceva_bench.py --root <root>",
        ],
        "inputs": ["各泳道 summary.json、aggregate.json"],
        "outputs": ["matrix.md、aggregate.json"],
        "metrics": [
            "相对基线的 total_time_s、average_mean_tpot_s 差值及各维度读数",
        ],
    },
    "表 20": {
        "scripts": [],
        "commands": ["读取硬件参数文件与 sidecar 的 provenance"],
        "inputs": [
            "contracts/profiles/ceva_64core_4e.json",
            "genesim/conf/ceva_64core_4e.yaml",
            "sidecar 的 provenance",
        ],
        "outputs": ["由 manifest 登记只读输入"],
        "metrics": ["origin", "evidence", "unit", "scope", "parameter_sources"],
    },
    "表 21": {
        "scripts": [
            "scripts/aggregate_ceva_bench.py",
            "scripts/harvest_phase_results.py",
            "scripts/tokens_target_roofline.py",
        ],
        "commands": [
            "python scripts/tokens_target_roofline.py --out <root>/roofline.md",
        ],
        "inputs": [
            "aggregate.json、各泳道 summary.json、run_manifest.json、"
            "roofline_sweep_input.jsonl、sidecar",
        ],
        "outputs": [
            "aggregate.json", "matrix.md", "roofline_sweep_input.jsonl",
            "roofline.md", "manifest 的 evidence_index",
        ],
        "metrics": ["E1 至 E74 的产物路径与字段、证据状态"],
        "upstream_scripts": [
            "scripts/export_gml.py",
            "ceva_workspace/scripts/compile_gml.py",
        ],
        "upstream_outputs": [
            "bundle.json", "bundle.json 的 generation_digest 字段",
        ],
    },
}

# 报告 27 张表的正文核对：列标题、行数与首行关键单元格。
_REPORT_TABLE_SPECS: Dict[str, Dict[str, Any]] = {
    '表 1': {
        "columns": ('层级', '构成', '目标规格，按当前750 MHz器件折算', '本报告评测条件'),
        "rows": 4,
        "leading": ('单颗SMPU', '1 个执行单元，1 Engine×32K INT8 MAC'),
    },
    '表 1b': {
        "columns": ('指标', '定义', '是否含预填充', '本报告典型值'),
        "rows": 5,
        "leading": ('解码速率', '1000 ÷ TPOT（TPOT以毫秒计），只算预填充后的逐token解码阶段'),
    },
    '表 2': {
        "columns": ('编号', '测试项', '粒度与对象', '量化', '负载与档位', '章节'),
        "rows": 11,
        "leading": ('T1', '基线与单请求'),
    },
    '表 3': {
        "columns": ('层级', '扫描维度', '泳道与档位', '作用机制', '档位来源'),
        "rows": 11,
        "leading": ('整机', '片内带宽'),
    },
    '表 4': {
        "columns": ('所需GB = 权重分片（按部署位宽）+ 算子分块暂存区 + 峰值KV与激活（B个请求相加）',),
        "rows": 1,
        "leading": ('所需GB = 权重分片（按部署位宽）+ 算子分块暂存区 + 峰值KV与激活（B个请求相加）',),
    },
    '表 5': {
        "columns": ('模型', '参数量B', '层数', '查询头/KV头', 'INT8 KV KiB/token', '配置原生窗口'),
        "rows": 2,
        "leading": ('Llama 2 7B', '6.738'),
    },
    '表 6': {
        "columns": ('流水形态', '每SMPU层数', '权重 (GB)', '算子分块暂存区 (GB)', 'KV与激活 (GB)', 'FP16反事实对照 (GB)', '合计 (GB)', '8 GB门禁'),
        "rows": 10,
        "leading": ('pp32（B=64）', '1'),
    },
    '表 7': {
        "columns": ('指标', '饱和基线，64 请求', '单请求'),
        "rows": 9,
        "leading": ('总时延 (s)', '60.87'),
    },
    '表 8': {
        "columns": ('粒度', '构成', '容量门禁，7B', '量化', '输出token吞吐 (tok/s)', '状态'),
        "rows": 4,
        "leading": ('单颗SMPU', '1 颗SMPU'),
    },
    '表 8b': {
        "columns": ('配置', '构成', '总时延 (s)', '输出token吞吐 (tok/s)'),
        "rows": 7,
        "leading": ('pp4，最优', '4颗SMPU，4级流水，B=64'),
    },
    '表 9': {
        "columns": ('变体', '总时延 (s)', '全token吞吐 (tok/s)', '输出token吞吐 (tok/s)', 'TPOT (ms)', 'Δ时延'),
        "rows": 7,
        "leading": ('hostbw64（×0.25）', '243.22'),
    },
    '表 10': {
        "columns": ('维度', '档位', '访存服务累计 (s)', '总时延 (s)', '与基线差'),
        "rows": 19,
        "leading": ('片内带宽', 'bw24'),
    },
    '表 11': {
        "columns": ('设计变量', '档位', 'TTFT ms', 'TPOT ms', '输出tok/s'),
        "rows": 18,
        "leading": ('主机接口GB/s', '12.8'),
    },
    '表 12': {
        "columns": ('形态', 'SMPU数', '每SMPU层数', '总时延 (s)', '全token吞吐 (tok/s)', 'Δ时延'),
        "rows": 12,
        "leading": ('pp32（基线）', '32'),
    },
    '表 12b': {
        "columns": ('形态', '总时延 (s)', '输出tok/s', '全token tok/s'),
        "rows": 7,
        "leading": ('pp32（基线）', '60.87'),
    },
    '表 13': {
        "columns": ('形态', '构成', '总时延 (s)', '全token吞吐 (tok/s)', '输出token吞吐 (tok/s)', 'TPOT (ms)'),
        "rows": 4,
        "leading": ('tp16_pp2', 'TP16、流水2级'),
    },
    '表 14': {
        "columns": ('并发请求数', '总时延 (s)', 'TTFT ms', 'TPOT ms', '输出tok/s', '全token tok/s'),
        "rows": 9,
        "leading": ('1', '1.81'),
    },
    '表 15': {
        "columns": ('组大小', '总时延 (s)', 'TTFT s', 'TPOT ms', '端到端tok/s', '每解码token权重搬运 (GB)'),
        "rows": 7,
        "leading": ('1', '68.71'),
    },
    '表 15b': {
        "columns": ('族', '组大小G', '端到端tok/s', '解码阶段tok/s', '相对组1端到端', '相对组1解码'),
        "rows": 13,
        "leading": ('整机拟合链', '1'),
    },
    '表 15c': {
        "columns": ('配置', '组大小', '总时延 (s)', 'TTFT (s)', '端到端tok/s', '解码阶段tok/s'),
        "rows": 3,
        "leading": ('pp2', '4'),
    },
    '表 15d': {
        "columns": ('输出长度', '总时延 (s)', 'TTFT (s)', 'TPOT (ms)', '端到端tok/s', '解码阶段tok/s'),
        "rows": 3,
        "leading": ('64', '104.69'),
    },
    '表 16': {
        "columns": ('组大小', '总时延 (s)', 'TTFT s', 'TPOT ms', '端到端tok/s', '每解码token权重搬运 (GB)'),
        "rows": 7,
        "leading": ('1', '828.20'),
    },
    '表 17': {
        "columns": ('粒度', '量化 / 并发请求数', 'TTFT ms', 'TPOT ms', '输出token吞吐 (tok/s)'),
        "rows": 4,
        "leading": ('单颗SMPU', '部署位宽 / B=1'),
    },
    '表 18': {
        "columns": ('输入 / 输出token', '峰值占用GB', 'TTFT ms', 'TPOT ms', '解码tok/s', '端到端tok/s'),
        "rows": 6,
        "leading": ('64 / 256', '3.50'),
    },
    '表 19': {
        "columns": ('维度', '变化区间', '关键响应', '结论'),
        "rows": 8,
        "leading": ('通信链路', '无穷大到×0.25'),
    },
    '表 20': {
        "columns": ('参数', '当前取值', '来源', '文件位置'),
        "rows": 28,
        "leading": ('Host→SMPU查表带宽，12档锚点', '8B档0.000048 GB/s到8MB峰值0.27 GB/s'),
    },
    '表 21': {
        "columns": ('编号', '数字', '章节或表号', '产物相对路径', '证据类别'),
        "rows": 75,
        "leading": ('E1', '总时延缩短97.93%'),
    },
}
for _table_name, _spec in _REPORT_TABLE_SPECS.items():
    REPORT_MATRIX[_table_name].update({
        "report_columns": _spec["columns"],
        "report_rows": _spec["rows"],
        "report_leading": _spec["leading"],
    })

# 附录 B 第 0 至 10 步命令与入口阶段映射（表 3）。
APPENDIX_B_STAGES: List[Dict[str, Any]] = [
    {
        "step": 0,
        "execution": "entry",
        "description": "环境激活与 PATH 设置，环境摘要写入 manifest",
        "commands": [
            'source "$(python3 -c \'import json; print(json.load(open("paths.json"))["pytorch_env_script"])\')"',
            'export PATH="$HOME/.local/bin:$PATH"',
        ],
        "check_tokens": ["pytorch_env_script", "paths.json"],
        "outputs": ["manifest 的 environment"],
    },
    {
        "step": 1,
        "execution": "regenerate_only",
        "description": "厂商工作区重编与设备仿真，缺厂商工作区或许可证立即失败",
        "commands": [
            "( cd ${CEVA} && source env_750.sh && bash run_all.sh -n "
            "t7_750_dev --gml-bundle bundles/ours_in256_20261129 -s 10 "
            "--token-check warn )",
            "( cd ${CEVA} && source env_750.sh && bash "
            "runs/t7_750/run_all_cache.sh -n t7_750_dev_kv1024 "
            "--gml-bundle bundles/ours_kv1024dec_in256pre_20261208 "
            "--cache-from runs/t7_750_dev -s 10 --token-check warn )",
        ],
        "check_tokens": [
            "run_all.sh -n t7_750_dev",
            "bundles/ours_in256_20261129",
            "run_all_cache.sh -n t7_750_dev_kv1024",
            "bundles/ours_kv1024dec_in256pre_20261208",
        ],
        "scripts": ["scripts/export_gml.py"],
        "vendor_scripts": ["scripts/compile_gml.py"],
        "inputs": [
            "厂商工作区 bundles/ours_20261126、bundles/ours_in256_20261129、"
            "bundles/ours_in512_prompt_20261210、"
            "bundles/ours_in2048_prompt_20261210、"
            "bundles/ours_kv2112_decode_probe_20261210、"
            "bundles/ours_kv1024dec_in256pre_20261208、"
            "bundles/vcb2、bundles/vcb4、bundles/vcb8、bundles/vcb16",
        ],
        "outputs": [
            "<out>/static/<run>/", "manifest 的 external_outputs",
            "bundle.json 的 generation_digest",
        ],
    },
    {
        "step": 2,
        "execution": "regenerate_only",
        "description": "逐策略重导相位代价表 sidecar",
        "commands": [
            "for stage in baseline strategy tp2contrast strategypp4 "
            "strategypp2 strategypp1b16 strategypp1 strategy32c; do "
            "EXPORT_ONLY=1 scripts/run_phase_bench.sh $stage; done",
            "python scripts/export_phase_costs.py --bundle --profile-json "
            "--main-log --ir --placement --out --allow-formula",
            "python scripts/derive_closed_batch_vendor_table.py --base "
            "--decode --ir --placement --bundle --group --out",
        ],
        "check_tokens": [
            "EXPORT_ONLY=1 scripts/run_phase_bench.sh $stage",
            "for stage in baseline strategy tp2contrast strategypp4 "
            "strategypp2 strategypp1b16 strategypp1 strategy32c",
        ],
        "scripts": [
            "scripts/run_phase_bench.sh", "scripts/export_phase_costs.py",
            "scripts/derive_closed_batch_vendor_table.py",
        ],
        "outputs": [
            "<out>/static/models/", "manifest 的 external_outputs",
        ],
    },
    {
        "step": 3,
        "execution": "regenerate_only",
        "description": "派生并回填两档设备对齐系数",
        "commands": [
            "python scripts/derive_prefill256_factor.py --stage decode "
            "--counters ${CEVA}/runs/t7_750_dev_kv1024/run/"
            "performance_counters.txt --sidecar "
            "../genesim/models/llama2_7b_vendor_phase_in256_pp32.json "
            "--out test-results/ceva-phase-bench/device_factor_decode.json",
            "python scripts/derive_prefill256_factor.py --stage prefill "
            "--counters ${CEVA}/runs/t7_750_dev_kv1024/run/"
            "performance_counters.txt --sidecar "
            "../genesim/models/llama2_7b_vendor_phase_in256_pp32.json "
            "--out test-results/ceva-phase-bench/device_factor_prefill.json",
            "python scripts/apply_prefill256_factor.py --stage decode "
            "--record test-results/ceva-phase-bench/device_factor_decode.json",
            "python scripts/apply_prefill256_factor.py --stage prefill "
            "--record test-results/ceva-phase-bench/device_factor_prefill.json",
        ],
        "check_tokens": [
            "scripts/derive_prefill256_factor.py --stage decode",
            "scripts/derive_prefill256_factor.py --stage prefill",
            "scripts/apply_prefill256_factor.py --stage decode",
            "scripts/apply_prefill256_factor.py --stage prefill",
            "device_factor_decode.json", "device_factor_prefill.json",
        ],
        "scripts": [
            "scripts/derive_prefill256_factor.py",
            "scripts/apply_prefill256_factor.py",
        ],
        "outputs": [
            "<root>/device_factor_decode.json",
            "<root>/device_factor_prefill.json",
            "<out>/static/tune/",
        ],
    },
    {
        "step": 4,
        "execution": "full_and_light_copy",
        "description": "容量表核算",
        "commands": [
            "for b in 64 32 16 1 128; do python scripts/phase_capacity_table.py "
            "--pp 32 16 8 4 2 1 --batch $b --residency --pad 256 --out "
            "test-results/ceva-phase-bench/capacity_w4_b$b.md; done",
            "python scripts/phase_capacity_table.py --pp 32 16 8 4 2 1 "
            "--batch 64 --pad 256 --profile "
            "contracts/profiles/ceva_64core_1e.json --out "
            "test-results/ceva-phase-bench/capacity_fp16_b64.md",
            "python scripts/phase_capacity_table.py --num-dpus 32 "
            "--num-stages 2 4 8 --batch 64 --residency --pad 256 --profile "
            "contracts/profiles/ceva_32core_4e.json --out "
            "test-results/ceva-phase-bench/capacity_32c_kv8.md",
        ],
        "check_tokens": [
            "for b in 64 32 16 1 128",
            "capacity_w4_b$b.md",
            "contracts/profiles/ceva_64core_1e.json",
            "capacity_fp16_b64.md",
            "contracts/profiles/ceva_32core_4e.json",
            "capacity_32c_kv8.md",
        ],
        "scripts": ["scripts/phase_capacity_table.py"],
        "outputs": [
            "<root>/capacity_w4_b64.md", "<root>/capacity_w4_b32.md",
            "<root>/capacity_w4_b16.md", "<root>/capacity_w4_b1.md",
            "<root>/capacity_w4_b128.md", "<root>/capacity_fp16_b64.md",
            "<root>/capacity_32c_kv8.md",
        ],
    },
    {
        "step": 5,
        "execution": "full",
        "description": "小图门禁与全部泳道、对比阶段",
        "commands": [
            "python scripts/check_comm_small_graph.py",
            "env JOBS=18 scripts/run_phase_bench.sh all",
            "scripts/run_phase_bench.sh strategypp1",
            "scripts/run_phase_bench.sh pp2closedbatch",
            "scripts/run_phase_bench.sh smpuvclosedbatch",
            "python scripts/tune_pipeline.py --config "
            "examples/tune/phase_bench_closedbatch4_out256.yaml",
        ],
        "check_tokens": [
            "scripts/check_comm_small_graph.py",
            "scripts/run_phase_bench.sh all",
            "scripts/run_phase_bench.sh strategypp1",
            "scripts/run_phase_bench.sh pp2closedbatch",
            "scripts/run_phase_bench.sh smpuvclosedbatch",
            "examples/tune/phase_bench_closedbatch4_out256.yaml",
        ],
        "scripts": ["scripts/check_comm_small_graph.py",
                    "scripts/run_phase_bench.sh", "scripts/tune_pipeline.py"],
        "outputs": [
            "<root>/smallgraph/", "各泳道", "<root>/_logs/",
            "<root>/closedbatch-4-out256/",
        ],
    },
    {
        "step": 6,
        "execution": "full_prompt_traces",
        "description": "prompt 五档轨迹与泳道",
        "commands": [
            "cd ../genesim && for spec in 64:256:256 256:256:64 512:512:32 "
            "2048:2048:64; do IFS=: read -r i p o <<< \"$spec\"; python "
            "scripts/trace_generator.py --fixed --num_requests 1 "
            "--input_len $i --output_len $o --is_prefill true "
            "--padded_query_len $p --fixed_arrival_time_ns 0 --output "
            "traces/phase_bench_1r_in${i}_pad${p}_out${o}.json; done",
            "scripts/run_phase_bench.sh promptshapes",
        ],
        "check_tokens": [
            "scripts/trace_generator.py --fixed --num_requests 1",
            "for spec in 64:256:256 256:256:64 512:512:32 2048:2048:64",
            "scripts/run_phase_bench.sh promptshapes",
        ],
        "scripts": [],
        "outputs": ["<out>/traces/", "manifest 的 external_outputs"],
    },
    {
        "step": 7,
        "execution": "full_and_light",
        "description": "单条 DIMM 三组设计变量敏感度",
        "commands": [
            "python scripts/dimm_roofline_sweep.py --model-config "
            "../flagOS-installed/model-inference/models/Llama-2-7b-hf/"
            "config.json --out test-results/ceva-phase-bench/dimm_roofline.md",
        ],
        "check_tokens": [
            "scripts/dimm_roofline_sweep.py",
            "../flagOS-installed/model-inference/models/Llama-2-7b-hf/config.json",
            "dimm_roofline.md",
        ],
        "scripts": ["scripts/dimm_roofline_sweep.py"],
        "outputs": ["<root>/dimm_roofline.md"],
    },
    {
        "step": 8,
        "execution": "full_and_light",
        "description": "汇总矩阵",
        "commands": [
            "python3 scripts/harvest_phase_results.py -o "
            "test-results/ceva-phase-bench/matrix.md",
        ],
        "check_tokens": [
            "scripts/harvest_phase_results.py -o "
            "test-results/ceva-phase-bench/matrix.md",
        ],
        "scripts": ["scripts/harvest_phase_results.py"],
        "outputs": ["<root>/matrix.md"],
    },
    {
        "step": 9,
        "execution": "full_and_light",
        "description": "聚合与 roofline 互证输入生成",
        "commands": [
            "python scripts/aggregate_ceva_bench.py --root "
            "test-results/ceva-phase-bench",
        ],
        "check_tokens": [
            "scripts/aggregate_ceva_bench.py --root "
            "test-results/ceva-phase-bench",
        ],
        "scripts": ["scripts/aggregate_ceva_bench.py"],
        "outputs": [
            "<root>/aggregate.json", "<root>/roofline_sweep_input.jsonl",
        ],
    },
    {
        "step": 10,
        "execution": "full_and_light",
        "description": "百 tok/s 目标反推与扫描互证",
        "commands": [
            "python scripts/tokens_target_roofline.py --model-config "
            "../flagOS-installed/model-inference/models/Llama-2-7b-hf/"
            "config.json --profile contracts/profiles/ceva_64core_4e.json "
            "--per-core-bandwidth-gbs 121.5 --linear-bits 4 --lm-head-bits 8 "
            "--activation-bits 8 --kv-bits 8 --sweep-jsonl "
            "test-results/ceva-phase-bench/roofline_sweep_input.jsonl "
            "--out test-results/ceva-phase-bench/roofline.md",
        ],
        "check_tokens": [
            "scripts/tokens_target_roofline.py",
            "--per-core-bandwidth-gbs 121.5",
            "--linear-bits 4 --lm-head-bits 8 --activation-bits 8 --kv-bits 8",
            "roofline_sweep_input.jsonl", "roofline.md",
        ],
        "scripts": ["scripts/tokens_target_roofline.py"],
        "outputs": ["<root>/roofline.md"],
    },
]

# 报告正文与表格引用的泳道目录名（不含 pp2-fitted-64-out256 等未引用泳道）。
REPORT_LANES = {
    "baseline", "single", "fitted-64",
    "closedbatch-2", "closedbatch-4", "closedbatch-8", "closedbatch-16",
    "closedbatch-32", "closedbatch-4-out256",
    "smpu-fitted-b1", "smpu-closedbatch-2", "smpu-closedbatch-4",
    "smpu-closedbatch-8", "smpu-closedbatch-16", "smpu-closedbatch-32",
    "smpu-fitted-1r", "smpu-closedbatch-8-out256", "smpu-fitted-b1-out256",
    "smpu-vclosedbatch-2", "smpu-vclosedbatch-4", "smpu-vclosedbatch-8",
    "smpu-vclosedbatch-16", "smpu-vclosedbatch-2-f747",
    "smpu-vclosedbatch-4-f747", "smpu-vclosedbatch-8-f747",
    "smpu-vclosedbatch-16-f747",
    "strategy-pp1", "strategy-pp1-b1", "strategy-pp1-b16",
    "strategy-pp1-b32", "strategy-pp16", "strategy-pp8", "strategy-pp4",
    "strategy-pp2", "strategy-tp2-contrast",
    "strategy-32c-tp16_pp2", "strategy-32c-tp8_pp4", "strategy-32c-tp4_pp8",
    "single-smpu-out128",
    "prompt-in64-out256", "prompt-in256-out64", "prompt-in512-out32",
    "prompt-in2048-out64",
    "batch-2", "batch-4", "batch-8", "batch-16", "batch-32", "batch-128",
    "pp2-fitted-64", "pp2-closedbatch-2", "pp2-closedbatch-4",
    "pp2-closedbatch-8", "pp2-closedbatch-4-out256",
    "sweep-bw24", "sweep-bw50", "sweep-bw100", "sweep-bw200",
    "sweep-bw400", "sweep-bw800", "sweep-bw1000",
    "sweep-ddr4-2666", "sweep-ddr4-3200", "sweep-ddr5-4800",
    "sweep-ddr5-5600", "sweep-ddr5-6400",
    "sweep-clks500", "sweep-clks1000", "sweep-clks1250",
    "sweep-clkc500", "sweep-clkc1000", "sweep-clkc1250",
    "sweep-commh05", "sweep-commh2", "sweep-commfree",
    "sweep-hostbw64", "sweep-hostbw128", "sweep-hostbw512",
    "sweep-hostbw1024",
}

_EVIDENCE_ROWS = [
    ("E1", "4.3、4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E2", "2.1", "genesim/models/llama2_7b_vendor_phase_in256_pp32.json", "gs_output"),
    ("E3", "2.1", "flagos-pim-compiler/contracts/profiles/ceva_64core_4e.json", "customer"),
    ("E4", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E5", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E6", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E7", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E8", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E9", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E10", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E11", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E12", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E13", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E14", "4.1 表 7", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E15", "4.2 表 8", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E16", "4.3 表 9", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E17", "4.3 表 9", "flagos-pim-compiler/test-results/ceva-phase-bench", "仿真实测"),
    ("E18", "4.4 表 10", "flagos-pim-compiler/test-results/ceva-phase-bench", "仿真实测"),
    ("E19", "4.4 表 11", "flagos-pim-compiler/test-results/ceva-phase-bench/dimm_roofline.md", "拟合"),
    ("E20", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E21", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E22", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E23", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E24", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E25", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E26", "4.7 表 17", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E27", "4.5 表 12", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E28", "4.5 表 13", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E29", "4.5 表 13", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E30", "4.5 表 13", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E31", "4.6 表 14", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E32", "4.6 表 14", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E33", "4.6 表 15", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E34", "4.6 表 15", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E35", "4.6 表 15", "flagos-pim-compiler/test-results/ceva-phase-bench", "仿真实测"),
    ("E36", "4.6 表 15", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E37", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E38", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E39", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E40", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E41", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench", "仿真实测"),
    ("E42", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench", "仿真实测"),
    ("E43", "4.6 表 16", "flagos-pim-compiler/test-results/ceva-phase-bench/smpu-closedbatch-32/cache/compile/ca35419f35783ae20fa539b0e7999641e067ab831ec469a34461b923ecc4d585/attempt-055a705c/placement.json", "编译期规划"),
    ("E44", "4.7 表 17", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E45", "4.7 表 17", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E46", "4.8、附录B", "../ceva/runs/prompt2048_750_20261210/logs/04_step_4096_failed.log", "ceva_measured"),
    ("E47", "4.8", "../ceva/runs/prompt2048_grouped_20261212/run/segmented_counters.json", "ceva_measured"),
    ("E48", "4.8", "tmp/ceva-single-dpu-llama2-7b-20261213/sources/slm.png", "厂商图表与项目记录"),
    ("E49", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E50", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E51", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E52", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E53", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E54", "4.8 表 18", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E55", "4.8", "../ceva/runs/prompt2048_750_20261210/ddr_output/prompt_map.ini", "gs_output与容量预算"),
    ("E56", "4.3", "flagos-pim-compiler/test-results/ceva-phase-bench/roofline.md", "拟合"),
    ("E57", "历史资料", "tmp/ceva-perf-ana-llama2-7b-phasebench-20261206/results.json", "仿真实测"),
    ("E58", "4.5", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E59", "附录A", "../ceva/runs/t7_750_dev/run/performance_counters.txt", "ceva_measured"),
    ("E60", "附录A", "tmp/ceva-perf-ana-llama2-7b-phasebench-20261213/reconciliation.json", "对账"),
    ("E61", "历史对账", "tmp/ceva-perf-ana-llama2-7b-phasebench-20261213/reconciliation.json", "对账"),
    ("E62", "历史对账", "tmp/ceva-perf-ana-llama2-7b-phasebench-20261213/reconciliation.json", "对账"),
    ("E63", "历史对账", "tmp/ceva-perf-ana-llama2-7b-phasebench-20261213/reconciliation.json", "对账"),
    ("E64", "历史对照", "flagos-pim-compiler/test-results/ceva-phase-bench/single-smpu-out128", "仿真实测"),
    ("E65", "4.8", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E66", "历史资料", "genesim/models/llama2_7b_vendor_phase_in256_pp1.json", "gs_output"),
    ("E67", "4.2 表8b", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E68", "4.6 表15c", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E69", "4.6 表15d", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E70", "4.3、4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E71", "4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/baseline", "仿真实测"),
    ("E72", "4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/single", "仿真实测"),
    ("E73", "4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "仿真实测"),
    ("E74", "4.9", "flagos-pim-compiler/test-results/ceva-phase-bench/aggregate.json", "容量规划"),
]


def _evidence_field(path: str) -> str:
    name = path.rsplit("/", 1)[-1]
    if name == "aggregate.json":
        return "lane"
    if name == "batch_metrics.json":
        return "groups[].weight_bytes_per_decode_token"
    if name == "summary.json":
        return "summary"
    if name == "dimm_roofline.md":
        return "dimm_roofline"
    if name == "roofline.md":
        return "roofline_table"
    if name == "placement.json":
        return "placement"
    if name.endswith(".json") and "vendor_phase" in name:
        return "vendor_phase_table"
    if "." not in name:
        return "lane_artifact"
    return "artifact"


_EVIDENCE_BASE_PREFIX = "flagos-pim-compiler/test-results/ceva-phase-bench"


def _evidence_kind(path: str) -> str:
    """区分本次评测产物、外部只读输入与历史外部证据。"""
    if path.startswith("tmp/") or not (
            path.startswith("flagos-pim-compiler/")
            or path.startswith("genesim/")):
        return "historical_external"
    if path.startswith(_EVIDENCE_BASE_PREFIX):
        return "generated"
    return "external_input"


EVIDENCE_RULES: Dict[str, Dict[str, Any]] = {}
for _evidence_id, _sections, _path, _evidence_class in _EVIDENCE_ROWS:
    _rule: Dict[str, Any] = {
        "path": _path,
        "sections": _sections,
        "evidence_class": _evidence_class,
        "field": _evidence_field(_path),
        "kind": _evidence_kind(_path),
    }
    if _path.startswith(_EVIDENCE_BASE_PREFIX):
        _tail = _path[len(_EVIDENCE_BASE_PREFIX):].lstrip("/")
        _rule["tail"] = _tail
        if "/cache/compile/" in _tail and _tail.endswith("/placement.json"):
            _rule["glob"] = re.sub(
                r"/cache/compile/[^/]+/attempt-[^/]+/placement\.json$",
                "/cache/compile/*/attempt-*/placement.json", _tail)
    EVIDENCE_RULES[_evidence_id] = _rule
for _table_name, _entry in REPORT_MATRIX.items():
    _entry.setdefault("report_location", _table_name)

_TABLE_TITLE_RE = re.compile(r"^表\s*(\d+[a-z]?)\s")
_EVIDENCE_ID_RE = re.compile(r"^E(\d+)$")


def _normalize(text: str) -> str:
    text = text.replace("\\\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def check_report_matrix(docx_path: str | Path) -> List[str]:
    """解析报告 docx，逐表、逐命令、逐证据检查矩阵覆盖，返回问题清单。"""
    problems: List[str] = []
    path = Path(docx_path)
    if not path.is_file():
        return [f"报告文档不存在：{path}"]
    try:
        import docx
    except ImportError as exc:
        return [f"缺少 python-docx，无法解析报告：{exc}"]
    try:
        document = docx.Document(str(path))
    except Exception as exc:
        return [f"无法解析报告文档 {path}：{exc}"]

    from docx.table import Table
    from docx.text.paragraph import Paragraph

    table_pairs = []
    current_title = None
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(child, document).text.strip()
            match = _TABLE_TITLE_RE.match(text)
            if match:
                current_title = f"表 {match.group(1)}"
        elif tag == "tbl":
            table_pairs.append((current_title, Table(child, document)))
            current_title = None
    found_tables = {title for title, _ in table_pairs if title}
    expected_order = list(REPORT_MATRIX)
    actual_order = [title for title, _ in table_pairs]
    if actual_order != expected_order:
        problems.append(
            f"报告表格顺序或表号与矩阵不一致：{actual_order}")

    appendix_start = None
    appendix_end = None
    for index, paragraph in enumerate(document.paragraphs):
        text = paragraph.text.strip()
        if "附录B复现命令" in text:
            appendix_start = index
        if "附录C数据与证据索引" in text:
            appendix_end = index

    expected_tables = set(REPORT_MATRIX)
    missing_tables = sorted(expected_tables - found_tables)
    if missing_tables:
        problems.append(f"报告缺少矩阵登记的表：{missing_tables}")
    extra_tables = sorted(found_tables - expected_tables)
    if extra_tables:
        problems.append(f"报告出现矩阵未登记的表：{extra_tables}")
    if len(document.tables) != len(REPORT_MATRIX):
        problems.append(
            f"报告表格数 {len(document.tables)} 与矩阵表号数 "
            f"{len(REPORT_MATRIX)} 不一致")
    for title, table in table_pairs:
        entry = REPORT_MATRIX.get(title)
        if entry is None or table is None:
            continue
        rows = [[_normalize(cell.text) for cell in row.cells]
                for row in table.rows]
        if not rows:
            problems.append(f"{title} 正文为空")
            continue
        columns = tuple(rows[0])
        if columns != tuple(entry["report_columns"]):
            problems.append(
                f"{title} 列标题与矩阵不一致：报告 {list(columns)}")
        if len(rows) != entry["report_rows"]:
            problems.append(
                f"{title} 行数 {len(rows)} 与矩阵 "
                f"{entry['report_rows']} 不一致")
        leading = tuple(entry["report_leading"])
        actual_leading = (
            tuple(rows[1][:len(leading)]) if len(rows) > 1
            else tuple(rows[0][:len(leading)]))
        if actual_leading != leading:
            problems.append(
                f"{title} 首行关键单元格与矩阵不一致："
                f"报告 {list(actual_leading)}")

    if appendix_start is None or appendix_end is None:
        problems.append("报告缺少附录 B 或附录 C 段落")
    else:
        appendix_text = _normalize("\n".join(
            paragraph.text
            for paragraph in document.paragraphs[appendix_start:appendix_end]
        ))
        for stage in APPENDIX_B_STAGES:
            for token in stage.get("check_tokens", ()):
                if _normalize(token) not in appendix_text:
                    problems.append(
                        f"附录 B 第 {stage['step']} 步命令未覆盖：{token}")

    evidence_ids = set()
    docx_evidence_paths: Dict[str, str] = {}
    if document.tables:
        table = document.tables[-1]
        for row in table.rows[1:]:
            cells = [cell.text.strip() for cell in row.cells]
            if not cells or not _EVIDENCE_ID_RE.match(cells[0]):
                continue
            evidence_ids.add(cells[0])
            if len(cells) >= 4:
                docx_evidence_paths[cells[0]] = cells[3]
    expected_ids = set(EVIDENCE_RULES)
    if evidence_ids != expected_ids:
        problems.append(
            "表 21 证据编号与矩阵规则不一致："
            f"缺少 {sorted(expected_ids - evidence_ids)}，"
            f"多出 {sorted(evidence_ids - expected_ids)}")
    for evidence_id, rule in sorted(EVIDENCE_RULES.items()):
        if evidence_id in docx_evidence_paths:
            docx_path = docx_evidence_paths[evidence_id]
            if docx_path != rule["path"]:
                problems.append(
                    f"{evidence_id} 产物路径不一致：报告 {docx_path}，"
                    f"矩阵 {rule['path']}")

    repo_root = Path(__file__).resolve().parent.parent
    for table_name, entry in REPORT_MATRIX.items():
        for script in entry.get("scripts", ()):
            if script.startswith("scripts/") and not (repo_root / script).is_file():
                problems.append(
                    f"{table_name} 登记的脚本不存在：{script}")
    for stage in APPENDIX_B_STAGES:
        for script in stage.get("scripts", ()):
            if script.startswith("scripts/") and not (repo_root / script).is_file():
                problems.append(
                    f"附录 B 第 {stage['step']} 步脚本不存在：{script}")
    return problems

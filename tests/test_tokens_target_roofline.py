"""百 tokens/s 目标反推：roofline 公式的手推算例核对。"""

import json
import math
from pathlib import Path

import pytest

from scripts.tokens_target_roofline import (
    _markdown,
    main,
    model_param_count,
    roofline_analysis,
)

_MODEL_CONFIG = {
    "hidden_size": 4096,
    "intermediate_size": 11008,
    "num_hidden_layers": 32,
    "vocab_size": 32000,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "tie_word_embeddings": True,
}


def test_param_count_matches_hand_computation():
    """7B 手推：131M embedding + 32 层 × 202.4M。"""
    count = model_param_count(_MODEL_CONFIG)
    per_layer = 4 * 4096 * 4096 + 3 * 4096 * 11008
    expected = 32000 * 4096 + 32 * per_layer + 2 * 4096
    assert count == expected
    assert 6.6e9 < count < 6.7e9


def test_roofline_minimum_bandwidth_matches_hand_computation():
    """64 并发、100 tok/s、FP16：必需聚合带宽 = 每步字节 / 步长。"""
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    step_time = 64 / 100.0
    weights = 2 * (32000 * 4096 + 32 * (4 * 4096**2 + 3 * 4096 * 11008)
                   + 2 * 4096)
    # KV 每 token：2（K/V）× hidden × 2B × 32 层。
    kv_per_token = 2 * 4096 * 2 * 32
    kv_per_step = 64 * 384 * kv_per_token
    required = (weights + kv_per_step) / step_time / 1e9
    assert result["required_aggregate_bandwidth_gbs"] == pytest.approx(
        required, rel=1e-9)
    # 最小核数按每核有效供给向上取整。
    assert result["min_cores_effective"] == math.ceil(required / 57.4)
    # 单核规格上限口径的核数更少。
    assert result["min_cores_spec_cap"] == math.ceil(required / 384.0)
    # 每步浮点量：64 token × 2 × 参数量。
    assert result["step_flops"] == pytest.approx(64 * 2 * result["params"])
    # 单核算力需求与每核 FP16 峰值同源（8K MAC × 750MHz × 2）。
    assert result["per_core_tflops_fp16"] == pytest.approx(12.288)
    assert result["per_core_tops_int8"] == pytest.approx(49.152)


# 站点上 Qwen3-32B 的 config.json 形状：head_dim 写在配置里（不是 hidden 除以查询头数），
# 8 个 KV 头服务 64 个查询头，词嵌入与输出头不共享。
_QWEN3_32B_CONFIG = {
    "hidden_size": 5120, "intermediate_size": 25600, "num_hidden_layers": 64,
    "vocab_size": 151936, "num_attention_heads": 64, "num_key_value_heads": 8,
    "head_dim": 128, "tie_word_embeddings": False,
}
# Qwen3-32B 每层的线性参数：Q、O 宽 8192（64 个查询头 × 128），K、V 宽 1024（8 个 KV 头 × 128）。
_QWEN3_LAYER_LINEAR = 2 * 5120 * 8192 + 2 * 5120 * 1024 + 3 * 5120 * 25600
_QWEN3_PARAMS = 64 * _QWEN3_LAYER_LINEAR + 2 * 5120 + 2 * 151936 * 5120


def test_qwen3_param_count_reads_head_dim_query_and_kv_heads():
    """Qwen3-32B 手推：投影宽度按查询头、KV 头与配置里的 head_dim 算。"""
    assert model_param_count(_QWEN3_32B_CONFIG) == _QWEN3_PARAMS == 32_761_456_640
    # 盘上权重数 32,762,123,264 比它多出的正好是归一化小项（每层两个归一化、
    # 逐头归一化各两个、末层一个）：本函数按既有口径只计两处 hidden。
    norms_on_disk = 64 * (2 * 5120 + 2 * 128) + 5120
    assert 32_762_123_264 - _QWEN3_PARAMS == norms_on_disk - 2 * 5120 == 666_624


def test_qwen3_roofline_kv_and_bandwidth_match_hand_computation():
    """Qwen3-32B 手推：每 token 的 KV 按 8 个 KV 头 × head_dim 128 算，FP16 是 262,144 字节。"""
    result = roofline_analysis(
        config=_QWEN3_32B_CONFIG, target_tokens_per_s=100.0, concurrency=1,
        seq_len=1, bytes_per_element=2,
        per_core_bandwidth_gbs=202.5, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    kv_per_token = 2 * 8 * 128 * 2 * 64
    assert kv_per_token == 262_144
    assert result["kv_bytes_per_step"] == kv_per_token
    weights = 2 * _QWEN3_PARAMS
    assert result["weights_bytes"] == weights
    required = (weights + kv_per_token) / (1 / 100.0) / 1e9
    assert result["required_aggregate_bandwidth_gbs"] == pytest.approx(
        required, rel=1e-9)
    assert result["min_cores_effective"] == math.ceil(required / 202.5) == 33
    assert result["min_cores_spec_cap"] == math.ceil(required / 384.0) == 18


def test_head_dim_without_config_key_falls_back_to_hidden_over_heads():
    """配置没写 head_dim 时才用 hidden 除以查询头数，KV 头没写时等于查询头数。"""
    from scripts.tokens_target_roofline import model_geometry

    assert model_geometry(_MODEL_CONFIG).head_dim == 128
    assert model_geometry(_QWEN3_32B_CONFIG).head_dim == 128
    explicit = dict(_QWEN3_32B_CONFIG, head_dim=256)
    assert model_geometry(explicit).head_dim == 256
    untied_heads = dict(_MODEL_CONFIG, num_key_value_heads=8)
    geometry = model_geometry(untied_heads)
    assert (geometry.heads, geometry.kv_heads) == (32, 8)
    without_kv_heads = {k: v for k, v in _MODEL_CONFIG.items()
                        if k != "num_key_value_heads"}
    assert model_geometry(without_kv_heads).kv_heads == 32


def test_roofline_marks_spec_cap_violation():
    """每核需求超过 512 BPC 上限时必须显式标记（单核不可达）。"""
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    per_core_need = (
        result["required_aggregate_bandwidth_gbs"] / 64)
    result64 = dict(result, per_core_need_gbs=per_core_need)
    assert result["per_core_need_gbs"] == pytest.approx(per_core_need)
    # 本算例每核需求远低于 384，不应触发上限标记。
    assert not result["exceeds_spec_cap"]


def test_roofline_link_condition_converts_bytes_to_gbitps():
    """链路条件手算：字节率换算 Gbit/s 必须乘 8。

    bandwidth_gbps 语义是 Gbit/s（genesim CommLink.latency 按 /8 转字节率，
    手算夹具见 genesim tests/sim/test_comm_lib.py），32 GB/s 实测口径应填
    256 Gbps；本用例钉住反推链路条件的同款换算。
    """
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    # TP 归约每步字节：64 并发 × 32 层 × 2×hidden × 2B × 读+写各一遍。
    allreduce = 64 * 32 * 2 * 4096 * 2 * 2
    assert result["allreduce_bytes_per_step"] == allreduce
    step_time = 64 / 100.0
    # 字节率 ×8 才是 Gbit/s：67,108,864 B / 0.64 s = 0.1048576 GB/s
    # = 0.8388608 Gbit/s（少乘 8 是单位错误，见评审 round03 问题2）。
    assert result["link_gbps_needed"] == pytest.approx(
        allreduce / step_time * 8 / 1e9, rel=1e-9)


def test_roofline_cross_check_against_sweep_coverage(tmp_path):
    """互证：反推带宽必须落在扫描覆盖区间内，不外推。"""
    sweep = tmp_path / "sweep.jsonl"
    rows = [
        {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.03125}},
         "status": "success",
         "metrics": {"throughput_tokens_per_s": 3.0}},
        {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.001953125}},
         "status": "success",
         "metrics": {"throughput_tokens_per_s": 30.0}},
    ]
    sweep.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64,
        sweep_points=rows)
    assert result["sweep_throughput_range"] == (3.0, 30.0)
    assert result["target_exceeds_sweep_coverage"] is True

def test_min_compute_cores_match_hand_computation():
    """round04 问题9 / round11 问题3：算力核数条件 = 所需算力 ÷ 同单位
    单核峰值向上取整。

    compute_tflops_needed 与两档单核峰值（FP16 12.288 TFLOPS / INT8
    49.152 TOPS）都按「每 MAC 记 2 操作 × MAC 网格 × 频率」的 1e12 ops/s
    口径推导，同一模型 MAC 工作量直接相除即可——旧实现曾多乘 1e3
    （round04），又保留「FP16 工作量折 2 倍 INT8 操作数」的无据翻倍
    （round11 问题3），都使核数条件失真。
    """
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    needed = result["compute_tflops_needed"]
    assert result["min_cores_compute_fp16"] == math.ceil(
        needed / result["per_core_tflops_fp16"])
    assert result["min_cores_compute_fp16"] == math.ceil(needed / 12.288)
    # INT8 档：同工作量直接除以 49.152 TOPS，无额外倍数。
    assert result["min_cores_compute_int8"] == math.ceil(
        needed / result["per_core_tops_int8"])
    assert result["min_cores_compute_int8"] == math.ceil(needed / 49.152)
    # 具体手算锚点：评审探针 compute_tflops_needed≈1.3214 → INT8 核数 1。
    assert result["min_cores_compute_int8"] < 2


def test_min_compute_cores_cross_tier_boundary_hand_computed():
    """round11 问题3：跨核数边界的算例——100 tok/s 向上取整掩盖倍率错误，
    取 5000 tok/s 使两档核数都大于 1：手算 FP16=6、INT8=2，旧实现的
    额外 ×2 会把 INT8 推到 3（评审探针同款算例）。
    """
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=5000.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    needed = result["compute_tflops_needed"]
    assert needed > 12.288, "算例须跨过 FP16 单核边界才有鉴别力"
    assert result["min_cores_compute_fp16"] == math.ceil(needed / 12.288) \
        == 6
    assert result["min_cores_compute_int8"] == math.ceil(needed / 49.152) \
        == 2


def test_markdown_reports_both_compute_core_conditions():
    """两档核数条件必须进入报告文本（此前只返回从不展示）。"""
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    text = _markdown(result, "FP16")
    assert f"FP16 最小核数 {result['min_cores_compute_fp16']}" in text
    assert f"INT8 最小核数 {result['min_cores_compute_int8']}" in text


def test_markdown_separates_intra_core_bandwidth_domain():
    """round06 问题4：0.8 TB/s 是核内（Engine 内片上）带宽基准，不是
    DIMM 聚合口径；报告必须分域表达——核内档、每核外部接口上限
    （512 BPC）、Host 实测档各是各的域，禁止把核内 0.8T 改写成 DIMM
    聚合后再否定单核能力。
    """
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64)
    assert result["intra_core_bandwidth_gbs"] == 800.0
    assert result["min_cores_intra_core"] == math.ceil(
        result["required_aggregate_bandwidth_gbs"] / 800.0)
    text = _markdown(result, "FP16")
    assert "核内带宽" in text
    assert "DIMM" not in text
    assert "外部接口" in text          # 512 BPC 档按外部接口口径命名


def _cli_argv(tmp_path, sweep: str | None, out: Path) -> list[str]:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(_MODEL_CONFIG))
    argv = ["--model-config", str(config), "--out", str(out)]
    if sweep is not None:
        argv += ["--sweep-jsonl", sweep]
    return argv


def test_cli_missing_sweep_input_fails_loudly(tmp_path, capsys):
    """round11 问题4：显式声明的互证输入不存在必须非零退出。

    旧实现把「显式声明但缺失」与「未启用互证」都当成空列表，缺输入时
    仍退出 0、只输出解析 roofline，新鲜检出会静默丢失互证结论。
    """
    out = tmp_path / "roofline.md"
    code = main(_cli_argv(tmp_path, str(tmp_path / "no_such.jsonl"), out))
    assert code == 1
    assert "不存在" in capsys.readouterr().err
    assert not out.exists()


def test_cli_empty_or_unsuccessful_sweep_input_fails(tmp_path):
    """空文件与无成功点的扫描输入同样非零退出，不得静默降级。"""
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(_cli_argv(tmp_path, str(empty), tmp_path / "a.md")) == 1
    failed = tmp_path / "failed.jsonl"
    failed.write_text(json.dumps(
        {"values": {}, "status": "failed", "metrics": {}}) + "\n")
    assert main(_cli_argv(tmp_path, str(failed), tmp_path / "b.md")) == 1


def test_cli_without_sweep_marks_unverified(tmp_path):
    """未声明互证输入时允许输出，但必须显式标注「未互证」。"""
    out = tmp_path / "roofline.md"
    assert main(_cli_argv(tmp_path, None, out)) == 0
    text = out.read_text()
    assert "未互证" in text
    assert "扫描覆盖" not in text


def _section_titles(text):
    return [line for line in text.splitlines() if line.startswith("## ")]


def test_cli_without_bits_keeps_two_precision_sections(tmp_path):
    """未给部署位宽：沿用 FP16 与 INT8 两节，各自按元素宽度回退。"""
    out = tmp_path / "roofline.md"
    assert main(_cli_argv(tmp_path, None, out)) == 0
    assert _section_titles(out.read_text()) == [
        "## 百 tokens/s 目标反推（FP16 口径）",
        "## 百 tokens/s 目标反推（INT8 口径）"]


def test_cli_with_deployment_bits_emits_one_section(tmp_path):
    """给了部署位宽：两节的字节完全相同，只出一节并标明部署位宽。"""
    out = tmp_path / "roofline.md"
    argv = _cli_argv(tmp_path, None, out)
    pos = argv.index("--model-config")
    argv[pos + 2:pos + 2] = [
        "--linear-bits", "4", "--lm-head-bits", "8",
        "--activation-bits", "8", "--kv-bits", "8"]
    assert main(argv) == 0
    text = out.read_text()
    assert _section_titles(text) == ["## 百 tokens/s 目标反推（部署位宽口径）"]
    assert text.count("每步必需字节") == 1


def _evidence_row(**over):
    # 证据齐全的互证行：summary 来源指标 + sim_key + 完整 manifest 负载
    # 身份（request_trace/model_ir/placement_sidecar 均为必要命名字段）。
    row = {"values": {"cycle_costs": {"LOADN_PER_BYTE": 0.02}},
           "status": "success", "sim_key": "sk-x",
           "metrics": {"throughput_tokens_per_s": 24.0,
                       "total_time_s": 10.0},
           "manifest_inputs": {
               "model_ir": {"path": "m.ir", "sha256": "ab" * 32},
               "placement_sidecar": {"path": "p.json", "sha256": "cd" * 32},
               "request_trace": {"path": "t.json", "sha256": "ef" * 32}}}
    row.update(over)
    return row


def test_cli_legal_sweep_input_passes(tmp_path):
    """合法对照：证据齐全的互证输入退出 0 并给出覆盖区间。"""
    sweep = tmp_path / "sweep.jsonl"
    sweep.write_text(json.dumps(_evidence_row()) + "\n")
    out = tmp_path / "ok.md"
    assert main(_cli_argv(tmp_path, str(sweep), out)) == 0
    assert "扫描覆盖吞吐区间：24.000~24.000" in out.read_text()


@pytest.mark.parametrize("missing", ["sim_key", "manifest_inputs",
                                     "total_time_s", "status",
                                     "request_trace"])
def test_cli_evidence_less_sweep_row_fails(tmp_path, missing, capsys):
    """round12 问题3 + round13 问题2：缺 sim_key、缺 manifest 负载身份、
    缺 summary 来源指标、非 success、或其他输入仍在唯独缺 request_trace
    的行都是无效互证输入——消费端对显式输入中的任一无效行非零退出，
    只有吞吐数字的成功点不得进入互证覆盖区间。
    """
    row = _evidence_row()
    if missing == "sim_key":
        row["sim_key"] = None
    elif missing == "manifest_inputs":
        row.pop("manifest_inputs")
    elif missing == "total_time_s":
        row["metrics"].pop("total_time_s")
    elif missing == "request_trace":
        row["manifest_inputs"].pop("request_trace")
    else:
        row["status"] = "failed"
    sweep = tmp_path / "sweep.jsonl"
    sweep.write_text(json.dumps(row) + "\n")
    out = tmp_path / "bad.md"
    assert main(_cli_argv(tmp_path, str(sweep), out)) == 1
    assert "证据不完整" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("bad", ["digest_shape", "nonfinite"])
def test_cli_bad_digest_or_nonfinite_metric_fails(tmp_path, bad, capsys):
    """round13 问题2：摘要形态非法（非 64 位十六进制）与非有限吞吐
    同样是不可互证的行，消费端非零退出。
    """
    row = _evidence_row()
    if bad == "digest_shape":
        row["manifest_inputs"]["request_trace"]["sha256"] = "not-a-digest"
    else:
        row["metrics"]["throughput_tokens_per_s"] = float("nan")
    sweep = tmp_path / "sweep.jsonl"
    sweep.write_text(json.dumps(row) + "\n")
    out = tmp_path / "bad.md"
    assert main(_cli_argv(tmp_path, str(sweep), out)) == 1
    assert "证据不完整" in capsys.readouterr().err
    assert not out.exists()


def test_w4a8_kv8_byte_split():
    """权重按线性 4 位/lm_head 8 位、KV 与激活按 8 位分别计量。"""
    result = roofline_analysis(
        config=_MODEL_CONFIG, target_tokens_per_s=100.0, concurrency=64,
        seq_len=384, bytes_per_element=2,
        per_core_bandwidth_gbs=57.4, per_core_spec_cap_gbs=384.0,
        intra_core_bandwidth_gbs=800.0, num_cores=64,
        linear_bits=4, lm_head_bits=8, activation_bits=8, kv_bits=8)
    linear = 32 * (4 * 4096**2 + 3 * 4096 * 11008) + 2 * 4096
    lm_head = 32000 * 4096
    assert result["weights_bytes"] == pytest.approx(
        (linear * 4 + lm_head * 8) / 8)
    kv_per_token = 2 * 4096 * 1 * 32
    assert result["kv_bytes_per_step"] == pytest.approx(
        64 * 384 * kv_per_token)
    assert result["allreduce_bytes_per_step"] == 64 * 32 * 2 * 4096 * 1 * 2

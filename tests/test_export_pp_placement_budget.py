"""放置导出脚本的硬件参数入口。

num-dpus / mram-bytes / sys-reserve-bytes 缺省从 CEVA 画像推导（64 核、
每核 8,000,000,000 B、无系统预留）；其他场景可用命令行显式覆盖。
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from transformers import LlamaConfig, LlamaForCausalLM

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT = _REPO_ROOT / "scripts" / "export_pp_placement.py"
_spec = importlib.util.spec_from_file_location("export_pp_placement", _SCRIPT)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)


def _parse(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["export_pp_placement.py", *args])
    return _module.parse_args()


def test_defaults_come_from_the_ceva_profile(monkeypatch):
    """未显式给出时，核数与字节预算都从 CEVA 64 核画像推导。"""
    args = _parse(monkeypatch, "--num-stages", "4")
    assert args.num_dpus is None
    assert args.mram_bytes is None
    assert args.sys_reserve_bytes is None
    profile = _module.apply_profile_defaults(args)
    assert profile.total_clusters == 64
    assert args.num_dpus == 64
    assert args.mram_bytes == 8_000_000_000
    assert args.sys_reserve_bytes == 0


def test_explicit_num_dpus_beats_the_profile(monkeypatch):
    args = _parse(monkeypatch, "--num-stages", "4", "--num-dpus", "32")
    _module.apply_profile_defaults(args)
    assert args.num_dpus == 32
    # 未覆盖的项仍从画像取。
    assert args.mram_bytes == 8_000_000_000


def test_mram_bytes_override(monkeypatch):
    args = _parse(
        monkeypatch, "--num-stages", "4", "--mram-bytes", "7000000000")
    _module.apply_profile_defaults(args)
    assert args.mram_bytes == 7000000000
    assert args.num_dpus == 64


def test_sys_reserve_override(monkeypatch):
    args = _parse(
        monkeypatch, "--num-stages", "4", "--sys-reserve-bytes", str(64 * 2**20))
    _module.apply_profile_defaults(args)
    assert args.sys_reserve_bytes == 64 * 2**20


def test_budget_uses_the_requested_bytes():
    hw = _module.build_hw_budget(8000000000, 64 * 2**20)
    assert hw.mram_bytes == 8000000000
    assert hw.sys_reserve_bytes == 64 * 2**20
    assert hw.align == 64


def test_rejects_non_positive_mram_bytes():
    with pytest.raises(SystemExit):
        _module.build_hw_budget(0, 0)


def test_rejects_reserve_larger_than_capacity():
    with pytest.raises(SystemExit):
        _module.build_hw_budget(1 << 20, 1 << 20)


def test_num_tasklets_defaults_to_four_and_accepts_override(monkeypatch):
    """--num-tasklets 缺省 4 保持现行为；显式传值可跟随到导出链。"""
    args = _parse(monkeypatch, "--num-stages", "4")
    assert args.num_tasklets == 4
    args = _parse(
        monkeypatch, "--num-stages", "4", "--num-tasklets", "8")
    assert args.num_tasklets == 8


def test_model_switch_keeps_llama2_defaults(monkeypatch):
    """--model 缺省 llama2-7b；qwen3-32b 可选；名单外的名字被 argparse 拒绝。"""
    assert _parse(monkeypatch, "--num-stages", "4").model == "llama2-7b"
    args = _parse(monkeypatch, "--num-stages", "8", "--model", "qwen3-32b")
    assert args.model == "qwen3-32b"
    with pytest.raises(SystemExit):
        _parse(monkeypatch, "--num-stages", "8", "--model", "qwen2-7b")


# 合成小 Qwen3 配置的结构参数：8 台 DPU 上只有 tp4_pp2 一种合法切分
# （KV 头 4 个限住张量并行最宽到 4，2 层只够分 1 段或 2 段）。
_QWEN3_SMALL_CONFIG = {
    "model_type": "qwen3",
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 384,
    "num_hidden_layers": 2,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "intermediate_size": 576,
    "vocab_size": 512,
}


def _main_with_small_qwen3(monkeypatch, tmp_path, *argv):
    """模型目录指到只带 config.json 的小配置后跑脚本 main，返回 (退出信息, 装载记录)。

    策略校验只用到 config 与命令行参数，所以目录里没有权重、也没有图骨架：
    校验若发生在装载或图骨架检查之后，这里要么装载被调到，要么报的是别的错。
    退出信息是 `SystemExit` 带的消息：作为进程运行时，解释器把它打到 stderr 并以 1 退出。
    """
    model_dir = tmp_path / "Qwen3-small"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(_QWEN3_SMALL_CONFIG))
    monkeypatch.setenv("QWEN3_32B_MODEL_DIR", str(model_dir))
    monkeypatch.setattr(sys, "argv", ["export_pp_placement.py", *argv])
    loads = []
    monkeypatch.setattr("runtime.compile.load_causal_lm",
                        lambda *args, **kwargs: loads.append((args, kwargs)))
    # 小配置目录没有 tokenizer：int8 KV 标定用固定 scale 占位，让流程走到图骨架检查。
    monkeypatch.setattr(
        _module, "kv_scales_for_deployment",
        lambda model, model_dir, kv_bits: [(0.047, 0.0098)] if kv_bits == 8 else None)
    # 共享 models/ 目录可能已有真实 qwen3_32b.ir；此处把图骨架目录指到空目录，
    # 保证验证停在“找不到图骨架”的退出分支，不受本机其他产物影响。
    empty_models = tmp_path / "genesim-models"
    empty_models.mkdir(exist_ok=True)
    monkeypatch.setattr(_module, "genesim_models_dir", lambda *a, **k: empty_models)
    with pytest.raises(SystemExit) as exc_info:
        _module.main()
    return exc_info.value.code, loads


def test_illegal_strategy_is_rejected_before_loading_weights(
        monkeypatch, tmp_path):
    """策略不合法时在装载权重之前退出，提示里的合法取值只有 tp4_pp2。"""
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path,
        "--num-dpus", "8", "--num-stages", "1", "--model", "qwen3-32b")
    assert message, "退出码必须非零"
    assert loads == [], "策略不合法却装载了权重"
    assert "tp4_pp2" in message, message
    for name in ("tp8_pp1", "tp2_pp4", "tp1_pp8"):
        assert name not in message, f"提示里混进了不合法的 {name}：{message}"


@pytest.mark.parametrize("num_stages", ["0", "-8"])
def test_zero_or_negative_stage_count_is_rejected_before_loading_weights(
        monkeypatch, tmp_path, num_stages):
    """段数是 0 或负数时与别的非法段数走同一条路：装载权重之前带着合法取值退出，不是除零错误。"""
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path,
        "--num-dpus", "8", "--num-stages", num_stages, "--model", "qwen3-32b")
    assert "num_stages must be positive" in message, message
    assert loads == [], "策略不合法却装载了权重"


def test_illegal_partition_plan_is_rejected_before_loading_weights(
        monkeypatch, tmp_path):
    """按 --partition-plan 导出时同样先按方案构造策略，方案不合法就不装载权重。"""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"version": 1, "num_dpus": 8, "num_stages": 1}))
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path, "--partition-plan", str(plan), "--model", "qwen3-32b")
    assert message, "退出码必须非零"
    assert loads == [], "方案不合法却装载了权重"
    assert "tp4_pp2" in message, message


def test_standalone_export_rejects_partial_cores_before_loading_weights(
        monkeypatch, tmp_path):
    """CEVA 画像下不带方案时核映射由导出器补出，策略必须用满全部核：装载权重之前就退出。"""
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path,
        "--num-dpus", "8", "--num-stages", "2", "--model", "qwen3-32b")
    assert loads == [], "策略没用满全部核却装载了权重"
    assert "用满全部核" in message, message


def test_partial_partition_plan_with_mapping_passes_the_core_check(
        monkeypatch, tmp_path):
    """带核映射的方案按映射核对，映射优先于整核一对一要求，不再被全核规则拒绝。"""
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "version": 1, "num_dpus": 8, "num_stages": 2, "source": "fixed_tp4_pp2",
        "dpu_to_cluster": [[dpu_id // 8, dpu_id % 8] for dpu_id in range(8)]}))
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path, "--partition-plan", str(plan), "--model", "qwen3-32b")
    assert loads == [], "核核对没通过就继续装载了权重"
    assert "用满全部核" not in message, message
    assert "图骨架" in message, message


def test_standalone_entry_rejects_bad_explicit_mappings(
        monkeypatch, tmp_path):
    """独立入口同样执行显式映射的唯一性、完整性与边界校验。"""
    cases = (
        ("duplicate", [[0, 0]] * 8, "同一个物理核"),
        ("short", [[0, 0]] * 4, "必须给全"),
        ("out_of_range",
         [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [0, 8]],
         "越界"),
    )
    for name, mapping, pattern in cases:
        plan = tmp_path / f"{name}.json"
        plan.write_text(json.dumps({
            "version": 1, "num_dpus": 8, "num_stages": 2,
            "source": "fixed_tp4_pp2", "dpu_to_cluster": mapping}))
        run_dir = tmp_path / name
        run_dir.mkdir()
        message, loads = _main_with_small_qwen3(
            monkeypatch, run_dir, "--partition-plan", str(plan),
            "--model", "qwen3-32b")
        assert loads == [], f"{name} 映射非法却装载了权重"
        assert pattern in message, (name, message)


def test_standalone_entry_rejects_one_core_without_mapping(
        monkeypatch, tmp_path):
    """不带映射且策略只用 1 颗核时，独立入口在装载权重之前拒绝。"""
    message, loads = _main_with_small_qwen3(
        monkeypatch, tmp_path, "--num-dpus", "1", "--num-stages", "1",
        "--model", "qwen3-32b")
    assert loads == []
    assert "用满全部核" in message, message


def _plan_file(tmp_path, text) -> Path:
    path = tmp_path / f"plan-{len(list(tmp_path.glob('plan-*.json')))}.json"
    path.write_text(text)
    return path


def _cli_export_under_one_core_ceva(monkeypatch, tmp_path, *strategy_argv, clusters=1):
    """在 1 台设备 × `clusters` 个核的 CEVA 画像下跑完整的 `main`，返回 (画像, 放置 sidecar)。

    整核一对一的契约与 64 核画像相同，1 台 DPU 的小模型就能走完导出。
    """
    from contracts.hardware_profile import load_profile
    from tests.test_placement_export import _write_fixture_ir

    model_dir = tmp_path / "tiny-llama"
    LlamaForCausalLM(LlamaConfig(
        vocab_size=32000, hidden_size=64, intermediate_size=176,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=16, bos_token_id=1, eos_token_id=2,
        pad_token_id=0,
    )).eval().save_pretrained(model_dir)
    monkeypatch.setenv("LLAMA2_7B_MODEL_DIR", str(model_dir))
    # 小模型只存权重、没存 tokenizer：int8 KV 的标定改用固定 scale。
    monkeypatch.setattr(
        _module, "kv_scales_for_deployment",
        lambda model, model_dir, kv_bits: [(0.047, 0.0098)] if kv_bits == 8 else None)
    profile = load_profile(_module.DEFAULT_PROFILE).with_fields(
        name="ceva_1core_test", num_pim_devices=1, clusters_per_device=clusters)
    profile_path = tmp_path / "ceva_1core.json"
    profile_path.write_text(json.dumps(profile.to_json()))
    ir_path = tmp_path / "base.ir"
    _write_fixture_ir(ir_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "export_pp_placement.py", *strategy_argv,
        "--profile", str(profile_path), "--ir", str(ir_path),
        "--out-dir", str(out_dir)])
    _module.main()
    sidecar = json.loads(
        (out_dir / "llama2_7b_tp1_pp1_placement.json").read_text())
    return profile, sidecar


def test_standalone_cli_export_under_ceva_writes_the_mapping(monkeypatch, tmp_path):
    """独立导出命令在 CEVA 画像下的产物带核映射，能通过精化前的校验。

    `run_full_pipeline.py --no-pu-mapping` 下发给子进程的就是这条不带
    `--partition-plan` 的命令，所以在这里走完整的 `main`。
    """
    from genesim_bridge.refine_profile import verify_placement_contract

    profile, sidecar = _cli_export_under_one_core_ceva(
        monkeypatch, tmp_path, "--num-stages", "1", "--num-dpus", "1")
    assert sidecar["dpu_to_cluster"] == [[0, 0]]
    verify_placement_contract(profile, sidecar)


def test_full_core_partition_plan_is_exported_with_its_own_mapping(monkeypatch, tmp_path):
    """带核映射、用满画像全部核的方案是合法输入：入口核对放行，映射取自方案。"""
    from genesim_bridge.refine_profile import verify_placement_contract

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "version": 1, "num_dpus": 1, "num_stages": 1,
        "source": "fixed_tp1_pp1", "dpu_to_cluster": [[0, 0]]}))
    profile, sidecar = _cli_export_under_one_core_ceva(
        monkeypatch, tmp_path, "--partition-plan", str(plan))
    assert sidecar["dpu_to_cluster"] == [[0, 0]]
    verify_placement_contract(profile, sidecar)


def test_tp1_single_instance_needs_the_global_shape_caliber(monkeypatch, tmp_path):
    """tp=1 单实例放置默认仍被“用满全部核”拒绝，带 --global-shapes 才放行。

    A/B 对照的全局形状侧（tp1_pp{段数}）就是这种放置：每段 1 台 DPU 算整个算子。
    64 核画像上 1 台 DPU 的方案不带开关时在装载权重之前退出，带上开关后走完导出。
    """
    from genesim_bridge.refine_profile import verify_placement_contract

    plan = json.dumps({
        "version": 1, "num_dpus": 1, "num_stages": 1,
        "source": "ab_global_shapes", "dpu_to_cluster": [[0, 0]]})
    plan_path = str(_plan_file(tmp_path, plan))
    # 负向对照：没带核映射的少用核方案仍按“用满全部核”拒绝；自带映射的方案
    # 按显式映射规则放行，只有全局口径接受它按模型级全局形状编译。
    no_mapping = str(_plan_file(tmp_path, json.dumps({
        "version": 1, "num_dpus": 1, "num_stages": 1,
        "source": "ab_global_shapes"})))
    with monkeypatch.context() as scoped:
        rejected, loads = _main_with_small_qwen3(
            scoped, tmp_path, "--partition-plan", no_mapping)
    assert loads == [], "没声明全局形状口径却放行了少用核的方案"
    assert "用满全部核" in rejected, rejected

    profile, sidecar = _cli_export_under_one_core_ceva(
        monkeypatch, tmp_path, "--partition-plan", plan_path,
        "--global-shapes", clusters=64)
    assert profile.total_clusters == 64
    assert sidecar["dpu_to_cluster"] == [[0, 0]]
    assert sidecar["compiler"]["shape_caliber"] == "global"
    verify_placement_contract(profile, sidecar)

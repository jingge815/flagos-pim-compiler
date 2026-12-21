"""vendor phase 代价采集与 sidecar schema 的单测。

schema 契约见 contracts/vendor_phase.py；采集器见 genesim_bridge/
vendor_phase_costs.py。冻结 M1 样例在 tests/data/vendor_phase/ 下，
由真实厂商产物裁剪而来，字段值逐项断言。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contracts import vendor_phase as vp

_DATA_DIR = Path(__file__).resolve().parent / "data" / "vendor_phase"


def _minimal_sidecar() -> dict:
    """结构合法的最小 sidecar，供 schema 校验的正反用例复用。"""
    return {
        "schema_version": vp.SCHEMA_VERSION,
        "provenance": {
            "configuration": {"frequency_mhz": 1250.0, "cycle_period_ns": 0.8},
            "hardware_context": {"engine_spec": "8k"},
            "staged_profiles": [
                {"stage": "decode",
                 "profile_json": {"path": "/m1-decode", "sha256": "d" * 64},
                 "main_log": {"path": "/m3-decode", "sha256": "3" * 64},
                 "configuration": {"frequency_mhz": 1250.0,
                                   "cycle_period_ns": 0.8},
                 "hardware_context": {"engine_spec": "8k"},
                 "shape": {"query_tokens": 1, "kv_slots": 1024,
                           "dtype": "float16"}},
            ],
            "opcompiler": {"pimir_sha256_by_op": {"3": "a" * 64}},
        },
        "vendor_phases": {
            "decode/RMSNorm_params_20": {
                "layer_name": "RMSNorm_params_20",
                "task_index": 0,
                "node_id": 20,
                "op_type": "RMSNorm_vpu",
                "stage": "decode",
                "engine_cycles": 100.0,
                "compute_cycles": 60.0,
                "dma_cycles": 40.0,
                "memory_bytes": 8388608,
                "input_bytes": 8388608,
                "output_bytes": None,
                "weights_bytes": None,
                "missing_fields": ("output_bytes",),
            },
        },
        "operators": {
            "3": {
                "op_id": 3,
                "op_type": "RMSNORM",
                "gml_node_id": 20,
                "gml_label": "RMSNorm_params_20",
                "vendor_layers": [{"phase": "decode/RMSNorm_params_20",
                                   "share": 1.0}],
                "join": "name_id",
                "stages": {
                    "decode": {
                        "engine_cycles": 100.0,
                        "compute_cycles": 60.0,
                        "dma_cycles": 40.0,
                        "memory_bytes": 8388608,
                        "n_phases": 1,
                        "aggregation": "sum",
                    },
                },
            },
        },
        "coverage": {
            "vendor_layers": 1,
            "mapped_ops": 1,
            "absorbed_ops": 0,
            "replicated_ops": 0,
            "non_gml_ops": 0,
            "gaps": [],
            "task_residual_cycles": {},
            "aggregate_residual": {},
        },
    }


def _dual_stage_sidecar() -> dict:
    """双档最小 sidecar：decode 与 prefill 各一档，引用用规范键。"""
    def _phase(stage, engine):
        return {
            "layer_name": "RMSNorm_params_20",
            "task_index": 0,
            "node_id": 20,
            "op_type": "RMSNorm_vpu",
            "stage": stage,
            "engine_cycles": engine,
            "compute_cycles": engine * 0.6,
            "dma_cycles": engine * 0.4,
            "memory_bytes": 8388608,
            "input_bytes": 8388608,
            "output_bytes": None,
            "weights_bytes": None,
            "missing_fields": ("output_bytes",),
        }

    def _agg(engine):
        return {"engine_cycles": engine, "compute_cycles": engine * 0.6,
                "dma_cycles": engine * 0.4, "memory_bytes": 8388608,
                "n_phases": 1, "aggregation": "sum"}

    configuration = {"frequency_mhz": 1250.0, "cycle_period_ns": 0.8}
    return {
        "schema_version": vp.SCHEMA_VERSION,
        "provenance": {
            "configuration": configuration,
            "hardware_context": {"engine_spec": "8k"},
            "staged_profiles": [
                {"stage": "decode",
                 "profile_json": {"path": "/m1-decode", "sha256": "d" * 64},
                 "main_log": {"path": "/m3-decode", "sha256": "3" * 64},
                 "configuration": dict(configuration),
                 "hardware_context": {"engine_spec": "8k"},
                 "shape": {"query_tokens": 1, "kv_slots": 1024,
                           "dtype": "float16"}},
                {"stage": "prefill",
                 "profile_json": {"path": "/m1-prefill", "sha256": "p" * 64},
                 "main_log": {"path": "/m3-prefill", "sha256": "4" * 64},
                 "configuration": dict(configuration),
                 "hardware_context": {"engine_spec": "8k"},
                 "shape": {"query_tokens": 1024, "kv_slots": 1024,
                           "dtype": "float16"}},
            ],
            "opcompiler": {"pimir_sha256_by_op": {"3": "a" * 64}},
        },
        "vendor_phases": {
            "decode/RMSNorm_params_20": _phase("decode", 100.0),
            "prefill/RMSNorm_params_20": _phase("prefill", 800.0),
        },
        "operators": {
            "3": {
                "op_id": 3, "op_type": "RMSNORM", "gml_node_id": 20,
                "gml_label": "RMSNorm_params_20",
                "vendor_layers": [
                    {"phase": "decode/RMSNorm_params_20", "share": 1.0},
                    {"phase": "prefill/RMSNorm_params_20", "share": 1.0}],
                "join": "name_id",
                "stages": {"decode": _agg(100.0),
                           "prefill": _agg(800.0)},
            },
        },
        "coverage": {
            "vendor_layers": 2, "mapped_ops": 1, "absorbed_ops": 0,
            "replicated_ops": 0, "non_gml_ops": 0, "gaps": [],
            "task_residual_cycles": {}, "aggregate_residual": {},
        },
    }


def _view_entry(op_id=5, op_type="SPLIT") -> dict:
    """视图类条目：无档位无引用，代价依据是 view 规则。"""
    return {"op_id": op_id, "op_type": op_type, "gml_node_id": None,
            "gml_label": "", "vendor_layers": [], "join": "view",
            "stages": {},
            "price": {"source": "view", "net_bytes": 0,
                      "evidence": "厂商图按头输出张量，没有独立的拆分层"}}


def _formula_entry(op_id=6, op_type="RMSNORM") -> dict:
    """公式条目：按档位登记净字节、计算周期与参考厂商层。"""
    return {"op_id": op_id, "op_type": op_type, "gml_node_id": None,
            "gml_label": "", "vendor_layers": [], "join": "formula",
            "stages": {},
            "price": {"source": "formula",
                      "basis": "以同形状厂商 RMSNorm 层为参考",
                      "stages": {
                          "decode": {"net_bytes": 20480,
                                     "compute_cycles": 60.0,
                                     "reference": ["decode/RMSNorm_params_20"]},
                          "prefill": {"net_bytes": 20480,
                                      "compute_cycles": 480.0,
                                      "reference": ["prefill/RMSNorm_params_20"]}}}}


class TestSidecarSchema:
    """contracts/vendor_phase.py 的 schema 校验与导入期自检。"""

    def test_minimal_valid_sidecar_passes(self):
        vp.validate_sidecar_schema(_minimal_sidecar())

    def test_run_identity_official_keys_follow_profile_tables(self):
        # round20 问题2：身份树的「正式必需键」钉在画像/conf 登记的周期表
        # 与区域系数表上——键集漂移（表加键而契约未跟）在测试期暴露，不是
        # 对照期才以误拒/漏检出现。
        profile = json.loads(
            (Path(__file__).resolve().parent.parent
             / "contracts/profiles/ceva_64core_4e.json").read_text())
        assert (vp.RUN_IDENTITY_CYCLE_COST_KEYS
                <= frozenset(profile["cycle_costs"]))
        assert (vp.RUN_IDENTITY_ZONE_KEYS
                == frozenset(profile["zone_cycle_factors"]))
        assert vp.WORKLOAD_INPUT_KEYS == (
            "request_trace", "model_ir", "placement_sidecar")

    def test_schema_version_mismatch_rejected(self):
        sidecar = _minimal_sidecar()
        sidecar["schema_version"] = "vendor-phase-v0"
        with pytest.raises(ValueError, match="schema_version"):
            vp.validate_sidecar_schema(sidecar)

    def test_unknown_join_rejected(self):
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["join"] = "guess"
        with pytest.raises(ValueError, match="join"):
            vp.validate_sidecar_schema(sidecar)

    def test_unknown_stage_rejected(self):
        sidecar = _minimal_sidecar()
        sidecar["vendor_phases"]["decode/RMSNorm_params_20"]["stage"] = "train"
        with pytest.raises(ValueError, match="stage"):
            vp.validate_sidecar_schema(sidecar)

    def test_negative_engine_cycles_rejected(self):
        sidecar = _minimal_sidecar()
        sidecar["vendor_phases"]["decode/RMSNorm_params_20"][
            "engine_cycles"] = -1.0
        with pytest.raises(ValueError, match="engine_cycles"):
            vp.validate_sidecar_schema(sidecar)

    def test_overlapping_dma_accepted(self):
        # 厂商四类 dma 分项互相重叠（实测 68/422 层四类和 > 总量），是重叠
        # 上界而非划分；契约只要求有限非负，不做 dma ≤ engine 约束。
        sidecar = _minimal_sidecar()
        entry = sidecar["vendor_phases"]["decode/RMSNorm_params_20"]
        entry["dma_cycles"] = entry["engine_cycles"] + 1.0
        sidecar["operators"]["3"]["stages"]["decode"]["dma_cycles"] = \
            entry["dma_cycles"]
        vp.validate_sidecar_schema(sidecar)

    def test_dangling_reference_rejected(self):
        # 引用闭合（评审 round03 问题 1）：vendor_layers 引用不到
        # vendor_phases 键即悬空，直接拒绝。
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["vendor_layers"] = [
            {"phase": "不存在的层", "share": 1.0}]
        with pytest.raises(ValueError, match="悬空引用"):
            vp.validate_sidecar_schema(sidecar)

    def test_bare_string_reference_rejected(self):
        # v2 引用必须是含 phase/share 的结构，裸字符串直接拒绝。
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["vendor_layers"] = [
            "decode/RMSNorm_params_20"]
        with pytest.raises(ValueError, match="phase 与 share"):
            vp.validate_sidecar_schema(sidecar)

    def test_share_out_of_bounds_rejected(self):
        # 份额必须在 (0, 1]：0 会让层代价凭空消失，>1 会凭空翻倍。
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["vendor_layers"] = [
            {"phase": "decode/RMSNorm_params_20", "share": 0.0}]
        with pytest.raises(ValueError, match=r"share.*\(0, 1\]"):
            vp.validate_sidecar_schema(sidecar)

    def test_operator_stage_missing_staged_profile_rejected(self):
        # 缺档（round05 问题2）：算子携带的档位没有对应 staged_profiles
        # 条目即拒绝——该档没有形状身份，代价不可消费。
        sidecar = _minimal_sidecar()
        sidecar["provenance"]["staged_profiles"][0]["stage"] = "prefill"
        with pytest.raises(ValueError, match="staged_profiles"):
            vp.validate_sidecar_schema(sidecar)

    def test_operator_missing_registered_tier_rejected(self):
        # round09 问题3：算子只覆盖 staged_profiles 已登记档位的一部分
        # （删除 op3 的 prefill 档与引用）必须拒绝——覆盖完整性按
        # 「算子 × 档位」判定，缺档会把失败推迟到运行时选档，须启动即报错；
        # 单档 sidecar（只登记 decode）继续合法。
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["3"]["stages"].pop("prefill")
        sidecar["operators"]["3"]["vendor_layers"] = [
            ref for ref in sidecar["operators"]["3"]["vendor_layers"]
            if not ref["phase"].startswith("prefill/")]
        with pytest.raises(ValueError, match=r"缺 \['prefill'\]"):
            vp.validate_sidecar_schema(sidecar)
        # 对照：单档登记 + 单档覆盖合法
        sidecar["provenance"]["staged_profiles"] = \
            sidecar["provenance"]["staged_profiles"][:1]
        sidecar["vendor_phases"].pop("prefill/RMSNorm_params_20")
        vp.validate_sidecar_schema(sidecar)

    def test_duplicate_staged_profile_rejected(self):
        # 重复档（round05 问题2）：同一档登记两次即拒绝——证据与形状
        # 身份出现歧义。
        import copy
        sidecar = _minimal_sidecar()
        sidecar["provenance"]["staged_profiles"].append(
            copy.deepcopy(sidecar["provenance"]["staged_profiles"][0]))
        with pytest.raises(ValueError, match="重复登记"):
            vp.validate_sidecar_schema(sidecar)

    def test_staged_profile_missing_m1_binding_rejected(self):
        # 缺 M1 绑定（round05 问题2）：staged_profiles 条目必须携带
        # profile_json 的 path/sha256，三件套证据链才可独立复核。
        sidecar = _minimal_sidecar()
        del sidecar["provenance"]["staged_profiles"][0]["profile_json"]
        with pytest.raises(ValueError, match="profile_json"):
            vp.validate_sidecar_schema(sidecar)

    def test_unknown_aggregation_rejected(self):
        # 未知聚合口径（round05 问题9）：sum/max 之外的 aggregation 直接
        # 拒绝，不允许不可重算的口径进入消费链。
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["stages"]["decode"]["aggregation"] = "avg"
        with pytest.raises(ValueError, match="aggregation"):
            vp.validate_sidecar_schema(sidecar)

    def test_aggregation_max_recomputable(self):
        # max 口径可重算（round05 问题9）：多相层取峰值时聚合值必须等于
        # max(share×层值)，与 sum 口径同一重算表达式的峰值分派。
        sidecar = _minimal_sidecar()
        small = dict(sidecar["vendor_phases"]["decode/RMSNorm_params_20"])
        small["layer_name"] = "RMSNorm_params_21"
        small["engine_cycles"] = 40.0
        small["compute_cycles"] = 20.0
        small["dma_cycles"] = 30.0
        small["memory_bytes"] = 1024
        small["input_bytes"] = 1024
        sidecar["vendor_phases"]["decode/RMSNorm_params_21"] = small
        sidecar["operators"]["3"]["vendor_layers"].append(
            {"phase": "decode/RMSNorm_params_21", "share": 1.0})
        stage = sidecar["operators"]["3"]["stages"]["decode"]
        stage["aggregation"] = "max"
        stage["engine_cycles"] = 100.0
        stage["compute_cycles"] = 60.0
        stage["dma_cycles"] = 40.0
        stage["memory_bytes"] = 8388608
        stage["n_phases"] = 2
        vp.validate_sidecar_schema(sidecar)
        # max 值被篡改成 sum 值时必须拒绝（两口径不能互相冒充）。
        stage["engine_cycles"] = 140.0
        with pytest.raises(ValueError, match="无法由引用份额重算"):
            vp.validate_sidecar_schema(sidecar)

    def test_aggregation_tamper_rejected(self):
        # 聚合可重算（round04 问题 4）：改 engine_cycles/memory_bytes 而
        # 引用与份额不变，重算对不上即拒绝。
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["stages"]["decode"]["engine_cycles"] = 77.0
        with pytest.raises(ValueError, match="无法由引用份额重算"):
            vp.validate_sidecar_schema(sidecar)
        sidecar = _minimal_sidecar()
        sidecar["operators"]["3"]["stages"]["decode"]["memory_bytes"] = 1
        with pytest.raises(ValueError, match="无法由引用份额重算"):
            vp.validate_sidecar_schema(sidecar)

    def test_share_split_aggregation_recomputes(self):
        # 分摊引用（RoPE/DQ 形态）：两份 share=0.25/0.75 的聚合必须与
        # 份额加权一致，memory 按同表达式取整。
        sidecar = _minimal_sidecar()
        phase = sidecar["vendor_phases"]["decode/RMSNorm_params_20"]
        phase["engine_cycles"] = 100.0
        phase["compute_cycles"] = 60.0
        phase["dma_cycles"] = 40.0
        phase["memory_bytes"] = 8388607
        sidecar["operators"]["3"]["vendor_layers"] = [
            {"phase": "decode/RMSNorm_params_20", "share": 0.25},
            {"phase": "decode/RMSNorm_params_20", "share": 0.75}]
        sidecar["operators"]["3"]["stages"]["decode"] = {
            "engine_cycles": 100.0, "compute_cycles": 60.0,
            "dma_cycles": 40.0,
            "memory_bytes": int(round(8388607 * 0.25))
            + int(round(8388607 * 0.75)),
            "n_phases": 2, "aggregation": "sum"}
        vp.validate_sidecar_schema(sidecar)

    def test_missing_stage_shape_rejected(self):
        # 形状身份（round04 问题 1）：staged_profiles 缺 shape 直接拒绝。
        sidecar = _minimal_sidecar()
        del sidecar["provenance"]["staged_profiles"][0]["shape"]
        with pytest.raises(ValueError, match="shape"):
            vp.validate_sidecar_schema(sidecar)

    def test_shape_kv_smaller_than_query_rejected(self):
        sidecar = _minimal_sidecar()
        sidecar["provenance"]["staged_profiles"][0]["shape"] = {
            "query_tokens": 1024, "kv_slots": 512, "dtype": "float16"}
        with pytest.raises(ValueError, match="自相矛盾"):
            vp.validate_sidecar_schema(sidecar)

    def test_merged_prefill_shape_allows_query_larger_than_kv(self):
        """合批预填充查询行数是组大小乘每槽长度，可大于每槽 KV 窗口。"""
        sidecar = _dual_stage_sidecar()
        prefill = next(
            item for item in sidecar["provenance"]["staged_profiles"]
            if item["stage"] == "prefill")
        prefill["shape"] = {
            "query_tokens": 512, "kv_slots": 256, "dtype": "float16"}
        vp.validate_sidecar_schema(sidecar)

    def test_staged_hardware_context_mismatch_rejected(self):
        # 异 Engine 规格拒绝（round04 问题 4）：逐档硬件上下文与全局不一致
        # 时不能共用一份代价表。
        sidecar = _dual_stage_sidecar()
        sidecar["provenance"]["staged_profiles"][1][
            "hardware_context"] = {"engine_spec": "32k"}
        with pytest.raises(ValueError, match="hardware_context 与全局不一致"):
            vp.validate_sidecar_schema(sidecar)

    def test_staged_main_log_missing_rejected(self):
        # 三件套证据链（round04 问题 4）：逐档缺 main.log 摘要即拒绝。
        sidecar = _dual_stage_sidecar()
        del sidecar["provenance"]["staged_profiles"][1]["main_log"]
        with pytest.raises(ValueError, match="main_log"):
            vp.validate_sidecar_schema(sidecar)

    def test_opcompiler_per_op_binding_required(self):
        # 逐算子身份（round04 问题 5）：摘要列表/空绑定不再是合法形态。
        sidecar = _minimal_sidecar()
        sidecar["provenance"]["opcompiler"] = {
            "pimir_sha256": ["a" * 64]}
        with pytest.raises(ValueError, match="pimir_sha256_by_op"):
            vp.validate_sidecar_schema(sidecar)

    def test_phase_without_reference_rejected(self):
        # 反向闭合：gaps 为空时每个 phase 必须被至少一个算子引用。
        sidecar = _minimal_sidecar()
        orphan = dict(sidecar["vendor_phases"]["decode/RMSNorm_params_20"])
        orphan["layer_name"] = "孤儿层"
        sidecar["vendor_phases"]["decode/孤儿层"] = orphan
        with pytest.raises(ValueError, match="未被任何算子引用"):
            vp.validate_sidecar_schema(sidecar)

    def test_stage_without_layer_reference_rejected(self):
        # 多档 sidecar 的每档聚合必须有本档 phase 引用可追溯。
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["3"]["vendor_layers"] = [
            {"phase": "decode/RMSNorm_params_20", "share": 1.0}]
        with pytest.raises(ValueError, match="prefill.*档聚合没有任何"):
            vp.validate_sidecar_schema(sidecar)

    def test_bare_key_in_multi_stage_rejected(self):
        sidecar = _dual_stage_sidecar()
        entry = sidecar["vendor_phases"].pop("prefill/RMSNorm_params_20")
        sidecar["vendor_phases"]["RMSNorm_params_20"] = entry
        with pytest.raises(ValueError, match="规范键"):
            vp.validate_sidecar_schema(sidecar)

    def test_staged_frequency_mismatch_rejected(self):
        # 异频拒绝（评审 round03 问题 1）：两档频率不同即拒绝，防止把
        # 首档 0.8 ns 套到另一档错算时延。
        sidecar = _dual_stage_sidecar()
        sidecar["provenance"]["staged_profiles"][1]["configuration"][
            "frequency_mhz"] = 750.0
        with pytest.raises(ValueError, match="不一致"):
            vp.validate_sidecar_schema(sidecar)

    def test_phase_key_helpers_roundtrip(self):
        assert vp.phase_key("decode", "L0") == "decode/L0"
        assert vp.split_phase_key("decode/L0") == ("decode", "L0")
        assert vp.split_phase_key("L0") == ("", "L0")

    def test_engine_spec_32k_reserved(self):
        # 32K 量产参数位仅预留枚举（U6），当前过渡配置为 8k。
        assert vp.ENGINE_SPECS == ("8k", "32k")

    def test_stage_constants_cover_bundle_stages(self):
        assert vp.STAGES == ("prefill", "decode", "lm_head")

    def test_entry_roundtrip_preserves_fields(self):
        entry = vp.VendorPhaseEntry(
            layer_name="RMSNorm_params_20", task_index=0, node_id=20,
            op_type="RMSNorm_vpu", stage="decode", engine_cycles=100.0,
            compute_cycles=60.0, dma_cycles=40.0, memory_bytes=8388608,
            input_bytes=8388608, output_bytes=None, weights_bytes=None,
            missing_fields=("output_bytes",),
        )
        restored = vp.entry_from_dict(json.loads(json.dumps(vp.asdict(entry))))
        assert restored == entry

    def test_schema_version_is_v3(self):
        assert vp.SCHEMA_VERSION == "vendor-phase-v3"

    def test_view_entry_accepted(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["5"] = _view_entry()
        vp.validate_sidecar_schema(sidecar)

    def test_formula_entry_accepted(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["6"] = _formula_entry()
        vp.validate_sidecar_schema(sidecar)

    def test_view_entry_with_tiers_rejected(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["5"] = _view_entry()
        sidecar["operators"]["5"]["stages"] = {
            "decode": dict(sidecar["operators"]["3"]["stages"]["decode"])}
        with pytest.raises(ValueError, match="档位"):
            vp.validate_sidecar_schema(sidecar)

    def test_view_entry_without_evidence_rejected(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["5"] = _view_entry()
        sidecar["operators"]["5"]["price"]["evidence"] = " "
        with pytest.raises(ValueError, match="evidence"):
            vp.validate_sidecar_schema(sidecar)

    def test_formula_entry_missing_tier_rejected(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["6"] = _formula_entry()
        sidecar["operators"]["6"]["price"]["stages"].pop("prefill")
        with pytest.raises(ValueError, match=r"prefill"):
            vp.validate_sidecar_schema(sidecar)

    def test_formula_reference_dangling_rejected(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["6"] = _formula_entry()
        sidecar["operators"]["6"]["price"]["stages"]["decode"][
            "reference"] = ["decode/missing_layer"]
        with pytest.raises(ValueError, match="reference"):
            vp.validate_sidecar_schema(sidecar)

    def test_formula_without_basis_rejected(self):
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["6"] = _formula_entry()
        sidecar["operators"]["6"]["price"]["basis"] = ""
        with pytest.raises(ValueError, match="basis"):
            vp.validate_sidecar_schema(sidecar)

    def test_price_on_vendor_entry_rejected(self):
        # 厂商周期条目的代价来自 vendor_layers，不得再带 price。
        sidecar = _dual_stage_sidecar()
        sidecar["operators"]["3"]["price"] = {"source": "view"}
        with pytest.raises(ValueError, match="price"):
            vp.validate_sidecar_schema(sidecar)


PROFILE_FIXTURE = _DATA_DIR / "profile_sample.json"
MAIN_LOG_FIXTURE = _DATA_DIR / "main_log_sample.log"
# 真实落盘文件名：pid=146132、线程 ID=137819537872192 是证据链校验的输入。
PROFILE_FILENAME = "profile_relay2gml_graph_29-10-070032_146132_137819537872192.json"


def _stage_fixtures(tmp_path, *, log_text=None, profile_mutator=None):
    """按真实文件名规则把裁剪样例摆进临时目录，返回 (bundle, profile, main_log)。"""
    bundle = tmp_path / "bundle"
    bundle.mkdir(exist_ok=True)
    directory = ("prompt/model_layers_0_prompt_v2"
                 "/parser_output/tvmgen_default_nprm_main_0"
                 "/runtime_files")
    manifest = {"schema_version": 1, "complete": True,
                "generation_digest": "deadbeefdeadbeef",
                "graphs": [{"stage": "prefill", "layer_id": 0,
                            "directory": directory}]}
    (bundle / "bundle.json").write_text(json.dumps(manifest))
    # 子图 gml：DQ 节点携带形状身份（query_tokens=1024、kv_slots=1024）。
    gml_path = bundle / directory / "relay2gml_graph.gml"
    gml_path.parent.mkdir(parents=True, exist_ok=True)
    gml_path.write_text(
        "graph [\n"
        "  node [\n"
        '    label "dynamic_quantization_params_19"\n'
        '    input_buffer_dtype "float16"\n'
        '    output_buffer_dtype "int8"\n'
        '    original_shape "[1, 1, 1024, 4096]"\n'
        "  ]\n"
        "  node [\n"
        '    label "dynamic_quantization_params_20"\n'
        '    input_buffer_dtype "float16"\n'
        '    output_buffer_dtype "int8"\n'
        '    original_shape "[1, 1, 1024, 1024]"\n'
        "  ]\n"
        "  node [\n"
        '    label "dynamic_quantization_params_21"\n'
        '    input_buffer_dtype "float16"\n'
        '    output_buffer_dtype "int8"\n'
        '    original_shape "[1, 1, 1024, 1024]"\n'
        "  ]\n"
        "]\n")
    prof_dir = tmp_path / "raw_profilers"
    prof_dir.mkdir(exist_ok=True)
    profile = json.loads(PROFILE_FIXTURE.read_text())
    if profile_mutator is not None:
        profile_mutator(profile)
    profile_path = prof_dir / PROFILE_FILENAME
    profile_path.write_text(json.dumps(profile))
    log_path = tmp_path / "logs" / "main.log"
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text(
        log_text if log_text is not None else MAIN_LOG_FIXTURE.read_text())
    return bundle, profile_path, log_path


def _rmsnorm_raw():
    """fixture 里 RMSNorm_params_20 的原始 36 字段，供逐字段对拍。"""
    profile = json.loads(PROFILE_FIXTURE.read_text())
    return profile["L2_Sequence_0"]["L2_Task_0"]["Layers_view_of_L2_Task"][
        "RMSNorm_params_20"]


class TestCollector:
    """genesim_bridge/vendor_phase_costs.py：证据链校验与逐层字段提取。"""

    def test_filename_rule_parses_pid_tid(self):
        from genesim_bridge import vendor_phase_costs as vpc
        assert vpc.parse_profile_filename(PROFILE_FILENAME) == (
            "relay2gml_graph", 146132, 137819537872192)
        with pytest.raises(ValueError, match="文件名"):
            vpc.parse_profile_filename("profile_x_29-10-070032.json")

    def test_main_log_evidence_chain(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        checks = {c["check"] for c in result["provenance"]["evidence_chain"]}
        assert {"profile_filename_rule", "main_log_thread_id",
                "main_log_pythonhashseed", "main_log_command_line",
                "main_log_run_date", "bundle_graph_match"} <= checks
        config = result["provenance"]["configuration"]
        assert config["frequency_mhz"] == 1250.0
        assert config["cycle_period_ns"] == pytest.approx(0.8)
        hw = result["provenance"]["hardware_context"]
        assert hw["engine_spec"] == "8k"
        assert hw["engines_per_dpu"] == 4
        assert result["provenance"]["gml_bundle"]["generation_digest"] == \
            "deadbeefdeadbeef"

    def test_broken_evidence_chain_raises(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        log_text = MAIN_LOG_FIXTURE.read_text().replace(
            "137819537872192", "999999999999999")
        bundle, profile, main_log = _stage_fixtures(
            tmp_path, log_text=log_text)
        with pytest.raises(RuntimeError, match="线程 ID"):
            vpc.collect_phase_costs(bundle, profile, main_log)

    def test_bundle_graph_mismatch_raises(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        manifest = json.loads((bundle / "bundle.json").read_text())
        manifest["graphs"][0]["directory"] = "decode/model_layers_1_decode_v2"
        (bundle / "bundle.json").write_text(json.dumps(manifest))
        with pytest.raises(RuntimeError, match="bundle"):
            vpc.collect_phase_costs(bundle, profile, main_log)

    def test_layer_fields_extracted(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        raw = _rmsnorm_raw()
        entry = result["vendor_phases"]["RMSNorm_params_20"]
        assert entry["engine_cycles"] == \
            raw["layer_total_processing_and_dma_cycles"]
        assert entry["input_bytes"] == raw["layer_input_byte_count"] == 8388608
        assert entry["compute_cycles"] == raw["layer_total_processing_cycles"]
        expected_dma = sum(raw[f"layer_total_{kind}_dma_L1_L2_cycles" if
                               kind != "weights" else
                               "layer_total_weights_dma_L1_L2_external_cycles"]
                           for kind in ("input", "output", "data", "weights"))
        assert entry["dma_cycles"] == expected_dma
        assert entry["memory_bytes"] == (raw["layer_input_byte_count"]
                                         + raw["layer_output_byte_count"])
        assert entry["missing_fields"] == ()
        assert entry["stage"] == "prefill"
        assert entry["node_id"] == 20
        assert entry["op_type"] == "RMSNorm_vpu"
        # DQ 四相层与 RoPE 厂商子算子段都在采集结果里
        assert "dynamic_quantization_params_19_gp_dq_phase1_params_203" \
            in result["vendor_phases"]
        assert "self_attn_Reshape_1_qidx17_params_23_mul_cos_params_191" \
            in result["vendor_phases"]
        assert len(result["vendor_phases"]) == 9

    def test_stage_shape_dtype_uses_quantized_output(self, tmp_path):
        # W4A8：DQ 输入是 float16，量化后的 output_buffer_dtype 才是
        # 代价表的激活位宽；取输入会把 int8 误标成 float16。
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        assert result["provenance"]["shape"]["dtype"] == "int8"

    def test_missing_io_bytes_raises_at_collection(self, tmp_path):
        # memory_bytes 派生自 input+output：任一缺失都无法给出非负整数的
        # 访存量下界，采集侧直接抛错（与周期字段缺失同款），不落 None。
        from genesim_bridge import vendor_phase_costs as vpc

        def drop_input_bytes(profile):
            layer = profile["L2_Sequence_0"]["L2_Task_0"][
                "Layers_view_of_L2_Task"]["RMSNorm_params_20"]
            del layer["layer_input_byte_count"]

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=drop_input_bytes)
        with pytest.raises(RuntimeError, match="layer_input_byte_count"):
            vpc.collect_phase_costs(bundle, profile, main_log)

    def test_missing_weights_bytes_tolerated(self, tmp_path):
        # weights_bytes 不派生任何下游字段：缺失记 None + missing_fields，
        # memory_bytes 仍为整数，schema 自检通过。
        from genesim_bridge import vendor_phase_costs as vpc
        from contracts.vendor_phase import validate_sidecar_schema

        def drop_weights_bytes(profile):
            layer = profile["L2_Sequence_0"]["L2_Task_0"][
                "Layers_view_of_L2_Task"]["RMSNorm_params_20"]
            del layer["layer_weights_byte_count"]

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=drop_weights_bytes)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        entry = result["vendor_phases"]["RMSNorm_params_20"]
        assert entry["weights_bytes"] is None
        assert "layer_weights_byte_count" in entry["missing_fields"]
        assert isinstance(entry["memory_bytes"], int)
        # 换进最小合法 sidecar（引用闭合成立；staged 档随层换成 prefill，
        # 缺档的代价没有形状身份不可消费）再过 schema 自检
        sidecar = _minimal_sidecar()
        sidecar["provenance"]["staged_profiles"][0]["stage"] = "prefill"
        sidecar["provenance"]["staged_profiles"][0]["shape"] = {
            "query_tokens": 1024, "kv_slots": 1024, "dtype": "float16"}
        del sidecar["vendor_phases"]["decode/RMSNorm_params_20"]
        sidecar["vendor_phases"]["prefill/RMSNorm_params_20"] = dict(
            entry, stage="prefill")
        op = sidecar["operators"]["3"]
        op["vendor_layers"] = [
            {"phase": "prefill/RMSNorm_params_20", "share": 1.0}]
        op["stages"] = {"prefill": {
            "engine_cycles": entry["engine_cycles"],
            "compute_cycles": entry["compute_cycles"],
            "dma_cycles": entry["dma_cycles"],
            "memory_bytes": entry["memory_bytes"],
            "n_phases": 1, "aggregation": "sum"}}
        validate_sidecar_schema(sidecar)

    def test_missing_dma_component_raises_at_collection(self, tmp_path):
        # round10 问题4：四类 DMA 分项都是必需字段——缺失在采集现场点名
        # 报错，不得按 0 求和（分项合计 1+2+4+8=15，删除任一分项会静默
        # 返回其余之和，下游无法区分「真实为零」与「字段缺失」）。
        from genesim_bridge import vendor_phase_costs as vpc
        for field in vpc._DMA_FIELDS:
            def drop_component(profile, field=field):
                layer = profile["L2_Sequence_0"]["L2_Task_0"][
                    "Layers_view_of_L2_Task"]["RMSNorm_params_20"]
                del layer[field]

            bundle, profile, main_log = _stage_fixtures(
                tmp_path, profile_mutator=drop_component)
            with pytest.raises(RuntimeError, match=field):
                vpc.collect_phase_costs(bundle, profile, main_log)

    def test_dma_components_summed_when_all_present(self, tmp_path):
        # 合法对照（round10 问题4）：四类分项齐全时 dma_cycles=分项之和，
        # missing_fields 不含 DMA 字段——修复不得误拒厂商完整层。
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        entry = result["vendor_phases"]["RMSNorm_params_20"]
        raw = _rmsnorm_raw()
        expected = sum(raw[f] for f in vpc._DMA_FIELDS)
        assert entry["dma_cycles"] == expected
        assert not any(f in entry["missing_fields"]
                       for f in vpc._DMA_FIELDS)

    def test_aggregate_residual_reported(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        residual = result["aggregate_residual"]
        assert residual["relative_deviation"] == 0.0

        def bump_total(profile):
            profile["model_total_processing_and_dma_cycles"] += 1000

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=bump_total)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        residual = result["aggregate_residual"]
        # 设计公式：(Σ task − model_total) / model_total，加码后 Σtask 偏小。
        assert residual["relative_deviation"] == pytest.approx(
            -1000.0 / (residual["model_total_cycles"]))
        assert residual["note"]

    def test_duplicate_layer_across_tasks_raises(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc

        def duplicate(profile):
            seq = profile["L2_Sequence_0"]
            seq["L2_Task_9"] = json.loads(json.dumps(seq["L2_Task_0"]))
            seq["L2_Task_9"]["L2_task_index"] = 9

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=duplicate)
        with pytest.raises(RuntimeError, match="同名 phase 层"):
            vpc.collect_phase_costs(bundle, profile, main_log)

    def test_engine_spec_from_engine_count(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc

        def mass_production(profile):
            profile["configuration"]["engine_count"] = 1

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=mass_production)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        assert result["provenance"]["hardware_context"]["engine_spec"] == "32k"

        def unknown(profile):
            profile["configuration"]["engine_count"] = 6

        bundle, profile, main_log = _stage_fixtures(
            tmp_path, profile_mutator=unknown)
        with pytest.raises(RuntimeError, match="engine_count"):
            vpc.collect_phase_costs(bundle, profile, main_log)

    def test_aggregate_stage_costs_modes(self):
        from genesim_bridge import vendor_phase_costs as vpc
        entries = [
            vp.VendorPhaseEntry(
                layer_name=f"p{i}", task_index=1, node_id=200 + i,
                op_type="GlobalMaxPool", stage="prefill",
                engine_cycles=10.0 + i, compute_cycles=4.0, dma_cycles=6.0 + i,
                memory_bytes=100 + i, input_bytes=100 + i, output_bytes=0,
                weights_bytes=0, missing_fields=())
            for i in range(4)
        ]
        summed = vpc.aggregate_stage_costs(entries, "sum")
        assert summed["engine_cycles"] == sum(10.0 + i for i in range(4))
        assert summed["n_phases"] == 4
        assert summed["aggregation"] == "sum"
        overlapped = vpc.aggregate_stage_costs(entries, "max")
        assert overlapped["engine_cycles"] == 13.0
        assert overlapped["aggregation"] == "max"
        with pytest.raises(ValueError, match="聚合方式"):
            vpc.aggregate_stage_costs(entries, "critical_path")

    def test_layer_parameters_returned_for_mapping(self, tmp_path):
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        params = result["layer_parameters"]["RMSNorm_params_20"]
        assert params["node_id"] == 20
        assert params["op_type"] == "RMSNorm_vpu"
        assert params["input_buffer"] == "input_buffer_20.bin"

    def test_layer_input_dims_extracted_for_mapping(self, tmp_path):
        # round06 问题2：M1 逐层输入形状证据（layer_dimensions）随采集
        # 返回，映射器用它做 GML↔IR 形状域比对；round10 问题1 起缓冲名
        # 与量化元数据旗标随形状一并返回（主缓冲一一匹配的角色证据）。
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        dims = result["layer_input_dims"]
        assert dims and all(dims.values())
        assert dims["RMSNorm_params_20"][0].dims == [1, 1, 1024, 4096]
        assert dims["RMSNorm_params_20"][0].name        # 真实样例带缓冲名
        assert not dims["RMSNorm_params_20"][0].is_metadata
        # v_proj 的第二输入缓冲是 dequant 量化元数据（sf/zp 类豁免面）
        second = dims["self_attn_v_proj_MatMul_qidx34_params_28"][1]
        assert second.dims == [1, 1, 1024, 32]
        assert second.is_metadata

    def test_layer_output_dims_extracted_for_mapping(self, tmp_path):
        # round07 问题1：M1 逐层输出缓冲形状证据与输入同规则提取——
        # 直接映射的输出侧比对按它进行，真实样例逐层都有证据。
        from genesim_bridge import vendor_phase_costs as vpc
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        result = vpc.collect_phase_costs(bundle, profile, main_log)
        dims = result["layer_output_dims"]
        assert dims and all(dims.values())
        assert dims["RMSNorm_params_20"][0].dims == [1, 1, 1024, 4096]


class TestExportCli:
    """scripts/export_phase_costs.py：采集+映射组装 sidecar 落盘。"""

    @staticmethod
    def _mini_profile(tmp_path):
        """与 mini gml 同源的完整 profile JSON（层名/节点号一一对应）。"""
        from tests.test_phase_mapping import (
            _LAYERS, _layer_input_dims, _layer_output_dims, _layer_parameters)
        params = _layer_parameters()
        dims_by_name = _layer_input_dims()
        out_dims_by_name = _layer_output_dims()
        tasks = {}
        total = 0.0
        for idx, (name, _nid, _op, cycles) in enumerate(_LAYERS):
            raw = params[name]
            task_name = f"L2_Task_{idx}"
            tasks[task_name] = {
                "l2_seq": 0, "L2_task_index": idx,
                "L2_task_total_processing_and_dma_cycles": cycles,
                "Layers_view_of_L2_Task": {
                    name: {
                        "layer_total_processing_and_dma_cycles": cycles,
                        "layer_total_processing_cycles": cycles / 2,
                        "layer_total_input_dma_L1_L2_cycles": cycles / 8,
                        "layer_total_output_dma_L1_L2_cycles": cycles / 8,
                        "layer_total_data_dma_L1_L2_cycles": cycles / 8,
                        "layer_total_weights_dma_L1_L2_external_cycles":
                            cycles / 8,
                        "layer_input_byte_count": 1024,
                        "layer_output_byte_count": 0,
                        "layer_weights_byte_count": 0,
                        # 逐输入缓冲形状证据（字符串维，与真实 M1 同构）：
                        # 直接映射的形状域比对按它进行（round06 问题2）；
                        # 输出缓冲证据同构提供（round07 问题1）；缓冲名与
                        # 量化元数据旗标随形状落盘（round10 问题1 的角色
                        # 证据，主缓冲一一匹配按它建立豁免与去重）。
                        "original_input_buffers_data": [
                            {"layer_dimensions": {
                                "maps": str(d.dims[0]),
                                "depth": str(d.dims[1]),
                                "height": str(d.dims[2]),
                                "width": str(d.dims[3])},
                             **({"orig_buff_name": d.name}
                                if d.name else {}),
                             **({"is_dequant": True}
                                if d.is_metadata else {})}
                            for d in dims_by_name.get(name, ())],
                        "original_output_buffer_data": [
                            {"layer_dimensions": {
                                "maps": str(d.dims[0]),
                                "depth": str(d.dims[1]),
                                "height": str(d.dims[2]),
                                "width": str(d.dims[3])},
                             **({"orig_buff_name": d.name}
                                if d.name else {})}
                            for d in out_dims_by_name.get(name, ())],
                        "original_parameters": {
                            "node_id": raw["node_id"],
                            "name": name,
                            "op_type": raw["op_type"],
                            "input_buffer": raw["input_buffer"],
                        },
                    }},
            }
            total += cycles
        model_path = str(
            tmp_path / "bundle" / "prompt" / "model_layers_0_prompt_v2"
            / "parser_output" / "tvmgen_default_nprm_main_0"
            / "runtime_files" / "relay2gml_graph.gml")
        return {
            "number_of_task": len(tasks),
            "model_total_processing_and_dma_cycles": total,
            "configuration": {
                "frequency": 1250, "engine_count": 4,
                "L1": {"size in MB": 1.0},
                "L2": {"size in MB": 8.0, "bytes per cycle from DDR": 162},
                "model path": model_path,
            },
            "L2_Sequence_0": tasks,
        }

    @staticmethod
    def _cli_world(tmp_path):
        """摆好 mini 三件套：bundle（含 gml 文本）、profile、main.log。"""
        from tests.test_phase_mapping import (
            _MINI_GML, _ir, _layer_parameters, _placement)
        bundle, profile, main_log = _stage_fixtures(tmp_path)
        graph_dir = (bundle / "prompt" / "model_layers_0_prompt_v2"
                     / "parser_output" / "tvmgen_default_nprm_main_0"
                     / "runtime_files")
        graph_dir.mkdir(parents=True, exist_ok=True)
        # mini gml 本身没有 DQ 节点，补一个携带形状身份的（采集器锚点）。
        (graph_dir / "relay2gml_graph.gml").write_text(_MINI_GML + (
            "  node [\n"
            '    label "dynamic_quantization_params_99"\n'
            '    input_buffer_dtype "float16"\n'
        '    output_buffer_dtype "int8"\n'
            '    original_shape "[1, 1, 1024, 2048]"\n'
            "  ]\n"))
        mini = TestExportCli._mini_profile(tmp_path)
        profile.write_text(json.dumps(mini))
        # 命令行的 -i 路径必须与 configuration.model path 一致
        log_text = MAIN_LOG_FIXTURE.read_text().replace(
            "/tmp/ceva_gc/op/model_layers_0_prompt_v2/parser_output/"
            "tvmgen_default_nprm_main_0/runtime_files/relay2gml_graph.gml",
            mini["configuration"]["model path"])
        main_log.write_text(log_text)
        ir_path = tmp_path / "ir.json"
        ir_path.write_text(json.dumps(_ir()))
        pl_path = tmp_path / "placement.json"
        pl_path.write_text(json.dumps(_placement()))
        return {"bundle": bundle, "profile": profile, "main_log": main_log,
                "ir_path": ir_path, "placement_path": pl_path}

    def _argv(self, world, out):
        return ["--bundle", str(world["bundle"]),
                "--profile-json", str(world["profile"]),
                "--main-log", str(world["main_log"]),
                "--ir", str(world["ir_path"]),
                "--placement", str(world["placement_path"]),
                "--expected-frequency-mhz", "1250",
                "--allow-formula",
                "--out", str(out)]

    def test_cli_writes_valid_sidecar(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 0
        sidecar = json.loads(out.read_text())
        vp.validate_sidecar_schema(sidecar)
        assert sidecar["schema_version"] == vp.SCHEMA_VERSION
        assert sidecar["coverage"]["vendor_layers"] == 35
        assert sidecar["coverage"]["mapped_ops"] == 16
        assert sidecar["coverage"]["aggregate_residual"][
            "relative_deviation"] == 0.0

    def test_cli_formula_requires_allow_flag(self, tmp_path):
        # 实测块外的末尾 RMSNORM：不带开关时没有公式条目、进 gaps 并非零
        # 退出；带开关时写公式条目，视图类算子同时带 view 条目。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "vendor_phase.json"
        argv = self._argv(world, out)
        assert "--allow-formula" in argv
        assert cli.main([a for a in argv if a != "--allow-formula"]) == 1
        sidecar = json.loads(out.read_text())
        assert 38 in {gap["op_id"] for gap in sidecar["coverage"]["gaps"]}
        assert "38" not in sidecar["operators"]
        assert cli.main(argv) == 0
        sidecar = json.loads(out.read_text())
        vp.validate_sidecar_schema(sidecar)
        assert sidecar["coverage"]["formula_ops"] == 1
        assert sidecar["coverage"]["view_ops"] == 2
        assert sidecar["operators"]["38"]["join"] == "formula"
        assert sidecar["operators"]["0"]["join"] == "view"

    def test_cli_head_subslice_corruption_is_gap(self, tmp_path):
        # round09 问题1 公开入口反例：逐头算子特征维改小一倍（64→32，
        # 体积与末维仍整除）时，公开 build_sidecar 必须把全部逐头算子记进
        # gaps 且不再发放实测档位——任意整除子切片不是对应头的真实切片。
        # round11 问题1 起 gaps 非空的导出退出码为 1（不得宣称验证通过），
        # sidecar 仍写出供诊断。
        from scripts import export_phase_costs as cli
        from tests.test_phase_mapping import _ir
        world = TestExportCli._cli_world(tmp_path)
        ir = _ir()
        for op in ir["operators"]:
            if op["op_type"] in ("GEMV_SCORE", "GEMV_CONTEXT", "MASK",
                                 "SOFTMAX", "ROPE"):
                op["input_shapes"] = [
                    [32 if dim == 64 else dim for dim in shape]
                    for shape in op["input_shapes"]]
                op["output_shapes"] = [
                    [32 if dim == 64 else dim for dim in shape]
                    for shape in op["output_shapes"]]
        world["ir_path"].write_text(json.dumps(ir))
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 1
        sidecar = json.loads(out.read_text())
        gaps_ops = {gap["op_id"] for gap in sidecar["coverage"]["gaps"]}
        assert {8, 9, 10, 11, 12, 13} <= gaps_ops
        for op_id in (8, 10, 11):
            assert str(op_id) not in sidecar["operators"]

    def test_cli_dq_missing_shape_is_gap_and_fails(self, tmp_path):
        # round11 问题1 公开入口反例：仅一个 DQ 缺 gml original_shape、
        # 其余 DQ 保留全局编译窗口时，公开导出必须记 gaps 并以非零退出
        # ——独立导出、冻结重放与 --skip-simulation 主流程都经此 CLI，
        # 不得把非空 gaps 宣称为验证通过。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        graph = (world["bundle"] / "prompt" / "model_layers_0_prompt_v2"
                 / "parser_output" / "tvmgen_default_nprm_main_0"
                 / "runtime_files" / "relay2gml_graph.gml")
        text = graph.read_text()
        block = ('label "dynamic_quantization_params_24"\n'
                 '    original_shape "[1, 1, 1024, 2048]"')
        assert block in text, "CLI 夹具 gml 的 DQ 24 形状锚点缺失"
        graph.write_text(text.replace(
            block, 'label "dynamic_quantization_params_24"'))
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 1
        sidecar = json.loads(out.read_text())
        gaps = sidecar["coverage"]["gaps"]
        assert any(gap["op_id"] is None
                   and "dynamic_quantization_params_24" in gap["reason"]
                   and "original_shape" in gap["reason"] for gap in gaps)
        # 全部算子（含同构复制块）都不携带该 DQ 组相位。
        for entry in sidecar["operators"].values():
            for ref in entry.get("vendor_layers") or ():
                assert "dynamic_quantization_params_24_" not in ref["phase"]

    def test_cli_legal_world_exits_zero(self, tmp_path):
        # 合法对照：gaps=0 的公开导出退出码为 0（验证通过可以宣称）。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 0
        sidecar = json.loads(out.read_text())
        assert sidecar["coverage"]["gaps"] == []

    def test_cli_duplicate_buffer_claim_is_gap(self, tmp_path):
        # round10 问题1 公开入口反例：add_1 的第二个主输入缓冲改 [7,8192]
        # 后 IR 两个输入仍能各自命中第一个合法缓冲——单向 any 匹配可重复
        # 认领；公开 build_sidecar 必须把直映射与全部复制位记进 gaps 且
        # 不再发放实测档位（主缓冲一一匹配）。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        profile = json.loads(world["profile"].read_text())
        for task in profile["L2_Sequence_0"].values():
            layer = task["Layers_view_of_L2_Task"].get(
                "add_1_Add_qidx393_params_10")
            if layer is None:
                continue
            mains = [b for b in layer["original_input_buffers_data"]
                     if "orig_buff_name" in b]
            mains[1]["layer_dimensions"] = {
                "maps": "7", "depth": "8192", "height": "1", "width": "1"}
        world["profile"].write_text(json.dumps(profile))
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 1
        sidecar = json.loads(out.read_text())
        gaps_ops = {gap["op_id"] for gap in sidecar["coverage"]["gaps"]}
        assert 14 in gaps_ops and "14" not in sidecar["operators"]
        reasons = [gap["reason"] for gap in sidecar["coverage"]["gaps"]
                   if gap["op_id"] == 14]
        assert any("无法一一对应" in reason for reason in reasons)

    def test_cli_unnamed_main_buffer_is_gap_and_fails(self, tmp_path):
        # round14 问题1 公开入口反例：删除一层全部输入输出缓冲的
        # orig_buff_name（评审对真实 decode GT 的 RMSNorm 反例同款操作）
        # 后，空串不得冒充合法名字参与主缓冲集合与去重——公开
        # build_sidecar 必须把该节点记进 gaps、导出退出码 1，不再产出
        # 「gaps=0 的缺证据映射」。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        profile = json.loads(world["profile"].read_text())
        for task in profile["L2_Sequence_0"].values():
            layer = task["Layers_view_of_L2_Task"].get("RMSNorm_params_20")
            if layer is None:
                continue
            for field in ("original_input_buffers_data",
                          "original_output_buffer_data"):
                for buffer in layer.get(field) or []:
                    buffer.pop("orig_buff_name", None)
        world["profile"].write_text(json.dumps(profile))
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 1
        sidecar = json.loads(out.read_text())
        gaps_ops = {gap["op_id"] for gap in sidecar["coverage"]["gaps"]}
        assert 3 in gaps_ops and "3" not in sidecar["operators"]
        reasons = [gap["reason"] for gap in sidecar["coverage"]["gaps"]
                   if gap["op_id"] == 3]
        assert any("名字证据" in reason for reason in reasons)

    def test_cli_dual_stage_missing_tier_rejected(self, tmp_path):
        # round09 问题3：decode 档的 RMSNorm 缺输入形状证据（进 gaps）而
        # prefill 档正常映射时，合并器不得产出「算子只覆盖单档」的 sidecar
        # ——导出即报错；覆盖完整性按「算子 × 档位」判定，缺档把失败推迟
        # 到运行时选档是被禁止的。
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        profile = json.loads(decode["profile"].read_text())
        for task in profile["L2_Sequence_0"].values():
            for name, layer in task["Layers_view_of_L2_Task"].items():
                if name.startswith("RMSNorm"):
                    layer["original_input_buffers_data"] = []
        decode["profile"].write_text(json.dumps(profile))
        with pytest.raises(RuntimeError, match="缺.*decode"):
            cli.build_sidecar(
                [prefill_world["bundle"]],
                [decode["profile"], prefill_world["profile"]],
                [decode["main_log"], prefill_world["main_log"]],
                prefill_world["ir_path"], prefill_world["placement_path"])

    def test_cli_output_deterministic(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out1 = tmp_path / "a.json"
        out2 = tmp_path / "b.json"
        assert cli.main(self._argv(world, out1)) == 0
        assert cli.main(self._argv(world, out2)) == 0
        assert out1.read_bytes() == out2.read_bytes()

    @staticmethod
    def _dual_world(tmp_path):
        """单 bundle 双图：mini prompt 图 + 其 decode 副本，返回两档三件套。"""
        from tests.test_phase_mapping import _MINI_GML
        prefill_world = TestExportCli._cli_world(tmp_path)
        old = "prompt/model_layers_0_prompt_v2"
        new = "decode/model_layers_0_decode_v2"
        bundle = prefill_world["bundle"]
        src_dir = (bundle / "prompt" / "model_layers_0_prompt_v2")
        dst_dir = (bundle / "decode" / "model_layers_0_decode_v2")
        dst_dir.parent.mkdir(parents=True, exist_ok=True)
        dst_dir.mkdir()
        for gml in dst_dir.rglob("*"):
            pass
        import shutil
        shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        manifest = json.loads((bundle / "bundle.json").read_text())
        decode_entry = {
            "stage": "decode", "layer_id": 1,
            "directory": manifest["graphs"][0]["directory"].replace(old, new)}
        manifest["graphs"].append(decode_entry)
        (bundle / "bundle.json").write_text(json.dumps(manifest))
        decode_profile = json.loads(prefill_world["profile"].read_text())
        decode_profile["configuration"]["model path"] = (
            decode_profile["configuration"]["model path"].replace(old, new))
        # 文件名须符合 profile_<model>_<日-月-时分秒>_<pid>_<tid>.json 规则，
        # pid/tid 与 main.log 证据链一致，故复用原名放在不同目录。
        decode_profile_path = (
            tmp_path / "decode" / PROFILE_FILENAME)
        decode_profile_path.parent.mkdir(parents=True, exist_ok=True)
        decode_profile_path.write_text(json.dumps(decode_profile))
        decode_log = tmp_path / "decode_main.log"
        decode_log.write_text(
            prefill_world["main_log"].read_text().replace(old, new))
        assert _MINI_GML
        return prefill_world, {
            "profile": decode_profile_path, "main_log": decode_log}

    def test_cli_merges_two_stages(self, tmp_path):
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        out = tmp_path / "merged.json"
        argv = ["--bundle", str(prefill_world["bundle"]),
                "--profile-json", str(decode["profile"]),
                "--main-log", str(decode["main_log"]),
                "--profile-json", str(prefill_world["profile"]),
                "--main-log", str(prefill_world["main_log"]),
                "--ir", str(prefill_world["ir_path"]),
                "--placement", str(prefill_world["placement_path"]),
                "--expected-frequency-mhz", "1250",
                "--allow-formula",
                "--out", str(out)]
        assert cli.main(argv) == 0
        sidecar = json.loads(out.read_text())
        vp.validate_sidecar_schema(sidecar)
        assert sidecar["coverage"]["stages_present"] == [
            "decode", "prefill"]
        # 同名层跨档共存：vendor_phases 以 stage 前缀命名空间隔离
        stages = {name.split("/")[0]
                  for name in sidecar["vendor_phases"]}
        assert stages == {"decode", "prefill"}
        # 双档算子：每个映射算子同时携带 decode 与 prefill 档
        with_both = [e for e in sidecar["operators"].values()
                     if set(e["stages"]) == {"decode", "prefill"}]
        # mapped_ops 是实测块口径，复制块单列（与单档 coverage 语义一致）
        assert len(with_both) == (sidecar["coverage"]["mapped_ops"]
                                  + sidecar["coverage"]["replicated_ops"])
        # provenance 记录各档来源与逐档硬件配置（异频由 schema 拒绝）
        assert [s["stage"] for s in
                sidecar["provenance"]["staged_profiles"]] == [
            "decode", "prefill"]
        assert all("configuration" in s for s in
                   sidecar["provenance"]["staged_profiles"])
        # 算子编译身份绑定（round04 问题 5）：逐算子 pimir 摘要来自放置
        by_op = sidecar["provenance"]["opcompiler"]["pimir_sha256_by_op"]
        assert by_op and len(set(by_op.values())) == len(set(
            entry.get("pimir_sha256")
            for entry in json.loads(
                prefill_world["placement_path"].read_text())
            ["operators"].values() if entry.get("pimir_sha256")))

    def test_cli_merged_references_fully_closed(self, tmp_path):
        # 双档引用闭合（评审 round03 问题 1）：每个算子的 vendor_layers
        # 逐条命中 vendor_phases 规范键，且每档聚合都有本档引用可追溯；
        # gaps 为空时反向闭合（每个 phase 至少被引用一次）也必须成立。
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        out = tmp_path / "merged.json"
        argv = ["--bundle", str(prefill_world["bundle"]),
                "--profile-json", str(decode["profile"]),
                "--main-log", str(decode["main_log"]),
                "--profile-json", str(prefill_world["profile"]),
                "--main-log", str(prefill_world["main_log"]),
                "--ir", str(prefill_world["ir_path"]),
                "--placement", str(prefill_world["placement_path"]),
                "--expected-frequency-mhz", "1250",
                "--allow-formula",
                "--out", str(out)]
        assert cli.main(argv) == 0
        sidecar = json.loads(out.read_text())
        referenced = set()
        for op_id, entry in sidecar["operators"].items():
            if entry["join"] == "absorbed":
                continue
            by_stage = {}
            for ref in entry["vendor_layers"]:
                key = ref["phase"]
                assert key in sidecar["vendor_phases"], (op_id, key)
                referenced.add(key)
                stage = key.split("/")[0]
                assert stage in entry["stages"], (op_id, key)
                by_stage[stage] = by_stage.get(stage, 0) + 1
            for stage in entry["stages"]:
                assert by_stage.get(stage), (op_id, stage)
        assert referenced == set(sidecar["vendor_phases"])
        # 复制块（replica）同样携带规范键引用，不存在裸层名残留
        assert not any("/" not in ref["phase"]
                       for e in sidecar["operators"].values()
                       for ref in e["vendor_layers"])
        # 逐档形状身份随档落盘（round04 问题 1；kv_slots 随 mini DQ 的
        # 32 头几何订正为 2048，round09 问题1）
        shapes = {item["stage"]: item["shape"]
                  for item in sidecar["provenance"]["staged_profiles"]}
        assert shapes["decode"]["query_tokens"] == 1024
        assert shapes["prefill"]["query_tokens"] == 1024
        assert shapes["decode"]["kv_slots"] == 2048
        # 逐算子编译身份（round04 问题 5）：op_id→pimir 摘要非空
        by_op = sidecar["provenance"]["opcompiler"]["pimir_sha256_by_op"]
        assert by_op and all(isinstance(k, str) and isinstance(v, str)
                             for k, v in by_op.items())

    def test_cli_merged_prefill_stage_matches_single_pass(self, tmp_path):
        # 合并保真（评审 round03 问题 1）：合并档的 prefill 聚合必须与
        # prefill 单档导出逐值一致，合并不得改动任何一档的聚合结果。
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        single = tmp_path / "prefill_only.json"
        assert cli.main(self._argv(prefill_world, single)) == 0
        merged = tmp_path / "merged.json"
        argv = ["--bundle", str(prefill_world["bundle"]),
                "--profile-json", str(decode["profile"]),
                "--main-log", str(decode["main_log"]),
                "--profile-json", str(prefill_world["profile"]),
                "--main-log", str(prefill_world["main_log"]),
                "--ir", str(prefill_world["ir_path"]),
                "--placement", str(prefill_world["placement_path"]),
                "--expected-frequency-mhz", "1250",
                "--allow-formula",
                "--out", str(merged)]
        assert cli.main(argv) == 0
        only = json.loads(single.read_text())
        both = json.loads(merged.read_text())
        assert both["coverage"]["mapped_ops"] >= only["coverage"]["mapped_ops"]
        for op_id, entry in only["operators"].items():
            if entry["join"] in ("absorbed", "view", "formula"):
                continue
            assert (both["operators"][op_id]["stages"]["prefill"]
                    == entry["stages"]["prefill"]), op_id
        # 公式条目逐档合并：各档的参考层带档位前缀
        terms = both["operators"]["38"]["price"]["stages"]
        assert set(terms) == {"decode", "prefill"}
        assert terms["decode"]["reference"] == [
            "decode/RMSNorm_params_20"]
        assert terms["prefill"]["reference"] == [
            "prefill/RMSNorm_params_20"]

    def test_cli_rejects_mixed_frequency_stages(self, tmp_path):
        # 异频拒绝（评审 round03 问题 1）：混入 750 MHz 档必须显式报错，
        # 不允许统一套用首档 0.8 ns 错算整档时延。
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        low_clock = json.loads(decode["profile"].read_text())
        low_clock["configuration"]["frequency"] = 750
        decode["profile"].write_text(json.dumps(low_clock))
        out = tmp_path / "merged.json"
        argv = ["--bundle", str(prefill_world["bundle"]),
                "--profile-json", str(decode["profile"]),
                "--main-log", str(decode["main_log"]),
                "--profile-json", str(prefill_world["profile"]),
                "--main-log", str(prefill_world["main_log"]),
                "--ir", str(prefill_world["ir_path"]),
                "--placement", str(prefill_world["placement_path"]),
                "--expected-frequency-mhz", "1250",
                "--allow-formula",
                "--out", str(out)]
        assert cli.main(argv) == 1
        assert not out.exists()

    def test_cli_missing_pimir_identity_rejected(self, tmp_path):
        # 放置 sidecar 无 pimir_sha256 时拒绝导出（评审 round03 问题 3）：
        # 没有算子编译身份就无法防「编号相同、相位内容不同」的换绑。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        placement = json.loads(Path(world["placement_path"]).read_text())
        placement["operators"] = {}
        world["placement_path"].write_text(json.dumps(placement))
        out = tmp_path / "out.json"
        assert cli.main(self._argv(world, out)) == 1
        assert not out.exists()

    def test_cli_aggregate_max_builds_valid_sidecar(self, tmp_path):
        # max 口径端到端（round05 问题9）：--aggregate max 必须能产出通过
        # schema 校验的 sidecar——校验器按 aggregation 分派重算，不再拿
        # sum 表达式必败地比较 max 值。
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "out_max.json"
        assert cli.main(self._argv(world, out) + ["--aggregate", "max"]) == 0
        sidecar = json.loads(out.read_text())
        modes = {agg.get("aggregation")
                 for entry in sidecar["operators"].values()
                 for agg in (entry.get("stages") or {}).values()}
        assert modes == {"max"}
        vp.validate_sidecar_schema(sidecar)

    def test_cli_self_check_detects_drift(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "snapshot.json"
        assert cli.main(self._argv(world, out)) == 0
        tampered = json.loads(out.read_text())
        tampered["vendor_phases"]["prefill/RMSNorm_params_20"][
            "engine_cycles"] += 1.0
        out.write_text(json.dumps(tampered))
        assert cli.main(self._argv(world, out) + ["--self-check"]) == 1

    def test_cli_self_check_passes_on_same_inputs(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        out = tmp_path / "snapshot.json"
        assert cli.main(self._argv(world, out)) == 0
        assert cli.main(self._argv(world, out) + ["--self-check"]) == 0

    @pytest.mark.parametrize("family", ["dq_shape", "head_subslice",
                                        "buffer_claim"])
    def test_cli_self_check_rejects_snapshot_with_gaps(self, tmp_path,
                                                       family):
        # round12 问题1：非空 gaps 的验收门禁必须覆盖 --self-check 出口——
        # 重放分支曾于逐字节一致后提前返回 0，含缺口的无效快照被误报为
        # 「self-check 通过」。三类缺口家族（DQ 缺形/逐头子切片/重复认领
        # 主缓冲）共用同一出口判据：普通导出非零退出后，对刚写出的诊断
        # 快照追加 --self-check 也必须非零退出。
        from scripts import export_phase_costs as cli

        def _mutate(world):
            if family == "dq_shape":
                graph = (world["bundle"] / "prompt"
                         / "model_layers_0_prompt_v2" / "parser_output"
                         / "tvmgen_default_nprm_main_0" / "runtime_files"
                         / "relay2gml_graph.gml")
                text = graph.read_text()
                block = ('label "dynamic_quantization_params_24"\n'
                         '    original_shape "[1, 1, 1024, 2048]"')
                assert block in text
                graph.write_text(text.replace(
                    block, 'label "dynamic_quantization_params_24"'))
            elif family == "head_subslice":
                from tests.test_phase_mapping import _ir
                ir = _ir()
                for op in ir["operators"]:
                    if op["op_type"] in ("GEMV_SCORE", "GEMV_CONTEXT",
                                         "MASK", "SOFTMAX", "ROPE"):
                        op["input_shapes"] = [
                            [32 if dim == 64 else dim for dim in shape]
                            for shape in op["input_shapes"]]
                        op["output_shapes"] = [
                            [32 if dim == 64 else dim for dim in shape]
                            for shape in op["output_shapes"]]
                world["ir_path"].write_text(json.dumps(ir))
            else:
                profile = json.loads(world["profile"].read_text())
                for task in profile["L2_Sequence_0"].values():
                    layer = task["Layers_view_of_L2_Task"].get(
                        "add_1_Add_qidx393_params_10")
                    if layer is None:
                        continue
                    mains = [b for b in layer["original_input_buffers_data"]
                             if "orig_buff_name" in b]
                    mains[1]["layer_dimensions"] = {
                        "maps": "7", "depth": "8192",
                        "height": "1", "width": "1"}
                world["profile"].write_text(json.dumps(profile))

        world = TestExportCli._cli_world(tmp_path)
        _mutate(world)
        out = tmp_path / "vendor_phase.json"
        assert cli.main(self._argv(world, out)) == 1
        sidecar = json.loads(out.read_text())
        assert sidecar["coverage"]["gaps"], f"{family} 家族未产生缺口"
        assert cli.main(self._argv(world, out) + ["--self-check"]) == 1

    def test_cli_missing_ir_exits_nonzero(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        argv = self._argv(world, tmp_path / "out.json")
        argv[argv.index("--ir") + 1] = str(tmp_path / "nope.json")
        assert cli.main(argv) == 1


class TestMultiBundlePairing:
    """补编异窗口档位时逐 pass 配对 bundle（--bundle 可重复给出）。"""

    def test_two_bundles_pair_with_passes(self, tmp_path):
        import shutil
        from scripts import export_phase_costs as cli
        prefill_world, decode = TestExportCli._dual_world(tmp_path)
        # 把 decode 子图挪到第二个 bundle：两个 bundle 各携带一个档的图，
        # 与补编异窗口档位（decode@1024 包 + prefill@256 包）同构。
        bundle_a = prefill_world["bundle"]
        bundle_b = tmp_path / "bundle_b"
        bundle_b.mkdir()
        shutil.copytree(bundle_a / "decode", bundle_b / "decode")
        manifest_b = {"schema_version": 1, "complete": True,
                      "generation_digest": "deadbeefdeadbeef",
                      "graphs": [{"stage": "decode", "layer_id": 1,
                                  "directory": (
                                      "decode/model_layers_0_decode_v2"
                                      "/parser_output"
                                      "/tvmgen_default_nprm_main_0"
                                      "/runtime_files")}]}
        (bundle_b / "bundle.json").write_text(json.dumps(manifest_b))
        sidecar = cli.build_sidecar(
            [bundle_b, bundle_a],
            [decode["profile"], prefill_world["profile"]],
            [decode["main_log"], prefill_world["main_log"]],
            prefill_world["ir_path"], prefill_world["placement_path"])
        assert sidecar["coverage"]["stages_present"] == ["decode", "prefill"]

    def test_count_mismatch_and_missing_bundle_rejected(self, tmp_path):
        from scripts import export_phase_costs as cli
        world = TestExportCli._cli_world(tmp_path)
        bundle = world["bundle"]
        # bundle 数与 profile 数不匹配：显式报错，不猜测配对。
        with pytest.raises(RuntimeError, match="逐对给出"):
            cli.build_sidecar(
                [bundle, bundle], [world["profile"]],
                [world["main_log"]], world["ir_path"],
                world["placement_path"])
        # 不存在的 bundle：显式报错。
        with pytest.raises(RuntimeError, match="输入不存在"):
            cli.build_sidecar(
                [tmp_path / "nope"], [world["profile"]],
                [world["main_log"]], world["ir_path"],
                world["placement_path"])


def test_expected_frequency_mismatch_rejected(tmp_path):
    """M1 编译点 1250 MHz 与期望 750 MHz 不一致时，采集端直接拒绝。"""
    from genesim_bridge import vendor_phase_costs as vpc

    bundle, profile, main_log = _stage_fixtures(tmp_path)
    with pytest.raises(RuntimeError, match="频率"):
        vpc.collect_phase_costs(bundle, profile, main_log,
                                expected_frequency_mhz=750.0)


def test_expected_frequency_match_accepted(tmp_path):
    """M1 编译点 750 MHz 与期望一致时，代价表按 1.3333 ns 生成。"""
    from genesim_bridge import vendor_phase_costs as vpc

    def to_750(profile):
        profile["configuration"]["frequency"] = 750.0

    bundle, profile, main_log = _stage_fixtures(
        tmp_path, profile_mutator=to_750)
    collected = vpc.collect_phase_costs(
        bundle, profile, main_log, expected_frequency_mhz=750.0)
    configuration = collected["provenance"]["configuration"]
    assert configuration["frequency_mhz"] == 750.0
    assert configuration["cycle_period_ns"] == pytest.approx(1.3333333333)

def test_extract_stage_shape_reads_frames_batch_query_tokens() -> None:
    """合批解码的 DQ 形状首维统一是帧数 G，注意力 DQ 也带帧轴。"""
    from genesim_bridge.vendor_phase_costs import extract_stage_shape

    gml = """graph [
  node [
    label "dynamic_quantization_params_1"
    original_shape "[2, 1, 1, 4096]"
    output_buffer_dtype "int8"
  ]
  node [
    label "dynamic_quantization_params_2"
    original_shape "[2, 1, 1, 11008]"
    output_buffer_dtype "int8"
  ]
  node [
    label "dynamic_quantization_params_3"
    original_shape "[2, 1, 1, 1024]"
    output_buffer_dtype "int8"
  ]
  node [
    label "dynamic_quantization_params_4"
    original_shape "[2, 1, 1, 1024]"
    output_buffer_dtype "int8"
  ]
  node [
    label "dynamic_quantization_params_5"
    original_shape "[2, 1, 1, 1024]"
    output_buffer_dtype "int8"
  ]
]
"""
    assert extract_stage_shape(gml) == {
        "query_tokens": 2, "kv_slots": 1024, "dtype": "int8"}
    with pytest.raises(RuntimeError, match="查询长度不一致"):
        extract_stage_shape(gml.replace(
            'original_shape "[2, 1, 1, 1024]"',
            'original_shape "[3, 1, 1, 1024]"', 1))

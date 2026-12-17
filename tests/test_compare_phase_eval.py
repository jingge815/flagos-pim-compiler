"""scripts/compare_phase_eval.py 的单测：三方对照报告的合成与口径标注。

对照口径在本任务内固定（需求 §五.4）：端到端块延时误差与分位数、
逐原始算子聚合误差、top-N 误差清单（不只报均值）。旧链路不持久化
逐算子 trace 估算，逐算子对照用 pimmlir 搬运字节 roofline 下界
（extensions measurements 的 mram_traffic_bytes ÷ DDR bytes-per-cycle）
并在报告里显式标注口径；旧链路逐算子 trace 估算列为数据缺口。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="module")
def _repo_root_untouched():
    """工作区零污染守卫（round22 问题2）。

    评审范围与交付审计按 git status 的未跟踪清单定义：本文件任何用例
    都不得向仓库根写文件（曾经的 _sidecar(Path(".")) 把 vendor_phase.json
    与 profile.json 落进当前目录）。守卫记录整个测试文件运行前后的仓库
    根文件集合，运行后多出的文件即判失败，零写入成为被钉住的约束。
    """
    root = Path(__file__).resolve().parent.parent
    before = {p.name for p in root.iterdir()}
    yield
    after = {p.name for p in root.iterdir()}
    assert after == before, (
        f"测试向仓库根写入了文件：{sorted(after - before)}——夹具须走 "
        "tmp_path，不得污染工作区未跟踪清单")


def _results(tmp_path: Path, name: str, total: float, pim_compute: float,
             pim_memory: float, *, sidecar_path: Path | None = None,
             old_cost_source: str | None = None) -> Path:
    """一个最小 results 目录：summary.json + pu_metrics.json。

    新链路侧按共享结果包契约携带完整合法台账（round15 问题2：对照测试
    夹具本身缺 configured 台账，弱输入曾被误当成合法对照）。台账身份从
    实际 sidecar 文件字节生成（round17 问题1：硬编码身份曾使正例绕过
    真实同源绑定）。
    """
    d = tmp_path / name
    d.mkdir()
    old_fields = {} if old_cost_source is None else {
        "cost_source": old_cost_source}
    (d / "summary.json").write_text(json.dumps({
        "total_time_s": total,
        "throughput_tokens_per_s": 12.5,
        **({"cost_source": "vendor_phase"} if name == "new_chain"
           else old_fields),
    }))
    (d / "pu_metrics.json").write_text(json.dumps({
        "PIM_TENSOR:0": {"compute_time_s": pim_compute,
                         "memory_time_s": pim_memory},
        "PIM_TENSOR:1": {"compute_time_s": pim_compute,
                         "memory_time_s": pim_memory},
    }))
    if name == "new_chain":
        bound = sidecar_path if sidecar_path is not None \
            else _sidecar(tmp_path)
        manifest = _legal_new_manifest(bound)
    else:
        manifest = {}
    (d / "run_manifest.json").write_text(json.dumps(manifest))
    return d


def _legal_new_manifest(sidecar_path: Path,
                        **ledger_changes) -> dict:
    """新链路结果包的合法 run_manifest（configured 台账+同源输入登记）。

    身份（path+sha256）一律取自实际 sidecar 文件字节；ledger_changes
    直接覆盖台账顶层键，供反例用例制造缺口。model_ir 条目携带上游基座
    IR 内容摘要（round18 问题1：结果生产端从精化身份清单登记）。负载
    三键按合法 64 位十六进制摘要登记（round20 问题1：真值形态进契约）。
    """
    import hashlib
    sidecar_sha = hashlib.sha256(
        Path(sidecar_path).read_bytes()).hexdigest()
    ledger = {
        "configured": True,
        "path": str(sidecar_path),
        "sha256": sidecar_sha,
        "execution_graph": {"operators": 11236, "vendor_fields": 10368,
                            "expanded_shards": 4608},
        "coverage": {"gaps": 0, "model_operators": 11236},
        "price_source": {"vendor": 10368, "view": 868,
                         "formula": 0, "absorbed": 0},
        "gaps": [],
    }
    ledger.update(ledger_changes)
    return {
        "inputs": {
            "request_trace": {"path": "/traces/new.json",
                              "sha256": "a" * 64},
            "placement_sidecar": {"path": "/models/new_placement.json",
                                  "sha256": "d" * 64},
            "vendor_phase": {"path": str(sidecar_path),
                             "sha256": sidecar_sha},
            "model_ir": {"path": "/models/base.ir",
                         "sha256": "c" * 64,
                         "upstream_ir_sha256": _UPSTREAM_IR_SHA},
        },
        "vendor_phase_consumption": ledger,
    }


# 两侧结果清单登记的上游基座 IR 内容摘要（与 _oplevel 的源身份同源）。
_UPSTREAM_IR_SHA = "5" * 64


def _sidecar(tmp_path: Path) -> Path:
    # 历史单档格式（无 staged_profiles）：顶层 provenance 绑定同源 M1。
    m1 = _m1(tmp_path)
    import hashlib
    p = tmp_path / "vendor_phase.json"
    p.write_text(json.dumps({
        "schema_version": "vendor-phase-v1",
        "provenance": {
            "configuration": {"frequency_mhz": 1250.0},
            "profile_json": {"path": str(m1),
                             "sha256": hashlib.sha256(
                                 m1.read_bytes()).hexdigest()}},
        "vendor_phases": {
            "l1": {"engine_cycles": 2000.0, "stage": "decode"},
            "l2": {"engine_cycles": 4000.0, "stage": "decode"},
        },
        "operators": {
            "1": {"op_type": "GEMV_SCORE", "gml_node_id": 20,
                  "gml_label": "mha_batch_matmul1_head0_qidx9_params_20",
                  "vendor_layers": ["mha_batch_matmul1_head0_qidx9"
                                    "_params_20"],
                  "join": "name_id",
                  "stages": {"decode": {"engine_cycles": 2000.0,
                                        "compute_cycles": 500.0,
                                        "dma_cycles": 1800.0,
                                        "memory_bytes": 1_600_000,
                                        "n_phases": 1,
                                        "aggregation": "sum"}}},
            "2": {"op_type": "GEMM", "gml_node_id": 23,
                  "gml_label": "self_attn_q_proj_MatMul_qidx2_params_23",
                  "vendor_layers": ["self_attn_q_proj_MatMul_qidx2"
                                    "_params_23"],
                  "join": "name_id",
                  "stages": {"decode": {"engine_cycles": 4000.0,
                                        "compute_cycles": 2000.0,
                                        "dma_cycles": 2500.0,
                                        "memory_bytes": 3_200_000,
                                        "n_phases": 1,
                                        "aggregation": "sum"}}},
        },
        "coverage": {"gaps": []},
    }))
    return p


def _dual_stage_sidecar(tmp_path: Path) -> Path:
    """双档 sidecar：decode 与 prefill 各两层，量级差约 10×。"""
    p = tmp_path / "vendor_phase_dual.json"
    p.write_text(json.dumps({
        "schema_version": "vendor-phase-v1",
        "provenance": {
            "configuration": {"frequency_mhz": 1250.0},
            "staged_profiles": [
                {"stage": "decode",
                 "profile_json": {"path": "/m1-decode",
                                  "sha256": "d" * 64}},
                {"stage": "prefill",
                 "profile_json": {"path": "/m1-prefill",
                                  "sha256": "p" * 64}},
            ],
        },
        "vendor_phases": {
            "decode/l1": {"engine_cycles": 2000.0, "stage": "decode"},
            "decode/l2": {"engine_cycles": 4000.0, "stage": "decode"},
            "prefill/l1": {"engine_cycles": 20_000.0, "stage": "prefill"},
            "prefill/l2": {"engine_cycles": 40_000.0, "stage": "prefill"},
        },
        "operators": {
            "1": {"op_type": "GEMV_SCORE", "gml_node_id": 20,
                  "gml_label": "mha_batch_matmul1_head0_qidx9_params_20",
                  "vendor_layers": ["decode/l1", "prefill/l1"],
                  "join": "name_id",
                  "stages": {
                      "decode": {"engine_cycles": 2000.0,
                                 "compute_cycles": 500.0,
                                 "dma_cycles": 1800.0,
                                 "memory_bytes": 1_600_000,
                                 "n_phases": 1, "aggregation": "sum"},
                      "prefill": {"engine_cycles": 20_000.0,
                                  "compute_cycles": 5_000.0,
                                  "dma_cycles": 18_000.0,
                                  "memory_bytes": 16_000_000,
                                  "n_phases": 1, "aggregation": "sum"}}},
            "2": {"op_type": "GEMM", "gml_node_id": 23,
                  "gml_label": "self_attn_q_proj_MatMul_qidx2_params_23",
                  "vendor_layers": ["decode/l2", "prefill/l2"],
                  "join": "name_id",
                  "stages": {
                      "decode": {"engine_cycles": 4000.0,
                                 "compute_cycles": 2000.0,
                                 "dma_cycles": 2500.0,
                                 "memory_bytes": 3_200_000,
                                 "n_phases": 1, "aggregation": "sum"},
                      "prefill": {"engine_cycles": 40_000.0,
                                  "compute_cycles": 20_000.0,
                                  "dma_cycles": 25_000.0,
                                  "memory_bytes": 32_000_000,
                                  "n_phases": 1, "aggregation": "sum"}}},
        },
        "coverage": {"gaps": []},
    }))
    return p


def _oplevel(tmp_path: Path, *, with_prefill: bool = False) -> Path:
    """旧链路算子级测量（mram 字节），供 roofline 下界换算。"""
    operators = {
        "1": {"op_type": "GEMV_SCORE", "measurements": {"decode": {
            "mram_traffic_bytes": 486_000.0}}},
        "2": {"op_type": "GEMM", "measurements": {"decode": {
            "mram_traffic_bytes": 972_000.0}}},
    }
    if with_prefill:
        # prefill 档字节设为 decode 的 2 倍：roofline 下界 6000/12000，
        # 与 decode 档 3000/6000 可区分（round05 问题6 的判别夹具）。
        operators["1"]["measurements"]["prefill"] = {
            "mram_traffic_bytes": 972_000.0}
        operators["2"]["measurements"]["prefill"] = {
            "mram_traffic_bytes": 1_944_000.0}
    p = tmp_path / "oplevel.json"
    # ir_level 与真实扩展 sidecar 同构（round17 问题1：层级是角色身份）；
    # source_ir_sha256 是源基座 IR 的内容身份（round18 问题1：与两侧结果
    # 清单登记的 upstream_ir_sha256 同源才放行逐算子数值对照）。
    p.write_text(json.dumps({
        "ir_level": "oplevel",
        "source_ir": "/models/base.llama2_7b.ir",
        "source_ir_sha256": _UPSTREAM_IR_SHA,
        "operators": operators}))
    return p


def _m1(tmp_path: Path) -> Path:
    p = tmp_path / "profile.json"
    p.write_text(json.dumps({
        "model_total_processing_and_dma_cycles": 1_043_458,
        "configuration": {"frequency": 1250,
                          "L2": {"bytes per cycle from DDR": 162}},
        "L2_Sequence_0": {"L2_Task_0": {
            "L2_task_total_processing_and_dma_cycles": 50.0}},
    }))
    return p


class TestComparePhaseEval:
    def test_report_sections_and_error_metrics(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        # round19 起 oplevel 数值对照要求两侧清单登记上游基座 IR 摘要：
        # 屋顶线机制类用例一律用当前世代合法结果包（带身份与上游登记）。
        old = _trace_tagged_results(tmp_path, "old_chain", 10.0, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 8.0, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "端到端对照" in report
        assert "逐原始算子对照" in report
        assert "P50" in report and "P90" in report
        assert "top" in report.lower()
        # 逐算子 roofline 下界：op1 = 486000/162 ≈ 3000 cycles，vendor 2000
        # → 相对误差 (2000-3000)/3000 ≈ -33%；op2 = 972000/162 = 6000，
        # vendor 4000 → -33%。P50/P90 都应取到该绝对相对误差。
        assert "| op1 |" in report
        assert "口径" in report  # roofline 下界口径必须显式标注

    def test_ceva_makespan_from_cycle_csv(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        csv = tmp_path / "CycleEstimation.csv"
        csv.write_text(
            "Unit Name,Task ID,Start Cycle,End Cycle,Pure Cycles Num,"
            "Total Cycles\n"
            "Sys_DMA4-queue0,1,0,1000,1000,1000\n"
            "NPM0,1,0,2000,2000,2000\n")
        old = _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                       pim_memory=2.0)
        new = _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                       pim_memory=1.7)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--cycle-csv", str(csv),
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "2000" in report  # makespan = max(End Cycle)
        assert "1250" in report  # 换算时钟口径显式标注

    def test_old_chain_gap_declared(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        old = _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                       pim_memory=2.0)
        new = _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                       pim_memory=1.7)
        out = tmp_path / "report.md"
        cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--out", str(out)])
        report = out.read_text()
        # 旧链路逐算子 trace 估算不存在的缺口必须显式声明，不编造数字。
        assert "数据缺口" in report
        assert "旧链路" in report

    def test_missing_inputs_exit_nonzero(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        rc = cmp_mod.main([
            "--old-results", str(tmp_path / "nope"),
            "--new-results", str(tmp_path / "nope2"),
            "--sidecar", str(tmp_path / "nope3"),
            "--oplevel", str(tmp_path / "nope4"),
            "--m1", str(tmp_path / "nope5"),
            "--out", str(tmp_path / "report.md")])
        assert rc == 1

    def test_dual_stage_conservation_per_stage(self, tmp_path):
        # 双档守恒按档分别算（评审 round03 问题 8）：decode 档只对 decode
        # 层求和（6000），不得把 prefill 层（60000）混进合计对同一份 M1。
        from scripts import compare_phase_eval as cmp_mod
        m1 = _m1(tmp_path)
        # 双档 sidecar 无 staged sha256 与本 M1 的登记关系校验时不拦截
        # （登记 sha 为占位值）；把本 M1 的 sha 登记到 decode 档再验证。
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["provenance"]["staged_profiles"][0]["profile_json"][
            "sha256"] = hashlib.sha256(m1.read_bytes()).hexdigest()
        sidecar_path.write_text(json.dumps(sidecar))
        # 台账身份绑定最终 sidecar 文件字节（round17 问题1）。
        old = _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                       pim_memory=2.0)
        new = _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                       pim_memory=1.7, sidecar_path=sidecar_path)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(m1), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "守恒核对（decode 档）" in report
        assert "2 层）engine_cycles = 6000" in report
        assert "60000" not in report

    def test_m1_of_wrong_stage_rejected(self, tmp_path):
        # --m1 与 --stage 档不同源必须报错：拿 prefill 的 M1 对 decode 档
        # 会把 10× 量级差混算（评审 round03 问题 8 的核心口径错误）。
        from scripts import compare_phase_eval as cmp_mod
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["provenance"]["staged_profiles"][0]["profile_json"][
            "sha256"] = "0" * 64   # decode 档登记的是另一份 M1
        sidecar_path.write_text(json.dumps(sidecar))
        old = _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                       pim_memory=2.0)
        new = _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                       pim_memory=1.7, sidecar_path=sidecar_path)
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(tmp_path / "report.md")])
        assert rc == 1

    def test_prefill_roofline_uses_prefill_stage_bytes(self, tmp_path):
        # round05 问题6：--stage prefill 的逐算子 roofline 必须读
        # measurements[prefill] 的 mram 字节，禁止退回 decode 档取数。
        from scripts import compare_phase_eval as cmp_mod
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        m1 = _m1(tmp_path)
        # prefill 档登记本 M1（守恒段按 prefill 层合计对齐由夹具保证）
        sidecar["provenance"]["staged_profiles"][1]["profile_json"][
            "sha256"] = hashlib.sha256(m1.read_bytes()).hexdigest()
        sidecar_path.write_text(json.dumps(sidecar))
        old = _trace_tagged_results(tmp_path, "old_chain", 10.0, "a" * 64,
                                    sidecar_path=sidecar_path)
        new = _trace_tagged_results(tmp_path, "new_chain", 8.0, "a" * 64,
                                    sidecar_path=sidecar_path)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path, with_prefill=True)),
            "--m1", str(m1), "--stage", "prefill",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        # op1 prefill 字节 972000 ÷ 162 = 6000（decode 字节会得出 3000）
        assert "| 6000 |" in report or "6000" in report
        assert "prefill 档 mram 字节" in report
        assert "decode 档 mram" not in report

    def test_missing_stage_measurements_declared_as_gap(self, tmp_path):
        # round05 问题6：oplevel 缺该档测量时显式列为数据缺口并停止
        # 误差统计（无 P50/P90/top 行），禁止退回 decode 档硬算。
        from scripts import compare_phase_eval as cmp_mod
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        m1 = _m1(tmp_path)
        sidecar["provenance"]["staged_profiles"][1]["profile_json"][
            "sha256"] = hashlib.sha256(m1.read_bytes()).hexdigest()
        sidecar_path.write_text(json.dumps(sidecar))
        old = _trace_tagged_results(tmp_path, "old_chain", 10.0, "a" * 64,
                                    sidecar_path=sidecar_path)
        new = _trace_tagged_results(tmp_path, "new_chain", 8.0, "a" * 64,
                                    sidecar_path=sidecar_path)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path)),  # 只有 decode 测量
            "--m1", str(m1), "--stage", "prefill",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "数据缺口" in report
        assert "绝对相对误差 P50" not in report  # 误差统计停止
        assert "| op1 |" not in report

    def test_device_factor_column_present(self, tmp_path):
        # 端到端乘了设备系数时，逐算子表给「原始 GS 值 + 设备校正值」两列，
        # 两侧同口径（评审 round03 问题 8 的生效值口径差）。
        from scripts import compare_phase_eval as cmp_mod
        sidecar_path = _sidecar(tmp_path)
        old = _trace_tagged_results(tmp_path, "old_chain", 10.0, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 8.0, "a" * 64,
                                    sidecar_path=sidecar_path)
        manifest = json.loads((new / "run_manifest.json").read_text())
        manifest["vendor_phase_consumption"]["device_factors"] = {
            "decode": 0.56442}
        manifest_path = new / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "vendor GS cycles" in report
        assert "vendor 设备校正" in report
        # decode 档 2000 × 0.56442 ≈ 1129
        assert "1129" in report

    def test_conservation_check_against_m1(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        old = _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                       pim_memory=2.0)
        new = _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                       pim_memory=1.7)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        # sidecar 与 M1 的守恒核对口径（decode 块 32 张同构图）
        assert "6000" in report  # Σ vendor_phases == M1 model_total


# 正式周期表（conf/画像的 pim_trace_cycle_costs 键全集，round20 问题2 起
# 身份树的 cycle_costs 至少覆盖该键集；数值取自 contracts 画像 4e）。
_OFFICIAL_CYCLE_COSTS = {
    "LOAD": 12.0, "STORE": 10.0, "MAC": 2.441e-4, "MUL": 1.0, "REDUCE": 20.0,
    "LUT": 6.0, "QUANT": 4.0, "GELU": 8.0, "SILU": 6.0, "RSQRT": 8.0,
    "CONTEXT_MAC": 9.765625e-4, "SCORE_MAC": 9.765625e-4, "SCORE_TILE": 0.0,
    "CONTEXT_TILE": 0.0, "CONTEXT_SETUP": 0.0, "SOFTMAX_SETUP": 0.0,
    "GELU_SETUP": 0.0, "SILU_SETUP": 0.0, "RMSNORM_SETUP": 0.0, "ROPE": 8.0,
    "GATHER": 10.0, "TRANSPOSE": 2.0, "RESHAPE": 1.0, "CONCAT": 2.0,
    "SPLIT": 2.0, "MASK": 2.0, "LOADN": 37.41, "STOREN": 0.3123,
    "LOADN_PER_BYTE": 0.01307, "STOREN_PER_BYTE": 0.030327,
    "LOOP_BEGIN": 1.0, "LOOP_BEGIN_INDIRECT": 1.0,
    "LOOP_BEGIN_INDIRECT_LONG": 1.0, "LOOP_END": 1.0, "SYNC": 3.0}


def _legal_run_identity(**overrides) -> dict:
    """合法的有效运行身份块（round17 问题2：genesim 结果生产端写入）。

    结构与 gene_sim_scheduler._effective_run_identity 一致：截取后的请求
    边界、完整设备×簇形状、生效计时调度边界、跨簇路由与计时生效配置；
    round18 问题2 起计时投影带 schema_version 并复用运行摘要（主机
    cpu_model 含 num_cpus、PIM cost_model 含编译几何/循环编码/乘法器/
    周期表/区域系数，另登记元素宽度）；round20 问题2 起周期表/区域系数
    覆盖正式键全集（语义 schema 的必需容器内容）。overrides 深覆盖顶层键
    制造逐字段失配反例。
    """
    identity = {
        "schema_version": 3,
        "request_boundary": {
            "request_count": 64,
            "input_lengths": [128] * 64,
            "query_lengths": [128] * 64,
            "initial_kv_lengths": [0] * 64,
            "output_lengths": [256] * 64,
            "decode_steps": [255] * 64,
            "prefill_flags": [True] * 64,
            "max_query_length": 128},
        "topology": {"num_pim_devices": 8, "clusters_per_device": 8,
                     "tensors_per_cluster": 1, "engines_per_core": 4,
                     "num_gpus": 0},
        "timing_boundary": {
            "execution_scope": "tensor_pu",
            "prefill_decode_overlap": False,
            "execution_microbatch_size": 1,
            "effective_max_inflight_requests": 64},
        "communication": {
            "inter_cluster_communication": "direct",
            "host_relay_overhead_ns": 100.0,
            "links": [["HOST", "PIM", 256.0, 500.0, False, False, False]]},
        "cost_model_timing": {
            "clock_period_ns": 1.3333333333,
            "bytes_per_element": 2,
            "cost_model": {
                "mac_width": 8, "tile_size": 32, "chunk_size": 16,
                "max_bulk_transfer_bytes": 16320,
                "loop_encoding": {
                    "use_long_loop_counts": True,
                    "dynamic_loop_primitives": [
                        "LOOP_BEGIN_INDIRECT_LONG", "LOOP_END"],
                    "fixed_loop_primitives": ["LOOP_BEGIN", "LOOP_END"]},
                "multipliers": 8192.0,
                "cycle_costs": dict(_OFFICIAL_CYCLE_COSTS),
                "zone_cycle_factors": {"activation": 1.0, "kv": 1.0,
                                       "weight": 1.0},
                "cpu_model": {"base_latency_us": 100.0,
                              "peak_bandwidth_gbs": 64.0,
                              "peak_flops": 1.0e12, "num_cpus": 16}}},
        # v3：vendor 黑盒换算档（-1.0 哨兵=未设置，按编译点固定黑盒）。
        "vendor_phase_timing": {"frequency_mhz": -1.0,
                                "ddr_bandwidth_gbs": -1.0},
    }
    identity.update(overrides)
    return identity


def _trace_tagged_results(tmp_path: Path, name: str, total: float,
                           trace_sha: str, *, ir_sha: str = "c" * 64,
                           placement_sha: str = "d" * 64,
                           upstream_sha: str | None = _UPSTREAM_IR_SHA,
                           run_identity: dict | None = None,
                           drop_identity: bool = False,
                           sidecar_path: Path | None = None,
                           drop: tuple = ()) -> Path:
    """带完整可比身份的最小 results 目录（round14 问题2 起，round17 重构）。

    身份 = 负载三键（request_trace/model_ir/placement_sidecar 的 sha256）
    + 结果生产端写入的有效运行身份块（effective_run_identity：请求边界/
    机器形状/计时调度边界/路由/计时生效配置）；drop 参数化删除任一负载
    键制造缺口，drop_identity 制造缺身份块的旧格式清单。model_ir 条目
    的 upstream_ir_sha256 登记上游基座 IR 内容摘要（round18 问题1），
    upstream_sha=None 构造未登记上游的历史格式清单。
    """
    d = _results(tmp_path, name, total, 10.0, 20.0,
                 sidecar_path=sidecar_path)
    manifest = json.loads((d / "run_manifest.json").read_text())
    vendor_entry = (manifest.get("inputs") or {}).get("vendor_phase")
    model_ir_entry: dict = {"path": f"/models/{name}.ir", "sha256": ir_sha}
    if upstream_sha is not None:
        model_ir_entry["upstream_ir_sha256"] = upstream_sha
    inputs = {
        "request_trace": {"path": f"/traces/{name}.json",
                          "sha256": trace_sha},
        "model_ir": model_ir_entry,
        "placement_sidecar": {"path": f"/models/{name}_placement.json",
                              "sha256": placement_sha},
    }
    # 新链路固有的 vendor_phase 输入登记随身份夹具保留（对照侧合法差异）。
    if vendor_entry is not None:
        inputs["vendor_phase"] = vendor_entry
    for key in drop:
        inputs.pop(key, None)
    manifest["inputs"] = inputs
    if not drop_identity:
        manifest["effective_run_identity"] = (
            run_identity if run_identity is not None
            else _legal_run_identity())
    (d / "run_manifest.json").write_text(json.dumps(manifest))
    return d


class TestWorkloadIdentityGuard:
    """round04 问题7：跨负载的端到端相对差是两个实验的混算，必须禁止。"""

    def test_cross_workload_e2e_suppresses_relative_delta(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 16.29, "b" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "| 指标 | pimmlir 估算（旧链路） |" not in report
        assert "aaaaaaaaaaaa" in report and "bbbbbbbbbbbb" in report

    def test_same_workload_e2e_keeps_relative_delta(self, tmp_path):
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "| 指标 | pimmlir 估算（旧链路） |" in report
        assert "-84" in report

    def test_model_ir_mismatch_suppresses_relative_delta(self, tmp_path):
        # round14 问题2：仅更换新侧 model_ir 摘要（同一轨迹、同一放置）
        # 也不可比——模型不同即计算口径不同，换模型的数字写进同一相对差
        # 表就是跨模型误比。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    ir_sha="e" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "| 指标 | pimmlir 估算（旧链路） |" not in report
        assert "model_ir" in report

    def test_placement_mismatch_suppresses_relative_delta(self, tmp_path):
        # round14 问题2：仅更换新侧放置侧车摘要（切分口径不同）同样拒比。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    placement_sha="f" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "placement_sidecar" in report

    def test_missing_identity_key_suppresses_relative_delta(self, tmp_path):
        # round14 问题2：身份缺键（旧侧清单未登记 model_ir）与不一致同权
        # ——缺身份的对照不可核验，不得默认放行相对差。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    drop=("model_ir",))
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "model_ir" in report

    def test_hardware_domain_mismatch_suppresses_relative_delta(
            self, tmp_path):
        # round14 问题2/round17 问题2：完整设备×簇形状不一致
        # （engines_per_core 4 vs 1）即影响计时的实验条件不同，不可比。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64,
            run_identity=_legal_run_identity(topology={
                "num_pim_devices": 8, "clusters_per_device": 8,
                "tensors_per_cluster": 1, "engines_per_core": 1,
                "num_gpus": 0}))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "topology.engines_per_core" in report

    def test_comm_links_mismatch_suppresses_relative_delta(self, tmp_path):
        # round14 问题2：通信运行域不一致（HOST↔PIM 带宽 256 vs 64
        # Gbit/s）同样拒比——链路参数直接影响端到端时延。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64,
            run_identity=_legal_run_identity(communication={
                "inter_cluster_communication": "direct",
                "host_relay_overhead_ns": 100.0,
                "links": [["HOST", "PIM", 64.0, 500.0,
                           False, False, False]]}))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "communication.links" in report

    def test_new_chain_only_inputs_stay_comparable(self, tmp_path):
        # round14 问题2 合法新旧差异：新侧多登记的 vendor_phase 输入是
        # 新链路固有差异（代价来源），显式排除在可比身份之外——身份三键
        # 与有效运行身份全等时保留相对差（夹具的新侧台账天然携带该输入）。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        manifest = json.loads((new / "run_manifest.json").read_text())
        assert "vendor_phase" in manifest["inputs"]
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "| 指标 | pimmlir 估算（旧链路） |" in report

    def test_clock_mismatch_suppresses_relative_delta(self, tmp_path):
        # round15 问题3：仅改新侧时钟（1.3333→2.0 ns）是计时条件不同的
        # 实验，不可比——round17 起时钟进入生产端有效运行身份。
        from scripts import compare_phase_eval as cmp_mod
        base = _legal_run_identity()
        new_timing = json.loads(json.dumps(base))
        new_timing["cost_model_timing"]["clock_period_ns"] = 2.0
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_timing)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "cost_model_timing.clock_period_ns" in report

    def test_cycle_cost_mismatch_suppresses_relative_delta(self, tmp_path):
        # round15 问题3：周期表单价翻倍（MAC×2）同样改变全部计算代价，
        # 不可比——周期表现在位于有效运行身份的 cost_model_timing。
        # round18 问题2 起投影复用运行摘要，路径为 cost_model.cycle_costs；
        # round20 问题2 起周期表覆盖正式键全集，失配探针改在完整表上改
        # 单价（真实配置差异的形态，不是缺键的非法身份）。
        from scripts import compare_phase_eval as cmp_mod
        base = _legal_run_identity()
        new_timing = json.loads(json.dumps(base))
        new_timing["cost_model_timing"]["cost_model"]["cycle_costs"][
            "MAC"] = 4.882e-4
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_timing)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "cost_model.cycle_costs" in report

    def test_host_relay_overhead_mismatch_suppresses_relative_delta(
            self, tmp_path):
        # round15 问题3：HOST 中转开销是跨设备通信的计时字段（评审点名
        # 的漏检后续字段），失配即不可比。
        from scripts import compare_phase_eval as cmp_mod
        base = _legal_run_identity()
        new_identity = json.loads(json.dumps(base))
        new_identity["communication"]["host_relay_overhead_ns"] = 200.0
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_identity)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "host_relay_overhead_ns" in report

    def test_link_reorder_stays_comparable(self, tmp_path):
        # round15 问题3 反方向：同一组链路仅列表顺序不同是序列化顺序
        # 差异，不是硬件语义变化——对照器对身份块内的链路数组先排序再比。
        from scripts import compare_phase_eval as cmp_mod
        links = [["HOST", "PIM", 256.0, 500.0, False, False, False],
                 ["PIM", "PIM", 128.0, 2000.0, False, False, True]]
        old = _trace_tagged_results(
            tmp_path, "old_chain", 813.157, "a" * 64,
            run_identity=_legal_run_identity(communication={
                "inter_cluster_communication": "direct",
                "host_relay_overhead_ns": 100.0, "links": links}))
        new = _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64,
            run_identity=_legal_run_identity(communication={
                "inter_cluster_communication": "direct",
                "host_relay_overhead_ns": 100.0,
                "links": list(reversed(links))}))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "| 指标 | pimmlir 估算（旧链路） |" in report

    def test_new_side_not_vendor_phase_rejected(self, tmp_path):
        # round14 问题2：新侧必须是生效的 vendor phase 结果——cost_source
        # 未声明时对照的「新链路」根本不是 phase 评估，报告生成前非零退出。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain2", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 1
        assert not out.exists()

    def _new_side_ledger_probe(self, tmp_path, mutate_ledger,
                               drop_vendor_input=False):
        """负载三键与运行域全等，仅破坏新侧结果包证据 → 报告生成前退出 1。"""
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        manifest_path = new / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        mutate_ledger(manifest["vendor_phase_consumption"])
        if drop_vendor_input:
            manifest["inputs"].pop("vendor_phase", None)
        manifest_path.write_text(json.dumps(manifest))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        return rc, out

    def test_new_side_missing_configured_ledger_rejected(self, tmp_path):
        # round15 问题2：summary 自报 cost_source=vendor_phase 但清单没有
        # configured 台账——自报来源不能替代实际消费台账，公开对照不得
        # 渲染端到端相对差表。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: ledger.pop("configured"))
        assert rc == 1
        assert not out.exists()

    def test_new_side_missing_vendor_input_rejected(self, tmp_path):
        # round15 问题2：缺 inputs.vendor_phase 输入登记（同源来源不可
        # 追溯）同样拒绝，不再只看 summary 标签。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: None, drop_vendor_input=True)
        assert rc == 1
        assert not out.exists()

    def test_new_side_dead_execution_graph_rejected(self, tmp_path):
        # round15 问题2：执行图落值为 0（vendor 通道没有真正生效）拒绝。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: ledger.__setitem__(
                "execution_graph", {"operators": 11236,
                                    "vendor_fields": 0}))
        assert rc == 1
        assert not out.exists()

    def test_new_side_nonempty_gaps_rejected(self, tmp_path):
        # round15 问题2：台账 gaps 非空（映射未覆盖全部可映射算子）拒绝。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: ledger.__setitem__(
                "gaps", [{"op_id": 25}]))
        assert rc == 1
        assert not out.exists()

    def test_new_side_price_source_missing_rejected(self, tmp_path):
        # 台账没有 price_source：算子没有逐个按可审计的来源计价，拒绝。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: ledger.pop("price_source"))
        assert rc == 1
        assert not out.exists()

    def test_new_side_price_source_not_closed_rejected(self, tmp_path):
        # 四类来源计数之和不等于模型算子数（仍有算子没有来源），拒绝。
        rc, out = self._new_side_ledger_probe(
            tmp_path, lambda ledger: ledger["price_source"].__setitem__(
                "view", 867))
        assert rc == 1
        assert not out.exists()

    def test_new_side_ledger_source_mismatch_rejected(self, tmp_path):
        # round15 问题2：台账与输入登记的 sha256 不同源（残留旧 sidecar
        # 的 summary 标签+新台账拼不出同源证据）拒绝。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        manifest_path = new / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["vendor_phase_consumption"]["sha256"] = "8" * 64
        manifest_path.write_text(json.dumps(manifest))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 1
        assert not out.exists()


class TestComparePackageBinding:
    """round17 问题1：对照验收对象是完整对照包，不是孤立的清单字段。

    旧侧角色、命令行 sidecar 内容、oplevel 的层级与逐算子类型都必须与
    结果包互相绑定——只在清单内部自洽的另一份产物不能进同一份报告。
    """

    def _run_cli(self, tmp_path, *, old_results=None, new_results=None,
                 sidecar_path=None, oplevel_path=None):
        from scripts import compare_phase_eval as cmp_mod
        sidecar_path = sidecar_path or _sidecar(tmp_path)
        old = old_results or _trace_tagged_results(
            tmp_path, "old_chain", 813.157, "a" * 64)
        new = new_results or _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(oplevel_path or _oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        return rc, out

    def test_cli_sidecar_digest_must_match_consumed_ledger(self, tmp_path):
        # round16/17 问题1 探针：台账与输入登记同时改指另一份合法形态的
        # 身份（内部自洽）、命令行 sidecar 不变——修复前退出 0 并生成
        # 报告，报告数字与实际消费内容脱钩。
        forged = "8" * 64
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        manifest_path = new / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["vendor_phase_consumption"]["path"] = "/different/consumed.json"
        manifest["vendor_phase_consumption"]["sha256"] = forged
        manifest["inputs"]["vendor_phase"]["path"] = "/different/consumed.json"
        manifest["inputs"]["vendor_phase"]["sha256"] = forged
        manifest_path.write_text(json.dumps(manifest))
        rc, out = self._run_cli(tmp_path, new_results=new)
        assert rc == 1
        assert not out.exists()

    def test_old_side_vendor_phase_role_rejected(self, tmp_path):
        # 旧侧标 cost_source=vendor_phase 是角色错位：vendor phase 结果
        # 不能充当「pimmlir 估算」列，报告生成前非零退出。
        old = _results(tmp_path, "old_chain", 813.157, 10.0, 20.0,
                       old_cost_source="vendor_phase")
        rc, out = self._run_cli(tmp_path, old_results=old)
        assert rc == 1
        assert not out.exists()

    def test_oplevel_wrong_ir_level_rejected(self, tmp_path):
        # --oplevel 必须是 oplevel 层级的测量：ttir/pimir 扩展的角色
        # 错位在报告生成前退出，不再只按 op_id 盲取。
        oplevel_path = tmp_path / "oplevel_wrong_level.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel["ir_level"] = "pimir"
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 1
        assert not out.exists()

    def test_oplevel_op_type_mismatch_rejected(self, tmp_path):
        # 同一 op_id 在 sidecar 与 oplevel 的算子类型必须一致：类型失配
        # 说明两侧不是同一算子（round17 问题1 探针：op1 改 UNRELATED_OP
        # 修复前照常出报告）。
        oplevel_path = tmp_path / "oplevel_wrong_type.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel["operators"]["1"]["op_type"] = "UNRELATED_OP"
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 1
        assert not out.exists()

    def test_oplevel_source_digest_form_rejected(self, tmp_path):
        # oplevel 携带源模型内容身份（生产 schema 新增 source_ir_sha256）
        # 时形态必须合法；路径字符串本身不是身份（迁移后按摘要接受）。
        oplevel_path = tmp_path / "oplevel_bad_digest.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel["source_ir_sha256"] = "not-a-digest"
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 1
        assert not out.exists()

    def test_legal_binding_package_exits_zero(self, tmp_path):
        # 正例：台账身份由实际 sidecar 字节生成，全链路绑定成立。
        rc, out = self._run_cli(tmp_path)
        assert rc == 0
        report = out.read_text()
        assert "| 指标 | pimmlir 估算（旧链路） |" in report


class TestComparePackageSourceBinding:
    """round18 问题1【族：对照包同源】：五成员的包级内容同源核验。

    旧侧必须证明未配置、未消费 vendor phase（只有 summary 标签不够——
    复制 vendor 结果删标签即可冒充旧链路）；oplevel 必须携带与两侧结果
    清单登记的上游基座 IR 一致的内容摘要（自报一个合法形态的异源摘要
    不构成同源）。缺内容身份的历史 oplevel/清单按数据缺口处理，逐算子
    数值对照不放行。
    """

    def _run_cli(self, tmp_path, *, old_results=None, new_results=None,
                 oplevel_path=None):
        from scripts import compare_phase_eval as cmp_mod
        old = old_results or _trace_tagged_results(
            tmp_path, "old_chain", 813.157, "a" * 64)
        new = new_results or _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(oplevel_path or _oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        return rc, out

    def test_old_side_vendor_ledger_masquerade_rejected(self, tmp_path):
        # round18 问题1 探针：复制合法新侧作旧侧，只删 summary 的
        # cost_source、保留 configured 台账与 vendor 输入登记——修复前
        # 退出 0 且报告给出 +0.00% 的新旧相对差（vendor 结果冒充旧链路）。
        import shutil
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        old = shutil.copytree(new, tmp_path / "old_chain")
        summary = json.loads((old / "summary.json").read_text())
        summary.pop("cost_source", None)
        (old / "summary.json").write_text(json.dumps(summary))
        rc, out = self._run_cli(tmp_path, old_results=old, new_results=new)
        assert rc == 1
        assert not out.exists()

    def test_old_side_vendor_input_registration_rejected(self, tmp_path):
        # 旧侧清单只登记 inputs.vendor_phase（未配置台账）同样是 vendor
        # 参与的痕迹：「未消费」与「未配置」两半都要证明。
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        manifest_path = old / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["inputs"]["vendor_phase"] = {"path": "/v.json",
                                              "sha256": "1" * 64}
        manifest_path.write_text(json.dumps(manifest))
        rc, out = self._run_cli(tmp_path, old_results=old)
        assert rc == 1
        assert not out.exists()

    def test_oplevel_foreign_source_digest_rejected(self, tmp_path):
        # round18 问题1 探针：同 op_id/op_type 但源模型换成另一份（自报
        # 合法形态的异源摘要）、op1 测量字节放大 1000 倍——修复前退出 0
        # 且报告采用异源的 3,000,000 roofline cycles。
        oplevel_path = tmp_path / "oplevel_foreign.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel["source_ir"] = "/different/model.ir"
        oplevel["source_ir_sha256"] = "f" * 64
        oplevel["operators"]["1"]["measurements"]["decode"][
            "mram_traffic_bytes"] = 486_000_000.0
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 1
        assert not out.exists()

    def test_oplevel_migration_same_digest_accepted(self, tmp_path):
        # 合法迁移正例：结果包迁移后 oplevel 的 source_ir 路径变化而内容
        # 摘要与两侧登记的上游一致——按摘要接受，逐算子数值照常对照。
        oplevel_path = tmp_path / "oplevel_migrated.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel["source_ir"] = "/moved/elsewhere/base.ir"
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 0
        report = out.read_text()
        assert "| op1 |" in report
        assert "绝对相对误差 P50" in report

    def test_oplevel_missing_digest_is_data_gap(self, tmp_path):
        # 历史 oplevel 缺内容身份（无 source_ir_sha256）：只列数据缺口，
        # 逐算子数值对照与误差统计停止，不得默认放行数值。
        oplevel_path = tmp_path / "oplevel_legacy.json"
        oplevel = json.loads(_oplevel(tmp_path).read_text())
        oplevel.pop("source_ir_sha256", None)
        oplevel_path.write_text(json.dumps(oplevel))
        rc, out = self._run_cli(tmp_path, oplevel_path=oplevel_path)
        assert rc == 0
        report = out.read_text()
        assert "数据缺口" in report
        assert "source_ir_sha256" in report
        assert "| op1 |" not in report
        assert "绝对相对误差 P50" not in report

    def test_manifests_without_upstream_registration_is_data_gap(
            self, tmp_path):
        # 历史结果清单未登记上游摘要：oplevel 的源身份无从对端核验，
        # 逐算子数值对照同样按数据缺口处理。
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    upstream_sha=None)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    upstream_sha=None)
        rc, out = self._run_cli(tmp_path, old_results=old, new_results=new)
        assert rc == 0
        report = out.read_text()
        assert "数据缺口" in report
        assert "upstream_ir_sha256" in report
        assert "| op1 |" not in report

    def test_old_new_upstream_conflict_rejected(self, tmp_path):
        # 两侧登记的上游摘要互相矛盾：对照包自身不一致，报告生成前退出。
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    upstream_sha="e" * 64)
        rc, out = self._run_cli(tmp_path, old_results=old)
        assert rc == 1
        assert not out.exists()

    def test_manifest_malformed_upstream_digest_rejected(self, tmp_path):
        # 清单登记的上游摘要形态非法：生产端身份本身不可信，直接拒绝。
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    upstream_sha="not-a-digest")
        rc, out = self._run_cli(tmp_path, old_results=old)
        assert rc == 1
        assert not out.exists()

    @pytest.mark.parametrize("missing", ("old", "new"))
    def test_single_side_upstream_registration_is_data_gap(
            self, tmp_path, missing):
        # round19 问题1【族：对照包同源，第 4 次复发】探针：单侧清单缺上游
        # 登记时 oplevel 的源身份只对另一侧可核验——修复前 `bool(declared)`
        # 把「至少一侧可核验」当成「已核验」，两个方向都放行 op1 数值行与
        # P50/P90；round18 修复约定要求历史清单缺内容身份只列数据缺口。
        old = _trace_tagged_results(
            tmp_path, "old_chain", 813.157, "a" * 64,
            **({"upstream_sha": None} if missing == "old" else {}))
        new = _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64,
            **({"upstream_sha": None} if missing == "new" else {}))
        rc, out = self._run_cli(tmp_path, old_results=old, new_results=new)
        assert rc == 0
        report = out.read_text()
        assert "数据缺口" in report
        assert "upstream_ir_sha256" in report
        assert "| op1 |" not in report
        assert "绝对相对误差 P50" not in report


# 负载三键 → _trace_tagged_results 的身份参数名（请求轨迹键历史名为 trace）。
_WORKLOAD_SHA_PARAMS = {
    "request_trace": "trace_sha",
    "model_ir": "ir_sha",
    "placement_sidecar": "placement_sha",
}


class TestWorkloadIdentityDigestGate:
    """round20 问题1【族：对照包同源，第 5 次复发】：负载三键的摘要契约。

    共有负载输入（request_trace/model_ir/placement_sidecar）的已登记身份
    必须是合法 64 位十六进制摘要——旧实现只判真值就 str() 转换，两侧同写
    一个非法同值即冒充同源（实际文件内容不同仍生成相对差）。缺失仍按
    数据缺口拒比（历史清单兼容），非法在报告生成前退出，失配不可比。
    """

    @pytest.mark.parametrize("key", tuple(_WORKLOAD_SHA_PARAMS))
    @pytest.mark.parametrize("side", ("old", "new"))
    def test_invalid_same_digest_rejected(self, tmp_path, key, side):
        # 评审探针参数化：三键 × 旧/新两侧，把该侧 sha256 写成非法同值
        # （另一侧写相同非法值）——修复前退出 0 并生成相对差。
        from scripts import compare_phase_eval as cmp_mod
        kwargs = {_WORKLOAD_SHA_PARAMS[key]: "same-invalid"}
        old_kwargs = dict(kwargs) if side == "old" else {}
        new_kwargs = dict(kwargs) if side == "new" else {}
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157,
                                    old_kwargs.pop("trace_sha", "a" * 64),
                                    **old_kwargs)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140,
                                    new_kwargs.pop("trace_sha", "a" * 64),
                                    **new_kwargs)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 1
        assert not out.exists()

    @pytest.mark.parametrize("key", tuple(_WORKLOAD_SHA_PARAMS))
    @pytest.mark.parametrize("side", ("old", "new"))
    def test_missing_key_is_data_gap(self, tmp_path, key, side):
        # 反方向（历史清单兼容）：键缺失只判不可比，不是报告生成前失败。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(
            tmp_path, "old_chain", 813.157, "a" * 64,
            **({"drop": (key,)} if side == "old" else {}))
        new = _trace_tagged_results(
            tmp_path, "new_chain", 130.140, "a" * 64,
            **({"drop": (key,)} if side == "new" else {}))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "| total_time_s |" not in report

    @pytest.mark.parametrize("key", tuple(_WORKLOAD_SHA_PARAMS))
    def test_valid_digest_mismatch_incomparable(self, tmp_path, key):
        # 合法形态但两侧不同（真实换源）：不可比，逐项列差。
        from scripts import compare_phase_eval as cmp_mod
        new_kwargs = {_WORKLOAD_SHA_PARAMS[key]: "e" * 64}
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140,
                                    new_kwargs.pop("trace_sha", "a" * 64),
                                    **new_kwargs)
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert key in report

    def test_path_migration_same_digest_stays_comparable(self, tmp_path):
        # 相同合法摘要的路径迁移正例：身份按内容摘要，路径字符串不参与
        # 同源判定（结果包迁移后路径可变），不得把路径相等误当同源条件。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        manifest_path = new / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for key in ("request_trace", "model_ir", "placement_sidecar"):
            manifest["inputs"][key]["path"] = f"/moved/{key}.bin"
        manifest_path.write_text(json.dumps(manifest))
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        assert "| 指标 | pimmlir 估算（旧链路） |" in out.read_text()

    def test_contract_rejects_invalid_workload_digest(self, tmp_path):
        # 共享结果契约直连：新侧清单登记的负载键摘要形态非法即 ValueError
        # （主流程仿真后与公开对照同一判据）。
        from contracts.vendor_phase import verify_phase_results_contract
        manifest = _legal_new_manifest(_sidecar(tmp_path))
        manifest["inputs"]["request_trace"]["sha256"] = "same-invalid"
        with pytest.raises(ValueError, match="request_trace"):
            verify_phase_results_contract(
                {"cost_source": "vendor_phase"}, manifest)


def _identity_tree_paths():
    """必需字段树的全部路径（含容器节点），供双侧同缺矩阵参数化。"""
    from contracts.vendor_phase import RUN_IDENTITY_REQUIRED_TREE
    paths = []

    def walk(prefix, tree):
        for key, spec in tree.items():
            paths.append(prefix + (key,))
            if isinstance(spec, dict):
                walk(prefix + (key,), spec)

    walk((), RUN_IDENTITY_REQUIRED_TREE)
    return paths


class TestEffectiveRunIdentitySchema:
    """round19 问题2【族：有效运行身份，第 4 次复发】：当前世代
    （RUN_IDENTITY_SCHEMA_VERSION）必需字段树在生产登记与公开对照两端
    共同执行。

    部分身份（合法当前世代身份减一块）在旧实现里双侧同缺即递归差集无差
    异，被当成「已经核对且相等」——实际生效配置不同仍给出相对差。任一
    必需路径缺失或为不可核验空值都先判不可核验：登记端（共享结果契约）
    拒绝当前世代的部分身份，对照端判不可比再作差异比较。
    """

    def test_comparator_rejects_both_sides_missing_required_path(self):
        # 评审探针的单测化：两侧身份同删一个必需路径（含整个
        # cost_model_timing 块），_comparability 必须判不可比并列出路径。
        from scripts import compare_phase_eval as cmp_mod
        for path in _identity_tree_paths():
            if path == ("schema_version",):
                continue
            old_identity = _legal_run_identity()
            new_identity = _legal_run_identity()
            for identity in (old_identity, new_identity):
                node = identity
                for key in path[:-1]:
                    node = node[key]
                del node[path[-1]]
            old = _results_with_identity(old_identity)
            new = _results_with_identity(new_identity)
            comparable, issues = cmp_mod._comparability(old, new)
            assert not comparable, f"{path} 双侧同缺仍可比"
            assert ".".join(path) in "\n".join(issues), path

    @pytest.mark.parametrize("path_str", [
        "cost_model_timing", "request_boundary", "topology",
        "communication", "timing_boundary",
    ])
    def test_cli_old_side_partial_identity_incomparable(self, tmp_path,
                                                        path_str):
        # 旧侧身份缺必需块（新侧完整）：相对差不可比并点名缺失路径，
        # 不得把部分身份当成「已经核对且相等」。
        from scripts import compare_phase_eval as cmp_mod
        path = tuple(path_str.split("."))
        old_identity = _legal_run_identity()
        node = old_identity
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    run_identity=old_identity)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert path_str in report
        assert "| total_time_s |" not in report

    def test_cli_new_side_partial_identity_rejected(self, tmp_path):
        # 新侧身份缺必需块：共享结果契约在报告生成前拒绝（主流程仿真后
        # 与公开对照同一判据，宽严一致）。
        from scripts import compare_phase_eval as cmp_mod
        new_identity = _legal_run_identity()
        del new_identity["cost_model_timing"]
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_identity)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 1
        assert not out.exists()

    def test_contract_rejects_partial_schema2_identity(self, tmp_path):
        # 共享结果契约直接消费：当前世代身份缺必需子树即 ValueError。
        from contracts.vendor_phase import verify_phase_results_contract
        manifest = _legal_new_manifest(_sidecar(tmp_path))
        identity = _legal_run_identity()
        del identity["cost_model_timing"]["cost_model"]["loop_encoding"]
        manifest["effective_run_identity"] = identity
        with pytest.raises(ValueError, match="loop_encoding"):
            verify_phase_results_contract(
                {"cost_source": "vendor_phase"}, manifest)

    def test_contract_skips_legacy_identity_generation(self, tmp_path):
        # round17 世代（无 schema_version）的历史身份不硬拒：登记端只约束
        # 当前世代，旧世代由对照端判不可核验（真实 replay-results 依赖）。
        from contracts.vendor_phase import verify_phase_results_contract
        manifest = _legal_new_manifest(_sidecar(tmp_path))
        manifest["effective_run_identity"] = {
            "request_boundary": {"request_count": 4},
            "cost_model_timing": {"clock_period_ns": 1.3333333333},
        }
        verify_phase_results_contract(
            {"cost_source": "vendor_phase"}, manifest)

    def test_comparator_flags_legacy_generation_incomparable(self):
        # 旧世代身份块世代不可核验：双侧同为 round17 世代不构成可比。
        from scripts import compare_phase_eval as cmp_mod
        legacy = {"request_boundary": {"request_count": 4},
                  "cost_model_timing": {"clock_period_ns": 1.3333333333}}
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(dict(legacy)),
            _results_with_identity(dict(legacy)))
        assert not comparable
        assert "schema_version" in "\n".join(issues)

    def test_comparator_flags_none_required_path_incomparable(self):
        # 必需路径双侧同为 None（生产端文档化的不可解析项）：不可核验，
        # 不构成「已经核对且相等」。
        from scripts import compare_phase_eval as cmp_mod
        old_identity = _legal_run_identity()
        new_identity = _legal_run_identity()
        old_identity["request_boundary"] = None
        new_identity["request_boundary"] = None
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(old_identity),
            _results_with_identity(new_identity))
        assert not comparable
        assert "request_boundary" in "\n".join(issues)

    def test_comparator_flags_empty_block_incomparable(self):
        # 空身份块：全部必需路径缺失，不可核验。
        from scripts import compare_phase_eval as cmp_mod
        comparable, issues = cmp_mod._comparability(
            _results_with_identity({}), _results_with_identity({}))
        assert not comparable
        assert issues

    @pytest.mark.parametrize("path_str,value,reason", [
        ("cost_model_timing.clock_period_ns", [], "数值叶类型非法（空列表）"),
        ("cost_model_timing.clock_period_ns", "1.3333", "数值叶给字符串"),
        ("cost_model_timing.cost_model.cpu_model.num_cpus", True,
         "布尔冒充整数"),
        ("cost_model_timing.cost_model.multipliers", 1.0e400,
         "数值须有限（JSON 里直接写 1e400 解析为 inf）"),
        ("timing_boundary.execution_scope", "", "字符串叶须非空"),
        ("communication.links", [], "列表叶须非空"),
        ("cost_model_timing.cost_model.loop_encoding.dynamic_loop_primitives",
         [], "循环原语表为空"),
        ("schema_version", 2.0, "世代须为整数（浮点 2.0 == 2 不得混过）"),
    ])
    def test_comparator_rejects_both_sides_illegal_leaf(self, path_str,
                                                        value, reason):
        # round20 问题2 探针：两侧身份在同一叶写相同的非法值——旧实现只
        # 查字段存在与容器形态，标量类型/有限性/内容约束全部不执行，双侧
        # 同错被递归差集当成「已经核对且相等」。
        from scripts import compare_phase_eval as cmp_mod
        path = tuple(path_str.split("."))
        identities = []
        for _ in range(2):
            identity = _legal_run_identity()
            node = identity
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            identities.append(identity)
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(identities[0]),
            _results_with_identity(identities[1]))
        assert not comparable, reason
        assert path_str in "\n".join(issues), (path_str, issues)

    @pytest.mark.parametrize("mutation,reason", [
        (lambda i: i["cost_model_timing"]["cost_model"].__setitem__(
            "cycle_costs", {}), "周期表为空"),
        (lambda i: i["cost_model_timing"]["cost_model"].__setitem__(
            "cycle_costs", {"MAC": 2.441e-4}), "周期表缺正式必需键"),
        (lambda i: i["cost_model_timing"]["cost_model"].__setitem__(
            "zone_cycle_factors", {"activation": 1.0}), "区域系数缺 kv/weight"),
        (lambda i: i["cost_model_timing"]["cost_model"]["cycle_costs"]
            .__setitem__("MAC", "cheap"), "周期表单价给字符串"),
    ])
    def test_comparator_rejects_incomplete_cost_tables(self, mutation,
                                                       reason):
        # round20 问题2 探针：两侧 cycle_costs 同为空表/缺正式键、实际 MAC
        # 单价不同——必需容器的正式内容（conf/画像键全集）没有成为可执行
        # 契约时，空表身份照样「相等」。
        from scripts import compare_phase_eval as cmp_mod
        identities = []
        for _ in range(2):
            identity = _legal_run_identity()
            mutation(identity)
            identities.append(identity)
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(identities[0]),
            _results_with_identity(identities[1]))
        assert not comparable, reason
        assert issues

    @pytest.mark.parametrize("field,value,reason", [
        ("input_lengths", [128], "输入长度数组与请求数不一致"),
        ("query_lengths", [128] * 63, "查询长度数组与请求数不一致"),
        ("decode_steps", ["3"] * 64, "逐请求数组元素须为整数"),
        ("prefill_flags", [1] * 64, "逐请求 prefill 旗标须为布尔"),
    ])
    def test_comparator_rejects_boundary_array_violations(self, field,
                                                          value, reason):
        # round20 问题2：逐请求数组长度必须与 request_count 一致、元素
        # 类型必须正确——长度漂移说明身份与实际负载脱钩。
        from scripts import compare_phase_eval as cmp_mod
        identities = []
        for _ in range(2):
            identity = _legal_run_identity()
            identity["request_boundary"][field] = value
            identities.append(identity)
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(identities[0]),
            _results_with_identity(identities[1]))
        assert not comparable, reason
        assert f"request_boundary.{field}" in "\n".join(issues)

    def test_cli_rejects_new_side_illegal_timing_scalar(self, tmp_path):
        # 公开 CLI 侧同一判据：两侧时钟叶同写 []、实际时钟不同——新侧被
        # 共享结果契约在报告生成前拒绝（评审探针的 main() 级复现）。
        from scripts import compare_phase_eval as cmp_mod
        def bad_clock():
            identity = _legal_run_identity()
            identity["cost_model_timing"]["clock_period_ns"] = []
            return identity
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64,
                                    run_identity=bad_clock())
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=bad_clock())
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 1
        assert not out.exists()

    def test_comparator_flags_single_side_illegal_leaf(self):
        # 反例矩阵的单侧方向：仅一侧叶值非法（另一侧合法）——该侧 schema
        # 错误先于差异比较列出，不与「真实值失配」混为一谈。
        from scripts import compare_phase_eval as cmp_mod
        bad = _legal_run_identity()
        bad["cost_model_timing"]["cost_model"]["cycle_costs"] = {}
        comparable, issues = cmp_mod._comparability(
            _results_with_identity(_legal_run_identity()),
            _results_with_identity(bad))
        assert not comparable
        assert "cycle_costs" in "\n".join(issues)

    def test_contract_rejects_illegal_identity_semantics(self, tmp_path):
        # 共享结果契约直连：当前世代身份的标量/容器语义不合格即 ValueError
        # （登记、共享验收与对照三端同树同判据）。
        from contracts.vendor_phase import verify_phase_results_contract
        manifest = _legal_new_manifest(_sidecar(tmp_path))
        identity = _legal_run_identity()
        identity["cost_model_timing"]["cost_model"]["cycle_costs"] = {}
        manifest["effective_run_identity"] = identity
        with pytest.raises(ValueError, match="cycle_costs"):
            verify_phase_results_contract(
                {"cost_source": "vendor_phase"}, manifest)

    def test_real_replay_identity_passes_semantic_schema(self):
        # 正例（相反假设复核）：真实重放清单的身份块必须原样通过语义
        # schema——合法生产身份零误伤。
        from contracts.vendor_phase import run_identity_schema_errors
        real = json.loads((Path(__file__).resolve().parent.parent
                           / "tests/data/vendor_phase_gt_v2/"
                           "replay-results/run_manifest.json").read_text())
        identity = real["effective_run_identity"]
        assert run_identity_schema_errors(identity) == []
        assert run_identity_schema_errors(identity, strict_none=True) == []


def _results_with_identity(identity: dict) -> dict:
    """带身份块的最小结果对象（_comparability 单测用）。"""
    return {
        "summary": {},
        "manifest": {
            "inputs": {
                "request_trace": {"path": "/t.json", "sha256": "a" * 64},
                "model_ir": {"path": "/m.ir", "sha256": "b" * 64},
                "placement_sidecar": {"path": "/p.json", "sha256": "c" * 64},
            },
            "effective_run_identity": identity,
        },
    }


class TestEffectiveRunIdentityGuard:
    """round17 问题2：对照器只消费结果生产端写入的有效运行身份块。

    截取后的请求边界、完整设备×簇形状、计时调度边界、跨簇路由都在
    identity 内逐项核对；缺块的旧格式清单与身份不一致同权拒比。
    """

    def _mismatch_probe(self, tmp_path, mutate):
        from scripts import compare_phase_eval as cmp_mod
        base = _legal_run_identity()
        new_identity = json.loads(json.dumps(base))
        mutate(new_identity)
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_identity)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        return rc, out.read_text()

    def test_request_interception_mismatch_rejected(self, tmp_path):
        # 同一轨迹文件但实际截取的请求数不同（64→1）是不同负载。
        def mutate(identity):
            boundary = identity["request_boundary"]
            for key in ("input_lengths", "query_lengths",
                        "initial_kv_lengths", "output_lengths",
                        "decode_steps", "prefill_flags"):
                boundary[key] = boundary[key][:1]
            boundary["request_count"] = 1
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "request_boundary.request_count" in report

    def test_num_pim_devices_mismatch_rejected(self, tmp_path):
        # 完整机器形状：8 设备 vs 1 设备的数字不是同一实验。
        def mutate(identity):
            identity["topology"]["num_pim_devices"] = 1
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "topology.num_pim_devices" in report

    def test_effective_inflight_mismatch_rejected(self, tmp_path):
        # 生效并发上限（128 截到 64 vs 1）直接改变排队计时。
        def mutate(identity):
            identity["timing_boundary"][
                "effective_max_inflight_requests"] = 1
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "timing_boundary.effective_max_inflight_requests" in report

    def test_prefill_decode_overlap_mismatch_rejected(self, tmp_path):
        def mutate(identity):
            identity["timing_boundary"]["prefill_decode_overlap"] = True
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "timing_boundary.prefill_decode_overlap" in report

    def test_execution_microbatch_mismatch_rejected(self, tmp_path):
        def mutate(identity):
            identity["timing_boundary"]["execution_microbatch_size"] = 2
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "timing_boundary.execution_microbatch_size" in report

    def test_inter_cluster_route_mismatch_rejected(self, tmp_path):
        # 跨簇路由 direct vs host_relay 是不同通信路径。
        def mutate(identity):
            identity["communication"][
                "inter_cluster_communication"] = "host_relay"
        rc, report = self._mismatch_probe(tmp_path, mutate)
        assert rc == 0
        assert "相对差不可比" in report
        assert "inter_cluster_communication" in report

    def test_missing_identity_block_rejected(self, tmp_path):
        # 旧格式清单（无 effective_run_identity）身份缺失：缺失与不一致
        # 同权，不得默认放行相对差。
        from scripts import compare_phase_eval as cmp_mod
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    drop_identity=True)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report
        assert "有效运行身份" in report

    @pytest.mark.parametrize("field_path,value,label", [
        (("cost_model_timing", "cost_model", "cpu_model", "num_cpus"), 2,
         "主机核数"),
        (("cost_model_timing", "cost_model", "mac_width"), 16, "MAC 宽度"),
        (("cost_model_timing", "cost_model", "tile_size"), 64, "分块大小"),
        (("cost_model_timing", "cost_model", "chunk_size"), 32, "切块大小"),
        (("cost_model_timing", "cost_model", "max_bulk_transfer_bytes"), 8160,
         "分段上限"),
        (("cost_model_timing", "bytes_per_element"), 1, "元素宽度"),
        (("cost_model_timing", "cost_model", "loop_encoding",
          "use_long_loop_counts"), False, "循环编码"),
        (("cost_model_timing", "cost_model", "multipliers"), 4096.0,
         "乘法器数"),
    ])
    def test_timing_parameter_mismatch_rejected(self, tmp_path, field_path,
                                                 value, label):
        # round18 问题2【族：有效运行身份】：主机资源与 PIM 编译/轨迹几何
        # 是正式运行必需参数且被实际消费者读取（CPUModel.num_cores/
        # _matmul_mac_groups_from_shapes/_bulk_cycle_count 等），逐项失配
        # 必须拒比——修复前七个字段全部漏出身份、合法配置差异被写成
        # 新旧代价来源差异。
        from scripts import compare_phase_eval as cmp_mod
        new_identity = _legal_run_identity()
        node = new_identity
        for key in field_path[:-1]:
            node = node[key]
        node[field_path[-1]] = value
        old = _trace_tagged_results(tmp_path, "old_chain", 813.157, "a" * 64)
        new = _trace_tagged_results(tmp_path, "new_chain", 130.140, "a" * 64,
                                    run_identity=new_identity)
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(_sidecar(tmp_path)),
            "--oplevel", str(_oplevel(tmp_path)),
            "--m1", str(_m1(tmp_path)), "--stage", "decode",
            "--out", str(out)])
        assert rc == 0
        report = out.read_text()
        assert "相对差不可比" in report, f"{label} 探针未拒比"
        assert ".".join(field_path) in report


def _stage_binding_m1(tmp_path: Path, name: str, total: int) -> Path:
    p = tmp_path / name
    p.write_text(json.dumps({
        "model_total_processing_and_dma_cycles": total,
        "configuration": {"frequency": 1250,
                          "L2": {"bytes per cycle from DDR": 162}},
    }))
    return p


class TestStageBindingGate:
    """round13 问题1：目标档的 M1 绑定必须存在，缺档不可对照。

    --stage 指向 sidecar 未登记的档位时，输入缺少该档证据——这不是合法
    的数据缺口展示，而是把缺 M1 证据的输入当成可对照实验，报告会写出
    「0 层对 M1 总量、偏差 -100%」的失真数字。缺档、重复档、缺摘要在
    报告生成前非零退出；历史单档（无逐档表）走顶层 provenance 回退。
    """

    def _run(self, tmp_path, sidecar_path, m1_path, stage="prefill",
             with_prefill=True):
        from scripts import compare_phase_eval as cmp_mod
        # 同一测试两方向各跑一次时结果目录已存在，直接复用；新侧台账
        # 身份绑定命令行 sidecar 文件字节（round17 问题1）。
        if not (tmp_path / "old_chain").is_dir():
            _results(tmp_path, "old_chain", total=10.0, pim_compute=3.0,
                     pim_memory=2.0)
            _results(tmp_path, "new_chain", total=8.0, pim_compute=3.3,
                     pim_memory=1.7, sidecar_path=sidecar_path)
        old = tmp_path / "old_chain"
        new = tmp_path / "new_chain"
        out = tmp_path / "report.md"
        rc = cmp_mod.main([
            "--old-results", str(old), "--new-results", str(new),
            "--sidecar", str(sidecar_path),
            "--oplevel", str(_oplevel(tmp_path, with_prefill=with_prefill)),
            "--m1", str(m1_path), "--stage", stage,
            "--out", str(out)])
        return rc, out

    def test_single_stage_sidecar_missing_stage_rejected(self, tmp_path):
        # 单档 GT 只登记 decode；指定未登记的 prefill 必须非零退出且
        # 不写报告（修复前退出 0 并写出 prefill 0 层、偏差 -100%）。
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        del sidecar["provenance"]["staged_profiles"][1]   # 只剩 decode 档
        sidecar_path.write_text(json.dumps(sidecar))
        m1 = _stage_binding_m1(tmp_path, "m1_prefill.json", 10_661_972)
        rc, out = self._run(tmp_path, sidecar_path, m1, stage="prefill")
        assert rc == 1
        assert not out.exists()

    def test_duplicate_stage_registration_rejected(self, tmp_path):
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["provenance"]["staged_profiles"].append(
            dict(sidecar["provenance"]["staged_profiles"][1]))
        sidecar_path.write_text(json.dumps(sidecar))
        m1 = _stage_binding_m1(tmp_path, "m1_prefill.json", 10_661_972)
        rc, out = self._run(tmp_path, sidecar_path, m1, stage="prefill")
        assert rc == 1
        assert not out.exists()

    def test_stage_binding_missing_digest_rejected(self, tmp_path):
        # 登记了该档但没有 sha256：同源性不可核验，等同放行不允许。
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        sidecar["provenance"]["staged_profiles"][1]["profile_json"].pop(
            "sha256")
        sidecar_path.write_text(json.dumps(sidecar))
        m1 = _stage_binding_m1(tmp_path, "m1_prefill.json", 10_661_972)
        rc, out = self._run(tmp_path, sidecar_path, m1, stage="prefill")
        assert rc == 1
        assert not out.exists()

    def test_historical_single_stage_top_level_fallback(self, tmp_path):
        # 历史单档（无 staged_profiles）：顶层 provenance 绑定同源 M1，
        # 显式回退路径合法——兼容不得被误伤。
        rc, out = self._run(tmp_path, _sidecar(tmp_path), _m1(tmp_path),
                            stage="decode")
        assert rc == 0
        assert out.exists()

    def test_dual_stage_each_stage_legal(self, tmp_path):
        # 合法双档两方向都可对照：各档登记各自的同源 M1。
        import hashlib
        sidecar_path = _dual_stage_sidecar(tmp_path)
        sidecar = json.loads(sidecar_path.read_text())
        m1_decode = _stage_binding_m1(tmp_path, "m1_decode.json", 6_000)
        m1_prefill = _stage_binding_m1(tmp_path, "m1_prefill.json", 60_000)
        for entry, m1 in zip(
                sidecar["provenance"]["staged_profiles"],
                (m1_decode, m1_prefill)):
            entry["profile_json"] = {
                "path": str(m1),
                "sha256": hashlib.sha256(m1.read_bytes()).hexdigest()}
        sidecar_path.write_text(json.dumps(sidecar))
        rc_decode, _ = self._run(tmp_path, sidecar_path, m1_decode,
                                 stage="decode")
        rc_prefill, out_prefill = self._run(tmp_path, sidecar_path,
                                            m1_prefill, stage="prefill")
        assert rc_decode == 0 and rc_prefill == 0
        assert "守恒核对（prefill 档）" in out_prefill.read_text()

"""档位单轨化守卫：placement 三档取值全仓只认小写、集合只有一份定义。

契约真源在 `contracts/pim_tensor_spec.py`（R1，design-naming-deadcode-20261203
§4.1）。大写字面量一旦回潮，粘合层的 `.lower()` 就会被再次写出来。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

_ROOT = Path(__file__).parent.parent
_PROD_DIRS = ("contracts", "graph", "comm", "memory", "runtime", "backend",
              "genesim_bridge", "gml_bridge", "opcompiler_bridge", "scripts")
_UPPER_KINDS = ("Shard", "Replicate", "Partial")


def test_placement_kind_lowercase_only() -> None:
    """生产九包与 scripts 不得再出现大写档位字面量。"""
    offenders = []
    for d in _PROD_DIRS:
        for path in sorted((_ROOT / d).rglob("*.py")):
            for lineno, line in enumerate(
                    path.read_text(encoding="utf-8").splitlines(), 1):
                for word in _UPPER_KINDS:
                    if f'"{word}"' in line:
                        offenders.append(f"{path.relative_to(_ROOT)}:{lineno}")
    assert offenders == [], f"出现大写档位字面量: {offenders}"


def test_placement_kinds_single_source() -> None:
    """档位集合只有 pim_tensor_spec 一份定义，op_contract 是引用。"""
    from contracts import op_contract, pim_tensor_spec

    assert op_contract.PLACEMENT_KINDS is pim_tensor_spec.PLACEMENT_KINDS
    assert op_contract.PARTIAL_REDUCES is pim_tensor_spec.PARTIAL_REDUCES


def test_executor_concurrency_naming() -> None:
    """执行链并发语义一名一义（R2）：旧名清零，结构字段钉死。

    `slot_index`（窗口号）与 `max_windows`（窗口数别名）清零；
    `parallel_slots` 局部遮蔽只在 compile.py 清零——executor.run_one_step
    的同名形参是并发宽覆盖旋钮，语义不同，保留。
    """
    import dataclasses
    import inspect

    from contracts.op_contract import OpCompileRequest
    from runtime.executor import KVBlockTable, RequestSlot, step_wave_batched

    for d in (*_PROD_DIRS, "tests"):
        for path in (_ROOT / d).rglob("*.py"):
            if path.name == "test_naming_guards.py":
                continue
            text = path.read_text(encoding="utf-8")
            # from_fx 的 slot_index 是 GML 输出缓冲槽编号（input_buffer_%d），
            # 不是执行窗口号，豁免。
            if "slot_index" in text and path.name != "from_fx.py":
                raise AssertionError(f"{path} 仍有窗口号旧名 slot_index")
            assert not re.search(r"\bmax_windows\b", text), (
                f"{path} 仍有窗口数别名 max_windows")
    compile_text = (_ROOT / "runtime" / "compile.py").read_text(encoding="utf-8")
    assert not re.search(r"\bparallel_slots\b", compile_text), (
        "runtime/compile.py 仍有局部别名 parallel_slots")

    assert "requests" in inspect.signature(step_wave_batched).parameters, (
        "step_wave_batched 收摊平集合，形参应叫 requests")
    assert "computed_len" in inspect.signature(RequestSlot.reset).parameters, (
        "reset 的已算长度形参应叫 computed_len，与 vLLM 的 computed 区分")
    table = KVBlockTable()
    assert hasattr(table, "block_ids") and not hasattr(table, "slots"), (
        "KVBlockTable 的物理块号字段应叫 block_ids")
    fields = {f.name for f in dataclasses.fields(OpCompileRequest)}
    assert "kv_slot_tokens" in fields and "slot_tokens" not in fields, (
        "每槽 token 数字段应叫 kv_slot_tokens")


def test_kv_slot_tokens_kwarg_naming() -> None:
    """构造点门禁（R2）：KV 几何 kwarg/键名只认 kv_slot_tokens=。

    `slot_tokens=` 形式（构造 kwarg、dict 键、错误消息文本）清零，
    防止字段改名后再漏掉构造点这类调用方。豁免项：bench_sched_sim.py
    的 SimConfig（调度仿真自有配置面，K2）；ir_cost.py 局部名跟随
    pimir 属性文本（K3）；test_opcompiler_ops.py / test_three_path_
    generation.py 内合法保留 paged_attn 内核参数面与参考实现的
    slot_tokens= kwarg（K1），OpCompileRequest 构造点已改齐
    kv_slot_tokens=。
    """
    pattern = re.compile(r"(?<!kv_)slot_tokens\s*=")
    exempt = {
        "bench_sched_sim.py",      # K2
        "ir_cost.py",              # K3
        "test_opcompiler_ops.py",  # K1
        "test_three_path_generation.py",  # K1
        "test_naming_guards.py",   # 本文件 docstring 与正则字面量
    }
    offenders = []
    for d in (*_PROD_DIRS, "tests"):
        for path in (_ROOT / d).rglob("*.py"):
            if path.name in exempt:
                continue
            text = path.read_text(encoding="utf-8")
            if pattern.search(text):
                offenders.append(str(path.relative_to(_ROOT)))
    assert offenders == [], f"仍有 slot_tokens= 构造/键名残留: {offenders}"


def test_kernel_chain_naming() -> None:
    """内核链命名（R2 U3）：kernels.py 注意力/KV 段一名一义。

    owner 是 DPU 编号旧名；slot_tokens 是每槽 token 数旧名；
    n_tokens 在 `_iter_kv_blocks` 里接的是历史总长度，统一叫 hist_len
    （设计行原写 hist_len→num_tokens，实施核实与形参 num_tokens 撞名，
    见实施文档偏差说明）。
    """
    text = (_ROOT / "runtime" / "kernels.py").read_text(encoding="utf-8")
    assert not re.search(r"\bowner\b", text), (
        "runtime/kernels.py 仍有 DPU 编号旧名 owner")
    assert not re.search(r"\bslot_tokens\b", text), (
        "runtime/kernels.py 仍有每槽 token 数旧名 slot_tokens")
    assert not re.search(r"\bn_tokens\b", text), (
        "runtime/kernels.py 仍有历史长度旧名 n_tokens（应为 hist_len）")


def test_export_chain_naming() -> None:
    """导出链命名与撞名消除（R3 U4）：kind 三义复合化、同名异型专名化。"""
    import dataclasses
    import inspect

    from genesim_bridge.cost_extractor import export_costs_to_genesim
    from opcompiler_bridge.oplevel_emitter import EmittedOp
    from opcompiler_bridge.oplevel_kernel import eltwise_kernel
    from opcompiler_bridge.phase_plan import Phase

    emitted = {f.name for f in dataclasses.fields(EmittedOp)}
    assert "category" in emitted and "kind" not in emitted, (
        "EmittedOp 的算子大类字段应叫 category")
    phase = {f.name for f in dataclasses.fields(Phase)}
    assert "phase_kind" in phase and "kind" not in phase, (
        "相位的语义字段应叫 phase_kind")
    params = inspect.signature(eltwise_kernel).parameters
    assert "variant" in params and "kind" not in params, (
        "eltwise_kernel 的运算变体形参应叫 variant")
    from contracts.op_contract import OpCompileRequest
    req_fields = {f.name for f in dataclasses.fields(OpCompileRequest)}
    assert "variant" in req_fields and "kind" not in req_fields, (
        "OpCompileRequest 的运算变体字段应叫 variant（裸 kind 与 placement "
        "档位义的 DpuShard.kind 构成同包同名多义）")
    driver_text = (_ROOT / "opcompiler_bridge" / "driver.py").read_text(
        encoding="utf-8")
    assert "request.kind" not in driver_text, (
        "driver.py 仍读 request.kind，运算变体应经 request.variant")
    cost_sig = inspect.signature(export_costs_to_genesim).parameters
    assert "cost_ext_path" in cost_sig and "sidecar_path" not in cost_sig, (
        "export_costs_to_genesim 的成本附件形参应叫 cost_ext_path")
    assert "placement_file" in cost_sig and "placement_sidecar" not in cost_sig, (
        "export_costs_to_genesim 的 placement 形参应叫 placement_file")

    emit_text = (_ROOT / "opcompiler_bridge" / "oplevel_emitter.py").read_text(
        encoding="utf-8")
    assert not re.search(r"\b_shape_of\b", emit_text), (
        "oplevel_emitter.py 的取形状函数应叫 _node_shape_of，让 from_fx 的"
        " _shape_of 独占此名")
    place_text = (_ROOT / "genesim_bridge" / "placement_export.py").read_text(
        encoding="utf-8")
    assert not re.search(r"\b_export_seq_len\b", place_text), (
        "placement_export.py 的边序列长度判断应叫 _edge_export_seq_len")


def test_scripts_config_naming() -> None:
    """脚本配置命名（R3b U5）：config 双义按所指改名，cfg 别名清零。

    HF 模型配置叫 hf_config（SimpleNamespace 包装叫 model_cfg）、
    仿真 yaml 叫 sim_yaml、仿真配置文件名叫 sim_config_name。
    """
    full_text = (_ROOT / "scripts" / "run_full_pipeline.py").read_text(
        encoding="utf-8")
    for path in ("run_full_pipeline.py", "export_pp_placement.py",
                 "stress_genesim_multi_batch.py"):
        text = (_ROOT / "scripts" / path).read_text(encoding="utf-8")
        assert not re.search(r"\bcfg\b", text), f"scripts/{path} 仍有别名 cfg"
    assert not re.search(r"config = yaml\.safe_load", full_text), (
        "run_full_pipeline.py 的仿真 yaml 应叫 sim_yaml")
    assert not re.search(r"config = arch\.sim_config\.format", full_text), (
        "run_full_pipeline.py 的仿真配置文件名应叫 sim_config_name")
    assert not re.search(
        r'(?<![A-Za-z_])config = json\.loads\(\(Path\(model_dir\) / "config\.json"\)',
        full_text), (
        "run_full_pipeline.py 的 HF 配置 dict 应叫 hf_config")


def _prod_and_test_text() -> list[tuple[str, str]]:
    out = []
    for d in (*_PROD_DIRS, "tests"):
        for path in (_ROOT / d).rglob("*.py"):
            if path.name == "test_naming_guards.py":
                continue
            # 原环境编排线的整仓副本（拆双入口并入）：内部沿用原环境命名，
            # 退役符号门禁只守护本副本主链，不审计该副本。
            if path.name == "run_full_pipeline_ceva.py":
                continue
            out.append((str(path.relative_to(_ROOT)),
                        path.read_text(encoding="utf-8")))
    return out


def test_dead_code_gone() -> None:
    """死代码删除门禁（R4 U6）：清单符号不得回潮。"""
    texts = _prod_and_test_text()
    for sym in ("_moe_layer_of", "LUT_ENTRY_DTYPE"):
        hits = [n for n, t in texts if re.search(rf"\b{sym}\b", t)]
        assert not hits, f"{sym} 仍存在: {hits}"
    for path, sym in (
        ("backend/hal_numpy.py", "def register_plan"),
        ("backend/hal_numpy.py", "self._plan"),
        ("backend/hal_numpy.py", "def wram_ptr"),
        ("contracts/gml_lut.py", "def synth_exp"),
        ("contracts/gml_lut.py", "def eval_lut"),
        ("contracts/partition_plan.py", "def clusters_of_stage"),
        ("scripts/profile_execution.py", "def overlap_matrix"),
        ("opcompiler_bridge/phase_source.py", "def phase_count"),
    ):
        text = (_ROOT / path).read_text(encoding="utf-8")
        assert sym not in text, f"{path} 仍有 {sym}"
    env_text = (_ROOT / "genesim_bridge" / "env.py").read_text(encoding="utf-8")
    assert "def prepare_triton_env(pim" not in env_text, (
        "prepare_triton_env 的死参数 pim 应删除")
    refine_text = (_ROOT / "scripts" / "refine_ir_with_flagtree.py").read_text(
        encoding="utf-8")
    assert "pim=args" not in refine_text, (
        "refine_ir_with_flagtree.py 的死实参 pim=args 应删除")


def test_r5_deletions_gone() -> None:
    """仅测试引用与被取代符号删除门禁（R5 U7）。

    覆盖 §4.5 删除类全清单、ctx 必传化连带删除（bind_inputs/reset_events/
    全局绑定字段族/dma 分支）、contracts 三预留字段，以及删除后断链的
    synth_decaying（其全部调用方在本单元删除，留尸体违反删优于加）。
    unified_ir 三入口与 phase_plan 三访问器有同名异物（如 test_moe_ep 的
    局部 spec_of），按文件定点断言。
    """
    texts = _prod_and_test_text()
    repo_wide = (
        "write_identity_lut", "write_activation_zero_point",
        "_rewrite_seq_axis", "synth_silu", "synth_reciprocal",
        "decode_reciprocal", "synth_decaying", "lut_placeholder",
        "count_mnemonics", "unpack_fp16_from_high_half",
        "field_families_by_op", "HostStarCostModel", "plan_cost",
        "CommCost", "decode_mask", "stage_of_dpu", "layers_of_dpu",
        "llama_shard_config", "address_waits", "address_wait_gaps",
        "limited_config", "available_windows", "export_llama2",
        "export_graph", "bind_inputs", "reset_events",
        "qwen3_8b_model_dir", "gml_reference_dir", "gml_ours_graph",
        "pinned_dpu_id", "dst_ready_after",
    )
    for sym in repo_wide:
        hits = [n for n, t in texts if re.search(rf"\b{sym}\b", t)]
        assert not hits, f"{sym} 仍存在: {hits}"
    hal_text = (_ROOT / "backend" / "hal_numpy.py").read_text(encoding="utf-8")
    assert '"dma_in"' not in hal_text and '"dma_out"' not in hal_text, (
        "hal_numpy.py 仍有 dma_in/dma_out 分支")
    for rel in ("contracts/exec_plan.py", "scripts/profile_execution.py"):
        dm_text = (_ROOT / rel).read_text(encoding="utf-8")
        assert '"dma_in"' not in dm_text and '"dma_out"' not in dm_text, (
            f"{rel} 仍登记已无发射方的 dma 命令类型（发射分支 U7 已删）")
    pwla_text = (_ROOT / "contracts" / "pwla.py").read_text(encoding="utf-8")
    assert "activation_mode" not in pwla_text, (
        "pwla.py 仍有无读取方的预留字段 activation_mode")
    unified = (_ROOT / "contracts" / "unified_ir.py").read_text(encoding="utf-8")
    for d in ("def meta_keys_of", "def dimensions_of", "def spec_of"):
        assert d not in unified, f"unified_ir.py 仍有 {d}"
    pp_text = (_ROOT / "opcompiler_bridge" / "phase_plan.py").read_text(
        encoding="utf-8")
    for d in ("def flp", "def units", "def kinds"):
        assert d not in pp_text, f"phase_plan.py 仍有 {d}"


def test_r6_duplicates_gone() -> None:
    """重复骨架合并门禁（R6 U8）：复制品定义不得回潮，宿主必须存在。"""
    executor_text = (_ROOT / "runtime" / "executor.py").read_text(encoding="utf-8")
    assert "def _prefill_plan" not in executor_text, (
        "executor.py 的 _prefill_plan 复制品应删除，统一走 _window_plan")
    assert "def _blocks_for" not in executor_text, (
        "executor.py 的 ceil-div 应改用 memory/kv_layout.py 的宿主")
    sched_text = (_ROOT / "runtime" / "sched_sim.py").read_text(encoding="utf-8")
    assert "def _blocks(" not in sched_text, (
        "sched_sim.py 的 ceil-div 应改用 memory/kv_layout.py 的宿主")
    kv_text = (_ROOT / "memory" / "kv_layout.py").read_text(encoding="utf-8")
    assert "def blocks_for" in kv_text, "kv_layout.py 缺 ceil-div 宿主 blocks_for"
    kernels_text = (_ROOT / "runtime" / "kernels.py").read_text(encoding="utf-8")
    assert kernels_text.count('fn = _compiled_view("transpose"') <= 1, (
        "transpose 双胞胎体应合并进公共函数，编内核调用只留一份")
    assert "def _compiled_kernel(" in kernels_text, (
        "kernels.py 缺 _compiled_kernel 骨架宿主")
    verify_text = (_ROOT / "scripts" / "verify_gml_artifact.py").read_text(
        encoding="utf-8")
    assert "def _element_count" not in verify_text, (
        "verify_gml_artifact.py 应改用 gml_bridge/export.py 的 _element_count")
    driver_text = (_ROOT / "opcompiler_bridge" / "driver.py").read_text(
        encoding="utf-8")
    assert "def triton_opt_path" in driver_text, (
        "triton_opt_path 唯一定义应在 driver.py（吃 OPCOMPILER_TRITON_OPT 覆盖）")
    phase_text = (_ROOT / "opcompiler_bridge" / "phase_source.py").read_text(
        encoding="utf-8")
    assert "def _run_passes" not in phase_text, (
        "phase_source.py 的 _run_passes 应改用 driver.py 版")
    assert "def triton_opt_path" not in phase_text, (
        "phase_source.py 不应再有自己的 triton_opt_path（不吃覆盖的旧口径）")
    epg_text = (_ROOT / "runtime" / "exec_plan_gen.py").read_text(encoding="utf-8")
    assert "bound_shape_tokens" not in epg_text, (
        "_shape_env_of 的 token 回退分支在 ctx 链删除后已死，应收缩")
    moe_text = (_ROOT / "graph" / "moe_exact.py").read_text(encoding="utf-8")
    assert "def layer_of_weight" in moe_text, "moe_exact.py 缺层号解析助手"
    assert "def expert_of_weight" in moe_text, "moe_exact.py 缺专家号解析助手"
    pipeline_text = (_ROOT / "scripts" / "run_full_pipeline.py").read_text(
        encoding="utf-8")
    for helper in ("def tiny_llama_dir(", "def vllm_llm_kwargs(",
                   "def synthetic_trace_command("):
        assert helper in pipeline_text, f"run_full_pipeline.py 缺样板助手 {helper}"
    ceva_text = (_ROOT / "gml_bridge" / "ceva.py").read_text(encoding="utf-8")
    assert "def _sha256" not in ceva_text, (
        "ceva.py 的文件哈希应改用 placement_export 的 file_sha256")
    assert "from genesim_bridge.placement_export import file_sha256" in ceva_text, (
        "ceva.py 应 import 统一的 file_sha256")
    assert "from genesim_bridge.placement_export import file_sha256" in pipeline_text, (
        "run_full_pipeline.py 的路径哈希应改用 file_sha256")
    for rel, banned in (
        ("scripts/bench_vllm_scheduling.py",
         ("def _model_dir(", "LlamaForCausalLM", "distributed_executor_backend")),
        ("scripts/bench_policy_replay.py",
         ("def _model_dir(", "LlamaForCausalLM", "distributed_executor_backend")),
        ("scripts/profile_execution.py",
         ("def _tiny_model_dir(", "distributed_executor_backend")),
        ("scripts/stress_genesim_multi_batch.py", ("--avg_input_len",)),
    ):
        text = (_ROOT / rel).read_text(encoding="utf-8")
        for needle in banned:
            assert needle not in text, f"{rel} 仍有样板 {needle}，应改 import"

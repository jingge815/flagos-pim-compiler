"""硬件画像的单一真源：单位换算、DPU 上限与摘要口径。"""

import json
import sys
from pathlib import Path

import pytest

from contracts.hardware_profile import (
    HardwareProfile,
    build_profile,
    load_profile,
    profile_files,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = REPO_ROOT / "contracts" / "profiles"


def test_ceva_decimal_bytes_convert_to_gib_at_the_boundary():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    assert profile.cluster_memory_bytes == 8_000_000_000
    assert profile.cluster_capacity_gib == pytest.approx(7.450580596923828)
    # 十进制 8 GB 不是 8 GiB，两者不能混写。
    assert profile.cluster_capacity_gib != 8.0


def test_generic_profile_uses_binary_gib_capacity():
    profile = load_profile(PROFILE_DIR / "generic.json")
    assert profile.cluster_memory_bytes == 8 * 2**30
    assert profile.cluster_capacity_gib == 8.0
    # 每簇 16 个 TensorPU 时单 PU 容量按整簇预算均分。
    assert profile.tensor_pu_memory_bytes == (8 * 2**30) // 16


def test_ceva_64core_accepts_eight_dpus_and_rejects_sixty_five():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    assert profile.total_clusters == 64
    assert profile.validate_dpus(8) == 8
    with pytest.raises(ValueError, match="超过物理簇数"):
        profile.validate_dpus(65)


def test_generic_single_tensor_pu_capacity_rejects_oversized_need():
    profile = load_profile(PROFILE_DIR / "generic.json")
    assert profile.tensor_pu_memory_bytes == (8 * 2**30) // 16
    profile.validate_tensor_pu_bytes(profile.tensor_pu_memory_bytes)
    with pytest.raises(ValueError, match="超过单个 TensorPU 容量"):
        profile.validate_tensor_pu_bytes(profile.tensor_pu_memory_bytes + 1)


def test_zone_cycle_factor_reuses_genesim_encoding_rules():
    """区间倍率必须满足 GeneSim 的 12 位编码约束，不能只查非负有限。"""
    profile = load_profile(PROFILE_DIR / "generic.json")
    accepted = build_profile(
        profile.to_json(),
        overrides={"zone_cycle_factors": {
            "weight": 1.5, "kv": 2.0, "activation": 1.0}})
    assert accepted.zone_cycle_factors["weight"] == 1.5
    with pytest.raises(ValueError, match="0.5 的整数倍"):
        build_profile(
            profile.to_json(),
            overrides={"zone_cycle_factors": {
                "weight": 0.2, "kv": 1.0, "activation": 1.0}})
    with pytest.raises(ValueError, match="区间倍率"):
        build_profile(
            profile.to_json(),
            overrides={"zone_cycle_factors": {"weight": 1.0}})


def test_budget_and_compile_config_share_one_source():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    hw = profile.to_pim_hardware_config(num_dpus=8, num_tasklets=4)
    budget = profile.to_hw_budget()
    assert hw.mram_bytes_per_dpu == budget.mram_bytes
    assert hw.dma_align == budget.align
    assert hw.wram_bytes_per_dpu == profile.wram_bytes_per_dpu
    assert hw.num_dpus == 8
    assert hw.num_tasklets == 4
    assert budget.sys_reserve_bytes == profile.sys_reserve_bytes


def test_compile_digest_ignores_clock_but_full_digest_tracks_it():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    faster = build_profile(
        profile.to_json(),
        overrides={"clock_period_ns": 0.5, "cycle_costs": {**profile.cycle_costs, "MAC": 2}},
    )
    assert faster.compile_profile_sha256() == profile.compile_profile_sha256()
    assert faster.profile_sha256() != profile.profile_sha256()
    assert faster.to_pim_hardware_config(8, 4) == profile.to_pim_hardware_config(8, 4)


def test_kv_bits_change_updates_compile_digest():
    """KV 部署位宽决定 KV 布局与执行计划，换了必须重编。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    assert profile.kv_bits == 8
    wide = build_profile(
        profile.to_json(),
        overrides={"ceva": {**profile.ceva.to_json(), "kv_bits": 16}},
    )
    assert wide.compile_profile_sha256() != profile.compile_profile_sha256()


def test_capacity_change_updates_compile_digest():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    smaller = build_profile(
        profile.to_json(),
        overrides={"cluster_memory_bytes": 7_000_000_000},
    )
    assert smaller.compile_profile_sha256() != profile.compile_profile_sha256()


def test_ceva_constraints_reject_wrong_shape(tmp_path):
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    raw = profile.to_json()
    raw["clusters_per_device"] = 32
    path = tmp_path / "bad_ceva.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="CEVA"):
        load_profile(path)


def test_ceva_machine_shape_whitelist(tmp_path):
    """DIMM 即设备：物理形状合法，2×32 等非物理形状与小图专用形状默认被拒。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    for devices, clusters in ((8, 8), (4, 16), (1, 64), (1, 128), (4, 8)):
        raw = profile.to_json()
        raw["num_pim_devices"] = devices
        raw["clusters_per_device"] = clusters
        shaped = build_profile(raw)
        assert shaped.total_clusters == devices * clusters
    for devices, clusters in ((2, 32), (1, 2), (2, 2)):
        raw = profile.to_json()
        raw["num_pim_devices"] = devices
        raw["clusters_per_device"] = clusters
        path = tmp_path / f"bad_shape_{devices}x{clusters}.json"
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="1x1/1x64/1x128/8x8/4x16/4x8"):
            load_profile(path)


def test_test_only_machine_shapes_require_explicit_switch(tmp_path):
    """小图 2/4 核形状只有档案显式声明测试开关时才允许，且随 JSON 往返。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    for devices, clusters in ((1, 2), (2, 2)):
        raw = profile.to_json()
        raw["num_pim_devices"] = devices
        raw["clusters_per_device"] = clusters
        with pytest.raises(ValueError):
            build_profile(raw)
        raw["test_machine_shapes"] = True
        shaped = build_profile(raw)
        assert shaped.test_machine_shapes is True
        assert shaped.total_clusters == devices * clusters
        assert shaped.to_json()["test_machine_shapes"] is True
        assert shaped.genesim_overrides()["system"]["test_machine_shapes"] is True
    path = tmp_path / "test_shape.json"
    raw = profile.to_json()
    raw.update(num_pim_devices=1, clusters_per_device=2,
               test_machine_shapes=True)
    path.write_text(json.dumps(raw))
    assert load_profile(path).clusters_per_device == 2
    raw["test_machine_shapes"] = "yes"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="test_machine_shapes"):
        load_profile(path)


@pytest.mark.parametrize("tier", ["4e", "1e"])
def test_ceva_profile_and_genesim_conf_stay_synchronized(tier):
    """画像 genesim_overrides 投影与 genesim 基配置关键字段同源（4e/1e 双档）。"""
    import yaml

    from genesim_bridge.paths import genesim_root

    name = f"ceva_64core_{tier}"
    profile = load_profile(PROFILE_DIR / f"{name}.json")
    conf = yaml.safe_load(
        (genesim_root() / "conf" / f"{name}.yaml").read_text())
    overrides = profile.genesim_overrides()
    assert conf["system"]["num_pim_devices"] == profile.num_pim_devices
    assert conf["pim"]["clusters_per_device"] == profile.clusters_per_device
    assert conf["pim"]["clock_period_ns"] == profile.clock_period_ns
    assert conf["pim"]["tensor_pu_config"]["multipliers"] == profile.multipliers
    assert conf["pim"]["pim_trace_cycle_costs"] == dict(profile.cycle_costs)
    # 链路经真实消费者 CommLink.from_dict 实例化后比较全部语义字段
    # （round04 问题3）：测试不再自行补默认值——conf 省略布尔键时
    # from_dict 补 True，与画像的半双工语义不一致当场暴露。主仓自身
    # 也有 backend 包，按文件路径加载 genesim 的 comm_lib 避免同名冲突。
    import importlib.util
    genesim_src = str(genesim_root() / "src")
    if genesim_src not in sys.path:
        sys.path.insert(0, genesim_src)
    spec = importlib.util.spec_from_file_location(
        "_genesim_comm_lib", genesim_root() / "src" / "backend" / "comm_lib.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CommLink = module.CommLink
    conf_links = [CommLink.from_dict(link)
                  for link in conf["comm_config"]["links"]]
    profile_links = [CommLink.from_dict(link)
                     for link in overrides["comm_config"]["links"]]
    assert conf_links == profile_links
    assert all(not link.is_full_duplex for link in conf_links)
    assert conf["cpu_model"] == dict(profile.cpu_model)


# 编译点相关的四个来源键：主频统一后证据里只能写 750 MHz 与 121.5 GB/s。
_COMPILE_POINT_KEYS = ("pim.clock_period_ns", "vendor_phase_scaling",
                       "vendor_phase.frequency_mhz",
                       "vendor_phase.weight_bit_count")


@pytest.mark.parametrize("name", [
    "ceva_64core_4e", "ceva_128core_4e", "ceva_32core_4e", "ceva_64core_1e"])
def test_ceva_evidence_follows_the_750mhz_compile_point(name):
    """主频统一到 750 MHz 后，证据不再把 1250 MHz、202.5 GB/s 写成编译点。"""
    sources = json.loads(
        (PROFILE_DIR / f"{name}.json").read_text())["parameter_sources"]
    for key in _COMPILE_POINT_KEYS:
        entry = sources.get(key)
        if entry is None:
            # 1e 分析路径没有 vendor_phase 逐项来源。
            assert name.endswith("1e") and key.startswith("vendor_phase.")
            continue
        text = entry["evidence"] + entry.get("status", "")
        stale = [word for word in ("1250", "202.5", "两口径") if word in text]
        assert not stale, (key, stale)
    assert "121.5" in sources["vendor_phase_scaling"]["evidence"]
    assert "750 MHz" in sources["pim.clock_period_ns"]["evidence"]


@pytest.mark.parametrize("tier", ["4e", "1e"])
def test_genesim_conf_mirrors_the_compile_point_evidence(tier):
    """genesim 基配置 ceva.parameter_sources 的编译点四项与画像逐字一致。"""
    import yaml

    from genesim_bridge.paths import genesim_root

    sources = json.loads(
        (PROFILE_DIR / f"ceva_64core_{tier}.json").read_text())["parameter_sources"]
    conf = yaml.safe_load(
        (genesim_root() / "conf" / f"ceva_64core_{tier}.yaml").read_text()
    )["ceva"]["parameter_sources"]
    fields = ("origin", "evidence", "unit", "scope", "status")
    for key in _COMPILE_POINT_KEYS:
        # vendor_phase_scaling 的证据只在画像里，基配置用注释指回画像。
        if key in sources and key in conf:
            assert {f: conf[key].get(f) for f in fields} == \
                {f: sources[key].get(f) for f in fields}, key


# 设备对齐系数的两个来源键：证据必须指向 750 MHz 设备运行的计数文件，形状是 int8。
_DEVICE_FACTOR_KEYS = ("vendor_phase.device_factor_decode",
                       "vendor_phase.device_factor_prefill")
_DEVICE_RUN = "runs/t7_750_dev_kv1024/run/performance_counters.txt"


def _device_factor_problems(sources: dict) -> list:
    """设备系数证据里的陈旧写法：还写 float16，或不指向 750 MHz 的那次设备运行。"""
    problems = []
    for key in _DEVICE_FACTOR_KEYS:
        text = sources[key]["evidence"] + sources[key].get("status", "")
        if "float16" in text:
            problems.append(f"{key} 还写 float16")
        if _DEVICE_RUN not in text:
            problems.append(f"{key} 没有指向 {_DEVICE_RUN}")
    return problems


def test_device_factor_evidence_points_at_the_750mhz_device_run():
    """系数按 750 MHz 设备计数重推后，三份 4e 画像的证据不再引用旧运行的计数。"""
    for name in ("ceva_64core_4e", "ceva_128core_4e", "ceva_32core_4e"):
        sources = json.loads(
            (PROFILE_DIR / f"{name}.json").read_text())["parameter_sources"]
        assert not _device_factor_problems(sources), name


@pytest.mark.parametrize("tier", ["4e"])
def test_genesim_conf_mirrors_the_device_factor_evidence(tier):
    """genesim 基配置里设备系数两项的证据与画像逐字一致（1e 档案没有这两项）。"""
    import yaml

    from genesim_bridge.paths import genesim_root

    sources = json.loads(
        (PROFILE_DIR / f"ceva_64core_{tier}.json").read_text())["parameter_sources"]
    conf = yaml.safe_load(
        (genesim_root() / "conf" / f"ceva_64core_{tier}.yaml").read_text()
    )["ceva"]["parameter_sources"]
    fields = ("origin", "evidence", "unit", "scope", "status")
    for key in _DEVICE_FACTOR_KEYS:
        assert {f: conf[key].get(f) for f in fields} == \
            {f: sources[key].get(f) for f in fields}, key
    assert not _device_factor_problems(conf)


@pytest.mark.parametrize("tier", ["4e", "1e"])
def test_ceva_profile_host_pim_link_is_32gbs_customer_tier(tier):
    """HOST↔PIM 链路为查表邮政模型（111.png 左图单 DPU 拟合）。

    CPU→DPU 峰值 0.27 GB/s = 2.16 Gbit/s（8MB 锚点），DPU→CPU 峰值
    0.12 GB/s = 0.96 Gbit/s（8MB/32MB 饱和锚点）；两方向各 12 档锚点
    尺寸严格递增，标量为峰值语义（= 表最大锚点）。单位语义与证据链
    见 parameter_sources 的 comm_config.links 条目（2026-12-01 按用户
    指令改查表模型）。
    """
    profile = load_profile(PROFILE_DIR / f"ceva_64core_{tier}.json")
    links = {link.name: link for link in profile.links}
    for name, peak in (("HOST_to_PIM", 2.16), ("PIM_to_HOST", 0.96)):
        link = links[name]
        assert link.bandwidth_gbps == peak
        table = link.bandwidth_table
        assert table is not None and len(table) == 12
        sizes = [size for size, _ in table]
        assert sizes == sorted(sizes)
        assert sizes[0] == 8 and sizes[-1] == 32 * 1024 * 1024
        assert max(gbps for _, gbps in table) == peak


@pytest.mark.parametrize("name", [
    "ceva_64core_4e", "ceva_128core_4e", "ceva_32core_4e", "ceva_64core_1e"])
def test_ceva_communication_parameters_declare_origin(name):
    """通信参数都有来源登记，拓扑开关按甲方给定条件记为 customer。"""
    raw = json.loads((PROFILE_DIR / f"{name}.json").read_text())
    sources = raw["parameter_sources"]
    keys = [key for key in sources
            if key.startswith("comm_config")
            or key == "pim.inter_cluster_communication"]
    assert keys, name
    for key in keys:
        assert sources[key].get("origin"), (name, key)
    assert raw["inter_cluster_communication"] == "host_relay", name
    switch = sources["pim.inter_cluster_communication"]
    assert switch["origin"] == "customer", (name, switch)


@pytest.mark.parametrize("name", [
    "ceva_64core_4e", "ceva_128core_4e", "ceva_32core_4e", "ceva_64core_1e"])
def test_ceva_link_sources_cite_upmem_cross_architecture(name):
    """HOST↔SMPU 链路来源写明厂商单 SMPU 实测与 UPMEM 论文跨架构参考。"""
    import yaml

    from genesim_bridge.paths import genesim_root

    raw = json.loads((PROFILE_DIR / f"{name}.json").read_text())
    evidence = raw["parameter_sources"]["comm_config.links"]["evidence"]
    assert "UPMEM" in evidence and "跨架构参考" in evidence, name
    conf_path = genesim_root() / "conf" / f"{name}.yaml"
    if conf_path.is_file():
        conf = yaml.safe_load(conf_path.read_text())
        conf_evidence = (
            conf["ceva"]["parameter_sources"]["comm_config.links"]["evidence"])
        assert conf_evidence == evidence, name


def test_unknown_field_is_rejected(tmp_path):
    raw = json.loads((PROFILE_DIR / "generic.json").read_text())
    raw["unexpected_knob"] = 1
    path = tmp_path / "unknown.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="未知字段"):
        load_profile(path)


def test_missing_profile_file_is_rejected():
    with pytest.raises(FileNotFoundError):
        load_profile(PROFILE_DIR / "does_not_exist.json")


def test_bool_is_not_an_int(tmp_path):
    raw = json.loads((PROFILE_DIR / "generic.json").read_text())
    raw["tile_size"] = True
    path = tmp_path / "bool.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="tile_size"):
        load_profile(path)


def test_profiles_exist_for_all_three_baselines():
    names = {path.stem for path in profile_files()}
    assert {"generic", "ceva_64core_4e", "ceva_128core_4e"} <= names


def test_profile_round_trips_and_copies_mappings():
    profile = load_profile(PROFILE_DIR / "generic.json")
    rebuilt = build_profile(profile.to_json())
    assert rebuilt == profile
    assert isinstance(rebuilt.cycle_costs, dict)
    # 加载出的映射是副本，改它不会污染原画像。
    rebuilt.cycle_costs["MAC"] = 999
    assert profile.cycle_costs["MAC"] != 999


def test_genesim_overrides_use_boundary_conversion():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    overrides = profile.genesim_overrides()
    assert overrides["pim"]["cluster_memory_capacity_gb"] == pytest.approx(
        profile.cluster_capacity_gib)
    assert overrides["pim"]["tensor_pu_config"]["multipliers"] == profile.multipliers
    assert overrides["comm_config"]["links"][0]["name"] == profile.links[0].name
    assert overrides["ceva"]["local_memory_bytes"] == profile.cluster_memory_bytes


def test_with_fields_normalizes_link_and_ceva_mappings():
    """扫描/交叉传 YAML 形态的字典时也走同一条构造校验。"""
    from contracts.hardware_profile import LinkSpec, load_profile

    path = REPO_ROOT / "contracts" / "profiles" / "ceva_64core_4e.json"
    profile = load_profile(path)
    raw_links = [link.to_json() for link in profile.links]
    raw_links[0]["bandwidth_gbps"] = profile.links[0].bandwidth_gbps * 2
    changed = profile.with_fields(links=raw_links)
    assert isinstance(changed.links[0], LinkSpec)
    assert changed.links[0].bandwidth_gbps == pytest.approx(
        profile.links[0].bandwidth_gbps * 2)
    # 改容量仍同步 CEVA 的同源视图。
    smaller = profile.with_fields(cluster_memory_bytes=7_000_000_000)
    assert smaller.ceva.local_memory_bytes == 7_000_000_000


# ---- 评审 round03：CEVA 链路正数契约 ----

def test_ceva_zero_bandwidth_link_is_rejected_before_compile():
    """GeneSim 的 CEVA 通信库拒绝零带宽；画像必须在同一契约上提前失败。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    links = [link.to_json() for link in profile.links]
    links[0]["bandwidth_gbps"] = 0.0
    with pytest.raises(ValueError, match="bandwidth_gbps"):
        profile.with_fields(links=links)


def test_generic_zero_bandwidth_link_keeps_legacy_behavior():
    """通用画像的零带宽表示不可用路由，不套用 CEVA 的正数限制。"""
    profile = load_profile(PROFILE_DIR / "generic.json")
    links = [link.to_json() for link in profile.links]
    links[0]["bandwidth_gbps"] = 0.0
    changed = profile.with_fields(links=links)
    assert changed.links[0].bandwidth_gbps == 0.0


# ---- 评审 round04：路由、链路语义标记与主机参数的前置契约 ----

def test_unknown_route_mode_is_rejected_before_compile():
    """未登记的跨核路由必须前置拒绝，不能留给运行期按默认模式处理。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    with pytest.raises(ValueError, match="inter_cluster_communication"):
        profile.with_fields(inter_cluster_communication="bogus")
    # 合法的 direct/host_relay 不能被误拒。
    assert profile.with_fields(
        inter_cluster_communication="host_relay"
    ).inter_cluster_communication == "host_relay"


def test_link_semantic_flags_must_be_real_booleans():
    """链路三个语义标记只认布尔值，字符串 'false' 不能被真值转换接受。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    for flag in ("is_full_duplex", "intra_cluster_only",
                 "inter_cluster_only"):
        links = [link.to_json() for link in profile.links]
        links[0][flag] = "false"
        with pytest.raises(ValueError, match=flag):
            profile.with_fields(links=links)


def test_link_endpoint_domains_follow_the_backend_capability():
    """通用画像允许 GPU 端点；CEVA 画像不允许 GPU 数据通路。"""
    generic = load_profile(PROFILE_DIR / "generic.json")
    assert any("GPU" in (link.src_domain, link.dst_domain)
               for link in generic.links)
    ceva = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    links = [link.to_json() for link in ceva.links]
    links[0]["src_domain"] = "GPU"
    with pytest.raises(ValueError, match="资源域"):
        ceva.with_fields(links=links)
    links = [link.to_json() for link in ceva.links]
    links[0]["src_domain"] = "OTHER"
    with pytest.raises(ValueError, match="资源域"):
        ceva.with_fields(links=links)


def test_ceva_host_parameters_must_be_strictly_positive():
    """CEVA 主机参数零值会让 GeneSim 拒绝，画像必须提前报同一错误。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    for key in ("base_latency_us", "peak_flops", "peak_bandwidth_gbs"):
        with pytest.raises(ValueError, match=key):
            profile.with_fields(cpu_model=dict(profile.cpu_model, **{key: 0.0}))
    # 通用画像的零值保持既有兼容行为。
    generic = load_profile(PROFILE_DIR / "generic.json")
    assert generic.with_fields(
        cpu_model=dict(generic.cpu_model, base_latency_us=0.0)
    ).cpu_model["base_latency_us"] == 0.0


def test_ceva_direct_route_requires_the_inter_cluster_link():
    """direct 路由必须有 PIM→PIM 链路，否则运行期会缺通道。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    links = [
        link.to_json() for link in profile.links
        if (link.src_domain, link.dst_domain) != ("PIM", "PIM")]
    with pytest.raises(ValueError, match="PIM→PIM"):
        profile.with_fields(
            inter_cluster_communication="direct", links=links)


# ---- 评审 round04：通用系统预留与仿真容量同源 ----

def test_generic_reserve_flows_into_effective_simulation_capacity():
    """通用画像的预留必须进入 GeneSim 生效配置并产生同一可用容量。"""
    from tune._genesim import _ensure_genesim_path

    _ensure_genesim_path()
    from config_loader import GeneSimConfig
    from pim.capacity import resolve_pim_capacity_limits

    from tune.steps import resolve_base_genesim_config

    profile = load_profile(PROFILE_DIR / "generic.json").with_fields(
        sys_reserve_bytes=1024)
    overrides = profile.genesim_overrides()
    assert overrides["pim"]["sys_reserve_bytes"] == 1024
    base = resolve_base_genesim_config(
        profile, PROFILE_DIR / "generic.json")
    effective = GeneSimConfig(str(base)).override(**overrides)
    limits = resolve_pim_capacity_limits(effective)
    budget = profile.to_hw_budget()
    assert limits["usable_bytes"] == budget.mram_bytes - budget.sys_reserve_bytes
    assert limits["tensor_pu_capacity_bytes"] == (
        budget.mram_bytes - budget.sys_reserve_bytes
    ) // profile.tensors_per_cluster
    # 编译态与仿真态读的是同一物理量与同一预留。
    assert budget.mram_bytes == limits["total_capacity_bytes"]


def test_ceva_reserve_keeps_both_views_consistent():
    """CEVA 的预留同时出现在 pim 与 ceva 视图，且数值一致。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    overrides = profile.genesim_overrides()
    assert overrides["pim"]["sys_reserve_bytes"] == profile.sys_reserve_bytes
    assert overrides["ceva"]["sys_reserve_bytes"] == profile.sys_reserve_bytes


# ---- 评审 round05：单 TensorPU 限额必须扣除系统预留 ----

def _simulation_tensor_pu_limit(profile, profile_path):
    from tune._genesim import _ensure_genesim_path

    _ensure_genesim_path()
    from config_loader import GeneSimConfig
    from pim.capacity import resolve_pim_capacity_limits

    from tune.steps import resolve_base_genesim_config

    base = resolve_base_genesim_config(profile, profile_path)
    effective = GeneSimConfig(str(base)).override(**profile.genesim_overrides())
    return resolve_pim_capacity_limits(effective)


@pytest.mark.parametrize(
    "name", ["generic.json", "ceva_64core_4e.json", "ceva_128core_4e.json"])
def test_tensor_pu_memory_bytes_is_derived_from_usable_capacity(name):
    """零/非零预留下，画像导出的单 PU 限额与 GeneSim 逐字节一致。"""
    for reserve in (0, 1024):
        profile = load_profile(PROFILE_DIR / name).with_fields(
            sys_reserve_bytes=reserve)
        expected = (profile.cluster_memory_bytes
                    - profile.sys_reserve_bytes) // profile.tensors_per_cluster
        assert profile.tensor_pu_memory_bytes == expected
        limits = _simulation_tensor_pu_limit(profile, PROFILE_DIR / name)
        assert profile.tensor_pu_memory_bytes == (
            limits["tensor_pu_capacity_bytes"])
        assert limits["usable_bytes"] == (
            profile.cluster_memory_bytes - reserve)


@pytest.mark.parametrize(
    "name", ["generic.json", "ceva_64core_4e.json"])
def test_tensor_pu_limit_boundary_rejects_legacy_physical_share(name):
    """单 PU 判据恰好到限额可过，超 1 B 与旧物理均分口径都必须拒绝。"""
    profile = load_profile(PROFILE_DIR / name).with_fields(
        sys_reserve_bytes=1024)
    limit = profile.tensor_pu_memory_bytes
    profile.validate_tensor_pu_bytes(limit)
    with pytest.raises(ValueError, match="TensorPU"):
        profile.validate_tensor_pu_bytes(limit + 1)
    legacy = profile.cluster_memory_bytes // profile.tensors_per_cluster
    assert legacy == limit + 1024 // profile.tensors_per_cluster
    if legacy > limit:
        with pytest.raises(ValueError, match="TensorPU"):
            profile.validate_tensor_pu_bytes(legacy)


def test_reserve_must_leave_a_positive_single_pu_capacity():
    """扣预留后单 PU 容量为零时必须在画像加载阶段拒绝。"""
    generic = load_profile(PROFILE_DIR / "generic.json")
    with pytest.raises(ValueError, match="单 TensorPU"):
        generic.with_fields(
            sys_reserve_bytes=generic.cluster_memory_bytes - 1)
    # 每簇 PU 数大于 1 时，剩余不足一个 PU 的份额同样拒绝。
    with pytest.raises(ValueError, match="单 TensorPU"):
        generic.with_fields(
            sys_reserve_bytes=generic.cluster_memory_bytes
            - generic.tensors_per_cluster + 1)


def test_to_pim_hardware_config_carries_the_optimization_switches():
    """编译请求的优化开关由画像派生入口显式传入，旧调用保持全开。"""
    from contracts.op_contract import PimOptimizations

    profile = load_profile(PROFILE_DIR / "generic.json")
    default = profile.to_pim_hardware_config(8, 4)
    assert default.optimizations == PimOptimizations()

    changed = profile.to_pim_hardware_config(
        8, 4, optimizations=PimOptimizations(cse=False, loop_tiling=False))
    assert changed.optimizations == PimOptimizations(
        cse=False, loop_tiling=False)


@pytest.mark.parametrize("key", ["MAC", "SCORE_MAC", "CONTEXT_MAC"])
def test_same_precision_compute_prices_equal_across_engine_tiers(key):
    """同精度下 1×32K 与 4×8K 总算力一致（round06 问题4）。

    固定硬件基准：1 个量产 32K Engine 等价临时版 4 个 8K Engine；两档
    画像同为 FP16 主线（bytes_per_element=2）、同 multipliers、同时钟，
    计算单价必须一致——旧 1e 画像按 INT8/FP16 网格混算折 4 倍周期，把
    等价硬件建模成四分之一算力。
    """
    p4 = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    p1 = load_profile(PROFILE_DIR / "ceva_64core_1e.json")
    assert p4.bytes_per_element == p1.bytes_per_element == 2
    assert p4.multipliers == p1.multipliers
    assert p4.clock_period_ns == p1.clock_period_ns
    assert p1.cycle_costs[key] == p4.cycle_costs[key]


def test_vendor_phase_scaling_defaults_to_absent():
    """2026-12-01 起基线画像常驻 800 GB/s 片内折算档（用户口径 0.8 TB/s+）：
    下发 scheduler 覆盖、to_json 往返，扫描点 with_fields 整段替换。"""
    for tier in ("4e", "1e"):
        profile = load_profile(PROFILE_DIR / f"ceva_64core_{tier}.json")
        assert profile.vendor_phase_scaling == {"ddr_bandwidth_gbs": 800.0}
        assert profile.to_json()["vendor_phase_scaling"] == {
            "ddr_bandwidth_gbs": 800.0}
        assert profile.genesim_overrides()["scheduler"] == {
            "vendor_phase_scaling": {"ddr_bandwidth_gbs": 800.0}}
        scaled = profile.with_fields(vendor_phase_scaling={"ddr_bandwidth_gbs": 24.0})
        assert scaled.genesim_overrides()["scheduler"][
            "vendor_phase_scaling"] == {"ddr_bandwidth_gbs": 24.0}


def test_vendor_phase_scaling_emits_scheduler_override():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    scaled = profile.with_fields(vendor_phase_scaling={"frequency_mhz": 500})
    assert scaled.genesim_overrides()["scheduler"] == {
        "vendor_phase_scaling": {"frequency_mhz": 500}}
    # 换算档只影响仿真：编译摘要不受影响，完整内容摘要随档变化。
    assert scaled.compile_profile_sha256() == profile.compile_profile_sha256()
    assert scaled.profile_sha256() != profile.profile_sha256()
    # with_fields 经 to_json 往返（扫描点派生同一路径）。
    assert build_profile(scaled.to_json()).vendor_phase_scaling == {
        "frequency_mhz": 500}


def test_vendor_phase_scaling_rejects_bad_values():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    with pytest.raises(ValueError, match="未知键"):
        profile.with_fields(vendor_phase_scaling={"mhz": 500})
    with pytest.raises(ValueError, match="frequency_mhz"):
        profile.with_fields(vendor_phase_scaling={"frequency_mhz": 0})
    with pytest.raises(ValueError, match="非空映射"):
        profile.with_fields(vendor_phase_scaling={})


def test_ceva_peak_derived_from_tdf():
    """TDF 的 32K INT8 / 8K FP16 是每 SMPU 总量，750 MHz 下派生四个峰值。"""
    for tier, engines, int8_per_engine, fp16_per_engine in (
            ("4e", 4, 8192, 2048), ("1e", 1, 32768, 8192)):
        profile = load_profile(PROFILE_DIR / f"ceva_64core_{tier}.json")
        assert profile.ceva.engines_per_core == engines
        assert profile.ceva.int8_macs_per_engine == int8_per_engine
        assert profile.ceva.fp16_macs_per_engine == fp16_per_engine
        assert profile.ceva.int8_macs_per_smpu == 32_768
        assert profile.ceva.fp16_macs_per_smpu == 8_192
        assert profile.fp16_peak_tflops == pytest.approx(12.288)
        assert profile.int8_peak_tops == pytest.approx(49.152)
        assert profile.int4_peak_tops == pytest.approx(196.608)
        assert profile.fp8_peak_tflops == pytest.approx(49.152)


def test_old_profile_without_new_fields_uses_defaults():
    """旧档案不带新字段时按 4e 的 TDF 默认值与 16 位激活/KV 加载。"""
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    raw = profile.to_json()
    for key in ("int8_macs_per_engine", "fp16_macs_per_engine",
                "on_die_bandwidth_gbs", "activation_bits", "kv_bits"):
        raw["ceva"].pop(key)
    loaded = build_profile(raw)
    assert loaded.ceva.int8_macs_per_engine == 8192
    assert loaded.ceva.fp16_macs_per_engine == 2048
    assert loaded.ceva.on_die_bandwidth_gbs == pytest.approx(800.0)
    assert loaded.ceva.activation_bits == 16
    assert loaded.ceva.kv_bits == 16
    assert loaded.fp16_peak_tflops == pytest.approx(12.288)


def test_invalid_activation_bits_rejected():
    profile = load_profile(PROFILE_DIR / "ceva_64core_4e.json")
    raw = profile.to_json()
    raw["ceva"]["activation_bits"] = 12
    with pytest.raises(ValueError, match="activation_bits"):
        build_profile(raw)


_SOURCE_ELEMENTS = (
    "厂商提供的单 SMPU 点对点实测曲线",
    "UPMEM",
    "跨架构参考",
    "12 档",
    "log-log",
    "100 纳秒",
    "半双工",
    "主机中转",
)


def _skill_baseline_paths():
    candidates = [
        Path.home() / ".claude" / "skills",
        Path("/data/user_data/jgfeng/.claude/skills"),
    ]
    for root in candidates:
        paths = [
            root / "ceva-perf-ana" / "references" / "smpu-hardware-baseline.md",
            root / "ceva-single-dpu-perf" / "references" /
            "smpu-hardware-baseline.md",
        ]
        if all(path.is_file() for path in paths):
            return paths
    return []


def test_link_source_description_consistent_across_profiles_and_skills():
    """档案、两份技能基准文件与新版瓶颈报告的链路来源要素一致。"""
    for name in ("ceva_64core_4e", "ceva_64core_1e",
                 "ceva_128core_4e", "ceva_32core_4e"):
        raw = json.loads((PROFILE_DIR / f"{name}.json").read_text())
        evidence = raw["parameter_sources"]["comm_config.links"]["evidence"]
        for token in _SOURCE_ELEMENTS:
            if token in ("主机中转", "半双工"):
                continue
            assert token in evidence, (name, token)
        assert raw["inter_cluster_communication"] == "host_relay"
        assert "100 纳秒" in evidence and "半双工" in evidence, name
        # 12 档锚点数值保持不变。
        links = {link["name"]: link for link in raw["links"]}
        assert [item["size_bytes"] for item in
                links["HOST_to_PIM"]["bandwidth_table"]] == [
            8, 32, 128, 512, 2048, 8192, 32768, 131072,
            524288, 2097152, 8388608, 33554432]
        assert [item["size_bytes"] for item in
                links["PIM_to_HOST"]["bandwidth_table"]] == [
            8, 32, 128, 512, 2048, 8192, 32768, 131072,
            524288, 2097152, 8388608, 33554432]

    skill_paths = _skill_baseline_paths()
    if not skill_paths:
        pytest.skip("当前环境缺少两个 CEVA 技能基准文件")
    for path in skill_paths:
        text = path.read_text()
        for token in _SOURCE_ELEMENTS:
            assert token in text, (path, token)

    reports = sorted(
        (REPO_ROOT / "docs").glob("面向CEVA的模拟器性能瓶颈分析报告-*.docx"))
    if not reports:
        pytest.skip("当前工作区缺少瓶颈报告 docx")
    latest = reports[-1]
    if "20261218" in latest.name and not any(
            "20261220" in path.name for path in reports):
        pytest.skip("20261218 瓶颈报告早于来源统一修复，待主流程更新到 20261220 版")
    import docx

    document = docx.Document(str(latest))
    paragraphs = "\n".join(para.text for para in document.paragraphs)
    body = "".join(paragraphs.split())
    for token in _SOURCE_ELEMENTS:
        assert "".join(token.split()) in body, (latest, token)
    source_table = next(
        (table for table in document.tables
         if table.rows and len(table.columns) >= 3
         and "来源" in table.rows[0].cells[2].text),
        None)
    assert source_table is not None
    checked = 0
    for row in source_table.rows[1:]:
        label = row.cells[0].text
        if "Host" in label and "SMPU" in label:
            source = "".join(row.cells[2].text.split())
            for token in ("UPMEM", "跨架构参考", "单 SMPU 点对点实测曲线"):
                assert "".join(token.split()) in source, (label, source)
            checked += 1
    assert checked >= 2, "表20前两行来源格未核对"

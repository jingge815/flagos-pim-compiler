"""规划每台 DPU 的权重、KV 和激活内存区域。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import prod

from torch.fx import Node

from contracts.dtypes import dtype_bytes, residency_bytes
from contracts.graph_meta import DEVICE_DPU, REDISTRIBUTE_META_KEY, SPEC_META_KEY
from contracts.op_contract import (
    DPU_DMA_ALIGN, DPU_MRAM_BYTES, DPU_SYS_RESERVE_BYTES,
    PIMHardwareConfig, default_hardware_config)
from contracts.pim_tensor_spec import RedistributeEdge
from memory.kv_layout import KVRegionSpec, align_up, build_kv_layout


@dataclass(frozen=True)
class HwBudget:
    """定义单台 DPU 的 MRAM 容量、对齐和系统预留。"""

    mram_bytes: int          # 单 DPU MRAM 总量（≤8GB）
    # DMA 对齐边界。必须与 `PIMHardwareConfig.dma_align` 取同一个值：这个数会被
    # 写进分片的 `align_bytes`，随命令下发给算子编译器，成为 `-pim-tile-to-budget`
    # 选分块时的**每块缓冲**对齐。给大了（如 1024）就凑不出整数倍的缓冲——
    # decode 的 M=1/K=32 分片一行只有 64 字节，分块搜索会直接失败。
    align: int
    sys_reserve_bytes: int    # 系统预留：kernel 二进制 + runtime 栈 + workspace 等非三区占用


def default_hw_budget() -> HwBudget:
    """站点容量契约对应的 HwBudget：每 DPU 8 GiB、扣 64 MiB 系统预留。

    主链导出、真实测试与执行期基准都从这里取，不再各自硬编预算。
    """
    return HwBudget(
        mram_bytes=DPU_MRAM_BYTES,
        align=DPU_DMA_ALIGN,
        sys_reserve_bytes=DPU_SYS_RESERVE_BYTES,
    )


def default_site_capacity(
    *,
    num_dpus: int = 8,
    num_tasklets: int = 16,
    mram_bytes: int | None = None,
    sys_reserve_bytes: int | None = None,
    wram_bytes_per_dpu: int = 65536,
) -> tuple[HwBudget, PIMHardwareConfig]:
    """从同一容量三件套派生 (HwBudget, PIMHardwareConfig)。

    `mram_bytes` / `sys_reserve_bytes` 只允许显式覆盖容量，对齐始终取
    `DPU_DMA_ALIGN`；生产入口（主链导出、vLLM、执行期基准）都走这里，
    避免 HwBudget 与 PIMHardwareConfig 各拿一套对齐。
    """
    budget = HwBudget(
        mram_bytes=DPU_MRAM_BYTES if mram_bytes is None else mram_bytes,
        align=DPU_DMA_ALIGN,
        sys_reserve_bytes=(DPU_SYS_RESERVE_BYTES
                           if sys_reserve_bytes is None else sys_reserve_bytes),
    )
    hardware = default_hardware_config(
        num_dpus=num_dpus,
        num_tasklets=num_tasklets,
        mram_bytes_per_dpu=budget.mram_bytes,
        wram_bytes_per_dpu=wram_bytes_per_dpu,
    )
    return budget, hardware


@dataclass
class DPUPlan:
    """保存单台 DPU 的静态内存偏移和读者依赖。"""

    weight: dict[str, int]              # 权重名 -> offset，两图共用
    kv_base: int                         # KV 区基址，区内 offset 见对应 KVRegionSpec.kv_off
    act_base: int                        # 激活区基址，两图共享
    act_prefill: dict[str, int]         # prefill 图节点名 -> 激活 offset
    act_decode: dict[str, int]          # decode 图节点名 -> 激活 offset
    total: int                           # 持久区 + 激活窗口总占用
    pending_readers_prefill: dict[tuple, list[str]]
    pending_readers_decode: dict[tuple, list[str]]
    act_extent: int = 0                  # 单个请求窗口实际用到的激活字节数
    act_stride: int = 0                  # 相邻请求窗口的步长（对齐后）
    # exact_dispatch 的 MoE 路由缓冲（idx/w 表、紧凑专家输入、acc 及其落地）。
    # 只在 exact 模式非空；地址在激活窗口内，随窗口平移。
    moe_prefill: dict = field(default_factory=dict)   # 名 -> MoEBuffer
    moe_decode: dict = field(default_factory=dict)    # 名 -> MoEBuffer
    # 单块最大常驻/瞬时分配的字节数。多 TensorPU 的簇可以整簇共享容量，
    # 但任何一块张量必须能放进单个 TensorPU。
    peak_allocation_bytes: int = 0
    # 内核 tile 字节数（算子编译器回传的瞬时占用），容量表与超限报错用。
    kernel_mram_bytes: int = 0
    # KV 槽数（=closed batch 的 B 档），容量表的 batch 标注。
    kv_slots: int = 1
    # 逐常驻分配台账：权重分片、KV 与内核 tile。同一 TensorPU 上按
    # tensor_key 去重模型常驻，请求峰值再相加，与 GeneSim 的容量语义一致。
    resident_allocations: tuple["ResidentAllocation", ...] = ()


@dataclass(frozen=True)
class MoEBuffer:
    """exact_dispatch 单块 MoE 路由缓冲的地址与形状（fp16 激活区一段）。"""

    offset: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * dtype_bytes(self.dtype)


@dataclass(frozen=True)
class ResidentAllocation:
    """一笔常驻分配；owner 是初始放置单元，tensor_key 用于去重。"""

    owner: str
    tensor_key: str
    model_bytes: int = 0
    request_bytes_by_request: tuple[int, ...] = ()


@dataclass
class TransientTensor:
    """保存临时张量的大小、生命周期和读者。"""

    name: str
    size: int
    produced_at: int
    last_read_at: int
    readers: list[str] = field(default_factory=list)


def bytes_of(local_shape: tuple[int, ...], itemsize: int,
             elem_strides: tuple[int, ...] = ()) -> int:
    """本地分片占的字节数。

    `elem_strides` 为空时按行主序紧密算 —— 与本轮改动前**逐字节等价**，
    这是三个调用点（权重区 / 激活区 / KV 区）的现状。
    非空时按最外维步幅算，覆盖带填充的排布：此时字节数不等于
    `prod(shape) * itemsize`，因为每行末尾有填充。
    """
    if not elem_strides:
        return prod(local_shape) * itemsize       # 原路径，一字未改
    if len(elem_strides) != len(local_shape):
        raise ValueError(
            f"elem_strides 秩 {len(elem_strides)} 与 local_shape 秩 "
            f"{len(local_shape)} 不符")
    return local_shape[0] * elem_strides[0] * itemsize


def weight_bytes(detail, spec) -> int:
    """权重分片在器件上的常驻字节数。

    规格上标了部署常驻位宽就按位宽折算（GS 编译压缩后的占用量），
    没标按数值类型占满。
    """
    if spec.residency_bits is None:
        return bytes_of(detail.local_shape, dtype_bytes(spec.dtype), detail.elem_strides)
    numel = prod(detail.local_shape)
    if detail.elem_strides:
        numel = detail.local_shape[0] * detail.elem_strides[0]
    return residency_bytes(numel, spec.residency_bits)


def weights_of(dpu_nodes: list[Node], dpu_id: int) -> dict[str, Node]:
    """返回归属指定 DPU 的权重节点，以权重名称为键。"""
    out: dict[str, Node] = {}
    for node in dpu_nodes:
        if node.op != "get_attr":
            continue
        spec = node.meta.get(SPEC_META_KEY)
        if spec is None or spec.device != DEVICE_DPU or dpu_id not in spec.shard_map:
            continue
        out.setdefault(node.target, node)
    return out


def _pack_weights(
    dpu_id: int, prefill_nodes: list[Node], decode_nodes: list[Node], align: int,
) -> tuple[dict[str, int], int]:
    """打包多张图共享的权重，并回填每个权重的 MRAM 偏移。"""
    prefill_weights = weights_of(prefill_nodes, dpu_id)
    decode_weights = weights_of(decode_nodes, dpu_id)
    names = sorted(set(prefill_weights) | set(decode_weights))
    offsets: dict[str, int] = {}
    off = 0
    for name in names:
        nodes = [n for n in (prefill_weights.get(name),
                             decode_weights.get(name)) if n is not None]
        details = [n.meta[SPEC_META_KEY].shard_map[dpu_id] for n in nodes]
        first = details[0]
        for detail in details[1:]:
            if detail.local_shape != first.local_shape or detail.shard_dim != first.shard_dim:
                raise ValueError(
                    f"权重 {name} 在 prefill/decode 图的切分不一致: {detail} vs {first}"
                )
        offsets[name] = off
        for node in nodes:
            spec = node.meta[SPEC_META_KEY]
            # 排布层：把这次规划实际用的对齐落到分片上，而不是只留在
            # 全局的 `HwBudget.align` 里（设计 §4.4.2 的回填写法）。
            spec.shard_map[dpu_id] = replace(
                spec.shard_map[dpu_id], mram_offset=off, align_bytes=align)
        off += align_up(weight_bytes(first, nodes[0].meta[SPEC_META_KEY]), align)
    return offsets, off


def _build_step_index(dpu_nodes: list[Node]) -> tuple[dict[Node, int], dict[int, int]]:
    """为节点计算和输入重分布命令分配执行顺序编号。"""
    node_step: dict[Node, int] = {}
    edge_step: dict[int, int] = {}
    step = 0
    for node in dpu_nodes:
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, []):
            if edge.edge_id not in edge_step:
                edge_step[edge.edge_id] = step
                step += 1
        node_step[node] = step
        step += 1
    return node_step, edge_step


def _redistribute_edges_landing_on(dpu_nodes: list[Node], dpu_id: int) -> dict[int, RedistributeEdge]:
    """返回需要在指定 DPU 分配落地缓冲的重分布边。"""
    out: dict[int, RedistributeEdge] = {}
    for node in dpu_nodes:
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, []):
            if edge.dst_loc.get("device") == DEVICE_DPU and dpu_id in edge.dst_loc.get("dpus", []):
                out[edge.edge_id] = edge
    return out


def redistribute_landing_tensors(
    dpu_nodes: list[Node], dpu_id: int, node_step: dict[Node, int], edge_step: dict[int, int]
) -> list[TransientTensor]:
    """返回落在指定 DPU 的重分布缓冲及其生命周期。

    同一份源张量搬到同一组 DPU 只发一条边（spec_prop 的 `_append_edge`
    去重），这条边挂在每个消费者上。落地缓冲只有一块，生命周期必须并到
    最后一个读者、读者集合取全部；按消费者各记一份会让缓冲被提前复用，
    后面的消费者读到覆盖后的数据。
    """
    merged: dict[int, TransientTensor] = {}
    for node in dpu_nodes:
        for edge in node.meta.get(REDISTRIBUTE_META_KEY, []):
            if edge.dst_loc.get("device") != DEVICE_DPU or dpu_id not in edge.dst_loc.get("dpus", []):
                continue
            entry = merged.get(edge.edge_id)
            if entry is not None:
                entry.last_read_at = max(entry.last_read_at, node_step[node])
                entry.readers.append(node.name)
                continue
            detail = edge.dst_spec.shard_map[dpu_id]
            itemsize = dtype_bytes(edge.dtype)
            merged[edge.edge_id] = TransientTensor(
                name=f"redist_dst:e{edge.edge_id}",
                size=bytes_of(detail.local_shape, itemsize, detail.elem_strides),
                produced_at=edge_step[edge.edge_id],
                last_read_at=node_step[node],
                readers=[node.name],
            )
    return list(merged.values())


def transient_tensors(dpu_nodes: list[Node], dpu_id: int) -> list[TransientTensor]:
    """返回指定 DPU 的临时激活和重分布缓冲生命周期。"""
    node_step, edge_step = _build_step_index(dpu_nodes)
    redist_by_src: dict[str, list[tuple[Node, RedistributeEdge]]] = {}
    for other in dpu_nodes:
        for edge in other.meta.get(REDISTRIBUTE_META_KEY, []):
            redist_by_src.setdefault(edge.src, []).append((other, edge))

    tensors: list[TransientTensor] = list(
        redistribute_landing_tensors(dpu_nodes, dpu_id, node_step, edge_step)
    )
    for node in dpu_nodes:
        spec = node.meta.get(SPEC_META_KEY)
        if spec is None or spec.device != DEVICE_DPU or spec.residency != "transient":
            continue
        if dpu_id not in spec.shard_map:
            continue
        i = node_step[node]
        detail = spec.shard_map[dpu_id]
        itemsize = dtype_bytes(node.meta[SPEC_META_KEY].dtype)
        readers: list[str] = []
        last_read_at = i

        redistributed_users = {other for other, _ in redist_by_src.get(node.name, [])}
        for user in node.users:
            if user in redistributed_users:
                continue  # 重分布边通过 DMA 读取，不计入本地读取。
            readers.append(user.name)
            last_read_at = max(last_read_at, node_step[user])

        for other, edge in redist_by_src.get(node.name, []):
            if edge.src_loc.get("device") != DEVICE_DPU or dpu_id not in edge.src_loc.get("dpus", []):
                continue
            readers.append(f"redist:e{edge.edge_id}")
            # 重分布读取发生在该边的 DMA 步骤。
            last_read_at = max(last_read_at, edge_step[edge.edge_id])

        tensors.append(TransientTensor(
            name=node.name,
            size=bytes_of(detail.local_shape, itemsize, detail.elem_strides),
            produced_at=i,
            last_read_at=last_read_at,
            readers=readers,
        ))
    return tensors


def _moe_exact_tensors(
    dpu_nodes: list[Node], dpu_id: int, topology: dict
) -> tuple[list[TransientTensor], dict[str, tuple[tuple[int, ...], str]]]:
    """exact_dispatch 的 MoE 路由/紧凑/累加缓冲：激活区瞬态与形状。

    生命周期对齐 `graph.moe_exact` 的拓扑：routing scatter 处产生（dispatch
    v2 写表、清零 acc、gather 写紧凑），exit_consumer 处读毕。读者名与
    exec_plan_gen 的行级命令登记名一一对应，WAR 链靠它们闭合。
    """
    if not topology:
        return [], {}
    node_step, _ = _build_step_index(dpu_nodes)
    by_name = {n.name: n for n in dpu_nodes}
    tensors: list[TransientTensor] = []
    shapes: dict[str, tuple[tuple[int, ...], str]] = {}

    def add(name, shape, dtype, produced, last_read, readers):
        tensors.append(TransientTensor(
            name=name, size=prod(shape) * dtype_bytes(dtype),
            produced_at=produced, last_read_at=last_read, readers=readers))
        shapes[name] = (tuple(shape), dtype)

    for layer, topo in sorted(topology.items()):
        # PP：层宿主在本段的 DPU 子集上，不宿主的台不规划该层路由缓冲。
        xs_spec = by_name[topo.xs].meta[SPEC_META_KEY]
        if dpu_id not in xs_spec.shard_map:
            continue
        xs_detail = xs_spec.shard_map[dpu_id]
        t, h = xs_detail.local_shape    # MoE 公共输入：本台持整份 (T, h)
        experts = len(topo.down_outs)
        produced = node_step[by_name[topo.routing_scatter]]
        last_read = node_step[by_name[topo.exit_consumer]]
        gathers = [f"moe:gather:{layer}:{e}" for e in topo.down_outs]
        scatters = [f"moe:scatter:{layer}:{e}" for e in topo.down_outs]
        add(f"moe:idx:{layer}", (experts, t), "int64", produced, last_read,
            gathers + scatters)
        add(f"moe:w:{layer}", (experts, t), "float16", produced, last_read,
            scatters)
        for e in topo.down_outs:
            # 紧凑缓冲只规划在宿主该专家的台上（EP 下专家链落单 DPU）；
            # 全专家共享一份地址：专家链按序执行，生命周期取本专家链 xs
            # 读者的节点区间（gather 随链首惰性发射，见 exec_plan_gen）。
            if dpu_id not in topo.hosts[e]:
                continue
            e_steps = [node_step[by_name[n]] for n in topo.xs_readers[e]]
            add(f"moe:compact:{layer}:{e}", (t, h), "float16",
                min(e_steps), max(e_steps), list(topo.xs_readers[e]))
        add(f"moe:acc:{layer}", (t, h), "float16", produced, last_read,
            scatters + [f"moe:reduce:{layer}"])
        add(f"moe:acc_land:{layer}", (t, h), "float16", produced, last_read,
            sorted(topo.exits))
    return tensors, shapes


def greedy_reuse(tensors: list[TransientTensor], base: int, align: int) -> tuple[dict[str, int], int]:
    """按生命周期和读者关系为临时张量复用激活区地址。

    两个生命周期判据都用严格不等号，故意不取等：取等意味着某个节点在同一个
    step 里既读旧张量又写新张量，两者拿到同一个基址。已编译内核按裸指针逐块
    读写，写输出的前几行会覆盖尚未读取的输入行，算出错误结果（NumPy 内核先
    整块读入再写回，不受影响，所以这个坑只在编译产物路径上出现）。
    `node_step` 给每个节点唯一编号，所以两个判据取等只可能是同节点的读写别名，
    严格化不会误伤真正无重叠的复用。代价是激活区增大百分之二三十，都是千字节
    量级，相对 MRAM 预算可以忽略。
    """
    slots: list[dict] = []  # [{"offset", "size", "timeline": [(produced_at, last_read_at, readers_set)]}]
    offsets: dict[str, int] = {}
    top = base
    for t in sorted(tensors, key=lambda t: (-t.size, t.produced_at, t.name)):
        t_readers = set(t.readers)
        placed = False
        for slot in slots:
            if t.size <= slot["size"] and all(
                (start > t.last_read_at or t.produced_at > end) and not (t_readers & readers)
                for start, end, readers in slot["timeline"]
            ):
                slot["timeline"].append((t.produced_at, t.last_read_at, t_readers))
                offsets[t.name] = slot["offset"]
                placed = True
                break
        if not placed:
            offset = align_up(top, align)
            slots.append({"offset": offset, "size": t.size, "timeline": [(t.produced_at, t.last_read_at, t_readers)]})
            offsets[t.name] = offset
            top = offset + t.size
    return offsets, align_up(top, align)


def pending_readers_of_reused_addresses(
    tensors: list[TransientTensor], offsets: dict[str, int], dpu_id: int
) -> dict[tuple, list[str]]:
    """返回复用地址写入前必须等待的读者。"""
    by_offset: dict[int, list[TransientTensor]] = {}
    by_name = {t.name: t for t in tensors}
    for name, off in offsets.items():
        by_offset.setdefault(off, []).append(by_name[name])

    pending: dict[tuple, list[str]] = {}
    for off, occupants in by_offset.items():
        if len(occupants) < 2:
            continue
        occupants.sort(key=lambda t: t.produced_at)
        readers: list[str] = []
        for occupant in occupants[:-1]:
            readers.extend(occupant.readers)
        pending[(("dpu", dpu_id), off)] = readers
    return pending


def plan_dpu(
    dpu_id: int,
    prefill_nodes: list[Node],
    decode_nodes: list[Node],
    kv_specs: dict[int, KVRegionSpec],
    hw: HwBudget,
    *,
    kernel_mram_bytes: int = 0,
    kv_pool_slots: int | None = None,
    act_slots: int = 1,
    act_stride: int | None = None,
    block_table_slots: int = 1,
    request_kv_tokens: tuple[int, ...] | None = None,
    moe_prefill_topology: dict | None = None,
    moe_decode_topology: dict | None = None,
) -> DPUPlan:
    """规划三区偏移，回填规格，并返回单台 DPU 的内存蓝图。

    `kernel_mram_bytes` 是算子编译器回传的单台内核 tile 占用
    （`pim.placed-mram-bytes`，含 `partial` 档的归约暂存）。它与三区占的是同一
    块 MRAM，所以算进容量判据。默认 0 = 没有回传可用，判据退回只看三区，
    与改动前逐字节等价。
    `kv_pool_slots` 是全局物理槽池大小；为空时取满长单请求的块数。
    `act_slots` 是激活区复制的窗口数，`act_stride` 为空时按单请求占用对齐后取。
    `block_table_slots` 是并发的块表窗口份数。
    `moe_*_topology` 是 `graph.moe_exact` 的层拓扑；非空时把 exact_dispatch 的
    路由/紧凑/累加缓冲按生命周期并进激活区复用，偏移写回 `DPUPlan.moe_*`。
    """
    weight, off = _pack_weights(dpu_id, prefill_nodes, decode_nodes, hw.align)

    kv_spec = kv_specs[dpu_id]
    kv_spec.kv_base = off
    build_kv_layout(kv_spec, hw.align, pool_slots=kv_pool_slots,
                    block_table_slots=block_table_slots)
    kv_base = off
    off += kv_spec.kv_allocated_bytes

    act_base = off
    prefill_tensors = transient_tensors(prefill_nodes, dpu_id)
    decode_tensors = transient_tensors(decode_nodes, dpu_id)
    moe_prefill_tensors, moe_prefill_shapes = _moe_exact_tensors(
        prefill_nodes, dpu_id, moe_prefill_topology or {})
    moe_decode_tensors, moe_decode_shapes = _moe_exact_tensors(
        decode_nodes, dpu_id, moe_decode_topology or {})
    prefill_tensors = prefill_tensors + moe_prefill_tensors
    decode_tensors = decode_tensors + moe_decode_tensors
    act_prefill, end_prefill = greedy_reuse(prefill_tensors, act_base, hw.align)
    act_decode, end_decode = greedy_reuse(decode_tensors, act_base, hw.align)
    act_extent = max(end_prefill, end_decode) - act_base
    if act_stride is None:
        act_stride = align_up(act_extent, hw.align)
    total = act_base + act_slots * act_stride
    moe_prefill_bufs = {
        name: MoEBuffer(act_prefill[name], shape, dtype)
        for name, (shape, dtype) in moe_prefill_shapes.items()}
    moe_decode_bufs = {
        name: MoEBuffer(act_decode[name], shape, dtype)
        for name, (shape, dtype) in moe_decode_shapes.items()}

    # 写回激活节点的 MRAM 偏移。
    write_back = [(prefill_nodes, act_prefill), (decode_nodes, act_decode)]
    for nodes, offsets in write_back:
        by_name = {n.name: n for n in nodes}
        for name, node_off in offsets.items():
            if name.startswith("redist_dst:") or name.startswith("moe:"):
                continue  # 落地缓冲在后续循环写回；MoE 缓冲走 DPUPlan.moe_*。
            node = by_name[name]
            spec = node.meta[SPEC_META_KEY]
            spec.shard_map[dpu_id] = replace(spec.shard_map[dpu_id],
                                              mram_offset=node_off,
                                              align_bytes=hw.align)

    # 写回重分布落地缓冲的 MRAM 偏移。
    landing = [(_redistribute_edges_landing_on(prefill_nodes, dpu_id), act_prefill),
               (_redistribute_edges_landing_on(decode_nodes, dpu_id), act_decode)]
    for edges, offsets in landing:
        for edge_id, edge in edges.items():
            name = f"redist_dst:e{edge_id}"
            edge.dst_spec.shard_map[dpu_id] = replace(
                edge.dst_spec.shard_map[dpu_id], mram_offset=offsets[name],
                align_bytes=hw.align)

    budget = hw.mram_bytes - hw.sys_reserve_bytes
    # `total` 只是**三区**（权重 + KV + 激活）的末端。内核运行时还要为
    # x / w / out 三块 tile 占一份 MRAM，而那份占用由算子编译器定分块后才知道，
    # 只能由它回传（`pim.placed-mram-bytes`，含 `partial` 档的归约暂存）。
    #
    # 两个口径以前从未相加：这里只校验三区、GeneSim 那侧只核对 tile 占用，
    # 于是「三区占满 + tile 再要一份」这种真实超限两边都看不见。相加才是单台
    # DPU 的真实峰值。取不到回传时按 0 计 —— 与改动前逐字节等价。
    kernel_bytes = kernel_mram_bytes or 0
    peak = total + kernel_bytes
    if peak > budget:
        weight_zone = kv_base
        region_bytes = {
            "权重": weight_zone,
            "KV": kv_spec.kv_allocated_bytes,
            "激活": total - act_base,
            "内核 tile": kernel_bytes,
        }
        # 单独就超预算的那一区就是卡点；都不单独超则是合计超限。
        culprits = [name for name, size in region_bytes.items() if size > budget]
        stuck = "/".join(culprits) if culprits else "合计"
        breakdown = " + ".join(f"{name} {size}" for name, size in region_bytes.items())
        raise ValueError(
            f"dpu{dpu_id} 内存超限: peak={peak}（{breakdown}）> 可用预算={budget}，"
            f"卡在: {stuck}")

    peak_allocation = _peak_single_allocation(
        dpu_id, prefill_nodes, decode_nodes, prefill_tensors, decode_tensors,
        kv_spec, hw, kernel_bytes)
    allocations = _resident_allocations(
        dpu_id, prefill_nodes, decode_nodes, kv_spec, kernel_bytes, hw.align,
        request_kv_tokens=request_kv_tokens)

    return DPUPlan(
        weight=weight,
        kv_base=kv_base,
        act_base=act_base,
        act_prefill=act_prefill,
        act_decode=act_decode,
        total=total,
        pending_readers_prefill=pending_readers_of_reused_addresses(prefill_tensors, act_prefill, dpu_id),
        pending_readers_decode=pending_readers_of_reused_addresses(decode_tensors, act_decode, dpu_id),
        act_extent=act_extent,
        act_stride=act_stride,
        kernel_mram_bytes=kernel_bytes,
        peak_allocation_bytes=peak_allocation,
        kv_slots=kv_spec.pool_slots,
        resident_allocations=allocations,
        moe_prefill=moe_prefill_bufs,
        moe_decode=moe_decode_bufs,
    )


def fit_activation_windows(
    plans: dict[int, DPUPlan],
    act_slots: int,
    hw: HwBudget,
    kernel_mram_bytes: int = 0,
) -> int:
    """把各 DPU 的激活区统一成 `act_slots` 个互不相交的窗口。

    步长取全体 DPU 的最大单请求占用再对齐：`comm/plan.py` 的批量 push/broadcast
    用一个共享基址扇出到多台 DPU，per-DPU 步长会让批处理错位。返回统一步长。
    """
    if act_slots < 1:
        raise ValueError(f"act_slots={act_slots} 必须 >= 1")
    stride = align_up(max(plan.act_extent for plan in plans.values()), hw.align)
    budget = hw.mram_bytes - hw.sys_reserve_bytes
    kernel_bytes = kernel_mram_bytes or 0
    for dpu_id, plan in plans.items():
        if stride < plan.act_extent or stride % hw.align != 0:
            raise ValueError(
                f"dpu{dpu_id} 激活窗口步长 {stride} 不满足 extent={plan.act_extent} "
                f"或对齐 {hw.align}")
        plan.act_stride = stride
        plan.total = plan.act_base + act_slots * stride
        peak = plan.total + kernel_bytes
        if peak > budget:
            raise ValueError(
                f"dpu{dpu_id} 激活窗口 ×{act_slots} 后内存超限: "
                f"peak={peak}（三区 {plan.total} + 内核 tile {kernel_bytes}）"
                f" > 可用预算={budget}")
    return stride


def fit_pool_slots(
    plans: dict[int, DPUPlan],
    kv_specs: dict[int, KVRegionSpec],
    hw: HwBudget,
    *,
    kernel_mram_bytes: int = 0,
    act_slots: int = 1,
    block_table_slots: int | None = None,
) -> int:
    """按剩余 MRAM 算物理槽池最多能放多少个槽，多台 DPU 取最小。

    权重区、块表窗口、激活窗口先扣掉，剩下的连续空间按单槽字节数整除。
    槽池大小不改变权重与激活的占用，所以随便拿一份已规划好的蓝图就能反推。
    `block_table_slots` 为空时用蓝图里的份数。
    """
    budget = hw.mram_bytes - hw.sys_reserve_bytes
    stride = align_up(max(plan.act_extent for plan in plans.values()), hw.align)
    caps = []
    for dpu_id, plan in plans.items():
        spec = kv_specs[dpu_id]
        bt_slots = spec.block_table_slots if block_table_slots is None else block_table_slots
        used = plan.kv_base + bt_slots * spec.block_table_bytes
        room = budget - (kernel_mram_bytes or 0) - used - act_slots * stride
        caps.append(room // spec.slot_bytes)
    return min(caps)


# 测试对拍入口，生产不调用。
def format_mem_plan(plans: dict[int, DPUPlan], hw: HwBudget) -> str:
    """把各 DPU 的内存蓝图格式化为可读文本（对齐 format_kv_layout/format_comm_plan 惯例）。"""
    budget = hw.mram_bytes - hw.sys_reserve_bytes
    lines = [
        f"== 内存规划（共 {len(plans)} 台 DPU，预算 {hw.mram_bytes / 2**20:.1f}MiB "
        f"- 预留 {hw.sys_reserve_bytes / 2**20:.1f}MiB = {budget / 2**20:.1f}MiB）=="
    ]
    for dpu_id, plan in sorted(plans.items()):
        weight_zone = plan.kv_base
        kv_bytes_ = plan.act_base - plan.kv_base
        act_bytes = plan.total - plan.act_base
        margin = budget - plan.total
        lines.append(
            f"dpu{dpu_id}: weight={weight_zone / 2**20:.2f}MiB kv={kv_bytes_ / 2**20:.2f}MiB "
            f"act={act_bytes / 2**20:.2f}MiB total={plan.total / 2**20:.2f}MiB "
            f"margin={margin / 2**20:.2f}MiB"
        )
    return "\n".join(lines)


def format_capacity_table(plans: dict[int, DPUPlan], hw: HwBudget) -> str:
    """按 DPU 打印 batch 档容量表：权重/KV/激活/内核 tile/合计/预算六列。

    回答「这一档 B 装不装得下、卡在哪一区」：slots 列即 batch 档位，
    余量为负说明超限（plan_dpu 会先抛，这里只做成功结果的呈现）。
    """
    budget = hw.mram_bytes - hw.sys_reserve_bytes
    slots = {plan.kv_slots for plan in plans.values()}
    batch_note = f"slots={slots.pop()}" if len(slots) == 1 else "slots=mixed"
    lines = [
        f"== 容量表（{batch_note}，{len(plans)} 台 DPU，"
        f"预算 {budget / 2**20:.2f}MiB）==",
        f"{'dpu':>5} {'slots':>5} {'权重[MiB]':>10} {'KV[MiB]':>9} "
        f"{'激活[MiB]':>9} {'内核 tile[MiB]':>12} {'合计[MiB]':>9} {'余量[MiB]':>9}",
    ]
    for dpu_id, plan in sorted(plans.items()):
        weight_zone = plan.kv_base
        kv_bytes_ = plan.act_base - plan.kv_base
        act_bytes = plan.total - plan.act_base
        peak = plan.total + plan.kernel_mram_bytes
        lines.append(
            f"{f'dpu{dpu_id}':>5} {plan.kv_slots:>5} "
            f"{weight_zone / 2**20:>10.3f} {kv_bytes_ / 2**20:>9.3f} "
            f"{act_bytes / 2**20:>9.3f} {plan.kernel_mram_bytes / 2**20:>12.3f} "
            f"{peak / 2**20:>9.3f} {(budget - peak) / 2**20:>9.3f}"
        )
    return "\n".join(lines)


def capacity_batch_fit(plans: dict[int, DPUPlan], hw: HwBudget) -> dict:
    """编译期容量折算：KV 与激活随 batch 线性缩放，权重与内核 tile 固定。

    逐 DPU 给出固定字节、编译档槽数下的可变字节（KV+激活）与可装下的
    最大 batch；墙位取各 DPU 最紧者 +1。可变字节为零的 DPU 不受 batch
    约束（max_batch=None）。激活线性缩放在 batch 维 replicate 下成立，
    对齐取整按向下兼容处理（估算口径，超限时 plan_dpu 仍会硬失败）。
    """
    budget = hw.mram_bytes - hw.sys_reserve_bytes
    dpus: dict[str, dict[str, int | None]] = {}
    wall_batch: int | None = None
    for dpu_id, plan in sorted(plans.items()):
        fixed = plan.kv_base + plan.kernel_mram_bytes
        var_at_slots = plan.total - plan.kv_base
        if var_at_slots <= 0 or plan.kv_slots < 1:
            max_batch = None
        else:
            max_batch = (budget - fixed) * plan.kv_slots // var_at_slots
        dpus[str(dpu_id)] = {
            "fixed_bytes": int(fixed),
            # fixed = 权重区（kv_base）+ 内核 tile：DP 副本的静态权重复制
            # 只取权重部分，tile 单列（R17-04）。
            "kernel_tile_bytes": int(plan.kernel_mram_bytes),
            "var_bytes_at_slots": int(var_at_slots),
            "slots": plan.kv_slots,
            "max_batch": max_batch,
        }
        if max_batch is not None:
            wall_batch = (max_batch + 1 if wall_batch is None
                          else min(wall_batch, max_batch + 1))
    return {"budget_bytes": int(budget), "dpus": dpus, "wall_batch": wall_batch}


def _peak_single_allocation(
    dpu_id: int,
    prefill_nodes: list[Node],
    decode_nodes: list[Node],
    prefill_tensors: list[TransientTensor],
    decode_tensors: list[TransientTensor],
    kv_spec: KVRegionSpec,
    hw: HwBudget,
    kernel_bytes: int,
) -> int:
    """任一权重、KV 物理块、激活张量或内核 tile 的最大分配。"""
    sizes = [max(0, int(kernel_bytes))]
    block_tokens = min(kv_spec.max_seq, kv_spec.kv_slot_tokens)
    sizes.append(block_tokens * kv_spec.head_dim * kv_spec.dtype_bytes)
    for nodes in (prefill_nodes, decode_nodes):
        for node in weights_of(nodes, dpu_id).values():
            spec = node.meta[SPEC_META_KEY]
            sizes.append(align_up(
                weight_bytes(spec.shard_map[dpu_id], spec), hw.align))
    for tensor in (*prefill_tensors, *decode_tensors):
        sizes.append(align_up(tensor.size, hw.align))
    return max(sizes)


def _weight_owner_map(
    dpu_id: int,
    prefill_nodes: list[Node],
    decode_nodes: list[Node],
) -> dict[str, tuple[tuple[int, int], Node, str]]:
    """权重名到执行顺序、消费算子和节点的映射。"""
    positions: dict[Node, tuple[int, int]] = {}
    for rank, nodes in enumerate((prefill_nodes, decode_nodes)):
        for index, node in enumerate(nodes):
            positions.setdefault(node, (rank, index))
    owners: dict[str, tuple[tuple[int, int], Node, str]] = {}
    for rank, nodes in enumerate((prefill_nodes, decode_nodes)):
        for name, node in weights_of(nodes, dpu_id).items():
            consumers = [user for user in node.users if user in positions]
            if consumers:
                first = min(consumers, key=lambda user: positions[user])
                order = positions[first]
                owner = first.name
            else:
                order = (rank, len(nodes))
                owner = f"weight:{name}"
            current = owners.get(name)
            if current is None or order < current[0]:
                owners[name] = (order, node, owner)
    return owners


def _kv_request_bytes(
    kv_spec: KVRegionSpec,
    request_kv_tokens: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """KV 张量的逐请求峰值，缺省按最大序列长度。"""
    per_token = kv_spec.head_dim * kv_spec.dtype_bytes
    if request_kv_tokens is None:
        return (kv_spec.max_seq * per_token,)
    if not request_kv_tokens or any(
            isinstance(tokens, bool) or not isinstance(tokens, int)
            or tokens <= 0 for tokens in request_kv_tokens):
        raise ValueError(
            f"逐请求 KV 上下文长度必须是正整数：{request_kv_tokens!r}")
    return tuple(tokens * per_token for tokens in request_kv_tokens)


def _resident_allocations(
    dpu_id: int,
    prefill_nodes: list[Node],
    decode_nodes: list[Node],
    kv_spec: KVRegionSpec,
    kernel_bytes: int,
    align: int,
    request_kv_tokens: tuple[int, ...] | None = None,
) -> tuple[ResidentAllocation, ...]:
    """按执行单元登记权重、KV 请求峰值和内核 tile。"""
    owners = _weight_owner_map(dpu_id, prefill_nodes, decode_nodes)
    grouped: dict[str, list[tuple[str, int]]] = {}
    order_keys: dict[str, tuple[int, int]] = {}
    for name, (order, node, owner) in owners.items():
        spec = node.meta[SPEC_META_KEY]
        size = weight_bytes(spec.shard_map[dpu_id], spec)
        grouped.setdefault(owner, []).append((name, align_up(size, align)))
        order_keys.setdefault(owner, order)
    allocations = []
    for owner in sorted(grouped, key=lambda name: order_keys[name]):
        for tensor_name, size in sorted(grouped[owner]):
            allocations.append(ResidentAllocation(
                owner=owner, tensor_key=tensor_name, model_bytes=size))
    attention = (_attention_unit_map(prefill_nodes)
                 or _attention_unit_map(decode_nodes))
    request_bytes = _kv_request_bytes(kv_spec, request_kv_tokens)
    for layer in sorted(kv_spec.layers):
        unit = f"{attention[layer]}#kv" if layer in attention else f"kv:{layer}"
        for head in sorted(kv_spec.kv_heads):
            for which in ("k", "v"):
                allocations.append(ResidentAllocation(
                    owner=f"{unit}:{head}",
                    tensor_key=f"kv:{layer}:{head}:{which}",
                    request_bytes_by_request=request_bytes,
                ))
    if kernel_bytes:
        allocations.append(ResidentAllocation(
            owner="kernel", tensor_key="kernel",
            model_bytes=int(kernel_bytes)))
    return tuple(allocations)


def _attention_unit_map(nodes: list[Node]) -> dict[int, str]:
    """层号 → 该层 attention 执行算子名；没有 attention 的图返回空。"""
    from runtime.compile import _q_proj_layer_of

    units: dict[int, str] = {}
    for node in nodes:
        if "scaled_dot_product_attention" not in str(
                getattr(node, "target", "")):
            continue
        try:
            layer = _q_proj_layer_of(node)
        except ValueError:
            continue
        units.setdefault(layer, node.name)
    return units


def _top_requests(values: tuple[int, ...], concurrency: int | None) -> int:
    """请求峰值上界：取最大的若干个请求占用相加。"""
    if not values:
        return 0
    if concurrency is None or concurrency >= len(values):
        return sum(values)
    if concurrency <= 0:
        return 0
    return sum(sorted(values, reverse=True)[:concurrency])


def tensor_pu_usage(
    allocations,
    tensors_per_cluster: int,
    *,
    concurrency: int | None = None,
) -> dict[int, dict[str, int]]:
    """按执行单元轮转的初始放置聚合常驻占用。

    与 GeneSim `tensor_pu_capacity_metrics` 相同的容量语义：同一 TensorPU
    上的同一 tensor_key 只算一次模型常驻；逐请求峰值按请求下标相加后，
    再取最大的 concurrency 个请求求和。轮转单位是执行单元（同一算子的
    全部权重与 KV 块落在同一 PU），而不是逐笔分配的下标。
    """
    if isinstance(tensors_per_cluster, bool) or not isinstance(
            tensors_per_cluster, int) or tensors_per_cluster <= 0:
        raise ValueError(
            f"tensors_per_cluster 必须是正整数，收到 {tensors_per_cluster!r}")
    unit_order: list[str] = []
    by_unit: dict[str, list] = {}
    for allocation in allocations:
        if allocation.owner not in by_unit:
            unit_order.append(allocation.owner)
            by_unit[allocation.owner] = []
        by_unit[allocation.owner].append(allocation)
    per_pu: dict[int, dict[str, dict]] = {}
    for unit_index, owner in enumerate(unit_order):
        slot = unit_index % tensors_per_cluster
        tensors = per_pu.setdefault(slot, {})
        for allocation in by_unit[owner]:
            entry = tensors.setdefault(
                allocation.tensor_key, {"model_bytes": 0, "requests": ()})
            entry["model_bytes"] = max(
                entry["model_bytes"], int(allocation.model_bytes))
            requests = tuple(int(value) for value in
                             allocation.request_bytes_by_request)
            if requests:
                if entry["requests"]:
                    width = max(len(entry["requests"]), len(requests))
                    padded = tuple(entry["requests"]) + (0,) * (
                        width - len(entry["requests"]))
                    incoming = requests + (0,) * (width - len(requests))
                    entry["requests"] = tuple(
                        max(left, right)
                        for left, right in zip(padded, incoming))
                else:
                    entry["requests"] = requests
    usage: dict[int, dict[str, int]] = {}
    for slot, tensors in per_pu.items():
        model_bytes = sum(
            entry["model_bytes"] for entry in tensors.values())
        # 与 GeneSim `tensor_pu_capacity_metrics` 相同：先把各张量的逐请求
        # 峰值按请求下标相加，再取最大的 concurrency 个请求求和。
        totals: list[int] = []
        for entry in tensors.values():
            for index, value in enumerate(entry["requests"]):
                if index == len(totals):
                    totals.append(0)
                totals[index] += value
        request_bytes = _top_requests(tuple(totals), concurrency)
        usage[slot] = {
            "model_bytes": model_bytes,
            "request_bytes": request_bytes,
            "total_bytes": model_bytes + request_bytes,
        }
    return usage

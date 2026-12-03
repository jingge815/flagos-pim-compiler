"""执行命令计划、维护请求槽和 KV 物理槽，并驱动 prefill/decode。"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TypeVar

import numpy as np
import torch

from backend.hal_numpy import ExecutionContext
from contracts.exec_plan import ExecutionPlan
from memory.kv_layout import write_block_table
from runtime.materialize import materialize

T = TypeVar("T")


class KVSlotPool:
    """管理请求之间共享的物理 KV 槽池；多请求并发申请，读写都要加锁。"""

    def __init__(self, num_slots: int) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots 必须 >= 1，got {num_slots}")
        self._num_slots = num_slots
        self._free = list(range(num_slots))
        self._lock = threading.Lock()

    def alloc(self) -> int:
        """分配一个物理槽；池耗尽时抛 RuntimeError。"""
        with self._lock:
            if not self._free:
                raise RuntimeError(f"KV 物理槽已耗尽（共 {self._num_slots} 个）")
            return self._free.pop(0)

    def free(self, slot: int) -> None:
        """归还物理槽。"""
        with self._lock:
            self._free.append(slot)
            self._free.sort()

    @property
    def num_free(self) -> int:
        """当前空闲物理槽数，供接入前查询反压。"""
        with self._lock:
            return len(self._free)

    @property
    def num_total(self) -> int:
        """池内物理槽总数（含已占用），供准入判定区分配置错误与暂时挤占。"""
        return self._num_slots


class KVBlockTable:
    """保存一个请求的逻辑块到物理块号的映射；`pool` 为空表示块号由外部给定。"""

    def __init__(self, pool: KVSlotPool | None = None) -> None:
        self.pool = pool
        self.slots: list[int] = []

    def ensure(self, n_blocks: int) -> None:
        """保证至少 n_blocks 个块：自管时按需申请，外部给定时只校验够不够。"""
        if self.pool is None:
            if len(self.slots) < n_blocks:
                raise ValueError(
                    f"块表只有 {len(self.slots)} 项，本次需要 {n_blocks} 项")
            return
        while len(self.slots) < n_blocks:
            self.slots.append(self.pool.alloc())

    def adopt(self, block_ids: list[int], *, replace: bool = False) -> None:
        """采用外部块号：`replace` 为真时整段替换，否则追加。"""
        ids = [int(block) for block in block_ids]
        self.slots = ids if replace else [*self.slots, *ids]

    def release(self) -> None:
        """归还物理槽；外部给定的块号只清本地记录。"""
        if self.pool is not None:
            for slot in self.slots:
                self.pool.free(slot)
        self.slots.clear()


@dataclass
class RequestSlot:
    """单个并发请求的状态。"""

    request_id: str
    request_slot: int          # host 侧并发记账，不参与设备寻址。
    blocks: KVBlockTable
    valid_len: int = 0
    prompt_ids: list[int] = field(default_factory=list)
    generated: list[int] = field(default_factory=list)
    is_prefill_done: bool = False
    eos_id: int = 2
    replay_remaining: int = 0  # retain 恢复后 vLLM 还会重放多少 token（已在本机 KV）。

    def reset(self, prompt_ids: list[int], computed: int = 0) -> None:
        """清空块表并按新 prompt 重新 prefill（抢占重算用）。

        `computed` 是已经算过的长度：命中前缀缓存时从它之后接着算，不重跑这段。
        """
        self.blocks.release()
        self.prompt_ids = list(prompt_ids)
        self.valid_len = computed
        self.generated.clear()
        self.is_prefill_done = False
        self.replay_remaining = 0


class RequestTable:
    """管理多请求并发状态；`kv_pool_slots` 为空表示块号由外部（vLLM）提供。"""

    def __init__(self, num_request_slots: int, kv_pool_slots: int | None = None) -> None:
        self._num_request_slots = num_request_slots
        self._pool = None if kv_pool_slots is None else KVSlotPool(kv_pool_slots)
        self._slots: dict[str, RequestSlot] = {}   # request_id -> RequestSlot
        self._free: list[int] = list(range(num_request_slots))
        self._step_executor: ThreadPoolExecutor | None = None

    def step_executor(self, max_workers: int) -> ThreadPoolExecutor:
        """返回执行各请求一步的线程池，首次调用时按并发窗口数创建。"""
        if self._step_executor is None:
            self._step_executor = ThreadPoolExecutor(max_workers=max_workers)
        return self._step_executor

    def add_request(self, request_id: str, prompt_ids: list[int], eos_id: int = 2,
                    block_ids: list[int] | None = None) -> RequestSlot:
        """注册新请求；块号要么由 `block_ids` 给定，要么由本表的池分配。"""
        if (block_ids is None) == (self._pool is None):
            raise ValueError(
                "块号来源必须二选一：给 block_ids，或给 kv_pool_slots 由本类分配")
        if not self._free:
            raise RuntimeError(
                f"所有 {self._num_request_slots} 个请求槽已占满，无法接入新请求")
        if request_id in self._slots:
            raise ValueError(f"request_id={request_id!r} 已存在")
        request_slot = self._free.pop(0)
        blocks = KVBlockTable(self._pool)
        if block_ids is not None:
            blocks.adopt(block_ids, replace=True)
        slot = RequestSlot(
            request_id=request_id,
            request_slot=request_slot,
            blocks=blocks,
            prompt_ids=list(prompt_ids),
            eos_id=eos_id,
        )
        self._slots[request_id] = slot
        return slot

    def free_slot(self, request_id: str) -> None:
        """释放请求槽；外部托管的块号只清本地记录，不归还给谁。"""
        slot = self._slots.pop(request_id, None)
        if slot is not None:
            slot.blocks.release()
            self._free.append(slot.request_slot)
            self._free.sort()

    def get(self, request_id: str) -> RequestSlot:
        """按请求编号取 slot；不存在时抛 KeyError，让上游问题立刻暴露。"""
        return self._slots[request_id]

    def active_slots(self) -> list[RequestSlot]:
        """返回当前所有活跃请求的 slot 列表。"""
        return list(self._slots.values())

    @property
    def num_free(self) -> int:
        return len(self._free)

    def kv_slots_free(self) -> int | None:
        """KV 物理槽剩余数；块号由外部托管（无池）时返回 None。"""
        return None if self._pool is None else self._pool.num_free

    def kv_slots_total(self) -> int | None:
        """KV 物理槽池总容量；块号由外部托管（无池）时返回 None。"""
        return None if self._pool is None else self._pool.num_total


def step_request(
    compiled,
    hal,
    slot: RequestSlot,
    causal_mask_of,
    *,
    sample_fn=None,
    slot_index: int = 0,
) -> int:
    """对单个请求执行一步（未 prefill 则整段 prefill，否则 decode），返回新 token。

    每次调用只产生一个 token。分块 prefill 走 `prefill_chunk` 自己拼段，
    这里只处理「一次跑完整段 prompt」。

    `slot_index` 指定本次用的激活窗口和块表窗口（0..并行窗口数-1）。同一步
    并发的请求各用各的窗口，激活、块表都不相交；物理块号由块表决定（外部块号
    或自管槽池）。

    仅适用于 B=1 编译产物：单请求绑定把 [1,T] 输入送进 [B,*] 计划必然形状
    错配，静态 B 产物要走 `run_one_step`/`step_wave_batched` 的批量编排。
    """
    if getattr(compiled, "batch_size", 1) > 1:
        raise ValueError(
            f"batch_size={compiled.batch_size} 的编译产物没有单请求执行"
            "计划：step_request 只适用于 B=1 产物，静态 B 请走"
            " run_one_step/step_wave_batched")
    if sample_fn is None:
        sample_fn = lambda logits: int(np.argmax(logits))

    if not slot.is_prefill_done:
        logits = prefill_chunk(
            compiled, hal, slot, slot.prompt_ids, 0, causal_mask_of,
            slot_index=slot_index)
        slot.is_prefill_done = True
        token = sample_fn(logits[0, len(slot.prompt_ids) - 1])
    else:
        total_len = slot.valid_len + 1
        slot.blocks.ensure(_blocks_for(total_len, compiled.kv_slot_tokens))
        _write_block_table(compiled, hal, slot, slot_index)
        events = execute_plan(
            _window_plan(compiled, "decode", slot_index), hal,
            ctx=ExecutionContext(lane_key=slot_index),
            values={
                "input_ids": _as_batch_tensor([slot.generated[-1]]),
                "causal_mask": causal_mask_of(1),
                "position_ids": torch.tensor([[slot.valid_len]], dtype=torch.long),
            },
            pos=slot.valid_len,
            num_tokens=1,
            causal_mask_standard=True,
        )
        logits = hal.wait(events[compiled.decode.output_cmd_id])
        slot.valid_len += 1
        token = sample_fn(np.asarray(logits)[0, -1])

    slot.generated.append(token)
    return token


def prefill_chunk(
    compiled,
    hal,
    slot: RequestSlot,
    token_ids: list[int],
    pos: int,
    causal_mask_of,
    *,
    slot_index: int = 0,
) -> np.ndarray:
    """把 `[pos, pos+len(token_ids))` 这段 token 写进 KV，返回逐 token 的 logits。

    动态图只有一张符号 T 图：输入按实际长度建，掩码取包络形状——掩码行宽
    随 T 变，不能按前缀收缩，注意力走标准因果掩码的融合路径，不读值。
    `pos` 之前的历史已在 KV 里，注意力按绝对位置读取。`causal_mask_of`
    生成标准因果掩码，据此走融合内核。分块 prefill 的中间段不采样，由调用方
    决定。

    与 `step_request` 同为单请求绑定入口：仅适用于 B=1 编译产物，静态 B
    产物的 prefill 由 `_exec_group_batched` 按包络整批执行。
    """
    if getattr(compiled, "batch_size", 1) > 1:
        raise ValueError(
            f"batch_size={compiled.batch_size} 的编译产物没有单请求执行"
            "计划：prefill_chunk 只适用于 B=1 产物，静态 B 请走"
            " run_one_step/step_wave_batched")
    length = len(token_ids)
    check_prefill_length(compiled, length)
    slot.blocks.ensure(_blocks_for(pos + length, compiled.kv_slot_tokens))
    _write_block_table(compiled, hal, slot, slot_index)
    events = execute_plan(
        _prefill_plan(compiled, slot_index), hal,
        ctx=ExecutionContext(lane_key=slot_index),
        values={
            "input_ids": _as_batch_tensor(list(token_ids)),
            "causal_mask": causal_mask_of(compiled.prefill_seq_len),
            "position_ids": torch.arange(
                pos, pos + length, dtype=torch.long).unsqueeze(0),
        },
        pos=pos,
        num_tokens=length,
        causal_mask_standard=True,
    )
    logits = np.asarray(hal.wait(events[compiled.prefill.output_cmd_id]))
    slot.valid_len = pos + length
    return logits


def check_prefill_length(compiled, n_tokens: int) -> None:
    """token 数超过编译包络（T_max）直接抛错，不让越界形状进内核。"""
    if n_tokens > compiled.prefill_seq_len:
        raise ValueError(
            f"token 数 {n_tokens} 超过 prefill 编译包络 {compiled.prefill_seq_len}；"
            f"建议调大 PIM_PREFILL_SEQ_LEN 或调小 --max-num-batched-tokens")


def step_wave_batched(
    compiled,
    hal,
    wave: list[RequestSlot],
    causal_mask_of,
    *,
    sample_fn=None,
) -> None:
    """B_max 蓝图的 wave 批量执行：decode 任意行、prefill 等长分组。

    新产物的 decode 按实际组宽绑定动态 B；prefill 与旧静态 decode 产物仍
    复制首行补足 B_max。影子行共享首行 KV、不采样，线性算子一次处理整批，
    注意力内核逐行处理各自块表和位置。每个真实行只产生一个 token。
    """
    if sample_fn is None:
        sample_fn = lambda logits: int(np.argmax(logits))

    # 静态 B 的窗口占用契约在执行入口同样成立：合并执行占 B 份块表窗口，
    # 手搓蓝图与外部 wave 不经过 compile_llama2 的校验，这里断言同一不变量。
    batch = compiled.batch_size
    if batch > 1:
        limit = min(
            compiled.num_parallel_slots,
            compiled.act_pool_slots,
            min(spec.block_table_slots for spec in compiled.kv_specs.values()),
        )
        if batch > limit:
            raise ValueError(
                f"batch_size={batch} 超过并发窗口上限 {limit}（num_parallel_slots="
                f"{compiled.num_parallel_slots}，act_pool_slots="
                f"{compiled.act_pool_slots}）：合并执行会写越限的块表窗口，"
                "蓝图声明与 batch_size 矛盾")

    # 执行前契约：真实行的 prompt 超过编译包络要在任何 KV 分配前拒绝
    # （与 `prefill_chunk` 同一入口），此时影子行、块表写入和计划提交
    # 都还没发生，失败不留下半执行状态。
    for slot in wave:
        if not slot.is_prefill_done:
            check_prefill_length(compiled, len(slot.prompt_ids))

    groups: dict[tuple[str, int], list[RequestSlot]] = {}
    for slot in wave:
        phase = "decode" if slot.is_prefill_done else "prefill"
        # 跨仓物理组契约（round07 问题 1）的兼容键：decode 行各带自己的
        # position/KV 历史，prompt 长度不是兼容条件（GeneSim 侧 decode 恒
        # tq=1 同键凑组），长度键记 0 占位、decode 分支不消费；prefill 的
        # 整批绑定共享 num_tokens 与采样下标，只并等长行。
        length = 0 if phase == "decode" else len(slot.prompt_ids)
        groups.setdefault((phase, length), []).append(slot)
    # 组宽以 B_max 为上限。动态 decode 的末组直接绑定实际行数；静态
    # prefill/旧 decode 的末组才由 `_exec_group_batched` 补影子。
    for (phase, length), group in groups.items():
        for start in range(0, len(group), batch):
            _exec_group_batched(compiled, hal, group[start:start + batch],
                                phase, length, causal_mask_of,
                                sample_fn=sample_fn)


def _exec_group_batched(
    compiled,
    hal,
    group: list[RequestSlot],
    phase: str,
    length: int,
    causal_mask_of,
    *,
    sample_fn,
) -> None:
    """按阶段及兼容键执行一组真实行，只给真实行采样。

    decode 行各带自己的 position/KV 历史，prompt 长度不是兼容条件。新产物
    按实际行数绑定动态 B；旧静态 decode 与 prefill 仍按编译包络补齐执行。
    prefill 的整批绑定共享 num_tokens 与采样下标，只并实际长度一致的行。
    """
    batch = compiled.batch_size
    dynamic_decode = phase == "decode" and getattr(
        compiled, "decode_dynamic_batch", False)
    rows = list(group)
    if not dynamic_decode:
        rows += [replace(group[0]) for _ in range(batch - len(group))]

    # 1. 逐行确保 KV 块并把块表写进各自的块表窗口（行 b 用窗口 b）。
    for row_index, slot in enumerate(rows):
        total = slot.valid_len + 1 if phase == "decode" else length
        slot.blocks.ensure(_blocks_for(total, compiled.kv_slot_tokens))
        _write_block_table(compiled, hal, slot, slot_index=row_index)

    # 2. 按阶段绑定。动态 decode 用真实行数；prefill 仍按编译包络
    #    [B_max, T_max] 补齐，因果掩码挡住补齐列，采样只取真实长度处。
    if phase == "decode":
        values = {
            "input_ids": torch.tensor(
                [[slot.generated[-1]] for slot in rows], dtype=torch.long),
            "causal_mask": causal_mask_of(1, batch_size=len(rows)),
            "position_ids": torch.tensor(
                [[slot.valid_len] for slot in rows], dtype=torch.long),
        }
        pos = [slot.valid_len for slot in rows]
        num_tokens = 1
        plan = _window_plan(compiled, "decode", 0)
        output_cmd_id = compiled.decode.output_cmd_id
    else:
        envelope = compiled.prefill_seq_len
        values = {
            "input_ids": torch.zeros((batch, envelope), dtype=torch.long),
            "causal_mask": causal_mask_of(envelope, batch_size=batch),
            "position_ids": torch.arange(
                envelope, dtype=torch.long).unsqueeze(0).repeat(batch, 1),
        }
        for row_index, slot in enumerate(rows):
            values["input_ids"][row_index, :length] = torch.tensor(
                list(slot.prompt_ids), dtype=torch.long)
        pos = [0] * batch
        num_tokens = length
        plan = _prefill_plan(compiled, 0)
        output_cmd_id = compiled.prefill.output_cmd_id

    # 3. 执行窗口 0 计划并逐行采样。动态 decode 绑定实际 B；包络路径的
    #    影子行在 rows 尾部，不参与采样，num_tokens 仍限制每行 KV 写入。
    events = execute_plan(
        plan, hal, ctx=ExecutionContext(lane_key=0),
        values=values, pos=pos, num_tokens=num_tokens,
        batch_size=len(rows) if dynamic_decode else None,
        causal_mask_standard=True, envelope_shapes=not dynamic_decode)
    logits = np.asarray(hal.wait(events[output_cmd_id]))
    for offset, slot in enumerate(group):
        if phase == "decode":
            slot.valid_len += 1
            token = sample_fn(logits[offset, -1])
        else:
            slot.valid_len = length
            slot.is_prefill_done = True
            token = sample_fn(logits[offset, length - 1])
        slot.generated.append(token)


def _prefill_plan(compiled, slot_index: int):
    """取 prefill 第 `slot_index` 号窗口的计划。

    窗口计划运行期按模板物化（runtime/materialize.py）；手搓蓝图没有模板
    时退回编译产物本身的窗口 0 计划。
    """
    if compiled.prefill_window_template is not None:
        return materialize(compiled.prefill_window_template, slot_index)
    return compiled.prefill.plan


def _window_plan(compiled, phase: str, slot_index: int):
    """取某阶段第 `slot_index` 号窗口的计划。

    窗口计划运行期按模板物化；手搓蓝图没有模板时退回窗口 0 计划。
    """
    template = getattr(compiled, f"{phase}_window_template", None)
    if template is not None:
        return materialize(template, slot_index)
    return getattr(compiled, phase).plan


def plan_wave(slots: list[T], *, width: int) -> list[list[T]]:
    """默认 FCFS 组 wave 策略：按顺序把 slots 连续切成每组至多 width 个。"""
    if width < 1:
        raise ValueError(f"wave 宽度必须 >= 1，got {width}")
    return [slots[start:start + width] for start in range(0, len(slots), width)]


def kv_blocks_needed(slots: list[RequestSlot], kv_slot_tokens: int) -> int:
    """这批 slot 本步要新申请的 KV 块数：decode 一步至多长一块（跨块边界才算），
    未 prefill 的按整段 prompt 长块，口径与 ensure 一致并扣除已持有块数。"""
    needed = 0
    for slot in slots:
        if slot.is_prefill_done:
            if slot.valid_len % kv_slot_tokens == 0:
                needed += 1
        else:
            needed += max(
                0, _blocks_for(len(slot.prompt_ids), kv_slot_tokens)
                - len(slot.blocks.slots))
    return needed


def run_one_step(
    compiled,
    hal,
    table: RequestTable,
    causal_mask_of,
    *,
    sample_fn=None,
    parallel_slots: int | None = None,
    waves: list[list[RequestSlot]] | None = None,
) -> list[tuple[str, list[int]]]:
    """对表中每个活跃请求各执行一步，返回刚生成完毕的 (request_id, tokens)。

    wave 默认按 FCFS 组成（`plan_wave`）；外部批处理器（如 vLLM）可用 `waves`
    直接给定，此时原样执行。B=1 时 wave 内并发、wave 之间串行，每个请求用
    wave 内自己的窗口（激活区与块表都不相交）。B_max>1 时 wave 只决定谁
    执行：本步全部 wave 摊平成待执行集合，按 B_max 跨 wave 切块；动态 decode
    使用实际组宽，prefill 与旧静态 decode 再补影子，窗口占用不超过 B_max。
    """
    slots = table.active_slots()
    results: list[tuple[str, list[int]]] = []
    pending: list[RequestSlot] = []
    for slot in slots:
        if slot.generated and slot.generated[-1] == slot.eos_id:
            results.append((slot.request_id, list(slot.generated)))
        else:
            pending.append(slot)

    max_windows = getattr(compiled, "num_parallel_slots", 1)
    batch_size = getattr(compiled, "batch_size", 1)
    if waves is None:
        width = parallel_slots if parallel_slots is not None else max_windows
        caps = [width, max_windows, len(pending)] if pending else [1]
        if batch_size > 1:
            # 静态 B 的默认波宽以 B 为有效上限：更宽的 wave 也只会被切块，
            # 提前组宽一点没有意义（组内防线在 step_wave_batched）。
            caps.append(batch_size)
        width = max(1, min(caps))
        waves = plan_wave(pending, width=width)
        # 自管池将耗尽时从尾部收窄 wave，装不下的请求本步不执行、下一步再试；
        # wave 串行执行，先放行的 wave 要扣的块记进 reserved，后续 wave 对照
        # 的是扣留后的余量，否则都按步初快照放行会执行中段耗尽。单行波同样
        # 按 free-reserved 判定：收窄后仍装不下、且这一行独占全池也装不下
        # （已持有 + 需求超池总容量）才是容量配置错误，保留执行让 ensure
        # 报错；只是被前波挤占的整波推迟本步不执行、不占 reserved。
        if table.kv_slots_free() is not None:
            total = table.kv_slots_total()
            reserved = 0
            kept: list[list[RequestSlot]] = []
            for wave in waves:
                while (len(wave) > 1
                       and kv_blocks_needed(wave, compiled.kv_slot_tokens)
                       > table.kv_slots_free() - reserved):
                    wave.pop()
                need = kv_blocks_needed(wave, compiled.kv_slot_tokens)
                if (need > table.kv_slots_free() - reserved
                        and len(wave[0].blocks.slots) + need <= total):
                    continue
                reserved += need
                kept.append(wave)
            waves = kept
    if batch_size == 1:
        for wave in waves:
            if len(wave) > max_windows:
                raise ValueError(
                    f"wave 长度 {len(wave)} 超过并行窗口数 {max_windows}，"
                    "外部给定的 wave 太宽")
    else:
        # B_max>1 的物理组在整个待执行集合上跨 wave 凑组。动态 decode
        # 绑定实际组宽，prefill 与旧静态 decode 才补影子；单次执行占用
        # 不超过 B_max 个窗口，外部超宽 wave 由切块层保证不越界。
        rows = [slot for wave in waves for slot in wave]
        step_wave_batched(
            compiled, hal, rows, causal_mask_of, sample_fn=sample_fn)
        return results
    if any(len(wave) > 1 for wave in waves):
        executor = table.step_executor(max_windows)
        for wave in waves:
            futures = [
                executor.submit(
                    step_request, compiled, hal, slot, causal_mask_of,
                    sample_fn=sample_fn, slot_index=index)
                for index, slot in enumerate(wave)
            ]
            for future in futures:
                future.result()
    else:
        for wave in waves:
            for slot in wave:
                step_request(compiled, hal, slot, causal_mask_of, sample_fn=sample_fn)
    return results


def available_windows(compiled, table: RequestTable) -> int:
    """当前还能并发接入的窗口数：并行窗口上限与空闲请求槽取小。"""
    return min(getattr(compiled, "num_parallel_slots", 1), table.num_free)


def execute_plan(plan: ExecutionPlan, hal, *, ctx=None,
                 values: dict[str, object] | None = None,
                 pos: int | None = None,
                 num_tokens: int | None = None,
                 batch_size: int | None = None,
                 causal_mask_standard: bool = False,
                 envelope_shapes: bool = False) -> dict[int, object]:
    """执行计划并返回按命令编号索引的事件。

    提交经 `EventScheduler` 在后台线程按计划序进行：`hal.submit` 内部会让
    每个 worker 先等自己的依赖完成，主线程拿事件表按需等待即可。
    `ctx` 非空时输入值、事件表和泳道都走该上下文，多个请求才能同时在飞；
    为空时沿用全局事件表，保持单请求语义。
    `causal_mask_standard` 声明本次传入的掩码就是标准因果掩码，注意力内核
    据此走融合路径；自定义掩码（滑动窗口、bias）不要置位。
    `envelope_shapes` 声明本次执行按编译包络形状跑，不绑定符号或收缩通信；
    否则 `num_tokens` 和 `batch_size` 分别绑定符号 T、B。包络执行时
    `num_tokens` 仍限制每行 KV 写入行数。
    """
    if causal_mask_standard:
        values = {**(values or {}), "causal_mask_standard": True}
    if ctx is None:
        hal.reset_events()
        hal.bind_inputs(values or {}, pos=pos, num_tokens=num_tokens,
                        batch_size=batch_size, envelope_shapes=envelope_shapes)
    else:
        ctx.events.clear()
        ctx.values = values or {}
        ctx.pos = pos
        ctx.num_tokens = num_tokens
        ctx.batch_size = batch_size
        ctx.envelope_shapes = envelope_shapes
    from runtime.scheduler import EventScheduler
    return EventScheduler(plan, hal, ctx).run()


def run_decode_loop(
    compiled,
    hal,
    *,
    prompt_ids,
    max_new_tokens: int,
    eos_id: int,
    sample_fn,
    causal_mask_of,
) -> list[int]:
    """执行预填充和逐 token 解码，返回新生成的 token 编号。

    B_max>1 时唯一真实行也经 `run_one_step` 批量编排：prefill 按包络补影子，
    decode 绑定实际一行；B=1 保持逐请求原路径。
    """
    prompt = list(prompt_ids) if not hasattr(prompt_ids, "tolist") else prompt_ids.reshape(-1).tolist()
    table = RequestTable(1, compiled.kv_pool_slots)
    slot = table.add_request("decode", prompt, eos_id=eos_id)

    if getattr(compiled, "batch_size", 1) > 1:
        for _ in range(max_new_tokens):
            run_one_step(compiled, hal, table, causal_mask_of,
                         sample_fn=sample_fn)
            if slot.generated[-1] == eos_id:
                break
        generated = list(slot.generated)
    else:
        generated = [step_request(compiled, hal, slot, causal_mask_of, sample_fn=sample_fn)]
        for _ in range(max_new_tokens - 1):
            if generated[-1] == eos_id:
                break
            generated.append(
                step_request(compiled, hal, slot, causal_mask_of, sample_fn=sample_fn))
    table.free_slot(slot.request_id)
    return generated


def _blocks_for(n_tokens: int, slot_tokens: int) -> int:
    """覆盖 n_tokens 个 token 需要的块数。"""
    return -(-n_tokens // slot_tokens)


def _write_block_table(compiled, hal, slot: RequestSlot, slot_index: int = 0) -> None:
    """把本请求的块表写进每台 DPU 的第 `slot_index` 份块表缓冲。"""
    for spec in compiled.kv_specs.values():
        write_block_table(spec, hal, slot.blocks.slots, slot_index)


def _as_batch_tensor(ids: list[int]):
    """token id 列表 -> `[1, len(ids)]` 的 int64 张量（图 placeholder 期望的形状）。"""
    return torch.tensor([ids], dtype=torch.long)

"""把 PIM 静态编译后端接入 vLLM V1 的 Worker。

分工：vLLM 负责 HTTP/调度/连续批处理，本模块负责把每步的
`SchedulerOutput` 翻译成 PIM 的逐请求执行。核心约束：

- KV 分成固定大小的块，每块容纳 `block_size` 个 token；每台 DPU 只有一份块表
  缓冲，每步由 host 覆盖，请求通过它间接寻址。**块号由 vLLM 分配**：新请求用
  `block_ids`，cached 请求追加 `new_block_ids`，抢占恢复时整段替换。PIM 只按
  这些块号写块表，不再自建物理槽池。
- 块池大小默认按 MRAM 剩余空间自动定容（上限 `max_num_seqs × 每请求块数 + 1`，
  多出的一块留给 vLLM 启动时永久占用的 null 块），`PIM_KV_POOL_SLOTS` 可覆盖；
  结果通过 `determine_available_memory` 报给 vLLM，使其分到的块号恰好落在池内。
- 采样在主机侧完成（`backend/sampling.py`）：支持贪心、温度、top-k/top-p、
  三种惩罚、seed 与 logprobs；未实现的采样参数显式报错。
- 能力矩阵在启动期（`validate_engine_config`）与请求期
  （`validate_new_request` / `validate_scheduler_output`）校验，不支持的能力
  不会静默算错。
- 架构白名单在 `backend/architectures.py`：目前有 Llama 与 Qwen2/Qwen3（含 GQA 与标准
  RoPE），其它架构、位置缩放与滑窗注意力在启动期拒绝。
- 运行时指标由 `PIM_LOG_STEPS` 每 N 步打印一行，`PIM_PROFILE=1` 在退出时打印
  请求级调度报告与各 DPU 忙碌时间。
"""

from __future__ import annotations

import atexit
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput
from vllm.v1.worker.worker_base import WorkerBase

from backend.architectures import ARCHITECTURES
from backend.hal_numpy import NumpyBackend, NumpyBackendConfig
from backend.metrics import StepStats
from backend.sampling import RequestSampler, SampleResult, SamplingConfig
from contracts.op_contract import DPU_MRAM_BYTES, DPU_SYS_RESERVE_BYTES
from memory.mem_planner import default_site_capacity
from runtime.compile import causal_mask_of, compile_llama2, load_weights
from runtime.executor import RequestTable, plan_wave, prefill_chunk, step_request
from runtime.kernels import register_all
from runtime.sched_policy import cost_aware_width, fill_width, parse_width_costs

logger = init_logger(__name__)


@dataclass
class _ShadowState:
    """retain 挂起的请求快照：影子块号与挂起时的 KV 有效长度。

    `drained` 是已拷进当前块表前缀的影子块数：影子第 i 块对应块表第 i 块，
    恢复时块表整段替换后从头重拷。
    """

    blocks: list[int]
    valid_len: int
    drained: int = 0


def vllm_compile_capacity(num_dpus: int, mram_bytes: int,
                          sys_reserve_bytes: int):
    """vLLM 编译期的容量与硬件配置，与主链共用同一工厂。"""
    return default_site_capacity(
        num_dpus=num_dpus, num_tasklets=4, mram_bytes=mram_bytes,
        sys_reserve_bytes=sys_reserve_bytes)


def _unsupported(param: str, current, supported: str, advice: str) -> ValueError:
    """统一「能力不支持」的报错格式：参数、当前值、PIM 支持范围、建议做法。"""
    return ValueError(
        f"{param}={current!r} 不受支持；PIM 支持 {supported}；建议 {advice}")


def validate_engine_config(
    *, parallel_config, lora_config, speculative_config, model_config,
    scheduler_config, prefill_seq_len: int,
) -> None:
    """启动期校验引擎级能力矩阵，把「静默算错」提前成「启动即失败」。"""
    tp = parallel_config.tensor_parallel_size
    if tp != 1:
        raise _unsupported(
            "tensor_parallel_size", tp, "1",
            "去掉 --tensor-parallel-size；PIM 内部已按 DPU 做张量并行")
    pp = parallel_config.pipeline_parallel_size
    if pp != 1:
        raise _unsupported(
            "pipeline_parallel_size", pp, "1", "去掉 --pipeline-parallel-size")
    if lora_config is not None:
        raise _unsupported(
            "lora_config", "已设置", "未设置（None）",
            "去掉 --enable-lora / --lora-modules")
    if speculative_config is not None:
        raise _unsupported(
            "speculative_config", "已设置", "未设置（None）",
            "去掉 --speculative-model / --num-speculative-tokens")
    quantization = getattr(model_config, "quantization", None)
    if quantization is not None:
        raise _unsupported(
            "quantization", quantization, "未量化（None）",
            "去掉 --quantization，用 fp16 权重")
    if model_config.dtype != torch.float16:
        raise _unsupported(
            "dtype", model_config.dtype, "float16", "加 --dtype float16")
    model_type = getattr(model_config.hf_config, "model_type", None)
    if model_type not in ARCHITECTURES:
        raise _unsupported(
            "model_type", model_type, "、".join(ARCHITECTURES),
            "换用受支持架构的权重目录")
    # 编译器只实现标准 RoPE 与全注意力，带窗口或缩放位置的模型会静默算错。
    rope_scaling = getattr(model_config.hf_config, "rope_scaling", None)
    if rope_scaling:
        raise _unsupported(
            "rope_scaling", rope_scaling, "未设置（标准 RoPE）",
            "换用不做位置插值/缩放的权重目录")
    # Qwen2 配置里默认带滑窗长度，只有 `use_sliding_window` 打开时才算滑窗。
    uses_window = getattr(model_config.hf_config, "use_sliding_window", True)
    sliding_window = getattr(model_config.hf_config, "sliding_window", None)
    if sliding_window and uses_window:
        raise _unsupported(
            "sliding_window", sliding_window, "未设置（全注意力）",
            "换用全注意力模型的权重目录")
    # 分块 prefill 每步最多调度 max_num_batched_tokens 个 token，这一段的长度
    # 不能超过 prefill 编译包络（T_max），否则没有图能跑。
    if scheduler_config.enable_chunked_prefill:
        limit = scheduler_config.max_num_batched_tokens
        if limit > prefill_seq_len:
            raise ValueError(
                f"max_num_batched_tokens={limit} 超过 prefill 编译包络 "
                f"{prefill_seq_len}；一个 prefill 分块不超过这个预算，"
                f"建议调小 --max-num-batched-tokens 或调大 PIM_PREFILL_SEQ_LEN")


def validate_scheduler_output(scheduler_output) -> None:
    """每步调度结果的能力校验：结构化输出要在采样时受语法约束，PIM 做不到。"""
    if (scheduler_output.has_structured_output_requests
            or scheduler_output.pending_structured_output_tokens):
        raise _unsupported(
            "structured_output", True, "无语法约束的采样",
            "去掉 guided_decoding / response_format / structured_outputs")


def validate_new_request(req) -> None:
    """新请求接入前的能力校验，让不支持的输入在第一步之前失败。"""
    if getattr(req, "lora_request", None) is not None:
        raise _unsupported(
            "lora_request", "非空", "空（None）", "去掉请求里的 LoRA 适配器")
    if getattr(req, "prompt_token_ids", None) is None:
        raise _unsupported(
            "prompt_token_ids", None, "token id 列表",
            "改用文本或 prompt_token_ids 输入；不支持 prompt_embeds")
    if getattr(req, "mm_features", None):
        raise _unsupported(
            "mm_features", "非空", "空列表", "只提交纯文本请求")


class PIMWorker(WorkerBase):
    """用 NumpyBackend 跑编译好的模型蓝图，承接 vLLM 的调度结果。"""

    def __init__(self, vllm_config, local_rank=0, rank=0,
                 distributed_init_method="", is_driver_worker=True) -> None:
        super().__init__(vllm_config, local_rank, rank,
                         distributed_init_method, is_driver_worker)
        self.num_request_slots = int(self.scheduler_config.max_num_seqs)
        # 同一步并发的请求窗口数：不设环境变量时由编译期按 MRAM 剩余空间定，
        # 默认取 2 个窗口，放不下就减到 1。
        raw_parallel = os.environ.get("PIM_PARALLEL_SLOTS")
        self.num_parallel_slots: int | None = int(raw_parallel) if raw_parallel else None
        # 显式给出必须是正整数：0/-1 是非法声明而不是缺省，这里先拒，
        # 不让零值流进 init_device 的线程池配置或编译入口的默认值。
        if self.num_parallel_slots is not None and self.num_parallel_slots < 1:
            raise ValueError(
                f"PIM_PARALLEL_SLOTS={raw_parallel} 必须为正整数；"
                "不设该变量才按编译期自动定容")
        # 动态图编译：单张符号 T 图 + 运行期窗口物化；
        # PIM_ACT_POOL_SLOTS 覆盖激活窗口池深（默认 8）。
        raw_pool = os.environ.get("PIM_ACT_POOL_SLOTS")
        self.act_pool_slots = int(raw_pool) if raw_pool else None
        self.kv_slot_tokens = int(self.cache_config.block_size)
        self.max_seq = int(self.model_config.max_model_len)
        # prefill 图的编译包络 T_max（运行期按实际长度绑定形状）。
        self.prefill_seq_len = int(
            os.environ.get("PIM_PREFILL_SEQ_LEN", self.max_seq))
        if self.prefill_seq_len > self.max_seq:
            raise ValueError(
                f"PIM_PREFILL_SEQ_LEN={self.prefill_seq_len} 超过 max_model_len={self.max_seq}")
        self.num_dpus = int(os.environ.get("PIM_NUM_DPUS", "4"))
        # 默认值取容量契约（8 GiB）；PIM_MRAM_BYTES 只作显式覆盖。
        self.mram_bytes = int(os.environ.get(
            "PIM_MRAM_BYTES", str(DPU_MRAM_BYTES)))
        # 交给 vLLM 的块池大小，决定了它可能分配出的块号范围。不设环境变量时
        # 编译期按 MRAM 剩余空间自动定容，上限是「并发上限 × 每请求块数 + 1」，
        # 多出的一块留给 vLLM 启动时永久占用的 null 块。
        raw = os.environ.get("PIM_KV_POOL_SLOTS")
        self.kv_pool_slots: int | None = int(raw) if raw else None
        if self.kv_pool_slots is not None and self.kv_pool_slots <= self.blocks_per_slot():
            raise ValueError(
                f"PIM_KV_POOL_SLOTS={self.kv_pool_slots} 装不下一个满长请求"
                f"（需要 {self.blocks_per_slot()} 个块，另留一块给 null 块）")
        # 低水位：物理池比上报给 vLLM 的多留这么多块。vLLM 在它的视图耗尽时
        # 就触发抢占/拒绝准入，比物理耗尽早 watermark 块，即主动低水位；多出的
        # 物理块号（>= 上报数）构成 PIM 私有区，供 retain 挂起时的影子拷贝。
        raw_mark = os.environ.get("PIM_KV_WATERMARK")
        self.kv_watermark = int(raw_mark) if raw_mark else 0
        if self.kv_watermark < 0:
            raise ValueError(f"PIM_KV_WATERMARK={self.kv_watermark} 不能为负")
        # retain 挂起恢复：抢占时把 victim 的 KV 拷进影子块（水位区），恢复时
        # 拷回 vLLM 新给的块号，跳过重算。影子区就是水位块，没水位就没空间。
        self.retain = bool(os.environ.get("PIM_KV_RETAIN"))
        if self.retain and self.kv_watermark < 1:
            raise ValueError("PIM_KV_RETAIN=1 需要水位块做影子区，请设 PIM_KV_WATERMARK >= 1")
        hf = self.model_config.hf_config
        self.eos_id = int(getattr(hf, "eos_token_id", 2) or 2)
        validate_engine_config(
            parallel_config=self.parallel_config,
            lora_config=self.lora_config,
            speculative_config=self.speculative_config,
            model_config=self.model_config,
            scheduler_config=self.scheduler_config,
            prefill_seq_len=self.prefill_seq_len,
        )

        self.hal: NumpyBackend | None = None
        self.compiled = None
        self.table: RequestTable | None = None
        self._executor: ThreadPoolExecutor | None = None
        # 每 N 步打印一行运行时指标；0 表示关闭，关闭时整步不累加。
        self.stats_interval = int(os.environ.get("PIM_LOG_STEPS", "0"))
        self.stats: StepStats | None = None
        # `PIM_PROFILE=1` 时采集请求级调度与各 DPU 忙碌时间，退出时打印报告。
        self._profiler = None
        self._backend_profiler = None
        if os.environ.get("PIM_PROFILE"):
            from scripts.profile_execution import profile_vllm

            self._profiler = profile_vllm(self)
            atexit.register(self._dump_profile)
        # 采样状态按请求号保存：原始 prompt 与已生成 token 分开记，
        # 这样被抢占重放 prefill 后，frequency/presence 惩罚仍按 vLLM 的口径算。
        self._samplers: dict[str, RequestSampler] = {}
        self._prompt_ids: dict[str, list[int]] = {}
        self._output_ids: dict[str, list[int]] = {}
        # 每步选宽策略：fill=现状（按编译默认宽填满），greedy=按窗口池上限
        # 填满，cost_aware=按实测宽度-成本曲线选优（滞回防抖）。
        self.width_policy = os.environ.get("PIM_WIDTH_POLICY", "fill")
        if self.width_policy not in ("fill", "greedy", "cost_aware"):
            raise ValueError(
                f"PIM_WIDTH_POLICY={self.width_policy!r} 未知；"
                "可选 fill / greedy / cost_aware")
        self.width_curve = parse_width_costs(os.environ.get("PIM_WIDTH_COSTS"))
        self._last_width = 1

    # ---- 设备与模型 ----

    def init_device(self) -> None:
        """初始化 NumpyBackend 并注册全部设备内核。"""
        # 编译前还不知道最终窗口数，先按默认值开线程池；它只影响线程数。
        # 零值已在环境解析边界拒绝，这里只有 None 才取默认。
        self.hal = NumpyBackend(NumpyBackendConfig(
            num_dpus=self.num_dpus, mram_bytes_per_dpu=self.mram_bytes,
            num_parallel_slots=(
                self.num_parallel_slots
                if self.num_parallel_slots is not None
                else min(2, self.num_request_slots))))
        register_all(self.hal)
        if os.environ.get("PIM_PROFILE"):
            from scripts.profile_execution import profile_backend

            self._backend_profiler = profile_backend(self.hal)

    def load_model(self) -> None:
        """按架构编译两张图、写入权重、建立请求槽表。"""
        arch = ARCHITECTURES[self.model_config.hf_config.model_type]
        # 不改全局梯度开关：关闭时 torch.export 会导出另一张图。
        model = arch.load(self.model_config.model)
        strategy = arch.strategy(self.num_dpus, model.config)
        hw, hardware = vllm_compile_capacity(
            self.num_dpus, self.mram_bytes,
            int(os.environ.get(
                "PIM_SYS_RESERVE_BYTES", str(DPU_SYS_RESERVE_BYTES))))
        self.compiled = compile_llama2(
            model, strategy, prefill_seq_len=self.prefill_seq_len,
            max_seq=self.max_seq, hw=hw, hardware=hardware,
            num_request_slots=self.num_request_slots,
            kv_slot_tokens=self.kv_slot_tokens,
            kv_pool_slots=self.kv_pool_slots,
            num_parallel_slots=self.num_parallel_slots,
            act_pool_slots=self.act_pool_slots,
        )
        # 自动定容的结果以编译产物为准：vLLM 的块数与窗口数都由它决定。
        # 有水位时上报数 = 物理池 - 水位，物理池不变（影子区在高端块号）。
        self.kv_pool_slots = self.compiled.kv_pool_slots
        self.reported_pool_slots = self.kv_pool_slots - self.kv_watermark
        if self.reported_pool_slots <= self.blocks_per_slot():
            raise ValueError(
                f"水位后上报块数 {self.reported_pool_slots} 装不下一个满长请求"
                f"（需要 {self.blocks_per_slot()} 个块，另留一块给 null 块）；"
                "请调大 PIM_KV_POOL_SLOTS 或调小 PIM_KV_WATERMARK")
        self.num_parallel_slots = self.compiled.num_parallel_slots
        # 影子区 = 水位块（上报视图之外的物理块号），挂起时租给 victim。
        self._shadow: dict[str, _ShadowState] = {}
        self._shadow_free: list[int] = (
            list(range(self.reported_pool_slots, self.kv_pool_slots))
            if self.retain else [])
        # 重算浪费的 token 数（无影子恢复时累计），评测 harness 直接读。
        self.recomputed_tokens = 0
        # 弹性策略的上限取窗口池深（编译期硬上限）；fill 维持编译默认宽，
        # 保证不开策略时行为与旧版逐字节一致。
        template = self.compiled.decode_window_template
        pool_depth = (template.spec.pool if template is not None
                      else self.compiled.num_parallel_slots)
        self.width_cap = (self.num_parallel_slots
                          if self.width_policy == "fill" else pool_depth)
        if self.stats_interval > 0:
            self.stats = StepStats(
                pool_total=self.kv_pool_slots,
                max_width=self.num_parallel_slots,
                window_bytes=self.compiled.act_stride + self.compiled.block_table_bytes,
            )
        load_weights(self.compiled, self.hal)
        # 块号全部由 vLLM 分配，本表只做 host 记账，不再自建物理槽池。
        self.table = RequestTable(self.num_request_slots)

    def _dump_profile(self) -> None:
        """进程退出时打印调度报告与各 DPU 忙碌时间（`PIM_PROFILE=1`）。"""
        from scripts.profile_execution import print_report, print_vllm_report

        print_vllm_report(self._profiler.stop())
        if self._backend_profiler is not None:
            print_report(self._backend_profiler.stop())

    def _record_stats(self, scheduled: dict[str, int], width: int) -> None:
        """每步累加指标，按 `PIM_LOG_STEPS` 的间隔打印一行。"""
        if self.stats is None:
            return
        self.stats.record(scheduled, width=width, requests=self.table.active_slots())
        if self.stats.steps % self.stats_interval == 0:
            logger.info(self.stats.format())

    # ---- KV 缓存记账 ----

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """报一个满注意力的 KV 规格，块尺寸与 vLLM 调度器保持一致。"""
        hf = self.model_config.hf_config
        head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
        return {"pim": FullAttentionSpec(
            block_size=self.cache_config.block_size,
            num_kv_heads=hf.num_key_value_heads,
            head_size=head_dim,
            dtype=torch.float16,
        )}

    def determine_available_memory(self) -> int:
        """报告全局槽池的记账字节数，使 vLLM 分到的块数正好等于槽数。

        有水位时上报的是扣减后的视图：vLLM 的准入与抢占都按它触发，
        物理池高端多出的水位块归 PIM 私有（retain 影子区）。
        """
        spec = next(iter(self.get_kv_cache_spec().values()))
        return self.reported_pool_slots * spec.page_size_bytes

    def blocks_per_slot(self) -> int:
        """一个请求按调度器的块尺寸记账所需的块数。"""
        return -(-self.max_seq // self.kv_slot_tokens)

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """KV 已在编译期静态分配，这里只校验 vLLM 记下的块数与预期一致。

        vLLM 0.14 先调 `load_model` 再调 `determine_available_memory`，但
        `kv_pool_slots` 在 `__init__` 就算好，不依赖调用顺序。显式设置
        `num_gpu_blocks_override` 会改变块数，导致这里启动失败。
        """
        expected = self.reported_pool_slots
        if kv_cache_config.num_blocks != expected:
            raise RuntimeError(
                f"vLLM 分配 {kv_cache_config.num_blocks} 个 block，"
                f"预期 {expected}（PIM_KV_POOL_SLOTS）")

    def initialize_cache(self, num_gpu_blocks: int, num_cpu_blocks: int) -> None:
        """块数校验已在 `initialize_from_config` 完成，这里无需再分配。"""

    def compile_or_warm_up_model(self) -> None:
        """静态编译模型无需预热。"""

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    # ---- 每步执行 ----

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        """翻译 vLLM 的调度结果，逐请求跑一步，返回本步采样的 token。"""
        for req_id in scheduler_output.finished_req_ids:
            self._forget_request(req_id)
            self.table.free_slot(req_id)
        validate_scheduler_output(scheduler_output)
        # 抢占挂起：vLLM 本步收回的请求还没被调度，先把它仍在块表里的 KV
        # 拷进影子区（retain 开启时），块号随时可能被 vLLM 复用。
        for req_id in scheduler_output.preempted_req_ids or ():
            self._retain_victim(req_id)
        for req in scheduler_output.scheduled_new_reqs:
            self._add_request(req)
        self._sync_cached(scheduler_output)

        req_ids = list(scheduler_output.num_scheduled_tokens)
        scheduled = dict(scheduler_output.num_scheduled_tokens)
        for req_id in req_ids:
            req = self.table.get(req_id)
            # retain 恢复的请求在重放窗口内会带多 token 的「prefill」调度，
            # 这些 token 已在本机 KV 里，不算解码步违规。
            if (req.is_prefill_done and not req.replay_remaining
                    and scheduled[req_id] != 1):
                raise RuntimeError(
                    f"请求 {req_id} 解码步调度了 {scheduled[req_id]} 个 token，只支持 1 个")

        # logprobs 的宽度按整批取最大值，与 vLLM 的 Sampler 一致。
        logprobs_width = self._max_logprobs_width(req_ids)
        # 按选宽策略定本步宽度，再用 plan_wave 分 wave；wave 内每个请求
        # 用自己的窗口同时执行。
        sampled: list[list[int]] = []
        results: list[SampleResult | None] = []
        if not req_ids:
            width = 1
        elif self.width_policy == "cost_aware":
            width = cost_aware_width(
                len(req_ids), self.width_cap, self._last_width,
                self.width_curve)
        else:
            width = fill_width(len(req_ids), self.width_cap)
        self._last_width = width
        if width <= 1:
            for req_id in req_ids:
                token, result = self._step(req_id, 0, logprobs_width, scheduled[req_id])
                sampled.append([] if token is None else [token])
                results.append(result)
        else:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.num_parallel_slots)
            for wave in plan_wave(req_ids, width=width):
                futures = [
                    self._executor.submit(
                        self._step, req_id, index, logprobs_width, scheduled[req_id])
                    for index, req_id in enumerate(wave)
                ]
                for future in futures:
                    token, result = future.result()
                    sampled.append([] if token is None else [token])
                    results.append(result)

        self._record_stats(scheduled, width)
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=self._logprobs_lists(results),
            prompt_logprobs_dict={rid: None for rid in req_ids},
        )

    def _add_request(self, vllm_req) -> None:
        """注册新请求的采样状态与 vLLM 分配的块号。

        `num_computed_tokens` 是前缀缓存命中的长度：这段 KV 已经在共享块里，
        本请求只从它之后开始写，否则会覆盖别的请求正在用的块。
        """
        validate_new_request(vllm_req)
        if vllm_req.sampling_params is None:
            raise ValueError(f"请求 {vllm_req.req_id} 没有采样参数，PIM 后端只支持生成任务")
        config = SamplingConfig.from_vllm(vllm_req.sampling_params)
        req = self.table.add_request(
            vllm_req.req_id, list(vllm_req.prompt_token_ids), eos_id=self.eos_id,
            block_ids=list(vllm_req.block_ids[0]))
        req.valid_len = int(vllm_req.num_computed_tokens)
        self._samplers[vllm_req.req_id] = RequestSampler(config)
        self._prompt_ids[vllm_req.req_id] = list(vllm_req.prompt_token_ids)
        self._output_ids[vllm_req.req_id] = []

    def _forget_request(self, req_id: str) -> None:
        """请求结束时清掉采样状态与影子快照；未注册过的请求号直接忽略。"""
        self._samplers.pop(req_id, None)
        self._prompt_ids.pop(req_id, None)
        self._output_ids.pop(req_id, None)
        shadow = self._shadow.pop(req_id, None)
        if shadow is not None:
            self._shadow_free.extend(shadow.blocks)

    def _max_logprobs_width(self, req_ids: list[str]) -> int | None:
        """本步需要返回的 top-k 宽度；没有请求要 logprobs 时返回 None。"""
        widths = [
            self._samplers[req_id].config.logprobs
            for req_id in req_ids
            if self._samplers[req_id].config.logprobs is not None
        ]
        return max(widths) if widths else None

    @staticmethod
    def _logprobs_lists(results: list[SampleResult | None]) -> LogprobsLists | None:
        """把逐请求结果拼成 vLLM 的 LogprobsLists；没有请求要时返回 None。"""
        requested = [r for r in results if r is not None and r.logprob_token_ids is not None]
        if not requested:
            return None
        width = max(len(r.logprob_token_ids) for r in requested)
        token_ids = np.zeros((len(results), width), dtype=np.int32)
        logprobs = np.zeros((len(results), width), dtype=np.float32)
        ranks = np.zeros(len(results), dtype=np.int32)
        for index, result in enumerate(results):
            if result is None or result.logprob_token_ids is None:
                continue
            count = len(result.logprob_token_ids)
            token_ids[index, :count] = result.logprob_token_ids
            logprobs[index, :count] = result.logprobs
            ranks[index] = result.rank
        return LogprobsLists(token_ids, logprobs, ranks, None)

    def _step(
        self, req_id: str, window_index: int = 0, logprobs_width: int | None = None,
        scheduled: int | None = None,
    ) -> tuple[int | None, SampleResult | None]:
        """执行一个请求的一步，使用第 `window_index` 号激活/块表窗口。

        prefill 未完成时只写 KV、不采样，返回 `(None, None)`：vLLM 对还在
        prefill 的请求期望空 token 列表。retain 恢复的重放窗口同理：vLLM
        认为 vllm_computed=0 会整段重排，这些 token 已在本机 KV 里，直接吃掉
        调度额度、不执行也不采样。
        """
        req = self.table.get(req_id)
        if req.replay_remaining > 0:
            # vLLM 的整段重排调度里，已在本机 KV 的部分直接吃掉；但重放
            # 末行必须真正执行并采样——vLLM 在 vllm_computed 顶到 num_tokens 的
            # 那一步等着收 token，全吃空会让它永远排空步（死循环）。
            eat = min(int(scheduled or 0), req.replay_remaining)
            req.replay_remaining -= eat
            left = int(scheduled or 0) - eat
            if left > 0:
                if req.is_prefill_done:
                    return self._decode_step(req, window_index, logprobs_width)
                return self._prefill_step(req, left, window_index, logprobs_width)
            return None, None
        if not req.is_prefill_done:
            return self._prefill_step(req, scheduled, window_index, logprobs_width)
        return self._decode_step(req, window_index, logprobs_width)

    def _prefill_step(
        self, req, scheduled: int | None, window_index: int,
        logprobs_width: int | None,
    ) -> tuple[int | None, SampleResult | None]:
        """跑一段 prefill；本段跑完整个 prompt 才采样。"""
        pos = req.valid_len
        remaining = len(req.prompt_ids) - pos
        if scheduled is None or scheduled > remaining:
            scheduled = remaining
        chunk = req.prompt_ids[pos:pos + scheduled]
        logits = prefill_chunk(
            self.compiled, self.hal, req, chunk, pos, causal_mask_of,
            window_index=window_index)
        if req.valid_len < len(req.prompt_ids):
            return None, None
        req.is_prefill_done = True
        token, result = self._sample(req, logits[0, len(chunk) - 1], logprobs_width)
        # 首个生成 token 也要记进 req，解码步拿它当输入。
        req.generated.append(token)
        return token, result

    def _decode_step(
        self, req, window_index: int, logprobs_width: int | None,
    ) -> tuple[int, SampleResult]:
        """解码一个 token：把上一步的 token 喂进去，采样出下一个。"""
        captured: list[SampleResult] = []

        def sample_fn(logits) -> int:
            token, result = self._sample(req, logits, logprobs_width)
            captured.append(result)
            return token

        step_request(
            self.compiled, self.hal, req, causal_mask_of,
            sample_fn=sample_fn, window_index=window_index)
        return captured[-1].token_id, captured[-1]

    def _sample(self, req, logits, logprobs_width: int | None):
        """在主机侧采样一个 token，并记进该请求的输出序列。"""
        result = self._samplers[req.request_id].sample(
            logits, self._prompt_ids[req.request_id],
            self._output_ids[req.request_id], logprobs_width=logprobs_width)
        self._output_ids[req.request_id].append(result.token_id)
        return result.token_id, result

    def _sync_cached(self, scheduler_output: SchedulerOutput) -> None:
        """按 vLLM 的块号刷新 cached 请求；被抢占的请求从头或从缓存长度续算。"""
        cached = scheduler_output.scheduled_cached_reqs
        for index, req_id in enumerate(cached.req_ids):
            req = self.table.get(req_id)
            vllm_computed = cached.num_computed_tokens[index]
            resumed = req_id in cached.resumed_req_ids
            # 抢占恢复：块被 vLLM 收回。有影子快照就把 KV 拷回新块号、跳过
            # 重算（vLLM 仍会整段重排调度，replay_remaining 把它们吃掉）；
            # 否则按它重新给的块重算，命中前缀缓存时从缓存长度接着写。
            if resumed and req_id in self._shadow:
                self._restore_from_shadow(req, cached, index)
                continue
            # 重放窗口内本机 valid_len（影子长度）合法地高于 vLLM 的 vllm_computed，
            # 不是回退状态，不能 reset——否则 retain 被下一步悄悄撤销。
            if (resumed or vllm_computed < req.valid_len) and not req.replay_remaining:
                self.recomputed_tokens += max(0, req.valid_len - vllm_computed)
                req.reset(list(cached.all_token_ids[req_id]), vllm_computed)
            new_blocks = cached.new_block_ids[index]
            if new_blocks:
                # 外层元组按 KV 分组，PIM 只有一组，取第 0 组。
                req.blocks.adopt(list(new_blocks[0]), replace=resumed)
            # 影子还没排空的恢复请求：vLLM 每步追加的新块接着承接影子尾部。
            shadow = self._shadow.get(req_id)
            if shadow is not None and self._drain_shadow(req, shadow):
                self._shadow.pop(req_id)

    def _retain_victim(self, req_id: str) -> None:
        """把被抢占请求的最新 KV 原子换进影子块；装不下或未开启时留给重算路径。

        未排空的旧影子尾部（`old.drained` 之后，vLLM 还没给落点的那段 KV
        的唯一副本）拼进新快照复用；已拷进当前块表的旧前缀和超出有效长度
        的旧尾块回池。装不下时放弃 retain（旧快照一并回池），恢复走重算
        ——任何路径下块号都只有一个所有者，不覆盖、不悬空。
        """
        if not self.retain:
            return
        req = self.table.get(req_id)
        old = self._shadow.pop(req_id, None)
        live = list(req.blocks.block_ids)
        # 新快照要盖住 valid_len：当前块表 + 旧影子里还没落到新块号的尾部。
        landed = old.drained if old else 0
        tail_needed = max(
            0, -(-req.valid_len // self.kv_slot_tokens) - len(live))
        tail = old.blocks[landed:landed + tail_needed] if old else []
        stale = (old.blocks[:landed] + old.blocks[landed + tail_needed:]
                 if old else [])
        if len(live) > len(self._shadow_free):
            self._shadow_free.extend(tail)
            self._shadow_free.extend(stale)
            # 放弃 retain 时旧重放凭证随快照一并作废：恢复必须按重算复位，
            # 不能把没有快照的新块继续当已恢复 KV（否则重放吞额度、KV 缺失）。
            req.replay_remaining = 0
            return
        shadow_ids = [self._shadow_free.pop() for _ in range(len(live))]
        self._copy_kv_blocks(live, shadow_ids)
        self._shadow_free.extend(stale)
        self._shadow[req_id] = _ShadowState(
            blocks=shadow_ids + tail, valid_len=req.valid_len)

    def _restore_from_shadow(self, req, cached, index: int) -> None:
        """影子恢复：KV 拷回 vLLM 新给的块号，状态原样续跑，不重算。"""
        shadow = self._shadow[req.request_id]
        new_blocks = cached.new_block_ids[index]
        new_ids = list(new_blocks[0]) if new_blocks else []
        vllm_computed = cached.num_computed_tokens[index]
        req.prompt_ids = list(cached.all_token_ids[req.request_id])
        req.blocks.adopt(new_ids, replace=True)
        # 块表整段替换成新块号：此前拷过的目的块已失效，游标归零重拷。
        shadow.drained = 0
        req.valid_len = max(vllm_computed, shadow.valid_len)
        req.is_prefill_done = req.valid_len >= len(
            self._prompt_ids[req.request_id])
        # vLLM 认为只算了 vllm_computed 个 token，会整段重排到它的 num_tokens；
        # 其中低于影子长度的部分已在本机 KV，重放额度吃掉；末行由 _step
        # 真正执行并采样出下一个 token（协议与重算路径的末行一致）。
        req.replay_remaining = max(0, shadow.valid_len - vllm_computed)
        if self._drain_shadow(req, shadow):
            self._shadow.pop(req.request_id)

    def _drain_shadow(self, req, shadow: _ShadowState) -> bool:
        """把影子块逐块拷进 vLLM 已给的前缀块号，返回是否已全部落位。

        恢复进度以 `shadow.drained` 为准：影子第 i 块只拷进块表第 i 块，
        每次只推进「目的块真实存在」的那一段（块表不足时影子尾部等下一
        步补块再拷）；全部影子块都拷完才回池，跨步未排空的留在影子表里。
        """
        target = min(len(shadow.blocks),
                     -(-min(req.valid_len, shadow.valid_len)
                       // self.kv_slot_tokens))
        available = len(req.blocks.block_ids)
        end = min(target, available)
        if shadow.drained < end:
            self._copy_kv_blocks(
                shadow.blocks[shadow.drained:end],
                req.blocks.block_ids[shadow.drained:end])
            shadow.drained = end
        if shadow.drained >= len(shadow.blocks):
            self._shadow_free.extend(shadow.blocks)
            return True
        return False

    def _copy_kv_blocks(self, src_ids: list[int], dst_ids: list[int]) -> None:
        """按字节把 KV 块从 src 拷到 dst（影子挂起/恢复），逐 DPU 逐块。"""
        for src, dst in zip(src_ids, dst_ids):
            for spec in self.compiled.kv_specs.values():
                base = spec.slots_base + src * spec.slot_bytes
                raw = self.hal.copy_from_dpu(
                    spec.dpu_id, base, (spec.slot_bytes,), np.uint8)
                self.hal.copy_to_dpu(
                    spec.dpu_id, spec.slots_base + dst * spec.slot_bytes, raw)

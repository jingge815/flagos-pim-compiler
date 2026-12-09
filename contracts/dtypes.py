"""元素类型名的唯一真源。

本轮不扩充**计算类型**（需求 §2.3）：不引入 bf16、fp8、亚字节打包。

int4 记 1 字节是**实测事实**而非疏漏：weight_buffer 的字节数等于权重元素数，
值域严格落在 [-8,7]，高 4 位是符号扩展（见 `contracts/gml_quant.py`）。
PyTorch 侧这些张量的 dtype 实际是 int8，所以 `element_size()` 也返回 1 ——
两者一致，这是把 `element_size()` 换成 `dtype_bytes()` 的行为等价前提。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

# 参与计算与落盘的定点/浮点类型。
ELEMENT_DTYPES = frozenset({"int4", "int8", "int16", "int32", "float16", "float32"})

# 索引张量的类型。它们不参与数值计算，但确实出现在图上（input_ids 一路、
# 位置下标），且**占内存**：内存规划要对它们算字节数。不补进真源的话，
# element_size() 改查 dtype 就会在这几个节点上抛错，不是等价重构。
INDEX_DTYPES = frozenset({"int64"})

# 谓词张量的类型。MoE 选中掩码 `selected_mask`（top-k 选中索引 scatter 出的
# bool）以 bool 形式在主机上参与 `where` 选择；它同样只占内存、不参与算术，
# 单列一类。bool 在 PyTorch 里一个元素占 1 字节，与 `element_size()` 一致。
BOOL_DTYPES = frozenset({"bool"})

_DTYPE_BYTES = {"int4": 1, "int8": 1, "int16": 2,
                "int32": 4, "float16": 2, "float32": 4, "int64": 8,
                "bool": 1}


def validate_dtype(name: str) -> None:
    """不在集合内直接抛错（不写防御性兜底）。"""
    if (name not in ELEMENT_DTYPES and name not in INDEX_DTYPES
            and name not in BOOL_DTYPES):
        raise ValueError(
            f"未知元素类型 {name!r}，允许 "
            f"{sorted(ELEMENT_DTYPES | INDEX_DTYPES | BOOL_DTYPES)}")


def dtype_bytes(name: str) -> int:
    """单个元素占几字节。取代散落各处的 `.meta["val"].element_size()`。"""
    validate_dtype(name)
    return _DTYPE_BYTES[name]


# 部署时权重在器件本地存储里的常驻位宽。它与数值类型、GML 容器宽度是三个
# 不同的量：int4 在 GML 里一字节存一个值，GS 编译压缩后器件上只占 4 位。
RESIDENCY_BITS = frozenset({4, 8})


def residency_bytes(numel: int, bits: int) -> int:
    """按常驻位宽折算字节数，张量级别向上取整。"""
    return (numel * bits + 7) // 8


@dataclass(frozen=True)
class WeightResidency:
    """按权重类别给部署常驻位宽；容量核算只认这一项，不改数值类型。"""

    linear: int = 4        # transformer 各线性层
    lm_head: int = 8
    embedding: int = 8     # 词嵌入表

    def __post_init__(self):
        for label, bits in (("linear", self.linear), ("lm_head", self.lm_head),
                            ("embedding", self.embedding)):
            if bits not in RESIDENCY_BITS:
                raise ValueError(f"权重常驻位宽 {label}={bits!r} 不在 {sorted(RESIDENCY_BITS)}")

    def bits_for(self, weight_name: str) -> int | None:
        """按权重名归类；归一化层等小权重返回 None，表示按数值类型占满。"""
        if "lm_head" in weight_name:
            return self.lm_head
        if "embed_tokens" in weight_name:
            return self.embedding
        if "norm" in weight_name:
            return None
        return self.linear

    def to_payload(self) -> dict[str, int]:
        return {"linear": self.linear, "lm_head": self.lm_head, "embedding": self.embedding}

    @classmethod
    def from_payload(cls, payload) -> "WeightResidency":
        if not isinstance(payload, Mapping) or set(payload) != {"linear", "lm_head", "embedding"}:
            raise ValueError(
                f"weight_residency 必须是含 linear、lm_head、embedding 三个键的映射，收到 {payload!r}")
        return cls(**{key: payload[key] for key in ("linear", "lm_head", "embedding")})

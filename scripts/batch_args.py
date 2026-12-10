from __future__ import annotations


def parse_batch_list(text: str) -> tuple[int, ...]:
    """把逗号分隔的 batch/groups 档位解析成正整数元组（去重升序）。"""
    values: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part.isdigit() or int(part) <= 0:
            raise ValueError(f"档位必须是正整数，收到 {text!r}")
        value = int(part)
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError(f"档位列表不能为空：{text!r}")
    return tuple(sorted(values))

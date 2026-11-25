"""验证依赖推导助手经 exec_plan_gen 再导出且语义不变。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from contracts.exec_plan import Access
from runtime import dependency, exec_plan_gen


def test_dependency_helpers_are_reexported() -> None:
    assert exec_plan_gen._deps_of is dependency.deps_of
    assert exec_plan_gen._war_waits is dependency.war_waits
    assert exec_plan_gen.overlap is dependency.overlap


def test_dependency_semantics() -> None:
    first = Access(("dpu", 0), 0, 16)
    second = Access(("dpu", 0), 8, 16)
    other_dpu = Access(("dpu", 1), 0, 16)
    assert dependency.overlap(first, second)
    assert not dependency.overlap(first, other_dpu)

    same_range = {("dpu", 0): [(first, 0), (first, 3)]}
    assert dependency.deps_of([Access(("dpu", 0), 10, 4)], same_range) == [3]
    overlapping = {("dpu", 0): [(first, 0), (second, 3)]}
    assert sorted(dependency.deps_of(
        [Access(("dpu", 0), 10, 4)], overlapping)) == [0, 3]

    pending = {(("dpu", 0), 0): ["reader"]}
    reader_cmds = {("reader", 0): [7]}
    assert dependency.war_waits(
        ("dpu", 0), 0, pending, reader_cmds) == [7]

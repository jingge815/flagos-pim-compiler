"""phase-op-eval 活文档的当前基线一致性校验（round20 问题3）。

文档基线一致性族第 11 次复发的机械收口：techdoc-phase 的核对清单与
表 6 把「当前轮实测计数」从实施文档 7.3 的当轮执行记录派生——手工局部
复制曾在 round14–19 反复留下旧轮次数值（round19 的 796/801 并存）。本
测试落实为逐项文本校验：当前轮次标签与四组通过/跳过计数必须逐一取自
7.3 的当轮记录，techdoc 与实施文档不得并存冲突的当前计数。问题计数不
做机械派生：round16/17 合并处置使 7.1 表行数与评审项数口径不同，强行
求和会制造新的假一致，该维度维持人工核对清单。
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_IMPLEMENT = _REPO / "docs" / "implement-phase-op-eval-20261125.md"
_TECHDOC = _REPO / "docs" / "techdoc-phase-op-eval-20261126.md"


def _implement_current_round_record() -> tuple[str, str]:
    """7.3 的当轮轮次标签与当轮执行记录块（唯一基线来源）。"""
    section = _IMPLEMENT.read_text().split("### 7.3 回归测试结果", 1)[1]
    marker = re.search(r"执行命令与结果（[^）]*?round(\d+)", section)
    assert marker, "实施文档 7.3 缺少当轮执行记录（roundNN）"
    record = section.split("执行命令与结果（", 1)[1]
    return marker.group(1), record


def _count(record: str, pattern: str) -> str:
    """从当轮记录提取一组计数的原文（如「2532 passed，9 skipped」）。"""
    found = re.search(pattern, record)
    assert found, f"实施文档 7.3 当轮记录缺 {pattern}"
    return found.group(0)


def test_techdoc_current_counts_follow_implement_record():
    round_n, record = _implement_current_round_record()
    techdoc = _TECHDOC.read_text()
    quick = _count(record, r"主仓快速回归[^：]*：\*\*\d+ passed，\d+ skipped，0 failed\*\*")
    genesim = _count(record, r"genesim 受影响面八文件[^：]*：\*\*\d+ passed，0 failed\*\*")
    affected = _count(record, r"主仓受影响面[^：]*：\*\*\d+ passed，\d+ skipped，0 failed\*\*")
    new_six = _count(record, r"主仓新增六文件[^：]*：\*\*\d+ passed，0 failed\*\*")

    # 核对清单「验证命令来源」行：四组计数逐项与 7.3 当轮记录一致。
    checklist = _table_row(techdoc, "验证命令来源")
    for group in (quick, genesim, affected, new_six):
        numbers = re.findall(r"\d+", group)
        for number in numbers:
            assert number in checklist, (
                f"核对清单缺少 7.3 当轮计数 {number}（{group}）——techdoc "
                "当前计数与实施记录并存冲突")

    # 轮次基线：核对清单取 round{N} 修复后终态，不得停留在上一轮。
    baseline = _table_row(techdoc, "轮次基线")
    assert f"round{round_n}" in baseline, (
        f"核对清单轮次基线未取当前 round{round_n}")

    # 表 6 的 genesim 受影响面行：结果列的 passed 数与 7.3 一致（round19
    # 的 796/801 并存即此格残留）。
    genesim_passed = re.search(r"(\d+) passed", genesim).group(1)
    genesim_row = _table_row(techdoc, "genesim 受影响面回归")
    assert f"{genesim_passed} passed" in genesim_row, (
        f"表 6 genesim 行计数 {genesim_passed} passed 与 7.3 当轮记录不符")
    quick_passed = re.search(r"(\d+) passed", quick).group(1)
    quick_row = _table_row(techdoc, "主仓快速回归")
    assert f"{quick_passed} passed" in quick_row, (
        f"表 6 快速回归行计数 {quick_passed} passed 与 7.3 当轮记录不符")


def _table_row(text: str, row_label: str) -> str:
    """按行首标签取 techdoc 表格行。"""
    for line in text.splitlines():
        if line.strip().startswith(f"| {row_label}"):
            return line
    raise AssertionError(f"techdoc 缺少表格行「{row_label}」")


def test_contract_generation_narrative_follows_constant():
    """round21 问题4【族：文档基线一致性】：有效运行身份的契约叙述不得
    写死世代数字——「schema vN」「整数常量 N」这类残留会随世代升级失真，
    维护者按注释判据会把现行身份误判为世代不符。叙述必须引用
    RUN_IDENTITY_SCHEMA_VERSION 常量本身（报错文案用 f-string 派生）。
    round22 问题1 起扫描面从源文件扩展到测试叙述（测试文档串与行内注释
    同属叙述面，两仓镜像锁只锁判据行为等价、不锁叙述一致）。
    """
    scanned = (
        "contracts/vendor_phase.py",
        "scripts/compare_phase_eval.py",
        "tests/test_compare_phase_eval.py",
        "tests/test_phase_eval_doc_consistency.py",
    )
    for rel in scanned:
        text = (_REPO / rel).read_text()
        stale_version = re.findall(r"schema v(\d+)", text)
        stale_literal = re.findall(r"整数常量 (\d+)", text)
        assert not stale_version and not stale_literal, (
            f"{rel} 的契约叙述写死了世代数字（schema v{stale_version}、"
            f"整数常量 {stale_literal}）——世代升级须同步改写为引用 "
            "RUN_IDENTITY_SCHEMA_VERSION 常量")


def test_harvest_narrative_matches_declared_identity_selection():
    """round22 问题3【族：收割选中语义】：收割脚本的模块叙述与实现同源。

    选中语义已是复用聚合器的身份声明式选中（按 best.json/sweep.jsonl
    记录声明的 sim_dir 取数），叙述不得残留「最新 attempt」这类被删除的
    目录次序判据表述——读者按文档串理解会以为选择仍按目录新旧。
    """
    text = (_REPO / "scripts" / "harvest_phase_results.py").read_text()
    assert "最新 attempt" not in text, (
        "收割脚本叙述残留「最新 attempt」目录次序判据——选中语义为按"
        "记录声明的身份，叙述须与聚合器同源")

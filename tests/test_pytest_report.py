from pathlib import Path
import re
import textwrap

pytest_plugins = ("pytester",)


def test_report_replaces_old_log_and_marks_xfail_tail(pytester) -> None:
    repo_conftest = Path(__file__).with_name("conftest.py")
    pytester.makeconftest(repo_conftest.read_text())
    pytester.makepyfile(
        """
        def test_pass():
            assert True

        def test_fail():
            assert False

        def test_not_run():
            assert True
        """
    )
    report_path = pytester.path / "test-results" / "pytest-latest.md"
    report_path.parent.mkdir()
    report_path.write_text("obsolete report")

    result = pytester.runpytest_subprocess("-x", "-q")

    assert result.ret != 0
    report = report_path.read_text()
    assert "obsolete report" not in report
    assert "test_pass" in report and "PASS" in report
    assert "test_fail" in report and "FAIL" in report
    assert "test_not_run" in report and "NOT RUN" in report


def test_report_records_call_phase_duration(pytester) -> None:
    repo_conftest = Path(__file__).with_name("conftest.py")
    pytester.makeconftest(repo_conftest.read_text())
    pytester.makepyfile(
        """
        import time

        def test_slow_call():
            time.sleep(0.02)
        """
    )

    result = pytester.runpytest_subprocess("-q")

    assert result.ret == 0
    report = (pytester.path / "test-results" / "pytest-latest.md").read_text()
    row = next(line for line in report.splitlines() if "test_slow_call" in line)
    duration = float(re.search(r"\| ([0-9]+(?:\.[0-9]+)?) \|$", row).group(1))
    assert duration >= 0.01


def test_paths_inserted_ahead_of_the_repo_do_not_outlive_a_test(pytester) -> None:
    """用例插到本仓根目录之前的 sys.path 条目在用例结束后撤掉，追加在末尾的不动。

    同进程调用 GeneSim 代码的用例会把它的 src 插到最前面，而 GeneSim 也有一个 backend
    包；不撤的话，后面的用例导入 backend.dpu_sdk 会解析到另一个包。目录层次照本仓摆：
    conftest 在仓库的 tests/ 下，测试文件导入时把仓库根目录放到最前面。
    """
    tests_dir = pytester.path / "repo" / "tests"
    tests_dir.mkdir(parents=True)
    (tests_dir / "conftest.py").write_text(
        Path(__file__).with_name("conftest.py").read_text())
    (tests_dir / "test_path_leak.py").write_text(textwrap.dedent("""
        import sys
        from pathlib import Path

        REPO = str(Path(__file__).resolve().parent.parent)
        sys.path.insert(0, REPO)

        def test_leaks():
            sys.path.insert(0, "/leaked/genesim/src")
            sys.path.append("/appended/genesim/src")

        def test_after_the_leak():
            assert sys.path[0] == REPO
            assert "/leaked/genesim/src" not in sys.path
            assert "/appended/genesim/src" in sys.path
    """))

    result = pytester.runpytest_subprocess(str(tests_dir), "-q", "-n", "0")

    result.assert_outcomes(passed=2)

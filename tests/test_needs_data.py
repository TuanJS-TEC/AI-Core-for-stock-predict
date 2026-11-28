"""needs_data may only skip when a declared data file is missing; anything else must run, and fail if broken."""
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]
CONFTEST = Path(__file__).parent / "conftest.py"
BODY = """
import pytest
@pytest.mark.needs_data("data/x.csv")
def test_reads():
    from pathlib import Path
    assert Path("data/x.csv").read_text() == "ok"
"""


def run(pytester, content, body=BODY):
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makeini("[pytest]\nmarkers =\n    needs_data(*paths): cần tệp trong data/\n")
    pytester.makepyfile(body)
    if content is not None:
        pytester.mkdir("data").joinpath("x.csv").write_text(content)
    return pytester.runpytest_subprocess("-rs", "--strict-markers")


def test_missing_file_skips_with_path(pytester):
    r = run(pytester, None)
    r.assert_outcomes(skipped=1)
    r.stdout.fnmatch_lines(["*thiếu dữ liệu: data/x.csv*"])


def test_one_of_several_missing_skips_and_names_it(pytester):
    body = 'import pytest\n@pytest.mark.needs_data("data/x.csv", "data/y.csv")\ndef test_x(): pass\n'
    r = run(pytester, "ok", body)
    r.assert_outcomes(skipped=1)
    r.stdout.fnmatch_lines(["*thiếu dữ liệu: data/y.csv"])


def test_present_file_runs(pytester):
    run(pytester, "ok").assert_outcomes(passed=1)


@pytest.mark.parametrize("content", ["", "broken"])
def test_present_but_bad_file_fails(pytester, content):
    run(pytester, content).assert_outcomes(failed=1)


@pytest.mark.parametrize("args", ["", "1", "'x.csv'", "'/etc/hostname'", "'data/../pyproject.toml'", "'data'"])
def test_bad_marker_argument_is_an_error(pytester, args):
    r = run(pytester, None, f"import pytest\n@pytest.mark.needs_data({args})\ndef test_x(): pass\n")
    assert r.ret == pytest.ExitCode.USAGE_ERROR
    assert "needs_data" in r.stderr.str()

"""ci/check_junit.py: a required suite may not be green without having run anything."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "ci" / "check_junit.py"


def gate(path, *flags):
    return subprocess.run([sys.executable, str(SCRIPT), str(path), *flags], capture_output=True, text=True)


def explains(r):
    """A traceback also exits 1 and names the file, so require the gate's own message line."""
    return any(line.startswith("check_junit: ") for line in (r.stdout + r.stderr).splitlines())


def suite(tests, skipped=0, failures=0, errors=0):
    return f'<testsuite tests="{tests}" skipped="{skipped}" failures="{failures}" errors="{errors}"/>'


@pytest.mark.parametrize("xml,flags,code", [
    (f"<testsuites>{suite(5)}</testsuites>", [], 0),
    (suite(5, skipped=2), [], 0),
    (suite(0), [], 1),
    (suite(5, skipped=5), [], 1),
    (suite(5, skipped=1), ["--no-skips"], 1),
    (suite(5), ["--no-skips"], 0),
    (suite(3, failures=1), [], 1),
    (suite(3, errors=1), [], 1),
    (suite("x"), [], 1),
    (suite(-1), [], 1),
    (suite(1, skipped=2), [], 1),
    ('<testsuite tests="3"/>', [], 1),
    ("<testsuites/>", [], 1),
    ("<testsuites", [], 1),
    (f"<testsuites>{suite(2, skipped=2)}{suite(3)}</testsuites>", [], 0),
    # aggregate node above a leaf: only the leaf counts, so nothing really ran
    ('<testsuite tests="9" skipped="0" failures="0" errors="0">' + suite(2, skipped=2) + "</testsuite>", [], 1),
])
def test_gate(tmp_path, xml, flags, code):
    path = tmp_path / "r.xml"
    path.write_text(xml)
    r = gate(path, *flags)
    assert r.returncode == code, r.stdout + r.stderr
    assert explains(r), r.stdout + r.stderr


def test_missing_report_is_red(tmp_path):
    r = gate(tmp_path / "none.xml")
    assert r.returncode == 1 and explains(r), r.stdout + r.stderr

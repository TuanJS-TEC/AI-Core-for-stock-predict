"""ci/check_partition.py: the CI suites together must run every test exactly once."""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "ci" / "check_partition.py"
A, B, C = "tests/a.py::test_a", "tests/b.py::test_b[x y]", "tests/c.py::TestC::test_c"


def run(tmp_path, everything, **suites):
    paths = []
    for name, ids in {"all": everything, **suites}.items():
        path = tmp_path / f"{name}.txt"
        path.write_text("".join(f"{i}\n" for i in ids) + f"\n{len(ids)} tests collected in 0.1s\n")
        paths.append(str(path))
    return subprocess.run([sys.executable, str(SCRIPT), *paths], capture_output=True, text=True)


def test_exact_partition_passes(tmp_path):
    r = run(tmp_path, [A, B, C], pg=[A], base=[B], mmf=[C])
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("everything,suites,named", [
    ([A, B, C], dict(pg=[A], base=[B], mmf=[]), C),             # empty suite, and C is lost
    ([A, B, C], dict(pg=[A], base=[B], mmf=[B]), C),            # lost
    ([A, B, C], dict(pg=[A], base=[B, C], mmf=[C]), C),         # run twice
    ([A, B], dict(pg=[A], base=[B], mmf=[C]), C),               # a suite runs something the full set does not have
])
def test_gaps_and_overlaps_are_red_and_named(tmp_path, everything, suites, named):
    r = run(tmp_path, everything, **suites)
    assert r.returncode == 1, r.stdout + r.stderr
    assert any(line.startswith("check_partition: ") for line in r.stdout.splitlines()) and named in r.stdout


def test_empty_suite_is_red_even_if_nothing_is_lost(tmp_path):
    r = run(tmp_path, [A, B], pg=[A], base=[B], mmf=[])
    assert r.returncode == 1 and "mmf" in r.stdout

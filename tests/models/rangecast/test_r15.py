"""R15 scorer, on synthetic prices only. The scoring itself is R14's (tests/models/rangecast/test_r14.py)."""
import json

import pytest

from ai_core.models.rangecast import r14, r15


def _good(coverage=0.80):
    def one():
        return {"eligible": 1000, "emitted": 995, "scored": 995, "coverage": coverage, "diff_hi": -0.0001, "duplicate_keys": 0,
                "unmatched_keys": 0, "non_finite": 0, "min_block_starts": 50,
                "symbols": {"AAA": {"eligible": 500, "emitted": 498}, "BBB": {"eligible": 500, "emitted": 497}}}
    return {r15.GROUP: {h: one() for h in (2, 5)}}


@pytest.mark.parametrize("coverage,outcome", [(0.80, "PASS"), (0.77, "PASS"), (0.83, "PASS"), (0.7699, "FAIL"),
                                              (0.8301, "FAIL"), (0.76, "FAIL")])
def test_coverage_must_be_within_77_and_83_percent(coverage, outcome):
    m = _good()
    m[r15.GROUP][5]["coverage"] = coverage
    got = r15.grade(m)[r15.GROUP]
    assert got["outcome"] == outcome
    assert got["gates"]["K1"] is (outcome == "PASS")


def test_r14_would_have_passed_what_r15_fails():
    m = _good()
    m[r15.GROUP][2]["coverage"] = 0.76
    assert r14.grade(m)[r15.GROUP]["outcome"] == "PASS"
    assert r15.grade(m)[r15.GROUP] == {"outcome": "FAIL", "gates": {"K1": False, "K2": True, "K3": True}, "reasons": ["K1"]}


@pytest.mark.parametrize("change,outcome,reasons", [
    ({"diff_hi": 0.0}, "FAIL", ["K2"]), ({"unmatched_keys": 1}, "INVALID", ["unmatched_keys"]),
    ({"coverage": float("nan")}, "INVALID", ["coverage_not_computable"]), ({"emitted": 900}, "FAIL", ["K3"])])
def test_the_other_gates_and_their_order_are_r14s(change, outcome, reasons):
    m = _good()
    m[r15.GROUP][2].update(change)
    got = r15.grade(m)[r15.GROUP]
    assert got["outcome"] == outcome and got["reasons"] == reasons


def test_a_k3_fail_still_reports_the_r15_coverage_gate():
    m = _good(coverage=0.76)
    m[r15.GROUP][2]["emitted"] = 900
    got = r15.grade(m)[r15.GROUP]
    assert got["outcome"] == "FAIL" and got["gates"]["K1"] is False and got["reasons"] == ["K1", "K3"]


def test_the_locked_group_is_hose_only_and_shares_nothing_with_the_hosts_or_r14():
    from ai_core.prices import config as PC
    assert r15.FRESH and len(set(r15.FRESH)) == len(r15.FRESH)
    assert not set(r15.FRESH) & (set(PC.UNIVERSE31) | set(PC.GUEST_CANDIDATES) | set(PC.HNX))


def test_load_inputs_refuses_a_snapshot_with_other_symbols(tmp_path, monkeypatch):
    monkeypatch.setattr(r15.r13, "load_inputs", lambda d: ({}, "H"))
    (tmp_path / r15.MANIFEST).write_text(json.dumps({"tickers": {"AAA": {}}, "dataset_id": "G"}))
    with pytest.raises(ValueError, match="guest snapshot symbols differ"):
        r15.load_inputs("hosts", tmp_path)


@pytest.mark.parametrize("which", ["hosts_id", "guests_id", "code_sha256"])
def test_run_refuses_anything_but_the_locked_inputs(tmp_path, monkeypatch, which):
    monkeypatch.setattr(r15, "load_inputs", lambda *a: ({}, {}, "H", "G"))
    monkeypatch.setattr(r15.r14, "compute", lambda *a, **k: pytest.fail("scored with unlocked inputs"))
    locked = {"hosts_id": "H", "guests_id": "G", "code_sha256": r15.code_hashes()["combined"], which: "other"}
    with pytest.raises(SystemExit, match=which):
        r15.run("h", "g", tmp_path, **locked)
    assert not list(tmp_path.iterdir())


def test_run_scores_once_with_the_r15_group(tmp_path, monkeypatch):
    seen = {}
    computed = {"metrics": _good(), "primary": [], "by_symbol": [], "excluded": [], "blocks": [],
                "rows": __import__("pandas").DataFrame({"a": [1]})}
    monkeypatch.setattr(r15, "load_inputs", lambda *a: ({}, {}, "H", "G"))
    monkeypatch.setattr(r15.r14, "compute", lambda h, g, folds=None, groups=None: seen.setdefault("groups", groups) and computed)
    locked = {"hosts_id": "H", "guests_id": "G", "code_sha256": r15.code_hashes()["combined"]}
    d = r15.run("h", "g", tmp_path, **locked)
    assert seen["groups"] == {r15.GROUP: list(r15.FRESH)}
    assert json.loads((d / "result.json").read_text())["groups"][r15.GROUP]["outcome"] == "PASS"
    assert (d / "SCORED").exists() and (d / "rows.parquet").exists()
    with pytest.raises(SystemExit, match="already started"):
        r15.run("h", "g", tmp_path, **locked)


def test_a_run_that_died_before_scoring_still_blocks_the_next(tmp_path, monkeypatch):
    """Rerun rule: what blocks is having started, not having finished; a rerun is an owner decision outside the code."""
    def crash(*a, **k):
        raise RuntimeError("technical failure")
    monkeypatch.setattr(r15, "load_inputs", lambda *a: ({}, {}, "H", "G"))
    monkeypatch.setattr(r15.r14, "compute", crash)
    locked = {"hosts_id": "H", "guests_id": "G", "code_sha256": r15.code_hashes()["combined"]}
    with pytest.raises(RuntimeError):
        r15.run("h", "g", tmp_path, **locked)
    (started,) = tmp_path.glob("*/STARTED")
    assert not list(tmp_path.glob("*/SCORED")) and not list(tmp_path.glob("*/result.json"))
    monkeypatch.setattr(r15.r14, "compute", lambda *a, **k: pytest.fail("ran again after a start"))
    with pytest.raises(SystemExit, match="already started"):
        r15.run("h", "g", tmp_path, **locked)


def test_inputs_are_checked_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(r15, "load_inputs", lambda *a: ({}, {}, "H", "other"))
    with pytest.raises(SystemExit, match="guests_id"):
        r15.run("h", "g", tmp_path, hosts_id="H", guests_id="G", code_sha256=r15.code_hashes()["combined"])
    assert not list(tmp_path.iterdir())

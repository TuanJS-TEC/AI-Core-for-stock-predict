"""R13 runner and grader: fold-bound bootstrap, pair sets, emission accounting, gates, single run."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from ai_core.models.rangecast import r13 as X
from ai_core.models.rangecast import rangecast as R
from ai_core.prices import config as PC
from ai_core.prices.snapshot import build_manifest, freeze, write_manifest
from ai_core.prices.splits import Fold
from tests.models.rangecast.test_rangecast import _frames

NO_HOLIDAYS = np.array([], "datetime64[D]")


# --- bootstrap ------------------------------------------------------------------------------------------------------
def test_blocks_never_cross_a_fold():
    lengths, rng = [25, 40, 30], np.random.default_rng(1)
    for _ in range(500):
        idx = X.fold_block_indices(lengths, 20, rng)
        offset = 0
        for n in lengths:
            part = idx[offset:offset + n]
            assert len(part) == n and part.min() >= offset and part.max() < offset + n
            for k in range(0, n, 20):
                assert (np.diff(part[k:k + 20]) == 1).all()
            offset += n
        assert len(idx) == sum(lengths)


def test_short_fold_raises():
    with pytest.raises(ValueError):
        X.fold_block_indices([19, 40], 20, np.random.default_rng(0))


def _dates(n):
    return pd.bdate_range("2024-01-01", periods=n)


def test_fold_offsets_cancel():
    d = _dates(80)
    a = np.r_[np.ones(40), -np.ones(40)]
    mean, lo, hi = X.fold_block_diff(a, np.zeros(80), d, ["a"] * 40 + ["b"] * 40, n=300)
    assert mean == lo == hi == 0


def test_fold_block_diff_rejects_a_date_in_two_folds():
    d = _dates(40).append(_dates(40))
    with pytest.raises(ValueError):
        X.fold_block_diff(np.zeros(80), np.zeros(80), d, ["a"] * 40 + ["b"] * 40, n=10)


# --- pairing and counting -------------------------------------------------------------------------------------------
def _pairs(shift=0.0, n=60, symbols=("ACB", "FPT")):
    rows = [(s, day, "A", 2, 0.01, 0.02 + shift) for s in symbols for day in _dates(n)]
    return pd.DataFrame(rows, columns=["symbol", "as_of_session", "fold", "h", "r", "pb"])


def test_compare_subset_sign_and_zero():
    out = X.compare_subset(_pairs(-0.001), _pairs(), ["ACB", "FPT"], 2)
    assert out["mean"] == pytest.approx(-0.001) and out["hi"] < 0 and (out["n"], out["n_days"]) == (120, 60)
    same = X.compare_subset(_pairs(), _pairs(), ["ACB", "FPT"], 2)
    assert same["mean"] == same["lo"] == same["hi"] == 0


def test_compare_subset_averages_symbols_of_a_day_together():
    a, b = _pairs(), _pairs()
    a.loc[a.symbol == "ACB", "pb"] += 1
    a.loc[a.symbol == "FPT", "pb"] -= 1
    out = X.compare_subset(a, b, ["ACB", "FPT"], 2)
    assert out["lo"] == pytest.approx(0, abs=1e-12) and out["hi"] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("break_it", [
    lambda a: pd.concat([a, a.iloc[:1]]),                       # duplicate key
    lambda a: a.iloc[1:],                                        # a row only on one side
    lambda a: a.assign(pb=a.pb.where(a.index != 0)),             # NaN loss
    lambda a: a.assign(r=a.r.where(a.index != 0, 0.5)),          # different realised return
])
def test_compare_subset_refuses_bad_pairs(break_it):
    with pytest.raises(ValueError):
        X.compare_subset(break_it(_pairs()), _pairs(), ["ACB", "FPT"], 2)


def test_pair_sets_count_every_eligible_key():
    idx = pd.Index(list("abcd"))
    both, only15, only31, neither = X.pair_sets(pd.Series([True, False, True, False], idx),
                                                pd.Series([True, True, False, False], idx))
    assert [list(s) for s in (both, only15, only31, neither)] == [["a"], ["b"], ["c"], ["d"]]
    with pytest.raises(ValueError):
        X.pair_sets(pd.Series([True], pd.Index(["a"])), pd.Series([True], pd.Index(["b"])))


# --- grade ----------------------------------------------------------------------------------------------------------
def _metrics():
    counts = {"eligible": 1000, "emitted": 1000, "scored": 1000}
    both = {2: dict(counts), 5: dict(counts)}
    return {"counts": {"har31": {"production15": copy.deepcopy(both), "expansion16": copy.deepcopy(both)},
                       "har15": {"production15": copy.deepcopy(both)}},
            "g1": {"cov2": 0.80, "cov5": 0.80, "d2_hi": -0.0001, "d5_hi": -0.0001},
            "g2": {g: {2: 0.80, 5: 0.80} for g in ("production15", "expansion16")},
            "g3": {2: 0.0001, 5: 0.0001},
            "g4": {h: {"both": 990, "only15": 10} for h in (2, 5)}}


def _graded(change):
    m = _metrics()
    change(m)
    return X.grade(m)


def test_grade_pass():
    assert X.grade(_metrics())["outcome"] == "PASS"


@pytest.mark.parametrize("change,outcome", [
    (lambda m: m["g1"].update(d5_hi=0.0001), "FAIL"),                 # only "có lưu ý"
    (lambda m: m["g1"].update(cov2=0.84), "FAIL"),
    (lambda m: m["g2"]["expansion16"].update({5: 0.7499}), "FAIL"),
    (lambda m: m["g2"]["production15"].update({2: 0.75}), "PASS"),
    (lambda m: m["g3"].update({5: 0.0002}), "PASS"),
    (lambda m: m["g3"].update({2: 0.00020001}), "FAIL"),
    (lambda m: m["g4"][2].update(both=979, only15=21), "FAIL"),
    (lambda m: m["g4"][2].update(both=980, only15=20), "PASS"),
    (lambda m: m["counts"]["har31"]["expansion16"][5].update(emitted=975, scored=975), "FAIL"),
    (lambda m: m["counts"]["har31"]["production15"][2].update(emitted=980, scored=980), "PASS"),
    (lambda m: m["counts"]["har15"]["production15"][2].update(emitted=500, scored=500), "PASS"),   # 15-arm rate: reported only
    (lambda m: m["counts"]["har31"]["production15"][2].update(emitted=980, scored=979), "INVALID"),
    (lambda m: m["counts"]["har15"]["production15"][5].update(scored=999), "INVALID"),
    (lambda m: (m["g3"].update({2: 1.0}), m["counts"]["har31"]["production15"][2].update(scored=999)), "INVALID"),
    (lambda m: m["g3"].update({2: float("nan")}), "INVALID"),
    (lambda m: m.pop("g4"), "INVALID"),
])
def test_grade_gates(change, outcome):
    assert _graded(change)["outcome"] == outcome


def test_grade_keeps_the_verdict_text():
    out = _graded(lambda m: m["g1"].update(d5_hi=0.0001))
    assert out["gates"]["G1"] == {"ok": False, "verdict": "Dùng được, có lưu ý"}


# --- the pipeline on synthetic frames -------------------------------------------------------------------------------
N = 520


def _u31():
    fr = {s: _frames(n=N, syms=("AAA",), seed=i)["AAA"] for i, s in enumerate(PC.UNIVERSE31)}
    fr["SHB"].iloc[400:, :4] *= 1.10                 # a jump inside an eval block
    fr["FPT"].iloc[430, :4] = np.nan                 # a missing session inside an eval block
    return fr


def _folds(fr):
    cal = fr["ACB"].index
    return [Fold("one", cal[250], cal[290], cal[330], cal[400]), Fold("two", cal[330], cal[370], cal[420], cal[N - 1])]


@pytest.fixture(scope="module")
def computed():
    fr = _u31()
    return fr, X.compute(fr, _folds(fr))


def test_every_emitted_eligible_key_is_scored(computed):
    _, out = computed
    for arm, groups in out["metrics"]["counts"].items():
        for g, by_h in groups.items():
            for h, c in by_h.items():
                assert 0 < c["emitted"] <= c["eligible"] and c["scored"] == c["emitted"], (arm, g, h, c)
    assert X.grade(out["metrics"])["outcome"] in ("PASS", "FAIL")


def test_eligible_does_not_depend_on_what_the_model_emits(computed):
    fr, out = computed
    e = out["elig31"]
    shb = e[(e.symbol == "SHB") & (~e.emit)]
    assert len(shb) > 0                              # eligible rows after the jump that live would not emit stay counted
    assert (e[e.symbol == "SHB"].groupby("h").size() > e[(e.symbol == "SHB") & e.emit].groupby("h").size()).all()


def test_pair_sets_cover_the_eligible_keys_of_production15(computed):
    _, out = computed
    for h in R.HORIZONS:
        c = out["pair_counts"][h]
        assert sum(c.values()) == out["metrics"]["counts"]["har31"]["production15"][h]["eligible"]


# --- the single run -------------------------------------------------------------------------------------------------
def _snapshot(tmp_path):
    d = tmp_path / "stage"
    d.mkdir()
    for s, f in _u31().items():
        g = f.dropna()
        pd.DataFrame({"time": (g.index + pd.Timedelta(hours=7)).tz_localize("UTC"), **{c: g[c].to_numpy() for c in
                      ["open", "high", "low", "close", "volume"]}}).to_parquet(d / f"{s}_stock.parquet", index=False)
    write_manifest(d, build_manifest(d, "synthetic", "t", True, NO_HOLIDAYS))
    did = freeze(d)
    return d / "snapshots" / did[:16], did


def test_run_end_to_end_then_refuses_a_second_time(tmp_path, monkeypatch):
    snap, did = _snapshot(tmp_path)
    monkeypatch.setattr(X, "folds", lambda: _folds(_u31()))
    monkeypatch.setattr(X, "load_holidays", lambda: NO_HOLIDAYS)
    out = X.run(snap, tmp_path / "runs", did, X.code_hashes()["combined"])
    assert sorted(p.name for p in out.iterdir()) == ["SCORED", "eval15.md", "eval31.md", "pair_sets.parquet", "result.json",
                                                     "rows15.parquet", "rows31.parquet"]
    res = json.loads((out / "result.json").read_text())
    assert res["dataset_id"] == did and res["outcome"] in ("PASS", "FAIL")
    assert res["code_sha256"]["combined"] == X.code_hashes()["combined"] and res["config"]["g3_margin"] == 0.0002
    with pytest.raises(SystemExit, match="SCORED"):
        X.run(snap, tmp_path / "runs", did, X.code_hashes()["combined"])


def test_a_crash_in_the_second_arm_writes_nothing_and_can_be_rerun(tmp_path, monkeypatch):
    snap, did = _snapshot(tmp_path)
    locked = (did, X.code_hashes()["combined"])
    monkeypatch.setattr(X, "folds", lambda: _folds(_u31()))
    monkeypatch.setattr(X, "load_holidays", lambda: NO_HOLIDAYS)
    real, calls = X._arm, []

    def second_fails(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(*a, **k)

    monkeypatch.setattr(X, "_arm", second_fails)
    with pytest.raises(RuntimeError):
        X.run(snap, tmp_path / "runs", *locked)
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())
    monkeypatch.setattr(X, "_arm", real)
    assert (X.run(snap, tmp_path / "runs", *locked) / "SCORED").exists()


def test_run_refuses_bad_inputs_before_computing(tmp_path, monkeypatch):
    snap, did = _snapshot(tmp_path)
    (snap / "ACB_stock.parquet").write_bytes(b"x")
    monkeypatch.setattr(X, "load_holidays", lambda: NO_HOLIDAYS)
    with pytest.raises(ValueError):
        X.run(snap, tmp_path / "runs", did, X.code_hashes()["combined"])
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("which", ["dataset_id", "code_sha256"])
def test_run_refuses_a_snapshot_or_code_other_than_the_locked_one(tmp_path, monkeypatch, which):
    snap, did = _snapshot(tmp_path)
    monkeypatch.setattr(X, "load_holidays", lambda: NO_HOLIDAYS)
    monkeypatch.setattr(X, "compute", lambda *a, **k: pytest.fail("scored an input that was not locked"))
    locked = {"dataset_id": did, "code_sha256": X.code_hashes()["combined"], which: "0" * 64}
    with pytest.raises(SystemExit, match=which):
        X.run(snap, tmp_path / "runs", **locked)
    assert not (tmp_path / "runs").exists()


def test_cli_requires_the_locked_values(tmp_path):
    for missing in (["--dataset-id", "a"], ["--code-sha256", "b"]):
        with pytest.raises(SystemExit) as e:
            X.main(["--snapshot", str(tmp_path), "--out-root", str(tmp_path / "runs"), *missing])
        assert e.value.code == 2

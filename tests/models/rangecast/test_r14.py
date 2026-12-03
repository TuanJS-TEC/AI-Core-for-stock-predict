"""R14 scorer, on synthetic prices only."""
import numpy as np
import pandas as pd
import pytest

from ai_core.models.rangecast import r14
from ai_core.prices.splits import Fold

GROUPS = {"hose4": ["DGC", "KDH"], "hnx3": ["IDC"]}


def _frames(syms, n=520, seed=0):
    idx = pd.bdate_range("2023-01-02", periods=n, name="session_date")
    out = {}
    for k, s in enumerate(syms):
        rng = np.random.default_rng(seed + k)
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
        hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)); lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
        out[s] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": 1e6}, index=idx)
    return out


def _folds(fr):
    d = next(iter(fr.values())).index
    return [Fold("a", d[200], d[250], d[300], d[400]), Fold("b", d[250], d[300], d[400], d[500])]


@pytest.fixture(scope="module")
def data():
    hosts = _frames(("AAA", "BBB", "CCC"))
    guests = _frames(("DGC", "KDH", "IDC"), seed=90)
    return hosts, guests, _folds(hosts)


@pytest.fixture(scope="module")
def computed(data):
    return r14.compute(*data[:2], data[2], GROUPS)


def test_every_emitted_eligible_row_is_scored(computed):
    for by_h in computed["metrics"].values():
        for m in by_h.values():
            assert 0 < m["scored"] == m["emitted"] <= m["eligible"]


def test_a_guest_does_not_change_the_score_of_another(data, computed):
    hosts, guests, folds = data
    noisy = {**guests, "IDC": _frames(("IDC",), seed=7)["IDC"]}
    again = r14.compute(hosts, noisy, folds, GROUPS)
    assert again["metrics"]["hose4"] == computed["metrics"]["hose4"]
    assert again["metrics"]["hnx3"] != computed["metrics"]["hnx3"]


def _good():
    def one(symbols):
        return {"eligible": 1000, "emitted": 995, "scored": 995, "coverage": 0.80, "diff_hi": -0.0001, "duplicate_keys": 0,
                "unmatched_keys": 0, "non_finite": 0, "min_block_starts": 50,
                "symbols": {s: {"eligible": 500, "emitted": 498} for s in symbols}}
    return {g: {h: one(syms) for h in (2, 5)} for g, syms in GROUPS.items()}


@pytest.mark.parametrize("change,outcome", [
    ({}, "PASS"), ({"coverage": 0.75}, "PASS"), ({"coverage": 0.7499}, "FAIL"), ({"coverage": 0.8501}, "FAIL"),
    ({"diff_hi": 0.0}, "FAIL"), ({"unmatched_keys": 2}, "INVALID"), ({"non_finite": 1}, "INVALID"), ({"coverage": float("nan")}, "INVALID"),
    ({"diff_hi": float("nan")}, "INVALID"), ({"duplicate_keys": 1}, "INVALID"),
    ({"eligible": 0, "emitted": 0, "scored": 0}, "INVALID")])
def test_each_group_is_graded_on_its_own(change, outcome):
    m = _good()
    m["hnx3"][5].update(change)
    got = r14.grade(m)
    assert got["hnx3"]["outcome"] == outcome and got["hose4"]["outcome"] == "PASS"


def test_emitting_nothing_where_rows_were_eligible_is_a_fail_of_k3():
    m = _good()
    m["hnx3"][2].update(emitted=0, scored=0, coverage=float("nan"), diff_hi=float("nan"),
                        symbols={"IDC": {"eligible": 500, "emitted": 0}})
    got = r14.grade(m)["hnx3"]
    assert got["outcome"] == "FAIL" and got["gates"] == {"K1": None, "K2": None, "K3": False}


def test_a_group_that_emits_too_little_fails():
    m = _good()
    m["hose4"][2].update(emitted=979, scored=979)
    assert r14.grade(m)["hose4"]["outcome"] == "FAIL"


def test_one_symbol_below_the_emission_floor_fails_a_group_above_it():
    m = _good()
    m["hose4"][5]["symbols"]["KDH"] = {"eligible": 500, "emitted": 489}      # 0.978; the group stays at 0.995
    got = r14.grade(m)["hose4"]
    assert got["outcome"] == "FAIL" and got["gates"] == {"K1": True, "K2": True, "K3": False}


def test_a_symbol_with_no_eligible_row_makes_its_group_invalid():
    m = _good()
    m["hose4"][2]["symbols"]["KDH"] = {"eligible": 0, "emitted": 0}
    assert r14.grade(m)["hose4"]["outcome"] == "INVALID"


def test_compute_survives_a_group_that_emits_nothing(data):
    hosts, guests, folds = data
    idc = guests["IDC"].copy()
    idc.iloc[::20, :4] *= 1.15                       # a move above the HNX band every 20 sessions: always inside a seam
    got = r14.compute(hosts, {**guests, "IDC": idc}, folds, GROUPS)
    assert all(m["eligible"] > 0 and m["emitted"] == 0 for m in got["metrics"]["hnx3"].values())
    assert r14.grade(got["metrics"])["hnx3"]["outcome"] == "FAIL"
    assert any(r["reason"] == "seam" and r["symbol"] == "IDC" and r["stage"] == "not_emitted" for r in got["excluded"])


def test_a_fold_cut_short_leaves_k2_uncomputed(data):
    hosts, guests, folds = data
    idc = guests["IDC"].copy()
    idc.iloc[415:] = np.nan                          # fold b keeps fewer than 20 sessions with a forecast
    got = r14.compute(hosts, {**guests, "IDC": idc}, folds, GROUPS)
    assert all(m["emitted"] > 0 and np.isnan(m["diff_hi"]) and m["min_block_starts"] == 0 for m in got["metrics"]["hnx3"].values())
    graded = r14.grade(got["metrics"])["hnx3"]
    # sessions without prices have no label either, so they are not eligible and K3 holds: the missing blocks decide
    assert graded["outcome"] == "INVALID" and graded["gates"]["K3"] and graded["reasons"] == ["insufficient_bootstrap_blocks"]
    assert {"group": "hnx3", "h": 2, "fold": "a"}.items() <= next(r for r in got["blocks"] if r["group"] == "hnx3").items()


# --- K2 blocks: BLOCK consecutive sessions of the calendar ------------------------------------------------------------
SESSIONS = pd.bdate_range("2024-01-01", periods=200)


def _pairs(*runs):
    """(a, b, dates, folds) for folds named in order, each given as the session positions it has pairs on."""
    rng = np.random.default_rng(3)
    dates = np.concatenate([SESSIONS[list(r)] for r in runs])
    folds = np.concatenate([[name] * len(r) for name, r in zip("ab", runs)])
    return rng.normal(0, 1, len(dates)), np.zeros(len(dates)), dates, folds


def test_a_block_start_needs_twenty_consecutive_sessions():
    assert list(r14.block_starts(range(20))) == [0]
    assert list(r14.block_starts([*range(25), *range(26, 50)])) == [0, 1, 2, 3, 4, 5, 25, 26, 27, 28, 29]
    assert len(r14.block_starts([*range(19), *range(20, 39)])) == 0 == len(r14.block_starts(range(19)))


@pytest.mark.parametrize("second,starts", [(range(60, 80), 1), ([*range(60, 79), *range(80, 99)], 0), (range(60, 81), 2)],
                         ids=["exactly_20", "38_days_with_a_hole", "21_in_a_row"])
def test_k2_needs_two_block_starts_in_every_fold(second, starts):
    mean, lo, hi, counts = r14.session_block_diff(*_pairs(range(0, 40), second), SESSIONS, ["a", "b"])
    assert counts["b"] == {"paired_days": len(second), "block_starts": starts} and counts["a"]["block_starts"] == 21
    assert np.isfinite([mean, lo, hi]).all() == (starts >= 2)


def test_without_a_hole_the_bounds_are_those_of_r13():
    a, b, dates, folds = _pairs(range(0, 47), range(60, 130))
    got = r14.session_block_diff(a, b, dates, folds, SESSIONS, ["a", "b"])[:3]
    assert got == r14.r13.fold_block_diff(a, b, dates, folds)


def test_no_resampled_block_crosses_a_missing_session():
    # a loss that is 0 before the hole and 1 after it: a block of one side only has a mean of exactly 0 or 1
    runs = [*range(0, 30), *range(31, 61)]
    dates = SESSIONS[runs]
    value = (np.arange(len(runs)) >= 30).astype(float)
    starts = r14.block_starts(runs)
    assert all(len(set(value[i:i + 20])) == 1 for i in starts) and len(starts) == 22
    assert r14.session_block_diff(value, np.zeros(60), dates, ["a"] * 60, SESSIONS, ["a"])[3]["a"]["block_starts"] == 22


# --- classification order and key reconciliation ----------------------------------------------------------------------
def test_ten_rows_out_of_a_thousand_is_a_fail_of_k3_not_invalid():
    m = _good()
    m["hnx3"][2].update(emitted=10, scored=10, diff_hi=float("nan"), min_block_starts=0,
                        symbols={"IDC": {"eligible": 1000, "emitted": 10}})
    got = r14.grade(m)["hnx3"]
    assert got["outcome"] == "FAIL" and got["gates"] == {"K1": True, "K2": None, "K3": False} and got["reasons"] == ["K3"]


@pytest.mark.parametrize("change,reason", [
    ({"diff_hi": float("nan"), "min_block_starts": 1}, "insufficient_bootstrap_blocks"),
    ({"coverage": float("nan")}, "coverage_not_computable"), ({"unmatched_keys": 1}, "unmatched_keys"),
    ({"non_finite": 3}, "non_finite_emitted"), ({"duplicate_keys": 1}, "duplicate_keys")])
def test_an_invalid_group_says_why(change, reason):
    m = _good()
    m["hnx3"][5].update(change)
    got = r14.grade(m)["hnx3"]
    assert got["outcome"] == "INVALID" and got["reasons"] == [reason]


def test_a_swapped_key_is_caught_although_the_row_counts_agree(data, monkeypatch):
    real = r14._guest_rows

    def swapped(hosts, guests, h, fold_list):
        rows, dropped = real(hosts, guests, h, fold_list)
        i = rows.index[rows["symbol"] == "IDC"][0]
        rows.loc[i, "as_of_session"] = rows.loc[i, "as_of_session"] - pd.Timedelta(days=700)
        return rows, dropped

    monkeypatch.setattr(r14, "_guest_rows", swapped)
    hosts, guests, folds = data
    got = r14.compute(hosts, guests, folds, GROUPS)
    m = got["metrics"]["hnx3"][2]
    assert m["scored"] == m["emitted"] and m["unmatched_keys"] == 2
    assert r14.grade(got["metrics"])["hnx3"]["outcome"] == "INVALID"


def test_both_models_get_the_same_rows_labels_and_clip(data, monkeypatch):
    real, calls = r14.R.band, []
    monkeypatch.setattr(r14.R, "band", lambda sig, z, h, limit=r14.R.LIMIT: calls.append((len(sig), h, np.asarray(limit))) or real(sig, z, h, limit))
    r14._guest_rows(data[0], data[1], 5, data[2])
    assert len(calls) == 2 * len(data[2])
    for ours, naive in zip(calls[::2], calls[1::2]):
        assert ours[:2] == naive[:2] and np.array_equal(ours[2], naive[2]) and set(ours[2]) == {0.07, 0.10}


def test_compute_refuses_to_score_when_a_guest_changes_a_host(data, monkeypatch):
    real = r14.R.features
    monkeypatch.setattr(r14.R, "features", lambda frames, market=None: real(frames))      # guests leak into *_mkt
    with pytest.raises(ValueError, match="K0"):
        r14.compute(*data[:2], data[2], GROUPS)


@pytest.mark.parametrize("which", ["hosts_id", "guests_id", "code_sha256"])
def test_run_refuses_anything_but_the_locked_inputs(tmp_path, monkeypatch, which):
    monkeypatch.setattr(r14, "load_inputs", lambda *a: ({}, {}, "H", "G"))
    monkeypatch.setattr(r14, "compute", lambda *a, **k: pytest.fail("scored with unlocked inputs"))
    locked = {"hosts_id": "H", "guests_id": "G", "code_sha256": r14.code_hashes()["combined"], which: "other"}
    with pytest.raises(SystemExit, match=which):
        r14.run("h", "g", tmp_path, **locked)
    assert not list(tmp_path.iterdir())


def test_run_scores_once(tmp_path, monkeypatch, data, computed):
    monkeypatch.setattr(r14, "load_inputs", lambda *a: ({}, {}, "H", "G"))
    monkeypatch.setattr(r14, "compute", lambda *a, **k: computed)
    locked = {"hosts_id": "H", "guests_id": "G", "code_sha256": r14.code_hashes()["combined"]}
    d = r14.run("h", "g", tmp_path, **locked)
    assert (d / "SCORED").exists() and (d / "result.json").exists() and (d / "rows.parquet").exists()
    with pytest.raises(SystemExit, match="already scored"):
        r14.run("h", "g", tmp_path, **locked)


def test_a_legal_hnx_step_costs_no_eligible_row(data, computed):
    """R14 erratum: the scorer dropped every HNX label window that held a legal move between 7.2% and 10%."""
    hosts, guests, folds = data
    idc = guests["IDC"].copy()
    for k in (330, 450):                             # one inside each eval block
        idc.iloc[k:, :4] *= 1.095 * idc["close"].iloc[k - 1] / idc["close"].iloc[k]
    got = r14.compute(hosts, {**guests, "IDC": idc}, folds, GROUPS)
    for h in (2, 5):
        assert got["metrics"]["hnx3"][h]["eligible"] == computed["metrics"]["hnx3"][h]["eligible"]
    assert not [r for r in got["excluded"] if r["symbol"] == "IDC" and r["reason"] == "seam"]


# --- R14 erratum: eligibility compared key by key, not by row counts --------------------------------------------------
def _eligible(frames, h, folds):
    """{(symbol, as_of_session, fold, h): reason} as the scorer sees them."""
    e = r14.r13.eligible_rows(frames, h, folds)
    return {(r.symbol, r.as_of_session, r.fold, r.h): r.reason for r in e.itertuples()}


def _with_step(symbol, k, pct):
    f = _frames((symbol,), seed=90)[symbol]
    f.iloc[:, :4] = 20 + (f.iloc[:, :4] - 20) * 0.05                     # calm series: only the injected step is large
    g = f.copy()
    g.iloc[k:, :4] *= (1 + pct) * f["close"].iloc[k - 1] / f["close"].iloc[k]
    return {symbol: f}, {symbol: g}


@pytest.mark.parametrize("h", [2, 5])
@pytest.mark.parametrize("symbol,pct,flagged", [("IDC", 0.08, False), ("IDC", -0.08, False), ("IDC", 0.1019, False),
                                                 ("IDC", 0.1021, True), ("IDC", -0.1021, True), ("DGC", 0.08, True),
                                                 ("DGC", -0.08, True)])
def test_a_step_changes_exactly_the_keys_whose_label_holds_it(data, h, symbol, pct, flagged):
    folds = data[2]
    calm, stepped = _with_step(symbol, 350, pct)
    before, after = _eligible(calm, h, folds), _eligible(stepped, h, folds)
    day = calm[symbol].index
    changed = {k for k in before if before[k] != after[k]}
    holds = {k for k in before if k[1] in set(day[350 - h:350])}          # label windows t+1..t+h that contain session 350
    assert before.keys() == after.keys() and len(holds) == h
    assert changed == (holds if flagged else set())
    assert all(before[k] == "" and after[k] == "seam" for k in changed)


@pytest.mark.parametrize("h", [2, 5])
def test_a_legal_hnx_step_does_not_bring_back_a_label_that_leaves_its_fold(data, h):
    folds = data[2]
    end = _frames(("IDC",))["IDC"].index.get_loc(folds[0].eval_end)
    calm, stepped = _with_step("IDC", end + 1, 0.08)                       # the step is the first session after fold a
    day = calm["IDC"].index
    after = _eligible(stepped, h, folds)
    assert after == _eligible(calm, h, folds)
    assert {after[("IDC", d, "a", h)] for d in day[end - h + 1:end + 1]} == {"crosses_block_end"}

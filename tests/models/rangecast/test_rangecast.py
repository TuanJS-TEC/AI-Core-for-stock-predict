import numpy as np
import pandas as pd
import pytest

from ai_core.models.rangecast import rangecast as R


def _frames(n=200, syms=("AAA", "BBB", "CCC"), seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n, name="session_date")
    out = {}
    for k, s in enumerate(syms):
        close = 20 * np.exp(np.cumsum(rng.normal(0, 0.01 * (k + 1), n)))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
        hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)); lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
        out[s] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": 1e6}, index=idx)
    return out


def test_features_equal_mmf_har_raw_terms():
    pytest.importorskip("torch")
    from ai_core.models.mmf import har
    fr = _frames()
    x = R.features(fr)
    assert list(x.columns) == R.FEATS
    for s, f in fr.items():
        pd.testing.assert_frame_equal(x.loc[s][R.HAR], har._raw_har(f)[R.HAR], check_names=False)
    assert np.allclose(x["har_rv_w_mkt"].loc["AAA"].dropna(), x["har_rv_w"].groupby(level=1).mean().dropna())


def test_future_prices_do_not_change_past_features():
    fr = _frames()
    base = R.features(fr)
    for f in fr.values():
        f.iloc[150:, :4] *= 1.3
    after = R.features(fr)
    keep = base.index.get_level_values(1) < fr["AAA"].index[150]
    pd.testing.assert_frame_equal(base[keep], after[keep])


def test_targets_look_only_forward_and_mark_unmatured_rows():
    fr = _frames()
    t = R.targets(fr, 5)
    a = t.loc["AAA"]
    c = fr["AAA"]["close"]
    assert a["status"].iloc[-5:].eq("not_matured").all() and a["status"].iloc[:-5].eq("ok").all()
    assert a["r"].iloc[10] == pytest.approx(np.log(c.iloc[15] / c.iloc[10]))
    r1 = np.log(c / c.shift(1))
    assert a["logrv"].iloc[10] == pytest.approx(np.log((r1.iloc[11:16] ** 2).sum() + 1e-8))


def test_band_is_ordered_and_inside_the_exchange_limit():
    lo, hi = R.band(np.array([1e-4, 0.02, 5.0]), (-1.3, 1.2), 5)
    assert (lo < 0).all() and (hi > 0).all()
    assert (lo >= 5 * np.log(0.93) - 1e-12).all() and (hi <= 5 * np.log(1.07) + 1e-12).all()
    assert lo[1] == pytest.approx(-1.3 * 0.02) and hi[1] == pytest.approx(1.2 * 0.02)


def test_coverage_on_synthetic_gaussian_returns():
    rng = np.random.default_rng(1)
    sig = rng.uniform(0.005, 0.03, 20000)
    r = sig * rng.standard_normal(20000)
    z = R.z_quantiles(r[:10000], sig[:10000])
    lo, hi = R.band(sig[10000:], z, 5)
    cov = ((r[10000:] >= lo) & (r[10000:] <= hi)).mean()
    assert abs(cov - 0.80) < 0.03


def test_pinball_is_zero_only_at_the_quantile_and_penalises_the_right_side():
    assert R.pinball(np.array([0.0]), np.array([0.0]), 0.1)[0] == 0
    assert R.pinball(np.array([1.0]), np.array([0.0]), 0.9)[0] == pytest.approx(0.9)
    assert R.pinball(np.array([-1.0]), np.array([0.0]), 0.9)[0] == pytest.approx(0.1)


def test_verdict_thresholds():
    assert R.verdict(0.80, 0.79, -0.001, -0.002) == "Dùng được"
    assert R.verdict(0.80, 0.79, 0.001, -0.002) == "Dùng được, có lưu ý"
    assert R.verdict(0.76, 0.80, -0.001, -0.002) == "Dùng được, có lưu ý"
    assert R.verdict(0.74, 0.80, -0.001, -0.002) == "Không đạt"
    assert R.verdict(0.80, 0.86, -0.001, -0.002) == "Không đạt"


def test_risk_level_percentiles():
    hist = np.arange(1.0, 101.0)
    assert R.risk_level(np.r_[hist, 69.5]) == "normal" and R.risk_level(np.r_[hist, 70.5]) == "high"      # 69% / 70% of the past below
    assert R.risk_level(np.r_[hist, 30.5]) == "low" and R.risk_level(np.r_[hist, 31.5]) == "normal"
    assert R.risk_level(np.r_[np.arange(1.0, 40.0), 1000.0]) == "normal"      # fewer than 60 values


# --- live bundle and daily prediction -------------------------------------------------------------------------------
from ai_core.news import storage


def _cut(fr, n):
    return {s: f.iloc[:n] for s, f in fr.items()}


def test_train_bundle_holds_out_the_last_126_sessions():
    fr = _frames(n=420)
    b = R.train_bundle(fr)
    assert b["version"] == R.VERSION
    for h in R.HORIZONS:
        d = R.frame(fr, h); d = d[d["usable"]]
        cut = np.sort(d["as_of_session"].unique())[-R.HOLD]
        old, new = d[d["as_of_session"] < cut], d[d["as_of_session"] >= cut]
        m = R.fit(old[R.FEATS], old["logrv"])
        assert np.allclose(b[h]["model"].coef_, m.coef_)
        assert b[h]["z"] == pytest.approx(R.z_quantiles(new["r"], R.sigma(m, new[R.FEATS])))


def test_predict_uses_the_newest_stored_session_and_never_rewrites_an_older_one():
    fr = _frames(n=421)
    b = R.train_bundle(_cut(fr, 400))
    c = storage.connect(":memory:")
    first = R.predict_rows(_cut(fr, 420), b)
    assert len(first) == 3 * len(R.HORIZONS) and {r[1] for r in first} == {str(fr["AAA"].index[419].date())}
    assert R.write_rows(c, first) == 6 and R.write_rows(c, first) == 0
    b2 = R.train_bundle(_cut(fr, 410))                       # a retrained bundle must not change a stored day
    assert R.write_rows(c, R.predict_rows(_cut(fr, 420), b2)) == 0
    assert R.write_rows(c, R.predict_rows(fr, b)) == 6
    stored = [tuple(r) for r in c.execute("SELECT * FROM range_forecast WHERE base_date = ? ORDER BY symbol, h", (first[0][1],))]
    assert stored == sorted(first, key=lambda r: (r[0], r[2]))
    for sym, base, h, close, lo, hi, sig, level, version, _, _pct in first:
        assert lo < 0 < hi and level in ("low", "normal", "high") and version == R.VERSION
        assert close == pytest.approx(fr[sym]["close"].iloc[419])


def test_ticker_with_a_gap_or_a_jump_in_the_har_window_gets_no_row_others_do():
    fr = _many(10)                                           # 10 symbols: one may drop out and *_mkt stays valid (9 needed)
    b = R.train_bundle(_cut(fr, 400))
    gap = {s: f.copy() for s, f in fr.items()}
    gap["S01"].iloc[410, :4] = np.nan
    assert {r[0] for r in R.predict_rows(gap, b)} == set(fr) - {"S01"}
    jump = {s: f.copy() for s, f in fr.items()}
    jump["S02"].iloc[412:, :4] *= 1.10                       # a re-based series: one session moves 10%
    assert {r[0] for r in R.predict_rows(jump, b)} == set(fr) - {"S02"}


def test_predict_without_a_usable_bundle_exits_with_the_train_hint(tmp_path):
    import joblib
    with pytest.raises(SystemExit, match="rangecast train"):
        R.load_bundle(tmp_path / "missing.joblib")
    joblib.dump({"version": "rangecast-v0"}, tmp_path / "old.joblib")
    with pytest.raises(SystemExit, match="rangecast train"):
        R.load_bundle(tmp_path / "old.joblib")


def test_one_symbols_gap_does_not_drop_other_symbols_labels():
    for h in (2, 5):
        clean = R.targets(_frames(), h)
        fr = _frames()
        fr["CCC"].iloc[100, :4] = np.nan
        t = R.targets(fr, h)
        pd.testing.assert_series_equal(t.loc["AAA"]["status"], clean.loc["AAA"]["status"])
        bad = np.flatnonzero((t.loc["CCC"]["status"] == "missing_session").to_numpy())
        assert list(bad) == list(range(100 - h, 101))


def test_gap_blanks_the_har_windows_that_cross_it():
    fr = _frames()
    fr["CCC"].iloc[100, :4] = np.nan
    m = R.features(fr).loc["CCC"]["har_rv_m"]
    assert m.iloc[100:123].isna().all() and np.isfinite(m.iloc[123])


def test_jump_is_seam_only_inside_the_label_window():
    fr = _frames()
    fr["AAA"].iloc[100:, :4] *= 1.10
    for h in (2, 5):
        seam = np.flatnonzero((R.targets(fr, h).loc["AAA"]["status"] == "seam").to_numpy())
        assert list(seam) == list(range(100 - h, 100))


# --- bundle universe, market-share rule, emission mask, safe CLI (plan R13 Task 5) -----------------------------------
GOLDEN_V1 = [      # produced by the code before this change: predict_rows(_cut(_frames(n=421), 420), train_bundle(_cut(.., 400)))
    ("AAA", 2, 17.063759677132722, -0.01796475852114649, 0.016359065585348664, 0.01175209102517607, "normal"),
    ("AAA", 5, 17.063759677132722, -0.03353467445242281, 0.02223795201128138, 0.022979440905177267, "normal"),
    ("BBB", 2, 10.74091982292922, -0.035717747316338914, 0.03309215060174086, 0.02357877737043923, "normal"),
    ("BBB", 5, 10.74091982292922, -0.06143612264464061, 0.041730854629988996, 0.04271483102688578, "normal"),
    ("CCC", 2, 15.157730556927405, -0.049057768661730804, 0.04605503703589637, 0.032609803617890044, "high"),
    ("CCC", 5, 15.157730556927405, -0.08287959955391097, 0.05737191688263781, 0.05828523926244099, "high"),
]
U31 = ("ACB BCM BID BVH CTG FPT GAS GVR HDB HPG MBB MSN MWG NVL PLX POW SAB SHB SSB SSI STB TCB TPB VCB VHM VIB VIC VJC "
       "VNM VPB VRE").split()
NO_HOLIDAYS = np.array([], "datetime64[D]")


def _many(k, n=420):
    """k symbols with the same modest volatility (so none of them trips the jump band by chance)."""
    return {f"S{i:02d}": _frames(n=n, syms=("AAA",), seed=i)["AAA"] for i in range(k)}


def _panel(fr):
    from ai_core.prices.data import build_panel
    return build_panel(sorted(fr), raw={s: f.assign(stamp=f.index) for s, f in fr.items()}, holidays=NO_HOLIDAYS)


def test_v1_rows_are_unchanged():
    fr = _frames(n=421)
    rows = R.predict_rows(_cut(fr, 420), R.train_bundle(_cut(fr, 400)), created_at="t")
    assert [(r[0], r[2], r[7]) for r in rows] == [(g[0], g[1], g[6]) for g in GOLDEN_V1]
    assert np.allclose([r[3:7] for r in rows], [g[2:6] for g in GOLDEN_V1])
    assert {(r[1], r[8], r[9]) for r in rows} == {("2025-08-08", "rangecast-v2", "t")}


def test_universe31_is_the_contract_set():
    from ai_core.prices import config as PC
    assert PC.UNIVERSE31 == U31 and set(PC.TICKERS) <= set(PC.UNIVERSE31)


def test_symbols_of_old_bundle_falls_back_to_the_15():
    from ai_core.prices import config as PC
    assert R.symbols_of({"version": "rangecast-v1"}) == PC.TICKERS
    assert R.symbols_of({"symbols": ["A"]}) == ["A"]


def test_train_bundle_records_symbols_cutoff_and_minimum():
    fr = _frames(n=420)
    b = R.train_bundle(fr)
    assert (b["symbols"], b["cutoff"], b["min_contributors"]) == (["AAA", "BBB", "CCC"], str(fr["AAA"].index[-1].date()), 3)


def test_min_contributors():
    assert [R.min_contributors(n) for n in (31, 15, 3, 10, 20)] == [28, 14, 3, 9, 18]


def test_sessions_below_the_market_share_are_unusable_for_fitting():
    fr = _many(10, 200)
    for s in ("S00", "S01"):
        fr[s].iloc[100, :4] = np.nan                     # 8 of 10 < 9 while their HAR windows are broken
    d = R.frame(fr, 2)
    day = fr["S05"].index[110]
    assert R.contributors(fr).loc[day] == 8
    assert not d[d.as_of_session == day]["usable"].any()
    assert d[d.as_of_session == fr["S05"].index[150]]["usable"].all()


def test_partial_sync_emits_nothing():
    fr = _frames(n=421)
    b = R.train_bundle(_cut(fr, 400))
    for s in ("BBB", "CCC"):
        fr[s].iloc[-1, :4] = np.nan
    assert R.predict_rows(fr, b) == []
    assert set(R.emission_mask(fr).xs(fr["AAA"].index[-1], level="as_of_session")["reason"]) == {"low_contributors"}


def test_one_missing_symbol_of_31_gets_no_row_others_do():
    fr = _many(31)
    b = R.train_bundle(_cut(fr, 400))
    fr["S07"].iloc[-1, :4] = np.nan
    rows = R.predict_rows(fr, b)
    assert len(rows) == 60 and "S07" not in {r[0] for r in rows}
    assert R.emission_mask(fr).loc[("S07", fr["S07"].index[-1]), "reason"] == "har_window_incomplete"


def test_seam_blocks_emission_for_23_sessions():
    fr = _many(10, 200)
    fr["S00"].iloc[100:, :4] *= 1.10
    m = R.emission_mask(fr).loc["S00"]
    assert list(m["reason"].iloc[100:123]) == ["seam"] * 23
    assert bool(m["emit"].iloc[123]) and bool(m["emit"].iloc[99])


def test_mask_equals_what_predict_emits_at_every_session():
    fr = _many(10, 300)
    fr["S00"].iloc[200:, :4] *= 1.10                     # a jump
    fr["S01"].iloc[230, :4] = np.nan                     # one symbol misses a session
    for s in [f"S{i:02d}" for i in range(2, 10)]:
        if s < "S08":
            fr[s].iloc[260, :4] = np.nan                 # most symbols miss a session
    b = R.train_bundle(_cut(fr, 190))
    mask = R.emission_mask(fr)
    idx = fr["S00"].index
    for t in range(195, 295):
        emitted = {r[0] for r in R.predict_rows(_cut(fr, t + 1), b)}
        today = mask.xs(idx[t], level="as_of_session")
        assert emitted == set(today.index[today["emit"]]), str(idx[t].date())


def test_expected_session_skips_weekends_and_holidays_and_waits_for_the_close():
    hol = np.array(["2026-11-24"], "datetime64[D]")
    assert str(R.expected_session(pd.Timestamp("2026-11-25 09:00"), hol)) == "2026-11-23"
    assert str(R.expected_session(pd.Timestamp("2026-11-25 15:30"), hol)) == "2026-11-25"
    assert str(R.expected_session(pd.Timestamp("2026-11-22 20:00"), hol)) == "2026-11-20"


def _patch_predict(monkeypatch, fr, bundle):
    monkeypatch.setattr(R, "load_bundle", lambda path=None: bundle)
    monkeypatch.setattr(R, "build_panel", lambda *a, **k: _panel(fr))
    monkeypatch.setattr(R, "build_panel_ragged", lambda *a, **k: _panel(fr))


def test_v1_bundle_uses_the_strict_panel_and_a_symbols_bundle_the_ragged_one(tmp_path, monkeypatch):
    fr = _frames(n=420)
    b = R.train_bundle(_cut(fr, 400))
    calls = []
    for symbols, want in ((False, "build_panel"), (True, "build_panel_ragged")):
        bundle = b if symbols else {k: v for k, v in b.items() if k != "symbols"}
        monkeypatch.setattr(R, "load_bundle", lambda path=None, bundle=bundle: bundle)
        for name in ("build_panel", "build_panel_ragged"):
            monkeypatch.setattr(R, name, lambda *a, name=name, **k: calls.append(name) or _panel(fr))
        calls.clear()
        R.main(["predict", "--bundle", "x", "--db", str(tmp_path / f"{want}.db")])
        assert calls == [want]


def test_all_symbols_missing_newest_session_keeps_old_base_and_warns(tmp_path, monkeypatch, capsys):
    fr = _frames(n=420)                                  # the data ends in 2025: older than the last closed session
    _patch_predict(monkeypatch, fr, R.train_bundle(_cut(fr, 400)))
    R.main(["predict", "--bundle", "x", "--db", str(tmp_path / "p.db")])
    out = capsys.readouterr().out
    assert "WARNING" in out and str(fr["AAA"].index[-1].date()) in out and "6 rows added of 6" in out


def test_predict_below_the_market_share_exits_nonzero_and_writes_nothing(tmp_path, monkeypatch):
    fr = _frames(n=420)
    b = R.train_bundle(_cut(fr, 400))
    fr["BBB"].iloc[-1, :4] = np.nan
    _patch_predict(monkeypatch, fr, b)
    with pytest.raises(SystemExit) as e:
        R.main(["predict", "--bundle", "x", "--db", str(tmp_path / "p.db")])
    assert e.value.code and not (tmp_path / "p.db").exists()


def test_candidate_predict_needs_bundle_and_db_together(tmp_path):
    for argv in (["predict", "--bundle", "x"], ["predict", "--db", str(tmp_path / "p.db")]):
        with pytest.raises(SystemExit) as e:
            R.main(argv)
        assert e.value.code == 2


def test_train_31_requires_a_new_out_path(tmp_path, monkeypatch):
    live = tmp_path / "live.joblib"
    monkeypatch.setattr(R, "BUNDLE", live)
    monkeypatch.setattr(R, "build_panel_ragged", lambda *a, **k: _panel(_frames(n=420)))
    with pytest.raises(SystemExit) as e:
        R.main(["train", "--universe", "31"])
    assert e.value.code == 2
    old = tmp_path / "old.joblib"
    old.write_text("keep")
    with pytest.raises(SystemExit):
        R.main(["train", "--universe", "31", "--out", str(old)])
    assert old.read_text() == "keep"
    R.main(["train", "--universe", "31", "--out", str(tmp_path / "new.joblib")])
    assert (tmp_path / "new.joblib").exists() and not live.exists()


def test_sigma_percentile_matches_risk_level_cuts():
    hist = list(range(1, 101)) + [50.5]            # 50 of the 100 previous values are below 50.5
    assert R.sigma_percentile(hist) == 50.0
    assert R.risk_level(hist) == "normal"
    assert R.sigma_percentile([1.0] * 10) is None   # under RISK_MIN - 1 past values
    assert R.risk_level([1.0] * 10) == "normal"


def test_predict_rows_carry_sigma_pct():
    fr = _frames(n=421)                             # same helpers as test_predict_uses_the_newest_stored_session...
    rows = R.predict_rows(fr, R.train_bundle(_cut(fr, 400)))
    assert rows and all(len(r) == 11 for r in rows)
    assert all(r[10] is None or 0 <= r[10] <= 100 for r in rows)

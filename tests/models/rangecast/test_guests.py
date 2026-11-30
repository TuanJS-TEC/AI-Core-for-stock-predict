"""Guest symbols: forecast with the host bundle without taking part in the *_mkt features."""
import numpy as np
import pandas as pd
import pytest

from ai_core.models.rangecast import rangecast as R
from ai_core.prices import config as PC

HOSTS = ("AAA", "BBB", "CCC")


def _frames(syms, n=420, seed=0, scale=0.01):
    idx = pd.bdate_range("2023-01-02", periods=n, name="session_date")
    out = {}
    for k, s in enumerate(syms):
        rng = np.random.default_rng(seed + k)
        close = 20 * np.exp(np.cumsum(rng.normal(0, scale, n)))
        open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, n))
        hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n)); lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
        out[s] = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": 1e6}, index=idx)
    return out


def _jump(f, pct):
    """The last close moves by pct from the one before."""
    f = f.copy()
    f.iloc[-1, f.columns.get_loc("close")] = f["close"].iloc[-2] * (1 + pct)
    f.iloc[-1, f.columns.get_loc("high")] = max(f["high"].iloc[-1], f["close"].iloc[-1])
    f.iloc[-1, f.columns.get_loc("low")] = min(f["low"].iloc[-1], f["close"].iloc[-1])
    return f


def _setup():
    hosts = _frames(HOSTS)
    return hosts, R.train_bundle(hosts), _frames(("DGC", "IDC"), seed=50, scale=0.03)


def _rows(fr, bundle):
    return {(r[0], r[2]): r for r in R.predict_rows(fr, bundle, created_at="t")}


def test_guests_add_rows_and_leave_the_host_rows_exactly_as_they_were():
    hosts, bundle, guests = _setup()
    alone, mixed = _rows(hosts, bundle), _rows({**hosts, **guests}, bundle)
    assert {s for s, _ in mixed} == {*HOSTS, "DGC", "IDC"}
    assert {k: mixed[k] for k in alone} == alone


def test_guest_features_use_the_host_market_mean():
    hosts, _, guests = _setup()
    x = R.features({**hosts, **guests}, market=list(HOSTS))
    host_mkt = R.features(hosts).loc["AAA"]["har_rv_d_mkt"]
    pd.testing.assert_series_equal(x.loc["DGC"]["har_rv_d_mkt"], host_mkt)


def test_guests_do_not_count_towards_the_market_share():
    hosts, bundle, guests = _setup()
    broken = {**hosts, **guests}
    broken["AAA"] = broken["AAA"].copy()
    broken["AAA"].iloc[-1] = np.nan          # 2 of 3 hosts left, below the 90% share however many guests have data
    assert R.predict_rows(broken, bundle) == []


def test_hnx_limit_and_seam_are_ten_percent():
    assert R.limit_of("IDC") == 0.10 and R.limit_of("DGC") == R.LIMIT
    hosts, bundle, guests = _setup()
    for s in guests:
        guests[s] = _jump(guests[s], 0.095)  # a legal HNX session, above the HOSE sync band
    rows = _rows({**hosts, **guests}, bundle)
    assert ("IDC", 2) in rows
    assert ("DGC", 2) not in rows
    assert set(PC.HNX) == {"IDC", "PVS", "SHS"}


def test_hnx_band_may_pass_the_hose_limit():
    lo, hi = R.band(np.array([1.0]), (-1.0, 1.0), 2, limit=0.10)
    assert np.isclose(lo[0], 2 * np.log(0.90)) and np.isclose(hi[0], 2 * np.log(1.10))


def test_attach_guests_keeps_the_host_calendar_and_skips_a_missing_file(tmp_path, capsys):
    hosts, _, guests = _setup()
    g = guests["DGC"].rename_axis("time").reset_index()
    extra = g.iloc[[-1]].assign(time=g["time"].iloc[-1] + pd.Timedelta(days=5))   # a date no host has
    pd.concat([g, extra]).to_parquet(tmp_path / "DGC_stock.parquet", index=False)
    out = R.attach_guests(hosts, ["DGC", "IDC"], stock_dir=tmp_path)
    assert list(out) == [*HOSTS, "DGC"]
    assert out["DGC"].index.equals(hosts["AAA"].index) and out["AAA"] is hosts["AAA"]
    assert "IDC" in capsys.readouterr().out


def test_predict_command_serves_the_configured_guests_of_a_v2_bundle(tmp_path, monkeypatch, capsys):
    hosts, bundle, guests = _setup()
    guests["DGC"].rename_axis("time").reset_index().to_parquet(tmp_path / "DGC_stock.parquet", index=False)
    panel = type("P", (), {"ohlcv": hosts, "on_calendar": lambda self, s: hosts[s]})()
    monkeypatch.setattr(R, "load_bundle", lambda path=None: bundle)
    monkeypatch.setattr(R, "build_panel_ragged", lambda *a, **k: panel)
    monkeypatch.setattr(PC, "RANGE_GUESTS", ("DGC",))
    R.main(["predict", "--bundle", "x", "--db", str(tmp_path / "p.db"), "--stock-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "3/3 symbols contribute" in out and "8 rows added of 8" in out


@pytest.mark.parametrize("break_guest", [
    lambda f: f.mask(f.index.to_series().eq(f.index[-1]), axis=0),            # newest session missing
    lambda f: _jump(f, 0.30),                                                 # a large jump
    lambda f: _frames(("X",), seed=999, scale=0.08)["X"]],                    # every price replaced
    ids=["missing_newest", "large_jump", "replaced"])
def test_k0_no_state_of_a_guest_changes_a_host_row(break_guest):
    hosts, bundle, guests = _setup()
    alone = _rows(hosts, bundle)
    mixed = _rows({**hosts, "DGC": break_guest(guests["DGC"]), "IDC": break_guest(guests["IDC"])}, bundle)
    assert alone and {k: mixed[k] for k in alone} == alone


def test_a_guest_with_newer_prices_does_not_move_the_base_date(tmp_path, monkeypatch, capsys):
    hosts, bundle, guests = _setup()
    g = guests["DGC"].rename_axis("time").reset_index()
    later = g.iloc[[-1]].assign(time=g["time"].iloc[-1] + pd.offsets.BDay(1))
    pd.concat([g, later]).to_parquet(tmp_path / "DGC_stock.parquet", index=False)
    panel = type("P", (), {"ohlcv": hosts, "on_calendar": lambda self, s: hosts[s]})()
    monkeypatch.setattr(R, "load_bundle", lambda path=None: bundle)
    monkeypatch.setattr(R, "build_panel_ragged", lambda *a, **k: panel)
    monkeypatch.setattr(PC, "RANGE_GUESTS", ("DGC",))
    R.main(["predict", "--bundle", "x", "--db", str(tmp_path / "p.db"), "--stock-dir", str(tmp_path)])
    assert f"base {hosts['AAA'].index[-1].date()}" in capsys.readouterr().out
    import sqlite3
    bases = {r[0] for r in sqlite3.connect(tmp_path / "p.db").execute("select base_date from range_forecast")}
    assert bases == {str(hosts["AAA"].index[-1].date())}


# --- regression, R14 erratum: labels and emission must read the same step band of the symbol ---------------------------
def _step(f, k, pct):
    """The return into session k is exactly pct; every later return stays what it was."""
    f = f.copy()
    f.iloc[k:, :4] *= (1 + pct) * f["close"].iloc[k - 1] / f["close"].iloc[k]
    return f


@pytest.mark.parametrize("symbol,pct,flagged", [
    ("IDC", 0.095, False), ("IDC", -0.099, False), ("IDC", 0.11, True), ("DGC", 0.069, False), ("DGC", 0.095, True)])
def test_labels_and_emission_flag_the_same_steps(symbol, pct, flagged):
    f = {symbol: _step(_frames((symbol,), scale=0.005)[symbol], 200, pct)}
    day = f[symbol].index
    for h in (2, 5):
        status = R.targets(f, h).loc[symbol]["status"]
        assert status.loc[day[199]] == ("seam" if flagged else "ok")          # its label window holds the step
    assert R.emission_mask(f).loc[(symbol, day[200]), "reason"] == ("seam" if flagged else "")
    assert R.ret_band_of(symbol) == (0.102 if symbol == "IDC" else PC.SYNC_RET_BAND)

"""ai_core.prices.audit on synthetic parquet files."""
import numpy as np
import pandas as pd
import pytest

from ai_core.prices import audit as A

NONE = np.array([], "datetime64[D]")
DAYS = pd.bdate_range("2024-03-04", periods=30)


def _write(d, sym, days, close, volume=None):
    d.mkdir(exist_ok=True)
    pd.DataFrame({"time": (days + pd.Timedelta(hours=7)).tz_localize("UTC"), "open": close, "high": close, "low": close,
                  "close": close, "volume": np.ones(len(days)) if volume is None else volume}
                 ).to_parquet(d / f"{sym}_stock.parquet", index=False)


def _data(tmp_path):
    close = np.full(30, 10.0)
    close[10:] *= 1.12          # +12% across the missing session 10
    close[20:] *= 1.10          # a one-session +10% step
    volume = np.ones(30)
    volume[5] = 0
    keep = np.arange(30) != 10
    _write(tmp_path, "X", DAYS[keep], close[keep], volume[keep])
    _write(tmp_path, "Y", DAYS, np.full(30, 10.0))
    ref_close = close[keep].copy()
    ref_close[3] += 0.05
    _write(tmp_path / "ref", "X", DAYS[keep], ref_close)
    _write(tmp_path / "ref", "Y", DAYS, np.full(30, 10.0))


def test_counts_gaps_jumps_and_basis(tmp_path):
    _data(tmp_path)
    table, events = A.audit(tmp_path, ["X", "Y"], ref_dir=tmp_path / "ref", holidays=NONE)
    assert list(table.columns) == A.TABLE_COLS and list(events.columns) == A.EVENT_COLS
    x, y = table.set_index("symbol").loc["X"], table.set_index("symbol").loc["Y"]
    assert (x.rows, x.gaps, x.jumps, x.gap_jumps, x.zero_volume) == (29, 1, 1, 1, 1)
    assert x.basis_diff_max == pytest.approx(0.05)
    assert x.max_abs_ret == pytest.approx(0.12)
    assert (y.gaps, y.jumps, y.gap_jumps, y.zero_volume, y.basis_diff_max) == (0, 0, 0, 0, 0)
    assert list(zip(events.reason, events.sessions_between)) == [("gap_jump", 2), ("jump", 1)]


def test_without_ref_dir_basis_is_nan(tmp_path):
    _data(tmp_path)
    table, _ = A.audit(tmp_path, ["X"], holidays=NONE)
    assert table.basis_diff_max.isna().all()


def test_main_writes_both_tables(tmp_path):
    _data(tmp_path)
    out = tmp_path / "audit.md"
    A.main(["--stock-dir", str(tmp_path), "--symbols", "X", "Y", "--ref-dir", str(tmp_path / "ref"), "--out", str(out)])
    text = out.read_text()
    assert "gap_jumps" in text and "sessions_between" in text

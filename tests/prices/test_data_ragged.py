"""build_panel_ragged: symbols that start late or miss sessions are padded with NaN on the shared calendar."""
import json

import numpy as np
import pandas as pd
import pytest

from ai_core.prices.data import build_panel, build_panel_ragged

NONE = np.array([], "datetime64[D]")
DAYS = pd.bdate_range("2024-03-04", periods=30)


def _raw(days):
    f = pd.DataFrame({c: np.arange(1.0, len(days) + 1) for c in ["open", "high", "low", "close", "volume"]},
                     index=pd.DatetimeIndex(days, name="date"))
    f["stamp"] = days + pd.Timedelta(hours=7)
    return f


def test_late_listing_is_padded_with_nan():
    raw = {"A": _raw(DAYS), "B": _raw(DAYS[10:])}
    with pytest.raises(ValueError):
        build_panel(["A", "B"], raw=dict(raw), holidays=NONE)
    p = build_panel_ragged(["A", "B"], raw=raw, holidays=NONE)
    assert p.dates.equals(pd.DatetimeIndex(DAYS))
    assert p.ohlcv["B"].iloc[:10].isna().all().all()
    assert p.ohlcv["B"].iloc[10:].notna().all().all()


def test_matches_build_panel_when_aligned():
    raw = {"A": _raw(DAYS), "B": _raw(DAYS)}
    a = build_panel(["A", "B"], raw=dict(raw), holidays=NONE)
    b = build_panel_ragged(["A", "B"], raw=dict(raw), holidays=NONE)
    assert a.dates.equals(b.dates) and a.calendar.equals(b.calendar)
    for s in "AB":
        pd.testing.assert_frame_equal(a.ohlcv[s], b.ohlcv[s], check_freq=False)


def test_missing_inner_session_is_nan_and_stamp_is_filled():
    p = build_panel_ragged(["A", "B"], raw={"A": _raw(DAYS), "B": _raw(DAYS.delete(15))}, holidays=NONE)
    assert p.ohlcv["B"].loc[DAYS[15]].isna().all()
    assert p.ohlcv["B"].drop(index=DAYS[15]).notna().all().all()
    assert not pd.isna(p.stamps).any() and len(p.stamps) == len(DAYS)


def test_dataset_id_read_from_manifest(tmp_path):
    for s, days in (("A", DAYS), ("B", DAYS[10:])):
        pd.DataFrame({"time": (days + pd.Timedelta(hours=7)).tz_localize("UTC"), "open": 1.0, "high": 1.0, "low": 1.0,
                      "close": 1.0, "volume": 1}).to_parquet(tmp_path / f"{s}_stock.parquet", index=False)
    assert build_panel_ragged(["A", "B"], stock_dir=tmp_path, holidays=NONE).dataset_id is None
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset_id": "abc"}))
    assert build_panel_ragged(["A", "B"], stock_dir=tmp_path, holidays=NONE).dataset_id == "abc"

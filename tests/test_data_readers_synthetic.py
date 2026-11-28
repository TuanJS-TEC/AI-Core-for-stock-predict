"""The data readers whose real-data tests are skipped on a clean checkout (needs_data), run on tiny synthetic files.
These check reading, joining and point-in-time rules; they say nothing about the real data or the models."""
import numpy as np
import pandas as pd
import pytest

from ai_core.fusion.prices import load_prices
from ai_core.models.mmf import fund_quarter as FQ
from ai_core.models.mmf import fundamentals as F


def test_load_prices_reads_each_symbol_file_as_trading_days(tmp_path):
    for symbol, close in (("BBB", 20.0), ("AAA", 10.0)):
        pd.DataFrame({"time": pd.to_datetime(["2026-01-06 07:00", "2026-01-05 07:00"]).tz_localize("UTC"),
                      "open": close, "high": close, "low": close, "close": [close + 1, close], "volume": 100}
                     ).to_parquet(tmp_path / f"{symbol}_stock.parquet")
    out = load_prices(symbols=["BBB", "AAA"], stock_dir=tmp_path)
    assert list(out.columns) == ["date", "symbol", "open", "high", "low", "close", "volume"]
    assert out.symbol.tolist() == ["AAA", "AAA", "BBB", "BBB"]
    assert out.date.tolist() == [pd.Timestamp("2026-01-05"), pd.Timestamp("2026-01-06")] * 2
    assert out.close.tolist() == [10.0, 11.0, 20.0, 21.0]


def _annual_file(path):
    items = {"is_lai_co_ban_tren_co_phieu": (1000.0, 1500.0), "is_lai_lo_thuan_sau_thue": (10.0, 15.0),
             "bs_von_chu_so_huu_4d280b22": (50.0, 60.0), "bs_tong_tai_san": (100.0, 150.0),
             "bs_no_phai_tra": (50.0, 90.0), "is_doanh_so_thuan": (200.0, 250.0)}
    pd.DataFrame([{"ticker": "FPT", "statement": "x", "item_code": code, "year": year, "value": value}
                  for code, values in items.items() for year, value in zip((2023, 2024), values)]).to_parquet(path)


def test_annual_ratios_reads_the_long_file(tmp_path):
    _annual_file(tmp_path / "bctc.parquet")
    a = F.annual_ratios(tmp_path / "bctc.parquet").set_index(["symbol", "year"])
    last = a.loc[("FPT", 2024)]
    assert last.available_at == pd.Timestamp("2025-04-01")
    assert (last.eps, last.eps_yoy, last.roe, last.roa, last.de, last.rev_yoy) == pytest.approx(
        (1500, 0.5, 0.25, 0.1, 1.5, 0.25))
    assert np.isnan(last.gross_margin) and np.isnan(a.loc[("FPT", 2023)].eps_yoy)


def test_add_fundamentals_waits_for_the_filing_date(tmp_path, monkeypatch):
    _annual_file(tmp_path / "bctc.parquet")
    ratios = F.annual_ratios(tmp_path / "bctc.parquet")
    monkeypatch.setattr(F, "annual_ratios", lambda: ratios)
    rows = pd.DataFrame({"symbol": "FPT", "as_of_session": pd.to_datetime(["2025-03-31", "2025-04-01"]), "close": 100.0})
    out = F.add_fundamentals(rows)
    assert out.ep.tolist() == pytest.approx([1000 / 100_000, 1500 / 100_000])
    assert out.has_bctc.tolist() == [1.0, 1.0]


def _quarter_files(directory):
    keys = [(2025, 1), (2025, 2), (2025, 3), (2025, 4), (2026, 1)]
    head = pd.DataFrame([{"ticker": t, "yearReport": y, "lengthReport": q} for t in ("FPT", "ACB") for y, q in keys])
    published = [f"{y + (q == 4)}-{q % 4 * 3 + 1:02d}-20T00:00:00" for y, q in keys] * 2
    head.assign(publicDate=published, isa3=100.0, isa5=40.0, isa22=[1.0, 2.0, 3.0, 4.0, 5.0] * 2
                ).to_parquet(directory / "bctc_quarter_vci_income_statement.parquet")
    head.assign(bsa1=60.0, bsa53=200.0, bsa54=120.0, bsa55=30.0, bsa78=80.0, bsa80=10_000_000.0
                ).to_parquet(directory / "bctc_quarter_vci_balance_sheet.parquet")


def test_quarter_ratios_reads_both_statements(tmp_path):
    _quarter_files(tmp_path)
    q = FQ.quarter_ratios(tmp_path).set_index(["symbol", "year", "quarter"])
    assert np.isnan(q.loc[("FPT", 2025, 3), "np_ttm"])                      # three quarters are not a year
    assert q.loc[("FPT", 2025, 4), "np_ttm"] == 10 and q.loc[("FPT", 2026, 1), "np_ttm"] == 14
    last = q.loc[("FPT", 2026, 1)]
    assert (last.q_np_yoy, last.q_gross_margin, last.q_de, last.shares) == pytest.approx((4.0, 0.4, 1.5, 1000.0))
    assert last.public_date == pd.Timestamp("2026-04-20")
    assert np.isnan(q.loc[("ACB", 2026, 1), "q_gross_margin"])              # banks have no gross profit


def test_add_quarter_uses_a_filing_from_the_next_day(tmp_path):
    _quarter_files(tmp_path)
    rows = pd.DataFrame({"symbol": "FPT", "as_of_session": pd.to_datetime(["2026-04-20", "2026-04-21"]), "close": 50.0})
    out = FQ.add_quarter(rows, pd.bdate_range("2026-01-01", "2026-06-30"), FQ.quarter_ratios(tmp_path))
    assert out.q_roe.tolist() == pytest.approx([10 / 80, 14 / 80])
    assert out.q_fresh.tolist() == [0.0, 1.0]

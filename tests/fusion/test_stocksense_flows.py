import os

import pandas as pd
import pytest

from ai_core.fusion import stocksense_flows as F

# DDL copied from StockSenseVN db/migrations/036 and 037 (symbols reduced to its key)
DDL = """
CREATE TABLE symbols (symbol varchar(12) PRIMARY KEY);
CREATE TABLE investor_netflows (
  symbol text NOT NULL REFERENCES symbols(symbol) ON DELETE CASCADE, trade_date date NOT NULL,
  investor text NOT NULL CHECK (investor IN ('foreign', 'proprietary')),
  buy_value bigint NOT NULL, sell_value bigint NOT NULL, net_value bigint NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (symbol, trade_date, investor));
CREATE TABLE interbank_rates (trade_date date PRIMARY KEY, on_rate numeric, w1_rate numeric, m1_rate numeric, on_volume numeric,
  updated_at timestamptz NOT NULL DEFAULT now());
INSERT INTO symbols VALUES ('FPT'), ('VNM');
"""


@pytest.fixture
def pg():
    url = os.environ.get("STOCKSENSE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("STOCKSENSE_TEST_DATABASE_URL not set")
    import psycopg
    c = psycopg.connect(url, autocommit=True)
    c.execute("DROP SCHEMA IF EXISTS flows_test CASCADE")
    c.execute("CREATE SCHEMA flows_test")
    c.execute("SET search_path TO flows_test")
    c.execute(DDL)
    yield c
    c.execute("DROP SCHEMA flows_test CASCADE")
    c.close()


def frame(rows):
    """netflows.parquet rows: (symbol, investor, date, buyValue, sellValue, netValue)."""
    d = pd.DataFrame(rows, columns=["symbol", "investor", "date", "buyValue", "sellValue", "netValue"])
    return d.assign(date=pd.to_datetime(d["date"]))


def rates(rows):
    """interbank_vn.parquet rows: (date, on, 1w, 1m, on volume)."""
    d = pd.DataFrame(rows, columns=["date", "lai_suat_lien_nh_on", "lai_suat_lien_nh_1w", "lai_suat_lien_nh_1m", "doanh_so_lien_nh_on"])
    return d.assign(date=pd.to_datetime(d["date"]))


def test_push_netflows_updates_a_revised_session(pg):
    assert F.push_netflows(pg, frame([("FPT", "foreign", "2026-12-02", 10, 4, 6)]), "2026-11-01") == 1
    F.push_netflows(pg, frame([("FPT", "foreign", "2026-12-02", 10, 7, 3)]), "2026-11-01")
    assert pg.execute("SELECT buy_value, sell_value, net_value FROM investor_netflows").fetchall() == [(10, 7, 3)]


def test_push_netflows_skips_symbols_the_web_does_not_have(pg):
    assert F.push_netflows(pg, frame([("ZZZ", "foreign", "2026-12-02", 1, 1, 0), ("VNM", "proprietary", "2026-12-02", 5, 1, 4)]),
                           "2026-11-01") == 1
    assert pg.execute("SELECT symbol, investor FROM investor_netflows").fetchall() == [("VNM", "proprietary")]


def test_push_netflows_only_sends_sessions_since(pg):
    F.push_netflows(pg, frame([("FPT", "foreign", "2026-10-01", 1, 1, 0), ("FPT", "foreign", "2026-12-02", 1, 1, 0)]), "2026-11-01")
    assert pg.execute("SELECT trade_date::text FROM investor_netflows").fetchall() == [("2026-12-02",)]


def test_push_interbank_stores_nan_as_null(pg):
    assert F.push_interbank(pg, rates([("2026-12-02", 4.0, 4.65, 6.8, float("nan"))]), "2026-01-01") == 1
    assert pg.execute("SELECT on_rate::float8, w1_rate::float8, on_volume FROM interbank_rates").fetchone() == (4.0, 4.65, None)


def test_push_interbank_updates_a_day_the_source_completed(pg):
    F.push_interbank(pg, rates([("2026-12-02", float("nan"), 4.65, 6.8, float("nan"))]), "2026-01-01")
    F.push_interbank(pg, rates([("2026-12-02", 4.0, 4.65, 6.8, 835432.0)]), "2026-01-01")
    assert pg.execute("SELECT on_rate::float8, on_volume::float8 FROM interbank_rates").fetchone() == (4.0, 835432.0)

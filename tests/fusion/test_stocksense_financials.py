import os

import pytest

from ai_core.fusion import stocksense_financials as F

# DDL copied from StockSenseVN db/migrations/044 and 045 (symbols and daily_prices reduced to what the push reads)
DDL = """
CREATE TABLE symbols (symbol varchar(12) PRIMARY KEY, is_enabled boolean NOT NULL DEFAULT true);
CREATE TABLE annual_financials (symbol text NOT NULL REFERENCES symbols(symbol) ON DELETE CASCADE, fiscal_year integer NOT NULL,
  net_profit bigint, equity bigint, updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (symbol, fiscal_year));
CREATE TABLE symbol_valuations (symbol text PRIMARY KEY REFERENCES symbols(symbol) ON DELETE CASCADE, trade_date date NOT NULL,
  close numeric NOT NULL, eps numeric NOT NULL, pe numeric, pb numeric,
  fiscal_period text NOT NULL CHECK (fiscal_period ~ '^Q[1-4] \\d{4}$'), shares_pending boolean NOT NULL, updated_at timestamptz NOT NULL DEFAULT now());
CREATE TABLE daily_prices (symbol varchar(12), trade_date date, close numeric, adj_close numeric, PRIMARY KEY (symbol, trade_date));
INSERT INTO symbols VALUES ('FPT', true), ('VCB', true), ('OLD', false);
"""


def statement(key, values, currency="VND"):
    """A Finhay statement: `key` nested one level down, values by column key, plus a decoy line."""
    cols = [{"key": k, "periodType": "ttm" if k == "ttm" else "annual"} for k in values]
    return {"currency": currency, "columns": cols, "rows": [
        {"key": "decoy", "values": {k: 1 for k in values}, "children": [{"key": key, "values": values, "children": []}]}]}


def company(profit_key="loinhuansauthuethunhapdoanhnghiep", equity_key="vonchusohuu_tong"):
    balance = statement(equity_key, {"2025-12-31": 110, "2024-12-31": 90, "2023-12-31": 70})
    balance["rows"].append({"key": "cophieuphothongcoquyenbieuquyet", "values": {"2025-12-31": 10_000_000, "2024-12-31": 5_000_000}})
    return {"income-statement": statement(profit_key, {"ttm": 99, "2025-12-31": 30, "2024-12-31": 20}), "balance-sheet": balance}


def snapshot(price=20_000, shares=1_000, eps=2_000, pe=10.0, pb=1.5):
    """1,000 shares: the charter capital of company() at the end of 2025 over the 10,000 VND par."""
    return {"quote": {"price": price, "tradingDate": "2026-12-11"}, "overview": {"sharesOutstanding": shares},
            "ratios": {"eps": eps, "peRatio": pe, "pbRatio": pb, "basis": {"fiscalPeriod": "Q3 2026"}}}


def serve(path, statement=None, **snap):
    return company()[statement] if statement else snapshot(**snap)


@pytest.mark.parametrize("keys", [("loinhuansauthuethunhapdoanhnghiep", "vonchusohuu_tong"), ("lnsauthue", "vonchusohuu_tong"),
                                  ("loinhuansauthue", "vonchusohuu")])   # corporate, securities, bank
def test_annual_rows_reads_each_template_and_leaves_ttm_out(keys):
    s = company(*keys)
    assert F.annual_rows(s["income-statement"], s["balance-sheet"]) == [(2023, None, 70), (2024, 20, 90), (2025, 30, 110)]


def test_annual_rows_refuses_an_unknown_layout_or_currency():
    s = company(profit_key="something_new")
    with pytest.raises(ValueError):
        F.annual_rows(s["income-statement"], s["balance-sheet"])
    with pytest.raises(ValueError):
        F.annual_rows(statement("lnsauthue", {"2025-12-31": 1}, "USD"), company()["balance-sheet"])


@pytest.fixture
def pg():
    url = os.environ.get("STOCKSENSE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("STOCKSENSE_TEST_DATABASE_URL not set")
    import psycopg
    c = psycopg.connect(url, autocommit=True)
    c.execute("DROP SCHEMA IF EXISTS financials_test CASCADE")
    c.execute("CREATE SCHEMA financials_test")
    c.execute("SET search_path TO financials_test")
    c.execute(DDL)
    yield c
    c.execute("DROP SCHEMA financials_test CASCADE")
    c.close()


def test_push_covers_enabled_symbols_and_one_failure_does_not_stop_the_rest(pg):
    def fetch(path, statement=None):
        if "/FPT" in path:
            raise TimeoutError("down")
        assert "/OLD" not in path
        return serve(path, statement)
    assert F.push(pg, fetch, pause=0) == (3, ["FPT"])
    assert pg.execute("SELECT symbol, fiscal_year, net_profit, equity FROM annual_financials ORDER BY fiscal_year").fetchall() == [
        ("VCB", 2023, None, 70), ("VCB", 2024, 20, 90), ("VCB", 2025, 30, 110)]


def test_push_updates_a_restated_year_and_keeps_a_profit_the_source_no_longer_serves(pg):
    pg.execute("INSERT INTO annual_financials VALUES ('VCB', 2023, 12, 69), ('VCB', 2025, 1, 1)")
    F.push(pg, serve, pause=0)
    assert pg.execute("SELECT fiscal_year, net_profit, equity FROM annual_financials WHERE symbol = 'VCB' ORDER BY 1").fetchall() == [
        (2023, 12, 70), (2024, 20, 90), (2025, 30, 110)]


def valuation(pg, **snap):
    F.push(pg, lambda path, statement=None: serve(path, statement, **snap), pause=0)
    row = pg.execute("SELECT trade_date::text, close::int, eps::int, pe::float8, pb::float8, fiscal_period, shares_pending FROM symbol_valuations WHERE symbol = 'VCB'").fetchone()
    return row


def base_price(pg, close, adj_close):
    pg.execute("INSERT INTO daily_prices VALUES ('VCB', '2025-12-30', %s, %s), ('VCB', '2026-12-11', 20000, 20000)", (close, adj_close))


def test_push_stores_the_latest_valuation(pg):
    base_price(pg, 30_000, 30_000)
    assert valuation(pg) == ("2026-12-11", 20000, 2000, 10.0, 1.5, "Q3 2026", False)
    assert valuation(pg, eps=1_000, pe=20.0)[2:4] == (1000, 20.0)                 # replaced, one row per symbol
    assert valuation(pg, eps=-500, pe=None)[2:4] == (-500, None)                  # a loss has no P/E


@pytest.mark.parametrize("adj_close, shares, pending", [
    (20_000, 1_000, True),      # 1.5 for 1 in the price (TCB 2026-10-29), not in the share count
    (20_000, 1_500, False),     # both
    (28_000, 1_000, False),     # a 7% cash dividend
    (30_000, 1_450, False),     # new shares sold, no price adjustment (SSI)
    (None, 1_000, True)])       # nothing to check against
def test_shares_pending_when_the_price_moved_for_shares_the_count_lacks(pg, adj_close, shares, pending):
    base_price(pg, 30_000, adj_close)
    assert valuation(pg, shares=shares)[-1] is pending


def test_a_snapshot_whose_ratios_disagree_is_refused_and_the_stored_row_kept(pg):
    base_price(pg, 30_000, 30_000)
    valuation(pg)
    sent, failed = F.push(pg, lambda path, statement=None: serve(path, statement, pe=25.0), pause=0)
    assert failed == ["FPT", "VCB"] and sent == 6                                 # the statements still went in
    assert pg.execute("SELECT pe::float8 FROM symbol_valuations WHERE symbol = 'VCB'").fetchone() == (10.0,)

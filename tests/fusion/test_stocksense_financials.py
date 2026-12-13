import os

import pytest

from ai_core.fusion import stocksense_financials as F

# DDL copied from StockSenseVN db/migrations/044 (symbols reduced to what the push reads)
DDL = """
CREATE TABLE symbols (symbol varchar(12) PRIMARY KEY, is_enabled boolean NOT NULL DEFAULT true);
CREATE TABLE annual_financials (symbol text NOT NULL REFERENCES symbols(symbol) ON DELETE CASCADE, fiscal_year integer NOT NULL,
  net_profit bigint, equity bigint, updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (symbol, fiscal_year));
INSERT INTO symbols VALUES ('FPT', true), ('VCB', true), ('OLD', false);
"""


def statement(key, values, currency="VND"):
    """A Finhay statement: `key` nested one level down, values by column key, plus a decoy line."""
    cols = [{"key": k, "periodType": "ttm" if k == "ttm" else "annual"} for k in values]
    return {"currency": currency, "columns": cols, "rows": [
        {"key": "decoy", "values": {k: 1 for k in values}, "children": [{"key": key, "values": values, "children": []}]}]}


def company(profit_key="loinhuansauthuethunhapdoanhnghiep", equity_key="vonchusohuu_tong"):
    return {"income-statement": statement(profit_key, {"ttm": 99, "2025-12-31": 30, "2024-12-31": 20}),
            "balance-sheet": statement(equity_key, {"2025-12-31": 110, "2024-12-31": 90, "2023-12-31": 70})}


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
    def fetch(path, statement):
        if "/FPT/" in path:
            raise TimeoutError("down")
        assert "/OLD/" not in path
        return company()[statement]
    assert F.push(pg, fetch, pause=0) == (3, ["FPT"])
    assert pg.execute("SELECT symbol, fiscal_year, net_profit, equity FROM annual_financials ORDER BY fiscal_year").fetchall() == [
        ("VCB", 2023, None, 70), ("VCB", 2024, 20, 90), ("VCB", 2025, 30, 110)]


def test_push_updates_a_restated_year_and_keeps_a_profit_the_source_no_longer_serves(pg):
    pg.execute("INSERT INTO annual_financials VALUES ('VCB', 2023, 12, 69), ('VCB', 2025, 1, 1)")
    F.push(pg, lambda path, statement: company()[statement], pause=0)
    assert pg.execute("SELECT fiscal_year, net_profit, equity FROM annual_financials WHERE symbol = 'VCB' ORDER BY 1").fetchall() == [
        (2023, 12, 70), (2024, 20, 90), (2025, 30, 110)]

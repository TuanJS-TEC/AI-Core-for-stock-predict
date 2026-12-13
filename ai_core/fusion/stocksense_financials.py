"""Financials of every StockSenseVN symbol from Finhay.

annual_financials (its migration 044): net profit and equity per year, from which the web computes ROE. Finhay serves 3
years of profit, 4 of equity; both include minority interests.
symbol_valuations (045): the latest EPS (trailing 4 quarters, parent's shareholders), P/E and P/B as Finhay computes them.
Its stock page is documented for Japan only, so the figures are cross-checked before they are stored.

Cron: chained after the 15:40 Finhay sync. Unset STOCKSENSE_DATABASE_URL = skip.
Use: .venv/bin/python -m ai_core.fusion.stocksense_financials
"""
import os
import sys
import time

from .finhay import get
from .stocksense import connect

# The same line has a different key per statement layout: corporate, securities, bank.
NET_PROFIT = ("loinhuansauthuethunhapdoanhnghiep", "lnsauthue", "loinhuansauthue")
EQUITY = ("vonchusohuu_tong", "vonchusohuu")
CHARTER = ("cophieuphothongcoquyenbieuquyet", "cophieuphothong", "vondieule")
PAR = 10_000          # VND of charter capital per share
PENDING = 1.10        # price adjustment / share growth above this: new shares not counted yet (smaller gaps are cash dividends)


def _flat(rows):
    for r in rows:
        yield r
        yield from _flat(r.get("children") or [])


def _annual(statement, keys) -> dict[int, int]:
    """{fiscal year: value} of the first of `keys` the statement has, without the TTM column."""
    if statement["currency"] != "VND":
        raise ValueError(f"currency {statement['currency']}")
    rows = {r["key"]: r["values"] for r in _flat(statement["rows"])}
    key = next((k for k in keys if k in rows), None)
    if key is None:
        raise ValueError(f"no row {' / '.join(keys)}")
    return {int(c["key"][:4]): int(rows[key][c["key"]]) for c in statement["columns"]
            if c["periodType"] == "annual" and rows[key].get(c["key"]) is not None}


def annual_rows(income, balance):
    """-> [(fiscal_year, net_profit | None, equity | None)], oldest first."""
    profit, equity = _annual(income, NET_PROFIT), _annual(balance, EQUITY)
    return [(y, profit.get(y), equity.get(y)) for y in sorted(profit.keys() | equity.keys())]


def push_statements(pg, symbol, income, balance):
    rows = annual_rows(income, balance)
    with pg.transaction(), pg.cursor() as cur:
        cur.executemany(
            """INSERT INTO annual_financials AS a (symbol, fiscal_year, net_profit, equity) VALUES (%s, %s, %s, %s)
               ON CONFLICT (symbol, fiscal_year) DO UPDATE SET net_profit = COALESCE(EXCLUDED.net_profit, a.net_profit),
                 equity = COALESCE(EXCLUDED.equity, a.equity), updated_at = now()""", [(symbol, *r) for r in rows])
    return len(rows)


def shares_pending(pg, symbol, shares, balance) -> bool:
    """True when the price was adjusted for a stock dividend, bonus or rights issue that Finhay's share count lacks (TCB
    stayed at the old count for over 6 weeks in 2026), which inflates EPS. Compares both since the last annual balance sheet;
    a year of cash dividends above ~10% is withheld too."""
    charter = _annual(balance, CHARTER)
    year = max(charter)
    row = pg.execute("SELECT close / adj_close FROM daily_prices WHERE symbol = %s AND trade_date <= %s AND adj_close IS NOT NULL ORDER BY trade_date DESC LIMIT 1",
                     (symbol, f"{year}-12-31")).fetchone()
    return not row or row[0] is None or float(row[0]) / (shares / (charter[year] / PAR)) > PENDING


def push_valuation(pg, symbol, snapshot, balance):
    quote, ratios = snapshot["quote"], snapshot["ratios"]
    price, eps, pe = quote["price"], ratios["eps"], ratios["peRatio"] if ratios["eps"] > 0 else None
    if pe is not None and abs(pe * eps / price - 1) > 0.01:
        raise ValueError(f"P/E {pe} x EPS {eps} is not the price {price}")
    pending = shares_pending(pg, symbol, snapshot["overview"]["sharesOutstanding"], balance)
    if pending:
        print(f"stocksense_financials: {symbol}: share count behind the price adjustment, valuation withheld")
    pg.execute(
        """INSERT INTO symbol_valuations (symbol, trade_date, close, eps, pe, pb, fiscal_period, shares_pending)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
           ON CONFLICT (symbol) DO UPDATE SET trade_date = EXCLUDED.trade_date, close = EXCLUDED.close, eps = EXCLUDED.eps,
             pe = EXCLUDED.pe, pb = EXCLUDED.pb, fiscal_period = EXCLUDED.fiscal_period,
             shares_pending = EXCLUDED.shares_pending, updated_at = now()""",
        (symbol, quote["tradingDate"], price, eps, pe, ratios["pbRatio"], ratios["basis"]["fiscalPeriod"], pending))


def push(pg, fetch=get, pause=0.5):
    """Upsert every enabled symbol; returns (symbol-years sent, symbols that failed). What is stored stays on a failure, and
    a year's value the source stops serving is kept."""
    sent, failed = 0, []
    for (symbol,) in pg.execute("SELECT symbol FROM symbols WHERE is_enabled ORDER BY symbol").fetchall():
        try:                                                  # one symbol must not stop the others
            path = f"market/vn/equities/{symbol}"
            balance = fetch(f"{path}/financial-statements", statement="balance-sheet")
            sent += push_statements(pg, symbol, fetch(f"{path}/financial-statements", statement="income-statement"), balance)
            push_valuation(pg, symbol, fetch(path), balance)
        except Exception as e:
            print(f"stocksense_financials: {symbol}: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(symbol)
        time.sleep(pause)
    return sent, failed


def main() -> None:
    url = os.environ.get("STOCKSENSE_DATABASE_URL")
    if not url:
        print("stocksense_financials: STOCKSENSE_DATABASE_URL not set, skip")
        return
    with connect(url) as pg:
        sent, failed = push(pg)
    print(f"stocksense_financials: {sent} symbol-years upserted, failed: {', '.join(failed) or 'none'}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

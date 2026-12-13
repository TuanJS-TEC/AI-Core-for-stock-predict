"""Annual net profit and equity of every StockSenseVN symbol from Finhay -> its annual_financials (migration 044), from
which the web computes ROE. Finhay serves 3 years of profit, 4 of equity; both include minority interests.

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


def push(pg, fetch=get, pause=0.5):
    """Upsert every enabled symbol; returns (rows sent, symbols that failed). A value the source stops serving is kept."""
    sent, failed = 0, []
    for (symbol,) in pg.execute("SELECT symbol FROM symbols WHERE is_enabled ORDER BY symbol").fetchall():
        try:
            path = f"market/vn/equities/{symbol}/financial-statements"
            rows = annual_rows(fetch(path, statement="income-statement"), fetch(path, statement="balance-sheet"))
        except Exception as e:                                # one symbol must not stop the others
            print(f"stocksense_financials: {symbol}: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(symbol)
            continue
        with pg.transaction(), pg.cursor() as cur:
            cur.executemany(
                """INSERT INTO annual_financials AS a (symbol, fiscal_year, net_profit, equity) VALUES (%s, %s, %s, %s)
                   ON CONFLICT (symbol, fiscal_year) DO UPDATE SET net_profit = COALESCE(EXCLUDED.net_profit, a.net_profit),
                     equity = COALESCE(EXCLUDED.equity, a.equity), updated_at = now()""", [(symbol, *r) for r in rows])
        sent += len(rows)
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

"""Producer side of the AI_Core -> StockSenseVN forecast contract forecast-ranges/1. The schema and fixtures are
byte-identical copies of StockSenseVN contracts/forecast-ranges/v1 (checked through SHA256SUMS); StockSenseVN runs the
consumer side on the same files. The rows push_ranges writes must pass the same checks the web applies on reading."""
import hashlib
import json
import math
from pathlib import Path

import pytest

from ai_core.fusion.stocksense import COVERAGE, push_ranges
from tests.fusion.test_stocksense import pg, rng, sq_ranges  # noqa: F401  (pg is a fixture)

DIR = Path(__file__).resolve().parents[1] / "contracts" / "forecast_ranges_v1"
SCHEMA_VERSION = "forecast-ranges/1"


def check_row(row):
    """(ok, dropped): the same rules as StockSenseVN apps/api/src/market/forecast-contract.js."""
    issues, dropped = [], []
    num = lambda v: None if v is None else float(v)  # noqa: E731
    low, high, cov = num(row.get("low_pct")), num(row.get("high_pct")), num(row.get("coverage"))
    if not isinstance(row.get("symbol"), str) or not (3 <= len(row["symbol"]) <= 5) or not row["symbol"].isalnum() or row["symbol"] != row["symbol"].upper():
        issues.append("symbol")
    if row.get("horizon") not in ("t2", "t5"):
        issues.append("horizon")
    if low is None or high is None:
        issues.append("band missing")
    elif abs(low) > 0.5 or abs(high) > 0.5:
        issues.append("band unit")
    elif not low < high:
        issues.append("band order")
    if cov is None or abs(cov - 0.8) > 1e-9:
        issues.append("coverage")
    if row.get("risk_level") not in ("low", "normal", "high"):
        issues.append("risk_level")
    lv = row.get("level_pcts")
    if lv is not None and not (len(lv) == 3 and all(v is not None and math.isfinite(v) and low <= v <= high for v in lv) and lv[0] <= lv[1] <= lv[2]):
        dropped.append("level_pcts")
    sp = row.get("sigma_pct")
    if sp is not None and not 0 <= sp <= 100:
        dropped.append("sigma_pct")
    return not issues, dropped


def test_fixture_copies_match_the_recorded_hashes():
    for line in (DIR / "SHA256SUMS").read_text().strip().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((DIR / name).read_bytes()).hexdigest() == digest, name


@pytest.mark.parametrize("name", ["current", "compatible-new-model", "missing-required", "wrong-unit"])
def test_rules_agree_with_the_fixtures(name):
    f = json.loads((DIR / "fixtures" / f"{name}.json").read_text())
    assert f["schemaVersion"] == SCHEMA_VERSION
    for i, row in enumerate(f["rows"]):
        ok, dropped = check_row(row)
        assert ok == f["expect"]["valid"][i], (name, i)
        if "dropped" in f["expect"]:
            assert dropped == f["expect"]["dropped"][i], (name, i)


def test_nominal_coverage_is_the_contract_constant():
    schema = json.loads((DIR / "schema.json").read_text())
    assert COVERAGE == schema["row"]["required"]["coverage"]["const"] == 0.8


def test_pushed_rows_pass_the_consumer_rules(pg):  # noqa: F811
    pg.execute("ALTER TABLE forecast_ranges ADD COLUMN IF NOT EXISTS sigma_pct double precision")
    sq = sq_ranges([rng(h=2, risk_level="normal", sigma_pct=41.5), rng(h=5, sigma_pct=None), rng(symbol="VNM", h=5, risk_level="low", sigma_pct=7.0)])
    assert push_ranges(sq, pg) == 3
    cur = pg.execute("""SELECT symbol, horizon, low_pct::float, high_pct::float, coverage::float, risk_level, sigma_pct, news_status,
                               has_news, sentiment_24h, risk_flags FROM forecast_ranges ORDER BY symbol, horizon""")
    names = [d.name for d in cur.description]
    rows = [dict(zip(names, r)) for r in cur.fetchall()]
    assert len(rows) == 3
    for row in rows:
        ok, dropped = check_row(row)
        assert ok and not dropped, row
    assert {r["sigma_pct"] for r in rows} == {41.5, None, 7.0}  # a percentile 0..100, never sigma in percent

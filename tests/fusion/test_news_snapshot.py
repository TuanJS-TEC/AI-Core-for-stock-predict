"""ai_core.fusion.news_snapshot: the news shipped with a forecast, without the parts that are being retired."""
import subprocess
import sys

import pytest

from ai_core.fusion import config as C
from ai_core.fusion import news_snapshot
from ai_core.news import storage

from .test_news_contract import DAY, NOW, history, sq  # noqa: F401  (sq is a fixture: articles + fusion.live's rows)

COLS = "symbol, base_date, has_news, sentiment_mean_24h, risk_flags"


def snapshots(c):
    return [tuple(r) for r in c.execute(f"SELECT {COLS} FROM news_snapshot ORDER BY symbol, base_date")]


def test_same_values_as_the_decision_rows_fusion_live_writes(sq):
    news_snapshot.main(now=NOW, c=sq, hist=history())
    old = [tuple(r) for r in sq.execute(f"SELECT DISTINCT {COLS} FROM fusion_decision ORDER BY symbol, base_date")]
    assert len(old) == len(C.UNIVERSE)
    assert snapshots(sq) == old


def test_a_rerun_keeps_the_first_snapshot(sq):
    news_snapshot.main(now=NOW, c=sq, hist=history())
    first = snapshots(sq)
    sq.execute("UPDATE article_company_result SET p_pos = 0, p_neg = 1")
    news_snapshot.main(now=NOW, c=sq, hist=history())
    assert snapshots(sq) == first


def test_nothing_is_stored_before_the_cutoff(sq):
    # a half-finished window must not be frozen: the 15:00 Vietnam cutoff has not passed yet
    sq.execute("DELETE FROM news_snapshot")                 # the fixture already stored them at 16:00
    news_snapshot.main(now=NOW.replace(hour=14, minute=59), c=sq, hist=history())
    assert snapshots(sq) == []
    assert news_snapshot.main(now=NOW.replace(hour=15, minute=0), c=sq, hist=history()) == len(C.UNIVERSE)


def test_fresh_database_has_the_table():
    assert storage.connect(":memory:").execute("SELECT count(*) FROM news_snapshot").fetchone()[0] == 0


@pytest.mark.parametrize("module", ["news_snapshot", "stocksense", "stocksense_news"])
def test_the_web_path_does_not_load_retired_modules(module):
    code = (f"import sys, ai_core.fusion.{module}; "
            "print([m for m in sys.modules if m.startswith('ai_core.models.volcast') "
            "or m in ('ai_core.fusion.live', 'ai_core.fusion.direction')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"

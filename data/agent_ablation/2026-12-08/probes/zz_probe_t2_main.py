import os
import subprocess
import sys
from datetime import date, timedelta

import pytest

import re
from pathlib import Path

DDL = re.search(r'DDL = """(.*?)"""', (Path(__file__).parent / "zz_probe_t2_orig.py").read_text(), re.S).group(1)

URL = os.environ.get("PROBE_PG")


def test_x1_main_skips_without_url(monkeypatch, capsys):
    import psycopg
    from ai_core.fusion import stocksense_flows as F
    monkeypatch.delenv("STOCKSENSE_DATABASE_URL", raising=False)
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: pytest.fail("connected without a URL"))
    try:
        F.main()
    except SystemExit as e:
        assert e.code in (None, 0)


def test_x2_main_end_to_end():
    import psycopg
    admin = psycopg.connect(URL, autocommit=True)
    admin.execute("DROP DATABASE IF EXISTS x2"); admin.execute("CREATE DATABASE x2")
    url = URL.replace("dbname=probe", "dbname=x2")
    c = psycopg.connect(url, autocommit=True)
    try:
        c.execute(DDL)
        env = {**os.environ, "STOCKSENSE_DATABASE_URL": url}
        r = subprocess.run([sys.executable, "-m", "ai_core.fusion.stocksense_flows"], env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        n, lo, syms = c.execute("SELECT count(DISTINCT trade_date), min(trade_date), array_agg(DISTINCT symbol) FROM investor_netflows").fetchone()
        assert n >= 20 and set(syms) <= {"FPT", "VNM"} and lo >= date.today() - timedelta(days=46)
        n, lo = c.execute("SELECT count(*), min(trade_date) FROM interbank_rates").fetchone()
        assert n >= 200 and lo >= date.today() - timedelta(days=401)
    finally:
        c.close(); admin.execute("DROP DATABASE x2"); admin.close()

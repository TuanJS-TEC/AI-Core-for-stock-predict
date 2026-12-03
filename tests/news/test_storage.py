import sqlite3

from ai_core.news import storage

# the CREATE TABLE range_forecast of storage.py before sigma_pct, copied verbatim
OLD_RANGE_FORECAST_DDL = """CREATE TABLE range_forecast (
                 symbol TEXT NOT NULL, base_date TEXT NOT NULL, h INTEGER NOT NULL, close REAL NOT NULL,
                 lo_pct REAL NOT NULL, hi_pct REAL NOT NULL, sigma REAL NOT NULL,
                 risk_level TEXT NOT NULL CHECK (risk_level IN ('low','normal','high')),
                 model_version TEXT NOT NULL, created_at TEXT NOT NULL,
                 PRIMARY KEY (symbol, base_date, h, model_version));"""


def test_connect_adds_sigma_pct_to_an_old_range_forecast(tmp_path):
    db = tmp_path / "old.db"
    old = sqlite3.connect(db)
    old.executescript(OLD_RANGE_FORECAST_DDL)
    old.execute("INSERT INTO range_forecast VALUES ('FPT','2026-12-03',2,1,-0.1,0.1,0.02,'normal','v','t')")
    old.commit(); old.close()
    c = storage.connect(db)
    assert "sigma_pct" in [r[1] for r in c.execute("PRAGMA table_info(range_forecast)")]
    assert [tuple(r) for r in c.execute("SELECT symbol, sigma_pct FROM range_forecast")] == [("FPT", None)]

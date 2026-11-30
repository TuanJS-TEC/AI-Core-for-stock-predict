"""Coverage guard of the bands shown on StockSenseVN (R15 preregistration section 8.2). Synthetic data only."""
import json
import os

import pandas as pd
import pytest

from ai_core.fusion import range_guard as G


def sessions(n, start="2026-01-05"):
    return pd.bdate_range(start, periods=n)


def flat(days, symbols=("AAA", "BBB")):
    """Closes that never move: every band [-x, +x] around 0 covers the realized return."""
    return {s: pd.Series(100.0, index=days) for s in symbols}


def served(days, h, symbols=("AAA", "BBB"), lo=-0.05, hi=0.05):
    return [{"data_date": d.date(), "symbol": s, "horizon": f"t{h}", "low_pct": lo, "high_pct": hi} for d in days for s in symbols]


def test_a_row_is_a_hit_when_the_realized_return_is_inside_its_band_bounds_included():
    days = sessions(5)
    closes = {"AAA": pd.Series([100, 101, 125, 90, 90.0], index=days)}
    rows = [{"data_date": days[0].date(), "symbol": "AAA", "horizon": "t2", "low_pct": -0.05, "high_pct": 0.25},   # +25%: on the bound
            {"data_date": days[1].date(), "symbol": "AAA", "horizon": "t2", "low_pct": -0.05, "high_pct": 0.05}]   # 90/101-1 = -10.9%
    got = G.coverage(rows, closes)
    assert got[2] == {"sessions": 2, "rows": 2, "coverage": 0.5, "first": str(days[0].date()), "last": str(days[1].date())}
    assert got[5]["sessions"] == 0 and got[5]["coverage"] is None


def test_rows_without_a_label_yet_are_left_out():
    days = sessions(10)
    got = G.coverage(served(days, 2), flat(days))
    assert got[2]["sessions"] == 8                       # the last two bases have no close two sessions later


def test_only_the_last_twenty_labelled_sessions_count():
    days = sessions(40)
    closes = flat(days)
    rows = served(days[:15], 2, lo=-0.05, hi=-0.01) + served(days[15:38], 2)   # 15 old misses, then 23 hits
    got = G.coverage(rows, closes)
    assert got[2]["sessions"] == 20 and got[2]["coverage"] == 1.0 and got[2]["first"] == str(days[18].date())


def test_a_symbol_without_prices_on_the_target_session_gives_no_label():
    days = sessions(8)
    closes = flat(days)
    closes["BBB"] = closes["BBB"].drop(days[4])
    got = G.coverage(served(days[:3], 2), closes)
    assert got[2]["rows"] == 5                           # BBB based on days[2] would need days[4]


@pytest.mark.parametrize("sessions_,cov,breach", [(4, 0.10, False), (5, 0.6999, True), (5, 0.70, False), (20, 0.90, False),
                                                  (20, 0.9001, True), (20, 0.80, False)])
def test_breach_needs_five_sessions_and_a_coverage_outside_70_90(sessions_, cov, breach):
    c = {2: {"sessions": sessions_, "coverage": cov}, 5: {"sessions": 0, "coverage": None}}
    assert bool(G.breaches(c)) is breach


def test_breach_is_checked_per_horizon():
    c = {2: {"sessions": 20, "coverage": 0.80}, 5: {"sessions": 6, "coverage": 0.55}}
    assert G.breaches(c) == [5]


GOOD = {2: {"sessions": 20, "coverage": 0.80}, 5: {"sessions": 20, "coverage": 0.79}}
BAD = {2: {"sessions": 20, "coverage": 0.80}, 5: {"sessions": 20, "coverage": 0.60}}


def test_without_a_breach_the_requested_state_is_used(tmp_path):
    latch = tmp_path / "latch.json"
    assert G.decide("production", GOOD, latch) == ("production", [])
    assert G.decide("experimental", GOOD, latch) == ("experimental", [])
    assert not latch.exists()


def test_a_breach_while_production_is_requested_latches_experimental(tmp_path):
    latch = tmp_path / "latch.json"
    assert G.decide("production", BAD, latch, now="2026-12-01T09:00:00+07:00") == ("experimental", [5])
    saved = json.loads(latch.read_text())
    assert saved["breach"] == [5] and saved["tripped_at"] == "2026-12-01T09:00:00+07:00" and saved["coverage"]["5"]["coverage"] == 0.60
    assert G.decide("production", GOOD, latch) == ("experimental", [])        # stays down once tripped, alert sent once


def test_a_breach_while_experimental_changes_nothing(tmp_path):
    latch = tmp_path / "latch.json"
    assert G.decide("experimental", BAD, latch) == ("experimental", [])
    assert not latch.exists()


def test_clearing_the_latch_needs_a_name_and_keeps_a_record(tmp_path):
    latch = tmp_path / "latch.json"
    G.decide("production", BAD, latch, now="2026-12-01T09:00:00+07:00")
    with pytest.raises(SystemExit):
        G.clear(latch, by="", reason="x")
    G.clear(latch, by="owner", reason="checked the data", now="2026-12-02T08:00:00+07:00")
    assert not latch.exists()
    (record,) = tmp_path.glob("latch.cleared-*.json")
    assert json.loads(record.read_text())["cleared"] == {"by": "owner", "reason": "checked the data", "at": "2026-12-02T08:00:00+07:00"}
    assert G.decide("production", GOOD, latch) == ("production", [])


@pytest.mark.parametrize("value", ["", None])
def test_requested_state_defaults_to_experimental(value, monkeypatch):
    if value is None:
        monkeypatch.delenv("RANGECAST_STATE", raising=False)
    else:
        monkeypatch.setenv("RANGECAST_STATE", value)
    assert G.requested_state() == "experimental"


def test_an_unknown_requested_state_is_refused(monkeypatch):
    monkeypatch.setenv("RANGECAST_STATE", "prod")
    with pytest.raises(ValueError):                      # not SystemExit: the push catches it and stays experimental
        G.requested_state()


# --- Postgres: the alert lands for every active admin, once per trip, with the outbox row of a verified channel.
DDL = """
CREATE TABLE users (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), role text NOT NULL, is_active boolean NOT NULL DEFAULT true);
CREATE TABLE user_alerts (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid NOT NULL REFERENCES users(id),
  symbol varchar(12), trade_date date NOT NULL, alert_type text NOT NULL CHECK (alert_type IN ('job_failed')),
  title text NOT NULL, message text NOT NULL, payload jsonb NOT NULL DEFAULT '{}');
CREATE TABLE notification_channels (user_id uuid NOT NULL REFERENCES users(id), channel text NOT NULL, verified_at timestamptz);
CREATE TABLE notification_outbox (id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id uuid NOT NULL, alert_id uuid NOT NULL
  REFERENCES user_alerts(id), channel text NOT NULL, UNIQUE (alert_id, channel));
"""


@pytest.fixture
def pg():
    url = os.environ.get("STOCKSENSE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("STOCKSENSE_TEST_DATABASE_URL not set")
    import psycopg
    c = psycopg.connect(url, autocommit=True)
    c.execute("DROP SCHEMA IF EXISTS guard_test CASCADE")
    c.execute("CREATE SCHEMA guard_test")
    c.execute("SET search_path TO guard_test, public")
    c.execute(DDL)
    yield c
    c.execute("DROP SCHEMA guard_test CASCADE")
    c.close()


def test_alert_reaches_active_admins_and_their_verified_channels(pg):
    a, b, _, _ = [pg.execute("INSERT INTO users(role, is_active) VALUES (%s, %s) RETURNING id", r).fetchone()[0]
                  for r in (("admin", True), ("admin", True), ("admin", False), ("trader", True))]
    pg.execute("INSERT INTO notification_channels VALUES (%s, 'email', now()), (%s, 'telegram', NULL)", (a, b))
    assert G.alert_admins(pg, [5], BAD) == 2
    rows = pg.execute("SELECT alert_type, title, payload->>'job_key' FROM user_alerts").fetchall()
    assert len(rows) == 2 and {r[0] for r in rows} == {"job_failed"} and {r[2] for r in rows} == {"rangecast.guard"}
    assert "T+5" in rows[0][1] and "thử nghiệm" in rows[0][1]
    assert pg.execute("SELECT count(*), min(channel) FROM notification_outbox").fetchone() == (1, "email")

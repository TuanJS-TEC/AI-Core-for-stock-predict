import os

import numpy as np
import pytest

from ai_core.fusion.stocksense import push, to_forecast
from ai_core.models.rangecast.rangecast import band
from ai_core.news import storage

VERSION = "decision-v1-trend"


def row(**kw):
    r = dict(symbol="FPT", base_date="2026-11-12", h=2, decision="LONG", p_up=0.5, p_down=0.3, margin=0.2,
             p_strong=0.6, call=None, has_news=0, sentiment_mean_24h=None, risk_flags="[]", reason="", version=VERSION,
             created_at="2026-11-12T08:30:00Z")
    r.update(kw)
    return r


def test_to_forecast_maps_labels_and_probs():
    f = to_forecast(row(decision="LONG", h=2, p_up=0.6, p_down=0.2, p_strong=0.7, call=None))
    assert (f["label"], f["horizon"], f["symbol"], f["data_date"]) == ("up", "t2", "FPT", "2026-11-12")
    assert f["hold"] == pytest.approx(0.3) and f["up"] == pytest.approx(0.525) and f["down"] == pytest.approx(0.175)
    assert f["confidence"] == "low"
    assert to_forecast(row(decision="AVOID", h=5))["label"] == "down"
    assert to_forecast(row(decision="AVOID", h=5))["horizon"] == "t5"


def test_to_forecast_hold_mid_only_with_weak_call():
    assert to_forecast(row(decision="NO_TRADE", p_strong=0.3, call="weak"))["confidence"] == "mid"
    assert to_forecast(row(decision="NO_TRADE", p_strong=0.3, call=None))["confidence"] == "low"
    assert to_forecast(row(decision="LONG", call="strong"))["confidence"] == "low"     # direction is NO-GO: never above low


def test_to_forecast_skips_invalid_and_incomplete():
    assert to_forecast(row(decision="DATA_INVALID")) is None
    assert to_forecast(row(p_strong=None)) is None
    assert to_forecast(row(p_up=None, p_down=None)) is None


@pytest.mark.parametrize("ps,up,down", [(0.0, 0.5, 0.2), (1.0, 0.5, 0.2), (0.6, 0.0, 0.0), (0.123456789, 0.333333, 0.333333)])
def test_probs_edge_cases(ps, up, down):
    f = to_forecast(row(p_strong=ps, p_up=up, p_down=down))
    assert all(0 <= f[k] <= 1 for k in ("up", "hold", "down"))
    assert abs(f["up"] + f["hold"] + f["down"] - 1) < 1e-4
    assert all(round(f[k], 7) == f[k] for k in ("up", "hold", "down"))


# --- Postgres: the 4 tables the bridge touches, DDL copied from StockSenseVN db/migrations/001 (+ 023 analysis_enabled).
DDL = """
CREATE TABLE symbols (symbol varchar(12) PRIMARY KEY, analysis_enabled boolean NOT NULL DEFAULT false);
CREATE TABLE market_batches (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, data_date date NOT NULL, batch_completed_at timestamptz,
  model_version text NOT NULL, state text NOT NULL, source_status text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (data_date, model_version));
CREATE TABLE market_summary (
  batch_id bigint PRIMARY KEY REFERENCES market_batches(id) ON DELETE CASCADE,
  advances integer NOT NULL CHECK (advances >= 0), nochanges integer NOT NULL CHECK (nochanges >= 0),
  declines integer NOT NULL CHECK (declines >= 0), labels_up integer NOT NULL CHECK (labels_up >= 0),
  labels_hold integer NOT NULL CHECK (labels_hold >= 0), labels_down integer NOT NULL CHECK (labels_down >= 0));
CREATE TABLE forecasts (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  batch_id bigint NOT NULL REFERENCES market_batches(id) ON DELETE CASCADE,
  symbol varchar(12) NOT NULL REFERENCES symbols(symbol) ON DELETE CASCADE,
  horizon text NOT NULL CHECK (horizon IN ('t2', 't5')),
  label text NOT NULL CHECK (label IN ('up', 'hold', 'down')),
  probability_up numeric(8, 7) NOT NULL CHECK (probability_up BETWEEN 0 AND 1),
  probability_hold numeric(8, 7) NOT NULL CHECK (probability_hold BETWEEN 0 AND 1),
  probability_down numeric(8, 7) NOT NULL CHECK (probability_down BETWEEN 0 AND 1),
  confidence text NOT NULL CHECK (confidence IN ('low', 'mid', 'high')),
  created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (batch_id, symbol, horizon),
  CHECK (abs(probability_up + probability_hold + probability_down - 1) < 0.0001));
CREATE TABLE forecast_ranges (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  batch_id bigint NOT NULL REFERENCES market_batches(id) ON DELETE CASCADE,
  symbol varchar(12) NOT NULL REFERENCES symbols(symbol) ON DELETE CASCADE,
  horizon text NOT NULL CHECK (horizon IN ('t2', 't5')),
  low_pct numeric(8, 6) NOT NULL CHECK (low_pct < 0), high_pct numeric(8, 6) NOT NULL CHECK (high_pct > 0),
  coverage numeric(4, 3) NOT NULL CHECK (coverage > 0 AND coverage < 1),
  risk_level text NOT NULL CHECK (risk_level IN ('low', 'normal', 'high')),
  has_news boolean NOT NULL DEFAULT false, sentiment_24h real, risk_flags text[] NOT NULL DEFAULT '{}',
  news_status text CHECK (news_status IN ('ok', 'unsupported', 'unavailable')),   -- migration 027
  created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (batch_id, symbol, horizon));
ALTER TABLE market_summary ADD COLUMN vol_low integer NOT NULL DEFAULT 0, ADD COLUMN vol_normal integer NOT NULL DEFAULT 0,
  ADD COLUMN vol_high integer NOT NULL DEFAULT 0;
ALTER TABLE forecast_ranges ADD COLUMN level_pcts real[];
ALTER TABLE forecast_ranges ADD COLUMN sigma_pct double precision CHECK (sigma_pct BETWEEN 0 AND 100);   -- migration 035
INSERT INTO symbols VALUES ('FPT', true), ('BID', false), ('VNM', true), ('KDH', true);
"""


@pytest.fixture
def pg():
    url = os.environ.get("STOCKSENSE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("STOCKSENSE_TEST_DATABASE_URL not set")
    import psycopg
    c = psycopg.connect(url, autocommit=True)
    c.execute("DROP SCHEMA IF EXISTS bridge_test CASCADE")
    c.execute("CREATE SCHEMA bridge_test")
    c.execute("SET search_path TO bridge_test")
    c.execute(DDL)
    c.autocommit = False
    yield c
    c.rollback()
    c.autocommit = True
    c.execute("DROP SCHEMA bridge_test CASCADE")
    c.close()


def sq_with(*rows):
    c = storage.connect(":memory:")
    for r in rows:
        c.execute(f"INSERT INTO fusion_decision ({','.join(r)}) VALUES ({','.join('?' * len(r))})", list(r.values()))
    return c


def one(pg, sql):
    return pg.execute(sql).fetchone()


def all_rows(pg, sql):
    return pg.execute(sql).fetchall()


def test_push_writes_batch_forecasts_summary(pg):
    sq = sq_with(row(h=2), row(h=5, decision="NO_TRADE", p_strong=0.3, call="weak"))
    assert push(sq, pg, VERSION) == 2
    assert one(pg, "SELECT data_date::text, model_version, state FROM market_batches") == ("2026-11-12", VERSION, "experimental")
    assert one(pg, "SELECT labels_up, labels_hold, labels_down FROM market_summary") == (0, 1, 0)   # T+5 counts
    assert one(pg, "SELECT label, confidence FROM forecasts WHERE horizon = 't5'") == ("hold", "mid")


def test_push_is_idempotent(pg):
    sq = sq_with(row(h=2), row(h=5))
    push(sq, pg, VERSION)
    before = all_rows(pg, "SELECT * FROM forecasts ORDER BY horizon")
    sq.execute("UPDATE fusion_decision SET p_strong = 0.99")          # rerun with different numbers
    assert push(sq, pg, VERSION) == 0
    assert all_rows(pg, "SELECT * FROM forecasts ORDER BY horizon") == before
    assert one(pg, "SELECT count(*) FROM market_batches") == (1,)


def test_push_skips_invalid_and_incomplete(pg):
    sq = sq_with(row(h=2, decision="DATA_INVALID", p_strong=None, p_up=None, p_down=None), row(h=5, p_strong=None),
                 row(base_date="2026-11-13", version="other-version"))
    assert push(sq, pg, VERSION) == 0
    assert one(pg, "SELECT count(*) FROM market_batches") == (0,)


def test_push_only_analysis_enabled(pg):
    sq = sq_with(row(h=2), row(h=5), row(symbol="BID"), row(symbol="NVL", h=5))
    assert push(sq, pg, VERSION) == 2
    assert one(pg, "SELECT array_agg(DISTINCT symbol) FROM forecasts") == (["FPT"],)


def test_push_batch_only_when_a_row_lands(pg):
    """Rows exist for the new date but none for an analysed symbol: no empty batch may become the 'latest' one."""
    sq = sq_with(row(symbol="BID"), row(symbol="NVL"))
    assert push(sq, pg, VERSION) == 0
    assert one(pg, "SELECT count(*) FROM market_batches") == (0,)


def test_main_bounds_connect_and_statement_time(monkeypatch):
    """A firewalled host or a held lock must fail fast: the push runs inside live_update.sh's live.lock, and a hang
    there makes every later live run skip (news collection stops)."""
    import psycopg
    from ai_core.fusion import stocksense
    seen = {}

    def fake_connect(url, **kw):
        seen.update(kw)
        raise psycopg.OperationalError("stop here")

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    monkeypatch.setenv("STOCKSENSE_DATABASE_URL", "postgresql://x@127.0.0.1/x")
    with pytest.raises(psycopg.OperationalError):
        stocksense.main()
    assert 0 < seen.get("connect_timeout", 0) <= 15
    assert "statement_timeout=" in seen.get("options", "") and "lock_timeout=" in seen.get("options", "")


def test_noop_rerun_keeps_batch_completed_at(pg):
    """The app header shows batch_completed_at: a rerun that inserts nothing must not move it to the last cron time."""
    sq = sq_with(row(h=2), row(h=5))
    push(sq, pg, VERSION)
    pg.execute("UPDATE market_batches SET batch_completed_at = '2000-01-01T00:00:00Z'")
    assert push(sq, pg, VERSION) == 0
    assert one(pg, "SELECT batch_completed_at::date::text FROM market_batches") == ("2000-01-01",)


def test_late_row_joins_existing_batch(pg):
    sq = sq_with(row(h=2))
    push(sq, pg, VERSION)
    pg.execute("UPDATE market_batches SET batch_completed_at = '2000-01-01T00:00:00Z'")
    sq.execute("INSERT INTO fusion_decision (symbol, base_date, h, decision, p_up, p_down, p_strong, call, has_news, "
               "risk_flags, version, created_at) VALUES ('FPT', '2026-11-12', 5, 'NO_TRADE', 0.4, 0.4, 0.3, 'weak', 0, "
               "'[]', ?, '2026-11-12T08:45:00Z')", (VERSION,))
    assert push(sq, pg, VERSION) == 1
    assert one(pg, "SELECT count(*) FROM market_batches") == (1,)
    assert one(pg, "SELECT labels_up, labels_hold, labels_down FROM market_summary") == (0, 1, 0)
    assert one(pg, "SELECT batch_completed_at::date::text FROM market_batches") != ("2000-01-01",)


def test_push_reports_stored_rows_that_differ(pg, capsys):
    """Stored forecasts stay as they are (immutable), but a later fusion.live REPLACE with other numbers is reported."""
    sq = sq_with(row(h=2), row(h=5))
    push(sq, pg, VERSION)
    capsys.readouterr()
    sq.execute("UPDATE fusion_decision SET p_strong = 0.99")
    assert push(sq, pg, VERSION) == 0
    out = capsys.readouterr().out
    assert "2 stored forecasts differ" in out
    push(sq, pg, VERSION)                                        # still differs: still reported, nothing rewritten
    assert one(pg, "SELECT max(probability_hold) FROM forecasts")[0] < 0.5


def test_push_since_skips_old_dates(pg):
    """The cron passes a recent `since`, so admin-deleted old batches are not recreated and newly enabled symbols are
    not back-filled into old batches."""
    sq = sq_with(row(base_date="2026-11-01"), row(base_date="2026-11-12"))
    assert push(sq, pg, VERSION, since="2026-11-05") == 1
    assert all_rows(pg, "SELECT data_date::text FROM market_batches") == [("2026-11-12",)]


# --- price ranges (rangecast): migration 025 --------------------------------------------------------------------------
from ai_core.fusion.news_snapshot import VERSION as NEWS_VERSION
from ai_core.fusion.stocksense import push_ranges
from ai_core.models.rangecast.rangecast import VERSION as RANGE_VERSION


def rng(**kw):
    r = dict(symbol="FPT", base_date="2026-11-12", h=5, close=122.5, lo_pct=-0.038, hi_pct=0.036, sigma=0.03, risk_level="high",
             model_version=RANGE_VERSION, created_at="2026-11-12T08:30:00Z")
    r.update(kw)
    return r


def scored(sq, processed_at, model="baseline-tfidf-lr-v1"):
    """One article result: the sign that the news pipeline was working at processed_at."""
    sq.execute("INSERT OR IGNORE INTO document VALUES (?,?,?,?,?)", (f"d-{processed_at}", "cafef", f"https://x/{processed_at}", "news", processed_at))
    sq.execute("""INSERT OR IGNORE INTO document_version (document_version_id, document_id, content_hash, title, original_text,
                  normalized_text, published_at, version_first_seen_at, raw_object_key, is_representative)
                  VALUES (?,?,?,?,?,?,?,?,?,?)""",
               (f"v-{processed_at}", f"d-{processed_at}", f"h-{processed_at}", "t", "o", "n", processed_at, processed_at, "k", 1))
    sq.execute("""INSERT INTO article_company_result (result_id, document_version_id, target_entity_id, symbol, relation,
                  sentence_ids, passage_text, p_pos, p_neu, p_neg, uncertain, nlp_model_version, processed_at)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
               (f"r-{processed_at}-{model}", f"v-{processed_at}", "VCB", "VCB", "direct", "[]", "x", 0.1, 0.8, 0.1, 0, model, processed_at))


def snap(**kw):
    r = dict(symbol="FPT", base_date="2026-11-12", has_news=0, sentiment_mean_24h=None, risk_flags="[]",
             version=NEWS_VERSION, created_at="2026-11-12T08:30:00Z")
    r.update(kw)
    return r


def sq_ranges(ranges, snapshots=(), processed=("2026-11-12T06:00:00Z",)):
    c = storage.connect(":memory:")
    for r in snapshots:
        c.execute(f"INSERT INTO news_snapshot ({','.join(r)}) VALUES ({','.join('?' * len(r))})", list(r.values()))
    for at in processed:
        scored(c, at)
    for r in ranges:
        c.execute(f"INSERT INTO range_forecast ({','.join(r)}) VALUES ({','.join('?' * len(r))})", list(r.values()))
    return c


def test_push_ranges_writes_batch_ranges_and_level_counts(pg):
    sq = sq_ranges([rng(h=2, risk_level="normal"), rng(h=5), rng(symbol="VNM", h=5, risk_level="low")],
                   [snap(has_news=1, sentiment_mean_24h=-0.31, risk_flags='["sanction"]')])
    assert push_ranges(sq, pg) == 3
    assert one(pg, "SELECT data_date::text, model_version, state FROM market_batches") == ("2026-11-12", RANGE_VERSION, "experimental")
    got = one(pg, "SELECT low_pct::float, high_pct::float, coverage::float, risk_level, has_news, sentiment_24h, risk_flags "
                  "FROM forecast_ranges WHERE symbol = 'FPT' AND horizon = 't5'")
    assert got[:5] == (-0.038, 0.036, 0.8, "high", True) and got[5] == pytest.approx(-0.31) and got[6] == ["sanction"]
    assert one(pg, "SELECT vol_low, vol_normal, vol_high, labels_up, labels_hold, labels_down FROM market_summary") == (1, 0, 1, 0, 0, 0)
    assert one(pg, "SELECT count(*) FROM forecasts") == (0,)


NEWS = "SELECT news_status, has_news, sentiment_24h, risk_flags FROM forecast_ranges"


def test_push_ranges_marks_news_ok_when_the_snapshot_found_none(pg):
    assert push_ranges(sq_ranges([rng()], [snap(has_news=0)]), pg) == 1
    assert one(pg, NEWS) == ("ok", False, None, [])


def test_push_ranges_marks_news_ok_and_keeps_the_snapshot(pg):
    assert push_ranges(sq_ranges([rng()], [snap(has_news=1, sentiment_mean_24h=0.5)]), pg) == 1
    assert one(pg, NEWS) == ("ok", True, 0.5, [])


def test_push_ranges_marks_a_symbol_outside_the_snapshot_set_unsupported(pg):
    assert push_ranges(sq_ranges([rng(symbol="KDH")]), pg) == 1
    assert one(pg, NEWS) == ("unsupported", False, None, [])


def test_push_ranges_marks_a_missing_snapshot_of_a_supported_symbol_unavailable(pg):
    assert push_ranges(sq_ranges([rng()]), pg) == 1
    assert one(pg, NEWS) == ("unavailable", False, None, [])


@pytest.mark.parametrize("processed,status", [
    ((), "unavailable"), (("2026-11-11T07:59:59Z",), "unavailable"), (("2026-11-11T08:00:00Z",), "ok"),
    (("2026-11-12T08:00:00Z",), "ok"), (("2026-11-12T08:00:01Z",), "unavailable")],
    ids=["never", "just_over_24h_before_cutoff", "24h_before_cutoff", "at_cutoff", "only_after_cutoff"])
def test_push_ranges_does_not_trust_a_snapshot_when_the_news_pipeline_was_idle(pg, processed, status):
    sq = sq_ranges([rng()], [snap(has_news=1, sentiment_mean_24h=0.5, risk_flags='["sanction"]')], processed)
    assert push_ranges(sq, pg) == 1
    assert one(pg, NEWS) == ((status, True, 0.5, ["sanction"]) if status == "ok" else (status, False, None, []))


def test_results_of_another_nlp_model_do_not_prove_the_pipeline_worked(pg):
    sq = sq_ranges([rng()], [snap(has_news=0)], processed=())
    scored(sq, "2026-11-12T06:00:00Z", model="phobert-phobert-v1")
    push_ranges(sq, pg)
    assert one(pg, NEWS)[0] == "unavailable"


def test_push_ranges_is_idempotent_and_keeps_stored_numbers(pg):
    sq = sq_ranges([rng(h=2), rng(h=5)])
    push_ranges(sq, pg)
    before = all_rows(pg, "SELECT * FROM forecast_ranges ORDER BY horizon")
    sq.execute("UPDATE range_forecast SET lo_pct = -0.09, risk_level = 'low'")
    assert push_ranges(sq, pg) == 0
    assert all_rows(pg, "SELECT * FROM forecast_ranges ORDER BY horizon") == before
    assert one(pg, "SELECT count(*) FROM market_batches") == (1,)


def test_push_ranges_skips_symbols_not_enabled_and_makes_no_empty_batch(pg):
    assert push_ranges(sq_ranges([rng(symbol="BID"), rng(symbol="ZZZ")]), pg) == 0
    assert one(pg, "SELECT count(*) FROM market_batches") == (0,)


def test_push_ranges_since_and_other_versions(pg):
    sq = sq_ranges([rng(base_date="2026-11-01"), rng(base_date="2026-11-12"), rng(symbol="VNM", model_version="rangecast-v0")])
    assert push_ranges(sq, pg, since="2026-11-10") == 1
    assert all_rows(pg, "SELECT data_date::text FROM market_batches") == [("2026-11-12",)]


# --- price levels (R16): StockSenseVN column forecast_ranges.level_pcts ----------------------------------------------
BAND_Z = (-1.3, 1.2)
LEVELS = {2: {"z": [-1.0, -0.2, 0.9], "band": list(BAND_Z)}, 5: {"z": [-0.9, -0.3, 0.8], "band": list(BAND_Z)}}
PCTS = "SELECT horizon, level_pcts FROM forecast_ranges ORDER BY horizon"


def matched(h=5, sigma=0.03, **kw):
    """A range row exactly as predict_rows writes it for a bundle with BAND_Z."""
    lo, hi = band(np.array([sigma]), BAND_Z, h)
    return rng(h=h, sigma=sigma, lo_pct=float(np.expm1(lo[0])), hi_pct=float(np.expm1(hi[0])), **kw)


def test_push_ranges_stores_the_levels_of_the_row(pg, capsys):
    assert push_ranges(sq_ranges([matched(h=2), matched(h=5)]), pg, levels=LEVELS) == 2
    got = dict(all_rows(pg, PCTS))
    for h in (2, 5):
        assert got[f"t{h}"] == pytest.approx(np.expm1(0.03 * np.array(LEVELS[h]["z"])), abs=1e-6)
    assert "WARNING" not in capsys.readouterr().out


def test_push_ranges_gives_no_levels_to_a_row_of_another_calibration(pg, capsys):
    assert push_ranges(sq_ranges([rng()]), pg, levels=LEVELS) == 1      # its band is not BAND_Z * sigma
    assert all_rows(pg, PCTS) == [("t5", None)]
    assert "WARNING" in capsys.readouterr().out


def test_push_ranges_gives_no_levels_to_a_symbol_r16_did_not_check(pg, capsys):
    """A guest row can reproduce its band exactly; R16 scored the 31 symbols of UNIVERSE31 only."""
    assert push_ranges(sq_ranges([matched(symbol="KDH"), matched()]), pg, levels=LEVELS) == 2
    got = dict(pg.execute("SELECT symbol, level_pcts IS NOT NULL FROM forecast_ranges").fetchall())
    assert got == {"KDH": False, "FPT": True}
    assert "WARNING" in capsys.readouterr().out


def test_push_ranges_warns_when_the_clamp_changes_a_level(pg, capsys):
    sq = sq_ranges([matched(sigma=0.5)])                                # band cut at the exchange limit on both sides
    assert push_ranges(sq, pg, levels=LEVELS) == 1
    want = [np.expm1(5 * np.log(0.93)), np.expm1(-0.15), np.expm1(5 * np.log(1.07))]
    assert all_rows(pg, PCTS)[0][1] == pytest.approx(want, abs=1e-6)
    assert "WARNING" in capsys.readouterr().out
    push_ranges(sq, pg, levels=LEVELS)                                  # already stored: no repeated warning
    assert "WARNING" not in capsys.readouterr().out


def test_push_ranges_without_levels_leaves_them_null(pg):
    assert push_ranges(sq_ranges([rng()]), pg) == 1
    assert all_rows(pg, PCTS) == [("t5", None)]


def test_push_ranges_still_pushes_before_the_web_migration(pg):
    pg.execute("ALTER TABLE forecast_ranges DROP COLUMN level_pcts")
    assert push_ranges(sq_ranges([matched()]), pg, levels=LEVELS) == 1


@pytest.mark.parametrize("kind", ["jsonb", "real", "text[]"])
def test_push_ranges_still_pushes_when_the_column_is_not_a_number_array(pg, kind):
    """A web column of another type must not fail the INSERT: that would stop every forecast, not only the levels."""
    pg.execute("ALTER TABLE forecast_ranges DROP COLUMN level_pcts")
    pg.execute(f"ALTER TABLE forecast_ranges ADD COLUMN level_pcts {kind}")
    assert push_ranges(sq_ranges([matched()]), pg, levels=LEVELS) == 1
    assert all_rows(pg, PCTS) == [("t5", None)]


def test_push_ranges_writes_the_state_it_is_given_and_defaults_to_experimental(pg):
    assert push_ranges(sq_ranges([rng()]), pg, state="production") == 1
    assert one(pg, "SELECT state FROM market_batches") == ("production",)
    pg.execute("DELETE FROM market_batches")
    assert push_ranges(sq_ranges([rng()]), pg) == 1
    assert one(pg, "SELECT state FROM market_batches") == ("experimental",)


def test_push_ranges_refuses_a_state_the_web_does_not_know(pg):
    with pytest.raises(ValueError):
        push_ranges(sq_ranges([rng()]), pg, state="prod")
    assert one(pg, "SELECT count(*) FROM market_batches") == (0,)


def test_a_failing_guard_never_stops_the_push_and_falls_back_to_experimental(monkeypatch, capsys):
    from ai_core.fusion import range_guard, stocksense

    def broken(*a, **k):
        raise FileNotFoundError("prices")
    monkeypatch.setattr(range_guard, "guard", broken)
    assert stocksense.batch_state(object()) == "experimental"
    assert "guard failed" in capsys.readouterr().out
    monkeypatch.setattr(range_guard, "guard", lambda pg, version: "production")
    assert stocksense.batch_state(object()) == "production"


def test_a_mistyped_requested_state_does_not_stop_the_push(monkeypatch, capsys):
    from ai_core.fusion import stocksense
    monkeypatch.setenv("RANGECAST_STATE", "prod")
    assert stocksense.batch_state(object()) == "experimental"
    assert "guard failed" in capsys.readouterr().out


def test_main_passes_both_the_guard_state_and_the_live_levels_to_the_push(monkeypatch):
    """range_guard and the price levels were added on separate branches: main() must hand both to push_ranges."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ai_core.fusion import stocksense

    pg = SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: ("2026-11-12",)))
    seen = {}
    monkeypatch.setenv("STOCKSENSE_DATABASE_URL", "postgresql://x@127.0.0.1/x")
    monkeypatch.setattr(stocksense, "connect", lambda url: nullcontext(pg))
    monkeypatch.setattr(stocksense.storage, "connect", lambda: None)
    monkeypatch.setattr(stocksense, "batch_state", lambda p: "production")
    monkeypatch.setattr(stocksense, "load_levels", lambda: {"loaded": True})
    monkeypatch.setattr(stocksense, "push_ranges", lambda sq, p, **kw: seen.update(kw) or 0)
    stocksense.main()
    assert seen["state"] == "production" and seen["levels"] == {"loaded": True}


# --- sigma percentile: StockSenseVN column forecast_ranges.sigma_pct (migration 035) -------------------------------------
def test_push_ranges_fills_sigma_pct(pg):
    assert push_ranges(sq_ranges([rng(sigma_pct=12.5), rng(h=2)]), pg) == 2
    assert all_rows(pg, "SELECT horizon, sigma_pct FROM forecast_ranges ORDER BY horizon") == [("t2", None), ("t5", 12.5)]


def test_push_ranges_skips_sigma_pct_when_the_web_column_is_missing(pg):
    pg.execute("ALTER TABLE forecast_ranges DROP COLUMN sigma_pct")
    assert push_ranges(sq_ranges([rng(sigma_pct=12.5)]), pg) == 1


def test_push_ranges_carries_levels_and_sigma_pct_together(pg):
    assert push_ranges(sq_ranges([matched(sigma_pct=90.0)]), pg, levels=LEVELS) == 1
    (pcts, pct), = all_rows(pg, "SELECT level_pcts, sigma_pct FROM forecast_ranges")
    assert pcts is not None and pct == 90.0

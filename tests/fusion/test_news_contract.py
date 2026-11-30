"""Contract of the news data shipped with a forecast: article results -> fusion.news_snapshot -> news_snapshot ->
push_ranges -> forecast_ranges (docs/runtime.md).
The reader half is apps/api/src/market/ai-core-contract.test.js in StockSenseVN and uses the same values."""
import pandas as pd
import pytest

from ai_core.fusion import config as C
from ai_core.fusion import live, news_snapshot
from ai_core.fusion.stocksense import push_ranges
from ai_core.news import storage

from .test_stocksense import all_rows, pg, rng  # noqa: F401  (pg is a fixture)

DAY = "2026-11-12"                       # forecast cutoff: 15:00 Vietnam = 08:00 UTC
NOW = pd.Timestamp(f"{DAY} 16:00", tz="Asia/Ho_Chi_Minh")
# symbol -> (news_status, has_news, sentiment_24h, risk_flags)
EXPECTED = {
    "FPT": ("ok", True, 0.1, ["prosecution", "sanction"]),
    "VNM": ("ok", False, None, []),
    "VIC": ("ok", True, 0.6, []),            # price seam: the decision is DATA_INVALID, the news is still shipped
    "KDH": ("unsupported", False, None, []),
}


def article(c, key, processed_at, symbol="FPT", pos=0.1, neg=0.1, text="x", relation="direct", uncertain=0,
            model=live.NLP_MODEL, representative=1):
    c.execute("INSERT INTO document VALUES (?,?,?,?,?)", (f"d-{key}", "cafef", f"https://x/{key}", "news", processed_at))
    c.execute("INSERT INTO document_version (document_version_id, document_id, content_hash, title, original_text, normalized_text, "
              "published_at, version_first_seen_at, raw_object_key, is_representative) VALUES (?,?,?,?,?,?,?,?,?,?)",
              (f"v-{key}", f"d-{key}", f"h-{key}", "t", "o", "n", processed_at, processed_at, "k", representative))
    c.execute("INSERT INTO article_company_result (result_id, document_version_id, target_entity_id, symbol, relation, sentence_ids, "
              "passage_text, p_pos, p_neu, p_neg, uncertain, nlp_model_version, processed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (f"r-{key}", f"v-{key}", symbol, symbol, relation, "[]", text, pos, 1 - pos - neg, neg, uncertain, model, processed_at))


def history():
    """40 weekday sessions up to DAY for the snapshot symbols; VIC has a 33% gap five sessions back."""
    days, out = pd.bdate_range(end=DAY, periods=40), []
    for s in C.UNIVERSE:
        close = pd.Series([100.0, 100.4] * 20)
        if s == "VIC":
            close.iloc[-6:] *= 0.67
        out.append(pd.DataFrame({"date": days, "symbol": s, "close": close.to_numpy()}))
    return pd.concat(out, ignore_index=True)


@pytest.fixture
def sq():
    c = storage.connect(":memory:")
    article(c, "positive", f"{DAY}T06:00:00Z", pos=0.7, neg=0.1, text="Doanh nghiệp bị xử phạt 100 triệu đồng")
    article(c, "negative", f"{DAY}T02:00:00Z", pos=0.1, neg=0.5)
    article(c, "48h-old", "2026-11-10T08:00:00Z", pos=0.0, neg=1.0, text="Cựu lãnh đạo bị khởi tố")   # flags yes, 24h mean no
    article(c, "uncertain", f"{DAY}T07:00:00Z", pos=0.0, neg=1.0, uncertain=1)
    # none of these may reach the snapshot; each would add a flag if it did
    article(c, "after-cutoff", f"{DAY}T08:00:01Z", text="Tài sản bị kê biên")
    article(c, "too-old", "2026-11-09T07:59:59Z", text="Công ty chậm thanh toán trái phiếu")
    article(c, "market", f"{DAY}T06:00:00Z", relation="market", text="Tài khoản bị phong tỏa")
    article(c, "duplicate", f"{DAY}T06:00:00Z", representative=0, text="Tài sản bị phát mại")
    article(c, "other-model", f"{DAY}T06:00:00Z", model="phobert-phobert-v1", text="Ngân hàng siết nợ")
    article(c, "seam", f"{DAY}T06:00:00Z", symbol="VIC", pos=0.7, neg=0.1)
    live.main(now=NOW, c=c, hist=history(), dirp={})       # still runs next to news_snapshot until PR 3
    news_snapshot.main(now=NOW, c=c, hist=history())
    for s in EXPECTED:
        r = rng(symbol=s, base_date=DAY)
        c.execute(f"INSERT INTO range_forecast ({','.join(r)}) VALUES ({','.join('?' * len(r))})", list(r.values()))
    return c


def test_live_writes_the_news_snapshot(sq):
    import json
    for symbol, (status, has_news, sentiment, flags) in EXPECTED.items():
        got = sq.execute("SELECT * FROM fusion_decision WHERE symbol = ? AND base_date = ? AND h = 5 AND version = ?",
                         (symbol, DAY, live.VERSION)).fetchone()
        if status == "unsupported":
            assert got is None
            continue
        assert (bool(got["has_news"]), json.loads(got["risk_flags"])) == (has_news, flags), symbol
        assert got["sentiment_mean_24h"] == (None if sentiment is None else pytest.approx(sentiment)), symbol
    assert sq.execute("SELECT DISTINCT decision FROM fusion_decision WHERE symbol = 'VIC'").fetchall()[0][0] == "DATA_INVALID"


def stored(pg):
    return {s: (status, has, None if sent is None else round(sent, 6), flags) for s, status, has, sent, flags in
            all_rows(pg, "SELECT symbol, news_status, has_news, sentiment_24h, risk_flags FROM forecast_ranges")}


def test_push_ranges_ships_the_news_snapshot(sq, pg):
    pg.execute("INSERT INTO symbols VALUES ('VIC', true)")
    assert push_ranges(sq, pg) == len(EXPECTED)
    assert stored(pg) == EXPECTED


@pytest.mark.parametrize("change", [{"version": "other"}, {"base_date": "2026-11-11"}], ids=["version", "session"])
def test_push_ranges_takes_only_the_snapshot_of_the_same_version_and_session(sq, pg, change):
    sq.execute("DELETE FROM news_snapshot")
    r = {"symbol": "FPT", "base_date": DAY, "has_news": 1, "sentiment_mean_24h": 0.9, "risk_flags": "[]",
         "version": news_snapshot.VERSION, "created_at": "t", **change}
    sq.execute(f"INSERT INTO news_snapshot ({','.join(r)}) VALUES ({','.join('?' * len(r))})", list(r.values()))
    push_ranges(sq, pg)
    assert stored(pg)["FPT"] == ("unavailable", False, None, [])


def test_the_first_pushed_news_is_kept(sq, pg):
    pg.execute("INSERT INTO symbols VALUES ('VIC', true)")
    push_ranges(sq, pg)
    sq.execute("UPDATE news_snapshot SET has_news = 1, sentiment_mean_24h = -0.9, risk_flags = '[\"seizure\"]'")
    assert push_ranges(sq, pg) == 0
    assert stored(pg) == EXPECTED

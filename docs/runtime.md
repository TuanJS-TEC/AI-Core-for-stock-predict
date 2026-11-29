# Đường chạy thật của AI_Core

StockSenseVN (`../StockSenseVN`) là hệ thống duy nhất AI_Core phục vụ. Web không gọi code Python và không đọc file
model: nó chỉ đọc PostgreSQL mà AI_Core ghi vào. Cập nhật 2026-11-29.

```
cron                      model                          SQLite data/news/nlp.db      PostgreSQL                  StockSenseVN
────────────────────────  ─────────────────────────────  ───────────────────────────  ──────────────────────────  ─────────────
sync_prices 15:20      ─> (data/prices/*.parquet)
live_update  */2 phút
  collect + process    ─> PhoBERT phobert-v1          ─> article_company_result    ─> nlp_news (+ NOTIFY)      ─> tab Tin tức
                          TF-IDF baseline.joblib      ─> article_company_result
  15:00–16:00, T2–T6
    rangecast predict  ─> rangecast.joblib (v2)       ─> range_forecast       ┐
    fusion.live        ─> snapshot tin (TF-IDF, regex) ─> fusion_decision     ┴──> forecast_ranges,          ─> dự báo T+2/T+5
    fusion.stocksense                                                             market_batches,
                                                                                  market_summary
```

`jobs/live_update.sh` chỉ chạy trong thư mục chính của repo, qua cài đặt editable: **sửa code ở đó là sửa live** ở lần
cron kế tiếp. Làm việc trên worktree riêng.

## Ba đầu ra phải giữ

| Đầu ra | Nguồn | Đích | Reader bên web (`apps/api/src/market/repository.js`) |
|---|---|---|---|
| Khoảng giá 80% và mức biến động T+2/T+5 | `ai_core.models.rangecast.rangecast predict`, bundle `data/rangecast/rangecast.joblib` | `forecast_ranges`: `low_pct`, `high_pct`, `coverage`, `risk_level` | `forecastOf`: `range`, `riskLevel` |
| Nhãn từng bài tin | `news.cli process` với `data/news/models/phobert-v1`, đẩy bởi `ai_core.fusion.stocksense_news` | `nlp_news`: `p_pos`, `p_neu`, `p_neg`, `uncertain`, `risk_flags`, `passage` | `nlpNews`, `nlpNewsTimes` |
| Tin đi kèm dự báo | `news.cli process` với `data/news/models/baseline.joblib`, rồi `ai_core.fusion.live`, rồi `push_ranges` | `forecast_ranges`: `news_status`, `has_news`, `sentiment_24h`, `risk_flags` | `forecastOf`: `news` |

`stocksense_news` còn đặt `symbols.news_tracked` theo `config/companies.csv`. API được ghim phiên bản bằng
`FORECAST_MODEL_VERSION=rangecast-v2`, đặt trên lệnh khởi động. `STOCKSENSE_DATABASE_URL` nằm trong `.env`; không đặt thì
bước đẩy bị bỏ qua.

Web dùng **hai model cảm xúc**: tab Tin tức dùng PhoBERT, còn `sentiment_24h` đi kèm dự báo dùng TF-IDF. Hai chỗ có thể
cho kết quả trái nhau. Cờ rủi ro là quy tắc regex (`ai_core/news/risk.py`), không phụ thuộc model cảm xúc.

## Hợp đồng của tin đi kèm dự báo

Mốc cắt là 15:00 giờ Việt Nam (08:00 UTC) của phiên `base_date`. Bài chỉ được tính khi NLP **chấm xong** trước mốc này.

- `has_news`: có bài đại diện, không phải bài loại `market`, trong 72 giờ trước mốc cắt, do TF-IDF chấm.
- `sentiment_24h`: trung bình `p_pos - p_neg` của các bài đó trong 24 giờ, bỏ bài `uncertain`. Không có thì `NULL`,
  không phải 0.
- `risk_flags`: hợp các cờ regex của mọi bài trong cửa sổ 72 giờ, xếp theo tên.
- Snapshot phải đúng cùng mã, phiên, kỳ hạn và version `decision-v1-trend`.
- Phiên có `decision = DATA_INVALID` (lỗi dữ liệu giá) **vẫn** đẩy tin.
- Dòng đã đẩy không bao giờ sửa: tin của lần đẩy đầu tiên được giữ.

| `news_status` | Nghĩa | Ba trường kia |
|---|---|---|
| `ok` | Có snapshot và TF-IDF đã chấm ít nhất một bài (của bất kỳ mã nào) trong 24 giờ trước mốc cắt | Theo snapshot |
| `unsupported` | Không có snapshot và mã ngoài `fusion.config.UNIVERSE` (20 mã) | `false`, `NULL`, `[]` |
| `unavailable` | Mã trong `UNIVERSE` nhưng thiếu snapshot, hoặc có snapshot nhưng 24 giờ đó không bài nào được chấm | `false`, `NULL`, `[]` |

Dòng lưu trước migration 027 có `news_status` là `NULL`; reader đọc thành `ok`.

Test khóa hợp đồng:

- Bên ghi: `tests/fusion/test_news_contract.py` (từ bài tin trong SQLite đến `forecast_ranges`) và
  `tests/fusion/test_stocksense.py`.
- Bên đọc: `apps/api/src/market/ai-core-contract.test.js` trong StockSenseVN (chạy migration thật và SQL thật).
- Cả hai cần `STOCKSENSE_TEST_DATABASE_URL`, trỏ tới database được phép tạo schema. Không đặt thì các ca này bị skip,
  nghĩa là hợp đồng **chưa được kiểm**.
- Hai test dùng chung một bộ giá trị kỳ vọng nhưng chép ở hai repo; đổi một bên thì đổi cả bên kia.

## Quyết định 2026-11-29: ngừng vận hành phần không phục vụ web

Chủ dự án chốt: ngừng `volcast`, model hướng giá (`fusion/direction.py`) và bảng quyết định Streamlit,
**sau khi** tách snapshot tin khỏi `fusion_decision`. Chưa bước nào được tắt: `push_ranges` vẫn đọc snapshot tin từ
`fusion_decision`, nên `fusion.live` còn phải chạy.

1. **PR 1** (tài liệu này và test hợp đồng): không đổi cron, schema, bundle, phiên bản web đọc.
2. **PR 2:** tách phần tạo snapshot (TF-IDF + regex) khỏi phần quyết định trong `fusion.live`; đường cũ vẫn chạy. Chạy
   đường mới trên DB thử với cùng đầu vào, so các dòng `forecast_ranges` và JSON API, đủ ba `news_status`. Chỉ chuyển
   `push_ranges` sang nguồn mới khi khớp.
3. **PR 3:** bỏ `volcast` và model hướng giá khỏi `jobs/live_update.sh`, đánh dấu Streamlit ngừng dùng. Chưa xóa source
   hay dữ liệu lịch sử.

Giữ nguyên trong đợt này:

- TF-IDF, chừng nào web còn dùng nó cho `sentiment_24h`. Muốn thay bằng PhoBERT thì đánh giá riêng: chạy song song trên
  cùng cửa sổ tin, xem các ca đổi dấu hoặc không đủ tin, rồi mới quyết định.
- Cron shadow Rangecast/R13 (16:20, chạy từ worktree `../AI_Core-r13`) cho đến khi đóng theo quy tắc đã duyệt.
- `ai_core/models/mmf`: `rangecast` còn import `mmf.config` và `mmf.evaluate`, và lượt chấm holdout chưa chạy.
- Python; chưa xét chuyển sang C++.

## Việc phải xử lý ở PR 2 và PR 3

Kết quả rà ngày 2026-11-29.

- `ai_core/fusion/stocksense.py` import `NLP_MODEL`, `VERSION` từ `fusion.live` và `CLOSE_UTC` từ
  `volcast.trial_forecast`. `fusion.live` import `volcast` và `direction` ở đầu file. Đường mới không được import các
  module sắp ngừng.
- Nơi đọc `fusion_decision` hoặc `vol_forecast` trong repo này: `fusion/live.py`, `fusion/stocksense.py` (`push_ranges`,
  và `push` không còn được gọi), `fusion/board.py`, `fusion/app.py`, `fusion/shadow.py`. Không thấy code nào trong
  StockSenseVN đọc hai bảng này.
- Bước `news.cli quotes` ghi `market_quote`; nơi đọc là `volcast.live_bars` và `fusion/app.py`. Khi bỏ `volcast`,
  xét bỏ luôn bước này.
- Source `volcast` vẫn cần cho code khác: `mmf/fundamentals.py` và `mmf/text.py` import từ nó. PR 3 chỉ bỏ bước cron.
- Bảng Streamlit và báo cáo shadow của nó (`fusion/shadow.py`, cần 40 phiên) sẽ ngừng có dữ liệu mới sau PR 3.

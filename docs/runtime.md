# Đường chạy thật của AI_Core

StockSenseVN (`../StockSenseVN`) là hệ thống duy nhất AI_Core phục vụ. Web không gọi code Python và không đọc file
model: dữ liệu từ AI_Core chỉ đi qua PostgreSQL. Bảng giá và nến trong phiên do StockSenseVN tự lấy từ SSI iBoard
và DNSE, không phụ thuộc AI_Core. Cập nhật 2026-11-30.

```
cron                      model                          SQLite data/news/nlp.db      PostgreSQL                  StockSenseVN
────────────────────────  ─────────────────────────────  ───────────────────────────  ──────────────────────────  ─────────────
sync_prices 15:20      ─> (data/prices/*.parquet)
live_update  */2 phút
  collect + process    ─> PhoBERT phobert-v1          ─> article_company_result    ─> nlp_news (+ NOTIFY)      ─> tab Tin tức
                          TF-IDF baseline.joblib      ─> article_company_result
  15:00–16:00, T2–T6
    rangecast predict  ─> rangecast.joblib (v2)       ─> range_forecast       ┐
    fusion.news_snapshot ─> tin đi kèm (TF-IDF, regex) ─> news_snapshot       ┴──> forecast_ranges,          ─> dự báo T+2/T+5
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
| Tin đi kèm dự báo | `news.cli process` với `data/news/models/baseline.joblib`, rồi `ai_core.fusion.news_snapshot`, rồi `push_ranges` | `forecast_ranges`: `news_status`, `has_news`, `sentiment_24h`, `risk_flags` | `forecastOf`: `news` |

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
- Snapshot phải đúng cùng mã, phiên và version `news-snapshot-v1`; T+2 và T+5 dùng chung một dòng.
- Snapshot không phụ thuộc dữ liệu giá có lỗi hay không: mã có vết gãy giá **vẫn** đẩy tin.
- Chỉ ghi sau khi đã qua mốc cắt. Dòng trong `news_snapshot` và dòng đã đẩy không bao giờ sửa: tin của lần tính đầu tiên được giữ.

| `news_status` | Nghĩa | Ba trường kia |
|---|---|---|
| `ok` | Có snapshot và TF-IDF đã chấm ít nhất một bài (của bất kỳ mã nào) trong 24 giờ trước mốc cắt | Theo snapshot |
| `unsupported` | Không có snapshot và mã ngoài `fusion.config.UNIVERSE` (20 mã) | `false`, `NULL`, `[]` |
| `unavailable` | Mã trong `UNIVERSE` nhưng thiếu snapshot, hoặc có snapshot nhưng 24 giờ đó không bài nào được chấm | `false`, `NULL`, `[]` |

Dòng lưu trước migration 027 có `news_status` là `NULL`; reader đọc thành `ok`.

Test khóa hợp đồng:

- Bên ghi: `tests/fusion/test_news_contract.py` (từ bài tin trong SQLite đến `forecast_ranges`),
  `tests/fusion/test_news_snapshot.py` (giá trị bằng đường cũ; đường đẩy không nạp module sắp ngừng) và
  `tests/fusion/test_stocksense.py`.
- Bên đọc: `apps/api/src/market/ai-core-contract.test.js` trong StockSenseVN (chạy migration thật và SQL thật).
- Cả hai cần `STOCKSENSE_TEST_DATABASE_URL`, trỏ tới database được phép tạo schema. Không đặt thì các ca này bị skip,
  nghĩa là hợp đồng **chưa được kiểm**.
- Hai test dùng chung một bộ giá trị kỳ vọng nhưng chép ở hai repo; đổi một bên thì đổi cả bên kia.

## Quyết định 2026-11-29: ngừng vận hành phần không phục vụ web

Chủ dự án chốt: ngừng `volcast`, model hướng giá (`fusion/direction.py`) và bảng quyết định Streamlit,
**sau khi** tách snapshot tin khỏi `fusion_decision`. PR 2 đã tách, PR 3 đã gỡ khỏi cron (xem "Kết quả PR 3").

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

## Kết quả PR 2 (2026-11-30)

`ai_core/fusion/news_snapshot.py` ghi bảng `news_snapshot`; `fusion.live` dùng chung hàm `snapshot` của nó.
`stocksense` và `stocksense_news` không còn nạp `fusion.live`, `volcast` hay `direction` (`CLOSE_UTC` chuyển sang
`ai_core/trading.py`). Khác đường cũ: không ghi trước mốc cắt, và dòng đã ghi không bị thay.

So trên bản sao `nlp.db` thật, 9 phiên 2026-11-12..27, `rangecast-v1` và `v2`, đường cũ (code PR 1) với đường mới, đẩy vào
PostgreSQL tạm: 180 snapshot, 332 dòng `forecast_ranges` và 10 dòng `market_summary` giống hệt (`ok` 310,
`unsupported` 22). Xóa 41 bài đã chấm trong một ngày ở cả hai bản sao: vẫn giống hệt (`ok` 240, `unavailable` 70,
`unsupported` 22). Snapshot tính lại khớp cả 180 dòng hệ thống thật đã lưu trong `fusion_decision`. Không gọi riêng API
của StockSenseVN: reader chỉ đọc các bảng đã so (không so `id` và mốc thời gian ghi).

**Đưa vào chạy thật:** merge ngoài khung 15:00–16:00 ngày thường. Phiên cũ không được back-fill vào `news_snapshot`; dòng
web đã có không đổi, nhưng một dải của phiên cũ chưa từng đẩy được sẽ mang `news_status = unavailable`. Quay lại: revert
commit của PR này (bảng `news_snapshot` để lại cũng không ảnh hưởng).

## Kết quả PR 3 (2026-11-30)

`jobs/live_update.sh` không còn chạy `volcast predict`, `fusion.live` và `news.cli quotes`. Trong khung 15:00–16:00
ngày thường còn ba bước: `rangecast predict`, `fusion.news_snapshot`, `fusion.stocksense`. Đánh dấu ngừng dùng:
Streamlit (`fusion/app.py`, đã xóa hẳn cùng `fusion/board.py` ngày 2026-12-19), `fusion/live.py`, `fusion/shadow.py`. Không xóa source, bảng
SQLite hay model bundle.

- `market_quote` ngừng tích lũy. Nơi đọc duy nhất trong repo là `volcast.live_bars`. Đây là giá SSI chụp
  tại thời điểm chạy: khoảng thời gian không thu sẽ **không lấy bù được**.
- `vol_forecast` và `fusion_decision` dừng ở phiên cuối trước khi merge. Báo cáo shadow của bảng quyết định (cần 40
  phiên) không có thêm dữ liệu.
- Cron shadow Rangecast/R13 chỉ đọc `range_forecast` của DB live, nên không bị ảnh hưởng.
- Source `volcast` vẫn cần cho `mmf/fundamentals.py`, `mmf/text.py` và các module đã ngừng dùng.

**Quay lại:** revert commit PR 3, hoặc chạy tay `python -m ai_core.news.cli quotes`, `ai_core.models.volcast.volcast
predict` và `ai_core.fusion.live` (phiên không thu `market_quote` thì `volcast` thiếu bar live của phiên đó).

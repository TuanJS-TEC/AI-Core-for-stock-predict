# rangecast-v2: chuẩn bị phát hành (2026-11-25)

**Chưa nên chuyển live.** v1 vẫn chạy và web vẫn đọc v1. Mọi thử nghiệm dưới đây chạy trên bản sao; database thật chỉ được đọc.

| Bước | Trạng thái | Còn thiếu |
|---|---|---|
| 1. Nghiệm thu Task 9 | Xong | — |
| 2. Shadow v1/v2 | Đã dựng và thử lỗi; 1 phiên đã ghi; cron 16:20 đã cài | Đủ 10–15 phiên |
| 3. Phạm vi trên web | Đã thử trên bản sao tới API và trang chi tiết mã | Quyết định của nhóm web |
| 4. Diễn tập rollback | Xong; **cách trong plan không quay lại được trong ngày** | Duyệt cách đổi thời điểm chuyển |

## 1. Nghiệm thu Task 9

- Hồ sơ: `data/rangecast/r13/candidate/acceptance.json` (sha256 của 18 file gồm `result.json`, bảng cặp, rows, bundle; hash code; phiên bản Python 3.14.4, numpy 2.3.5, pandas 2.3.3, scikit-learn 1.9.1, scipy 1.18.1, joblib 1.6.0, pyarrow 26.0.0; `venv_freeze.txt`, `candidate-code.patch`, log test). Phiên bản được ghi **sau** khi R13 chạy; không package nào trong `.venv` mới hơn manifest staging (lập trước lượt chạy). Các file này chưa commit.
- Dữ liệu: `build_panel_ragged` lấy `dataset_id` thẳng từ manifest, nên phép so ở Task 9 không kiểm nội dung. Đã kiểm lại: 31/31 parquet của staging trùng snapshot từng byte và theo hash nội dung; `dataset_id` tính lại từ nội dung = giá trị khóa; train lại từ snapshot cho 62 dòng trùng tuyệt đối (chênh 0,0).
- Test:

| Cách chạy | Kết quả |
|---|---|
| Worktree, không có `data/` | 321 passed, 22 skipped, **1 error** |
| Baseline `f3363d5`, không có `data/`, riêng `test_sessions` | 1 error y hệt (thiếu `data/prices/FPT_stock.parquet`) |
| Bản sao có dữ liệu + Postgres tạm, bộ chính | 344 passed, 0 skipped, 0 error |
| Bản sao có dữ liệu, bộ mmf | 280 passed, 1 skipped |

## 2. Shadow

- Công cụ: `data/rangecast/r13/shadow/shadow.sh` (đồng bộ bản giá riêng của shadow, rồi `shadow.py`). Từ chối chạy nếu bundle hoặc code khác hồ sơ nghiệm thu. Ghi `shadow/predict.db`, `log.jsonl` và đóng băng giá đầu vào của mỗi lượt. Mã thoát 1 khi: dữ liệu cũ, dưới ngưỡng, v1 có khóa mà v2 thiếu, dòng không còn là dự báo trước kết quả, hoặc sync lỗi.
- **Cron cài ngày 2026-11-25 theo yêu cầu chủ dự án:** 16:20, thứ Hai đến thứ Sáu; log ở `shadow/cron.log` và `shadow/run.log`; crontab cũ lưu ở `shadow/crontab.before`. Gỡ bằng `crontab -e`, xóa hai dòng shadow. Có thể chạy tay (muộn nhất trước 14:45 phiên kế tiếp). Cron không chạy bù khi máy tắt, và **không gửi cảnh báo**: phải đọc trường `problems` trong `log.jsonl`.
- Chạy thử đầy đủ lúc 11:48 bằng đúng lệnh cron, môi trường tối thiểu: sync đủ 31 mã (101 giây), thoát 0. Đã sửa `shadow.sh` để giữ mã thoát của `shadow.py` (trước đó bị `tee` nuốt). Lượt thử ghi thêm một dòng cho base 23/11 (0 dòng dự báo mới); khi đếm phiên thì đếm `base_date` khác nhau. Ngày nghỉ rơi vào thứ Hai đến thứ Sáu cũng sinh dòng lặp như vậy.
- Phiên 1: base 2026-11-23, lưu 11:20 ngày 25/11 (trước khi phiên kế tiếp đóng), 62 dòng, v2 có đủ 30 khóa v1 đã ghi thật.
- Cảnh báo đã được thử trên dữ liệu thiếu 4 mã: thoát 1, báo 27/31 và 30 khóa chỉ v1 có.

### Thử lỗi (bản sao giá; v2 chạy đúng lệnh predict, v1 gọi hàm của code + bundle đang chạy)

| Tình huống | v1 (30 là đủ) | v2 (62 là đủ) |
|---|---|---|
| Đủ dữ liệu | 30 | 62 |
| Thiếu phiên cuối 1 mã mới (SSB) | 30 | 60 (`har_window_incomplete`) |
| Thiếu 3 mã mới | 30 | 56 |
| **Thiếu 4 mã mới** | **30** | **0** (27/31 < 28) |
| Thiếu 1 mã cũ (FPT) | **0** (lỗi lệch dãy ngày) | 60 |
| Mất hẳn file 1 mã mới | 30 | **0** (`FileNotFoundError`) |
| Cả 31 mã cũ một phiên | 30 dòng cho phiên cũ, không cảnh báo | 62 dòng cho phiên cũ, có WARNING, mã thoát 0 |
| Bước nhảy giá cách cuối 5 hoặc 23 phiên (SSB) | 30 | 60 (`seam`) |
| Bước nhảy giá cách cuối 24 phiên | 30 | 62 |

- Rủi ro mới của v2: **lỗi dữ liệu ở 4 mã mới làm mất cả dự báo của 15 mã đang hiện trên web.** Chiều ngược lại v2 bền hơn: một mã cũ thiếu giá chỉ mất mã đó.
- Thiếu mã còn làm đổi dải của mã khác qua `*_mkt`; trong các tình huống trên, cận dải lệch tối đa 0,18 điểm phần trăm.
- Dữ liệu cũ toàn bộ không làm lệnh predict báo lỗi; shadow bắt bằng cách so `base_date` với phiên đóng kỳ vọng.
- Đây là kiểm vận hành, chưa nói gì về chất lượng. Muốn xác nhận chất lượng độc lập thì phải khóa bundle, đối chứng, chỉ số và cửa sổ trên các phiên tương lai **trước khi xem kết quả**; nên khóa trước khi nhãn đầu tiên của phiên 23/11 có (phiên 26/11).

## 3. Phạm vi trên web

Thử trên Postgres 18 tạm: cấu trúc thật + chỉ các bảng thị trường (không có dòng người dùng nào); chạy API thật của StockSenseVN, không nạp `.env`, tắt gọi SSI; build web ra ngoài repo. Repo web không đổi.

| Bước trên bản sao | Phiên bản web đọc | Mã có dự báo |
|---|---|---|
| Như hiện tại | v1 | 15 / 30 mã trên bảng |
| Sau SQL mở mã, chưa có giá 8 mã mới | v1 | 15 / 30 (8 mã mới không hiện vì chưa có giá) |
| Sau khi nạp giá thử cho 8 mã | v1 | 15 / 38 |
| Đẩy v2 (62 dòng) | v2 | **31 / 38**; dải từ API trùng `predict.db` ở 62/62 khóa |

- SQL đề xuất: `data/rangecast/r13/web/enable31_proposal.sql` (chưa áp vào database thật). Ảnh trang SSB: `web/screens/symbol_SSB.png`.
- Backend phát 31 mã. Người dùng thấy 31 mã **chỉ khi**: chạy SQL mở mã **và** 8 mã mới có giá trong `daily_prices`. Việc job SSI của web lấy được giá 8 mã này **chưa kiểm** (bản thử nạp giá giả lập từ file của AI_Core, nên trang ghi "giá minh họa").
- 6 mã chưa có tên công ty trong dữ liệu của chúng ta (BCM BVH SHB SSB TPB VIB), cả 8 chưa có ngành. SQL đề xuất không đụng `index_memberships`.
- **Tin tức sai nghĩa:** 11 mã mới (BCM BVH GVR PLX POW SAB SHB SSB TPB VIB VJC) không có trong `fusion_decision`, nên web ghi "Không có tin trong 72 giờ", trong khi thực ra hệ thống không tính tin cho các mã này. Cần nhóm web hoặc phía AI_Core xử lý trước khi mở.
- Trang "Bảng giá" **chưa kiểm** được: nó cần bảng điện SSI trực tiếp, đã tắt trong bản thử. Mobile và PDF cũng chưa kiểm.
- Không thể thử v2 cho vài mã: web chọn một batch mới nhất và chỉ lấy dự báo cùng `model_version`. Đẩy v2 là cả 15 mã hiện tại chuyển sang v2. Ngày đầu, mã nào v2 thiếu sẽ **trống**, không lùi về v1 (diễn tập C: bỏ FPT, web còn 14 mã).

### Lỗi đang có trên web, không liên quan v2

Bảng `market_holidays` của web (bản sao từ database thật) **không có 2026-11-24**; trong khoảng 11/2026 đến đầu 01/2027 chỉ có 01/01/2027. Trên bản thử, dự báo từ phiên 23/11 ghi đáo hạn T+2 là **25/11** (đúng là 26/11) và T+5 là **30/11** (đúng là 01/12). Cùng code và cùng bảng nên web đang chạy với v1 nhiều khả năng hiển thị sai như vậy. Nhóm web cần thêm ngày này; tôi chưa sửa.

## 4. Rollback

Diễn tập: đẩy v2 bằng code worktree, quay lại bằng **code đang chạy** (`push_ranges` v1), rồi đọc qua API.

| Tình huống | Sau rollback, web đọc | Kết quả |
|---|---|---|
| A. Ngày D đã có batch v1, rồi v2 đẩy D | **v2** (v1 chèn 0 dòng, id cũ nhỏ hơn) | **Rollback thất bại** |
| A tiếp: v1 đẩy ngày kế tiếp (dòng giả lập) | v1 | Chỉ về v1 khi có ngày mới |
| B. v2 đẩy D trước, v1 chưa từng đẩy D | v1 (chèn 30 dòng, id mới) | Rollback được ngay |

- Muốn luôn rơi vào B thì v2 không được đẩy ngày nào v1 đã đẩy. Plan cũ (chuyển ngoài 15:00–16:00) **không đảm bảo**: nhịp 15:00 hôm sau chạy trước sync, nên v2 dự báo lại phiên cũ.
- **Cách đề xuất** (đã ghi vào plan, chờ duyệt): giữ `live.lock` từ trước 15:00 → đợi sync 15:20, kiểm đủ 31 mã có phiên mới (thiếu thì hủy) → áp patch và bundle khi còn khóa → thả khóa trước nhịp 15:45. Từ đó mỗi ngày v2 đẩy là ngày v1 chưa đẩy, nên rollback trong ngày được. Nửa database là trường hợp B; **nửa thời điểm cron chưa diễn tập**. Trong lúc giữ khóa, các lượt live khác (kể cả tin tức, volcast) bị bỏ qua.
- Với ngày đã dính trường hợp A, muốn quay lại ngay phải sửa/xóa hàng Postgres hoặc thêm cơ chế chọn phiên bản ở web. Cả hai cần chủ dự án và nhóm web quyết; chưa làm.

## Điều kiện trước khi xin duyệt Task 10

1. Đủ 10–15 phiên shadow; mọi lượt báo lỗi đều được giải thích.
2. Chủ dự án quyết có chấp nhận rủi ro "4 mã mới lỗi thì 15 mã cũ mất dự báo".
3. Nhóm web: mở mã, tên và ngành, giá SSI cho 8 mã, cách hiển thị tin cho 11 mã, thêm ngày 24/11.
4. Duyệt cách chuyển mới ở mục 4.

## Cập nhật 2026-11-26 (chiều)

**Lịch ngày đích.** Giao diện tự tính ngày đích (`addTradingDays` + `market_holidays`). Kiểm chỉ đọc lúc 15:27: bảng thiếu 2026-11-24, ngày đích sai cho phiên gốc 17–23/11; 15 thẻ đang hiển thị (gốc 25/11) vẫn đúng. Lúc 15:30 có người ngoài phiên làm việc này thêm `StockSenseVN/db/migrations/026_holiday_vn_culture_day.sql` (chưa commit) và ngày này đã có trong database live. Kiểm lại: gốc 23/11 ra T+2 26/11, T+5 01/12. Ứng dụng mobile chưa kiểm.

**Rollback trong ngày: diễn tập đạt khi web ghim phiên bản đọc.** Bản vá `data/rangecast/r13/web/served_version_web.patch` (biến `FORECAST_MODEL_VERSION`; để trống = như cũ; giá trị lạ thì API không khởi động), làm ở worktree `StockSenseVN-pin`, **chưa áp vào web live**. Test web 156/156. Diễn tập trên Postgres tạm (chỉ bảng thị trường, 0 người dùng), dùng code đẩy v1 live và v2 của R13: `rollback_pin_rehearsal.py`, `rollback_pin_results.json`; 9/9 bước đúng.
- Ghim v1 rồi để v2 đẩy: web không đổi. Đổi sang v2 rồi quay về v1 trong cùng phiên: web trả v1 ngay, không xóa hay sửa hàng nào. Cron còn chạy code v2 sau khi đã quay lại: web vẫn v1.
- Đổi ghim cần khởi động lại API. API cache `status` 30 giây, `board` 10 giây.
- **Giới hạn:** ghim v1 mà phía model không sinh v1 nữa thì web giữ ngày cũ và **không gắn nhãn "cũ"**. Rollback vẫn phải đưa cả phía model về v1.
- Phía cron (bản sao `live_update.sh`): tick chạy khi khóa đang bị giữ thì bỏ lượt; lệnh chuyển dùng `flock` đợi tick đang chạy xong. Chưa diễn tập trọn quy trình giữ khóa qua sync 15:20.
- Dòng ngày kế tiếp trong diễn tập là bản sao tổng hợp.

**Trạng thái tin (xác minh lại, chỉ đọc).** 11/16 mã thêm không có dòng `fusion_decision`, nên web sẽ ghi "không có tin". Trong đó GVR PLX POW SAB **có** trong `config/companies.csv` (tin được thu thập và gắn mã, nhưng không vào snapshot); BCM BVH SHB SSB TPB VIB VJC không có trong file đó. 5 mã còn lại (BID CTG HDB NVL VHM) có dòng. Chưa sửa; cần xong trước khi mở thêm mã trên web.

### Đã đưa vào live 15:39–15:40 (+07), theo yêu cầu chủ dự án

- Giữ `live.lock`; áp migration `027_news_status.sql` bằng `db/migrate.js`, rồi bản vá web (ghim phiên bản + trạng thái tin) và bản vá AI_Core. Bản vá, script: `data/deploy/2026-11-26-news-status/`. Code ở cả hai repo **chưa commit**.
- `FORECAST_MODEL_VERSION` **để trống** (web đọc như trước). Muốn dùng: đặt trong `StockSenseVN/.env` rồi khởi động lại API.
- Trạng thái tin: thẻ dự báo `ok` / `unsupported` / `unavailable`; tab tin và chip phân biệt "Chưa theo dõi tin" (8 mã trên web: DGC IDC KDH PNJ PVS REE SHS VJC). 240 hàng cũ giữ `news_status` NULL, đọc là `ok` (đều có snapshot).
- Kiểm: test web 179/179, `.venv` 292 passed gồm Postgres; thử trọn đường trên bản sao DB đủ ba trạng thái; trên live: API khởi động lại sạch, repository đọc đúng (chỉ đọc), cron 15:42 chạy code mới. **Chưa xem giao diện bằng trình duyệt**; mobile chưa kiểm. Hàng `news_status` đầu tiên sẽ có ở phiên đẩy kế tiếp.
- Gỡ: giữ `live.lock`, `git apply -R` hai bản vá (giữ lại file migration; cột thừa không ảnh hưởng code cũ).
- Giới hạn: `unavailable` dựa trên một nhịp chung, một nguồn tin đơn lẻ lỗi không bị phát hiện; danh sách tin trong tab chưa có trạng thái "job lỗi".

## Quyết định chuyển v2 (chủ dự án, 2026-11-26 khoảng 16:15 +07)

- Câu duyệt (nguyên văn): "Duyệt chuyển v2 ngày 27/11". Đây là phương án A đã trình: chuyển khi shadow mới có khoảng 3 phiên, tức **rút ngắn điều kiện 10–15 phiên** ở trên. Lý do chủ dự án nêu: không đủ thời gian chờ.
- Rủi ro đã trình trước khi duyệt: shadow ngắn có thể chưa gặp lỗi dữ liệu hiếm; v2 cần ≥ 28/31 mã, 4 mã mới cùng lỗi thì cả 31 mã (gồm 15 mã đang chạy) mất dự báo phiên đó; quy trình giữ khóa qua sync 15:20 chưa diễn tập trọn. R13 là kết quả vùng phát triển, không phải xác nhận độc lập.
- Duyệt này gồm Task 10 và việc bật 8 mã web BID CTG GVR HDB PLX SAB VHM VJC. Không gồm mã khách (R14 không đạt).
- Chỉ chuyển khi mọi bước kiểm đạt; không đạt thì giữ v1.

### Chuẩn bị đã xong (2026-11-26, 16:15–16:35)

- Shadow 16:21: base 26/11, 31/31 đóng góp, 62 dòng, không thiếu mã so v1, `problems` rỗng. Tổng 3 phiên gốc: 23, 25, 26/11.
- Task 10 Step 1: chép 11 mã vào `data/prices` (không ghi đè), đồng bộ; manifest đủ 31 mã đến 26/11; 20 file cũ không đổi; giá 31 mã trùng giá shadow (chênh 0,0); code + bundle v1 trên thư mục mới cho đúng 30/30 dòng đã lưu. Manifest cũ: `data/deploy/2026-11-27-v2/prices_manifest_before.json`. Từ nay job Finhay và đối chiếu TCBS chạy trên 31 mã.
- Code sẽ chạy (live hiện tại + `r13.patch`): `.venv` 356 passed gồm Postgres; `mmf` 280 passed, 1 skipped.
- **Đổi cách chuyển** so với Step 3 và mục 4: nhờ ghim phiên bản đọc, không giữ khóa qua sync 15:20. Để cron đẩy v1 phiên 27/11 như thường; sau đó `switch_v2.py`: ghim v1 → khóa → áp patch → predict thử (đủ cả 23 mã web, h=2 và 5; chặt hơn ngưỡng ≥ 28 mã) → bundle → ghi v2 → bật 8 mã → đẩy (người dùng vẫn thấy v1) → kiểm v2 bằng code web → ghim v2. Lỗi bước nào thì tự quay về v1.
- Diễn tập trọn script trên bản sao (code, dữ liệu, SQLite, Postgres tạm; phiên 26/11): lượt cố ý lỗi trước khi web đọc v2 quay về v1 đầy đủ, code y hệt trước khi chuyển; lượt thường thành công, web đọc v2 cho 23 mã; khóa được nhả. Bốn bước dự báo của cron chạy được với code mới.
- Chưa diễn tập: khởi động lại API bằng lệnh live (`npm run dev:api`); bản diễn tập chạy `node` trực tiếp không nạp `.env`.
- Lệnh (trong ngày 27/11, sau khi nhịp 15:30 đã đẩy v1): `.venv/bin/python data/deploy/2026-11-27-v2/switch_v2.py --check`, rồi `--go`.
- Sau khi chuyển: cập nhật `CLAUDE.md`, gỡ cron shadow.

## Đã chuyển v2 (2026-11-28 07:42:52–07:42:58 +07)

- Chủ dự án yêu cầu chạy sáng 28/11 (đã duyệt cho 27/11). Phiên chuyển: 27/11, phiên đóng gần nhất.
- Sửa trong `switch_v2.py` trước khi chạy: điều kiện "hôm nay = 27/11" đổi thành "27/11 là phiên đã đóng gần nhất" (thử 7 mốc giờ đúng). Bản cũ: `switch_v2.py.before_date_fix`. Các điều kiện khác giữ nguyên; preflight 13/13.
- API và web đang tắt sau khi máy khởi động lại 27/11 09:42; bật lại trước khi chạy.
- Kết quả `SWITCHED` (`data/deploy/2026-11-27-v2/switch.log`): web đọc v2, 23 mã, h=2 và 5; `news_status` ok 19 mã, unsupported GVR PLX SAB VJC. Sau đó: API ghim `rangecast-v2`, khóa cron nhả, cron 07:44 không lỗi, test `.venv` 323 passed 33 skipped (không Postgres). Chưa xem giao diện bằng trình duyệt. Chưa có lượt cron dự báo v2 nào (đầu tiên: 30/11).

### Phát hiện khi đối chiếu sau chuyển: giá FPT trộn hai chuẩn điều chỉnh

- 62 dòng v2 live của phiên 27/11 **không** trùng shadow ghi 27/11 16:21. Nguyên nhân duy nhất: lịch sử FPT. Giá live + chỉ FPT của shadow tái lập đúng 62/62 dòng shadow.
- Nguồn điều chỉnh lại lịch sử FPT (tỷ lệ mới/cũ trung vị 0,97753). Sync live 15:20 chưa nhận: lịch sử đến 26/11 chuẩn cũ, bar 27/11 chuẩn mới, lợi suất 27/11 ra +0,22% thay vì +2,53%. Sync shadow 16:20 nhận và tải lại toàn bộ. TCBS lúc 15:35 cũng cho close 26/11 = 43,5 (live: 44,5). Chưa xác minh sự kiện doanh nghiệp.
- Không do việc chuyển: v1 phiên 27/11 dùng cùng file FPT. Mức lệch của v2 so với dữ liệu đã sửa: biên dải FPT tối đa 0,296 điểm %, mã khác tối đa 0,016 (qua `*_mkt`); một mức biến động khác: VIC T+5 live "low", dữ liệu sửa "normal".
- Dự báo đã lưu không sửa (bất biến). Sync 30/11 15:20 dự kiến phát hiện lệch ở 20 phiên chồng lấn và tải lại FPT; **cần kiểm** dòng "chuẩn điều chỉnh đổi" trong `logs/sync.log`.
- Lỗ hổng vận hành còn mở: nguồn điều chỉnh sau 15:20 thì dự báo phiên đó dùng chuỗi trộn mà không có cảnh báo (shadow và đối chiếu TCBS thấy được; bước chuyển và đường live không kiểm).

### Quay về v1 (trạng thái hiện tại, thay cho mục rollback cũ)

Làm đủ cả web và mô hình, ngoài khung 15:00–16:00 ngày thường:
1. Khởi động lại API với `FORECAST_MODEL_VERSION=rangecast-v1` (lệnh khởi động ở `restart_api` trong `switch_v2.py`). Web trả ngay batch v1 mới nhất; nếu chưa làm bước 2 thì ngày hiển thị sẽ cũ dần, không có nhãn "cũ".
2. Trong khi giữ `data/news/live.lock`: `git apply -R data/deploy/2026-11-27-v2/r13.patch`; chép `data/deploy/2026-11-27-v2/rangecast-v1.joblib` đè `data/rangecast/rangecast.joblib`; chạy `rangecast predict` rồi `ai_core.fusion.stocksense` để v1 có dự báo phiên mới nhất.
3. Tùy chọn: tắt `analysis_enabled` cho BID CTG GVR HDB PLX SAB VHM VJC.
Không xóa hàng v2 đã lưu. 11 mã thêm trong `data/prices` có thể giữ: v1 không đọc chúng.

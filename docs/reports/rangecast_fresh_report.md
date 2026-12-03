# R15: quy trình rangecast-v2 trên 54 mã HOSE chưa ai dùng

Chạy một lần, 2026-11-30 09:55:50 UTC (16:55 +07), sau khi chủ dự án ký bản 2 lúc 16:55. Luật:
`rangecast_fresh_preregistration.md` (SHA-256 bản ký `a015852672f88675360ad131ecb739315636058753fdd55c74090fc79e0bc289`).
Kết quả gốc: `data/rangecast/r15/runs/20261130T095550Z-c7c6744a/` (`STARTED` 09:55:50, `SCORED` 09:55:52, `result.json`,
`rows.parquet`). Lệnh đúng như luật; `hosts_id`, `guests_id`, `code_sha256` khớp (bộ chạy từ chối nếu lệch).

**Nhóm `hose_fresh`: PASS (K1, K2, K3 đạt).**

## Số gộp (cổng)

| h | Eligible = emitted = scored | Phiên | Độ phủ (K1: 0,77–0,83) | Dưới / trên dải | Rộng (%) | Pinball − naive20: trung bình [2,5%; 97,5%] (K2: cận trên < 0) |
|---|---|---|---|---|---|---|
| 2 | 19 764 | 366 | **0,7987** | 0,1015 / 0,0998 | 6,84 | −0,000389 [−0,000499; **−0,000063**] |
| 5 | 18 792 | 348 | **0,7854** | 0,1079 / 0,1067 | 10,75 | −0,000868 [−0,001093; **−0,000284**] |

K3: phát 100% hàng eligible ở nhóm × h và ở mọi mã × h. Điểm bắt đầu khối ít nhất trong một fold: 39 (tối thiểu 2).
Hàng không eligible chỉ có lý do `crosses_block_end` (nhãn vượt cuối khối).

## Chẩn đoán (không phải cổng, mục 5 của luật)

| h | Độ phủ theo mã: trung vị | Thấp nhất | Cao nhất | Số mã trong [0,75; 0,85] | Dưới 0,70 / trên 0,90 |
|---|---|---|---|---|---|
| 2 | 0,801 | 0,721 (VSC) | 0,885 (KDC) | 51 / 54 | 0 / 0 |
| 5 | 0,784 | 0,716 (GEX) | 0,891 (BWE) | 45 / 54 | 0 / 0 |

Số theo mã, theo fold và hàng bị loại: `result.json` (`by_symbol`, `blocks`, `excluded`). Không dùng để nói "đạt ở nhóm con"
hay để chọn mã phát.

## Đọc cùng R14 (bắt buộc theo luật, mục 7)

| Lần | Nhóm | Độ phủ h = 2 / h = 5 | K2 | Kết luận |
|---|---|---|---|---|
| R14 | `hose4`, 4 mã | 0,774 / 0,761 | trượt ở h = 2 | FAIL (giữ nguyên) |
| R15 | `hose_fresh`, 54 mã | 0,799 / 0,785 | đạt cả hai h | PASS |

R15 không phủ nhận R14: R14 vẫn là FAIL trên 4 mã của nó. Hai kết quả cùng thiết kế; R15 có nhóm lớn hơn nhiều, nên khoảng
bootstrap hẹp hơn.

## PASS này cho phép và không cho phép gì

- **Cho phép** chủ dự án **xem xét** phát hành có giám sát trong phạm vi đã kiểm: quy trình v2, mã HOSE có dữ liệu sạch như
  E2–E4, giai đoạn 10/2024–10/2026.
- **Không** xác nhận trực tiếp file bundle live; **không** thay thế kiểm tiến; **không** kiểm chế độ thị trường mới (không có
  cú sốc kiểu 3/2020); E3–E4 là chọn hồi cứu, nên kết quả nói về mã có dữ liệu sạch cả kỳ.
- Trạng thái live **chưa đổi**. Trước khi bỏ nhãn (mục 8 của luật, mỗi bước chủ dự án duyệt riêng):
  1. kiểm tương ứng bundle – quy trình;
  2. cài, test và diễn tập lưới giám sát/thu hồi (độ phủ 20 phiên ngoài [0,70; 0,90] → batch kế tiếp về `experimental`, báo
     admin);
  3. chủ dự án duyệt đổi trạng thái trên live.

R15 không được chạy lại.

## Mục 8, bước 1: tương ứng bundle – quy trình (2026-11-30, chỉ đọc)

Chủ dự án duyệt làm bước này sau PASS. Không ghi file bundle, không ghi SQLite hay database web; kết quả và script ở
`data/rangecast/r15/correspondence/` (`rows.py`, `check.json`, `check.log`, `web_forecast_ranges.json`).

| Kiểm | So | Kết quả |
|---|---|---|
| a | SHA-256 `data/rangecast/rangecast.joblib` (live) với bundle ứng viên R13 | trùng: `90918322…8ed7e` |
| b | `train_bundle` của code khóa R15 trên snapshot R13 `b5bbfdba` (trong bộ nhớ) với bundle live | version, symbols, cutoff, min_contributors trùng; hệ số, hệ số chặn, z: sai khác **0,0** ở h = 2 và 5 |
| c | `predict_rows` code live với code R15, cùng bundle live, snapshot R13, phiên 2026-11-23 | 62/62 khóa, sai khác **0,0**, mức rủi ro trùng |
| c | code R15 với hàng ứng viên đã ghi ngày 2026-11-25 (`candidate/predict.db`, phiên 2026-11-23) | 62/62, sai khác **0,0** |
| d | code R15 trên giá live với hàng live đã ghi (`nlp.db`), phiên 2026-11-30 | 62/62, sai khác **0,0** |
| d | như trên, phiên 2026-11-27 | 62/62; sai khác tối đa 0,00296 (FPT), các mã khác ≤ 0,00016; VIC h = 5 mức rủi ro low → normal. **Nguyên nhân là dữ liệu, không phải code** (dưới đây) |
| e | `forecast_ranges` của web (2 batch v2, 23 mã × 2 h × 2 phiên = 92 hàng) với `nlp.db` | 92/92 có nguồn; sai khác tối đa 5e−7 (web lưu 6 chữ số); mức rủi ro trùng |

**Phiên 2026-11-27.** Nguồn giá đổi chuẩn điều chỉnh của FPT trong chiều 27/11. Kho giá riêng của shadow nhận lúc 16:20 ngày
27/11 (`shadow/sync.log`); kho giá live chỉ nhận lúc 15:20 ngày 30/11 (`logs/sync.log`: "[FPT] chuẩn điều chỉnh đổi, tải lại
toàn bộ lịch sử"). Hàng live phiên 27/11 (ghi 2026-11-28 07:42 +07) vì vậy tính trên lịch sử FPT cũ; FPT lệch trực tiếp, các
mã khác lệch qua `*_mkt`. Kiểm chéo: hàng shadow phiên 27/11 (ghi 2026-11-27 16:21, đã có chuẩn mới) trùng **0,0** với code R15
trên giá live hiện tại. Không có sai khác nào còn lại khi cùng dữ liệu.

**Kết luận bước 1: đạt.** Bundle live là đúng quy trình v2 fit trên snapshot R13; code predict live và code R15 cho cùng dải;
web hiển thị đúng hàng model ghi.

Ghi nhận ngoài phạm vi (không đổi kết luận): đổi chuẩn điều chỉnh có thể đến kho giá live trễ vài phiên so với nguồn, và trong
thời gian đó dải của mã bị ảnh hưởng (và một chút của mọi mã qua `*_mkt`) tính trên lịch sử cũ. Lưới giám sát ở bước 2 đo độ
phủ, không bắt lỗi này; nếu cần, đó là việc riêng của đồng bộ giá.

## Mục 8, bước 2: lưới giám sát và thu hồi (2026-11-30)

Code: worktree `AI_Core-guard`, nhánh `range-guard` (commit `cd7729c`, `96d7111`), **chưa đưa vào AI_Core live**.
- `ai_core/fusion/range_guard.py`: độ phủ thực tế của dải đã phát trên web (`forecast_ranges` của phiên bản mô hình) theo T+2 và
  T+5, trên 20 phiên gốc gần nhất có nhãn, nhãn từ kho giá live (biên tính là trong, như `rangecast._score`). Từ 5 phiên trở lên
  mà độ phủ ngoài [0,70; 0,90] trong khi trạng thái yêu cầu là `production`: ghi khóa `data/rangecast/guard_latch.json`, mọi
  admin đang hoạt động nhận một cảnh báo trong app (kiểu `job_failed`, `payload.job_key = rangecast.guard`, kèm email/Telegram
  nếu kênh đã xác minh), batch mới đẩy `experimental`. Khóa giữ `experimental` cho tới khi chủ dự án chạy
  `range_guard clear --by --reason` (bản ghi giữ lại). `range_guard status` in độ phủ hiện tại, không ghi gì.
- `stocksense.py`: `push_ranges(..., state=)` (chỉ `experimental` | `production`); trạng thái chỉ đặt khi batch được tạo.
  `batch_state` gọi lưới; lưới lỗi (kể cả `RANGECAST_STATE` gõ sai) thì đẩy `experimental`, không bao giờ chặn việc đẩy.
- `jobs/live_update.sh`: đọc `RANGECAST_STATE` từ `.env` như `STOCKSENSE_DATABASE_URL`; chưa đặt = `experimental`.
- Test: `tests/fusion/test_range_guard.py` (19, gồm một test Postgres) và 4 test mới trong `test_stocksense.py`; bộ chính 375 qua
  (1 lỗi có sẵn của worktree: thiếu `data/prices/FPT_stock.parquet`), Postgres trên schema tạm của `stocksense_staging`.
- Đường lùi web `FORECAST_MODEL_VERSION` lọc theo `model_version`, không theo `state`: vẫn dùng được (`apps/api/src/market/repository.js`).

**Diễn tập** (`data/rangecast/r15/guard_rehearsal/rehearse.py`, `result.json`): schema tạm `guard_rehearsal` trong
`stocksense_staging`, chép 8 bảng từ `public`, xóa khi xong; kho giá live và SQLite live chỉ đọc.

| Kịch bản | Kết quả |
|---|---|
| 1. Dải v1 thật đã phát 12–27/11, yêu cầu `production` | độ phủ T+2 0,717 (8 phiên), **T+5 0,640 (5 phiên)** → kích hoạt; khóa ghi; 1 cảnh báo cho 1 admin (staging không có kênh đã xác minh nên 0 dòng outbox); batch 27/11 tạo lại là `experimental` |
| 2. Đã khóa, v2 chưa có phiên nào có nhãn | `experimental`, không cảnh báo thêm |
| 3. Gỡ khóa (`clear`, có bản ghi) | batch mới `production` |
| 4. `RANGECAST_STATE=prod` (gõ sai) | đẩy vẫn chạy, `experimental`, log ghi lý do |
| Dọn | schema đã xóa; số dòng 8 bảng của `public` trước và sau bằng nhau |

Kịch bản 1 là dữ liệu thật: với lưới này, v1 đã bị hạ ở T+5 sau 5 phiên có nhãn.

**Kết luận bước 2: đạt trên bản sao.** Chưa làm: đưa code vào AI_Core live và đặt `RANGECAST_STATE=production` (bước 3, chủ
dự án duyệt). Với v2, phiên có nhãn đầu tiên là gốc 27/11 (T+2 có nhãn sau phiên 01/12); lưới bắt đầu kiểm khi đủ 5 phiên.
Trạng thái live vẫn `experimental`.

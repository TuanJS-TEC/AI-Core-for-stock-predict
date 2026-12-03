# R16: luật ghi trước cho mức giá 20% / 50% / 80%

Soạn: 2026-12-03, trước mọi lượt chấm. **Trạng thái: ĐÃ KÝ lúc 2026-12-03 10:51:30 (+07), trước lượt chấm.** Chưa chạy gì trên snapshot này dưới R16.

## Câu hỏi

Trong dải 80% của rangecast, ba mức giá `close · exp(z_p · σ̂)` (`z_p` = phân vị 20/50/80 của `r / σ̂` trên calib, giữ trong dải)
có đúng nghĩa "xác suất đóng cửa phiên đích **bằng hoặc thấp hơn** mức là 20% / 50% / 80%" không, ngoài khối đã lấy phân vị?

## Giá trị khóa

| Mục | Giá trị |
|---|---|
| Snapshot | `/home/administrator/TLS/tuanhm@linux/AI_Core/data/rangecast/r13/staging/snapshots/b5bbfdba2138566c` (31 mã, 2021-01-04..2026-11-23, snapshot của R13) |
| `dataset_id` | `b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036` |
| `code_sha256` | `c749e87b29b1772f93a8b46bab10e9df99a3a1baa62ca8adab9e52d798bea000` (`rangecast.py` + `levels.py`) |
| Code | worktree `AI_Core-levels`, nhánh `range-levels`, commit `f447899` |
| Thư mục kết quả | `/home/administrator/TLS/tuanhm@linux/AI_Core/data/rangecast/levels_r16/runs` (`SCORED` ở đây chặn lần chạy sau) |

Lệnh chạy (một lần):

```
LIVE="/home/administrator/TLS/tuanhm@linux/AI_Core"; cd "$LIVE-levels"
PYTHONPATH="$PWD" "$LIVE/.venv/bin/python" -m ai_core.models.rangecast.levels eval \
  --snapshot "$LIVE/data/rangecast/r13/staging/snapshots/b5bbfdba2138566c" \
  --out-root "$LIVE/data/rangecast/levels_r16/runs" \
  --dataset-id b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036 \
  --code-sha256 c749e87b29b1772f93a8b46bab10e9df99a3a1baa62ca8adab9e52d798bea000
```

## Thiết kế

6 fold D, E, Fb, A, B, C (mốc như R13), h = 2 và 5, gộp 31 mã. Mỗi fold: fit HAR trên train + tune; dải và ba mức lấy từ calib;
đo trên eval, chỉ trên hàng đủ điều kiện (nhãn `ok`, kết thúc trong khối) mà `emission_mask` (chính sách live) cho phát.
Một cấu hình, không thử biến thể.

## Cổng

- **PASS:** cả 6 ô (h × mức), gộp 6 fold, có `|tỉ lệ thực tế − mức| ≤ 3 điểm phần trăm`.
- **FAIL:** ít nhất một ô lệch hơn 3 điểm.
- **INVALID** (xét trước): thiếu ô, ô không có hàng, hoặc số không hữu hạn.
- Cách đọc: **PASS** mới làm tiếp (sinh `levels.json`, đẩy sang web). **FAIL / INVALID:** ghi báo cáo và dừng.
- Bảng từng fold (kèm `mean_r`, lợi suất trung bình của fold) chỉ để mô tả, **không phải cổng**. PASS chỉ nói đúng **trung bình**:
  fold tăng và fold giảm có thể bù nhau.
- Chạy một lần: lỗi kỹ thuật trước khi có `SCORED` thì sửa, ghi vào file này lỗi gì và hash code mới, được chạy lại; không đổi
  dữ liệu, tham số, luật. Sau `SCORED`: không chạy lại dưới tên R16.

## Đã nhìn trước khi ký

- Ngày 2026-12-03 đã tính trên calib của bundle live: mức 20/50/80 của FPT, HPG, VCB (mức 50% thấp hơn giá đóng cửa 0,3–0,9%)
  và tỉ lệ ba phần bằng nhau của dải (T+2 25/35/20, T+5 24/36/20). Chưa tính số nào trên khối eval cho các mức này.
- Sáu fold thuộc vùng phát triển đã xem nhiều lần: kết quả **không phải xác nhận độc lập**.

## Hạn chế

- **Calib của fold dài 63 phiên, của bundle live dài 126 phiên.** R16 đo cách làm với phân vị lấy trên 63 phiên, không đo đúng
  bộ số live. Phân vị trên khối ngắn dễ mang xu hướng ngắn hạn hơn, nên lệch trong R16 có thể lớn hơn live; chiều ngược lại cũng
  không được bảo đảm.
- Fit và calib giữ quy tắc hàng của R11 (vẫn giữ hàng có bước nhảy trong cửa sổ HAR, dù live không phát hàng như vậy).
- Đầu vào từ 2021: không có 3/2020.
- Các hàng cùng phiên và các phiên liền nhau tương quan mạnh; số hàng lớn không có nghĩa sai số lấy mẫu nhỏ. R16 không tính khoảng tin cậy.

## Chữ ký của chủ dự án

- Câu ký của chủ dự án (nguyên văn): "tôi ký"
- Giờ ghi chữ ký: 2026-12-03 10:51:30 (+07), ngay sau tin nhắn trong phiên làm việc.
- Trước đó chủ dự án đã được báo hạn chế calib 63/126 phiên và được đề nghị soát code chấm; không yêu cầu soát.

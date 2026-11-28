# R14: luật ghi trước cho 7 mã khách của rangecast

Soạn: 2026-11-26. **Bản 3**, sửa cùng ngày sau hai vòng phản biện bên ngoài, trước mọi lượt chấm. **Trạng thái: ĐÃ KÝ lúc 2026-11-26 15:09 (+07), trước lượt chấm.**
Chưa tính độ phủ, pinball hay tỷ lệ phát nào của 7 mã trên dữ liệu thật. Đã làm: kiểm giá (thiếu phiên, bước giá, khối lượng 0), kiểm đầu vào của snapshot (`load_inputs`), và một lượt `predict` thử trên phiên gốc 2026-11-25 vào database nháp (dự báo chưa có nhãn, không chấm).

## Câu hỏi

Mô hình huấn luyện **chỉ trên 31 mã** có dùng được cho 7 mã còn lại trên web không? 7 mã là "khách": không tham gia fit, không tính vào `*_mkt` và ngưỡng 28/31, nên dự báo của 31 mã không đổi (đã đối chiếu 62/62 dòng của shadow phiên 2026-11-25 trùng từng giá trị).

Nhóm: `hose4` = DGC KDH PNJ REE; `hnx3` = IDC PVS SHS. 7 mã được chọn vì đang hiện trên web, không dựa trên kết quả mô hình.

**Phạm vi:** R14 chỉ phục vụ độ phủ của web. Nó **không** nói gì về độ phủ VN30 (xem `vn30_coverage_draft.md`); `hnx3` không thể thuộc VN30.

| Danh sách | Trong code | Vai trò |
|---|---|---|
| `TRAIN_HOSTS` | `PC.UNIVERSE31` | fit, phân vị, `*_mkt`, ngưỡng 28/31 |
| `VN30_MEMBERS` | chưa có | chưa khóa vì chưa có file thành phần chính thức của HOSE |
| `SERVING_GUESTS` | `PC.RANGE_GUESTS` (đang rỗng) | mã khách được phát dự báo live |

## Giá trị khóa

| Mục | Giá trị |
|---|---|
| Snapshot 31 mã (của R13) | `data/rangecast/r13/staging/snapshots/b5bbfdba2138566c` |
| `hosts_id` | `b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036` |
| Snapshot 7 mã | `data/rangecast/web30/staging/snapshots/28e6ad87dfb248f8` (từ 2021-01-04; đặt lên lịch 31 mã, tới 2026-11-23) |
| `guests_id` | `28e6ad87dfb248f81d5944a43eb6e37544aed9c2d921da7db504e6932fa86654` |
| `code_sha256` (combined) | `bd5dc36dda291f1d8503c399a93b3a0aba75310178f39067dff78bcfbbac7e57` |
| Code | worktree `AI_Core-web30`, nhánh `web30-guests` (code R13 chưa commit + phần mã khách), chưa commit |
| Bản sao code | `data/rangecast/web30/lock/r14_code.patch` (so với `f3363d5`), sha256 `03d07a808418fe49f977cef9f62bf31a955881bbf997d0ef6d54be202e9a8670`; dựng lại trên bản sạch ra đúng `code_sha256` |
| Lịch nghỉ | `config/hose_holidays.csv` của worktree, sha256 `31bdff4a239118caaa56de359a463d33ed8ecfd98fb0c5af7183286f351a045c` (không nằm trong `code_sha256`) |
| Thư viện | `data/rangecast/web30/lock/venv_freeze.txt`, `python_version.txt` |
| Thư mục kết quả | `data/rangecast/web30/runs` |

Lệnh chạy (một lần):

```
LIVE=/home/administrator/TLS/tuanhm@linux/AI_Core; WT="$LIVE-web30"; cd "$WT"
PYTHONPATH="$WT" "$LIVE/.venv/bin/python" -m ai_core.models.rangecast.r14 \
  --hosts "$LIVE/data/rangecast/r13/staging/snapshots/b5bbfdba2138566c" \
  --guests "$LIVE/data/rangecast/web30/staging/snapshots/28e6ad87dfb248f8" \
  --out-root "$LIVE/data/rangecast/web30/runs" \
  --hosts-id b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036 \
  --guests-id 28e6ad87dfb248f81d5944a43eb6e37544aed9c2d921da7db504e6932fa86654 \
  --code-sha256 bd5dc36dda291f1d8503c399a93b3a0aba75310178f39067dff78bcfbbac7e57
```

## Thiết kế

- Sáu fold D, E, Fb, A, B, C đúng như R13 (`rangecast31_preregistration.md`). Mỗi fold: hồi quy fit trên train + tune của 31 mã, hai phân vị lấy từ calib của 31 mã; 7 mã chỉ được chấm trên khối eval. Nhãn kết thúc trong khối; không đọc nhãn sau 2026-10-30.
- Hàng đủ điều kiện: nhãn `ok` và kết thúc trong khối. Chấm trên hàng `emission_mask` cho phát.
- Biên của sàn và ngưỡng gắn cờ là hai thứ khác nhau. Chặn dải: b = 7% (HOSE), 10% (HNX). Ngưỡng bước giá 7,2% / 10,2% (quy tắc `seam`) là cờ dữ liệu của pipeline, không phải quy định của sở.
- Chặn dải nhiều phiên theo lũy kế: log return bị chặn trong [h·ln(1−b), h·ln(1+b)], tức tỷ lệ trong [(1−b)^h − 1, (1+b)^h − 1]. HAR và `naive20` dùng cùng công thức, chấm trên log return. Giá đầu vào là giá điều chỉnh, nên dải đã chặn **không** phải giá trần/sàn pháp lý của phiên tương lai.
- Sàn được gán theo mã cho toàn cửa sổ 2021-01-04..2026-11-23. Đây là **giả định khóa của R14**: lịch sử niêm yết chưa được xác minh bằng văn bản của sở; dữ liệu giá chỉ nhất quán với cách gán (bước lớn nhất 7,0% ở `hose4`, 10,0% ở `hnx3`, không bước nào vượt ngưỡng cờ), điều đó không phải xác minh. Giả định này **không** được dùng làm mặc định cho live sau khi chuyển sàn.
- Đối chứng `naive20`: độ lệch chuẩn 20 phiên của chính mã đó, phân vị lấy từ calib của 31 mã, cùng cách chặn biên.

## Cổng

**K0, điều kiện chạy (không phải điểm số):** mã khách không tham gia fit, phân vị, `*_mkt`, lịch phiên gốc hay ngưỡng 28/31. Runner kiểm trên mọi phiên của dữ liệu khóa rằng đặc trưng và quyết định phát của 31 mã không đổi khi có mã khách; sai thì không chấm gì (đã chạy riêng bước kiểm này trên dữ liệu thật: đúng trên 1467 phiên). Test: dự báo 31 mã không đổi khi mã khách thiếu phiên mới nhất, có bước nhảy lớn, hoặc bị thay toàn bộ giá; mã khách thiếu hay thừa phiên mới nhất không kéo lùi và không đẩy lên `base_date` của host.

K1–K3 chấm riêng từng nhóm, ở cả h = 2 và h = 5:

- **K1:** độ phủ gộp của nhóm trong [0,75; 0,85].
- **K2:** cận trên (phân vị 97,5) của pinball(rangecast − naive20) < 0. Hai mô hình chấm trên đúng cùng hàng `(symbol, as_of_session, fold, h)`, cùng nhãn thực, cùng quy tắc chặn dải. Trung bình chênh lệch theo phiên ghép cặp. Bootstrap `block = 20`, `n = 2000`, `seed = 0`, không vòng tròn: một khối là **20 phiên liên tiếp trên lịch**, không bắc qua fold hay qua phiên không có cặp. Trong mỗi fold, rút các điểm bắt đầu hợp lệ rồi cắt về số phiên ghép cặp của fold; fold có trọng số bằng số phiên ghép cặp. **Mỗi fold phải có ít nhất 2 điểm bắt đầu hợp lệ** (mức tối thiểu để không chỉ có một lựa chọn, không bảo đảm cận đủ chính xác); không đủ thì cận không tính được, không rút ngắn khối. Báo số phiên ghép cặp và số điểm bắt đầu theo nhóm × h × fold. Khi không có lỗ hổng, kết quả trùng bootstrap của R13. Cận chứa 0 nghĩa là **chưa chứng minh hơn benchmark**, không phải HAR chắc chắn kém hơn.
- Phạm vi của K2: so với **`naive20` dùng độ biến động của chính mã khách và phân vị hiệu chỉnh trên 31 mã host**, không phải mọi phương án `naive20` có thể xây riêng cho từng sàn.
- **K3:** `emitted / eligible >= 0.98` theo nhóm × h **và theo từng mã × h**.

Báo kèm, không phải cổng: `below`, `above`, độ rộng, pinball và độ phủ từng mã; số hàng không đủ điều kiện (chưa niêm yết, trạng thái nhãn, nhãn vượt khối) và số hàng đủ điều kiện nhưng không phát (`har_window_incomplete`, `seam`, `low_contributors`). 98% tính trên hàng đủ điều kiện, không phải 98% mọi mã–phiên trên web.

Thứ tự đọc kết quả của một nhóm (điều kiện đầu tiên khớp thì dừng):

| Thứ tự | Điều kiện | Kết quả |
|---|---|---|
| 1 | Một mã hoặc nhóm × h không có hàng đủ điều kiện; khóa trùng; tập khóa chấm không khớp **theo khóa** (bảng chấm so với tập đủ điều kiện dựng riêng, và tập `scored` so với tập `emitted`); hoặc hàng đã phát có giá trị không hữu hạn | `INVALID` (`no_eligible_rows`, `duplicate_keys`, `unmatched_keys`, `non_finite_emitted`) |
| 2 | Khóa đối soát được nhưng K3 trượt ở nhóm × h hoặc mã × h nào của nhóm đó (gồm cả trường hợp phát 0 hàng) | `FAIL` ở K3; K1/K2 không tính được ghi N/A, không đổi thành `INVALID` |
| 3 | K3 đạt nhưng không tính được K1 hoặc K2 đúng giao thức | `INVALID` (`coverage_not_computable`, `insufficient_bootstrap_blocks`, `k2_not_computable`) |
| 4 | K1–K3 tính được | `PASS` nếu đạt cả ba, ngược lại `FAIL`, ghi cổng trượt |

Snapshot sai hoặc dữ liệu sai: runner từ chối trước khi chấm, không ghi `SCORED`, chặn cả lượt. Kết quả của một nhóm không đổi kết quả nhóm kia.

- **PASS chỉ mở shadow cho đúng nhóm đó.** Không tự bật trên web; đưa mã vào `RANGE_GUESTS` live cần chủ dự án duyệt riêng sau shadow.
- Không chọn vài mã điểm đẹp từ nhóm FAIL.
- `naive20` không tự thành phương án thay thế khi HAR không đạt; muốn phục vụ nó phải đăng ký và đánh giá riêng.
- **Chạy một lần:** lỗi kỹ thuật trước khi có `SCORED`: sửa, ghi vào file này lỗi gì và hash code mới, được chạy lại; không đổi dữ liệu, tham số, luật. Sau `SCORED`: không chạy lại dưới tên R14.

## Giới hạn áp dụng của `hnx3`: chuyển sàn tháng 12/2026

Theo báo chí dẫn thông báo của VNX (chưa đọc được văn bản gốc): phiên cuối trên HNX 2026-12-23, cổ phiếu chuyển sàn **tạm ngừng 2026-12-24 và 25**, phiên đầu trên HOSE 2026-12-28; IDC, PVS, SHS được nêu tên. Biên giá phiên đầu, cách lấy giá tham chiếu phiên đầu và biên sau khi chuyển: chưa thấy công bố.
Nguồn: [VnEconomy 30/09](https://vneconomy.vn/chot-ngay-toan-bo-co-phieu-dung-giao-dich-tren-hnx-chuyen-sang-niem-yet-tren-hose-ngay-28122026.htm), [VnEconomy 24/11](https://vneconomy.vn/vnx-cong-bo-ke-hoach-chuyen-giao-co-phieu-niem-yet-ve-hose.htm), [Tuổi Trẻ](https://tuoitre.vn/toan-bo-co-phieu-tren-hnx-se-chuyen-sang-hose-tu-28-12-100260930201353937.htm), [Doanh nghiệp và Tiếp thị](https://doanhnghieptiepthi.vn/cac-moc-thoi-gian-thuc-hien-chuyen-co-phieu-tu-san-hnx-sang-hose-nha-dau-tu-can-luu-y-gi-161261006084912593.htm).

Phạm vi áp dụng đã chốt:

- Kết quả `hnx3` là **tham chiếu cho chế độ trước chuyển sàn**. `PASS` chỉ mở shadow trong phạm vi đó; **không đưa `hnx3` lên live trước chuyển sàn** rồi phải tắt.
- Trong shadow, chặn theo **ngày đích của từng horizon**, không chỉ theo `base_date`: không xuất dự báo có ngày đích sau 2026-12-23. Nếu cần đủ cả h = 2 và 5, dùng h = 5 làm điều kiện chặn cả bộ.
- Hai ngày 24–25/12 phải được ghi lý do *tạm ngừng theo lịch chuyển giao*, khác với lỗi đồng bộ. Giữ hai phiên đó trên lịch chung của host; không điền giá giả, không sửa lịch host. "Mất 24 phiên" là kết quả của **chính sách hiện tại** (thử trên dữ liệu giả), không phải thời gian chờ do sở quy định.
- Sau chuyển sàn: quản sàn và biên theo mã + ngày hiệu lực, kiểm quy tắc giá tham chiếu và dữ liệu điều chỉnh, rồi kiểm lại IDC, PVS, SHS trong chế độ HOSE bằng dự báo lưu trước khi có nhãn. `PASS` trên HNX **không chuyển** sang HOSE. Trước khi cấu hình, đối chiếu văn bản chính thức của VNX.
- `hose4` đi shadow độc lập, không chờ việc này.
- Code chưa có quy tắc theo ngày (biên 10% đang gán cố định cho 3 mã), kể cả việc chặn theo ngày đích.
- Biên giá sau chuyển sàn: [Vietstock 19/11](https://vietstock.vn/2026/11/co-phieu-hnx-chuyen-sang-hose-thong-nhat-bien-do-gia-nghien-cuu-giao-dich-xuyen-trua-143-1516078.htm) chỉ nêu kỳ vọng đồng bộ biên độ (trình bày tại hội thảo), không có con số hay quyết định.

## Điều kiện trước khi bật mã khách live (ngoài R14)

- Với HNX: thử đồng bộ giá với bước hợp lệ trên 7,2%, phiên thiếu và một lần đổi chuẩn điều chỉnh thật. Hiện `sync.py` coi bước trên 7,2% là dấu hiệu đổi chuẩn.
- Báo riêng số mã đã duyệt và số mã thực sự có dự báo cho phiên đó ở cả h = 2 và 5; hàng cũ hoặc thiếu một horizon không tính là đã phủ.

## Hạn chế

- Vùng phát triển đã xem nhiều lần (với 31 mã); đây **không phải xác nhận độc lập**.
- Nhóm chỉ có 4 và 3 mã, nên khoảng bootstrap có thể rộng hơn R13: K2 có thể không đạt do thiếu mẫu.
- Phân vị của `hnx3` lấy từ mã HOSE; đây chính là điều cần kiểm.
- PASS gộp không có nghĩa từng mã đều đạt.
- Đầu vào từ 2021: không có cú sốc 3/2020.
- Đồng bộ giá coi bước trên 7,2% là dấu hiệu đổi chuẩn giá; R14 chạy trên snapshot đã kiểm toán, chưa sửa `sync.py`.

## Chữ ký của chủ dự án

- Câu ký (nguyên văn): "Tôi kí luật R14 bản 3, triển khai cho tôi"
- Giờ ký: 2026-11-26 15:09 (+07), theo giờ máy khi nhận tin nhắn trong phiên làm việc.
- Bản được ký (trước khi ghi chữ ký) có SHA-256 `a933f8f41551668dedb19016949408ba95b13919fd05d8732792b3e291fc13c8`; sau đó chỉ sửa dòng trạng thái và mục chữ ký này. Đã đối chiếu `code_sha256`, bản sao code và lịch nghỉ trước khi chạy.

## Sau khi chấm (thêm 2026-11-26; không sửa luật ở trên)

Đã chạy một lần. Có lỗi ở bộ chấm với `hnx3`; kết luận chính thức ở mục "Đính chính R14" của `rangecast_guests_report.md`.

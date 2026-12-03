# R15: luật ghi trước, chấm quy trình rangecast-v2 trên mã HOSE chưa ai dùng

Soạn: 2026-11-30. **Bản 2. Trạng thái: ĐÃ KÝ lúc 2026-11-30 16:55 (+07), trước lượt chấm.** Chủ dự án đã duyệt hướng kiểm định (2026-11-30), chưa ký bản nào, và
**chưa cho phép đổi trạng thái live**.

Đã làm trước khi ký, đều không tính số đo mô hình: tra sàn niêm yết; đồng bộ giá vào thư mục riêng; kiểm giá theo E2–E4
(thiếu phiên, bước giá vượt 7,2%); dựng snapshot và đọc thử bằng `load_inputs`. **Chưa chạy** `compute`, K0, `emission_mask`,
`eligible_rows` hay bất kỳ hàm nào cho ra dải, độ phủ, pinball, số hàng phát trên nhóm khóa.

## 1. Câu hỏi

Chủ dự án muốn xem xét bỏ nhãn "mô hình thử nghiệm" của `rangecast-v2` mà không chờ 40 phiên kiểm tiến. R13 chỉ đạt trên vùng
phát triển của 31 mã host (đã xem nhiều lần). R14 chấm 7 mã khách: `hose4` FAIL ở K2 (h = 2), `hnx3` không có kết luận.
R15 hỏi: **quy trình của v2 (fit theo từng fold trên 31 mã host) có cho dải 80% đúng mức và tốt hơn `naive20` trên một nhóm
lớn mã HOSE chưa từng tham gia xây hay chấm rangecast không?**

R15 chấm **quy trình**, không chấm trực tiếp file bundle đang chạy (xem mục 7 và 8). Mỗi hàng được chấm nằm ngoài mẫu theo mã
(mã khách) và theo thời gian (khối eval sau phần fit của fold).

## 2. Từ tập nguồn tới nhóm khóa

| Bước | Số | Mã |
|---|---|---|
| File trong `data/prices_ext` (`*_stock.parquet`, mỗi mã một file) | 86 | |
| − chỉ số | 1 | VNINDEX |
| − thuộc 31 mã host `UNIVERSE31` (16 trong 31 mã host có file ở đây; 15 mã host còn lại không có) | 16 | BCM BID BVH CTG GVR HDB NVL PLX POW SAB SHB SSB TPB VHM VIB VJC |
| − thuộc 7 mã của R14 (3 trong 7 có file ở đây) | 3 | KDH PNJ REE |
| **Ứng viên** | **66** | |
| − E1 (không phải `HSX` trong danh sách ngày 2026-11-30) | 0 | — |
| − E2 (giá bắt đầu từ 2024-01-01 trở đi) | 6 | DSE TAL TCX VCK VPL VPX |
| − E3 (bước giá > 7,2% từ 2024-09-01) | 2 | MCH SIP |
| − E4 (thiếu phiên từ 2024-09-01) | 4 | BSR GEE KOS PC1 |
| **Nhóm khóa `hose_fresh`** | **54** | ANV BAF BMP BSI BWE CII CMG CTD CTR CTS DBC DCM DGW DIG DPM DXG EIB EVF FRT FTS GEX GMD HAG HCM HDG HHV HSG HT1 KBC KDC LPB MSB NAB NKG NLG NT2 OCB PAN PDR PHR PVD PVT SBT SJS TCH VCG VCI VGC VHC VIX VND VPI VSC VTP |

Một mã trượt nhiều quy tắc được ghi ở quy tắc đầu tiên nó trượt (thứ tự E1 → E4). Số liệu từng mã: `lock/select_fresh.json`.

Ghi chú dữ liệu (chỉ giá, không số đo mô hình):
- Đồng bộ vào `data/rangecast/r15/staging` (nguồn ghi trong manifest: `tcbs`; `fetched_at` 2026-11-30T09:38:42Z). Lượt đầu lúc
  16:01 bị nhà cung cấp chặn hạn mức sau 20 mã; chạy lại theo đợt 8 mã từ 16:25 tới 16:39, không đợt nào lỗi. Giá tới
  2026-11-30; khi chấm, mã khách được đặt lên lịch host, nên mọi giá sau 2026-11-23 bị bỏ.
- `sync.py` loại các dòng sai thứ tự OHLC (`ohlc_order`); dòng bị loại tính là phiên thiếu. Phiên thiếu của 4 mã trượt E4:
  BSR 2025-01-07 → 2025-01-16 (8 phiên), GEE 2024-11-28, KOS 2026-01-13 và PC1 2026-01-16 (hai dòng cuối do `ohlc_order`).
- 8 mã được giữ có phiên thiếu trước 2024-09-01 (BSI CTR EVF HHV NAB PAN VND VTP; trong `manifest.json`, `quality`); nằm ngoài
  khoảng của E3–E4 và trước khối eval đầu tiên hơn 23 phiên.
- `load_inputs` đọc đúng 31 mã host và 54 mã khách, lịch 2021-01-04 → 2026-11-23, hash khớp. Bảng kiểm giá: `lock/audit.md`.
- Thư mục `guests/` chỉ gồm 54 file của nhóm khóa, chép từ `staging/` (mỗi `content_sha256` trùng bản đồng bộ).

**7 mã của R14 và `hose4` là hai tập khác nhau.** 7 mã của R14 = `GUEST_CANDIDATES` = DGC IDC KDH PNJ PVS REE SHS. R14 chia
thành `hose4` = DGC KDH PNJ REE (HOSE) và `hnx3` = IDC PVS SHS (HNX). Kết luận chính thức của R14: `hose4` FAIL ở K2 (h = 2),
`hnx3` không có kết luận. Ba mã KDH PNJ REE (thuộc `hose4`) có file trong tập nguồn và bị loại; DGC, IDC, PVS, SHS không có
file ở đây. R15 không chứa mã nào của R14.

Không mã nào trong 66 ứng viên từng được dùng để fit, chọn đặc trưng, chọn tham số hay chấm rangecast; `vn30_coverage_draft.md`
ghi chưa tính số đo nào trên `prices_ext`. Các mã này có thể đã được dùng trong nghiên cứu khác (mmf); điều đó không đổi việc
rangecast chưa thấy chúng.

### Quy tắc chọn (định trước, không dựa trên kết quả mô hình)

| Quy tắc | Nội dung |
|---|---|
| E1 | Sàn `HSX` trong danh sách niêm yết VCI ngày 2026-11-30 (`lock/listing_vci_2026-11-30.csv`) |
| E2 | Giá đóng cửa đầu tiên trong thư mục đồng bộ có trước 2024-01-01 |
| E3 | Từ 2024-09-01 tới phiên cuối của lịch host (2026-11-23): sau khi đặt lên lịch host, không có cặp giá liền kề nào chênh quá 7,2% |
| E4 | Cùng khoảng đó: không thiếu giá ở phiên nào của lịch host |

**E3–E4 là chọn hồi cứu, cho cả kỳ.** Chúng giữ lại những mã có dữ liệu sạch trong toàn bộ khoảng chấm, nhìn từ cuối kỳ.
Chúng **không** tương đương bộ lọc live, vốn quyết định từng ngày bằng dữ liệu đến ngày đó (`seam`, `har_window_incomplete`):
live vẫn phát dự báo cho một mã trong những ngày trước khi mã đó có bước giá bất thường, còn R15 bỏ hẳn mã đó. Kết quả R15 vì
vậy nói về mã HOSE có dữ liệu sạch cả kỳ, không nói về mọi mã live sẽ gặp.

Lý do chọn: một bước trên 7,2% trên HOSE là dấu hiệu mã còn ở sàn khác (HNX 10%, UPCoM 15%) hoặc dữ liệu đổi chuẩn điều chỉnh;
cả hai và phiên thiếu làm hàng không được phát, nên K3 theo mã sẽ trượt vì dữ liệu chứ không vì mô hình. 2024-09-01 là khoảng
35 phiên trước khối eval đầu tiên (fold D, sau 2024-10-21); cửa sổ `seam` là 23 phiên.

## 3. Giá trị khóa

| Mục | Giá trị |
|---|---|
| Snapshot 31 mã host (của R13) | `data/rangecast/r13/staging/snapshots/b5bbfdba2138566c` |
| `hosts_id` | `b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036` |
| Snapshot mã khách | `data/rangecast/r15/guests/snapshots/c7c6744aeac780cd` |
| `guests_id` | `c7c6744aeac780cd1dbe822e8589d73bde1da1cefeb17c274ec43770eda8a435` |
| `code_sha256` (combined, `r15.CODE_FILES`) | `72a6411cd837250eeae79f0e64ab159a7d6dde1cd3d7593ea96587c21531a48f` |
| Code | worktree `AI_Core-r15`, nhánh `r15-fresh`, commit `0c4c35d7c07f9f3b073d8b8e613654d529aa8a46` (code R14 sau bản vá ngưỡng, commit `bcae2c2`, + `r15.py`) |
| Tài liệu và tệp kế thừa | `data/rangecast/r15/lock/inherited_manifest.json`, SHA-256 `36d504e1bdcab7584b1887712f7eac380d28245c8398990861c09a36babc2f0a` (luật R13, R14, báo cáo R13, R14, chuẩn bị phát hành, spec dải giá, danh sách sàn, script chọn, kết quả chọn, lịch nghỉ, bundle live) |
| Thư viện | `data/rangecast/r15/lock/venv_freeze.txt`, `python_version.txt` |
| Thư mục kết quả | `data/rangecast/r15/runs` |

Lệnh chạy (một lần, sau chữ ký):

```
LIVE=/home/administrator/TLS/tuanhm@linux/AI_Core; WT="$LIVE-r15"; cd "$WT"
PYTHONPATH="$WT" "$LIVE/.venv/bin/python" -m ai_core.models.rangecast.r15 \
  --hosts "$LIVE/data/rangecast/r13/staging/snapshots/b5bbfdba2138566c" \
  --guests "$LIVE/data/rangecast/r15/guests/snapshots/c7c6744aeac780cd" \
  --out-root "$LIVE/data/rangecast/r15/runs" \
  --hosts-id b5bbfdba2138566cde279cf69c2abce0bda6cc05f3b2de64911d56bda4008036 \
  --guests-id c7c6744aeac780cd1dbe822e8589d73bde1da1cefeb17c274ec43770eda8a435 \
  --code-sha256 72a6411cd837250eeae79f0e64ab159a7d6dde1cd3d7593ea96587c21531a48f
```

## 4. Định nghĩa khóa

Mọi định nghĩa dưới đây là đúng những gì code khóa làm (`r13.py`, `r14.py`, `r15.py`, `rangecast.py`, `prices/labels.py`);
nếu chữ và code lệch nhau, đó là lỗi kỹ thuật, xử lý theo mục 6.

**Fold và mô hình.** Sáu fold D, E, Fb, A, B, C của R13 (`r13.folds()`):

| Fold | Khối eval (sau calib_end, tới hết eval_end) |
|---|---|
| D | 2024-10-21 → 2025-01-17 |
| E | 2025-01-17 → 2025-04-24 |
| Fb | 2025-04-24 → 2025-07-25 |
| A | 2026-01-23 → 2026-05-04 |
| B | 2026-05-04 → 2026-07-30 |
| C | 2026-07-30 → 2026-10-30 |

Mỗi fold: hồi quy tuyến tính `logrv` theo 14 đặc trưng (HAR + `*_mkt`) fit trên hàng dùng được của train + tune của 31 mã host;
σ = √exp(dự báo); hai phân vị z (0,10 và 0,90 của r/σ) lấy từ khối calib của 31 mã host. `*_mkt` là trung bình trên mã host;
mã khách đọc nó nhưng không góp vào. Không nhãn nào sau 2026-10-30 được đọc.

**Khóa hàng:** `(symbol, as_of_session, fold, h)`, h ∈ {2, 5}.

**Eligible** (cố định bởi lịch và giá, trước mọi bộ lọc phát): `as_of_session` thuộc khối eval của fold; mã đã có giá tại phiên
đó; nhãn có trạng thái `ok` (không có phiên thiếu giá trong [t, t+h], không có bước giá > 7,2% trong t+1..t+h, đã đủ h phiên);
phiên kết thúc nhãn không sau `eval_end`.

**Emitted:** eligible **và** bộ lọc phát của live cho mã đó tại t, chỉ dùng dữ liệu đến t, theo thứ tự: không `low_contributors`
(số mã host đủ đặc trưng HAR < 28), không `har_window_incomplete` (có đặc trưng không hữu hạn), không `seam` (bước giá > 7,2%
trong 23 phiên tới t).

**Scored:** emitted và `lo`, `hi`, `r`, pinball của cả hai mô hình đều hữu hạn. Hàng emitted mà không scored làm nhóm `INVALID`.

**Đơn vị.** r = ln(close(t+h) / close(t)) trên giá điều chỉnh. Dải là cận dưới/cận trên của log return:
lo = clip(min(z₀,−ε)·σ, h·ln 0,93, −ε), hi = clip(max(z₁,ε)·σ, ε, h·ln 1,07), ε = 1e−8. Dải đã chặn không phải giá trần/sàn
pháp lý của phiên tương lai.

**`naive20`:** σ = độ lệch chuẩn của 20 log return ngày tới t × √h; z từ calib của 31 mã host; cùng công thức chặn.

**Mẫu so sánh:** hai mô hình chấm trên **đúng cùng tập hàng scored**, cùng r, cùng cách chặn.

**K1, độ phủ:** tỷ lệ hàng scored có lo ≤ r ≤ hi, gộp mọi mã và fold của nhóm ở mỗi h; mỗi hàng trọng số 1.

**K2, pinball:** pinball một hàng = ρ₀,₁(r − lo) + ρ₀,₉(r − hi), ρ_τ(u) = max(τu, (τ−1)u), đơn vị log return.
d = pinball(rangecast) − pinball(naive20) theo hàng. Trung bình d theo phiên (trên các mã của nhóm, trong một fold), rồi
**trung bình các phiên, mỗi phiên trọng số 1** (fold nặng theo số phiên của nó).

**Bootstrap của K2.** Trong mỗi fold, điểm bắt đầu khối hợp lệ là vị trí mà 20 phiên liền nhau của lịch host đều có giá trị d.
Mỗi lượt: mỗi fold rút ⌈L/20⌉ điểm bắt đầu đều, có hoàn lại, ghép các khối 20 phiên, cắt còn đúng L phiên (L = số phiên của fold);
nối các fold, lấy trung bình. 2000 lượt, `numpy.random.default_rng(0)`, không vòng tròn; cận = `numpy.percentile` 2,5 và 97,5.
Fold có ít hơn 2 điểm bắt đầu hợp lệ → K2 không tính được. Phiên không nằm trong chuỗi 20 phiên nào vẫn vào trung bình nhưng
không bao giờ được rút (giới hạn đã biết của R14).

**K3, phát:** emitted / eligible ≥ 0,98 cho nhóm × h **và** cho từng mã × h.

## 5. Cổng và bảng quyết định

Nhóm duy nhất: `hose_fresh`. Cổng xét ở cả h = 2 và h = 5.

- **K0 (điều kiện chạy):** đặc trưng và quyết định phát của mọi mã host ở mọi phiên không đổi khi thêm mã khách; sai thì không
  chấm gì.
- **K1:** độ phủ trong **[0,77; 0,83]**.
- **K2:** cận trên 97,5 của trung bình d **< 0**.
- **K3:** như mục 4.

| Thứ tự | Điều kiện (điều kiện đầu tiên khớp thì dừng) | Kết quả |
|---|---|---|
| 1 | Một mã hoặc nhóm × h không có hàng eligible; khóa trùng; tập khóa không khớp theo khóa (bảng chấm so với tập eligible dựng riêng; tập scored so với tập emitted); hàng emitted có giá trị không hữu hạn | `INVALID` |
| 2 | K3 trượt ở nhóm × h hoặc mã × h nào | `FAIL` (K1, K2 vẫn ghi nếu tính được) |
| 3 | K3 đạt nhưng K1 hoặc K2 không tính được đúng giao thức | `INVALID` |
| 4 | K1, K2, K3 tính được | `PASS` nếu đạt cả ba, ngược lại `FAIL`, ghi cổng trượt |

**Sau chữ ký, K1, K2, K3, nhóm mã và bảng trên không đổi.** Không thêm hay bớt mã theo kết quả. Các bảng theo mã, theo fold,
hàng bị loại và độ rộng dải chỉ là **chẩn đoán**: không phải cổng ngầm, không dùng để nói "đạt ở nhóm con", không dùng để
chọn mã phát.

## 6. Chạy lại: theo việc đã tiếp cận số đo, không chỉ theo cờ

**Tiếp cận số đo** = bất kỳ ai thấy hoặc lấy được bất kỳ giá trị nào do mô hình sinh ra trên nhóm khóa: dải, độ phủ, pinball,
d, cận bootstrap, số hàng emitted/scored, `rows.parquet`, `result.json`, log hay thông báo lỗi chứa các giá trị đó, kể cả một
phần hay bản gỡ lỗi.

- **Trước chữ ký:** không ai tiếp cận số đo (xem đầu file).
- **Bộ chạy:** ghi `STARTED` trong thư mục lượt chạy trước khi tính bất cứ gì; bất kỳ thư mục nào có `STARTED` (dù có `SCORED`
  hay không) chặn mọi lượt sau. Code không có cách chạy lại.
- **Lỗi kỹ thuật sau `STARTED`, trước `SCORED`:** chỉ được chạy lại khi **cả ba** đúng: (a) chưa ai tiếp cận số đo: thư mục chỉ
  có `STARTED`, đầu ra console và log không chứa giá trị nào kể trên; (b) nguyên nhân sửa được mà không đổi dữ liệu, nhóm, tham
  số, cổng hay định nghĩa; (c) phụ lục cuối file này ghi lỗi gì, hash code mới, và chủ dự án duyệt bằng văn bản trước khi chạy.
  Thư mục cũ được chuyển sang `runs_aborted/`, không xóa.
- **Đã tiếp cận bất kỳ số đo nào, hoặc đã có `SCORED`:** không chạy lại dưới bất kỳ tên nào, kể cả khi lượt đó chưa được chấm
  điểm. Lượt không ra được kết luận thì R15 là `INVALID`.

## 7. Kết quả được dùng thế nào

- **PASS** cho phép chủ dự án **xem xét** phát hành có giám sát trong **đúng phạm vi đã kiểm**: quy trình v2, mã HOSE có dữ liệu
  sạch như E2–E4, giai đoạn 10/2024–10/2026. PASS:
  - **không** xác nhận trực tiếp file bundle live (bundle là cùng quy trình fit lại trên toàn bộ dữ liệu; cần kiểm tương ứng ở
    mục 8);
  - **không** thay thế bằng chứng kiểm tiến: phiên tương lai vẫn được đo, và lưới an toàn ở mục 8 là bắt buộc;
  - **không** phủ nhận R14: `hose4` vẫn FAIL ở K2 (h = 2). Mọi báo cáo dùng R15 phải ghi cả kết quả R14.
- **FAIL hoặc INVALID:** giữ nhãn thử nghiệm. Không chạy lại, không chọn mã điểm đẹp, không đổi cổng; báo cáo ghi kết quả âm.

## 8. Điều kiện trước khi bỏ nhãn (chỉ sau PASS; mỗi bước chủ dự án duyệt riêng)

1. **Tương ứng bundle – quy trình.** File live `data/rangecast/rangecast.joblib` trùng bundle ứng viên R13
   (SHA-256 `90918322d107d43e0408141bc9314c99100b630c57fcfe212dcf60236fd8ed7e`, ghi trong `inherited_manifest.json`); chạy lệnh
   `train` của code khóa R15 trên snapshot R13 ra cùng hệ số và phân vị (sai khác ≤ 1e−12); với một phiên cố định, code predict live và
   code R15 cho cùng dải trên 31 mã host. Ghi kết quả vào báo cáo R15.
2. **Giám sát và thu hồi hoạt động.** Đã cài, có test và diễn tập trên bản sao database:
   - mỗi phiên, khi có nhãn: độ phủ thực tế của dải đã phát trên web theo từng h, trên 20 phiên gốc gần nhất có nhãn (khi chưa
     đủ 20 thì dùng số phiên đã có, kiểm từ phiên thứ 5);
   - ở h nào độ phủ < 0,70 hoặc > 0,90: batch kế tiếp đẩy lại `experimental` và báo admin; quay lại cần chủ dự án duyệt;
   - diễn tập: một lần vi phạm giả lập làm batch kế tiếp về `experimental` và có cảnh báo; đường lùi `FORECAST_MODEL_VERSION`
     vẫn dùng được.
3. Chỉ khi 1 và 2 xong: chủ dự án duyệt đổi trạng thái trên live. Câu "không phải tư vấn đầu tư" giữ nguyên.

## 9. Hạn chế

- Cùng giai đoạn với vùng phát triển: không kiểm được chế độ thị trường mới (không có cú sốc kiểu 3/2020).
- Sàn được gán HOSE cho cả khối eval theo E1–E3; lịch sử chuyển sàn chưa xác minh bằng văn bản. Mã từng ở sàn khác mà không có
  bước giá > 7,2% vẫn ở trong nhóm, với biên 7%.
- E3–E4 chọn hồi cứu (mục 2): kết quả nói về mã có dữ liệu sạch cả kỳ.
- PASS gộp không có nghĩa từng mã đều đạt.
- R14 (`hose4`, cùng thiết kế, 4 mã): độ phủ 0,774 (h = 2), 0,761 (h = 5); K2 trượt ở h = 2. Thông tin này đã biết trước khi
  khóa R15; nó là lý do K1 không được nới.

## 10. Chữ ký của chủ dự án

Ghi nhận: 15:52 (+07) ngày 2026-11-30 chủ dự án nhắn "Tôi kí" khi bản 1 còn chỗ trống; sau đó chủ dự án xác nhận đó là duyệt
hướng kiểm định, không phải chữ ký, và yêu cầu 8 điểm đã đưa vào bản 2.

- Câu ký (nguyên văn): "Tôi ký R15 bản 2, SHA a015852672f88675360ad131ecb739315636058753fdd55c74090fc79e0bc289"
- Giờ ký: 2026-11-30 16:55 (+07), theo giờ máy khi nhận tin nhắn trong phiên làm việc.
- SHA-256 của bản được ký (trước khi ghi mục chữ ký này): `a015852672f88675360ad131ecb739315636058753fdd55c74090fc79e0bc289`
  (commit `3164559`), đã đối chiếu với file trước khi ghi. Sau đó chỉ sửa dòng trạng thái và mục chữ ký này.

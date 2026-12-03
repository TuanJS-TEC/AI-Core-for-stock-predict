# R16: mức giá 20% / 50% / 80% của rangecast

**Kết quả: PASS** theo luật đã ký (gộp 6 fold, cả 6 ô lệch không quá 3 điểm).
**Nhưng trong từng fold (một quý) thì 30/36 ô lệch quá 3 điểm, lớn nhất 14,3 điểm.** PASS chỉ có nghĩa đúng *trung bình* qua nhiều
giai đoạn; **không** có nghĩa đúng ở từng giai đoạn thị trường. Đây là kết quả trên vùng phát triển, không phải xác nhận độc lập.

| Mục | Giá trị |
|---|---|
| `run_id` | `20261203T035132Z-b5bbfdba` |
| Chấm lúc | 2026-12-03T03:51:32+00:00 (UTC) |
| Luật | `rangelevels_preregistration.md` (đã ký) |
| Code | commit `f447899`, `code_sha256` `c749e87b29b1772f93a8b46bab10e9df99a3a1baa62ca8adab9e52d798bea000` |
| Kết quả gốc | `data/rangecast/levels_r16/runs/20261203T035132Z-b5bbfdba/result.json` |

Đã chạy một lần; file `SCORED` chặn lần chạy sau.

## Gộp 6 fold (cổng)

|      h |      p |          n |   realized |   lech_diem |
|-------:|-------:|-----------:|-----------:|------------:|
|      2 | 0.2000 |      11346 |     0.1901 |     -0.9889 |
|      2 | 0.5000 |      11346 |     0.5116 |      1.1634 |
|      2 | 0.8000 |      11346 |     0.7957 |     -0.4301 |
|      5 | 0.2000 |      10788 |     0.1887 |     -1.1272 |
|      5 | 0.5000 |      10788 |     0.4949 |     -0.5098 |
|      5 | 0.8000 |      10788 |     0.7912 |     -0.8843 |

## Từng fold (mô tả, không phải cổng)

`mean_r` = log-return trung bình của giá đóng cửa sau h phiên trong fold (dương: thị trường tăng). `lệch` = thực tế − mức, tính bằng
điểm phần trăm: âm nghĩa là ít phiên đóng cửa dưới mức hơn đã nói. `z50` = vị trí mức 50% so với giá đóng cửa (0 = bằng).

|   h | fold   |    n |   mean_r % |    z50 |   lệch 20% |   lệch 50% |   lệch 80% |
|----:|:-------|-----:|-----------:|-------:|-----------:|-----------:|-----------:|
|   2 | D      | 1891 |     -0.109 |  0.000 |      5.754 |      6.214 |      3.131 |
|   2 | E      | 1891 |     -0.043 |  0.000 |     -0.645 |      2.247 |     -8.715 |
|   2 | Fb     | 1891 |      0.728 |  0.000 |    -10.481 |     -7.641 |     -2.052 |
|   2 | A      | 1891 |     -0.151 |  0.075 |      1.470 |      4.839 |      4.241 |
|   2 | B      | 1891 |     -0.370 | -0.079 |      2.158 |      4.680 |      4.453 |
|   2 | C      | 1891 |      0.003 | -0.262 |     -4.188 |     -3.358 |     -3.638 |
|   5 | D      | 1798 |     -0.255 |  0.116 |      5.695 |     10.957 |      7.264 |
|   5 | E      | 1798 |     -0.192 | -0.127 |     -0.478 |     -6.674 |    -10.478 |
|   5 | Fb     | 1798 |      1.779 |  0.057 |    -14.049 |    -14.294 |     -7.586 |
|   5 | A      | 1798 |     -0.399 |  0.101 |      7.364 |      6.174 |      4.260 |
|   5 | B      | 1798 |     -1.091 | -0.069 |      3.081 |      9.733 |      8.320 |
|   5 | C      | 1798 |      0.010 | -0.328 |     -8.376 |     -8.954 |     -7.086 |

|   h |   p |   lệch tuyệt đối lớn nhất (điểm) |
|----:|----:|---------------------------------:|
|   2 | 0.2 |                             10.5 |
|   2 | 0.5 |                              7.6 |
|   2 | 0.8 |                              8.7 |
|   5 | 0.2 |                             14.0 |
|   5 | 0.5 |                             14.3 |
|   5 | 0.8 |                             10.5 |

## Đọc kết quả

- **Bù trừ giữa các fold là thật.** Fold Fb (thị trường tăng mạnh nhất, `mean_r` h=5 +1,78%) có số phiên đóng cửa dưới các mức ít
  hơn đã nói 2–14 điểm; các fold D, A, B (giảm) nhiều hơn đã nói. Cộng lại gần đúng.
- **Nhưng lệch không chỉ theo thị trường lên/xuống trong fold:** fold C gần đi ngang (`mean_r` ≈ 0) vẫn lệch âm 3–9 điểm, fold E
  giảm nhẹ vẫn lệch âm ở mức 80%. Phân vị lấy từ khối trước đó cũng là một nguồn lệch.
- **Mức 50% không nằm cố định ở một phía của giá đóng cửa:** qua 12 ô (h × fold), `z50` khi âm, khi bằng 0, khi dương. Việc ngày
  2026-12-03 mức 50% của bundle live thấp hơn giá đóng cửa là đặc điểm của khối calib hiện tại.
- **`z50 = 0` (h=2, fold D, E, Fb) nghĩa là mức 50% đúng bằng giá đóng cửa**, do nhiều phiên giá không đổi. Khi mức nằm đúng chỗ
  dồn đó, tỷ lệ "bằng hoặc thấp hơn" trên chính khối calib đã không dưới 50% và có thể cao hơn hẳn. Bundle live ngày 2026-12-03
  có `z50` khác 0 (T+2 −0,21, T+5 −0,19).
- Mức 20% và 80% nói "về lâu dài", không nói gì chắc cho một quý cụ thể. Giao diện phải ghi như vậy.

## Hạn chế

- Calib của fold dài 63 phiên, của bundle live dài 126 phiên: R16 kiểm cách làm, không kiểm đúng bộ số đang live.
- Sáu fold đã xem nhiều lần: vùng phát triển, không phải xác nhận độc lập.
- Đầu vào từ 2021, không có 3/2020. Không tính khoảng tin cậy; hàng cùng phiên và phiên liền nhau tương quan mạnh.
- PASS cho phép làm Task 3–4 (sinh `levels.json`, đẩy cột sang web). **Chưa** cho phép bật trên live.

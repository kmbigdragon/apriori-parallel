# Kết quả đo

Mỗi lần chạy `scripts/run_benchmark.py` tạo một file `bench_<ngày>_<giờ>.csv` (đổi tên được
bằng `-o`, ví dụ `results/minh_i7-11800H.csv`). Commit các file CSV dùng trong báo cáo để kết
quả có thể tái tạo.

Mỗi dòng là **một lần chạy**:

| Cột | Ý nghĩa |
|---|---|
| `dataset`, `min_support` | Bộ dữ liệu và ngưỡng support tương đối |
| `algorithm`, `threads`, `schedule` | Chiến lược (`seq`, `cd`, `dd`, `atomic`), số luồng, kiểu schedule |
| `repeat` | Lần lặp thứ mấy |
| `time_total` | Thời gian khai phá (giây), **không** gồm đọc file; dùng để tính speedup |
| `time_preprocess` | Chọn item phổ biến và mã hoá lại giao dịch |
| `time_gen` | Tổng thời gian sinh ứng viên + dựng trie qua mọi k |
| `time_count` | Tổng thời gian đếm support + lọc `L_k` qua mọi k (gồm cả pass 1) |
| `time_load` | Đọc file |
| `transactions`, `frequent_itemsets`, `max_k` | Để kiểm tra mọi chiến lược cho cùng kết quả |
| `cpu`, `logical_cpus` | Máy đo |

`scripts/plot_results.py` lấy trung vị theo các lần lặp, tính speedup
`S_p = T_seq / T_p` và efficiency `E_p = S_p / p`, rồi ghi `<tên>_summary.csv` cạnh file CSV
và các hình vào `documents/report/figures/`.

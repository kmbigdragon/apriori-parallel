# Kết quả đo

| File | Máy | Ghi chú |
|---|---|---|
| `bench_35runs.csv` | M1 — Intel Core i5-6300U, Fedora Linux | 35 lần lặp mỗi cấu hình |
| `bench_20261130_015810.csv` | M2 — AMD Ryzen 7 8840HS, Windows 11 | 35 lần lặp mỗi cấu hình |
| `bench_x35.csv` | M3 — Intel Core i7-11800H, Windows 11 | 35 lần lặp mỗi cấu hình |
| `all_3-45_run/consummer/run_*/*.csv` | M4 — AMD Ryzen 5 7235HS, Windows 11 | 43 lô × 3 lần lặp |
| `machines_summary.csv` | Cả 4 máy | Sinh bởi `scripts/compare_machines.py` |
| `summary_4_machines.md` | Cả 4 máy | Bảng tổng hợp và phân tích kết quả |

Các file `bench_*.csv` do `scripts/run_benchmark.py` sinh ra. Mỗi dòng là **một lần chạy**:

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

Speedup được tính trên trung vị qua các lần lặp: `S_p = T_seq / T_p`, efficiency
`E_p = S_p / p`.

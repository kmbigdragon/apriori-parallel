# Dữ liệu

## Định dạng

Định dạng FIMI: mỗi dòng là một giao dịch, các item là số nguyên không âm cách nhau bởi dấu
cách hoặc tab. Dòng trống bị bỏ qua; item lặp lại trong một dòng được tính một lần.

```
1 3 4
2 3 5
1 2 3 5
2 5
```

## `sample/` — dữ liệu nhỏ (được commit)

| File | Mô tả |
|---|---|
| `agrawal94.dat` | CSDL 4 giao dịch trong ví dụ của Agrawal & Srikant (1994). Với `minsup = 2` thu được 9 tập phổ biến, lớn nhất là `{2, 3, 5}`. Dùng trong test và để chạy tay trong báo cáo. |

```bash
build/bin/apriori -i data/sample/agrawal94.dat -c 2 -a seq -o -
```

## `raw/` — dữ liệu benchmark (không commit)

Tải từ [FIMI Repository](https://fimi.uantwerpen.be/data/) bằng:

```bash
python scripts/download_datasets.py          # chess, mushroom, accidents, retail, T10I4D100K, T40I10D100K, kosarak
python scripts/download_datasets.py --all    # thêm connect, pumsb
```

| Bộ dữ liệu | Số giao dịch | Số item | Độ dài TB | Độ dài max | Mật độ | Loại |
|---|---:|---:|---:|---:|---:|---|
| chess | 3 196 | 75 | 37,0 | 37 | 49,3% | dày |
| mushroom | 8 124 | 119 | 23,0 | 23 | 19,3% | dày |
| connect | 67 557 | 129 | 43,0 | 43 | 33,3% | dày |
| pumsb | 49 046 | 2 113 | 74,0 | 74 | 3,5% | dày |
| accidents | 340 183 | 468 | 33,8 | 51 | 7,2% | dày |
| retail | 88 162 | 16 470 | 10,3 | 76 | 0,06% | thưa |
| T10I4D100K | 100 000 | 870 | 10,1 | 29 | 1,2% | thưa, tổng hợp (IBM) |
| T40I10D100K | 100 000 | 942 | 39,6 | 77 | 4,2% | thưa, tổng hợp (IBM) |
| kosarak | 990 002 | 41 270 | 8,1 | 2 497 | 0,02% | thưa, lớn |

Mật độ = độ dài trung bình / số item.

### Ngưỡng support gợi ý

Thời gian chạy tuần tự trên i7-11800H; đây là các mức mặc định của `run_benchmark.py`.

| Bộ dữ liệu | minsup | Số tập phổ biến | k lớn nhất | Thời gian tuần tự |
|---|---:|---:|---:|---:|
| chess | 0.6 | 254 944 | 15 | ~3,6 s |
| mushroom | 0.1 | 574 431 | 17 | ~4,7 s |
| accidents | 0.5 | 8 057 | 10 | ~14,7 s |
| T40I10D100K | 0.01 | 65 236 | 13 | ~3,9 s |
| kosarak | 0.002 | 39 464 | 13 | ~2,1 s |

minsup càng nhỏ thì càng nhiều ứng viên và thời gian tăng rất nhanh; hãy tăng dần từ mức cao.

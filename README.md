# Song song hoá thuật toán Apriori khai phá tập phổ biến với OpenMP

> *Parallelizing the Apriori Algorithm for Frequent Itemset Mining using OpenMP*
>
> Bài tập lớn học phần **Tính toán song song** — Khoa Toán – Cơ – Tin học,
> Trường Đại học Khoa học Tự nhiên, ĐHQG Hà Nội.

## Thành viên

| Họ và tên | Vai trò |
|---|---|
| Trần Đăng Quang Minh | Trưởng nhóm |
| Nguyễn Thị Thanh Mai | Thành viên |
| Nguyễn Xuân Nam | Thành viên |
| Nguyễn Thị Hiền Trang | Thành viên |

## Cấu trúc thư mục

```
project/
├── README.md               Tài liệu này
├── CMakeLists.txt          Cấu hình build (CMake)
├── .clang-format           Quy ước định dạng code C++ chung của nhóm
├── .gitignore, .gitattributes
│
├── src/                    Mã nguồn C++17 + OpenMP
│   ├── main.cpp              Giao diện dòng lệnh: đọc tham số, in kết quả
│   ├── apriori.hpp/.cpp      Điều phối thuật toán: pass 1, mã hoá lại item, vòng lặp theo k
│   ├── candidate_gen.*       Sinh ứng viên apriori-gen (join + prune), có song song hoá
│   ├── trie.*                Cây tiền tố chứa C_k để đếm support
│   ├── counting.*            Các chiến lược đếm support: seq, cd, dd, atomic
│   ├── dataset.*             Đọc dữ liệu định dạng FIMI, lưu dạng CSR
│   ├── timer.hpp             Đồng hồ độ phân giải cao
│   └── types.hpp             Kiểu dữ liệu dùng chung
├── tests/                  Kiểm thử tính đúng (so với brute force)
├── data/
│   ├── sample/               Dữ liệu nhỏ dùng cho test (được commit)
│   └── raw/                  Bộ dữ liệu benchmark (tải bằng script, KHÔNG commit)
├── scripts/                Python: tải dữ liệu, chạy benchmark, vẽ biểu đồ
├── results/                File CSV kết quả đo (được commit, dùng cho báo cáo)
├── documents/
│   ├── assets/               Logo dùng chung cho báo cáo và slide
│   ├── report/               Báo cáo LaTeX: main.tex, sections/, figures/, references.bib
│   └── slides/               Slide thuyết trình (Beamer)
└── build/                  Thư mục build do CMake tạo (KHÔNG commit)
```

Nguyên tắc: **code** ở `src/` và `tests/`, **dữ liệu** ở `data/`, **công cụ đo** ở `scripts/`,
**số liệu đo** ở `results/`, **văn bản** ở `documents/`. Hình trong báo cáo được sinh
tự động từ `results/` vào `documents/report/figures/`, không vẽ tay.

## Bắt đầu nhanh

```bash
# 1. Build
cmake -S . -B build -G "MinGW Makefiles"   # Windows + MSYS2; trên Linux/macOS bỏ phần -G
cmake --build build -j

# 2. Kiểm thử tính đúng (so sánh mọi chiến lược với brute force)
ctest --test-dir build --output-on-failure   # CMake < 3.20: cd build && ctest

# 3. Tải dữ liệu benchmark về data/raw/
python -m pip install -r scripts/requirements.txt
python scripts/download_datasets.py

# 4. Chạy
build/bin/apriori -i data/raw/chess.dat -s 0.8 -a cd -t 8
```

## Yêu cầu

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Trình biên dịch C++17 có OpenMP ≥ 3.0 | GCC ≥ 9 | Windows: GCC của [MSYS2](https://www.msys2.org/) (UCRT64). macOS: `brew install gcc` rồi thêm `-DCMAKE_CXX_COMPILER=g++-NN` (NN là phiên bản đã cài) (AppleClang không có OpenMP). MSVC chỉ có OpenMP 2.0 nên không khuyến khích. |
| CMake | ≥ 3.16 | |
| Python | ≥ 3.9 | `pandas`, `matplotlib` cho script benchmark và vẽ hình |
| LaTeX | TeX Live / MiKTeX | `pdflatex` + `bibtex`, gói `vntex` cho tiếng Việt (Overleaf cũng được) |

Trên Windows, khi chạy `apriori.exe` ngoài terminal MSYS2, thư mục `C:\msys64\ucrt64\bin`
phải có trong `PATH` (để tìm `libgomp-1.dll`).

## Cách dùng chương trình

```
apriori -i FILE (-s FRACTION | -c COUNT) [-a seq|cd|dd|atomic] [-t N]
        [--schedule KIND[,CHUNK]] [-k MAXK] [-o OUT] [--json]
```

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `-i FILE` | File giao dịch định dạng FIMI: mỗi dòng một giao dịch, các item là số nguyên cách nhau bởi dấu cách |
| `-s X` | Ngưỡng support tương đối, `0 < X ≤ 1` (ví dụ `0.8` = 80% số giao dịch) |
| `-c N` | Ngưỡng support tuyệt đối (số giao dịch) |
| `-a NAME` | Chiến lược: `seq`, `cd` (mặc định), `dd`, `atomic` (xem bên dưới) |
| `-t N` | Số luồng OpenMP (mặc định: tất cả) |
| `--schedule S` | Kiểu chia vòng lặp qua giao dịch cho `cd`/`atomic`: `static`, `dynamic`, `guided`, có thể kèm `,chunk`. Mặc định `dynamic,64`, hoặc lấy từ biến môi trường `OMP_SCHEDULE` |
| `-k K` | Chỉ tìm tập phổ biến có tối đa K phần tử |
| `-o FILE` | Ghi các tập phổ biến ra file (`-` = màn hình), mỗi dòng: `item item ... (support)` |
| `--json` | In thống kê dạng JSON một dòng (script benchmark dùng chế độ này) |

Ví dụ (CPU i7-11800H):

```
$ build/bin/apriori -i data/raw/chess.dat -s 0.8 -a cd -t 8
Apriori (OpenMP): algorithm cd, 8 thread(s), schedule dynamic,64
Dataset      : data/raw/chess.dat
Transactions : 3196, distinct items: 75
Min support  : 0.8 -> 2557 transactions

   k        |C_k|        |L_k|    gen (s)  count (s)
   1           75           19     0.0000     0.0016
   2          171          141     0.0002     0.0004
   ...
  10            4            4     0.0002     0.0003
  11            0            0     0.0002     0.0000

Frequent itemsets: 8227
Time (s)     : load 0.0015 | preprocess 0.0004 | mining total 0.0249
```

`mining total` là thời gian dùng để tính speedup; nó **không** gồm thời gian đọc file (`load`).

## Thuật toán và các chiến lược song song

Mỗi vòng lặp k của Apriori gồm: sinh ứng viên `C_k` từ `L_{k-1}` (join + prune), dựng trie
chứa `C_k`, quét cơ sở dữ liệu để đếm support, rồi lọc ra `L_k`. Bước **đếm support** chiếm
khoảng 95% thời gian, nên các chiến lược khác nhau ở bước này
(dựa trên Agrawal & Shafer [3], chuyển sang bộ nhớ dùng chung):

| `-a` | Tên | Chia công việc | Mảng đếm | Đồng bộ | Bộ nhớ phụ |
|---|---|---|---|---|---|
| `seq` | Tuần tự | — | một mảng | — | — |
| `cd` | Count Distribution | giao dịch | mỗi luồng một mảng riêng, cộng dồn song song ở cuối | không có khi đếm | `p` mảng đếm |
| `dd` | Data Distribution | ứng viên (theo cây con của trie) | dùng chung, mỗi luồng ghi một vùng riêng | không cần | không |
| `atomic` | Đếm chung | giao dịch | dùng chung | `#pragma omp atomic` mỗi lần tăng | không |

Các phần khác cũng được song song hoá: đếm item ở pass 1 (kiểu CD), mã hoá lại giao dịch, sinh
ứng viên (chia động theo khối nhỏ, mỗi khối một buffer riêng rồi ghép theo thứ tự để giữ `C_k`
được sắp xếp). Phần còn **tuần tự** (dựng trie, lọc `L_k`, prefix sum) là phần Amdahl cần
phân tích trong báo cáo.

Một số chi tiết cài đặt đáng chú ý (nên đưa vào báo cáo):

- Item được mã hoá lại thành `0..|L1|-1` theo support **tăng dần**; giao dịch lưu dạng CSR.
- Trie lưu phẳng theo từng mức; duyệt giao dịch bằng cách trộn (merge) với danh sách con đã
  sắp xếp, kết hợp tìm kiếm galloping.
- Tránh *false sharing*: mảng đếm riêng do chính luồng đó cấp phát; khi sinh ứng viên, mỗi khối
  chỉ ghi vào vector dùng chung một lần.
- Trên MinGW, `omp_get_wtime()` chỉ có độ phân giải 1 ms, nên chương trình đo thời gian bằng
  `std::chrono::steady_clock` (xem `src/timer.hpp`).

## Thực nghiệm

```bash
# Chạy thử nhanh toàn bộ quy trình (~1 phút)
python scripts/run_benchmark.py --quick

# Thí nghiệm đầy đủ: 5 bộ dữ liệu x 4 chiến lược x {1,2,4,8,16} luồng x 3 lần lặp
python scripts/run_benchmark.py            # -> results/bench_<ngày>_<giờ>.csv

# Tuỳ chỉnh
python scripts/run_benchmark.py -d chess:0.6 accidents:0.5 -a seq cd -t 1 2 4 8 -r 5

# Vẽ hình speedup/efficiency vào documents/report/figures/ và tạo bảng tóm tắt
python scripts/plot_results.py results/bench_<ngày>_<giờ>.csv
```

Mẹo để số đo ổn định: cắm sạc và để chế độ *Best performance*, tắt các ứng dụng nặng, chạy
ít nhất 3 lần (script lấy trung vị). Nếu số luồng vượt số nhân vật lý (hyper-threading),
hãy ghi chú điều này khi phân tích kết quả.

Các thí nghiệm gợi ý cho báo cáo: so sánh 3 chiến lược; ảnh hưởng của `--schedule`;
ảnh hưởng của `minsup` lên speedup; dữ liệu dày (chess, accidents) và thưa (T40I10D100K,
kosarak); tỉ lệ thời gian sinh ứng viên / đếm (cột `time_gen`, `time_count` trong CSV).

## Báo cáo và slide

```bash
cd documents/report && latexmk -pdf main.tex     # -> main.pdf
cd documents/slides && latexmk -pdf main.tex
```

Mỗi chương là một file trong `documents/report/sections/`, nên các thành viên có thể viết song
song mà ít bị xung đột khi merge. Mỗi file có sẵn phần gợi ý nội dung trong comment và các chỗ
cần viết được đánh dấu `\todo{...}` (hiện chữ đỏ trong PDF).

## Kế hoạch công việc (đề xuất)

| # | Hạng mục | Thư mục | Phụ trách |
|---|---|---|---|
| 1 | Đọc hiểu, hoàn thiện và tối ưu cài đặt (ví dụ: cắt tỉa giao dịch theo từng mức, dựng trie song song) | `src/`, `tests/` | |
| 2 | Chạy thực nghiệm trên ít nhất 2 máy, thí nghiệm `schedule` và `minsup` | `scripts/`, `results/` | |
| 3 | Báo cáo chương 1–2: giới thiệu, cơ sở lý thuyết, ví dụ chạy tay | `documents/report/sections/01,02` | |
| 4 | Báo cáo chương 3–4: phân tích song song hoá, cài đặt OpenMP | `documents/report/sections/03,04` | |
| 5 | Báo cáo chương 5–6: thực nghiệm, thảo luận, kết luận | `documents/report/sections/05,06` | |
| 6 | Slide thuyết trình | `documents/slides/` | |

## Quy ước làm việc nhóm

- Nhánh `main` luôn build được và qua test. Mỗi người làm trên nhánh riêng
  (ví dụ `minh/parallel-trie`, `mai/report-ch2`) rồi tạo pull request.
- Trước khi push code: `cmake --build build && ctest --test-dir build`.
- Định dạng code theo `.clang-format` (VS Code: Shift+Alt+F).
- Không commit: `build/`, `data/raw/`, file PDF biên dịch, file phụ của LaTeX (đã có trong
  `.gitignore`). Có commit: CSV trong `results/` và hình trong `documents/report/figures/`
  dùng cho báo cáo.
- Ghi kết quả của mỗi máy vào một file CSV riêng; cột `cpu` trong CSV cho biết máy nào.

## Tài liệu tham khảo

1. R. Agrawal, T. Imieliński, A. Swami, "Mining association rules between sets of items in
   large databases," *ACM SIGMOD*, 1993.
2. R. Agrawal, R. Srikant, "Fast algorithms for mining association rules," *Proc. 20th VLDB*, 1994.
3. R. Agrawal, J. C. Shafer, "Parallel mining of association rules," *IEEE TKDE*, 8(6),
   pp. 962–969, 1996.
4. C. Borgelt, "Efficient implementations of Apriori and Eclat," *FIMI'03 Workshop*, 2003.
5. B. Goethals, M. J. Zaki, *Frequent Itemset Mining Dataset Repository*,
   <https://fimi.uantwerpen.be/data/>.

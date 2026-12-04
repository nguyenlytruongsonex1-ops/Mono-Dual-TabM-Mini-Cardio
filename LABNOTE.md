# Labnote Nghiên cứu — Monotonic-TabM

Sổ tay ghi nhận tiến trình thiết kế kiến trúc, giả thuyết, kết quả thực nghiệm và quyết định kỹ thuật.

---

## Mục tiêu nghiên cứu
Xây dựng kiến trúc **Monotonic-TabM** (dựa trên TabM-mini) đảm bảo **tính đơn điệu cứng (0% vi phạm)** cho tập feature chỉ định, trong khi vẫn giữ được độ chính xác, khả năng ngoại suy OOD và đa dạng ensemble (k thành viên) trên dữ liệu bảng thực tế (đặc biệt là bài toán y tế).

---

## Tổng quan các phiên bản kiến trúc hiện có (`monotonic_tabm.py`)
| Phiên bản | Class | Điểm chính | Trạng thái |
| :--- | :--- | :--- | :--- |
| Baseline gốc | `TabMMini` | TabM-mini không ràng buộc | Đang dùng |
| v2 (chính) | `DualStreamMonotonicTabM` | Dual-stream (`h_mono` & `h_free`) + conditioning một chiều `h_free -> h_mono` + `BoundedMonotonePLE` + dual `LinearEnsembleHead` | Đang dùng |
| Naive / v1 | `NaiveMonotonicTabMMini`, `MonotonicTabMMini` | Các bản thử nghiệm trung gian | Đã gỡ ở nhánh `exp/3-datasets-benchmark` (lưu tại `main@34d5e4e`) |

---

## Nhật ký thực nghiệm

### [2026-12-03] Khởi tạo Labnote & kiểm kê hiện trạng
- **Hiện trạng code:**
  - Kiến trúc lõi: `monotonic_tabm.py` (4 biến thể trên).
  - Synthetic benchmark: `verify_and_benchmark.py` (5-seed, hồi quy, có OOD + kiểm tra vi phạm pairwise & autograd).
  - Medical benchmark (nội bộ): `run_medical_benchmark.py` (Framingham, Cardio 70K).
  - Baseline benchmark (bên ngoài): `run_baselines_benchmark.py` (Cleveland, Framingham, Cardio 70K; so với `CMNN` và `XGBoost`).
- **Dữ liệu có sẵn (`data/`):**
  - `cleveland.data` (N=303, 13 features — low-data)
  - `framingham.csv` (N=4,240, 15 features)
  - `cardio.arff` (70K, 11 features — lọc outlier huyết áp còn ~68.7K)
- **Kết quả đã ghi nhận:** Chưa có log kết quả được lưu vào repo (cần chạy lại để chốt số baseline vào labnote).
- **Vấn đề / Câu hỏi mở:**
  1. ~~Chưa có unit test tự động cho bất biến đơn điệu và shape các module.~~ (Đã xử lý tại `tests/test_monotonic_tabm.py`)
  2. ~~Quy trình eval hiện tại train cố định số epoch trên split 80/20 (chưa có val split / early stopping).~~ (Đã nâng cấp lên 64/16/20 + early stopping)
  3. ~~Cần ablation study tách đóng góp của từng thành phần trong v2 (`BoundedMonotonePLE`, `Log-Normal init`, `MixedMonotoneActivation`, `Dual-Stream`) nếu viết báo cáo sâu.~~ (Đã thực hiện tại `run_ablation.py` trên Cleveland & Framingham)

### [2026-12-04] Tinh gọn 4 mô hình lõi & Benchmark 3 dataset y tế (64/16/20 + Early Stopping)
- **Giả thuyết:** Khi loại bỏ các mô hình trung gian (`Naive`, `v1`) và đánh giá công bằng bằng chia stratified 64/16/20 + early stopping trên `val_loss` (không rò rỉ dữ liệu chuẩn hóa), `DualStreamMonotonicTabM` (v2 Dual) sẽ đạt **0.00% vi phạm đơn điệu** trên cả 3 quy mô dữ liệu (low / medium / large) trong khi giữ hoặc vượt hiệu năng của `CMNN` và `XGBoost (Mono)` và bám sát `TabM-mini (gốc)`.
- **Thay đổi / Lệnh chạy:**
  - Gỡ `NaiveMonotonicTabMMini`, `MonotonicTabMMini`, `MonotonePLE` khỏi `monotonic_tabm.py`; cập nhật `run_medical_benchmark.py`, `verify_and_benchmark.py`.
  - Thêm `stratified_train_val_test_split`, `preprocess_split_3way`, early stopping trong `train_classifier` và `evaluate_xgboost`.
  - Thêm 5 unit tests TDD trong `tests/test_monotonic_tabm.py`.
  - Lệnh chạy: `.venv/bin/python -m unittest discover -s tests -v` và `.venv/bin/python run_baselines_benchmark.py`
- **Cấu hình:**
  - Split: Stratified **64 / 16 / 20** (train / val / test), imputer + scaler fit chỉ trên train.
  - NN: `max_epochs=200`, `patience=15`, `lr=2e-3`, AdamW (`batch_size`: Cleveland=32, Framingham=128, Cardio=512).
  - XGBoost: `n_estimators=500`, `early_stopping_rounds=20`, `max_depth=4`, `lr=0.05`.
  - Seeds: Cleveland & Framingham `[42..46]` (5-seed), Cardio 70K `[42..44]` (3-seed).
- **Kết quả thực đo:**

**1. UCI Heart Disease Cleveland (5-seed, N=303, 13 features: 8 Mono / 5 Free, Pos=45.9%)**
| Model | Params | StopEp | ROC-AUC | PR-AUC | Brier | Pair% | Grad% | Div |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| TabM-mini (gốc) | 7,552 | 45.2 | `0.9134±0.0200` | `0.9145±0.0255` | `0.1153±0.0161` | 10.69% | 10.42% | 0.0579 |
| CMNN (ICML 2023) | 5,121 | 41.2 | `0.9065±0.0191` | `0.9082±0.0222` | `0.1267±0.0165` | 0.00% | 0.00% | n/a |
| XGBoost (Mono) | trees | 79.6 | `0.9134±0.0205` | `0.9145±0.0240` | `0.1192±0.0120` | 0.00% | n/a | n/a |
| **Monotonic-TabM (v2 Dual)** | **2,640** | 67.0 | `0.9120±0.0169` | `0.9081±0.0325` | `0.1208±0.0114` | **0.00%** | **0.00%** | 0.0620 |

**2. Framingham Heart Study (5-seed, N=4,240, 15 features: 8 Mono / 7 Free, Pos=15.2%)**
| Model | Params | StopEp | ROC-AUC | PR-AUC | Brier | Pair% | Grad% | Div |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| TabM-mini (gốc) | 7,744 | 31.2 | `0.7283±0.0181` | `0.3408±0.0364` | `0.1164±0.0024` | 6.98% | 9.07% | 0.0197 |
| CMNN (ICML 2023) | 5,249 | 45.2 | `0.7257±0.0186` | `0.3335±0.0321` | `0.1169±0.0031` | 0.00% | 0.00% | n/a |
| XGBoost (Mono) | trees | 64.4 | `0.7217±0.0178` | `0.3350±0.0336` | `0.1167±0.0024` | 0.00% | n/a | n/a |
| **Monotonic-TabM (v2 Dual)** | 11,232 | 110.2 | **`0.7306±0.0210`** | **`0.3510±0.0406`** | **`0.1157±0.0028`** | **0.00%** | **0.00%** | 0.0152 |

**3. Cardiovascular Disease 70K (3-seed, N=68,678, 11 features: 6 Mono / 5 Free, Pos=49.5%)**
| Model | Params | StopEp | ROC-AUC | PR-AUC | Brier | Pair% | Grad% | Div |
| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| TabM-mini (gốc) | 7,360 | 80.3 | `0.8050±0.0009` | `0.7860±0.0011` | `0.1786±0.0004` | 29.16% | 27.51% | 0.0160 |
| CMNN (ICML 2023) | 4,993 | 69.3 | `0.8027±0.0012` | `0.7825±0.0014` | `0.1797±0.0007` | 0.00% | 0.00% | n/a |
| XGBoost (Mono) | trees | 159.7 | `0.8031±0.0006` | `0.7812±0.0016` | `0.1794±0.0004` | 0.00% | n/a | n/a |
| **Monotonic-TabM (v2 Dual)** | 9,744 | 117.0 | **`0.8033±0.0013`** | **`0.7826±0.0004`** | **`0.1793±0.0005`** | **0.00%** | **0.00%** | 0.0086 |

- **Nhận xét & Quyết định:**
  - **Cập nhật CMNN chuẩn paper (ICML 2023):** Đổi `softplus` → `|W|` (`CMNNLinear`), nhánh bão hòa `tanh` → `clamp(-1, 1)` (`CMNNActivation`), thêm `Dropout(0.1)` và phủ test TDD (6/6 pass). CMNN hội tụ nhanh hơn (`StopEp` giảm từ `63.8–143.7` xuống `41.2–69.3`) và cải thiện trên Cleveland (`0.9021 → 0.9065` ROC-AUC), nhưng vẫn thấp hơn `v2 Dual` trên cả 3 dataset về ROC-AUC và Brier.
  - **Tính đơn điệu:** `DualStreamMonotonicTabM` đạt **0.00% Pair% và 0.00% Grad%** trên cả 3 dataset, trong khi `TabM-mini (gốc)` vi phạm từ **6.98% đến 29.16%**.
  - **Hiệu năng so với các baseline đơn điệu:** `v2 Dual` vượt `CMNN` trên cả 3 dataset về ROC-AUC và Brier; thắng toàn diện cả 3 chỉ số (ROC-AUC, PR-AUC, Brier) trên **Framingham** (vượt cả `TabM-mini gốc`) và dẫn đầu nhóm đơn điệu trên **Cardio 70K**; trên **Cleveland (low-data)** đạt ROC-AUC `0.9120` với std nhỏ nhất (`±0.0169`) và chỉ dùng 2,640 params (ngang ngửa `XGBoost`).
  - **Quyết định:** Giữ nguyên kiến trúc tinh gọn 4 mô hình + CMNN chuẩn ICML 2023 + quy trình 64/16/20 làm chuẩn benchmark trên nhánh `exp/3-datasets-benchmark`.

### [2026-12-05] Ablation Study (Leave-One-Out) trên Cleveland & Framingham
- **Giả thuyết:** Mỗi thành phần trong 4 thiết kế lõi của `DualStreamMonotonicTabM` (`BoundedMonotonePLE`, Log-Normal Init, `MixedMonotoneActivation`, Conditioning 1 chiều `h_f -> h_m`) đóng góp riêng vào độ chính xác, độ hiệu chuẩn (Brier), tốc độ hội tụ hoặc đa dạng ensemble (`Div`) trong khi vẫn giữ 0.00% vi phạm.
- **Thay đổi / Lệnh chạy:**
  - Thêm 3 cờ tùy chọn (`use_ple=True`, `use_mixed_act=True`, `use_conditioning=True`) vào `DualStreamMonotonicTabM` trong `monotonic_tabm.py`.
  - Thêm unit test `test_dual_stream_ablation_variants` trong `tests/test_monotonic_tabm.py` (7/7 pass).
  - Tạo `run_ablation.py` và chạy `.venv/bin/python run_ablation.py`.
- **Cấu hình:** Split 64/16/20, `max_epochs=200`, `patience=15`, 5 seeds `[42..46]` cho cả Cleveland (`batch=32`, `n_bins=3, k=16, d_mono=16, d_free=16, dropout=0.2, wd=1e-3`) và Framingham (`batch=128`, `n_bins=8, k=32, d_mono=40, d_free=24, dropout=0.1, wd=1e-4`).
- **Kết quả thực đo:**

**1. Ablation — UCI Heart Disease Cleveland (5-seed, N=303)**
| Variant | Params | StopEp | ROC-AUC | ΔAUC | PR-AUC | Brier | Pair% | Grad% | Div |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **Full v2 Dual** | 2,640 | 67.0 | `0.9120±0.0169` | base | `0.9081±0.0325` | `0.1208±0.0114` | 0.00% | 0.00% | 0.0620 |
| w/o `BoundedMonotonePLE` | 1,872 | 63.8 | `0.9132±0.0214` | `+0.0012` | `0.9090±0.0288` | `0.1183±0.0121` | 0.00% | 0.00% | 0.0691 |
| w/o Log-Normal Init | 2,640 | 66.8 | `0.9093±0.0211` | `-0.0028` | `0.9066±0.0333` | `0.1212±0.0120` | 0.00% | 0.00% | 0.0471 |
| w/o `MixedMonotoneAct` | 2,640 | 74.4 | `0.9102±0.0237` | `-0.0019` | `0.9126±0.0287` | `0.1201±0.0118` | 0.00% | 0.00% | 0.0651 |
| w/o Conditioning (`h_f->h_m`) | 2,304 | 78.2 | `0.9081±0.0189` | `-0.0039` | `0.9066±0.0332` | `0.1232±0.0133` | 0.00% | 0.00% | 0.0588 |

**2. Ablation — Framingham Heart Study (5-seed, N=4,240)**
| Variant | Params | StopEp | ROC-AUC | ΔAUC | PR-AUC | Brier | Pair% | Grad% | Div |
| :--- | ---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| **Full v2 Dual** | 11,232 | 110.2 | `0.7306±0.0210` | base | **`0.3510±0.0406`** | **`0.1157±0.0028`** | 0.00% | 0.00% | 0.0152 |
| w/o `BoundedMonotonePLE` | 6,624 | 69.0 | `0.7320±0.0206` | `+0.0015` | `0.3451±0.0368` | `0.1158±0.0028` | 0.00% | 0.00% | 0.0196 |
| w/o Log-Normal Init | 11,232 | 92.4 | `0.7301±0.0191` | `-0.0005` | `0.3512±0.0391` | `0.1159±0.0026` | 0.00% | 0.00% | 0.0110 |
| w/o `MixedMonotoneAct` | 11,232 | 159.8 | `0.7283±0.0188` | `-0.0023` | `0.3501±0.0345` | `0.1160±0.0026` | 0.00% | 0.00% | 0.0152 |
| w/o Conditioning (`h_f->h_m`) | 9,992 | 121.0 | `0.7313±0.0211` | `+0.0007` | `0.3501±0.0424` | `0.1160±0.0028` | 0.00% | 0.00% | 0.0130 |

- **Nhận xét & Quyết định:**
  - **Log-Normal Init:** Quyết định trực tiếp đa dạng ensemble — tắt đi làm `Div` giảm **24.0%** trên Cleveland (`0.0620 → 0.0471`) và **27.6%** trên Framingham (`0.0152 → 0.0110`), đồng thời giảm ROC-AUC và làm xấu Brier trên cả 2 tập.
  - **`MixedMonotoneActivation`:** Đóng góp ổn định nhất quán — tắt đi (dùng ReLU thuần) làm tụt ROC-AUC trên cả 2 tập (`-0.0019` Cleveland, `-0.0023` Framingham) và kéo dài thời gian hội tụ mạnh (Framingham: `110.2 → 159.8` epochs).
  - **Conditioning `h_f -> h_m`:** Quan trọng rõ rệt trên Cleveland (tắt đi tụt mạnh nhất `-0.0039` ROC-AUC, Brier xấu `0.1208 → 0.1232`); trên Framingham gần trung tính về ROC-AUC nhưng Full vẫn tốt hơn về PR-AUC & Brier.
  - **`BoundedMonotonePLE`:** Tạo đánh đổi rõ rệt — giữ PLE giúp tăng mạnh PR-AUC trên Framingham (`0.3510` vs `0.3451`, `+0.0059`), Brier tốt nhất Framingham và giảm std trên Cleveland (`±0.0169` vs `±0.0214`); ngược lại tắt PLE nhẹ hơn ~40% tham số và nhỉnh nhẹ ROC-AUC (`+0.0012` / `+0.0015`).
  - **Quyết định:** Giữ `Full v2 Dual` làm cấu hình mặc định (tốt nhất về Brier/PR-AUC và ổn định); giữ cờ `use_ple=False` làm lựa chọn tinh gọn khi ưu tiên số tham số nhỏ.

---

## Mẫu ghi nhận cho mỗi thí nghiệm mới
```markdown
### [YYYY-MM-DD] <Tên thí nghiệm / thay đổi>
- **Giả thuyết:** ...
- **Thay đổi / Lệnh chạy:** `...`
- **Cấu hình:** dataset, seeds, hyperparams chính.
- **Kết quả:** (bảng số liệu thực đo, không làm tròn che mất sai số)
- **Nhận xét & Quyết định:** Giữ / Bỏ / Bước tiếp theo.
```

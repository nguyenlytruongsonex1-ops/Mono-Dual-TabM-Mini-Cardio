# Labnote Nghiên cứu — Monotonic-TabM

Sổ tay ghi nhận tiến trình thiết kế kiến trúc, giả thuyết, kết quả thực nghiệm và quyết định kỹ thuật.

---

## Mục tiêu nghiên cứu
Xây dựng kiến trúc **Monotonic-TabM** (dựa trên TabM-mini) đảm bảo **tính đơn điệu cứng (0% vi phạm)** cho tập feature chỉ định, trong khi vẫn giữ được độ chính xác, khả năng ngoại suy OOD và đa dạng ensemble (k thành viên) trên dữ liệu bảng thực tế (đặc biệt là bài toán y tế).

---

## Tổng quan các phiên bản kiến trúc hiện có (`monotonic_tabm.py`)
| Phiên bản | Class | Điểm chính | Trạng thái |
| :--- | :--- | :--- | :--- |
| Baseline gốc | `TabMMini` | TabM-mini không ràng buộc | Đã cài |
| Naive | `NaiveMonotonicTabMMini` | Trọng số `softplus` + `ReLU` + init `r_mono = 1` | Đã cài |
| v1 | `MonotonicTabMMini` | Single-stream + `MonotonePLE` + Log-Normal init `r_mono` + `MixedMonotoneActivation` | Đã cài |
| v2 | `DualStreamMonotonicTabM` | Dual-stream (`h_mono` & `h_free`) + conditioning một chiều `h_free -> h_mono` + `BoundedMonotonePLE` + dual `LinearEnsembleHead` | Đã cài (hiện tại) |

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
  1. Chưa có unit test tự động cho bất biến đơn điệu và shape các module.
  2. Quy trình eval hiện tại train cố định số epoch trên split 80/20 (chưa có val split / early stopping).
  3. Cần ablation study tách đóng góp của từng thành phần trong v2 (`BoundedMonotonePLE`, `Log-Normal init`, `MixedMonotoneActivation`, `Dual-Stream`).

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

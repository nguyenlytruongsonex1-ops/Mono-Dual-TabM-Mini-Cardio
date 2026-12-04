# Mono-Dual-TabM-Mini (Cardio Benchmark)

Kiến trúc **`DualStreamMonotonicTabM`** (dựa trên TabM-mini) đảm bảo **tính đơn điệu cứng (0.00% vi phạm)** cho các biến lâm sàng chỉ định, đồng thời giữ biểu diễn phi tuyến cho biến tự do và đa dạng ensemble (`k` thành viên).

Báo cáo đầy đủ (kiến trúc, giới thiệu dataset, bảng số liệu): **[`report/monotonic_tabm_report.pdf`](report/monotonic_tabm_report.pdf)**

---

## Cấu trúc thư mục

```text
.
├── monotonic_tabm.py            # Kiến trúc TabMMini & DualStreamMonotonicTabM
├── run_baselines_benchmark.py   # Benchmark chính: 3 dataset × 4 mô hình lõi (64/16/20 + early stopping)
├── run_ablation.py              # Ablation study (Leave-One-Out) trên Cleveland & Framingham
├── run_medical_benchmark.py     # Loaders, split 64/16/20, preprocessing không rò rỉ, train & eval
├── verify_and_benchmark.py      # Kiểm chứng hồi quy synthetic & OOD
├── tests/test_monotonic_tabm.py # Unit tests (shape, gradient, 0% vi phạm đơn điệu, split & early stopping)
├── data/                        # 3 dataset tim mạch (cleveland.data, framingham.csv, cardio.arff)
├── report/
│   └── monotonic_tabm_report.pdf # Báo cáo tinh gọn (3 trang A4: kiến trúc, benchmark, ablation)
├── LABNOTE.md                   # Sổ tay ghi nhận thực nghiệm
└── requirements.txt
```

---

## Cài đặt nhanh

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Chạy thực nghiệm

```bash
# 1. Chạy unit tests (kiểm tra 0% vi phạm đơn điệu & pipeline 64/16/20)
python -m unittest discover -s tests -v

# 2. Chạy smoke test nhanh (~10 giây, 1 seed trên cả 3 dataset)
python run_baselines_benchmark.py --smoke

# 3. Chạy full benchmark (3 dataset × 4 mô hình, max_epochs=200, patience=15)
python run_baselines_benchmark.py

# 4. Chạy ablation study (Cleveland & Framingham, 5-seed; thêm --smoke để chạy nhanh)
python run_ablation.py
```

---

## Giao thức chuẩn duy nhất & Tóm tắt kết quả

- **Giao thức chính (áp dụng thống nhất cho toàn bộ bảng):** Stratified **64/16/20** (train/val/test), imputer + z-score fit duy nhất trên train (64%), Early Stopping theo `val_loss` (NN: `max_epochs=200, patience=15`; XGBoost: `n_estimators=500, early_stopping_rounds=20`).
- **Nguồn đợt chạy:**
  - **Bảng Benchmark chính (dưới đây & Mục 3 PDF):** `python run_baselines_benchmark.py` (4 mô hình lõi × 3 dataset; Cleveland & Framingham 5 seeds `42..46`, Cardio 70K 3 seeds `42..44`; CMNN chuẩn ICML 2023).
  - **Bảng Ablation (Mục 5 PDF & `LABNOTE.md`):** `python run_ablation.py` (5 biến thể Leave-One-Out × 2 dataset × 5 seeds `42..46`, cùng giao thức 64/16/20).

| Dataset | Model | ROC-AUC ↑ | PR-AUC ↑ | Brier ↓ | Pair% | Grad% |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| **Cleveland** (N=303, 5-seed) | TabM-mini (gốc) | `0.9134±0.0200` | `0.9145±0.0255` | `0.1153±0.0161` | 10.69% | 10.42% |
| | CMNN (ICML 2023) | `0.9065±0.0191` | `0.9082±0.0222` | `0.1267±0.0165` | 0.00% | 0.00% |
| | XGBoost (Mono) | `0.9134±0.0205` | `0.9145±0.0240` | `0.1192±0.0120` | 0.00% | n/a |
| | **Monotonic-TabM (v2 Dual)** | `0.9120±0.0169` | `0.9081±0.0325` | `0.1208±0.0114` | **0.00%** | **0.00%** |
| **Framingham** (N=4,240, 5-seed) | TabM-mini (gốc) | `0.7283±0.0181` | `0.3408±0.0364` | `0.1164±0.0024` | 6.98% | 9.07% |
| | CMNN (ICML 2023) | `0.7257±0.0186` | `0.3335±0.0321` | `0.1169±0.0031` | 0.00% | 0.00% |
| | XGBoost (Mono) | `0.7217±0.0178` | `0.3350±0.0336` | `0.1167±0.0024` | 0.00% | n/a |
| | **Monotonic-TabM (v2 Dual)** | **`0.7306±0.0210`** | **`0.3510±0.0406`** | **`0.1157±0.0028`** | **0.00%** | **0.00%** |
| **Cardio 70K** (N=68,678, 3-seed) | TabM-mini (gốc) | `0.8050±0.0009` | `0.7860±0.0011` | `0.1786±0.0004` | 29.16% | 27.51% |
| | CMNN (ICML 2023) | `0.8027±0.0012` | `0.7825±0.0014` | `0.1797±0.0007` | 0.00% | 0.00% |
| | XGBoost (Mono) | `0.8031±0.0006` | `0.7812±0.0016` | `0.1794±0.0004` | 0.00% | n/a |
| | **Monotonic-TabM (v2 Dual)** | **`0.8033±0.0013`** | **`0.7826±0.0004`** | **`0.1793±0.0005`** | **0.00%** | **0.00%** |

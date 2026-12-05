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

- **Giao thức chính (áp dụng thống nhất cho toàn bộ bảng):** Stratified **64/16/20** (train/val/test), imputer + z-score fit duy nhất trên train (64%), Early Stopping theo `val_loss` (NN: `max_epochs=200, patience=15`; XGBoost: `n_estimators=500, early_stopping_rounds=20`), cùng metric `sklearn.metrics.roc_auc_score` & `average_precision_score` cho mọi mô hình.
- **Công bằng hyperparameter (không chạm test):** Mọi mô hình dùng **cùng ngân sách chọn cấu hình trên tập `val`** (`4 cấu hình/mô hình` trên Cleveland & Framingham; `2 cấu hình/mô hình` trên Cardio 70K).
- **Nguồn đợt chạy:**
  - **Đợt 1 — Benchmark chính (bảng dưới):** `python run_baselines_benchmark.py` (4 mô hình lõi × 3 dataset; Cleveland & Framingham 5 seeds `42..46`, Cardio 70K 3 seeds `42..44`).
  - **Đợt 2 — Ablation & Đối chứng `Single-Stream Mono-TabM`:** `python run_ablation.py` (7 biến thể × 2 dataset × 5 seeds `42..46`, ghi đầy đủ tại `LABNOTE.md`).

| Dataset | Model | ROC-AUC ↑ | PR-AUC ↑ | Brier ↓ | Pair% | Grad% |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: |
| **Cleveland** (N=303, 5-seed, budget=4) | TabM-mini (gốc) | `0.9090±0.0196` | `0.9104±0.0263` | `0.1173±0.0157` | 11.22% | 11.06% |
| | CMNN (ICML 2023) | `0.9014±0.0165` | `0.9062±0.0222` | `0.1286±0.0162` | 0.00% | 0.00% |
| | **XGBoost (Mono)** | **`0.9157±0.0244`** | **`0.9198±0.0275`** | **`0.1163±0.0163`** | 0.00% | n/a |
| | Monotonic-TabM (v2 Dual) | `0.9060±0.0172` | `0.9049±0.0314` | `0.1240±0.0115` | **0.00%** | **0.00%** |
| **Framingham** (N=4,240, 5-seed, budget=4) | TabM-mini (gốc) | `0.7282±0.0182` | `0.3407±0.0362` | `0.1163±0.0024` | 8.52% | 12.21% |
| | CMNN (ICML 2023) | `0.7273±0.0185` | `0.3278±0.0234` | `0.1170±0.0026` | 0.00% | 0.00% |
| | XGBoost (Mono) | `0.7221±0.0187` | `0.3406±0.0317` | `0.1166±0.0024` | 0.00% | n/a |
| | **Monotonic-TabM (v2 Dual)** | **`0.7302±0.0196`** | **`0.3473±0.0393`** | **`0.1158±0.0027`** | **0.00%** | **0.00%** |
| **Cardio 70K** (N=68,678, 3-seed, budget=2) | TabM-mini (gốc) | `0.8050±0.0009` | `0.7860±0.0011` | `0.1786±0.0004` | 29.16% | 27.51% |
| | CMNN (ICML 2023) | `0.8028±0.0012` | `0.7823±0.0012` | `0.1796±0.0007` | 0.00% | 0.00% |
| | XGBoost (Mono) | `0.8031±0.0006` | `0.7812±0.0016` | `0.1794±0.0004` | 0.00% | n/a |
| | **Monotonic-TabM (v2 Dual)** | **`0.8033±0.0011`** | **`0.7825±0.0004`** | **`0.1793±0.0005`** | **0.00%** | **0.00%** |

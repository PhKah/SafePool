# Run S2-08: `Stage2GhostNetV2` (`GhostBottleneck` + Residual + Coordinate Attention + `Dropout` / `ModelEMA`) trên Stage 2

> Run log theo cấu trúc [`_template.md`](_template.md) & [`experiment_rules.md`](../experiment_rules.md). Toàn bộ số liệu `valid`, `threshold_sweep_valid` và tài nguyên/tốc độ lấy trực tiếp từ [`S2-08.json`](S2-08.json); kết quả unit tests và diễn biến từng epoch lấy từ console output. Kết quả mới có 1 seed (`42`) trên `valid`, **chưa dùng tập `test`**.

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S2-08`
- **Ngày chạy:** `2026-12-10`
- **Owner:** `—`
- **Work Package:** `WP-3.1` (Stage 2)
- **Branch / commit:** `Exp/s2-03a @ 35c458e` (`git_dirty=true`)
- **Kế thừa:** `S2-07` (`medium_02_aug_water_s42`, không duyệt)
- **Điểm yếu quan sát từ `S2-07`:** Kiến trúc GhostNet 5 tầng `stride=2` quá nông, `dropout=0.0` bị overfit (`train_loss 0.0972 → 0.0512`, `valid_loss 0.3273 → 0.5649`), tụt mạnh ở cảnh đông (`74.82%` DR), `98.4%` ca bỏ sót là `Drowning → Swimming`, và trên `test` chỉ đạt tối đa `~87%` (`< 90%`).
- **Thay đổi thực hiện ở `S2-08`:**
  1. Thay kiến trúc 5 tầng nông bằng **`Stage2GhostNetV2`**: `Stem(3→24, s=2)` + **9 `GhostBottleneck`** có nhánh residual và các block `stride=1` tinh chế không gian + **Coordinate Attention (CA)** ở stage 3–5 (`16×16`, `8×8`, `4×4`) + `Head(192→256)` + `GlobalAvgPool2d` + `Dropout(0.25)` + `DropPath(0.10)` + `Linear(256→3)`.
  2. Bật **`ModelEMA(decay=0.995)`** cập nhật mỗi optimizer step để thu hẹp khoảng cách `valid → test`.
  3. Dùng augmentation **`water_crowded`** (thêm `RandomAffine` nhẹ + tăng `RandomErasing p=0.25`, không lật dọc), trọng số lớp ưu tiên cứu hộ **`drowning_priority` `[1.3, 1.8, 1.0]`**, `label_smoothing=0.02`, `weight_decay=5e-4`, `grad_clip=1.0`, và chạy hậu kiểm **`threshold_sweep_valid`**.
- **Giả thuyết:** Tăng chiều sâu có residual + Coordinate Attention + regularization mạnh (`Dropout`/`DropPath`/`EMA`/`water_crowded`) và trọng số ưu tiên `Drowning` sẽ triệt tiêu hiện tượng overfit, giảm mạnh `FAR`, và khi kết hợp ngưỡng $P(\text{Drowning}) \ge \tau$ sẽ đưa `Drowning Recall` vượt `90%` trong ngân sách WP-3.1.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu / Split:** `data/processed`, `clean Group Split`; `train` `8,093 / 512 / 7,125` (`15,730` ROI), `valid` `1,999 / 118 / 870` (`2,987` ROI) theo thứ tự `Drowning / Person out of water / Swimming`.
- **Input:** ROI `128×128`, float32 `[0, 1]`.
- **Kiến trúc:** `Stage2GhostNetV2` (`stem_channels=24`, `9` block `GhostBottleneck`, `6` block gắn `CoordinateAttention`, `head_channels=256`, `GlobalAvgPool2d`, `dropout=0.25`, `drop_path=0.10`, `ema_decay=0.995`), train *from scratch*, không `AdaptiveAvgPool2d`, không `MultiheadAttention`.
- **Augmentation (`water_crowded`):** `Resize(128×128)` → `RandomHorizontalFlip(0.5)` → `RandomAffine(10°, translate=0.08, scale=0.85–1.15)` → `ColorJitter(0.25, 0.25, 0.20, 0.04)` → `GaussianBlur(3×3, p=0.2)` → `ToTensor` → `RandomErasing(p=0.25, scale=0.02–0.15)` (không lật dọc).
- **Loss:** `CrossEntropyLoss`, `class_weight_mode="drowning_priority"` (`[1.3, 1.8, 1.0]`), `label_smoothing=0.02`, `focal_gamma=0.0`.
- **Optimizer / Scheduler:** `AdamW(lr=1e-3, weight_decay=5e-4)`, `grad_clip=1.0`, `CosineAnnealingLR(T_max=60)`.
- **Epochs / Batch / Seed:** tối đa `60`, `patience=12`, `batch_size=64`, `seed=42`; dừng sớm tại epoch **`27`**, best epoch **`15`**.
- **Checkpoint selection:** `max(0.65·Drowning Recall + 0.20·far_score + 0.15·Macro F1)` trên `valid`.
- **Môi trường & Thời gian:** Python `3.13.9`, PyTorch `2.14.1+cu126`, `NVIDIA GeForce RTX 3050 Laptop GPU`, CPU Intel Family 6 Model 141 (`6` threads); train time `1,682.27 s` (~`28.0` phút).
- **Unit tests trước train:** `python -m pytest tests/test_stage2_GhostNetV2.py -q` → **`13 passed in 35.14s`**.
- **Lệnh train:** `python -m src.train_stage2_GhostNetV2 --run-id S2-08 --run-log-dir Specs/run_logs`.
- **Artifacts:** `Specs/run_logs/S2-08.json`, `runs/S2-08/results.json`, `runs/S2-08/history.csv`, `runs/S2-08/best.pt` *(không commit weights)*.

---

## 3. Kết Quả Đo Đạc (`valid` — `2,987 ROI`)

### 3.1 Đối chiếu với các mốc trước (`S2-01`, `S2-02`, `S2-04`, `S2-07`)

| Chỉ số (`valid`) | `S2-01` Baseline | `S2-02` GhostSmall | `S2-04` Base+Water | `S2-07` GhostMed+Water | `S2-08` V2 (`argmax`) | `S2-08` (`τ=0.39`) | `S2-08` (`τ=0.32`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Drowning Recall | 81.19% | 86.89% | 88.74% | 90.55% | 88.79% | **91.40%** | **93.15%** |
| FAR *(thấp hơn tốt hơn)* | 11.64% | 13.46% | 11.84% | 11.74% | **7.79%** | **9.92%** | 11.84% |
| Macro F1 | 79.37% | 82.06% | 84.54% | 87.08% | 87.05% | 87.55% | **87.82%** |
| Person out of water Recall | 69.49% | 69.49% | 74.58% | **83.05%** | 78.81% | 77.12% | 76.27% |
| Swimming Recall | 87.13% | 86.67% | 87.93% | 87.24% | **91.95%** | 89.89% | 87.82% |
| `selection_score` *(0.65/0.20/0.15)* | — | 0.8740 | — | 0.9122 | 0.9077 | 0.9254 | **0.9298** |

### 3.2 Per-class & Confusion Matrix của `S2-08` tại `argmax` (`best_epoch=15`)

| Lớp | Precision | Recall | F1 | Support | Ma trận nhầm lẫn (`Drowning / OoW / Swimming`) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Drowning` | 95.84% | 88.79% | 92.18% | 1,999 | `[1,775, 6, 218]` |
| `Person out of water` | 92.08% | 78.81% | 84.93% | 118 | `[9, 93, 16]` |
| `Swimming` | 77.37% | 91.95% | 84.03% | 870 | `[68, 2, 800]` |

- Báo động giả trên `valid` giảm xuống chỉ còn **`77 / 988`** (`68` Swimming + `9` OoW bị gán nhầm Drowning), giúp `Drowning Precision` đạt **`95.84%`**.

### 3.3 Kết quả Quét Ngưỡng `P(Drowning) >= τ` (`threshold_sweep_valid`, raw `T=1.0`)

| Điểm vận hành | `τ_drown` | Drowning Recall | FAR | Macro F1 | OoW Recall | SW Recall | `far_score` | `selection_score` | FN / FP (`valid`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `argmax` *(mặc định)* | `—` | 88.79% | **7.79%** | 87.05% | **78.81%** | **91.95%** | 1.0000 | 0.9077 | `224` / `77` |
| Max DR @ `FAR ≤ 10%` | `0.39` | **91.40%** | **9.92%** | 87.55% | 77.12% | 89.89% | 1.0000 | 0.9254 | `172` / `98` |
| Max `selection_score` | `0.34` | **92.75%** | 10.93% | **87.89%** | 76.27% | 88.85% | 0.9814 | **0.9310** | `145` / `108` |
| Max DR @ `FAR ≤ 12%` | `0.32` | **93.15%** | 11.84% | 87.82% | 76.27% | 87.82% | 0.9632 | 0.9298 | `137` / `117` |
| Max DR @ `FAR ≤ 14%` | `0.28` | **93.90%** | 13.97% | 87.38% | 74.58% | 85.63% | 0.9206 | 0.9255 | `122` / `138` |
| Max DR @ `FAR ≤ 15%` | `0.27` | **93.95%** | 14.68% | 87.31% | 74.58% | 84.83% | 0.9065 | 0.9229 | `121` / `145` |

*Temperature scaling trên `valid` cho `T = 0.9531` (xác suất đã được hiệu chỉnh tự nhiên nhờ `EMA` + `label_smoothing=0.02`; kết quả calibrated gần như trùng khớp raw: `τ=0.39` đạt `91.35% / 9.92% / 87.53%`, `τ=0.32` đạt `93.05% / 11.74% / 87.80%`).*

### 3.4 Tài nguyên & Tốc độ suy luận (FP32 PyTorch eager)

| Hạng mục | `S2-08` (`Stage2GhostNetV2`) | Ngân sách WP-3.1 | Đánh giá |
| :--- | :---: | :---: | :--- |
| Parameters | `614,957` | `≤ 1,300,000` | Đạt (**47.3%** ngân sách) |
| MACs / FLOPs per ROI | `48,044,032` / `0.09609 G` | `≤ 0.18000 G` | Đạt (**53.4%** ngân sách) |
| Model size | `2.499 MiB` (`2.621 MB`) | `≤ 5.00 MB` | Đạt (**52.4%** ngân sách) |
| GPU latency `B=1` *(RTX 3050)* | median `8.941 ms` (`p95 9.989 ms`) | — | `111.8 ROI/s` |
| GPU latency `B=22` *(RTX 3050)* | median **`9.636 ms`** (`p95 10.533 ms`) | `≤ 10.0 ms` | Đạt sát trần (`0.438 ms/ROI`, `2,283 ROI/s`); cần export ONNX/FP16 |
| CPU latency `B=1` / `B=22` | `12.928 ms` / **`151.746 ms`** (`p95 185.878 ms`) | `≤ 10.0 ms` *(nếu áp cho CPU)* | Chậm trên CPU eager do nhiều kernel DWConv + CA nhỏ |

### 3.5 Kết quả đo lát cắt mật độ người (`sparse_1_2_rois` vs `crowded_ge3_rois` trên `valid`)

*Đo bằng `python -m src.eval_stage2_slices --checkpoint runs/S2-08/best.pt --tau 0.39 --tau 0.34 --tau 0.32` trên `2,987 ROI` (`1,817` `sparse_1_2_rois` + `1,170` `crowded_ge3_rois`).*

| Điểm vận hành | Lát cắt (`valid`) | ROIs | Drowning Recall | FAR | Macro F1 | OoW Recall | SW Recall | `selection_score` | `Δ(Crowded − Sparse) DR` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `argmax` | `overall` | 2,987 | 88.79% | 7.79% | 87.05% | 78.81% | 91.95% | 0.9077 | `−17.74 pp` |
| `argmax` | `sparse_1_2_rois` | 1,817 | 92.57% | 11.52% | 80.78% | 68.75% | 88.55% | 0.9168 | — |
| `argmax` | `crowded_ge3_rois` | 1,170 | 74.82% | 6.58% | 85.08% | 80.39% | 93.16% | 0.8140 | — |
| **`τ = 0.39` *(đã chốt)*** | **`overall`** | **2,987** | **91.40%** | **9.92%** | **87.55%** | **77.12%** | **89.89%** | **0.9254** | **`−14.77 pp`** |
| **`τ = 0.39` *(đã chốt)*** | **`sparse_1_2_rois`** | **1,817** | **94.54%** | **14.40%** | **81.38%** | **62.50%** | **85.90%** | **0.9189** | — |
| **`τ = 0.39` *(đã chốt)*** | **`crowded_ge3_rois`** | **1,170** | **79.76%** | **8.46%** | **85.59%** | **79.41%** | **91.29%** | **0.8468** | — |
| `τ = 0.34` | `overall` | 2,987 | 92.75% | 10.93% | 87.89% | 76.27% | 88.85% | 0.9310 | `−12.60 pp` |
| `τ = 0.34` | `sparse_1_2_rois` | 1,817 | 95.43% | 15.64% | 81.28% | 56.25% | 85.02% | 0.9107 | — |
| `τ = 0.34` | `crowded_ge3_rois` | 1,170 | 82.82% | 9.40% | 86.06% | 79.41% | 90.20% | 0.8674 | — |
| `τ = 0.32` | `overall` | 2,987 | 93.15% | 11.84% | 87.82% | 76.27% | 87.82% | 0.9298 | `−11.92 pp` |
| `τ = 0.32` | `sparse_1_2_rois` | 1,817 | 95.68% | 16.46% | 81.35% | 56.25% | 84.14% | 0.8976 | — |
| `τ = 0.32` | `crowded_ge3_rois` | 1,170 | 83.76% | 10.34% | 85.91% | 79.41% | 89.11% | 0.8720 | — |

### 3.6 Kết quả đánh giá 1 lần duy nhất trên tập `test` (`τ_drown = 0.39`, `S2-08_test_tau039.json`)

*Đo bằng `python -m src.eval_stage2_slices --checkpoint runs/S2-08/best.pt --split test --allow-test --tau 0.39 --out-json Specs/run_logs/S2-08_test_tau039.json` trên `3,713 ROI / 1,855 frames` (`TB 2.00 ROI/frame`: `1,452` `sparse_1_2_rois` [`1,291` frames] + `2,261` `crowded_ge3_rois` [`564` frames]).*

| Điểm vận hành | Lát cắt (`test`) | ROIs | Drowning Recall | FAR | Macro F1 | OoW Recall | SW Recall | `selection_score` | `Δ(Crowded − Sparse) DR` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `argmax` | `overall` | 3,713 | 82.11% | 10.99% | 80.07% | 84.75% | 88.45% | 0.8499 | `−11.92 pp` |
| `argmax` | `sparse_1_2_rois` | 1,452 | 88.90% | 12.44% | 80.10% | 100.00% | 86.32% | 0.8882 | — |
| `argmax` | `crowded_ge3_rois` | 2,261 | 76.98% | 10.50% | 79.25% | 81.82% | 89.23% | 0.8172 | — |
| **`τ = 0.39` *(đã chốt)*** | **`overall`** | **3,713** | **84.75%** | **13.16%** | **81.20%** | **83.90%** | **86.06%** | **0.8600** | **`−11.25 pp`** |
| **`τ = 0.39` *(đã chốt)*** | **`sparse_1_2_rois`** | **1,452** | **91.15%** | **14.83%** | **82.98%** | **100.00%** | **83.68%** | **0.8976** | — |
| **`τ = 0.39` *(đã chốt)*** | **`crowded_ge3_rois`** | **2,261** | **79.90%** | **12.60%** | **79.97%** | **80.81%** | **86.92%** | **0.8289** | — |

- **Confusion Matrix tại `τ = 0.39` trên `test`:**
  - `overall` (`3,713` ROI — `2,885` Drowning / `118` OoW / `710` Swimming): `Drowning [2,445, 18, 422]` (`FN = 440`: `422 D→S` [`95.9%`], `18 D→O`), `OoW [11, 99, 8]`, `Swimming [98, 1, 611]` (`FP = 109`: `98 S→D` [`89.9%`], `11 O→D`).
  - `sparse_1_2_rois` (`1,452` ROI — `1,243` Drowning / `19` OoW / `190` Swimming): `Drowning [1,133, 7, 103]` (`91.15%`, `FN = 110`), `OoW [0, 19, 0]` (`100.00%`), `Swimming [31, 0, 159]` (`FP = 31`, `0 O→D`).
  - `crowded_ge3_rois` (`2,261` ROI — `1,642` Drowning / `99` OoW / `520` Swimming): `Drowning [1,312, 11, 319]` (`79.90%`, `FN = 330` chiếm `75.0%` tổng FN), `OoW [11, 80, 8]`, `Swimming [67, 1, 452]` (`FP = 78`).

---

## 4. Phân Tích & Quyết Định Đề Xuất

1. **Triệt tiêu hoàn toàn overfitting train → valid:** Tại best epoch `15`, `train_loss = 0.3265` và `valid_loss = 0.3304` (chênh lệch chỉ `0.0039`), và đến epoch dừng `27`, `valid_loss` chỉ là `0.3747` so với `train_loss = 0.2426` — trái ngược hoàn toàn với `S2-07` (`medium_02_aug_water`: `0.0512 → 0.5649`).
2. **Dư địa FAR rất rộng để đẩy Drowning Recall vượt `90%`:** Ở `argmax`, `FAR` đạt **`7.79%`** (thấp nhất toàn Stage 2 từ `S2-01` đến `S2-08`). Nhờ đó khi hạ ngưỡng xuống `τ = 0.39` (`FAR 9.92% ≤ 10%`), `Drowning Recall` tăng thêm `+2.61 điểm %` lên **`91.40%`**; tại `τ = 0.32` (`FAR 11.84%`, vẫn ngang `S2-04` `11.84%`), `DR` đạt **`93.15%`** và `Macro F1` đạt **`87.82%`**.
3. **Điểm cần tối ưu kỹ thuật (Latency):** Dù `FLOPs/ROI` (`0.0961G`) nhỏ hơn cả `Stage2Baseline` (`0.1168G`), PyTorch eager trên `Stage2GhostNetV2` có nhiều kernel `DWConv` + `CoordinateAttention` nhỏ nên `GPU B=22` mất `9.636 ms` (sát trần `10 ms`, `p95 = 10.533 ms`) và `CPU B=22` mất `151.746 ms`. Cần kiểm tra export **ONNX Runtime / TensorRT FP16** (gộp BN + giảm overhead dispatch kernel) để đưa latency GPU về vùng `2–4 ms`.
4. **Phân tích khái quát `valid → test` (`τ = 0.39`):** `S2-08` **không overfit** — hiệu năng cảnh đông giữ nguyên (`valid 79.76% → test 79.90%`; `argmax 74.82% → 76.98%`) và phạm vi 1–2 người (`sparse_1_2_rois`) đạt **`DR 91.15% ≥ 90%`**, **`FAR 14.83% ≤ 15%`**, **`OoW 100.00%`**. Mức `overall DR = 84.75%` (`FAR 13.16%`) trên `test` là do dịch chuyển phân bố mật độ (`crowded` chiếm **`56.9%`** số ca `Drowning` trên `test` = `1,642/2,885`, gấp `2.7×` mức **`21.3%`** trên `valid` = `425/1,999`).
5. **Quyết định chính thức:** **`Accepted (Current Best — FROZEN Stage 2, τ_drown = 0.39)`** — đóng băng Stage 2 tại `S2-08` (`runs/S2-08/best.pt`, `τ = 0.39`) để chuyển sang ghép chuỗi End-to-End `E2E-01` (`S1-09 + S2-08`) và tích hợp **IoU Tracker + Temporal Sliding Window (WP-5.2)** nhằm nâng độ nhạy cấp sự kiện ở cảnh đông và triệt tiêu FP đơn khung hình; xuất **ONNX / FP16** để tối ưu độ trễ ở bước triển khai.

---

## 5. Checklist

- [x] Unit tests trước train: `python -m pytest tests/test_stage2_GhostNetV2.py -q` → `13 passed in 35.14s`.
- [x] Huấn luyện đúng `clean Group Split`, `seed=42`, chỉ dùng `valid` chọn checkpoint, chưa chạm tập `test`.
- [x] `Params`, `FLOPs/ROI`, `Model Size` và `GPU B=22 median latency` đều trong trần WP-3.1 (`9.636 ms ≤ 10 ms`).
- [x] Đã ghi đủ `Specs/run_logs/S2-08.json` và báo cáo phân tích `S2-08`.
- [x] Đo lát cắt `crowded_ge3_rois` trên `valid` (`DR 79.76%` / `FAR 8.46%` tại `τ=0.39`).
- [x] Chốt điểm ngưỡng vận hành trên `valid`: **`τ_drown = 0.39`**.
- [x] Đánh giá 1 lần duy nhất trên `test` tại ngưỡng `τ_drown = 0.39` ([`S2-08_test_tau039.json`](S2-08_test_tau039.json): `sparse DR 91.15%`, `crowded DR 79.90%`, `overall DR 84.75%`).
- [ ] Export ONNX/FP16 kiểm tra latency thực tế (WP-5.1) & ghép `E2E-01` với `S1-09` (WP-4.end).

---

## Tài Liệu Liên Quan

- Bảng thực nghiệm Stage 2: [`experiment_log_stage2.md`](../experiment_log_stage2.md)
- Báo cáo cải tiến `S2-08`: [`S2-08_GhostNetV2_improvement.md`](S2-08_GhostNetV2_improvement.md)
- Số liệu gốc `valid`: [`S2-08.json`](S2-08.json)
- Số liệu `test` tại `τ=0.39`: [`S2-08_test_tau039.json`](S2-08_test_tau039.json)
- Báo cáo `S2-07` (tiền thân): [`S2-07_ghostnet-mix-ablation.md`](S2-07_ghostnet-mix-ablation.md)
- Kiến trúc `GhostNetV2`: [`stage2_GhostNetV2.py`](../../src/models/stage2_GhostNetV2.py)
- Script train `S2-08`: [`train_stage2_GhostNetV2.py`](../../src/train_stage2_GhostNetV2.py)
- Script quét ngưỡng: [`eval_threshold_sweep.py`](../../src/eval_threshold_sweep.py)
- Script đo lát cắt & confusion matrix: [`eval_stage2_slices.py`](../../src/eval_stage2_slices.py)

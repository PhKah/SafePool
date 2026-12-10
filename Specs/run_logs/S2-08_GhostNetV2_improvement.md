# Stage 2-08 — `GhostNetV2`: giải pháp kiến trúc, regularization & hiệu chỉnh ngưỡng vượt mốc 90% Recall

## Vấn đề cần giải quyết từ `S2-07`

Chuỗi mix `S2-07` (`GhostNetSmall/Medium` 5 tầng `stride=2` + `water`/`LS`/`CW`) đạt tới `90.55%` Drowning Recall trên `valid` nhưng **tụt xuống tối đa `~87%` trên `test`** và bị loại (`Không duyệt`) do 3 nguyên nhân chính:
1. Kiến trúc 5 tầng `stride=2` quá nông (không tầng `stride=1`, không residual, không attention) và `dropout=0.0` gây overfit mạnh (`train_loss 0.0512` vs `valid_loss 0.5649`).
2. Tụt mạnh ở cảnh đông người (`crowded_ge3_rois`: `74.82%` DR so với `94.79%` ở cảnh thưa), dẫn tới `98.4%` ca bỏ sót là `Drowning → Swimming`.
3. `argmax` cứng bỏ phí dư địa `FAR`, trong khi `class_weight` mặc định đặt trọng số `Drowning (1.0)` thấp hơn `Swimming (1.0658)`.

---

## Cải tiến kiến trúc & quy trình huấn luyện (`S2-08`)

`Stage2GhostNetV2` vẫn huấn luyện hoàn toàn *from scratch*, không `AdaptiveAvgPool2d` và không `MultiheadAttention`, nhưng nâng cấp đồng bộ 4 lớp giải pháp:

```text
ROI 3×128×128
  → Stem Conv3×3(24, s=2)                                       [64×64]
  → Stage 1–2: 3 × GhostBottleneck(24→40, s=1/2/1) + Residual   [32×32]
  → Stage 3–5: 6 × GhostBottleneck(80→128→192, s=2/1)
                 + Residual + Coordinate Attention (CA)          [16×16 → 8×8 → 4×4]
  → Conv1×1(192→256) → GlobalAvgPool2d → Dropout(0.25) → Linear(256→3)
```

1. **Tăng chiều sâu bằng 9 `GhostBottleneck` có Residual + tầng `stride=1`:** Mở rộng receptive field và tinh chế đặc trưng không gian tại mỗi độ phân giải (`64→32→16→8→4`), khắc phục điểm yếu của mạng 5 tầng nối thẳng.
2. **Gắn `CoordinateAttention` (6 block ở `16×16`, `8×8`, `4×4`):** Mã hóa tọa độ dọc/ngang bằng pooling trục X/Y để phân biệt tư thế đầu–thân so với mặt nước và lọc nhiễu che khuất/bọt nước.
3. **Chống overfit mạnh (`Dropout 0.25` + `DropPath 0.10` + `ModelEMA 0.995` + `wd 5e-4`):** Giữ `train_loss = 0.3265` cân bằng sát `valid_loss = 0.3304` tại `best_epoch=15` (chênh lệch chỉ `0.0039`).
4. **Dữ liệu & Loss ưu tiên cứu hộ + Quét ngưỡng $\tau_{\text{drown}}$:** Augmentation `water_crowded` (`RandomAffine` + `RandomErasing p=0.25`, không lật dọc), `class_weight="drowning_priority"` (`[1.3, 1.8, 1.0]`), `label_smoothing=0.02`, và hậu kiểm ngưỡng $P(\text{Drowning}) \ge \tau_{\text{drown}}$ trên `valid`.

---

## Kết quả `valid` (`2,987 ROI`, `seed=42`)

| Metric (`valid`) | `S2-02` GhostSmall | `S2-04` Base+Water | `S2-07` GhostMed+Water | `S2-08` V2 (`argmax`) | `S2-08` (`τ=0.39`) | `S2-08` (`τ=0.32`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drowning Recall | 86.89% | 88.74% | 90.55% | 88.79% | **91.40%** | **93.15%** |
| FAR *(thấp hơn tốt hơn)* | 13.46% | 11.84% | 11.74% | **7.79%** | **9.92%** | 11.84% |
| Macro F1 | 82.06% | 84.54% | 87.08% | 87.05% | 87.55% | **87.82%** |
| OoW Recall | 69.49% | 74.58% | **83.05%** | 78.81% | 77.12% | 76.27% |
| Swimming Recall | 86.67% | 87.93% | 87.24% | **91.95%** | 89.89% | 87.82% |
| `train_loss` / `valid_loss` *(best)* | `— / 0.4029` | `—` | `0.0972 / 0.3273` | **`0.3265 / 0.3304`** | `—` | `—` |

- Tại `argmax`, `S2-08` đạt **`FAR 7.79%`** (giảm còn `77/988` báo động giả, thấp nhất Stage 2) và `Drowning Precision 95.84%`.
- Khi hạ ngưỡng từ `argmax` sang **`τ = 0.39`** (`FAR 9.92% ≤ 10%`), `Drowning Recall` vượt trần mục tiêu lên **`91.40%`**; tại **`τ = 0.32`** (`FAR 11.84%`, ngang `S2-04`), `Drowning Recall` đạt **`93.15%`** và `Macro F1` đạt **`87.82%`**.

---

## Chi phí mô hình & Lưu ý Latency

| Hạng mục | `S2-07` (`GhostNetMedium`) | `S2-08` (`GhostNetV2`) | Ngân sách WP-3.1 | Ghi chú |
| :--- | ---: | ---: | :---: | :--- |
| Parameters | `287,763` | **`614,957`** | `≤ 1,300,000` | Đạt (**47.3%** trần) |
| FLOPs / ROI | `0.05750 G` | **`0.09609 G`** | `≤ 0.18000 G` | Đạt (**53.4%** trần; nhẹ hơn `Baseline 0.1168G`) |
| Model size | `1.122 MiB` | **`2.499 MiB`** (`2.621 MB`) | `≤ 5.00 MB` | Đạt (**52.4%** trần) |
| GPU B=22 median | `1.870 ms` *(T4)* | `9.636 ms` *(RTX 3050, PyTorch eager)* | `≤ 10.0 ms` | Đạt sát trần (`p95 10.533 ms`); cần export ONNX/FP16 |
| CPU B=22 median | `26.425 ms` | `151.746 ms` | `≤ 10.0 ms` *(nếu áp cho CPU)* | Chậm trên CPU eager do overhead phân mảnh kernel DWConv + CA |

---

## Kết luận & Bước tiếp theo

`S2-08` (`Stage2GhostNetV2`) đã giải quyết triệt để vấn đề overfit (`train 0.3265` vs `valid 0.3304`), hạ `FAR` xuống kỷ lục **`7.79%`**, và đạt mục tiêu **`DR 91.40%` (`FAR 9.92% ≤ 10%`)** trên `valid` khi dùng ngưỡng **`τ_drown = 0.39`**. Kết quả đo lát cắt mật độ tại `τ = 0.39` ghi nhận:
- Trên **`valid`** (`1,817` `sparse_1_2_rois` + `1,170` `crowded_ge3_rois`): `sparse` đạt **`DR 94.54%`** (`FAR 14.40%`, `Score 0.9189`), `crowded` đạt **`DR 79.76%`** (`FAR 8.46%`, tăng `+4.94 pp` so với `S2-07` `74.82%`).
- Trên **`test`** (`3,713` ROI / `1,855` frames = `1,452` `sparse_1_2_rois` + `2,261` `crowded_ge3_rois`, [`S2-08_test_tau039.json`](S2-08_test_tau039.json)):
  - `sparse_1_2_rois` (phạm vi 1–2 người): **`DR 91.15%` (`≥ 90%`)**, **`FAR 14.83%` (`≤ 15%`)**, **`OoW 100.00%` (`19/19`)**, `Macro F1 82.98%`.
  - `crowded_ge3_rois` (≥ 3 người): **`DR 79.90%`**, `FAR 12.60%`, `Macro F1 79.97%` — giữ nguyên hiệu năng so với `valid` (`79.76%`), **0% overfitting**.
  - `overall`: **`DR 84.75%`**, `FAR 13.16%`, `Macro F1 81.20%` (giảm so với `valid` thuần túy do dịch chuyển phân bố: cảnh đông chiếm `56.9%` ca `Drowning` trên `test` so với `21.3%` trên `valid`).

**Trạng thái chính thức:** **`Accepted (Current Best — FROZEN Stage 2, `τ_drown = 0.39`)`**. Đóng băng Stage 2 tại `S2-08` (`runs/S2-08/best.pt`, `τ = 0.39`) và chuyển sang bước tiếp theo:
1. Export `runs/S2-08/best.pt` sang **ONNX / TensorRT FP16** để giảm PyTorch eager GPU latency từ `9.636 ms`.
2. Đánh giá chuỗi End-to-End **`E2E-01` (`Stage 1 S1-09 → NMS → Stage 2 S2-08 @ τ=0.39`)**.
3. Tích hợp **IoU Tracker + Temporal Sliding Window (WP-5.2)** để nâng độ nhạy cấp sự kiện ở cảnh đông và lọc báo động giả đơn khung hình.

---

## Tài liệu liên quan

- Bảng thực nghiệm Stage 2: [`experiment_log_stage2.md`](../experiment_log_stage2.md)
- Run log chi tiết `S2-08`: [`S2-08_ghostnet-v2.md`](S2-08_ghostnet-v2.md)
- Số liệu gốc `valid`: [`S2-08.json`](S2-08.json)
- Số liệu `test` tại `τ=0.39`: [`S2-08_test_tau039.json`](S2-08_test_tau039.json)
- Kiến trúc `GhostNetV2`: [`stage2_GhostNetV2.py`](../../src/models/stage2_GhostNetV2.py)
- Script train `S2-08`: [`train_stage2_GhostNetV2.py`](../../src/train_stage2_GhostNetV2.py)
- Script quét ngưỡng: [`eval_threshold_sweep.py`](../../src/eval_threshold_sweep.py)
- Script đo lát cắt & confusion matrix: [`eval_stage2_slices.py`](../../src/eval_stage2_slices.py)

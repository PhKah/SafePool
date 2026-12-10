# Run S2-07: Chuỗi Ablation Mix GhostNet (Small `1.0×` / Medium `2.5×` + `water` / Label Smoothing / Class Weights)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo [`_template.md`](_template.md) & [`experiment_rules.md`](../experiment_rules.md). Số liệu `valid` và tốc độ được trích xuất trực tiếp từ 14 thư mục `results.json` / `history.csv` trên `Tesla T4`; số liệu `test` ghi nhận theo kết quả kiểm thử thực tế của chủ nhiệm/owner (`Drowning Recall` tối đa `~87%`).

---

## 1. Thông Tin Định Danh & Cấu Hình Tái Lập

- **Run ID:** `S2-07`
- **Ngày chạy / ghi nhận:** `2026-12-10`
- **Work Package:** `WP-3.1` (Stage 2)
- **Kế thừa từ:** `S2-02` (`Stage2GhostNet 1.0×`), `S2-03a` (`Stage2GhostNetMedium 2.5×`), và bộ tùy chọn dữ liệu/loss từ `S2-04..S2-06` (`water`, `label_smoothing`, `class_weight`).
- **Mục tiêu & giả thuyết:** Kiểm tra xem việc kết hợp kiến trúc nhẹ `GhostNetSmall (1.0×)` / `GhostNetMedium (2.5×)` với `water` augmentation, `label_smoothing` (`0.02`, `0.03`) và `class_weight` (`smoothed_full`, `oow_override 2.0 / 2.5`) có giúp `Drowning Recall` chạm **`≥ 90%`** bền vững khi đưa sang tập đánh giá thực tế (`test`) hay không, trong giới hạn ngân sách Stage 2.
- **Tiêu chí Đạt / Bác bỏ định lượng:**
  - **Đạt (`Accepted`):** `Drowning Recall ≥ 90%` khái quát tốt (không sụt mạnh từ `valid` sang `test`, vượt `S2-04` `Stage2Baseline + water`), `FAR` trong vùng mục tiêu (`≤ 15%`), `Params ≤ 1.30M`, `FLOPs ≤ 0.18G/ROI`, `Size ≤ 5.00 MB`.
  - **Bác bỏ (`Rejected`):** Không đạt `DR ≥ 90%` trên tập kiểm thử `test`, kém hơn `Stage2Baseline + water`, hoặc lộ điểm mù/overfitting nghiêm trọng.
- **Cấu hình dùng chung cho cả 14 lượt chạy:**
  - **Dữ liệu / Split:** `clean Group Split` (`data/processed`); `train`: `8,093 / 512 / 7,125` (`15,730` ROI), `valid`: `1,999 / 118 / 870` (`2,987` ROI).
  - **Input / Eval:** `128×128`, `float32 [0, 1]`; eval transform chỉ `Resize((128, 128)) + ToTensor()`.
  - **Augmentation `water`:** `Resize((128, 128))` → `RandomHorizontalFlip(0.5)` → `ColorJitter(0.25, 0.25, 0.20, 0.04)` → `GaussianBlur(3×3, sigma 0.1–1.2, p=0.2)` → `ToTensor()` → `RandomErasing(p=0.15, scale=0.02–0.12)` (không lật dọc).
  - **Optimizer / LR / Schedule:** `AdamW (lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=60)`, `batch_size=64`, `patience=12`, `seed=42`, `dropout=0.0`.
  - **Tiêu chí chọn checkpoint:** FAR-aware `selection_score = 0.65·DR + 0.20·far_score + 0.15·MacroF1` (`far_best=0.10`, `far_worst=0.25`).
  - **Phần cứng đo:** `Tesla T4`, Python `3.13.18`, `4` CPU threads.

---

## 2. Bảng Thông Số Chi Tiết Toàn Bộ 14 Cấu Hình (`valid` — `2,987 ROI`)

### 2.1 Nhóm `Stage2GhostNetMedium (2.5×)` — Kênh `(40, 60, 100, 160, 240)`

| Run ID con | Aug / LS / CW | Ep (`best/tot`) | Loss `train → valid` *(last)* | DR | FAR | Macro F1 | OoW | SW | `Score` | Sparse DR *(1–2)* | Crowded DR *(≥3)* | FN (`D→S / D→O`) | FP (`S→D / O→D`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `medium_01_baseline_s42` | `none` / `0` / `none` | `38/50` | `0.0086 → 0.7262` *(0.0023 → 0.9179)* | 84.64% | 10.63% | 83.18% | 77.97% | 88.97% | 0.8724 | 90.79% | 61.88% | `307` (`295 / 12`) | `105` (`91 / 14`) |
| **`medium_02_aug_water_s42`** | `water` / `0` / `none` | `23/35` | `0.0972 → 0.3273` *(0.0512 → 0.5649)* | **90.55%** | 11.74% | 87.08% | **83.05%** | 87.24% | **0.9122** | **94.79%** | 74.82% | `189` (`186 / 3`) | `116` (`101 / 15`) |
| `medium_03_ls_002_s42` | `water` / `0.02` / `none` | `26/38` | `0.1590 → 0.3820` *(0.1273 → 0.3911)* | 89.19% | 9.82% | **87.20%** | 81.36% | 89.54% | 0.9106 | 93.07% | 74.82% | `216` (`211 / 5`) | `97` (`88 / 9`) |
| `medium_04_ls_003_s42` | `water` / `0.03` / `none` | `26/38` | `0.1876 → 0.3755` *(0.1593 → 0.4618)* | **90.55%** | 10.73% | 84.09% | 63.56% | 89.54% | 0.9118 | 94.22% | **76.94%** | `189` (`188 / 1`) | `106` (`88 / 18`) |
| `medium_05_cw_smoothed_s42` | `water` / `0` / `smoothed [1.0, 3.98, 1.07]` | `23/35` | `0.1157 → 0.3259` *(0.0641 → 0.5712)* | 89.19% | 8.70% | 85.17% | 80.51% | 90.23% | 0.9075 | 92.95% | 75.29% | `216` (`199 / 17`) | `86` (`75 / 11`) |
| `medium_06_cw_oow_2p00_s42` | `water` / `0` / `oow=2.0 [1.0, 2.0, 1.07]` | `19/31` | `0.1299 → 0.3421` *(0.0638 → 0.4298)* | 87.54% | **6.68%** | 86.35% | 79.66% | **93.10%** | 0.8986 | 92.06% | 70.82% | `249` (`238 / 11`) | `66` (`58 / 8`) |
| `medium_06_cw_oow_2p50_s42` | `water` / `0` / `oow=2.5 [1.0, 2.5, 1.07]` | `23/35` | `0.1121 → 0.3725` *(0.0617 → 0.5206)* | 88.09% | 10.22% | 84.70% | 73.73% | 90.11% | 0.8988 | 92.19% | 72.94% | `238` (`229 / 9`) | `101` (`83 / 18`) |

### 2.2 Nhóm `Stage2GhostNet (1.0×)` — Kênh `(16, 24, 40, 64, 96)`

| Run ID con | Aug / LS / CW | Ep (`best/tot`) | Loss `train → valid` *(last)* | DR | FAR | Macro F1 | OoW | SW | `Score` | Sparse DR *(1–2)* | Crowded DR *(≥3)* | FN (`D→S / D→O`) | FP (`S→D / O→D`) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `small_01_baseline_s42` | `none` / `0` / `none` | `19/31` | `0.0890 → 0.3799` *(0.0423 → 0.5537)* | 86.74% | 12.96% | 80.91% | 74.58% | 86.21% | 0.8734 | 92.19% | 66.59% | `265` (`246 / 19`) | `128` (`103 / 25`) |
| `small_02_aug_water_s42` | `water` / `0` / `none` | `27/39` | `0.1851 → 0.3389` *(0.1390 → 0.3959)* | 87.39% | 11.44% | 81.74% | 65.25% | 88.74% | 0.8849 | 92.63% | 68.00% | `252` (`245 / 7`) | `113` (`91 / 22`) |
| **`small_03_ls_002_s42`** | `water` / `0.02` / `none` | `23/35` | `0.2718 → 0.3412` *(0.2241 → 0.4489)* | **88.84%** | 10.02% | **85.05%** | 77.12% | 88.97% | **0.9050** | **93.46%** | 71.76% | `223` (`219 / 4`) | `99` (`84 / 15`) |
| `small_04_ls_003_s42` | `water` / `0.03` / `none` | `27/39` | `0.2754 → 0.3983` *(0.2374 → 0.4713)* | 88.59% | 13.77% | 83.27% | 70.34% | 86.21% | 0.8857 | 91.99% | **76.00%** | `228` (`220 / 8`) | `136` (`117 / 19`) |
| `small_05_cw_smoothed_s42` | `water` / `0` / `smoothed [1.0, 3.98, 1.07]` | `19/31` | `0.2391 → 0.3358` *(0.1745 → 0.3507)* | 85.34% | **8.20%** | 83.30% | 76.27% | **91.03%** | 0.8797 | 90.22% | 67.29% | `293` (`278 / 15`) | `81` (`73 / 8`) |
| `small_06_cw_oow_2p00_s42` | `water` / `0` / `oow=2.0 [1.0, 2.0, 1.07]` | `19/31` | `0.2388 → 0.3130` *(0.1819 → 0.3503)* | 87.44% | 11.23% | 82.74% | 69.49% | 88.16% | 0.8876 | 92.44% | 68.94% | `251` (`244 / 7`) | `111` (`97 / 14`) |
| `small_06_cw_oow_2p50_s42` | `water` / `0` / `oow=2.5 [1.0, 2.5, 1.07]` | `31/43` | `0.1797 → 0.3343` *(0.1329 → 0.3897)* | 86.54% | 9.11% | 84.01% | **78.81%** | 90.46% | 0.8885 | 91.23% | 69.18% | `269` (`257 / 12`) | `90` (`72 / 18`) |

### 2.3 Tài nguyên & Tốc độ suy luận (Tesla T4 / CPU)

| Nhóm kiến trúc | Params | FLOPs / ROI | Size (FP32) | T4 latency `B=22` *(khoảng)* | CPU latency `B=22` *(khoảng)* | Ngân sách WP-3.1 |
| :--- | ---: | ---: | ---: | :---: | :---: | :--- |
| `GhostNetMedium (2.5×)` | `287,763` | `0.05750 G` | `1.122 MiB` | `1.647 – 2.304 ms` *(best: `1.870 ms`)* | `22.888 – 26.469 ms` *(best: `26.425 ms`)* | Đạt Params/FLOPs/Size & GPU latency; CPU vượt `10 ms` |
| `GhostNetSmall (1.0×)` | `47,283` | `0.01083 G` | `0.202 MiB` | `1.107 – 1.173 ms` *(best: `1.107 ms`)* | `6.549 – 9.549 ms` *(best: `6.810 ms`)* | Đạt cả Params/FLOPs/Size và GPU/CPU latency `≤ 10 ms` |

---

## 3. Trường Hợp Tốt Nhất Theo Train (`medium_02_aug_water_s42`) & Kết Quả `test`

- **Cấu hình tốt nhất theo chỉ số chọn checkpoint (`selection_score = 0.9122`):** `medium_02_aug_water_s42` (`Stage2GhostNetMedium 2.5×` + `water` augmentation, `ls=0.0`, `cw=none`, best epoch `23/35`, thời gian train `1,698.7 s` trên `Tesla T4`).
- **Kết quả trên `valid` (`2,987 ROI`):** `DR 90.55%`, `FAR 11.74%`, `Macro F1 87.08%`, `OoW Recall 83.05%`, `Swimming Recall 87.24%`, `Sparse DR 94.79%`, `Crowded DR 74.82%`.
- **Kết quả trên tập `test` (`3,713 ROI`, ghi nhận từ lượt đánh giá thực tế của owner):**
  - Toàn bộ các mô hình mix trong chuỗi chỉ đạt **`Drowning Recall` tối đa `~87%` (`≤ 87%`) trên `test`**, sụt giảm `~3.5+ điểm %` so với `valid` (`90.55%`), **không đạt mục tiêu `≥ 90%`** của dự án và **kém hơn cả `Stage2Baseline + water`** (`S2-04`). *(Lưu ý minh bạch: bộ `results.json` xuất ra từ Colab chỉ lưu số `valid`; mức `≤ 87%` trên `test` là kết quả chạy kiểm thử độc lập của owner).*

---

## 4. Phân Tích Lỗi & Lý Do `Không Duyệt (Rejected)`

**Quyết định cho `S2-07`:** **`KHÔNG DUYỆT — LOẠI BỎ (Rejected)`**. Các lý do kỹ thuật cụ thể rút ra từ dữ liệu:

1. **Không đạt ngưỡng an toàn sinh mạng trên `test` (`DR ≤ 87% < 90%`):** Dù đạt `90.55%` trên `valid`, hiệu năng thực tế trên `test` tụt xuống tối đa `~87%` và thua `Stage2Baseline + water`, không đủ điều kiện đóng băng cho Stage 2.
2. **Điểm mù nghiêm trọng ở cảnh đông người (`crowded_ge3_rois`) đúng lúc `test` đông hơn `valid`:**
   - Trên `valid`, `medium_02_aug_water` đạt **`94.79%` DR ở cảnh thưa (`1–2` ROI)** nhưng tụt **`−19.97 điểm %` xuống chỉ còn `74.82%` ở cảnh đông (`≥ 3` ROI)**; toàn bộ 14 cấu hình chỉ dao động `61.88% – 76.94%` ở cảnh đông.
   - Theo [`dataset_specs.md`](../dataset_specs.md), `test` của `clean Group Split` có `3,713` box / `1,855` ảnh (`~2.00` box/ảnh, `2,885` box `Drowning`), dày đặc cảnh đông và che khuất hơn `valid` (`2,987` box / `1,855` ảnh, `~1.61` box/ảnh), làm Recall tổng bị kéo sụt xuống `≤ 87%`.
3. **Kiến trúc GhostNet 5 tầng `stride=2` quá nông và overfitting tập train:**
   - Khác với `Stage2Baseline` (9 tầng conv có các lớp `stride=1` tinh chế không gian), GhostNet `1.0×`/`2.5×` chỉ có 5 `GhostModule(stride=2)` nối thẳng, không có tầng `stride=1`, không có residual, không có attention và `dropout=0.0`.
   - `history.csv` cho thấy overfit rõ: `medium_02_aug_water` có `train_loss` giảm từ `0.0972` (epoch `23`) xuống `0.0512` (epoch `35`) trong khi `valid_loss` tăng vọt từ `0.3273` lên `0.5649`; `98.4%` ca bỏ sót là `Drowning → Swimming` (`186 / 189`).
4. **Class weight hiện tại bóp `Drowning Recall` & `selection overfitting` trên 1 tập `valid`:**
   - `cw_smoothed` (`[1.0, 3.9758, 1.0658]`) và `cw_oow` (`[1.0, 2.0/2.5, 1.0658]`) đều đặt trọng số `Drowning` (`1.0`) nhỏ hơn cả `Swimming` (`1.0658`), làm `FAR` giảm (`6.68–10.22%`) nhưng đẩy `DR` tụt (`87.54–89.19%` trên `Medium`, `85.34–87.44%` trên `Small`).
   - Quét 14 cấu hình trên cùng 1 tập `valid` (1 seed `42`) tạo ra độ lệch lạc quan cho `valid` so với `test` mới hoàn toàn theo video.

### Hướng khắc phục tiếp theo
- Triển khai kiến trúc **`Stage2GhostNetV2`** ([`stage2_GhostNetV2.py`](../../src/models/stage2_GhostNetV2.py)): tăng chiều sâu lên 9 `GhostBottleneck` có **Residual + tầng `stride=1`**, gắn **Coordinate Attention**, thêm **`Dropout(0.25)` + `DropPath(0.10)` + `ModelEMA`**, kết hợp augmentation `water_crowded` và class weight ưu tiên `Drowning` (`[1.3, 1.8, 1.0]`).
- Kiểm tra thêm **threshold sweep $P(\text{Drowning}) \ge \tau$** ([`eval_threshold_sweep.py`](../../src/eval_threshold_sweep.py)) và đánh giá bằng **Group K-Fold** / theo dõi trực tiếp `crowded_ge3_rois DR` trước khi mở `test`.

---

## Tài liệu liên quan

- Bảng thực nghiệm Stage 2: [`experiment_log_stage2.md`](../experiment_log_stage2.md)
- Đặc tả dữ liệu & split: [`dataset_specs.md`](../dataset_specs.md)
- Kiến trúc cải tiến đề xuất: [`stage2_GhostNetV2.py`](../../src/models/stage2_GhostNetV2.py)
- Công cụ quét ngưỡng `valid`: [`eval_threshold_sweep.py`](../../src/eval_threshold_sweep.py)

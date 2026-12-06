# Run S1-08: Cổng Chọn Tỷ Lệ Không Gian (`Spatial Scale-Gated DualScale` — `SK-D3MS`, PA 2, `+9.6K` Params / `+0.013` GFLOPs)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-08`
- **Ngày chạy:** `2026-12-06`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-7 (Stage 1 — PA 2 từ kiểm định H4 của S1-06 & S1-07)`
- **Nhánh Git / Commit Base:** `exp/S1-08-scale-gated-dualscale` *(tách từ `main @ 4239ae1`)*
- **Kế thừa từ Run:** `S1-06` (`Stage1MultiScaleDecoupledD3MS` + `Stage1PoolAugmentation` + `Stage1IoUAwareLoss` — `Current Best`)
- **Điểm yếu được chứng minh bằng thống kê từ Run gốc (`S1-06`, kiểm định `H4` trên `2,987` GT):**
  - Nhóm **`Medium (32–96 px)`** chiếm `220/510` (`43.1%`) tổng `poor_loc` với **`75.0%` bị phình `> 1.4×` (`median Area_pred/GT = 2.148×`)**, kéo **`0: Drowning Medium` (`608` GT) xuống chỉ còn `65.30%`** (thấp nhất trong 4 cỡ hộp).
  - Trong `S1-07`, việc kìm nhẹ phình hộp `Drowning Medium` (`51.8% → 47.2%`) đã nâng ngay `Drowning Medium` thêm `+6.41%` ($p=4.3\times 10^{-5}$), chứng minh dư địa thực rất lớn nếu kìm được phình `Medium` mà không làm tổn hại `Large/XLarge`.
- **1 thay đổi duy nhất so với Run gốc (`S1-06`):**
  - Thay 4 khối `DualScaleConvBNSiLUReplicate` trong Head (`reg_stem[0..1]`, `obj_conv1..2`) bằng **`ScaleGatedDualScaleConvBNSiLUReplicate`** trong **`Stage1ScaleGatedDecoupledD3MS` (`--arch d3_scale_gated`, `+9,608` params / `+0.0128 GFLOPs`)** ([`src/models/stage1_decoupled.py`](../../src/models/stage1_decoupled.py)):
    - Gắn cổng chú ý không gian nhẹ `g = 2.0 × softmax(Conv1×1(96→24) → BN → SiLU → Conv1×1(24→2))` tại từng ô `(y, x)` với khởi tạo bảo toàn đồng nhất (`g ≈ [1.0, 1.0]`, tổng `g_local + g_wide ≡ 2.0`).
  - Giữ cố định 100% xương sống `stem_c3 + stage_c4`, đầu ra `5` kênh `[B, 5, 26, 26]`, `Stage1IoUAwareLoss` (`center_scale=2.0`, `sqrt(IoU)` soft target, `pos_weight=6.0`, `box_loss_weight=5.0`), `Stage1PoolAugmentation`, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40)`, `bs=16`, `fp32`, `warmup_epochs=16`, `patience=10`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Cổng chọn tỷ lệ theo từng ô `(y, x)` sẽ dìm nhánh `d=2/3` ở vùng `Medium` nhiều bọt nước (kìm phình `2.148× → ≤ 1.75×`, nâng `0: Drowning Medium ≥ 69.50%`) trong khi vẫn giữ/khuếch đại `d=2/3` cho `Large/XLarge`, đẩy `mAP@50 ≥ 56.80%` và `0: Drowning ≥ 74.50%`.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại `PM/plan.md`)*:**
  - **Đạt (`Accepted`):** `mAP@50 ≥ 56.80%`, `0: Drowning ≥ 74.50%`, `Drowning Medium ≥ 69.50%`, `Medium poor_loc median AR ≤ 1.75×`, `g_wide(XLarge) > g_wide(Medium)` ($p<0.05$), không tụt có ý nghĩa thống kê ở `Small/Large/XLarge/Border`, thỏa trần `STAGE1_BUDGET`.
  - **Bác bỏ (`Rejected`):** `mAP@50 < 56.50%` hoặc `0: Drowning` không tăng / gây suy giảm có ý nghĩa ở nhóm mục tiêu $\implies$ **Bác bỏ `S1-08`, giữ `S1-06` làm `Current Best`**.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1ScaleGatedDecoupledD3MS` (`[B, 5, 26, 26]`, `center_scale=2.0`) + `Stage1IoUAwareLoss(pos_weight=6.0, box_loss_weight=5.0, min_soft_target=0.20, center_scale=2.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Chạy đủ `40/40` epochs (**Best `mAP@50` Epoch = `33`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `precision=fp32`, `num_workers=4`, `seed=42`, `device=mps` (`127.01` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-06`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế:**
  ```bash
  caffeinate -i zsh -c "python3 -m src.train_stage1 --run-id S1-08 --arch d3_scale_gated --loss-type iou_aware --augment pool \
      --device mps --precision fp32 --batch-size 16 --num-workers 4 --epochs 40 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_08_best.pt --summary checkpoints/stage1_s1_08_summary.json && \
  python3 -m scripts.audit_stage1_baseline --run-id S1-08 --device mps --seed 42 --roi-target 4.01 \
      --checkpoint checkpoints/stage1_s1_08_best.pt --out-dir checkpoints/audit_s1_08 && \
  python3 -m scripts.diagnose_stage1_errors --checkpoint checkpoints/stage1_s1_08_best.pt \
      --device mps --seed 42 --out-json checkpoints/audit_s1_08/s1_08_mechanism_diagnosis.json"
  ```
- **File cấu hình & báo cáo (local JSON):** `checkpoints/stage1_s1_08_summary.json`, `checkpoints/audit_s1_08/s1_08_audit_report.json`, `checkpoints/audit_s1_08/s1_08_mechanism_diagnosis.json` & `checkpoints/audit_s1_08/s1_08_statistical_analysis.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_08_best.pt`

---

## 3. Kết Quả Đo Đạc & Kiểm Định Thống Kê (`valid` — `clean Group Split`, Best Epoch = `33`)

### 3.1. Bảng đối chứng tổng thể & phân khúc hiểm (`S1-06` vs `S1-08` kèm Paired McNemar $p$-value)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-06` (`Current Best`) | `S1-08` (`@score=0.25`) | `S1-08` (`@4.01` ROI/ảnh, `thr=0.2670`) | So với `S1-06` (`@4.01` ROI) / McNemar $p$ | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | **`55.82%` / `56.09%`** | `54.72%` / `55.04%` | `54.72%` / `55.04%` | **`-1.10%` / `-1.05%`** | **BÁC BỎ** (mục tiêu `≥ 56.80%`) |
| **Person Recall** | `75.13%` (`2,244/2,987`) | **`75.59%`** (`2,258`, `+0.47%`, $p=0.505$) | `75.26%` (`2,248/2,987`) | `+0.13%` (`+194/-190`, $p = 0.8784$) | Hòa thống kê |
| **Precision (`F1-Score`)** | `30.19%` (`4.01` ROI) | `29.46%` (`4.13` ROI) | `30.22%` (`4.01` ROI) | `+0.03%` ở cùng tải `4.01` ROI | **KHÔNG ĐẠT** (`≥ 30.50%`) |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | **`70.75%`** (`341/482`) | `70.33%` (`339/482`) *(Soft: `71.58%`)* | `70.33%` (`339/482`) | `-0.41%` (`+24/-26`, $p = 0.8877$) | Không đổi |
| **Medium-box Recall (`32–96 px`, `1,186` GT)** | **`75.04%`** (`890/1,186`) | `74.37%` (`882/1,186`) | `74.28%` (`881/1,186`) | `-0.76%` (`+55/-64`, $p = 0.4635$) | Giảm nhẹ |
| **Large-box Recall (`96–160 px`, `693` GT)** | `77.49%` (`537/693`) | **`79.08%`** (`548/693`) | `78.50%` (`544/693`) | `+1.01%` (`+54/-47`, $p = 0.5507$) | Tăng nhẹ (`best_grid_iou` $p=0.0059$) |
| **XLarge-box Recall (`≥ 160 px`, `626` GT)** | `76.04%` (`476/626`) | **`78.12%`** (`489/626`) | `77.32%` (`484/626`) | `+1.28%` (`+61/-53`, $p = 0.5123$) | Tăng (`best_grid_iou` $p=0.0233$) |
| **Image-Border Recall (`E2`, `586` GT)** | `72.01%` (`422/586`) | **`76.62%`** (`449`, `+4.61%`, **$p=0.0073$**) | **`76.45%`** (`448/586`) | **`+4.44%`** (`+61/-35`, **$p = 0.0103$**) | Đột phá có ý nghĩa thống kê |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `68.63%` (`803/1,170`) | **`69.40%`** (`812/1,170`) | `69.32%` (`811/1,170`) | `+0.68%` (`+82/-74`, $p = 0.5753$) | Tăng nhẹ |
| **Recall riêng lớp `0: Drowning` (`1,999` GT)** | **`73.59%`** (`1,471/1,999`) | `73.09%` (`1,461`, `-0.50%`) | `72.79%` (`1,455/1,999`) | **`-0.80%`** (`+134/-150`, $p = 0.3734$) | **BÁC BỎ** (mục tiêu `≥ 74.50%`) |
| **— `0: Drowning Medium` (`608` GT)** | **`65.30%`** (`397/608`) | `62.66%` (`381/608`) | `62.66%` (`381/608`) | **`-2.63%`** (`+34/-50`, $p = 0.1011$) | **ĐẢO CHIỀU NGƯỢC GIẢ THUYẾT** |
| **Recall riêng lớp `2: Swimming` (`870` GT)** | `79.77%` (`694/870`) | **`82.18%`** (`715`, `+2.41%`, **$p=0.0257$**) | `81.84%` (`712/870`) | `+2.07%` (`+50/-32`, $p = 0.0598$) | Tăng có ý nghĩa trên vật biên sạch |
| **Cơ chế `H4`: `Medium poor_loc AR` / `%>1.4×`** | `2.148×` / `75.0%` | `2.302×` / `82.18%` | — | Phình nặng hơn (`Drowning Med` $p \approx 0$) | **BÁC BỎ mục tiêu kìm phình** |
| **Cơ chế cổng `g_wide` (`Small→XLarge`)** | `—` | **`0.6429 → 0.7867 → 0.9544 → 1.0475`** | Spearman `0.71–0.73` (`p ≈ 0`) | Định tuyến kích thước cực rõ nhưng nhầm bọt nước | Đạt cơ chế tổng, sai mục tiêu bọt sóng |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.41M / 3.25G / 5.41MB / 5.55ms` | **`1.42M / 3.26G / 5.45MB / 4.60ms`** (`217 FPS`) | `within_budget = True` | `+9,608` params / `+0.0128G` | **ĐẠT TUYỆT ĐỐI** |

### 3.2. Kiểm định thống kê 5 giả thuyết chẩn đoán (`H1–H5`) trên `S1-08`

| Mã | Giả thuyết kiểm thử | Phép kiểm định | Kết quả thực nghiệm trên `valid` (`N = 2,987` GT) | Kết luận |
| :---: | :--- | :--- | :--- | :---: |
| **`H1`** | Cổng `scale_gate` có định tuyến đúng theo kích thước ở cả 4 tầng, và đối xử với `Drowning Medium` thế nào so với `Swimming Medium`? | Spearman $r(g_{\text{wide}}, \log(\text{Area}))$ + Mann-Whitney U | `reg_stem[1]` ($r=+0.7079, p\approx 0$) và `obj_conv2` ($r=+0.7272, p\approx 0$) học định tuyến cực mạnh. **Nhưng ở cùng cỡ `Medium`**, `Drowning Medium` nhận `g_wide` cao hơn hẳn `Swimming Medium`: `reg_stem[0]` **`1.1871 vs 0.9043`** ($p\approx 0$), `reg_stem[1]` **`0.5838 vs 0.4641`** ($p=2.3\times 10^{-25}$), `obj_conv2` **`1.0067 vs 0.7240`** ($p\approx 0$). | **PHÁT HIỆN CĂN NGUYÊN:** Cổng nhầm quầng bọt nước là vật thể lớn |
| **`H2`** | Phân hóa Recall giữa lớp hành vi và cỡ hộp (`S1-08` vs `S1-06`) | Paired McNemar (`@0.25` & `@4.01 ROI`) | Tăng có ý nghĩa trên `Border` (`+4.44%`, $p=0.0103$) và `2: Swimming` (`+2.41%`, $p=0.0257$); nhưng toàn bộ phần tụt của `0: Drowning` (`-0.80%` ở `@4.01`) tập trung ở **`Drowning Medium` (`-2.63%`, `34` thắng / `50` thua)**. | **XÁC NHẬN phân hóa ngược trên `Drowning Medium`** |
| **`H3`** | Cổng `scale_gate` có thực sự kìm phình hộp `Medium` (`H4`)? | Paired Wilcoxon trên `center_cell_iou`, `best_grid_iou`, `\|log(AR)\|` | `Large` (`center_cell_iou` $p=0.00057$) và `XLarge` (`best_grid_iou` $p=0.0233$) cải thiện rõ rệt, nhưng **`Drowning Medium` suy giảm rất mạnh**: `best_grid_iou` `0.7080 → 0.6910` (**$p \approx 0$**), `\|log(AR)\|` `0.3979 → 0.4269` (**$p \approx 0$**), `% > 1.4×` tăng `51.81% → 56.25%` (`poor_loc`: `2.176× → 2.326×`, `84.7% > 1.4×`). | **BÁC BỎ giả thuyết kìm phình `Medium`** |
| **`H4`** | Vì sao `mAP@50` tụt `-1.10%` dù `Person Recall` tăng `+0.47%`? | Phân rã `TP / Dup_FP / BG_FP` ở đầu bảng PR-curve (`top_500..7434`, `score ≥ 0.95..0.25`) | `S1-08` hội tụ sâu hơn (`ep 33`, `val - train = 0.7866` vs `0.7235` của `S1-06`) và `obj_conv1` khuếch đại `d=2` (`g_wide = 1.52–1.64`), làm **`BG_FP` tại `score ≥ 0.95` tăng gấp `2.86×` (`29 → 83`)** và chèn thêm **`+50 BG_FP` ngay trong `top_1000` (`Precision: 87.60% → 83.30%`, `-4.30%`)**, kéo tụt diện tích PR-curve `mAP@50` `-1.10%`. | **XÁC NHẬN tuyệt đối căn nguyên tụt `mAP@50`** |
| **`H5`** | Kiểm tra trực quan 30 ca lỗi (`worst_15_drowning_fn.png` & `worst_15_background_fp.png`) | Soi 2 lưới 3×5 ảnh lỗi `@0.25` | `worst_15_drowning_fn`: `6/15` siêu nhỏ cảnh đông (`9×20–11×21 px`), `3/15` nạn nhân `Medium` chìm mờ dưới nước (`valid[1020, 1023, 1028]`), `3/15` mép ảnh, `3/15` poster/lóa nước. `worst_15_background_fp`: **`15/15` hộp điểm `0.97–0.99` là người thật bị khuyết nhãn GT** trong tập gốc (`valid[1051, 1050, 1059, 5, 7, 176, 177, 757, 676...]`). | **XÁC NHẬN giới hạn nhiễu nhãn trên `BG_FP` điểm cao** |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm (Empirical Falsification & Decision)

### 4.1. Bài học kiến trúc cốt lõi từ thất bại có kiểm soát `S1-08`
1. **Hiệu ứng "Bẫy Bọt Nước" của cổng chọn tỷ lệ không giám sát (`Unsupervised Spatial Scale Gate`):**
   - Khi không có giám sát hình học trực tiếp lên cổng, `scale_gate` tự học định tuyến theo **diện tích vùng kích thích thị giác** ($r = 0.71–0.73$). Điều này rất tốt cho vật thể có đường biên sắc nét (`2: Swimming +2.41%`, `Border +4.44%`, `Large`, `XLarge`), nhưng lại **phản tác dụng trên `0: Drowning Medium`** vì bọt sóng trắng vùng vẫy bao quanh nạn nhân khiến cổng nhận nhầm là vật thể lớn và bơm thêm `d=2/3` (`1.187 vs 0.904`, $p \approx 0$), làm khung bao phình nặng hơn (`2.176× → 2.326×`).
2. **Đầu bảng PR-curve bị bẻ gãy bởi quá tự tin trên người khuyết nhãn (`BG_FP ≥ 0.95` tăng `2.86×`):**
   - `obj_conv1` mở rộng `g_wide = 1.52–1.64` trên toàn ảnh kết hợp quá khớp muộn (`ep 33`) đẩy hàng loạt người thật bị thiếu nhãn trong ảnh gốc lên `score = 0.95–0.99` (`29 → 83`), làm giảm `-4.30%` Precision trong `top_1000` và kéo `mAP@50` tụt `-1.10%` dù tổng `TP` ở `@4.01 ROI` vẫn nhỉnh hơn (`2,248 vs 2,244`).
3. **Bằng chứng chạm trần tối ưu Head 1-tầng `26×26` (liên hệ Nguyên tắc 7):**
   - Hai vòng liên tiếp tối ưu trên Head đơn lưới `26×26` (`S1-07: -0.34%`, `S1-08: -1.10%`) đều không vượt nổi `S1-06` (`55.82% / 56.09%`), trong khi lỗi mù hoàn toàn `complete_miss` (`180` ca, `70%` ở cảnh đông `Crowded` và `6–9/15` ca tệ nhất rộng chỉ `6–15 px < stride 16 px`) là **giới hạn vật lý của bước nhảy `stride = 16 px`** không thể giải quyết bằng tinh chỉnh Head `26×26`.

### 4.2. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy đầy đủ kiểm định `H1–H5` (Spearman, Mann-Whitney, McNemar, Wilcoxon, PR-curve head breakdown) và vượt qua `102/102` unit tests.
- [x] Thỏa mãn trần cứng `STAGE1_BUDGET`: `1.4175M` params, `3.264 GFLOPs`, `5.45 MB`, `4.60 ms/frame` (`217 FPS`).
- [x] Người thực hiện hiểu rõ căn nguyên toán học của thất bại và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`LOẠI BỎ — Giữ nguyên mốc Current Best = S1-06 (Rejected)`**
  - *Lý do:* `S1-08` làm giảm `mAP@50` (`55.82% → 54.72%`, Soft-NMS `56.09% → 55.04%`), giảm `0: Drowning Recall` (`73.59% → 73.09%`, `@4.01 ROI: 72.79%`) và làm phình nặng hơn nhóm `Drowning Medium` (`51.8% → 56.3%`, $p \approx 0$). Giữ **`S1-06`** làm **`Current Best`**.
- **Định hướng vòng thử nghiệm kiến trúc cuối cùng (`S1-09` — `PA 3`, theo lựa chọn PM):**
  - Rời khỏi không gian tinh chỉnh Head đơn lưới `26×26` (đã chạm lợi suất giảm dần) để mở **1 vòng kiểm định đa độ phân giải cuối cùng kế thừa từ `S1-06`**: **`PA 3 — 2-Head Lightweight FPN (P3 52×52 + P4 26×26) + IoU-Aware`** nhằm đánh thẳng vào nút thắt vật lý `H6` (`Crowded -10.67%`, $p < 10^{-10}$, và nhóm siêu nhỏ `6–15 px` nhỏ hơn `stride 16 px`) đồng thời khắc phục tận gốc lỗi phân mảnh tay/đầu của `S1-03` nhờ `Stage1IoUAwareLoss`.

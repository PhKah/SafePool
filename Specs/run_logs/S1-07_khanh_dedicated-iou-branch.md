# Run S1-07: Tách Nhánh Dự Đoán `IoU` Độc Lập (`Dedicated IoU Branch` — PA 1, `+97` Params / `+0.0001` GFLOPs)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-07`
- **Ngày chạy:** `2026-12-06`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-6 (Stage 1 — PA 1 từ kiểm định H5 của S1-06)`
- **Nhánh Git / Commit Base:** `exp/S1-07-dedicated-iou-branch` *(tách từ `exp/S1-06-multiscale-decoupled-head @ b188bfb`)*
- **Kế thừa từ Run:** `S1-06` (`Stage1MultiScaleDecoupledD3MS` + `Stage1PoolAugmentation` + `Stage1IoUAwareLoss` — `Current Best`)
- **Điểm yếu được chứng minh bằng thống kê từ Run gốc (`S1-06`, kiểm định `H5` trên `2,987` GT):**
  - Tương quan giữa điểm tự tin và độ khít thực tế tại ô dương bị ghìm cứng ở **`Pearson r = 0.3119`** qua 3 đời liên tiếp (`S1-04: 0.335 → S1-05: 0.328 → S1-06: 0.312`).
  - Trong `510` ca `poor_loc` (`0.25 ≤ IoU < 0.50`), lưới `676` ô thô đã có sẵn hộp đạt `IoU ≥ 0.50, score ≥ 0.25` cho **`192` ca (`37.65%`)** nhưng bị `NMS Rank Inversion` xóa nhầm; kèm **`1,880` hộp kép quanh GT**.
- **1 thay đổi duy nhất so với Run gốc (`S1-06`):**
  - Gắn thêm **1 nhánh đầu ra `iou_out = Conv2d(96 → 1, k=1, bias=0.0)`** lên đặc trưng biên `reg_feat` trong **`Stage1MultiScaleDecoupledD3MSIoU` (`--arch d3_multiscale_iou`, `[B, 6, 26, 26]`, `+97` params / `+0.0001 GFLOPs`)** ([`src/models/stage1_decoupled.py`](../../src/models/stage1_decoupled.py)), đi kèm **`Stage1DedicatedIoULoss` (`--loss-type iou_branch`)** ([`src/models/stage1_iou_loss.py`](../../src/models/stage1_iou_loss.py)):
    - `obj_logit`: học nhị phân sạch `0/1` (`pos_weight = 6.0`).
    - `iou_logit`: chỉ học trên các ô dương bằng `BCEWithLogitsLoss(iou_logit_pos, iou.detach().clamp(0, 1))` (`iou_loss_weight = 2.0`, không `pos_weight`).
    - Giải mã 6 kênh tương thích ngược: `score = sigmoid(obj_logit) * sigmoid(iou_logit)`.
  - Giữ cố định 100% xương sống `stem_c3 + stage_c4`, 4 lớp `DualScaleConvBNSiLUReplicate` (`d=1 + d=2/3 replicate`), hồi quy hộp `5.0 × (SmoothL1(beta=0.1) + (1 - CIoU))` (`center_scale=2.0`), `Stage1PoolAugmentation`, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40)`, `bs=16`, `fp32`, `warmup_epochs=16`, `patience=10`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Tách riêng mục tiêu `P(person)` và `E[IoU | person]` sẽ giải phóng nhánh `iou_out` khỏi áp lực `pos_weight=6.0` và `~670` ô nền, kéo `Pearson r(score, IoU)` lên `≥ 0.48`, cắt `NMS Rank Inversion` xuống `≤ 145` và nâng `mAP@50 ≥ 57.00%` với `+97` params.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại `PM/plan.md`)*:**
  - **Đạt (`Accepted`):** `Pearson r(score, IoU) ≥ 0.48`, `NMS Rank Inversion ≤ 145`, `duplicate_cluster ≤ 1,650`, `mAP@50 ≥ 57.00%`, `Precision (@0.25) ≥ 32.00%`, `0: Drowning Recall ≥ 74.50%`, thỏa trần `STAGE1_BUDGET`.
  - **Bác bỏ (`Rejected`):** Không đạt các ngưỡng trên hoặc làm tụt `mAP@50` / `0: Drowning Recall` $\implies$ **Bác bỏ `S1-07`, giữ `S1-06` làm `Current Best`**.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1MultiScaleDecoupledD3MSIoU` (`[B, 6, 26, 26]`, `center_scale=2.0`) + `Stage1DedicatedIoULoss(pos_weight=6.0, box_loss_weight=5.0, iou_loss_weight=2.0, center_scale=2.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `29`**, **Best `mAP@50` Epoch = `19`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `precision=fp32`, `seed=42`, `device=mps` (`77.97` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-06`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế:**
  ```bash
  caffeinate -i zsh -c "python3 -m src.train_stage1 --run-id S1-07 --arch d3_multiscale_iou --loss-type iou_branch --augment pool \
      --device mps --precision fp32 --batch-size 16 --epochs 40 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_07_best.pt --summary checkpoints/stage1_s1_07_summary.json && \
  python3 -m scripts.audit_stage1_baseline --run-id S1-07 --device mps --seed 42 --roi-target 4.01 \
      --checkpoint checkpoints/stage1_s1_07_best.pt --out-dir checkpoints/audit_s1_07 && \
  python3 -m scripts.diagnose_stage1_errors --checkpoint checkpoints/stage1_s1_07_best.pt \
      --device mps --seed 42 --out-json checkpoints/audit_s1_07/s1_07_mechanism_diagnosis.json"
  ```
- **File cấu hình & báo cáo (local JSON):** `checkpoints/stage1_s1_07_summary.json`, `checkpoints/audit_s1_07/s1_07_audit_report.json`, `checkpoints/audit_s1_07/s1_07_mechanism_diagnosis.json` & `checkpoints/audit_s1_07/s1_07_statistical_analysis.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_07_best.pt`

---

## 3. Kết Quả Đo Đạc & Kiểm Định Thống Kê (`valid` — `clean Group Split`, Best Epoch = `19`)

### 3.1. Bảng đối chứng tổng thể & phân khúc hiểm (`S1-06` vs `S1-07` kèm Paired McNemar $p$-value)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-06` (`Current Best`) | `S1-07` (`@score=0.25`) | `S1-07` (`@4.01` ROI/ảnh, `thr=0.1711`) | So với `S1-06` (`@4.01` ROI) / McNemar $p$ | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | **`55.82%` / `56.09%`** | `55.48%` / `55.53%` | `55.48%` / `55.53%` | **`-0.34%` / `-0.56%`** | **BÁC BỎ** (mục tiêu `≥ 57.00%`) |
| **Person Recall** | **`75.13%`** (`2,244/2,987`) | `72.41%` (`2,163`, `-2.71%`, $p=6.4\times 10^{-5}$) | `75.06%` (`2,242/2,987`) | `-0.07%` (`+190/-192`, $p = 0.9592$) | Hòa tuyệt đối ở cùng tải |
| **Precision (`F1-Score`)** | `30.19%` (`F1: 43.07%`) | `35.54%` (`F1: 47.68%`, `3.28` ROI) | `30.14%` (`F1: 43.01%`) | `-0.05%` ở cùng `4.01` ROI/ảnh | Tăng `@0.25` chỉ do dịch thang điểm |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | **`70.75%`** (`341/482`) | `68.46%` (`330/482`) | `68.46%` (`330/482`) | `-2.28%` (`+21/-32`, $p = 0.1690$) | Giảm nhẹ (chưa có ý nghĩa thống kê) |
| **Medium-box Recall (`32–96 px`, `1,186` GT)** | `75.04%` (`890/1,186`) | `76.90%` (`912`, `+1.85%`, $p=0.061$) | **`78.58%`** (`932/1,186`) | **`+3.54%`** (`+84/-42`, **$p = 0.00023$**) | Cải thiện rất mạnh (`H3`) |
| **Large-box Recall (`96–160 px`, `693` GT)** | **`77.49%`** (`537/693`) | `71.28%` (`494`, `-6.20%`, $p=1.8\times 10^{-5}$) | `74.03%` (`513/693`) | **`-3.46%`** (`+35/-59`, **$p = 0.01721$**) | Tụt có ý nghĩa thống kê (`H3`) |
| **XLarge-box Recall (`≥ 160 px`, `626` GT)** | **`76.04%`** (`476/626`) | `68.21%` (`427`, `-7.83%`, $p=1.4\times 10^{-5}$) | `74.60%` (`467/626`) | `-1.44%` (`+50/-59`, $p = 0.4437$) | Tụt `@0.25` do dịch ngưỡng; hòa ở `@4.01` |
| **Image-Border Recall (`E2`, `586` GT)** | **`72.01%`** (`422/586`) | `65.70%` (`385`, `-6.31%`, $p=0.00057$) | `71.33%` (`418/586`) | `-0.68%` (`+48/-52`, $p = 0.7644$) | Bảo toàn ở cùng tải |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | **`68.63%`** (`803/1,170`) | `65.64%` (`768`, `-2.99%`, $p=0.0108$) | `68.29%` (`799/1,170`) | `-0.34%` (`+85/-89`, $p = 0.8202$) | Không đổi |
| **Recall riêng lớp `0: Drowning` (`1,999` GT)** | **`73.59%`** (`1,471/1,999`) | `70.54%` (`1,410`, `-3.05%`, $p=0.00046$) | `73.54%` (`1,470/1,999`) | `-0.05%` (`+140/-141`, $p = 1.0000$) | **KHÔNG ĐẠT** (`≥ 74.50%`) |
| **— `0: Drowning Medium` (`608` GT)** | `65.30%` (`397/608`) | `69.74%` (`424`, `+4.44%`, $p=0.0045$) | **`71.71%`** (`436/608`) | **`+6.41%`** (`+64/-25`, **$p = 4.3 \times 10^{-5}$**) | Điểm sáng duy nhất bứt phá |
| **— `0: Drowning Large` (`483` GT)** | **`75.16%`** (`363/483`) | `68.74%` (`332`, `-6.42%`, $p=0.00037$) | `71.22%` (`344/483`) | **`-3.93%`** (`+26/-45`, **$p = 0.0319$**) | Hiệu ứng phụ triệt tiêu tăng trưởng `Medium` |
| **Cơ chế `H5`: `Pearson r(pred_iou)` / `r(score)`** | `—` / `0.3119` | **`0.5096`** / `0.3422` | **`0.5096`** / `0.3422` | Nhánh riêng **ĐẠT**; điểm trộn **KHÔNG ĐẠT** | Sụp đổ tương quan khi nhân `obj × iou` |
| **Cơ chế `H5`: `NMS Rank Inversion` / `dup_cluster`** | `192` / `1,880` | `202` / `1,449` *(giảm ROI)* | `214` / `1,965` | `+22` đảo hạng / `+85` hộp kép ở `@4.01` | **KHÔNG ĐẠT** (`≤ 145` / `≤ 1,650`) |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.41M / 3.25G / 5.41MB / 5.55ms` | **`1.41M / 3.25G / 5.41MB / 5.13ms`** (`195 FPS`) | `within_budget = True` | `+97` params / `+0.0001G` | **ĐẠT TUYỆT ĐỐI** |

### 3.2. Kiểm định thống kê 5 giả thuyết chẩn đoán (`H1–H5`) trên `S1-07`

| Mã | Giả thuyết kiểm thử | Phép kiểm định | Kết quả thực nghiệm trên `valid` (`N = 2,987` GT) | Kết luận |
| :---: | :--- | :--- | :--- | :---: |
| **`H1`** | Tụt Recall tại `@0.25` do dịch thang điểm `obj × iou` hay mất năng lực mô hình? | Paired McNemar (`@0.25` vs `@4.01 ROI`, `thr=0.1711`) | Tại `@4.01` ROI, tổng thể hòa (`75.06% vs 75.13%`, $p=0.9592$), `Drowning` hòa (`p=1.0`), `Border` hòa (`p=0.764`), `XLarge` hòa (`p=0.444`); **phân cực rõ theo cỡ hộp**: `Drowning Medium` tăng **`+6.41%` ($p=4.3\times 10^{-5}$)** nhưng `Large` tụt **`-3.46%` ($p=0.0172$)**. | **XÁC NHẬN dịch thang + phân cực cỡ hộp** |
| **`H2`** | Trộn điểm `obj × iou` (1:1) đang làm nhiễu `obj` phá hỏng xếp hạng `r=0.5096` của `pred_iou`? | Quét hậu kiểm `obj^(1-α) × iou^α` & `obj × iou^β` trên checkpoint `S1-07` | `obj` đơn lẻ chỉ đạt `mAP@50 = 51.63%` (`r=0.2489`). Đỉnh tại `obj^0.65 × iou^0.35` đạt `mAP@50 = 55.99%` (Soft `56.01%`); `sqrt(obj×iou)` đạt `55.97%` (`+0.49%` so với `55.48%` do `obj×iou` có `p10=0.0474 < 0.05` bị cắt sớm ở bộ lọc tiền NMS!). Tuy nhiên `NMS Rank Inversion` vẫn `210–215`. | **XÁC NHẬN 1 phần** (không đủ vượt `57%` bằng hậu kiểm) |
| **`H3`** | `iou_out(reg_feat)` backprop không `.detach()` làm méo định vị hộp trong `reg_stem`? | Paired Wilcoxon trên `center_cell_iou`, `best_grid_iou`, `\|log(AR)\|` | `Large` suy giảm thật sự: `center_cell_iou` `0.7181 → 0.7069` (**$p=8\times 10^{-5}$**), `best_grid_iou` `0.7858 → 0.7777` ($p=0.0082$), sai số tỷ lệ diện tích `\|log(AR)\|` tăng `0.273 → 0.302` (**$p=10^{-6}$**); `XLarge` phình `>1.4×` tăng `19.3% → 26.7%`. Ngược lại `Drowning Medium` giảm phình (`51.8% → 47.2%`, `best_grid_iou` $p=0.00042$). | **XÁC NHẬN nhiễu gradient vào `reg_stem`** |
| **`H4`** | Vì sao `Pearson r` sụp từ `0.5096 → 0.3422` và hội tụ sớm ở `ep 19`? | Giải phẫu phân bố `obj` vs `pred_iou` theo cỡ hộp & `TP/Dup/BG` | (1) `std(obj) = 0.3476` lớn gấp **`3.56×`** `std(pred_iou) = 0.0976`; trên `XLarge`, **`r_obj = -0.0683` (ÂM!)** trong khi `r_iou = +0.4761` $\implies$ tích `r_prod = +0.0017` (mất sạch tín hiệu `IoU`!). (2) Vì `iou_out` chỉ học trên ô dương, `58.16%` ô nền `IoU=0` vẫn có `pred_iou > 0.50` (`mean=0.5251`, `BG_FP mean=0.6855`), không thể dìm `FP`. (3) Từ `ep 20→29`, `obj` nhị phân cứng đẩy quá khớp sớm (`val_mAP@50` kẹt dù `Recall` tăng `75.03%`). | **XÁC NHẬN căn nguyên kép** |
| **`H5`** | Kiểm tra 30 ảnh lỗi trực quan (`worst_15_drowning_fn.png` & `worst_15_background_fp.png`) | Soi lưới 3×5 ảnh lỗi `@0.25` | `15/15` `FN` tệ nhất là `complete_miss (IoU=0)`: `9/15` nạn nhân siêu nhỏ cảnh đông (`6×24 → 15×24 px`), `3/15` cắt mép ảnh, `3/15` bọt nước/lóa sáng/poster. `14–15/15` "FP nền" điểm cao nhất (`0.76–0.79`) tiếp tục là **người thật bị khuyết nhãn GT** trong `drowning53_mp4` / `drowning54_mp4`. | **XÁC NHẬN không sinh lỗi nền mới** |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm (Empirical Falsification & Decision)

### 4.1. Bài học kỹ thuật sâu sắc từ thất bại có kiểm soát `S1-07`
Thực nghiệm `S1-07` chứng minh **nửa đầu giả thuyết là ĐÚNG ở cấp đặc trưng** (chỉ thêm `97` tham số đã nâng tương quan dự đoán `IoU` riêng biệt lên **`Pearson r = 0.5096`**, vượt ngưỡng `≥ 0.48` và vượt xa `0.3119` của `S1-06`), nhưng **bác bỏ cấu trúc ghép `hard-binary obj × un-detached positive-only iou` vì 3 cơ chế toán học rõ ràng**:
1. **Rút `sqrt(IoU)` khỏi `obj` phá hủy cân bằng xếp hạng trên vật thể lớn:** `obj` nhị phân cứng (`pos_weight = 6.0`) có độ lệch chuẩn lớn gấp `3.56×` nhánh `iou_out` và tương quan âm (`r = -0.0683`) với `IoU` ở nhóm `XLarge`, hoàn toàn nuốt chửng tín hiệu `r = +0.4761` của `pred_iou` khi nhân `obj × iou`.
2. **Nhánh `iou_out` chỉ huấn luyện trên ô dương bị thu hẹp dải động (`[0.59, 0.81]`) và mù vùng nền (`mean = 0.525` tại `IoU = 0`):** Không đủ biên độ để đàn áp `duplicate_cluster` (`1,965` ở `@4.01` ROI) hay `background_noise`, đồng thời phép nhân `obj × iou` làm tụt `p10` xuống `0.0474 < 0.05` khiến bộ lọc tiền NMS xóa sớm `~0.5%` `mAP@50`.
3. **Truyền ngược không `.detach()` từ `iou_loss` vào `reg_stem` gây nhiễu định vị `Large/XLarge`:** Dù vô tình giúp `Drowning Medium` tăng mạnh `+6.41%` ($p = 4.3\times 10^{-5}$), gradient từ `iou_loss` làm tụt `Large` (`-3.46%`, $p=0.0172$; `abs_log_area_ratio` $p=10^{-6}$), triệt tiêu ròng toàn bộ lợi ích.

### 4.2. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy đầy đủ kiểm định `H1–H5` (McNemar, Wilcoxon, post-hoc fusion sweep) và vượt qua `99/99` unit tests.
- [x] Thỏa mãn trần cứng `STAGE1_BUDGET`: `1.408M` params, `3.2513 GFLOPs`, `5.41 MB`, `5.13 ms/frame` (`195 FPS`).
- [x] Người thực hiện hiểu rõ căn nguyên toán học của thất bại và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`LOẠI BỎ — Giữ nguyên mốc Current Best = S1-06 (Rejected)`**
  - *Lý do:* `S1-07` giảm `mAP@50` (`55.82% → 55.48%`, Soft-NMS `56.09% → 55.53%`), không giảm `NMS Rank Inversion` (`192 → 202/214`) hay `duplicate_cluster` (`1,880 → 1,965` ở `@4.01` ROI), và làm suy giảm có ý nghĩa thống kê trên nhóm `Large` ($p=0.0172$). Giữ **`S1-06`** (`mAP@50 = 55.82%` / Soft `56.09%`, `Recall = 75.13%`, `Drowning = 73.59%`, `1.41M / 3.25G`) làm **`Current Best`**.
- **Định hướng cho vòng tiếp theo (`S1-08`, kế thừa trực tiếp từ `Current Best = S1-06`):**
  1. **Phương án ưu tiên 1 — `PA 2: Spatial Scale-Gated DualScale (SK-D3MS)`:** Đánh thẳng vào nút thắt hình học đã kiểm chứng ở cả `S1-06` lẫn `S1-07` (`Medium` bị phình `2.148×`, `Drowning Medium = 65.30%`) mà không động chạm hay gây nhiễu cho nhánh `Large/XLarge` nhờ cổng chú ý không gian nhẹ chọn tỷ lệ `d=1` vs `d=2/3` theo từng ô (`~+0.04M` params / `+0.05G`).
  2. **Phương án ưu tiên 2 — `S1-07b (Calibrated Detached IoU Head)`:** Chỉ thử nếu muốn khai thác triệt để phát hiện `r_iou = 0.5096` của `S1-07`: giữ nguyên soft target `sqrt(IoU)` của `S1-06` cho `obj`, `.detach()` đầu vào `iou_out(reg_feat.detach())` để bảo vệ `Large/XLarge`, kết hợp giải mã trung bình nhân `obj^(1-α) × iou^α` (`α ≈ 0.35–0.50`, tránh rớt ngưỡng `0.05`) và thêm mẫu âm cứng cho `iou_out`.
  3. **Phương án ưu tiên 3 — `PA 3: 2-Head FPN (52×52 + 26×26) + IoU-Aware`:** Đánh trực diện vào `H6` (`Crowded -10.67%`, $p < 10^{-10}$, và `9/15` ca `complete_miss` siêu nhỏ `6–15 px` vẫn tồn tại y nguyên qua cả `S1-06` lẫn `S1-07`).

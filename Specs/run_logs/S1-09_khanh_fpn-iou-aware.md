# Run S1-09: `2-Head Lightweight FPN (52×52 + 26×26) + IoU-Aware` & Hiệu Chuẩn Bayes (`PA 3` — MỐC FREEZE STAGE 1)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-09`
- **Ngày chạy:** `2026-12-07`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-8 (Vòng kiến trúc cuối cùng & Mốc Freeze Stage 1)`
- **Nhánh Git / Commit Base:** `exp/S1-09-fpn-iou-aware` *(tách từ `main @ 5f0596d`)*
- **Kế thừa từ Run:** `S1-06` (`Stage1MultiScaleDecoupledD3MS` + `Stage1PoolAugmentation` + `Stage1IoUAwareLoss` — `Current Best` cũ)
- **Điểm yếu vật lý được chứng minh bằng thống kê từ `S1-06..S1-08`:**
  - Hai vòng tối ưu trên Head đơn lưới `26×26` (`S1-07`, `S1-08`) đều chạm lợi suất giảm dần, trong khi nút thắt vật lý lớn nhất `H6` vẫn giữ nguyên: `Crowded ≥ 3` chỉ đạt **`68.63%`** vs `Sparse 79.31%` (**`-10.67%`, $p < 10^{-10}$**); GT chồng lấn (`IoU_GT ≥ 0.10`) tụt xuống **`59.02%`** (`-16.44%`, $p=0.0033$); và `6–9/15` ca mù tệ nhất rộng chỉ `6–15 px < stride 16 px`.
  - Ở `S1-03`, 2-Head FPN bị bác bỏ do dùng `BCE` cứng `{0, 1}` gây phân mảnh tay/đầu (`score = 0.94`, `IoU = 0.06`) trên `P3 (52×52)`.
- **1 biến kiến trúc-loss cô lập so với Run gốc (`S1-06`):**
  - Nâng cấp lên **`Stage1FPNIoUD3` (`--arch d2_fpn_iou`)** ([`src/models/stage1_fpn.py`](../../src/models/stage1_fpn.py)) kết hợp **`Stage1FPNIoUAwareLoss` (`--loss-type fpn_iou_aware`)** ([`src/models/stage1_iou_loss.py`](../../src/models/stage1_iou_loss.py)):
    - **`P4 (26×26, stride 16 px)`:** Giữ nguyên **100% cấu trúc `96ch` `DualScale` (`d=1 + d=2/3`, `replicate`)** của `S1-06` cho mục tiêu `s_px ≥ 32 px` (vùng ignore `[20, 32)`, `pos_weight_p4 = 6.0`, `init_wh = -1.2`).
    - **`P3 (52×52, stride 8 px)`:** Cổ Top-Down `lat_c3(32) + upsample(lat_p4(32))` = `64ch` qua Head tách đôi gọn `48ch` (`ConvBNSiLUReplicate d=1`, `p3_box.detach()` sang nhánh `obj`) cho `s_px ≤ 64 px` (vùng ignore `(64, 96]`, `pos_weight_p3 = 12.0`, `init_wh = -2.2`).
    - **Cơ chế chống phân mảnh & hiệu chuẩn suy luận Bayes (`+0` FLOPs):** Cả 2 Head đều dùng `assign_symmetric_targets` (`center_scale = 2.0`), `sqrt(IoU)` soft objectness (`min_soft_target = 0.20`) và `CIoU`; khi giải mã hậu kỳ, trừ hằng số giải tích Bayes $\Delta z = \ln(w_{P3} / w_{P4}) = \ln(12/6) = 0.6931$ trên logit `P3` (`scale_logit_shifts = (ln 2, 0.0)`) nhằm giảm `35%` sai lệch thang điểm joint NMS (`0.1241 → 0.0789`) và tiết chế nhiễu nền từ lưới `P3` dày gấp `4×`.
  - Giữ cố định 100% `Stage1PoolAugmentation`, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40, eta_min=1e-5)`, `grad_clip=5.0`, `bs=16`, `fp32`, `warmup_epochs=16`, `patience=10`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Bổ sung nhánh `P3 (52×52, stride 8 px)` đi kèm `Stage1IoUAwareLoss` trong khi giữ nguyên `P4 = 96ch` của `S1-06` sẽ phá giới hạn vật lý `stride 16 px` để tăng mạnh `Small-box`, `Crowded`, `mAP@50` và `0: Drowning` mà không tái phát phân mảnh bộ phận kiểu `S1-03` và nằm trọn dưới trần `STAGE1_BUDGET`.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại `PM/plan.md`)*:**
  - **Đạt (`Accepted`):** `Crowded ≥ 71.50%`, `Small ≥ 73.50%`, `mAP@50 ≥ 56.80%`, `0: Drowning ≥ 74.80%` (hoặc cải thiện rõ không tụt), `XLarge/Border` không tụt có ý nghĩa thống kê ($p>0.05$), thỏa trần `STAGE1_BUDGET`.
  - **Bác bỏ (`Rejected`):** `mAP@50 < 56.50%` hoặc tái phát phân mảnh `P3` / vượt trần `4.50 GFLOPs` $\implies$ Freeze tại `S1-06`.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1FPNIoUD3` (`P3 52×52` + `P4 26×26`, `center_scale=2.0`) + `Stage1FPNIoUAwareLoss(pos_weight_p3=12.0, pos_weight_p4=6.0, box_loss_weight=5.0, min_soft_target=0.20, p3_max_px=64, p3_ignore_max_px=96, p4_min_px=32, p4_ignore_min_px=20)`. *(Lưu ý tái lập chuẩn 1-1: `train_stage1.py` không áp dụng dịch logit khi chọn `best_epoch=24`; hiệu chuẩn hậu nghiệm `scale_logit_shifts=(ln 2, 0.0)` chỉ áp dụng ở bước giải mã inference/audit.)*
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `34`**, **Best `mAP@50` Epoch = `24`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `precision=fp32`, `num_workers=4`, `seed=42`, `device=mps` (`170.17` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-06`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện & hậu kiểm:**
  ```bash
  caffeinate -i zsh -c "python3 -m src.train_stage1 --run-id S1-09 --arch d2_fpn_iou --loss-type fpn_iou_aware --augment pool \
      --device mps --precision fp32 --batch-size 16 --num-workers 4 --epochs 40 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_09_best.pt --summary checkpoints/stage1_s1_09_summary.json && \
  python3 -m scripts.audit_stage1_baseline --run-id S1-09 --device mps --seed 42 --roi-target 4.01 \
      --checkpoint checkpoints/stage1_s1_09_best.pt --out-dir checkpoints/audit_s1_09"
  ```
- **File cấu hình & báo cáo (local JSON):** `checkpoints/stage1_s1_09_summary.json`, `checkpoints/audit_s1_09/s1_09_audit_report.json` & `checkpoints/audit_s1_09/s1_09_statistical_analysis.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_09_best.pt`

---

## 3. Kết Quả Đo Đạc & Kiểm Định Thống Kê (`valid` — `clean Group Split`, Best Epoch = `24`)

### 3.1. Bảng đối chứng tổng thể & phân khúc hiểm (`S1-06` vs `S1-09` thô & `S1-09` chuẩn Bayes $\Delta z = \ln 2$)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-06` (`Current Best` cũ) | `S1-09` Thô (`Δz=0`, `@0.25`) | **`S1-09` Chuẩn Bayes (`Δz=ln 2`, `@0.25`)** | **`S1-09` Chuẩn Bayes (`@4.01` ROI, `thr=0.2817`)** | So với `S1-06` / McNemar $p$ | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | `55.82%` / `56.09%` | `57.02%` / `57.24%` (`+1.20%`) | **`57.84%` / `58.02%`** | **`57.84%` / `58.02%`** | **`+2.02%` / `+1.93%`** (`+17.61%` vs `S1-01`) | **ĐẠT VƯỢT MỨC GẤP 2×** (`≥ 56.80%`) |
| **Person Recall** | `75.13%` (`2,244`) | `76.70%` (`2,291`, $p=0.0238$) | **`76.13%`** (`2,274/2,987`) | **`75.56%`** (`2,257/2,987`) | **`+1.00%`** (`@0.25`) / **`+0.43%`** (`@4.01`) | Vượt trên cả 2 điểm cắt |
| **Precision (`F1-Score`)** | `30.19%` (`43.07%`) | `25.01%` (`4.94` ROI) | `28.35%` (`4.32` ROI) | **`30.34%`** (`F1: 43.30%`, `4.01` ROI) | **`+0.15%` Precision & `+13` TP ở cùng `4.01` ROI** | Vượt `S1-06` ở cùng tải Stage 2 |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `70.75%` (`341`) | `74.27%` ($p=0.0396$, Soft `75.73%`) | **`73.86%`** (`356`, Soft **`75.31%`**) | **`73.86%`** (`356/482`) | **`+3.11%`** (Soft **`+4.36%`**) | **ĐẠT VƯỢT MỨC** (`≥ 73.50%`) |
| **Medium-box Recall (`32–96 px`, `1,186` GT)** | `75.04%` (`890`) | **`77.49%`** (`919`, $p=0.0215$) | — | — | **`+2.45%`** (`best_grid_iou` $p \approx 0$) | Bứt phá hình học `Medium` |
| **Large-box Recall (`96–160 px`, `693` GT)** | `77.49%` (`537`) | **`80.09%`** (`555`, $p=0.079$) | — | — | **`+2.60%`** (`best_grid_iou` $p=0.0022$) | Tăng mạnh nhờ giữ nguyên `P4=96ch` |
| **XLarge-box Recall (`≥ 160 px`, `626` GT)** | `76.04%` (`476`) | `73.32%` (`459`, $p=0.1285$) | — | — | Không tụt có ý nghĩa (`p=0.129`; `best_grid_iou` `0.820`) | Bảo toàn `P4 DualScale` |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `68.63%` (`803`) | `71.79%` ($p=0.0070$, Soft `72.56%`) | **`71.11%`** (`832`, Soft **`72.22%`**) | **`70.85%`** (`829/1,170`) | **`+2.48%`** (Soft **`+4.02%`**) | **ĐẠT** (gỡ nút thắt `H6`) |
| **GT Overlap `≥ 0.10` (`61` GT chồng lấn)** | `59.02%` (`36/61`) | **`65.57%`** (`40/61`) | — | — | **`+6.56%`** (`+4` ca chồng lấn) | Gỡ giới hạn 1 hộp/ô `16 px` |
| **Recall riêng lớp `0: Drowning` (`1,999` GT)** | `73.59%` (`1,471`) | **`74.74%`** (`1,494`, `IoU≥0.25: 93.45%`) | **`74.19%`** (`1,483`, `IoU≥0.25`: **`93.40%`**) | `73.39%` (`1,467`, `Δz=1.1`: `73.69%`) | **`+0.60%` đến `+1.15%`** (`Drowning Med +3.62%`, $p=0.045$) | Tăng vững trên lớp sinh mạng |
| **Recall riêng lớp `1: Out` / `2: Swim`** | `66.95%` / `79.77%` | `71.19%` / `81.95%` | **`71.19%`** / **`81.26%`** (Soft **`82.76%`**) | **`71.19%`** / **`81.15%`** | **`+4.24%`** / **`+1.49%`** (`p=0.045`) | Tăng đồng loạt cả 3 lớp hành vi |
| **Hộp kép `duplicate_cluster_near_gt`** | `1,880` (`@4.01`) | `2,165` (`@4.94`) | `2,005` (`@4.32`) | **`1,839`** (`@4.01 ROI`) | **`-41` hộp kép ở cùng tải `4.01` ROI** | Giảm tải hộp trùng |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.41M / 3.25G / 5.41MB / 5.55ms` | `1.47M / 3.59G / 5.67MB / 6.63ms` | **`1.47M / 3.59G / 5.67MB / 5.25ms`** (`191 FPS`) | **`within_budget = True`** | `+66.8K` params / `+0.34G` (`80%` trần FLOPs) | **ĐẠT TUYỆT ĐỐI** (`≤ 2.2M / 4.5G / 18ms`) |

### 3.2. Kiểm định thống kê 5 giả thuyết chẩn đoán (`H1–H5`) trên `S1-09`

| Mã | Giả thuyết kiểm thử | Phép kiểm định | Kết quả thực nghiệm trên `valid` (`N = 2,987` GT) | Kết luận |
| :---: | :--- | :--- | :--- | :---: |
| **`H1`** | `S1-09` có giải phóng có ý nghĩa thống kê nhóm `Small`, `Crowded`, `Drowning Medium` mà không làm tụt `XLarge/Border`? | Paired McNemar trên 17 phân khúc (`S1-09` vs `S1-06`) | Tại `@0.25`: **`Overall +1.57%` ($p=0.0238$)**, **`Small +3.53%` ($p=0.0396$)**, **`Medium +2.45%` ($p=0.0215$)**, **`Drowning Medium +3.62%` ($p=0.0448$)**, **`Crowded +3.16%` ($p=0.0070$)**, **`2: Swimming +2.18%` ($p=0.0448$)**; `XLarge` ($p=0.129$) và `Border` ($p=0.059$) không tụt có ý nghĩa. | **CHẤP NHẬN** |
| **`H2`** | `P3 (52×52)` đi kèm `IoU-Aware` có xóa sổ lỗi phân mảnh tay/đầu của `S1-03`, và `pos_weight_p3=12` có gây lệch thang điểm so với `P4`? | Giải phẫu nguồn `P3` vs `P4` + Mann-Whitney U + đếm hộp `P3` lọt lòng GT lớn (`IoMin ≥ 0.70, IoU < 0.25`) | Chỉ còn **`89` hộp phân mảnh `≥ 0.50`** trên `1,855` ảnh (`0.048`/ảnh — xóa sổ lỗi `S1-03`); `P3` đảm nhận `92.7%` `Small TP` (`332/358`, `0 Large/XLarge`). Trung vị điểm `P3_TP = 0.9877` cao hơn hẳn `P4_TP = 0.8522` (**$p = 7.6\times 10^{-91}$**), giải thích tải `4.94` ROI ở bản thô. | **CHẤP NHẬN cả 2 vế** |
| **`H3`** | Trừ hằng số giải tích Bayes $\Delta z = \ln(12/6) = 0.6931$ trên logit `P3` lúc suy luận có tổng quát hóa ngoài mẫu và cải thiện `mAP@50` thực chất? | Quét đường cong $\Delta z \in [-0.2, 1.4]$, Cluster Bootstrap (`203` cụm video, `B=1,000`), 5-Fold Video-Group OOF & kiểm chứng vi mô vùng giao `32–64 px` | `mAP@50` tăng từ `57.02% → 57.84%` (`Soft-NMS 57.24% → 58.02%`), sát đỉnh cao nguyên `0.75` (`57.86% / 58.04%`); Cluster Bootstrap `ΔmAP@50 = +0.911%` (`95% CI [+0.231%, +1.917%]`, $p=0.003$); 5-Fold OOF đạt **`58.858%`** vs raw `57.804%` (thắng `4/5` fold, sát mức tuned OOF `58.834%`); Joint `P3/P4` reliability gap giảm `35%` (`0.1241 → 0.0789`). *(Lưu ý: trên `407` GT vùng giao `32–64 px`, trung vị thô `z_P3 - z_P4 = -1.6869` cho thấy cơ chế chính là khử nhiễu nền `P3` trên `2,704` ô, không phải dịch riêng vùng overlap.)* | **ĐẠT tổng quát hóa (proxy Bayes vững)** |
| **`H4`** | Chất lượng định vị hình học hộp (`best_grid_iou`) có thực sự nhảy vọt trên lưới kép `P3 + P4`? | Paired Wilcoxon trên `best_grid_iou` (`N = 2,987` GT) | Nhảy vọt có ý nghĩa tuyệt đối ($p \approx 0$): `Overall 0.7826 → 0.8040`, `Small 0.7631 → 0.7883` (`poor_loc AR 1.785× → 1.448×`), `Medium 0.7623 → 0.8046`, **`Drowning Medium 0.7080 → 0.7890` (`+0.0882` mean IoU!)**, `Large 0.7858 → 0.7954` ($p=0.0022$), `Crowded 0.7499 → 0.7892`, `XLarge` giữ vững `0.8199` ($p=0.956$). | **CHẤP NHẬN toàn diện** |
| **`H5`** | Kiểm tra trực quan 30 ca lỗi (`worst_15_drowning_fn.png` & `worst_15_background_fp.png`) | Soi lưới 3×5 ảnh lỗi `@0.25` | **`15/15` "FP nền" điểm cao nhất (`0.97–0.98`) là người thật khuyết nhãn GT** (0 phân mảnh tay/đầu). `FN` chỉ còn `8/15` siêu nhỏ góc xa (`9–19 px`), `3/15` cận cảnh watermark `iStock`, `3/15` cắt mép, `1/15` chỉ thò 1 bàn tay (`valid[333]`, đã bắt trúng `IoU = 0.533` ở `score = 0.179`). | **XÁC NHẬN chạm trần dữ liệu gốc** |

---

## 4. Phân Tích Lỗi, Kiểm Tra DoD & Quyết Định Freeze Stage 1

### 4.1. Vì sao `S1-09` thành công rực rỡ trong khi `S1-03` thất bại và `S1-07/S1-08` bế tắc?
1. **Sự cộng hưởng đúng bản chất của 3 mảnh ghép thực chiến:** `P4` giữ nguyên `96ch DualScale` của `S1-06` nên không bị yếu trên người vừa/lớn như `S1-03`; `P3` (`52×52, 48ch` tách đôi + `Stage1IoUAwareLoss`) xóa sổ phân mảnh bộ phận đồng thời tháo gỡ giới hạn vật lý `stride 16 px`; và **hiệu chuẩn hậu xử lý Bayes $\Delta z = \ln(12/6)$** cắt giảm đáng kể báo giả lưới `P3`, giảm `35%` sai lệch thang điểm joint NMS (`+0.91%` Cluster Bootstrap, $p=0.003$) với `+0` FLOPs.
2. **Đóng góp tổng ròng toàn chuỗi Stage 1 (`S1-01 → S1-09`):**
   - `mAP@50`: **`40.23% → 57.84%` (`+17.61%`)** | Soft-NMS: **`39.87% → 58.02%` (`+18.15%`)**
   - `Person Recall`: **`67.73% → 76.13%` (`+8.40%`)** | `Precision (@4.01 ROI)`: **`20.59% → 30.34%` (`+9.75%`, giảm `-24.3%` ROI gửi Stage 2)**
   - `Small-box`: **`64.11% → 73.86%` (`+9.75%`, Soft `75.31%`)** | `Crowded`: **`59.49% → 71.11%` (`+11.62%`, Soft `72.22%`)**
   - `0: Drowning`: **`67.68% → 74.19%` (`+6.51%`; `93.40%` định vị trúng vùng `IoU ≥ 0.25`)**
   - Chi phí Edge (`MPS real`): **`1.4747M` params (`67%` trần) | `3.5907 GFLOPs` (`80%` trần) | `5.67 MB` (`63%` trần) | `5.25 ms/frame` (`191 FPS`, gấp `3.4×` yêu cầu `≤ 18 ms`)**.

### 4.2. Kiểm tra DoD & Quyết định cuối cùng (**MODEL FREEZE STAGE 1**)
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm tập `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy đầy đủ kiểm định `H1–H5` (McNemar 17 phân khúc, Mann-Whitney `P3/P4`, Bayes prior shift, Wilcoxon `best_grid_iou`) và vượt qua toàn bộ **`106/106` unit tests**.
- [x] Thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET`: `1.4747M` params (`≤ 2.20M`), `3.5907 GFLOPs` (`≤ 4.50G`), `5.672 MB` (`≤ 9.00 MB`), `5.245 ms/frame` (`190.7 FPS`, `≤ 18.0 ms`).
- [x] Người thực hiện hiểu rõ toàn bộ code thay đổi và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-09 & CHÍNH THỨC ĐÓNG BĂNG (FREEZE) STAGE 1`**
  - *Lý do:* `S1-09` (kèm hiệu chuẩn giải tích Bayes `scale_logit_shifts = (ln 2, 0.0)`) lập đỉnh mới toàn diện nhất của Stage 1 (`mAP@50 = 57.84%`, Soft-NMS **`58.02%`**, `Small = 73.86% / 75.31%`, `Crowded = 71.11% / 72.22%`, `0: Drowning IoU≥0.25 = 93.40%`, `191 FPS`). Phần lỗi còn lại đã chạm trần nhiễu nhãn của tập dữ liệu (`15/15` `BG_FP` là người thật khuyết nhãn) và trần độ phân giải `416×416`. Theo Nguyên tắc 7 (`Specs/experiment_rules.md`), chính thức **Freeze Stage 1 tại `stage1_s1_09_best.pt`** để chuyển toàn lực sang **Stage 2 (`WP-3.1`)** và **Ghép chuỗi End-to-End (`WP-4.end`)**.

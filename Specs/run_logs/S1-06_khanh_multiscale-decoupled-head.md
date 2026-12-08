# Run S1-06: `Multi-Scale Decoupled Head` Chia Đôi Kênh Song Song (`d=1 + d=2/3`, `replicate`, `+0` Params / `+0` FLOPs)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-06`
- **Ngày chạy:** `2026-12-02`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-5 (Vòng cuối Stage 1 theo Nguyên tắc 7)`
- **Nhánh Git / Commit Hash:** `exp/S1-06-multiscale-decoupled-head @ ed9ceaf` *(tách từ `main @ bfa20f5`)*
- **Kế thừa từ Run:** `S1-05` (`Stage1DecoupledD3 + Stage1PoolAugmentation + Stage1IoUAwareLoss` — `Current Best`)
- **Điểm yếu được chứng minh bằng thống kê từ Run gốc (`S1-05`, kiểm định ghép cặp McNemar trên `2,987` GT):**
  - Dù `S1-05` vượt trội `S1-04` trên `Small-box` (`+4.15%`, $p=0.0111$), `Medium-box` (`+3.37%`, $p=0.00098$), `Crowded` (`+2.48%`, $p=0.0273$) và `Border` (`+4.27%`, $p=0.0192$), việc bỏ hoàn toàn `dilation=2` khỏi Head đã thu hẹp Vùng Tiếp Nhận hiệu dụng, gây hiệu ứng phụ **tụt mạnh `-6.39%` trên `626` mục tiêu cực lớn `XLarge ≥ 160×160 px` (`67.89% → 61.50%`, McNemar $p = 0.000825$)** — làm sót hoàn toàn các ca nạn nhân cận cảnh như `valid[413]` (`240×240 px`) và `valid[1479]` (`196×243 px`), kéo ghìm `0: Drowning Recall (@0.25)` ở `70.14%`.
- **1 thay đổi duy nhất so với Run gốc (`S1-05`):**
  - Thay 4 lớp tích chập `3×3` thuần `dilation=1` trong 2 nhánh Head (`reg_stem[0..1]`, `obj_conv1..2`) của `Stage1DecoupledD3` bằng khối chia đôi kênh song song **`DualScaleConvBNSiLUReplicate`** trong **`Stage1MultiScaleDecoupledD3MS` (`--arch d3_multiscale`)** ([`src/models/stage1_decoupled.py`](../../src/models/stage1_decoupled.py)):
    - Tầng 1 Head: `48` kênh `dilation=1, padding=1` + `48` kênh `dilation=2, padding=2` (đều `padding_mode="replicate"`).
    - Tầng 2 Head: `48` kênh `dilation=1, padding=1` + `48` kênh `dilation=3, padding=3` (đều `padding_mode="replicate"`).
    - **Chi phí thêm:** Đúng **`+0` Params (`1,407,877`) và `+0` FLOPs (`3.2512 GFLOPs`)** so với `S1-05`, mở rộng `RF_max → 303 px` mà vẫn giữ nguyên luồng biên sắc nét `d=1`.
  - Giữ cố định 100% xương sống `stem_c3 + stage_c4`, `c3_down`, `c4_proj`, 1 lưới đầu ra `[B, 5, 26, 26]`, `Stage1PoolAugmentation` (`--augment pool`), `Stage1IoUAwareLoss` (`center_scale=2.0`), `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40)`, `bs=16`, `precision=fp32`, `warmup_epochs=16`, `patience=10`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Chia đôi kênh song song `d=1 + d=2/3` (`replicate`) sẽ khôi phục mạnh nhóm `XLarge ≥ 160 px` mà không làm mất lợi thế `Small-box` hay tái phát lỗi mép ảnh `E2` của `S1-05`, kéo `0: Drowning Recall` vượt `71.50%` và `mAP@50` vượt `53.50%` với `+0` Params / `+0` FLOPs.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại `PM/plan.md`)*:**
  - **Đạt (`Accepted`):** `XLarge ≥ 66.00%`, `Small-box ≥ 70.00%`, `Border ≥ 67.00%`, `mAP@50 ≥ 53.50%`, `0: Drowning Recall ≥ 71.50%`, `Precision ≥ 28.00%`, thỏa trần `STAGE1_BUDGET`.
  - **Bác bỏ (`Rejected`):** Không đạt ngưỡng trên hoặc đánh đổi nặng `Small-box` / `mAP@50`.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1MultiScaleDecoupledD3MS` (`1-Head 26×26`, `center_scale=2.0`) + `Stage1IoUAwareLoss(pos_weight=6.0, box_loss_weight=5.0, min_soft_target=0.20, center_scale=2.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `37`**, **Best `mAP@50` Epoch = `27`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `precision=fp32`, `seed=42`, `device=mps` (`115.43` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-05`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế:**
  ```bash
  python3 -m src.train_stage1 --run-id S1-06 --arch d3_multiscale --loss-type iou_aware --augment pool \
      --device mps --precision fp32 --batch-size 16 --epochs 40 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_06_best.pt --summary checkpoints/stage1_s1_06_summary.json
  python3 -m scripts.audit_stage1_baseline --run-id S1-06 --device mps --seed 42 --roi-target 4.06 \
      --checkpoint checkpoints/stage1_s1_06_best.pt --out-dir checkpoints/audit_s1_06
  python3 -m scripts.diagnose_stage1_errors --checkpoint checkpoints/stage1_s1_06_best.pt \
      --device mps --seed 42 --out-json checkpoints/audit_s1_06/s1_06_mechanism_diagnosis.json
  ```
- **File cấu hình & báo cáo (local JSON):** `checkpoints/stage1_s1_06_summary.json`, `checkpoints/audit_s1_06/s1_06_audit_report.json` & `checkpoints/audit_s1_06/s1_06_mechanism_diagnosis.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_06_best.pt`

---

## 3. Kết Quả Đo Đạc & Kiểm Định Thống Kê (`valid` — `clean Group Split`, Best Epoch = `27`)

### 3.1. Bảng đối chứng tổng thể & phân khúc hiểm (`S1-05` vs `S1-06` kèm Paired McNemar $p$-value)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-05` (`Current Best` cũ) | **`S1-06` (`@score=0.25`)** | **`S1-06` (`@4.06` ROI/ảnh, `thr=0.243`)** | So với `S1-05` (`@0.25`) / McNemar $p$ | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | `52.76%` / `52.76%` | **`55.82%` / `56.09%`** | `55.82%` / `56.09%` | **`+3.06%` / `+3.33%`** (`+15.59%` vs `S1-01`) | **ĐẠT VƯỢT MỨC GẤP 4×** (`≥ 53.50%`) |
| **Person Recall** | `72.25%` (`2,158/2,987`) | **`75.13%`** (`2,244/2,987`) | **`75.19%`** (`2,246/2,987`) | **`+2.88%`** (`+262/-176`, **$p = 4.9 \times 10^{-5}$**) | Bứt phá có ý nghĩa thống kê rất cao |
| **Precision (`F1-Score`)** | `28.67%` (`F1: 41.05%`) | **`30.19%`** (`F1: 43.07%`) *(Soft: **`30.21%`**)* | `29.82%` (`F1: 42.71%`) | **`+1.52%`** (`+2.02%` F1) | **ĐẠT VƯỢT MỨC** (cán mốc `> 30%`) |
| **Số ROI trung bình chuyển sang Stage 2** | `4.06` ROI/ảnh (`7,526` box) | **`4.01` ROI/ảnh** (`7,434` box) | `4.06` ROI/ảnh (`7,531` box) | **`-1.2%` tải Stage 2** (`-178` FP) | Giảm tải thêm đồng thời tăng `+86` TP |
| **XLarge-box Recall (`≥ 160×160 px`, `626` GT)** | `61.50%` (`385/626`) | **`76.04%`** (`476/626`) | — | **`+14.54%`** (`+125/-34`, **$p < 10^{-12}$**) | **ĐẠT ĐỘT PHÁ** (vượt `≥ 66.0%` & vượt `S1-04` `+8.15%`) |
| **Large-box Recall (`96–160 px`, `693` GT)** | `76.19%` | **`77.49%`** | — | `+1.30%` (`+60/-51`, $p = 0.448$) | Tăng nhẹ |
| **Medium-box Recall (`32–96 px`, `1,186` GT)** | `75.80%` | `75.04%` | — | `-0.76%` (`+52/-61`, $p = 0.452$) | Không khác biệt thống kê |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `71.78%` (`346/482`) | **`70.75%`** (`341/482`) *(Soft: `70.95%`)* | `70.75%` (`341/482`) | `-1.04%` (`+25/-30`, $p = 0.590$) | **ĐẠT** (`≥ 70.00%`, không tụt có ý nghĩa) |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `68.80%` (`805/1,170`) | **`68.63%`** (`803/1,170`) | **`68.80%`** (`805/1,170`) | `-0.17%` ($p = 0.942$) | Bảo toàn 100% ở cùng ROI |
| **Sparse Recall (`< 3` người/ảnh, `1,817` GT)** | `74.46%` | **`79.31%`** (`1,441/1,817`) | **`79.31%`** | **`+4.84%`** (`+170/-82`, **$p < 10^{-7}$**) | Bứt phá cực mạnh |
| **Image-Border Recall (`E2`, `586` GT sát mép)** | `68.09%` (`399/586`) | **`72.01%`** (`422/586`) | — | **`+3.92%`** (`+65/-42`, **$p = 0.0334$**) | **ĐẠT VƯỢT MỨC** (xóa lệch biên: $p=0.052$) |
| **Low-Sat / Grayscale (`E3`, `269` GT)** | `66.54%` | **`72.49%`** | — | **`+5.95%`** (`+41/-25`, $p = 0.0648$) | Gần như thu hẹp hết khoảng cách `E3` |
| **Recall riêng lớp gốc `0: Drowning` (`1,999` GT)** | `70.14%` (`1,402/1,999`) | **`73.59%`** (`1,471/1,999`) | **`73.64%`** (`1,472/1,999`) | **`+3.45%`** (`+202/-133`, **$p = 0.000203$**) | **ĐẠT VƯỢT MỨC** (`≥ 71.50%`; `93.10%` ở `IoU≥0.25`) |
| **Recall riêng lớp gốc `1: Out of water` (`118` GT)** | `60.17%` (`71/118`) | **`66.95%`** (`79/118`) | **`66.95%`** | **`+6.78%`** (`+26.27%` vs `S1-01`, $p=0.170$) | Tăng vọt |
| **Recall riêng lớp gốc `2: Swimming` (`870` GT)** | `78.74%` (`685/870`) | **`79.77%`** (`694/870`) | **`79.89%`** | `+1.03%` ($p = 0.362$) | Tăng ổn định |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.41M / 3.25G / 5.41MB / 4.42ms` | **`1.41M / 3.25G / 5.41MB / 5.55ms`** (`180 FPS`) | `1.41M / 3.25G / 5.41MB / 5.55ms` | **`+0` Params / `+0` FLOPs** (`+1.13ms`) | **ĐẠT TUYỆT ĐỐI** (`≤ 2.2M / ≤ 4.5G / ≤ 18ms`) |

### 3.2. Kiểm định thống kê 6 giả thuyết lỗi & phân rã theo kích thước trên `S1-06` (`valid`, $N = 2,987$ GT)

#### A. Bảng kiểm định thống kê 6 giả thuyết (`H1–H6`)

| Mã | Giả thuyết kiểm thử đặt ra trên `S1-06` | Phép đo / Kiểm định | Kết quả thực nghiệm trên `valid` | Kết luận |
| :---: | :--- | :--- | :--- | :---: |
| **H1** | Tâm người sát vách ô lưới `26×26` (`dist < 0.15`) vẫn tụt Recall | Two-proportion $Z$-test | Sát vách `76.56%` (`1,176/1,536`) vs giữa ô `73.60%` (`1,068/1,451`), $z = +1.869$, **$p = 0.0616 > 0.05$** | **BÁC BỎ** (không còn lỗi vách ô) |
| **H2** | Hộp chạm mép ảnh (`E2`) vẫn tụt Recall có ý nghĩa thống kê | Two-proportion $Z$-test | Mép ảnh `72.01%` (`422/586`) vs bên trong `75.89%` (`1,822/2,401`), `-3.87%`, $z = -1.944$, **$p = 0.0519 > 0.05$** | **BÁC BỎ ở $\alpha=0.05$** (`replicate` xóa lệch $p=10^{-6}$ của `S1-04`) |
| **H3** | Ảnh bão hòa màu thấp / xám (`E3`: `sat < 0.15`, `n=269`) vẫn tụt Recall | Two-proportion $Z$-test | Ít màu `72.49%` (`195/269`) vs màu `75.39%` (`2,049/2,718`), `-2.90%`, $z = -1.048$, **$p = 0.2946 > 0.05$** | **BÁC BỎ** (`E3` đã tự thu hẹp, không cần mở run riêng) |
| **H4** | `510` ca `poor_loc` (`0.25 ≤ IoU < 0.50`) chủ yếu do sai kích thước `(w, h)` bị phình | Counterfactual sửa riêng `Center` / `(w, h)` / `AR` | Sửa `(w, h)` cứu **`60.0%` (`306/510`)**, `Center` `31.96%`, `AR` `8.04%`. Trung vị tỷ số diện tích toàn tập `1.759×` (`56.27%` `> 1.4×`); riêng `Medium` (`220` ca) phình **`2.148×`** (`75.0%` `> 1.4×`), còn `XLarge` (`92` ca) vẽ non **`0.441×`**. | **CHẤP NHẬN** (phân cực phình ở `Medium/Small`, non ở `XLarge`) |
| **H5** | Lệch chuẩn Điểm–IoU (`Pearson r = 0.3119`) vẫn gây đảo hạng NMS; hạ `nms_thr` có cứu không? | Oracle `676` ô thô + quét `nms_thr ∈ {0.50, 0.45, 0.40}` | **`37.65%` (`192/510`)** ca `poor_loc` đã có hộp `IoU ≥ 0.50, score ≥ 0.25` bị NMS xóa (`71.57%` ở mọi điểm). Hạ `nms_thr` `0.50 → 0.40` làm tụt đều cả `mAP@50` (`55.82% → 55.30%`) lẫn `Recall` (`75.13% → 73.62%`). | **CHẤP NHẬN lỗi đảo hạng; BÁC BỎ hạ `nms_thr`** |
| **H6** | Cảnh đông người (`Crowded ≥ 3`) & GT chồng lấn (`IoU_GT ≥ 0.10`) là nút thắt lớn nhất còn lại | Two-proportion $Z$-test + giải phẫu `180` ca `complete_miss` | `Crowded` **`68.63%`** vs `Sparse` **`79.31%`** (**`-10.67%`**, $z = -6.587$, **$p < 10^{-10}$**); GT chồng lấn **`59.02%`** (`36/61`) vs độc lập `75.46%` (**`-16.44%`**, $z = -2.941$, **$p = 0.0033$**). Trong `180` ca mù: **`70.0%` ở cảnh đông**, `41.11%` `< 32 px` (`27.22%` cạnh ngắn `< 16 px`). | **CHẤP NHẬN** (nút thắt lớn nhất còn lại) |

#### B. Phân rã lỗi `poor_loc` & Recall `0: Drowning` theo kích thước hộp (`@score = 0.25`)

| Cỡ hộp GT (`416×416`) | Recall Toàn tập (`2,987` GT) | Recall `0: Drowning` (`1,999` GT) | Số ca `poor_loc` (`median Area_pred/GT`, `% > 1.4×`) | Chẩn đoán lỗi trọng tâm |
| :--- | :---: | :---: | :---: | :--- |
| **`Small (< 32×32 px)`** | `70.75%` (`341/482`) | **`82.86%`** (`290/350`) | `67` (`1.785×`, `64.2%`) | Rất mạnh trên `Drowning`; phần sót còn lại chủ yếu `< 16 px` |
| **`Medium (32–96 px)`** | `75.04%` (`890/1,186`) | **`65.30%`** (`397/608`) | **`220` (`2.148×`, `75.0%`)** | **Điểm nghẽn lớn nhất của `Drowning`**: nhánh `d=2/3` làm phình hộp quanh bọt nước |
| **`Large (96–160 px)`** | **`77.49%`** (`537/693`) | `75.16%` (`363/483`) | `131` (`1.166×`, `43.5%`) | Cân bằng tốt nhất |
| **`XLarge (≥ 160×160 px)`** | **`76.04%`** (`476/626`) | **`75.45%`** (`421/558`) | `92` (`0.441×`, `23.9%`) | Đột phá `+14.54%` vs `S1-05`; số ít `poor_loc` còn lại do hụt biên cận cảnh |

*(Tham khảo quét ngưỡng điểm `score_thr` trên `S1-06`: tại `0.30` đạt `Recall = 73.95% / Precision = 32.55%` [`3.66` ROI]; tại `0.20` đạt `Recall = 76.53% / Precision = 27.53%` [`4.48` ROI]; tại `0.18` đạt `Recall = 76.90% / Precision = 26.37%` [`4.70` ROI]).*

---

## 4. Phân Tích Ưu, Nhược Điểm & Kết Luận Thực Nghiệm (Error Analysis & Decision)

### 4.1. Ưu điểm được xác nhận bằng thống kê & ảnh lỗi
1. **Bước nhảy toàn diện nhất toàn chuỗi Stage 1 với `+0` Params / `+0` FLOPs so với `S1-05`:**
   - Nhánh song song `d=1 + d=2/3` (`replicate`) đẩy `XLarge ≥ 160 px` vọt lên **`76.04%`** (`+14.54%` so với `S1-05`, **$p < 10^{-12}$**!), cứu thành công cả `valid[413]` (`240×240 px`) và `valid[1479]` (`196×243 px`), kéo `mAP@50` lên **`55.82%`** (Soft-NMS **`56.09%`**), `Precision = 30.19%` (`4.01` ROI/ảnh) và `0: Drowning Recall = 73.59%` (`93.10%` định vị trúng vùng `IoU ≥ 0.25`).
2. **Xóa sạch 3 thiên lệch lưới & môi trường (`H1, H2, H3` đều không còn ý nghĩa thống kê $p > 0.05$):**
   - Lệch vách ô lưới (`p=0.0616`), lệch mép ảnh (`Border = 72.01%`, $p=0.0519$) và ảnh bão hòa thấp/xám (`Low-Sat = 72.49%`, $p=0.2946$) đều đã được thu hẹp hoàn toàn.
3. **Giảm đồng loạt cả 3 nhóm `FN` (`829 → 743`, `-10.4%`) lẫn hộp kép `FP` (`2,130 → 1,880`, `-11.7%`):**
   - Trong `14–15/15` ca "FP nền" điểm cao nhất (`0.96–0.99`) ở `worst_15_background_fp.png` vẫn là **người thật bị khuyết nhãn GT**; còn `worst_15_drowning_fn.png` chỉ còn nhóm siêu nhỏ `6–16 px` (`8/15`), hộp bọt nước trống (`3/15`), tranh vẽ tay (`valid[1661]`) và ảnh watermark `iStock` (`valid[1483]`).

### 4.2. Nhược điểm & Dư địa kỹ thuật để tiếp tục cải tiến (`S1-07+`)
1. **Phình kích thước hộp ở nhóm `Medium (32–96 px)` làm kẹt `220` ca `poor_loc`:** Nhánh song song `d=2/3` giúp ích cực mạnh cho `XLarge`, nhưng lại khiến `75.0%` ca `poor_loc` cỡ `Medium` bị dự đoán phình to gấp **`2.148× GT`**, kéo Recall lớp `0: Drowning` cỡ `Medium` (`608` GT) xuống chỉ còn **`65.30%`** (thấp hơn cả `Small 82.86%`, `Large 75.16%`, `XLarge 75.45%`).
2. **Cảnh đông người & che khuất vẫn tụt nặng (`H6` — $p < 10^{-10}$):** `Crowded ≥ 3` chỉ đạt **`68.63%`** so với `Sparse = 79.31%` (`-10.67%`); GT chồng lấn (`IoU_GT ≥ 0.10`) tụt xuống **`59.02%`** (`-16.44%`, $p = 0.0033$). Một phần đến từ giới hạn 1 hộp/ô lưới `stride = 16 px` và một phần từ **tương quan Điểm–IoU vẫn thấp (`Pearson r = 0.3119`)** làm **`192` hộp `IoU ≥ 0.50` bị `NMS` xóa nhầm** (kèm `767` hộp kép quanh `TP` có `IoMin ≥ 0.70` trong `64.67%` ca).
3. **Độ trễ `MPS` tăng nhẹ `+1.13 ms` (`4.42 → 5.55 ms`, vẫn rất xa trần `18.0 ms`)** do chia tách `d=2/3` trên Metal.

### 4.3. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm tập `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy kiểm định 6 giả thuyết thống kê (`H1–H6`) + McNemar ghép cặp và vượt qua toàn bộ `96/96` unit tests.
- [x] Thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET`: `1.41M` params (`≤ 2.20M`), `3.25 GFLOPs` (`≤ 4.50G`), `5.41 MB` (`≤ 9.00MB`), `5.55 ms/frame` (`180 FPS`, `≤ 18.0 ms`).
- [x] Người thực hiện hiểu rõ toàn bộ code thay đổi và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-06 (Accepted — CHƯA ĐÓNG BĂNG Stage 1, tiếp tục cải tiến có kiểm định thống kê)`**
  - *Lý do:* `S1-06` vượt toàn bộ `7/7` tiêu chí chốt trước với **`+0` Params và `+0` FLOPs** so với `S1-05` (`mAP@50 = 55.82%`, Soft-NMS `56.09%`, `Precision = 30.19%`, `Drowning = 73.59%`, `93.10%` định vị trúng `IoU ≥ 0.25`). Tuy nhiên, theo yêu cầu tiếp tục tối ưu dựa trên **bằng chứng thống kê `H4–H6`**, Stage 1 tạm **chưa Freeze** để nhắm trực tiếp vào **2 dư địa lớn nhất còn lại** trong vòng kế tiếp (`S1-07`):
    1. **Kìm phình hộp `Medium` (`220` ca, `2.148×`) & cắt đảo hạng NMS (`192` ca, `Pearson r = 0.312`):** Căn chỉnh phân tách `d=1` vs `d=2/3` theo trọng số/chú ý đa tỷ lệ hoặc dự đoán trực tiếp `IoU` chuẩn hóa thay cho `objectness` trộn lẫn; và/hoặc
    2. **Giải phóng nút thắt `Crowded` (`-10.67%`, $p < 10^{-10}$) & `Medium Drowning = 65.30%`:** Thử nghiệm một biến độc lập (ví dụ nhánh đầu ra dày hơn `P3 52×52` đi kèm `IoU-aware` + `d3_multiscale` để không còn lỗi phân mảnh tay/đầu như `S1-03`, hoặc cơ chế `2` anchor/cell xử lý GT chồng lấn `59.02%`) có chốt trước ngưỡng Đạt/Bác bỏ và kiểm tra `STAGE1_BUDGET`.

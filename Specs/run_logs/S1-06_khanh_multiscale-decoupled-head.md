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

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm (Error Analysis & Decision)

### 4.1. Xác nhận cơ chế khoa học & Giải phẫu lỗi `FN` / `FP`
1. **Xác nhận giả thuyết đa tầm nhìn chia đôi kênh đạt hiệu quả vượt xa kỳ vọng:**
   - Nhánh song song `d=1 + d=2/3` (`replicate`) không chỉ khôi phục lại nhóm `XLarge ≥ 160 px` về mức `67.89%` của `S1-04`, mà đẩy vọt lên **`76.04%`** (`+14.54%` so với `S1-05`, **$p < 10^{-12}$**!), cứu thành công cả 2 ca nạn nhân cận cảnh khổng lồ `valid[413]` (`240×240 px`) và `valid[1479]` (`196×243 px`) từng bị bỏ sót ở `S1-05`.
   - Đồng thời nhánh `48` kênh `d=1` bảo toàn hoàn toàn độ nhạy mục tiêu nhỏ (`Small-box = 70.75%`, $p = 0.590$ không khác biệt thống kê với `S1-05`) và nhánh `replicate` tiếp tục kéo **`Image-Border Recall` lên `72.01%`** (`+3.92%`, $p = 0.0334$; chênh lệch mép ảnh vs vùng trong thu nhỏ xuống không còn ý nghĩa thống kê ở $\alpha=0.05$: $p = 0.0519$).
2. **Giảm sâu đồng loạt cả 3 nhóm bỏ sót `FN` (`829 → 743`, `-10.4%`) lẫn hộp kép `FP` (`2,130 → 1,880`, `-11.7%`):**
   - Riêng trên lớp an toàn sinh mạng **`0: Drowning`**: `poor_loc` giảm `419 → 390` (`-29` ca), `low_score` giảm `51 → 38` (`-13` ca), và `complete_miss` giảm sâu `127 → 100` (`-27` ca; lũy kế giảm **`-37.5%`** so với `160` ca của `S1-01`).
   - Tổng tỷ lệ nạn nhân `0: Drowning` có hộp ROI định vị trúng vùng (`IoU ≥ 0.25, score ≥ 0.25`) để chuyển sang Stage 2 đạt **`93.10%` (`1,861 / 1,999`)** ngay ở tải siêu gọn **`4.01` ROI/ảnh**!
3. **Soi trực quan 30 ca lỗi cực đoan còn lại (`checkpoints/audit_s1_06/`):**
   - **`worst_15_drowning_fn.png`:** `8/15` ca là đầu người siêu nhỏ `6×28 px – 16×24 px` trong công viên nước (`youtube-35/36`), `3/15` ca (`valid[1551, 1503, 1539]`) là hộp vàng trống rỗng chỉ chứa thành bể/bọt nước trên ảnh ghép/xoay, `1/15` ca (`valid[1661]`) là hình minh họa trắng đen chỉ vẽ 1 cánh tay nổi trên mặt nước, `1/15` ca (`valid[1483]`) là ảnh dưới mặt nước có watermark `iStock` che kín.
   - **`worst_15_background_fp.png`:** Tiếp tục **`14–15/15` ca FP nền điểm cao nhất (`0.96–0.99`) là người thật chưa được gán nhãn GT** (bơi trên phao xanh/hồng hoặc đứng ở làn bơi xa).

### 4.2. Kiểm tra DoD & Quyết định cuối cùng (Nguyên tắc 7 — `Stage 1 Model Freeze`)
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm tập `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy kiểm định McNemar ghép cặp và vượt qua toàn bộ `96/96` unit tests.
- [x] Thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET`: `1.41M` params (`≤ 2.20M`), `3.25 GFLOPs` (`≤ 4.50G`), `5.41 MB` (`≤ 9.00MB`), `5.55 ms/frame` (`180 FPS`, `≤ 18.0 ms`).
- [x] Người thực hiện hiểu rõ toàn bộ code thay đổi và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-06 & CHÍNH THỨC ĐÓNG BĂNG STAGE 1 (Accepted — Stage 1 Freeze)`**
  - *Lý do:* `S1-06` vượt toàn bộ `7/7` tiêu chí chốt trước với **`+0` Params và `+0` FLOPs** so với `S1-05`, hoàn thành đủ `5` giả thuyết trọng tâm sau Baseline `S1-01` theo **Nguyên tắc 7 ([`Specs/experiment_rules.md`](../experiment_rules.md))**, đẩy tổng cải tiến ròng Stage 1 lên **`+15.59% mAP@50`** (`40.23% → 55.82%`, Soft-NMS **`56.09%`**), **`+9.60% Precision`** (`30.19%`), **`+5.91% Drowning Recall`** (`73.59%`, `93.10%` ở `IoU ≥ 0.25`) tại tải chỉ `4.01` ROI/ảnh. Chốt trọng số **`checkpoints/stage1_s1_06_best.pt`** sẵn sàng bàn giao sang **`WP-4.end` (Ghép nối End-to-End `Stage 1 → NMS → Stage 2`)**.

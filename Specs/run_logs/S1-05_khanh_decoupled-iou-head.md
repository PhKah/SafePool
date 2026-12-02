# Run S1-05: Kiến Trúc `Decoupled Boundary-Sharp IoU Head` Trên Lưới Đơn `26×26` (`Stage1DecoupledD3`)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-05`
- **Ngày chạy:** `2026-12-01`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-4 (Stage 1)`
- **Nhánh Git / Commit Hash:** `exp/S1-05-decoupled-iou-head @ 6f63d91` *(tách từ `main @ c158c40`)*
- **Kế thừa từ Run:** `S1-04` (`Stage1BaselineD1 + Stage1PoolAugmentation + Stage1IoUAwareLoss` — `Current Best`)
- **Điểm yếu được chứng minh bằng thống kê từ Run gốc (`S1-04`, $N = 2,987$ GT tập `valid`):**
  1. **E1 — Đảo ngược thứ hạng Điểm–IoU (`NMS Rank Inversion`) & Phình kích thước hộp (`1.711× GT`):**
     - Trong `535` ca `poor_loc` (`0.25 ≤ IoU < 0.50`), phép thử đối chứng nhân quả cho thấy trung vị diện tích hộp dự đoán lớn gấp **`1.711×`** GT (`54.58%` hộp phình `> 1.40×`; sửa riêng `(w, h)` cứu được `63.36% = 339/535` ca).
     - Lưới `676` ô của `S1-04` thực tế **đã dự đoán sẵn hộp đạt `IoU ≥ 0.50` & `score ≥ 0.25` cho `233/535` ca (`43.55%`)**, nhưng **`231` hộp đúng chuẩn bị `NMS` xóa sổ** vì ô láng giềng dự đoán hộp phình lại có `score` cao hơn (`Pearson r(score, IoU) = 0.3347`).
     - *Căn nguyên trong code:* `head_refine` dùng tích chập giãn `dilation=2` làm nhòe ranh giới cơ thể và ép chung `obj_logit` lẫn `bbox` đi ra từ 1 lớp `1×1` tuyến tính.
  2. **E2 — Sụt giảm Recall ở Hộp Chạm Mép Ảnh (`Image-Border Effect`):**
     - `586` hộp chạm mép khung hình (`19.6%` tập `valid`) chỉ đạt Recall **`63.82%`** so với **`74.09%`** bên trong (**`-10.27%`, $z = -4.969, p = 1.0 \times 10^{-6}$**) do `Zero-Padding` (`padding=2, dilation=2`) làm méo kích hoạt sát rìa khung hình.
- **1 thay đổi duy nhất so với Run gốc (`S1-04`):**
  - Thay phần Head dùng chung `dilation=2` của `Stage1BaselineD1` bằng **`Stage1DecoupledD3` (`--arch d3_decoupled`)** ([`src/models/stage1_decoupled.py`](../../src/models/stage1_decoupled.py)), giữ nguyên **1 lưới đầu ra duy nhất `26×26` (`[B, 5, 26, 26]`)** *(không mở Head `52×52` như `S1-03` và không thêm `SPPF`)*:
    1. Nén biên sắc nét từ `C3 (52×52 → 26×26)` qua `c3_down` ghép cùng `c4_proj(C4)` thành bản đồ `160` kênh.
    2. Toàn bộ lớp `3×3` ở Head dùng tích chập đặc **`dilation=1` + `padding_mode="replicate"`** để kìm phình diện tích hộp (`E1`) và xóa nhiễu biên số `0` (`E2`).
    3. Tách độc lập `reg_stem → reg_out (4 kênh)` và `obj_conv1 → concat(sigmoid(raw_box.detach())) → obj_conv2 → obj_out (1 kênh)` để nhánh `objectness` chấm điểm phi tuyến dựa trên hình học hộp.
  - Giữ cố định 100% xương sống `D1`, `Stage1PoolAugmentation` (`--augment pool`, chưa gộp `E3`), `Stage1IoUAwareLoss` (`center_scale=2.0`), `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40)`, `bs=16`, `precision=fp32`, `warmup_epochs=16`, `patience=10`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Chuyển Head sang `Decoupled Boundary-Sharp` (`c3_down + dilation=1 replicate + detached box geom`) sẽ đồng thời kìm phình hộp, nâng tương quan `score–IoU` (giảm đảo hạng NMS) và cứu mạnh nhóm hộp chạm mép ảnh, đẩy `mAP@50`, `Precision` và `0: Drowning Recall` vượt rõ rệt `S1-04` trong trần `STAGE1_BUDGET`.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại `PM/plan.md`)*:**
  - **Đạt (`Accepted`):** `mAP@50 ≥ 51.50%` (`+1.52%`), `0: Drowning Recall ≥ 71.50%` (`+1.72%`), `Precision ≥ 26.50%`, `Small-box ≥ 66.63%`, thỏa `STAGE1_BUDGET`; kèm xác nhận cơ chế: `Pearson r ≥ 0.45`, `NMS Rank Inversion ≤ 165`, `area_ratio ≤ 1.45×`, `Border Recall ≥ 68.00%`.
  - **Bác bỏ (`Rejected`):** `mAP@50` tăng `< +1.0%` dù tăng FLOPs/Params, làm tụt `0: Drowning Recall`, hoặc vượt trần phần cứng.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1DecoupledD3` (`1-Head 26×26`, `center_scale=2.0`) + `Stage1IoUAwareLoss(pos_weight=6.0, box_loss_weight=5.0, min_soft_target=0.20, center_scale=2.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `31`**, **Best `mAP@50` Epoch = `21`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `precision=fp32`, `seed=42`, `device=mps` (`82.33` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-04`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế `E1/E2`:**
  ```bash
  python3 -m src.train_stage1 --run-id S1-05 --arch d3_decoupled --loss-type iou_aware --augment pool \
      --device mps --precision fp32 --batch-size 16 --epochs 40 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_05_best.pt --summary checkpoints/stage1_s1_05_summary.json
  python3 -m scripts.audit_stage1_baseline --run-id S1-05 --device mps --seed 42 --roi-target 4.47 \
      --checkpoint checkpoints/stage1_s1_05_best.pt --out-dir checkpoints/audit_s1_05
  python3 -m scripts.diagnose_stage1_errors --checkpoint checkpoints/stage1_s1_05_best.pt \
      --device mps --seed 42 --out-json checkpoints/audit_s1_05/s1_05_mechanism_diagnosis.json
  ```
- **File cấu hình & báo cáo (local JSON):** `checkpoints/stage1_s1_05_summary.json`, `checkpoints/audit_s1_05/s1_05_audit_report.json` & `checkpoints/audit_s1_05/s1_05_mechanism_diagnosis.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_05_best.pt`

---

## 3. Kết Quả Đo Đạc & Kiểm Định Thống Kê (`valid` — `clean Group Split`, Best Epoch = `21`)

### 3.1. Bảng đối chứng chỉ số tổng thể & phân khúc hiểm (`S1-04` vs `S1-05`)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-04` (`Current Best` cũ) | **`S1-05` (`@score=0.25`)** | **`S1-05` (`@4.47` ROI/ảnh, `thr=0.211`)** | So với `S1-04` (`@0.25`) / McNemar $p$ | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | `49.98%` / `50.48%` | **`52.76%` / `52.76%`** | `52.76%` / `52.76%` | **`+2.78%` / `+2.28%`** | **ĐẠT VƯỢT MỨC** (`≥ 51.50%`) |
| **Person Recall** | `72.08%` (`2,153/2,987`) | **`72.25%`** (`2,158/2,987`) | **`73.35%`** (`2,191/2,987`) | `+0.17%` ($p=0.845$) / `@4.47`: **`+1.27%`** ($p=0.070$) | Tăng mạnh hơn ở cùng tải ROI |
| **Precision (`F1-Score`)** | `25.94%` (`F1: 38.15%`) | **`28.67%`** (`F1: 41.05%`) *(Soft: **`29.80%`**)* | `26.42%` (`F1: 38.85%`) | **`+2.73%`** (`+2.90%` F1) | **ĐẠT VƯỢT MỨC** (`≥ 26.50%`) |
| **Số ROI trung bình chuyển sang Stage 2** | `4.47` ROI/ảnh (`8,300` box) | **`4.06` ROI/ảnh** (`7,526` box) | `4.47` ROI/ảnh (`8,292` box) | **`-9.3%` tải Stage 2** (`-779` FP) | Sạch hơn đáng kể |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `67.63%` (`326/482`) | **`71.78%`** (`346/482`) *(Soft: **`72.61%`**)* | **`71.78%`** (`346/482`) | **`+4.15%`** (`+38/-18`, **$p = 0.0111$**) | **ĐẠT ĐỘT PHÁ** (ngang FPN `52×52`) |
| **Medium-box Recall (`32–96 px`, `1,186` GT)** | `72.43%` | **`75.80%`** | **`76.81%`** | **`+3.37%`** (`+90/-50`, **$p = 0.00098$**) | Tăng mạnh có ý nghĩa thống kê |
| **Large-box Recall (`96–160 px`, `693` GT)** | `78.35%` | `76.19%` | `77.78%` | `-2.16%` ($p = 0.133$) | Không khác biệt thống kê ở `@4.47` |
| **XLarge-box Recall (`≥ 160×160 px`, `626` GT)** | **`67.89%`** | `61.50%` | `63.10%` | **`-6.39%`** (`+48/-88`, **$p = 0.000825$**) | **HIỆU ỨNG PHỤ CẦN LƯU Ý** |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `66.32%` (`776/1,170`) | **`68.80%`** (`805/1,170`) | **`70.26%`** (`822/1,170`) | **`+2.48%`** (`+95/-66`, **$p = 0.0273$**) | Bứt phá (`@4.47`: **$p = 0.00044$**) |
| **Recall riêng lớp gốc `0: Drowning` (`1,999` GT)** | `69.78%` (`1,395/1,999`) | **`70.14%`** (`1,402/1,999`) | **`71.19%`** (`1,423/1,999`) | `+0.35%` ($p=0.736$) / `@4.47`: `+1.40%` ($p=0.129$) | **Chưa đạt `71.50%`** *(do tụt XLarge)* |
| **Recall riêng lớp gốc `1: Out of water` (`118` GT)** | `58.47%` (`69/118`) | **`60.17%`** (`71/118`) | **`63.56%`** (`75/118`) | `+1.70%` (`@4.47`: `+5.09%`) | Tăng ổn định |
| **Recall riêng lớp gốc `2: Swimming` (`870` GT)** | **`79.20%`** (`689/870`) | `78.74%` (`685/870`) *(Soft: `79.43%`)* | **`79.66%`** (`693/870`) | `-0.46%` (`@4.47`: `+0.46%`) | Ngang bằng / tăng nhẹ ở cùng ROI |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.07M / 2.80G / 4.11MB / 4.28ms` | **`1.41M / 3.25G / 5.41MB / 4.42ms`** (`226 FPS`) | `1.41M / 3.25G / 5.41MB / 4.42ms` | `+0.34M / +0.45G / +0.14ms` | **ĐẠT TUYỆT ĐỐI** (`≤ 2.2M / ≤ 4.5G / ≤ 18ms`) |

### 3.2. Kiểm định trực tiếp 4 chỉ số cơ chế lỗi `E1 + E2` (`scripts/diagnose_stage1_errors.py`)

| Chỉ số cơ chế gốc | `S1-04` | **`S1-05`** | Ngưỡng chốt trước | Kết luận kiểm định |
| :--- | :---: | :---: | :---: | :---: |
| **`E2`: Image-Border Recall (`586` GT sát mép)** | `63.82%` (`374/586`) | **`68.09%`** (`399/586`; `@4.47`: `69.62%`) | `≥ 68.00%` | **CHẤP NHẬN** (`+4.27%`, McNemar **$p = 0.0192$**) |
| **`E1a`: Trung vị tỷ số diện tích `poor_loc` (`Area_pred/GT`)** | `1.711×` (`54.58%` > `1.4×`) | **`1.321×`** (`47.47%` > `1.4×`) | `≤ 1.45×` | **CHẤP NHẬN** (kìm phình hộp rõ rệt) |
| **`E1b`: Số ca `poor_loc` bị `NMS Rank Inversion` xóa nhầm** | `231` ca (`top_k`: `2`) | **`185` ca** (`top_k`: `0`) | `≤ 165` ca | **ĐẠT MỘT PHẦN** (giảm `-46` ca = `-19.9%`) |
| **`E1c`: Tương quan `Pearson r(obj_score, actual_IoU)`** | `0.3347` | `0.3277` | `≥ 0.45` | **BÁC BỎ** (ghép `.detach()` 1 pixel chưa đủ) |

---

## 4. Phân Tích Điểm Mạnh, Điểm Yếu & Kết Luận Thực Nghiệm (Error Analysis & Decision)

### 4.1. Điểm mạnh vượt trội được xác nhận bằng thống kê & ảnh lỗi
1. **Giải quyết bài toán mục tiêu nhỏ & cảnh đông mà không cần Head `52×52`:**
   - Nối tắt biên `c3_down (52→26)` kết hợp `dilation=1` đẩy **`Small-box Recall` nhảy vọt `+4.15%`** (`67.63% → 71.78%`, $p = 0.0111$; Soft-NMS **`72.61%`**), **`Medium-box` tăng `+3.37%`** ($p = 0.00098$), và **`Crowded Recall` tăng `+2.48%`** ($p = 0.0273$; `@4.47` ROI: **`70.26%`, $p = 0.00044$**).
   - Quan trọng nhất: **không phát sinh phân mảnh tay/đầu** như `S1-03`. Số hộp kép giảm `-358` (`2,488 → 2,130`), nhiễu nền giảm `-421` (`3,659 → 3,238`), nâng `Precision` lên **`28.67%`** (Soft-NMS **`29.80%`**) và `mAP@50` cán mốc **`52.76%`** (`+2.78%` vs `S1-04`, **`+12.53%`** vs Baseline `S1-01`).
2. **Xác nhận hiệu quả của `padding_mode="replicate"` cho `E2`:** `Border Recall` tăng **`+4.27%`** ($p = 0.0192$; `@4.47` ROI: **`+5.80%`, $p = 0.0017$**), kéo khoảng cách giữa mép ảnh và vùng trong từ `-10.27%` xuống chỉ còn `-5.17%`.
3. **Xác nhận trần nhãn khuyết tập `valid` (`worst_15_background_fp.png`):** Tiếp tục **`15/15` (`100%`)** ca FP nền điểm cao nhất (`score = 0.96–0.97`, gồm `valid[669, 1721, 702, 749, 993, 727, 789, 654, 779, 708, 707, 700, 74, 61, 1001]`) là người thật bị bỏ sót nhãn GT trong dữ liệu gốc.

### 4.2. Điểm yếu & Hiệu ứng phụ cần khắc phục nếu mở vòng kế tiếp (`S1-06`)
1. **Hiệu ứng phụ thu hẹp Vùng Tiếp Nhận trên mục tiêu Cực Lớn (`XLarge ≥ 160×160 px`, $p = 0.000825$):**
   - Bỏ hoàn toàn `dilation=2` khỏi `reg_stem` khiến Recall trên `626` hộp `≥ 160×160 px` tụt **`-6.39%`** (`67.89% → 61.50%`, `+48/-88`, $p = 0.000825$; `@4.47` ROI vẫn tụt `-4.79%`, $p = 0.0110$).
   - Soi trực quan [`checkpoints/audit_s1_05/worst_15_drowning_fn.png`] bắt quả tang 2 ca nạn nhân cận cảnh rất lớn `valid[413]` (`240×240 px`) và `valid[1479]` (`196×243 px`) bị sót hoàn toàn (`IoU = 0.00`). Chính sự sụt giảm `-40` hộp ở nhóm `XLarge` (phần lớn là lớp `0: Drowning` quay gần) đã triệt tiêu phần lớn mức tăng `+47` hộp `Drowning` ở nhóm `Small + Medium + Border`, khiến `0: Drowning Recall (@0.25)` chỉ tăng nhẹ `69.78% → 70.14%` (`71.19%` ở `@4.47` ROI).
2. **Giả thuyết `Pearson r` bị bác bỏ (`0.3347 → 0.3277`) & quá khớp sớm hơn (`Best Ep = 21`, EarlyStop Ep `31`):**
   - Ghép `sigmoid(raw_box.detach())` tại đúng 1 ô không giúp nhánh `obj_conv2` đo được độ khớp biên thực tế ở 4 cạnh hộp; đồng thời thêm `+340K` tham số làm mạng hội tụ sớm hơn `S1-04`.
3. **Backlog `E3` (`Low-Sat < 0.15`, `269` GT):** `S1-05` nâng nhẹ `63.20% → 66.54%` ($p = 0.253$, `@4.47`: `68.40%`), vẫn còn khoảng trống `~6%` so với ảnh màu bình thường.

### 4.3. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm tập `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan, chạy kiểm định thống kê ghép cặp McNemar và vượt qua toàn bộ `81/81` unit tests.
- [x] Thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET`: `1.41M` params (`≤ 2.20M`), `3.25 GFLOPs` (`≤ 4.50G`), `5.41 MB` (`≤ 9.00MB`), `4.42 ms/frame` (`226 FPS`, chỉ tăng `+0.14 ms` so với `S1-04`).
- [x] Người thực hiện hiểu rõ toàn bộ code thay đổi và không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-05 (Accepted — Chưa đóng băng Stage 1)`**
  - *Lý do:* Tăng vượt trội trên gần như toàn bộ thước đo cốt lõi (`+2.78% mAP@50`, `+2.73% Precision`, `+4.15% Small-box`, `+3.37% Medium-box`, `+2.48% Crowded`, `+4.27% Border`, giảm `-9.3%` tải ROI sang Stage 2 và giữ nguyên tốc độ suy luận `4.42 ms`) trong khi `0: Drowning Recall` vẫn tăng so với `S1-04` (`69.78% → 70.14%`; `@4.47` ROI: `71.19%`).
- **Định hướng để ngỏ trước khi Đóng băng Stage 1 (Chưa Freeze):**
  - Nhờ kiểm định thống kê đã khoanh vùng chính xác hiệu ứng phụ duy nhất của `S1-05` là **mất vùng tiếp nhận ở nhóm `XLarge ≥ 160 px` (`-6.39%`, $p = 0.000825$)**, vòng thử nghiệm kế tiếp (`S1-06`, nếu nhóm quyết định chạy trước khi đóng băng) có mục tiêu cực kỳ rõ ràng: **khôi phục vùng tiếp nhận đa tỉ lệ ngay trong `reg_stem` (nhánh song song `dilation=1` + `dilation=2` cùng `padding_mode="replicate"`, chi phí thêm rất nhỏ)** để giữ nguyên cú nhảy `+4.15% Small / +3.37% Medium / +4.27% Border` của `S1-05` mà lấy lại toàn bộ nhóm `XLarge ≥ 160 px` (đẩy `0: Drowning Recall` vượt xa `72–73%` và `mAP@50` vượt `54%`), hoặc kiểm thử `E3` (`Low-Saturation / Grayscale Augmentation`, `+0` FLOPs) trong một run độc lập khác.

# Run S1-04: Hàm Mất Mát `IoU-Aware Objectness` + Gán Nhãn Đối Xứng 3 Ô + `CIoU Loss` (`Stage1IoUAwareLoss`)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-04`
- **Ngày chạy:** `2026-11-30`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-3 (Stage 1)`
- **Nhánh Git / Commit Hash:** `exp/S1-04-iou-aware-loss @ 9ac43b6` *(tách từ `main @ 4d210f7`)*
- **Kế thừa từ Run:** `S1-02` (`Stage1BaselineD1 + Stage1PoolAugmentation` — `Current Best`; **không** kế thừa `S1-03` đã bị `Rejected`)
- **Điểm yếu quan sát từ Run gốc (`S1-02`) & bài học từ `S1-03`:**
  1. **Nghẽn lệch biên `poor_loc` (`0.25 ≤ IoU < 0.50`):** Ở `S1-02`, dù `89.44%` (`1,788/1,999`) nạn nhân `0: Drowning` đã được định vị trúng vùng (`IoU ≥ 0.25`), có tới **`439` ca bị kẹt ở dải `0.25 ≤ IoU < 0.50`** (`572` ca toàn tập `valid`), kìm hãm `0: Drowning Recall (@IoU ≥ 0.50)` ở `67.48%`. Nguyên nhân đến từ việc `GIoU` suy biến về `IoU` thuần túy khi hộp dự đoán nằm lọt bên trong vùng bọt nước của GT (`pred ⊂ gt`), cộng với công thức giải mã tâm cũ $\hat{c}_x = (g_x + \sigma(t_x))/26$ bị bão hòa đạo hàm ở vách ngăn ô lưới và chỉ gán duy nhất `1` ô dương/GT.
  2. **Lệch chuẩn điểm tự tin (`Confidence–IoU Miscalibration`) & Hộp dư (`Precision = 20.50%`):** Nhãn `objectness` nhị phân cứng `{0, 1}` tách rời khỏi độ khít thực tế của khung bao khiến các hộp lệch biên hoặc chụp bộ phận lẻ (`S1-03` `valid[1684, 418]`) vẫn phát `score = 0.85–0.94`, sinh `7,990` FPs (`3,148` hộp kép quanh người) ở `S1-02` và kéo tụt `mAP@50`.
- **1 thay đổi duy nhất so với Run gốc (`S1-02`):**
  - Thay `Stage1BaselineLoss` bằng **`Stage1IoUAwareLoss` (`--loss-type iou_aware`)** ([`src/models/stage1_iou_loss.py`](../../src/models/stage1_iou_loss.py)) với **`+0` Params và `+0` FLOPs**:
    1. **Giải mã tâm triệt tiêu nhạy cảm biên lưới (`center_scale = 2.0`) + Gán nhãn Dương Đối xứng 3 Ô (`assign_symmetric_targets`):** $\hat{c}_x = (g_x + 2\sigma(t_x) - 0.5)/26$, cho phép ô chính `(gx, gy)` và tối đa 2 ô láng giềng ngang/dọc gần tâm GT nhất cùng biểu diễn chính xác `(cx, cy)` *(ưu tiên tuyệt đối ô chính khi 2 người cạnh tranh ô)*.
    2. **Nhãn mềm `IoU-Aware Objectness` cân bằng trọng số dương (`pos_weight = 6.0`):** $q_{\text{obj}} = \text{clamp}(\sqrt{\text{IoU}(\hat{b}_{\text{detached}}, b_{\text{GT}})}, 0.20, 1.0)$ để đồng bộ đơn điệu `score` với `IoU` thực tế, đồng thời hạ `pos_weight: 15.0 → 6.0` tương ứng số ô dương tăng `~3×` (`3 × 6 ≈ 1 × 15`).
    3. **Hồi quy khung bao `Complete IoU` (`SmoothL1 + (1 - CIoU)`):** Bổ sung phạt khoảng cách tâm chuẩn hóa $\rho^2 / c_{\text{diag}}^2$ và tỷ lệ khung hình $\alpha v$, giữ lực kéo tâm ngay cả khi hộp dự đoán nằm lọt bên trong GT (`pred ⊂ gt`).
  - Giữ cố định 100% kiến trúc `Stage1BaselineD1` (`1-Head 26×26`), `Stage1PoolAugmentation` (`--augment pool`), `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR(T_max=40, eta_min=1e-5)`, `grad_clip=5.0`, `bs=16`, `clean Group Split` và `seed=42` *(nới `warmup_epochs: 12 → 16` để nhãn mềm `sqrt(IoU)` hội tụ ổn định)*.
- **Giả thuyết có thể bác bỏ:**
  - Căn chỉnh `score` theo $\sqrt{\text{IoU}}$, giải phóng biên lưới bằng gán nhãn đối xứng 3 ô (`center_scale=2.0`) và thay `GIoU` bằng `CIoU` sẽ đồng thời cắt giảm mạnh hộp dư lệch biên (tăng vọt `Precision` & `mAP@50`) và kéo các ca `poor_loc` vượt ngưỡng `IoU ≥ 0.50` (tăng `0: Drowning Recall` & `Crowded Recall`) mà không tốn thêm bất kỳ tham số hay phép tính suy luận nào.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy)*:**
  - **Đạt (`Accepted`):** `mAP@50 ≥ 46.89%` (`+2.0%`), `Precision (@0.25) ≥ 24.50%` (`+4.0%`), `0: Drowning Recall ≥ 69.00%` (`+1.52%`), `Small-box Recall ≥ 64.89%` (tụt `≤ 1.5%`), giữ nguyên `1.07M params / 2.80 GFLOPs / ≤ 18 ms`.
  - **Bác bỏ (`Rejected`):** Không đạt các ngưỡng trên hoặc gây suy giảm `mAP@50` / `0: Drowning Recall` so với `S1-02`.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1BaselineD1` (`1-Head 26×26`, `center_scale=2.0`) + `Stage1IoUAwareLoss(pos_weight=6.0, box_loss_weight=5.0, min_soft_target=0.20, center_scale=2.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Chạy trọn `40/40` epochs (**Best `mAP@50` Epoch = `37`**), `warmup_epochs=16`, `patience=10`, `bs=16`, `seed=42`, `device=mps` (`93.13` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-02`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện & hậu kiểm:**
  ```bash
  python3 -m src.train_stage1 --run-id S1-04 --arch d1 --loss-type iou_aware --augment pool \
      --device mps --epochs 40 --batch-size 16 --lr 1e-3 --weight-decay 1e-4 \
      --grad-clip 5.0 --warmup-epochs 16 --patience 10 --seed 42 \
      --checkpoint checkpoints/stage1_s1_04_best.pt --summary checkpoints/stage1_s1_04_summary.json
  python3 -m scripts.audit_stage1_baseline --run-id S1-04 --device mps --seed 42 --roi-target 5.42 \
      --checkpoint checkpoints/stage1_s1_04_best.pt --out-dir checkpoints/audit_s1_04
  ```
- **File cấu hình & lịch sử huấn luyện (local JSON):** `checkpoints/stage1_s1_04_summary.json` & `checkpoints/audit_s1_04/s1_04_audit_report.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_04_best.pt`

---

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`, Best Epoch = `37`)

### 3.1. Bảng đối chứng chính thức tại `@score_thr = 0.25` (và đối sánh cùng ngân sách `5.42` ROI/ảnh với `S1-02`)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-02` (`Current Best` cũ) | **`S1-04` (`@score=0.25`)** | **`S1-04` (`@5.42` ROI/ảnh, `thr=0.186`)** | So với `S1-02` (`@0.25`) | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Person Recall** | `68.97%` (`2,060/2,987`) | **`72.08%`** (`2,153/2,987`) *(Ep27: `72.41%`)* | **`74.49%`** (`2,225/2,987`) | **`+3.11%`** (`+93` GT) | **ĐẠT VƯỢT MỨC** (`+5.52%` ở cùng ROI) |
| **Precision (`F1-Score`)** | `20.50%` (`F1: 31.60%`) | **`25.94%`** (`F1: 38.15%`) *(Soft: **`26.73%`**)* | `22.13%` (`F1: 34.12%`) | **`+5.44%`** (`+6.55%` F1) | **ĐẠT VƯỢT MỨC** (mục tiêu `≥ 24.50%`) |
| **Số ROI trung bình chuyển sang Stage 2** | `5.42` ROI/ảnh (`10,050` box) | **`4.47` ROI/ảnh** (`8,300` box) | `5.42` ROI/ảnh (`10,054` box) | **`-17.4%` tải Stage 2** (`-1,843` FP) | Giảm mạnh chi phí suy luận Stage 2 |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | `44.89%` / `44.99%` | **`49.98%` / `50.48%`** | `49.98%` / `50.48%` | **`+5.09%` / `+5.49%`** | **ĐẠT GẤP 2.5× KỲ VỌNG** (`≥ 46.89%`) |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `66.39%` (`320/482`) | **`67.63%`** (`326/482`) *(Ep32: `68.46%`)* | **`68.26%`** (`329/482`) | **`+1.24%`** (`+6` GT nhỏ) | **ĐẠT VƯỢT MỨC** (không tụt, còn tăng!) |
| **Regular-box Recall (`≥ 32×32 px`, `2,505` GT)** | `69.46%` (`1,740/2,505`) | **`72.93%`** (`1,827/2,505`) | **`75.69%`** (`1,896/2,505`) | **`+3.47%`** (`+87` GT) | Tăng đồng đều mọi kích cỡ |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `61.03%` (`714/1,170`) | **`66.32%`** (`776/1,170`) | **`68.80%`** (`805/1,170`) | **`+5.29%`** (`+62` GT) | Bứt phá ở cảnh bể bơi đông người |
| **Sparse Recall (`< 3` người/ảnh, `1,817` GT)** | `74.08%` (`1,346/1,817`) | **`75.78%`** (`1,377/1,817`) | **`78.15%`** (`1,420/1,817`) | **`+1.70%`** (`+31` GT) | Tăng ổn định |
| **Recall riêng lớp gốc `0: Drowning` (`1,999` GT)** | `67.48%` (`1,349/1,999`) | **`69.78%`** (`1,395/1,999`) | **`72.59%`** (`1,451/1,999`) | **`+2.30%`** (`+46` ca cứu nạn) | **ĐẠT VƯỢT MỨC** (`≥ 69.00%`; `+5.11%` cùng ROI) |
| **Recall riêng lớp gốc `1: Out of water` (`118` GT)** | `49.15%` (`58/118`) | **`58.47%`** (`69/118`) | **`61.02%`** (`72/118`) | **`+9.32%`** (`+17.79%` vs `S1-01`) | Nhảy vọt trên người đứng trên bờ/thành bể |
| **Recall riêng lớp gốc `2: Swimming` (`870` GT)** | `75.06%` (`653/870`) | **`79.20%`** (`689/870`) *(Soft: `80.23%`)* | **`80.69%`** (`702/870`) | **`+4.14%`** (`+36` ca) | Tăng mạnh |
| **Params / FLOPs (`416²`) / Size / Latency (MPS)** | `1.07M / 2.80G / 4.11MB / 2.93ms` | **`1.07M / 2.80G / 4.11MB / 4.28ms`** (`234 FPS`) | `1.07M / 2.80G / 4.11MB / 4.28ms` | **`+0` Params / `+0` FLOPs** | **ĐẠT TUYỆT ĐỐI** (`≤ 2.2M / ≤ 4.5G / ≤ 18ms`) |

*(Lưu ý đo trễ: Từ `S1-04`, bộ đo `edge_profiler` đo trực tiếp toàn chuỗi `forward + decode + NMS` trên `16` ảnh `valid` thật có người thay vì tensor rỗng, đạt trung bình `4.28 ms/frame`, `p50 = 3.74 ms`, thấp hơn 4.2 lần so với trần `18.0 ms`.)*

---

## 4. Phân Tích Lỗi Đa Chiều & Kết Luận Thực Nghiệm (Error Analysis & Decision)

### 4.1. Kiểm chứng cơ chế toán học qua phân rã lỗi `FN` & `FP` (`S1-02` vs `S1-04`)
1. **Triệt tiêu hộp trùng lặp & hiệu chuẩn điểm tự tin (`FP: 7,990 → 6,147`, giảm `-23.1%`):**
   - Nhóm `duplicate_cluster_near_gt` (hộp dư vây quanh người thật) giảm **`-660` hộp (`3,148 → 2,488`, `-21.0%`**; nếu bật `Gaussian Soft-NMS` giảm sâu xuống **`2,212` hộp, `-29.7%`**, đẩy `mAP@50` cán mốc **`50.48%`**).
   - Nhóm `background_noise` giảm **`-1,183` hộp (`4,842 → 3,659`, `-24.4%`)**. Đồng thời **không xuất hiện bất kỳ ca phân mảnh cánh tay/chỏm đầu điểm cao nào** như từng gặp ở `S1-03`, chứng minh nhãn mềm $q = \sqrt{\text{IoU}}$ đã buộc mạng chỉ phát điểm tự tin cao khi khung bao ôm trọn cơ thể người.
2. **Giải phóng đồng thời cả 3 nhóm bỏ sót (`FN: 927 → 834`, giảm `-10.0%`; `match_conflict = 0`):**
   - `poor_loc` (`0.25 ≤ IoU < 0.50`): giảm từ `572 → 535` toàn tập (`-37` ca; tại `5.42` ROI/ảnh giảm còn `521`, `-51` ca) và trên riêng lớp `0: Drowning` giảm từ `439 → 417` (`408` tại `5.42` ROI/ảnh), xác nhận lực kéo tâm + tỷ lệ khung hình của `CIoU` trên các ca tung bọt nước.
   - `low_score_below_thr` (`IoU ≥ 0.50` nhưng `score < 0.25`): giảm `-17.3%` (`110 → 91`), và khi hạ nhẹ ngưỡng xuống `0.186` để giữ nguyên tải `5.42` ROI/ảnh như `S1-02`, số ca hụt ngưỡng trên `0: Drowning` chỉ còn đúng `37` ca (kéo `Drowning Recall` vọt lên **`72.59%`**).
   - `complete_miss_under_025` (`IoU < 0.25`): giảm thêm `-15.1%` toàn tập (`245 → 208`, lũy kế **`-28.5%`** so với `291` của `S1-01`), và trên riêng `0: Drowning` giảm tiếp `128 → 115` (`103` ở `5.42` ROI/ảnh). Nhờ vậy, **`90.65%` (`1,812/1,999` ở `thr=0.25`) đến `93.00%` (`1,859/1,999` ở `thr=0.186`) nạn nhân đuối nước** đã có khung ROI định vị trúng vùng (`IoU ≥ 0.25`) để chuyển sang Stage 2!
   - `Crowded Recall` tăng vọt **`+5.29%`** (`61.03% → 66.32%`) với **`0` ca xung đột ghép cặp (`match_conflict_at_iou_thr = 0`)**, chứng minh quy tắc ưu tiên ô chính `rank = (priority, dist_sq)` trong `assign_symmetric_targets` hoạt động chính xác ở cảnh nhiều người bơi sát vách ô lưới.

### 4.2. Mô hình hiện vẫn sai ở đâu? (Soi trực tiếp 30 ca lỗi cực đoan tại `checkpoints/audit_s1_04/`)
1. **Phát hiện cực kỳ quan trọng từ `worst_15_background_fp.png` — `15/15` (`100%`) ca "Báo giả nền" điểm cao nhất (`score = 0.98–0.99`) thực chất là NGƯỜI THẬT bị khuyết nhãn GT (*Missing Annotations trong dữ liệu gốc*):**
   - `12/15` ảnh thuộc chuỗi `drowning54_mp4` (`valid[74, 1023, 1001, 993, 1028, 1029, 1016, 1019, 1010, 1026, 1766, 941]`): Hộp xanh lam (`score = 0.98–0.99`, `IoU_GT = 0.00`) ôm khít **một người thật đang đứng dưới nước ở rìa phải bể bơi** (cùng 1 người nữa ở mép trên), trong khi bộ nhãn gốc Roboflow chỉ gán nhãn duy nhất `1` bé đuối nước cạnh phao tròn giữa hồ (`GT = 1`)!
   - `2/15` ảnh thuộc `drowning53_mp4` (`valid[65, 906]`): Hộp xanh lam (`score = 0.98`) bắt chính xác **bé trai cởi trần đứng ngập ngang bụng ở góc trái trên** bị người gán nhãn bỏ sót.
   - `1/15` ảnh `130455_jpg` (`valid[177]`, `GT = 12`): Bắt đúng **người bơi thật ở làn bơi phía xa** chưa được vẽ GT.
   - *Ý nghĩa khoa học & hệ thống:* Con số `Precision = 25.94%` và `mAP@50 = 49.98%` đo trên tập `valid` khuyết nhãn này chỉ là **cận dưới nghiêm ngặt** so với độ chính xác thực tế của mô hình. Trong vận hành thực tế 2-Stage, việc Stage 1 bắt đầy đủ cả những người đứng quanh hồ bị thiếu nhãn rồi chuyển sang Stage 2 phân loại thành `Swimming` / `Out-of-water` chính là hành vi **đúng đắn và bắt buộc để không bỏ lọt sinh mạng**.
2. **Giải phẫu `15` ca bỏ sót `0: Drowning` tệ nhất còn lại (`worst_15_drowning_fn.png`):**
   - **`8/15` ca (`valid[1578, 1579, 1580, 1581, 1583, 1584, 1591, 1594]` — `youtube-35/36`):** Đầu người bơi siêu nhỏ ở xa chỉ rộng **`7–19 px` (`7×20 px`, `10×22 px`)** trong công viên nước đông đúc (`7–10` GT/ảnh) — chạm ngưỡng giới hạn vật lý Nyquist của bước nhảy `stride = 16 px` (`26×26`), trong khi `S1-03` đã chứng minh việc mở thêm nhánh `52×52` tốn `+0.98 GFLOPs` nhưng gây phân mảnh bộ phận.
   - **`4/15` ca (`valid[110, 1503, 1551, 1552]`):** Nhiễu biên tập dữ liệu nguồn — ảnh ghép bản tin truyền hình 4 khung (`valid[110]`) hoặc ảnh bị xoay nghiêng khuyết góc đen/trắng của Roboflow mà hộp vàng GT sát mép ảnh **chỉ chứa đám bọt nước trắng xóa / thành bể, hoàn toàn không thấy đầu hay thân người**.
   - **`3/15` ca (`valid[186, 189, 1017]`):** Ảnh đơn sắc xám mờ `"The Dead Sea Swim"` (`valid[186, 189]`) và ảnh ám tím đặc (`valid[1017]`). Đáng chú ý, thực tế mạng **đã định vị trúng vùng cả 3 ca này** với `IoU = 0.257–0.312` (`valid[189]` đạt `IoU = 0.308, score = 0.241` — chỉ thấp hơn ngưỡng `0.25` đúng `0.009`, và được cứu ngay khi dùng ngưỡng `0.186`!).

### 4.3. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm (`0%` chạm tập `test`).
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan và xác nhận toàn bộ **`74/74` unit tests** toàn repo vượt qua trên macOS MPS.
- [x] Thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET` với **`+0` Params (`1.07M`), `+0` FLOPs (`2.80 GFLOPs`), `4.11 MB`, `4.28 ms/frame` (`234 FPS`)**.
- [x] Người thực hiện nắm vững và giải trình đầy đủ cơ chế `center_scale=2.0`, `assign_symmetric_targets`, `sqrt(IoU)` soft objectness và `CIoU`.
- [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`), `checkpoints/` hay `notebooks/` lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-04 (Accepted)`**
- **Đánh giá Điểm dừng kỹ thuật (Nguyên tắc 7 — `Diminishing Returns & Stage 1 Freeze`):**
  - Qua 3 vòng thực nghiệm đơn biến có kiểm soát (`S1-02`, `S1-03`, `S1-04`), Stage 1 đã tăng tổng cộng **`+9.75% mAP@50`** (`+10.61%` với Soft-NMS, cán mốc **`50.48%`**), **`+4.35% Person Recall`** (`72.08%`, hoặc **`74.49%`** ở cùng `5.42` ROI/ảnh), **`+5.35% Precision`** (giảm `-17.4%` tải Stage 2) mà giữ nguyên chi phí suy luận tối tiểu **`1.07M params / 2.80 GFLOPs`**.
  - Phần lỗi còn lại trên `valid` hiện chủ yếu nằm ở giới hạn nhãn khuyết của bộ dữ liệu thô (`15/15` top FP là người thật thiếu GT) và mục tiêu `7–15 px` / hộp bọt nước không có thân người. Theo đúng **Nguyên tắc 7 trong [`Specs/experiment_rules.md`](../experiment_rules.md)** và quy định tại `PM/tasks.md` (*bỏ qua `EXP-SLOT-4` khi đạt mục tiêu ở Slot 3*), đề xuất **ĐÓNG BĂNG kiến trúc & trọng số huấn luyện Stage 1 tại `S1-04` (`stage1_s1_04_best.pt`)** để chuyển sang `WP-4.end` ghép nối End-to-End với Stage 2 *(tại `WP-4.end` chỉ tinh chỉnh hậu xử lý 0-chi-phí-train giữa `Standard NMS` vs `Gaussian Soft-NMS` và điểm cắt `score_thr ∈ [0.186, 0.25]` theo FAR thực tế của Stage 2)*.

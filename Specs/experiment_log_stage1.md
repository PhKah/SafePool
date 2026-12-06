# SafePool — Nhật Ký Thực Nghiệm Stage 1: Person Localizer (`0: person`, `416×416`)

> **Phạm vi file:** Bảng tổng hợp thực nghiệm độc lập dành riêng cho **Team Stage 1** (nhằm loại bỏ hoàn toàn xung đột Git khi chạy song song với Team Stage 2).  
> **Quy chuẩn chung, 7 nguyên tắc bác bỏ giả thuyết & bảng End-to-End:** Xem tại [`Specs/experiment_rules.md`](experiment_rules.md).  
> **Trần ngân sách cứng phân bổ cho Stage 1 (`416×416`):** **`Params ≤ 2.20M`** | **`Size ≤ 9.00 MB` (FP32)** | **`FLOPs ≤ 4.50 GFLOPs`** | **`Latency ≤ 18.0 ms/frame`** (`≥ 55 FPS`).

---

## 1. Bảng Tổng Hợp Thực Nghiệm Stage 1 (`valid` — `clean Group Split`, `seed = 42`)

*Gộp 3 lớp thành `0: person`, đánh giá đồng nhất trên `1,855` ảnh `valid` (`2,987` GT boxes, `0%` rò rỉ video nguồn, `@score_thr = 0.25`, `IoU ≥ 0.50`, Standard NMS; tuyệt đối chưa chạm tập `test`).*

| Run ID | Ngày | Owner | WP / Slot | Kế thừa | 1 Thay đổi duy nhất | Person Recall | Precision | `mAP@50` | Small-box (`<32²`) | `0: Drowning` Recall | Params / FLOPs / Size / FPS | Chi tiết Run | Trạng thái |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S1-00` | 2026-11-23 | Khánh | `WP-2.2` Sanity | `—` | Localizer mồi `TinyStage1Probe`, `2` ảnh (`7` GT), no reg/aug, 80 ep | `100.0%` | — | `100.0%` | — | — | `245.7K` / — / — / — | [`S1-00`](run_logs/S1-00_sanity_stage1.md) | **PASSED Gate 2** |
| `S1-01` | 2026-11-27 | Khánh | `WP-3.2` `D1` | `S1-00` | Baseline CNN 1-Head `26×26` (`Bounded Sigmoid + BCE/SmoothL1/GIoU`, `transform=None`) | `67.73%` | `20.59%` | `40.23%` | `64.11%` | `67.68%` | `1.07M` / `2.80G` / `4.11MB` / `275.6` *(MPS)* | [`S1-01`](run_logs/S1-01_khanh_d1-baseline.md) | *Mốc Baseline* |
| `S1-02` | 2026-11-29 | Khánh | `EXP-SLOT-1` (`#23`) | `S1-01` | `+ Stage1PoolAugmentation` (Gamma/Brightness/RGB/Glare + HFlip + ScaleTranslate; không `VerticalFlip`) | `68.97%` | `20.50%` | `44.89%` | `66.39%` | `67.48%` *(mù: `-20%`)* | `1.07M` / `2.80G` / `4.11MB` / `341.4` *(MPS)* | [`S1-02`](run_logs/S1-02_khanh_pool-augmentation.md) | **Accepted** *(Vượt bởi `S1-04`)* |
| `S1-03` | 2026-11-30 | Khánh | `EXP-SLOT-2` | `S1-02` | Nâng cấp kiến trúc lên 2-Head Top-Down FPN (`Stage1FPND2`: `P3 52×52` + `P4 26×26`) | `62.60%` *(Ep22: `69.4%`)* | `21.06%` | `41.70%` | `67.84%` *(Ep22: `72.6%`)* | `60.73%` | `1.26M` / `3.78G` / `4.86MB` / `221.3` *(MPS)* | [`S1-03`](run_logs/S1-03_khanh_lightweight-fpn.md) | **Rejected** *(Giữ `S1-02`)* |
| `S1-04` | 2026-11-30 | Khánh | `EXP-SLOT-3` | `S1-02` | `+ Stage1IoUAwareLoss` (`center_scale=2.0`, gán đối xứng 3 ô, `sqrt(IoU)` soft objectness `pos_weight=6.0`, `CIoU`) | `72.08%` *(`@5.42ROI`: `74.49%`)* | `25.94%` *(Soft: `26.73%`)* | `49.98%` *(Soft: `50.48%`)* | `67.63%` *(`@5.42ROI`: `68.26%`)* | `69.78%` *(`@5.42ROI`: `72.59%`)* | `1.07M` / `2.80G` / `4.11MB` / `233.6` *(MPS real)* | [`S1-04`](run_logs/S1-04_khanh_iou-aware-loss.md) | **Accepted** *(Vượt bởi `S1-05`)* |
| **`S1-05`** | **2026-12-01** | **Khánh** | **`EXP-SLOT-4`** | **`S1-04`** | **`Stage1DecoupledD3` (`1-Head 26×26`: nối biên `c3_down` + `dilation=1 replicate` + tách nhánh `reg` / `iou_obj`)** | **`72.25%`** *(`@4.47ROI`: **`73.35%`**)* | **`28.67%`** *(Soft: **`29.80%`**)* | **`52.76%`** *(Soft: **`52.76%`**)* | **`71.78%`** *(Soft: **`72.61%`**)* | **`70.14%`** *(`@4.47ROI`: **`71.19%`**)* | **`1.41M` / `3.25G` / `5.41MB` / `226.2`** *(MPS real)* | [`S1-05`](run_logs/S1-05_khanh_decoupled-iou-head.md) | **Accepted (Current Best — Chưa Freeze)** |

---

## 2. Tổng Kết Quỹ Đạo Tiến Hóa, Bảng Đối Chứng Ablation & Trạng Thái Mở Trước Freeze

### 2.1. Tổng hợp đóng góp từng biến cô lập (Controlled Ablation Trajectory: `S1-01 → S1-05`)

| Mốc thực nghiệm | Thay đổi cô lập so với mốc kế thừa | `mAP@50` (Std / Soft) | Person Recall | Precision (`ROI/ảnh`) | `Small-box` / `Crowded` | `0: Drowning` / `1: Out` / `2: Swim` | Chi phí Suy luận (`Params / FLOPs`) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1-01` (Baseline)** | CNN 1-Head `26×26` tự thiết kế từ đầu | `40.23%` / `39.87%` | `67.73%` | `20.59%` (`5.30`) | `64.11%` / `59.49%` | `67.68%` / `40.68%` / `71.49%` | `1.07M` / `2.80 GFLOPs` | Mốc đối chứng gốc |
| **`S1-02` (`+PoolAug`)** | `+ Stage1PoolAugmentation` (quang học + co giãn) | `44.89%` / `44.99%` (**`+4.66%`**) | `68.97%` (`+1.24%`) | `20.50%` (`5.42`) | `66.39%` / `61.03%` | `67.48%` / `49.15%` / `75.06%` | `1.07M` / `2.80 GFLOPs` (**`+0`**) | **Giữ** (xóa quá khớp, `-20%` ca mù) |
| **`S1-03` (`+2-Head FPN`)** | `+ Stage1FPND2` (`P3 52×52 + P4 26×26`) trên nền `S1-02` | `41.70%` / `41.41%` (`-3.19%`) | `62.60%` (`-6.37%`) | `21.06%` (`4.79`) | `67.84%` / `57.95%` | `60.73%` / `40.68%` / `69.89%` | `1.26M` / `3.78 GFLOPs` (`+0.98G`) | **Bác bỏ** (phân mảnh tay/đầu `score=0.94`) |
| **`S1-04` (`+IoULoss`)** | `+ Stage1IoUAwareLoss` (`3-cell + sqrt(IoU) + CIoU`) trên nền `S1-02` | `49.98%` / `50.48%` (**`+5.09%`** vs `S1-02`) | `72.08%` (`+3.11%`) | `25.94%` (`4.47`) | `67.63%` / `66.32%` | `69.78%` / `58.47%` / `79.20%` | `1.07M` / `2.80 GFLOPs` (**`+0`**) | **Giữ** (vượt mốc `50%` Soft-NMS) |
| **`S1-05` (`+D3 Head`)** | `+ Stage1DecoupledD3` (`c3_down + d=1 replicate + decoupled head`) trên nền `S1-04` | **`52.76%` / `52.76%`** (**`+2.78%`** vs `S1-04`) | **`72.25%`** *(`@4.47`: `73.35%`)* | **`28.67%`** (**`4.06`**) | **`71.78%` / `68.80%`** | **`70.14%` / `60.17%` / `78.74%`** | **`1.41M` / `3.25 GFLOPs`** (`+0.14ms`) | **Giữ (`Current Best` — chưa Freeze)** |
| **Tổng cải tiến ròng (`S1-01 → S1-05`)** | **Augmentation + IoU-Aware Loss + Boundary-Sharp Decoupled Head** | **`+12.53%` / `+12.89%`** | **`+4.52%`** *(`+5.62%` @ `4.47` ROI)* | **`+8.08%`** (`-23.4%` ROI Stage 2) | **`+7.67%` / `+9.31%`** | **`+2.46%` / `+19.49%` / `+7.25%`** | `+0.34M` / `+0.45G` (`72%` trần FLOPs) | **Đạt trần cao mới, vẫn còn dư địa `XLarge`** |

### 2.2. Bài học thực nghiệm từ `S1-05` & Dư địa mở trước khi Đóng băng (`Stage 1 chưa Freeze`)
1. **Thành tựu lớn nhất của `S1-05` (đã chứng minh qua kiểm định ghép cặp McNemar trên `2,987` GT):**
   - Nối biên `c3_down (52→26)` + `dilation=1 replicate` giúp lưới đơn `26×26` đạt **`Small-box Recall = 71.78%`** (`+4.15%`, $p = 0.0111$; Soft-NMS **`72.61%`** — ngang đỉnh FPN `52×52` mà **không bị phân mảnh bộ phận**), **`Medium-box = 75.80%`** (`+3.37%`, $p = 0.00098$), **`Crowded = 68.80%`** (`+2.48%`, $p = 0.0273$), **`Border = 68.09%`** (`+4.27%`, $p = 0.0192$), đồng thời kìm phình diện tích `poor_loc` (`1.711× → 1.321×`), giảm `-46` ca đảo hạng NMS (`231 → 185`), và cắt tải gửi sang Stage 2 xuống còn **`4.06` ROI/ảnh** với độ trễ chỉ `4.42 ms`.
2. **Dư địa kỹ thuật đã xác định chính xác bằng thống kê (lý do chưa đóng băng Stage 1 ngay):**
   - **Mục tiêu `XLarge ≥ 160×160 px` ($n = 626$):** Do bỏ `dilation=2` khỏi `reg_stem`, Recall nhóm này tụt **`-6.39%`** (`67.89% → 61.50%`, McNemar **$p = 0.000825$**; ví dụ `valid[413, 1479]`), trực tiếp kìm `0: Drowning Recall` ở `70.14%` (`71.19%` ở `@4.47` ROI). Khôi phục ngữ cảnh đa tầm nhìn ngay trong `reg_stem` (nhánh song song `dilation=1` + `dilation=2` cùng `replicate`) là giả thuyết có căn cứ mạnh nhất cho vòng tiếp theo (`S1-06`).
   - **Backlog `E3` (`+0` FLOPs):** Nhóm ảnh bão hòa thấp / xám mờ (`sat < 0.15`, `269` GT) đạt `66.54%` (còn thấp hơn ảnh màu `~6%`), lưu sẵn làm giả thuyết độc lập bổ sung `RandomDesaturate / Grayscale` trong `Stage1PoolAugmentation`.

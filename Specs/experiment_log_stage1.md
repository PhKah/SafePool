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
| `S1-03` | 2026-11-30 | Khánh | `EXP-SLOT-2` | `S1-02` | Nâng cấp kiến trúc lên 2-Head Top-Down FPN (`Stage1FPND2`: `P3 52×52` + `P4 26×26`) | `62.60%` *(Ep22: `69.4%`)* | `21.06%` | `41.70%` | **`67.84%`** *(Ep22: `72.6%`)* | `60.73%` | `1.26M` / `3.78G` / `4.86MB` / `221.3` *(MPS)* | [`S1-03`](run_logs/S1-03_khanh_lightweight-fpn.md) | **Rejected** *(Giữ `S1-02`)* |
| **`S1-04`** | **2026-11-30** | **Khánh** | **`EXP-SLOT-3`** | **`S1-02`** | **`+ Stage1IoUAwareLoss` (`center_scale=2.0`, gán đối xứng 3 ô, `sqrt(IoU)` soft objectness `pos_weight=6.0`, `CIoU`)** | **`72.08%`** *(`@5.42ROI`: **`74.49%`**)* | **`25.94%`** *(Soft: `26.73%`)* | **`49.98%`** *(Soft: **`50.48%`**)* | **`67.63%`** *(`@5.42ROI`: `68.26%`)* | **`69.78%`** *(`@5.42ROI`: **`72.59%`**)* | **`1.07M` / `2.80G` / `4.11MB` / `233.6`** *(MPS real)* | [`S1-04`](run_logs/S1-04_khanh_iou-aware-loss.md) | **Accepted (Current Best — Chốt Freeze)** |

---

## 2. Tổng Kết Quỹ Đạo Tiến Hóa, Bảng Đối Chứng Ablation & Kiểm Chứng 7 Nguyên Tắc Khoa Học

### 2.1. Tổng hợp đóng góp từng biến cô lập (Controlled Ablation Trajectory: `S1-01 → S1-04`)

| Mốc thực nghiệm | Thay đổi cô lập so với mốc kế thừa | `mAP@50` (Std / Soft) | Person Recall | Precision (`ROI/ảnh`) | `Crowded` Recall | `0: Drowning` / `1: Out` / `2: Swim` | Chi phí Suy luận (`Params / FLOPs`) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1-01` (Baseline)** | CNN 1-Head `26×26` tự thiết kế từ đầu | `40.23%` / `39.87%` | `67.73%` | `20.59%` (`5.30`) | `59.49%` | `67.68%` / `40.68%` / `71.49%` | `1.07M` / `2.80 GFLOPs` | Mốc đối chứng gốc |
| **`S1-02` (`+PoolAug`)** | `+ Stage1PoolAugmentation` (quang học + co giãn) | `44.89%` / `44.99%` (**`+4.66%`**) | `68.97%` (`+1.24%`) | `20.50%` (`5.42`) | `61.03%` (`+1.54%`) | `67.48%` / `49.15%` / `75.06%` | `1.07M` / `2.80 GFLOPs` (**`+0`**) | **Giữ** (xóa quá khớp, `-20%` ca mù) |
| **`S1-03` (`+2-Head FPN`)** | `+ Stage1FPND2` (`P3 52×52 + P4 26×26`) trên nền `S1-02` | `41.70%` / `41.41%` (`-3.19%`) | `62.60%` (`-6.37%`) | `21.06%` (`4.79`) | `57.95%` (`-3.08%`) | `60.73%` / `40.68%` / `69.89%` | `1.26M` / `3.78 GFLOPs` (`+0.98G`) | **Bác bỏ** (phân mảnh tay/đầu `score=0.94`) |
| **`S1-04` (`+IoULoss`)** | `+ Stage1IoUAwareLoss` (`3-cell + sqrt(IoU) + CIoU`) trên nền `S1-02` | **`49.98%` / `50.48%`** (**`+5.09%`** vs `S1-02`) | **`72.08%`** (`+3.11%`) | **`25.94%`** (**`4.47`**) | **`66.32%`** (**`+5.29%`**) | **`69.78%` / `58.47%` / `79.20%`** | **`1.07M` / `2.80 GFLOPs` (`+0`)** | **Giữ & Đóng băng Stage 1** |
| **Tổng cải tiến ròng (`S1-01 → S1-04`)** | **Data-Centric Aug + Physics/Geometry-Aware Loss** | **`+9.75%` / `+10.61%`** | **`+4.35%`** *(`+6.76%` @ `5.42` ROI)* | **`+5.35%`** (`-17.4%` ROI Stage 2) | **`+6.83%`** | **`+2.10%` / `+17.79%` / `+7.71%`** | **`+0` Params / `+0` FLOPs** | **Tối ưu Pareto trên trần Edge AI** |

### 2.2. Đối chiếu tuân thủ 7 Nguyên tắc trong [`Specs/experiment_rules.md`](experiment_rules.md) & Quyết định Đóng băng (`Stage 1 Freeze`)
1. **Nguyên tắc 1–4 (*Frozen Baseline, Empirical Falsification, Single-Variable Ablation & Clean Split*):**
   - Toàn bộ chuỗi `S1-01..S1-04` khóa cứng trên cùng `1,855` ảnh `valid` của `clean Group Split` (`seed=42`, `0%` chạm `test`).
   - Nhờ bác bỏ dứt khoát `S1-03` (`2-Head FPN`) nhưng soi kỹ ảnh lỗi `valid[1684, 418]` để rút ra đúng bệnh gốc (*lệch chuẩn điểm tự tin giữa `BCE` cứng `{0, 1}` và `IoU` thực tế*), `S1-04` quay về kế thừa `S1-02` và giải quyết triệt để bài toán bằng hàm mất mát mà **không tốn thêm dù chỉ 1 phép nhân cộng khi suy luận** (cũng đạt `Small-box Recall = 67.63%–68.26%` tiệm cận sát `67.84%` của FPN 2-Head!).
2. **Nguyên tắc 5–6 (*Slicing Metrics, Hard Edge Gate & Transparent Failure Logging*):**
   - Mọi phân khúc hiểm đều bứt phá đồng loạt (`0: Drowning = 69.78%` [hoặc `72.59%` ở `5.42` ROI/ảnh; `90.65%–93.00%` được định vị trúng vùng `IoU ≥ 0.25`], `Crowded = 66.32%`, `1: Out-of-water = 58.47%`), trong khi chỉ sử dụng **`48.8%` trần Params (`1.07M / 2.20M`)** và **`62.2%` trần FLOPs (`2.80 / 4.50 GFLOPs`)**.
3. **Nguyên tắc 7 (*Diminishing Returns & Stage 1 Model Freeze* — Chuyển giao sang `WP-4.end`):**
   - Phân tích 30 ca lỗi cực đoan còn lại của `S1-04` chỉ ra **`15/15` (`100%`) ca "FP nền" điểm cao nhất (`score = 0.98–0.99`) thực chất là người thật chưa được gán nhãn GT trong bộ dữ liệu gốc**, và `12/15` ca bỏ sót `Drowning` tệ nhất thuộc nhóm đầu người siêu nhỏ `7–19 px` (`< stride 16 px`) hoặc hộp bọt nước sát mép ảnh ghép/xoay không có thân người.
   - Do không gian cải tiến thêm trên kiến trúc 1-Head đã chạm trần nhiễu nhãn của tập dữ liệu, **Team Stage 1 chính thức chốt `S1-04` (`checkpoints/stage1_s1_04_best.pt`) làm ứng viên Đóng băng (`Stage 1 Freeze`)**, bỏ qua `EXP-SLOT-4` để bàn giao sang **`WP-4.end` (Ghép nối chuỗi `Stage 1 → NMS → Stage 2`)**:
     - **Chế độ mặc định tốc độ cao (`score_thr = 0.25`):** Xuất trung bình **`4.47` ROI/ảnh**, `Person Recall = 72.08%`, `0: Drowning Recall = 69.78%` (`90.65%` ở `IoU ≥ 0.25`), `mAP@50 = 49.98%` (`50.48%` nếu bật `Gaussian Soft-NMS`).
     - **Chế độ ưu tiên an toàn sinh mạng (`score_thr = 0.186`):** Xuất trung bình **`5.42` ROI/ảnh** (bằng đúng tải của `S1-02`), nâng **`Person Recall = 74.49%`** và **`0: Drowning Recall = 72.59%`** (`93.00%` ở `IoU ≥ 0.25`) — sẵn sàng chọn làm điểm vận hành chính thức tại `WP-4.end` nếu Stage 2 kiểm soát tốt `FAR`.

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
| `S1-05` | 2026-12-01 | Khánh | `EXP-SLOT-4` | `S1-04` | `Stage1DecoupledD3` (`1-Head 26×26`: nối biên `c3_down` + `dilation=1 replicate` + tách nhánh `reg` / `iou_obj`) | `72.25%` *(`@4.47ROI`: `73.35%`)* | `28.67%` *(Soft: `29.80%`)* | `52.76%` *(Soft: `52.76%`)* | **`71.78%`** *(Soft: `72.61%`)* | `70.14%` *(`@4.47ROI`: `71.19%`)* | `1.41M` / `3.25G` / `5.41MB` / `226.2` *(MPS real)* | [`S1-05`](run_logs/S1-05_khanh_decoupled-iou-head.md) | **Accepted** *(Vượt bởi `S1-06`)* |
| **`S1-06`** | **2026-12-02** | **Khánh** | **`EXP-SLOT-5`** | **`S1-05`** | **`Stage1MultiScaleDecoupledD3MS` (chia đôi kênh `d=1 + d=2/3`, `replicate`, `+0` Params/`+0` FLOPs vs `S1-05`)** | **`75.13%`** | **`30.19%`** *(Soft: **`30.21%`**)* | **`55.82%`** *(Soft: **`56.09%`**)* | **`70.75%`** *(Soft: `70.95%`)* | **`73.59%`** *(`IoU≥0.25`: **`93.10%`**)* | **`1.41M` / `3.25G` / `5.41MB` / `180.1`** *(MPS real)* | [`S1-06`](run_logs/S1-06_khanh_multiscale-decoupled-head.md) | **Accepted (Current Best — Chưa Freeze)** |

---

## 2. Tổng Kết Quỹ Đạo Tiến Hóa, Bảng Đối Chứng Ablation & Trạng Thái Mở Trước Freeze

### 2.1. Tổng hợp đóng góp từng biến cô lập (Controlled Ablation Trajectory: `S1-01 → S1-06`)

| Mốc thực nghiệm | Thay đổi cô lập so với mốc kế thừa | `mAP@50` (Std / Soft) | Person Recall | Precision (`ROI/ảnh`) | `Small` / `XLarge` / `Border` | `0: Drowning` / `1: Out` / `2: Swim` | Chi phí Suy luận (`Params / FLOPs`) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1-01` (Baseline)** | CNN 1-Head `26×26` tự thiết kế từ đầu | `40.23%` / `39.87%` | `67.73%` | `20.59%` (`5.30`) | `64.11%` / — / — | `67.68%` / `40.68%` / `71.49%` | `1.07M` / `2.80 GFLOPs` | Mốc đối chứng gốc |
| **`S1-02` (`+PoolAug`)** | `+ Stage1PoolAugmentation` (quang học + co giãn) | `44.89%` / `44.99%` (**`+4.66%`**) | `68.97%` (`+1.24%`) | `20.50%` (`5.42`) | `66.39%` / — / — | `67.48%` / `49.15%` / `75.06%` | `1.07M` / `2.80 GFLOPs` (**`+0`**) | **Giữ** (xóa quá khớp, `-20%` ca mù) |
| **`S1-03` (`+2-Head FPN`)** | `+ Stage1FPND2` (`P3 52×52 + P4 26×26`) trên nền `S1-02` | `41.70%` / `41.41%` (`-3.19%`) | `62.60%` (`-6.37%`) | `21.06%` (`4.79`) | `67.84%` / — / — | `60.73%` / `40.68%` / `69.89%` | `1.26M` / `3.78 GFLOPs` (`+0.98G`) | **Bác bỏ** (phân mảnh tay/đầu `score=0.94`) |
| **`S1-04` (`+IoULoss`)** | `+ Stage1IoUAwareLoss` (`3-cell + sqrt(IoU) + CIoU`) trên nền `S1-02` | `49.98%` / `50.48%` (**`+5.09%`** vs `S1-02`) | `72.08%` (`+3.11%`) | `25.94%` (`4.47`) | `67.63%` / `67.89%` / `63.82%` | `69.78%` / `58.47%` / `79.20%` | `1.07M` / `2.80 GFLOPs` (**`+0`**) | **Giữ** (vượt mốc `50%` Soft-NMS) |
| **`S1-05` (`+D3 Head`)** | `+ Stage1DecoupledD3` (`c3_down + d=1 replicate + decoupled`) trên nền `S1-04` | `52.76%` / `52.76%` (**`+2.78%`** vs `S1-04`) | `72.25%` (`+0.17%`) | `28.67%` (`4.06`) | **`71.78%`** / `61.50%` / `68.09%` | `70.14%` / `60.17%` / `78.74%` | `1.41M` / `3.25 GFLOPs` (`+0.45G`) | **Giữ** (phát hiện hụt `XLarge` `-6.39%`) |
| **`S1-06` (`+D3-MS`)** | `+ Stage1MultiScaleDecoupledD3MS` (`d=1 + d=2/3 replicate`) trên nền `S1-05` | **`55.82%` / `56.09%`** (**`+3.06%`** vs `S1-05`) | **`75.13%`** (**`+2.88%`**) | **`30.19%`** (**`4.01`**) | `70.75%` / **`76.04%`** / **`72.01%`** | **`73.59%` / `66.95%` / `79.77%`** | **`1.41M` / `3.25 GFLOPs` (`+0`)** | **Giữ (`Current Best` — chưa Freeze)** |
| **Tổng cải tiến ròng (`S1-01 → S1-06`)** | **Chuỗi 5 giả thuyết có kiểm định thống kê & bác bỏ thực nghiệm** | **`+15.59%` / `+16.22%`** | **`+7.40%`** | **`+9.60%`** (`-24.3%` ROI Stage 2) | **`+6.64%`** `Small` / **`+9.14%`** `Crowded` | **`+5.91%` / `+26.27%` / `+8.28%`** | `+0.34M` / `+0.45G` (`72%` trần FLOPs) | **Hiện là `Current Best`, mở dư địa `S1-07`** |

### 2.2. Kiểm định thống kê `S1-06` & Dư địa mở cho vòng tiếp theo (`Stage 1 chưa Freeze`)
- **Các điểm đã giải quyết triệt để ($p > 0.05$ trên kiểm định `H1–H3`):** Không còn sụt Recall ở vách ô lưới (`p=0.0616`), mép ảnh (`Border = 72.01%`, `p=0.0519`) hay ảnh ít màu/xám (`Low-Sat = 72.49%`, `p=0.2946`). `S1-06` đạt **`mAP@50 = 55.82%`** (Soft-NMS **`56.09%`**), **`Person Recall = 75.13%`**, **`Precision = 30.19%`**, **`0: Drowning Recall = 73.59%`** (**`93.10%` định vị trúng vùng `IoU ≥ 0.25`** chỉ với **`4.01` ROI/ảnh**), `XLarge = 76.04%` (`+14.54%`, $p < 10^{-12}$).
- **Ba dư địa có bằng chứng thống kê còn lại nếu tiếp tục mở `S1-07`:**
  1. **Phình kích thước hộp `Medium (32–96 px)`:** `220/510` ca `poor_loc` (`75.0%` bị phình `> 1.4×`, trung vị `2.148× GT`), khiến `0: Drowning` cỡ `Medium` chỉ đạt `65.30%`.
  2. **Cảnh đông người & che khuất (`H6`):** `Crowded ≥ 3` đạt `68.63%` vs `Sparse 79.31%` (`-10.67%`, $p < 10^{-10}$); GT chồng lấn (`IoU_GT ≥ 0.10`) tụt xuống `59.02%` (`-16.44%`, $p = 0.0033$).
  3. **Đảo hạng NMS (`H5`):** Tương quan `Pearson r(score, IoU) = 0.3119` khiến `192/510` hộp đạt `IoU ≥ 0.50, score ≥ 0.25` vẫn bị NMS xóa nhầm.

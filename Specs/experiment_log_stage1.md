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
| `S1-02` | 2026-11-29 | Khánh | `EXP-SLOT-1` (`#23`) | `S1-01` | `+ Stage1PoolAugmentation` (Gamma/Brightness/RGB/Glare + HFlip + ScaleTranslate; không `VerticalFlip`) | **`68.97%`** | `20.50%` | **`44.89%`** | `66.39%` | **`67.48%`** *(mù: `-20%`)* | **`1.07M` / `2.80G` / `4.11MB` / `341.4`** *(MPS)* | [`S1-02`](run_logs/S1-02_khanh_pool-augmentation.md) | **Accepted (Current Best)** |
| `S1-03` | 2026-11-30 | Khánh | `EXP-SLOT-2` | `S1-02` | Nâng cấp kiến trúc lên 2-Head Top-Down FPN (`Stage1FPND2`: `P3 52×52` + `P4 26×26`) | `62.60%` *(Ep22: `69.4%`)* | **`21.06%`** | `41.70%` | **`67.84%`** *(Ep22: `72.6%`)* | `60.73%` | `1.26M` / `3.78G` / `4.86MB` / `221.3` *(MPS)* | [`S1-03`](run_logs/S1-03_khanh_lightweight-fpn.md) | **Rejected** *(Giữ `S1-02`)* |

---

## 2. Tổng Kết Quỹ Đạo Tiến Hóa & Bài Học Ablation Study (Stage 1)

1. **`S1-01` (Baseline `D1` — `mAP@50 = 40.23%`):**
   - Thiết lập mốc chuẩn 1-Head `26×26` siêu gọn (`1.07M` params, `2.80 GFLOPs`, `0/2,987` ca trùng ô tâm).
   - Soi 30 ca lỗi phát hiện 3 nút thắt chính: quá khớp sớm sau Ep 11 (`val_loss = 2.50`), bỏ sót nạn nhân lớn ở cảnh tối đen/lóa nắng/lệch màu (`valid[1608, 1614, 227]`), và `59.3%` ca `FN` bị lệch biên `0.25 ≤ IoU < 0.50`.
2. **`S1-02` (`+Pool Augmentation` — `Accepted`, `Current Best` `mAP@50 = 44.89%` [`+4.66%`]):**
   - Với **`+0` Params và `+0` FLOPs**, xóa bỏ quá khớp sớm (`val_loss: 2.50 → 2.26`), tăng vọt `1: Out-of-water` (`+8.47%`), `2: Swimming` (`+3.57%`), `Small-box` (`+2.28%`), giảm `-20.0%` ca mù hoàn toàn trên lớp `0: Drowning` (`160 → 128`, cứu trực tiếp `valid[1608, 1616, 1614, 227]`).
3. **`S1-03` (`+2-Head FPN 52×52 + 26×26` — `Rejected`, giữ `S1-02`):**
   - Xác nhận Head `52×52` kéo mạnh `Small-box Recall` (đạt đỉnh `72.61%` ở Ep 22), nhưng khi đi kèm hàm `BCE` nhị phân cứng `{0, 1}` đã sinh hiệu ứng phụ **phân mảnh bộ phận cơ thể** (bắt riêng bàn tay/đầu đập nước với `score = 0.94, IoU = 0.06` tại `valid[1684, 418]`), kéo tụt `mAP@50` (`-3.19%`) và tốn thêm `+0.98 GFLOPs`.
   - **Định hướng kế tiếp (`S1-04`, kế thừa từ `Current Best = S1-02`):** Giữ kiến trúc 1-Head `26×26` gọn nhẹ (`2.80 GFLOPs`) và cải tiến **Hàm Loss (`IoU-aware Objectness` + gán nhãn mềm quanh tâm)** để đồng bộ `score ≈ IoU` và kéo nhóm `439` ca `Drowning` ở `0.25 ≤ IoU < 0.50` vượt ngưỡng `0.50` với `+0` FLOPs suy luận.

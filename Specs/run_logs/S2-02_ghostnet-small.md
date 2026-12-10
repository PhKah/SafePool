# Run S2-02: GhostNetSmall chính thức

> Cấu trúc theo run log Stage 1 và `Specs/run_logs/_template.md`. Lệnh train dùng Run ID `S2-02-cell-e`; báo cáo xếp đây là lần chạy cải tiến `S2-02`. Kết quả được đối chiếu với console train và artifact JSON.

---

## 1. Thông tin định danh và giả thuyết

- **Run ID báo cáo:** `S2-02` (JSON nguồn ghi `S2-02-cell-e`)
- **Ngày chạy:** `2026-12-08` (ngày ghi nhận phiên train)
- **Owner:** không có trong console log được cung cấp
- **Work Package:** `WP-3.1 / Stage 2`
- **Branch / commit trong JSON:** `Exp/s2-02`, commit ghi nhận `2ca437c`, `git_dirty=true`
- **Run kế thừa:** `S2-01` baseline
- **Thay đổi chính:** thay kiến trúc baseline CNN bằng GhostNetSmall chính thức; loss và cấu hình train giữ CE / AdamW / cosine như baseline.
- **Giả thuyết:** Ghost modules sinh đặc trưng bằng convolution chính và cheap depthwise convolution để giảm tham số/FLOPs; dự đoán giảm chi phí mô hình mà vẫn cải thiện hoặc giữ các chỉ số an toàn `Drowning Recall`, `FAR`, `Macro F1`.
- **Tiêu chí định lượng chốt trước khi chạy:** không có trong console log được cung cấp; nếu không có tài liệu chốt trước run thì phân loại lượt chạy này là exploratory.

## 2. Cấu hình tái lập

- **Dữ liệu/split:** `data/processed`, clean Group Split; train counts `8093 / 512 / 7125`, valid counts `1999 / 118 / 870` theo thứ tự lớp. Huấn luyện/eval dùng ROI đã chuẩn bị trong split này; console không nêu nguồn bbox dùng để tạo Oracle ROI.
- **Input:** ROI `128×128`, float32.
- **Kiến trúc:** 5 GhostModule nối tiếp với widths `(16, 24, 40, 64, 96)`, mỗi module primary `Conv2d 3×3, stride=2` + BN + ReLU, cheap depthwise `Conv2d 3×3, stride=1` + BN + ReLU; `AdaptiveAvgPool2d(1)` + Linear `96→3`. Đây là GhostNetSmall chính thức của dự án; không dùng Ghost bottleneck/shortcut.
- **Khởi tạo:** khởi tạo mặc định PyTorch; không pretrained.
- **Loss:** CrossEntropy, không class weight, label smoothing `0`.
- **Optimizer / scheduler:** AdamW, `lr=1e-3`, `weight_decay=1e-4`; CosineAnnealingLR, `T_max=60`.
- **Augmentation:** none.
- **Epoch / batch / seed:** tối đa `60`, early stop patience `12`, batch `64`, seed `42`; chạy `30` epochs, best epoch `18`, early stop.
- **Chọn checkpoint:** tối đa hóa `drowning_recall + macro_f1` trên valid; test chưa dùng.
- **Môi trường:** Python `3.13.9`, PyTorch `2.14.1+cu126`, RTX 3050 Laptop GPU, CPU Intel Family 6 Model 141, 6 torch threads.
- **Thời gian train:** `467.72 s`.
- **Kiểm thử trước train:** `python -m pytest tests/test_stage2_GhostNetSmall.py -q` → **9 passed in 12.63s**. Đây là unit tests, không phải đánh giá trên split test.
- **Lệnh train:** `python -m src.train_stage2_GhostNetSmall --run-id S2-02-cell-e --epochs 60 --batch-size 64 --lr 1e-3 --seed 42 --run-log-dir Specs/run_logs`.
- **Artifact theo console:** `Specs/run_logs/S2-02-cell-e.json`, `runs/S2-02-cell-e/results.json`, checkpoint `runs/S2-02-cell-e/best.pt` (không commit).
- **Checkpoint được chọn:** best epoch `18`; selection score `Drowning Recall + Macro F1 = 1.6895`.
- **Ghi chú tính toàn vẹn:** log ghi commit `2ca437c` và `git_dirty=true`; cần đối chiếu thay đổi source ở đúng thời điểm run trước khi đánh dấu tái lập chính thức.

## 3. Kết quả valid

| Chỉ số | GhostNetSmall S2-02 | Baseline S2-01 | Δ so với baseline |
| :--- | ---: | ---: | ---: |
| Drowning Recall | **86.89%** (`1737/1999`) | 81.19% | **+5.70 điểm %** |
| FAR | 13.46% (`133/988`) | **11.64%** (`115/988`) | +1.82 điểm % (xấu hơn) |
| Macro F1 | **82.06%** | 79.37% | **+2.69 điểm %** |
| Drowning precision / F1 | 92.89% / 89.79% | 93.38% / 86.86% | −0.50 / +2.93 điểm % |
| Person-out-of-water precision / recall / F1 | 85.42% / 69.49% / 76.64% | 84.54% / 69.49% / 76.28% | +0.88 / 0.00 / +0.36 điểm % |
| Swimming precision / recall / F1 | 73.85% / 86.67% / 79.75% | 65.80% / 87.13% / 74.98% | +8.05 / −0.46 / +4.77 điểm % |
| Macro precision / recall | 84.05% / 81.02% | 81.24% / 79.27% | +2.81 / +1.75 điểm % |
| Valid loss / accuracy | 0.4029 / 86.14% | 0.5548 / 82.46% | loss −0.1519 / accuracy +3.68 điểm % |

### Confusion matrix (rows = true, columns = predicted)

| Thật \ Dự đoán | Drowning | Person out of water | Swimming |
| :--- | ---: | ---: | ---: |
| Drowning | 1737 | 9 | 253 |
| Person out of water | 22 | 82 | 14 |
| Swimming | 111 | 5 | 754 |

### Chi phí và tốc độ

| Hạng mục | Giá trị | Ngưỡng WP-3.1 | Đánh giá |
| :--- | ---: | ---: | :--- |
| Params / trainable Params | 47,283 / 47,283 | ≤ 1.30M | Đạt |
| MACs / FLOPs mỗi ROI | 5,416,992 / 0.010834 G | ≤ 0.18 G FLOPs | Đạt |
| State dict | 0.202 MiB (`0.212 MB` thập phân) | ≤ 5.00 MB | Đạt |
| GPU latency median, B=1 | 1.344 ms/batch | — | Ghi nhận |
| GPU latency median, B=22 | 1.190 ms/batch (`0.0541 ms/ROI`) | ≤ 10 ms/batch | Đạt trên GPU |
| CPU latency median, B=22 | 11.371 ms/batch (`0.5169 ms/ROI`) | ≤ 10 ms/batch | Vượt nếu trần áp dụng cho CPU |

## 4. Phân tích lỗi và quyết định

- **Diễn biến train/valid:** best checkpoint ở epoch `18` (`train loss=0.0860`, `valid loss=0.4029`). Training dừng ở epoch `30` sau `12` epoch không vượt selection score tốt nhất; tại epoch cuối `train loss=0.0450`, `valid loss=0.7474`, Drowning Recall `76.24%`, Macro F1 `76.96%`, FAR `9.72%`. Valid loss và metric dao động mạnh theo epoch; điểm epoch cuối không thay thế metric của best checkpoint.
- **Điểm tiến bộ:** Drowning Recall tăng `5.70 điểm %`; số drowning bị bỏ sót giảm `376 → 262`. Macro F1 tăng `2.69 điểm %`. Swimming precision tăng rõ (`65.80% → 73.85%`) và F1 tăng `4.77 điểm %`.
- **Trade-off:** FAR tăng `1.82 điểm %`; số mẫu không drowning bị báo nhầm tăng `115 → 133`. Cần xem các FP đó và cân nhắc ngưỡng dự đoán nếu mục tiêu ưu tiên FAR.
- **Các lớp:** Person out of water recall không đổi (`69.49%`); Swimming recall giảm nhẹ `0.46 điểm %`.
- **Tài nguyên:** giảm `95.99%` Params, `90.72%` FLOPs và `95.52%` dung lượng so với S2-01. Latency B=22 tốt hơn trong log trên cả GPU và CPU; CPU vẫn vượt 10 ms/batch.
- **Quyết định:** **Provisional / candidate; chưa freeze Stage 2.** Drowning Recall và Macro F1 tăng nhưng FAR tăng `1.82 điểm %`; hiện mới có seed 42 và chưa đánh giá trên test.
- **Tiếp theo:** kiểm tra ROI của `Swimming → Drowning` (111 FP) và `Person out of water → Drowning` (22 FP); chạy thêm seed; khi cấu hình được chốt, đánh giá test một lần theo quy trình dự án.

## 5. Checklist trước khi chốt

- [x] Đã chạy unit tests trước train: `9 passed`.
- [x] Đã ghi nhận cấu hình, split, seed, checkpoint và metric valid từ run.
- [ ] Xác nhận các tiêu chí đạt/bác bỏ đã được đặt trước run; nếu không, đánh dấu exploratory.
- [x] Cập nhật Current Best Stage 2 sau review; không commit `.pt`/`.onnx`.


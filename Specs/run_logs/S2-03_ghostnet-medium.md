# Run S2-03: GhostNetMedium (`2.5×`) trên Stage 2

> Run log theo cấu trúc Stage 1 và `Specs/run_logs/_template.md`. Kết quả valid/chi phí lấy từ `Specs/run_logs/S2-03.json`; unit-test outcome lấy từ console output. Đây là kết quả sơ bộ, một seed, chưa dùng test.

---

## 1. Thông tin định danh và giả thuyết

- **Run ID:** `S2-03`
- **Ngày chạy:** `2026-12-09`
- **Owner:** -
- **Work Package:** `WP-3.1 / Stage 2`
- **Branch / commit:** nhánh `Exp/s2-03`
- **Kế thừa:** `S2-02` GhostNetSmall (`1.0×`)
- **Quan sát từ S2-02:** `Drowning Recall 86.89%`, `FAR 13.46%`, `Macro F1 82.06%`; recall lớp Person out of water còn `69.49%`.
- **Thay đổi dự kiến:** tăng độ rộng GhostNet từ `1.0×` lên `2.5×`, widths từ `(16,24,40,64,96)` lên `(40,60,100,160,240)`; giữ pipeline train.
- **Giả thuyết:** thêm năng lực biểu diễn có thể tăng Macro F1 và cải thiện lớp thiểu số Person out of water, trong giới hạn tài nguyên Stage 2.
- **Tiêu chí đạt/bác bỏ định lượng chốt trước run:** không có trong log được cung cấp; nếu không có tài liệu chốt trước run thì xem đây là exploratory ablation.

## 2. Cấu hình tái lập

- **Dữ liệu/split:** `data/processed`, clean Group Split; train `8093 / 512 / 7125`, valid `1999 / 118 / 870` theo thứ tự Drowning / Person out of water / Swimming.
- **Input:** ROI `128×128`, float32.
- **Kiến trúc:** GhostNetMedium, widths `(40,60,100,160,240)`, 5 GhostModule nối tiếp; primary Conv 3×3 stride 2 + BN + ReLU, cheap depthwise Conv 3×3 + BN + ReLU; GAP (`mean((2,3))`) + Linear `240→3`. From scratch; không pretrained, attention hay residual.
- **Loss:** CrossEntropy, không class weight, label smoothing `0`.
- **Optimizer / scheduler:** AdamW (`lr=1e-3`, `weight_decay=1e-4`), CosineAnnealingLR (`T_max=60`).
- **Augmentation:** none.
- **Epoch / batch / seed:** tối đa `60`, patience `12`, batch `64`, seed `42`; dừng tại epoch `24`, best epoch `12`.
- **Checkpoint selection:** tối đa hóa `Drowning Recall + Macro F1` trên valid.
- **Môi trường:** Python `3.13.9`, PyTorch `2.14.1+cu126`, RTX 3050 Laptop GPU, CPU Intel Family 6 Model 141, 6 torch threads.
- **Thời gian train:** `392.52 s` theo JSON.
- **Unit tests trước train:** `python -m pytest tests/test_stage2_GhostNetMedium.py -q` → **17 passed in 16.37s**. Đây là kiểm tra code, không phải đánh giá test set.
- **Lệnh train:** `python -m src.train_stage2_GhostNetMedium --run-id S2-03 --epochs 60 --batch-size 64 --lr 1e-3 --seed 42 --run-log-dir Specs/run_logs`.
- **Artifacts:** `Specs/run_logs/S2-03.json`, `runs/S2-03/results.json`, checkpoint `runs/S2-03/best.pt` (không commit weights).
- **Tính toàn vẹn:** JSON ghi commit `71bfb5a`, `git_dirty=true`. So với S2-02, ngoài chiều rộng model, code Medium dùng khởi tạo Kaiming tùy chỉnh trong khi GhostNetSmall dùng khởi tạo mặc định PyTorch; do đó đây chưa phải ablation chỉ thay width multiplier tuyệt đối.

## 3. Kết quả valid và hiệu số

| Chỉ số | S2-01 baseline | S2-02 GhostNetSmall | S2-03 GhostNetMedium | Δ S2-03 − S2-02 |
| :--- | ---: | ---: | ---: | ---: |
| Drowning Recall | 81.19% | **86.89%** | 85.69% | **−1.20 điểm %** |
| FAR | 11.64% | **13.46%** | 14.47% | **+1.01 điểm % (xấu hơn)** |
| Macro F1 | 79.37% | 82.06% | **83.10%** | **+1.05 điểm %** |
| Person out of water Recall | 69.49% | 69.49% | **85.59%** | **+16.10 điểm %** |
| Swimming Recall | 87.13% | **86.67%** | 83.68% | **−2.99 điểm %** |
| Valid loss | 0.5548 | **0.4029** | 0.5055 | +0.1026 (xấu hơn) |

GhostNetMedium so với baseline có Drowning Recall `+4.50 điểm %`, FAR `+2.83 điểm %` (xấu hơn), Macro F1 `+3.73 điểm %` và Person out of water Recall `+16.10 điểm %`.

### Per-class metrics của S2-03

| Lớp | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| Drowning | 92.30% | 85.69% | 88.87% | 1,999 |
| Person out of water | 80.16% | 85.59% | 82.79% | 118 |
| Swimming | 72.44% | 83.68% | 77.65% | 870 |

### Confusion matrix (rows = true, columns = predicted)

| Thật \ Dự đoán | Drowning | Person out of water | Swimming |
| :--- | ---: | ---: | ---: |
| Drowning | 1,713 | 16 | 270 |
| Person out of water | 10 | 101 | 7 |
| Swimming | 133 | 9 | 728 |

### Tài nguyên và tốc độ

| Hạng mục | S2-02 GhostNetSmall | S2-03 GhostNetMedium | Δ so với S2-02 | Ngân sách |
| :--- | ---: | ---: | ---: | ---: |
| Params | 47,283 | 287,763 | +240,480 (`6.09×`) | ≤ 1.30M: đạt |
| FLOPs/ROI | 0.01083 G | 0.05750 G | +0.04666 G (`5.31×`) | ≤ 0.18 G: đạt |
| State dict | 0.202 MiB | 1.122 MiB (`1.177 MB`) | +0.920 MiB (`5.55×`) | ≤ 5.00 MB: đạt |
| GPU latency median B=22 | 1.190 ms | 2.028 ms | +70.44% | ≤ 10 ms: đạt trên GPU |
| CPU latency median B=22 | 11.371 ms | 40.601 ms | +257.07% | ≤ 10 ms: không đạt nếu áp dụng cho CPU |

## 4. Phân tích và quyết định

- **Điểm cải thiện so với S2-02:** Macro F1 tăng `1.05 điểm %`; Person out of water Recall tăng `16.10 điểm %` (`82/118 → 101/118`). Đây là khác biệt nổi bật nhất của model Medium.
- **Trade-off an toàn:** Drowning Recall giảm `1.20 điểm %` (`1737/1999 → 1713/1999`) và FAR tăng `1.01 điểm %` (`133/988 → 143/988`). Swimming Recall cũng giảm `2.99 điểm %`.
- **Trade-off tài nguyên:** Params, FLOPs và dung lượng vẫn dưới trần, nhưng cao hơn GhostNetSmall `5.3–6.1×`; GPU batch-22 latency tăng `70%`, CPU batch-22 latency tăng lên `40.60 ms`.
- **Diễn biến train:** best epoch `12` (`train loss=0.0599`, `valid loss=0.5055`, DR `85.69%`, Macro F1 `83.10%`, FAR `14.47%`). Dừng epoch `24` sau 12 epoch không vượt score; epoch cuối có valid loss `0.6957`, DR `83.64%`, Macro F1 `82.14%`, FAR `11.13%`.
- **Độ tin cậy:** một seed; checkpoint chọn trên valid; code dirty; khác biệt khởi tạo giữa Small/Medium làm nhiễu phép quy kết tác động riêng của width.
- **Quyết định đề xuất:** giữ S2-03 như một điểm trade-off cho lớp Person out of water, **chưa chọn làm Current Best thay S2-02** vì Drowning Recall thấp hơn, FAR cao hơn và CPU latency cao.
- **Bước tiếp theo:** xác nhận owner/ngày; nếu muốn tách riêng tác động width, thống nhất cách khởi tạo Small/Medium rồi chạy nhiều seed. Xem lỗi Swimming→Drowning và kiểm tra ngưỡng FAR trên valid; chỉ dùng test khi đã chốt cấu hình.

## 5. Checklist

- [x] Unit tests pass: 17/17.
- [x] Cùng clean Group Split, seed 42, input và hyperparameters theo log.
- [x] Params/FLOPs/size nằm trong ngân sách; latency ghi riêng GPU và CPU.
- [ ] Xác nhận owner và tiêu chí định lượng đã chốt trước run.
- [ ] Lặp seed và chốt có/không thay S2-02 làm Current Best.
- [x] Đánh giá test sau khi chốt cấu hình; không commit `.pt`/`.onnx`.


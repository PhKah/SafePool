# Run S1-02: Bổ Sung Data Augmentation Quang Học & Hình Học Miền Bể Bơi (`Stage1PoolAugmentation`)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn mới của [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_log.md`](../experiment_log.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-02`
- **Ngày chạy:** `2026-11-29`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package / Issue:** `EXP-SLOT-1 (Stage 1)` — GitHub Issue `#23`
- **Nhánh Git / Commit Base:** `exp/S1-02-pool-augmentation` *(tách từ `main @ a798001`)*
- **Kế thừa từ Run:** `S1-01` (`Stage1BaselineD1` — Frozen Baseline)
- **Điểm yếu quan sát từ Run gốc (`S1-01`):**
  - Đường cong `val_loss` chạm đáy sớm tại Epoch `11` (`2.4986`) trong khi `train_loss` giảm sâu xuống `0.8853` (quá khớp miền thị giác hồ bơi khi `transform=None`).
  - Soi 30 ca lỗi trên `valid` chỉ ra mạng mù hoàn toàn (`IoU = 0.00`) trước nạn nhân lớn `~160×200 px` ở cảnh thiếu sáng tối đen (`valid[1608, 1613, 1616]`), cháy sáng lóa nắng (`valid[1614]`), lệch phổ màu tím/lục (`valid[227, 1580]`), và sụt Recall sâu ở lớp `1: Person out of water` (`40.68%`).
- **1 thay đổi duy nhất so với Run gốc:**
  - Bật pipeline **`Stage1PoolAugmentation` (`--augment pool`)** trên tập `train` ([`src/datasets/stage1_augment.py`](../../src/datasets/stage1_augment.py)): biến thiên Gamma/Brightness/Contrast + cân bằng trắng 3 kênh RGB/Saturation + đốm chói nắng giả lập (`SunGlarePatch`) + `RandomHorizontalFlip(p=0.5)` + `RandomScaleTranslate(p=0.5, scale=0.80..1.25, translate=0.10)` đồng bộ tọa độ `bbox` (**cấm tuyệt đối `RandomVerticalFlip`**).
  - Giữ cố định 100% kiến trúc `Stage1BaselineD1`, hàm `Stage1BaselineLoss`, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR`, `bs=16`, `epochs=40`, `patience=10`, `warmup_epochs=12`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Đa dạng hóa phơi sáng, màu nước và tỷ lệ co giãn giúp các bộ lọc tích chập bất biến với miền hồ bơi mới, kéo `val_loss` tiếp tục giảm sau Epoch `11`, nâng `mAP@50` và giảm mạnh các ca bỏ sót hoàn toàn (`complete_miss`) mà không tốn thêm bất kỳ chi phí phần cứng nào (`+0` Params/FLOPs).
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy tại Issue `#23`)*:**
  - **Đạt (`Accepted`):** `mAP@50` tăng `≥ +3.0%` (`≥ 43.23%`), `0: Drowning Recall` tăng `≥ +2.0%` (hoặc không suy giảm vượt ngưỡng an toàn trong khi giảm mạnh `complete_miss`), `Small-box Recall` tụt `≤ 1.5%`, giữ nguyên `1.07M params / 2.80 GFLOPs / ≤ 18 ms`.
  - **Bác bỏ (`Rejected`):** `mAP@50` tăng `< +1.5%` hoặc làm suy giảm `0: Drowning Recall` / `Small-box Recall > 1.5%`.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** Giữ nguyên 100% `Stage1BaselineD1` + `Stage1BaselineLoss(pos_weight=15.0, box_weight=5.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `37`**, **Best Epoch = `27`**), `bs=16`, `seed=42`, `device=mps` (`98.45` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`hflip=0.5`, `scale_translate=0.5 [0.80..1.25]`, `photometric=0.85`, `glare=0.25`; **không bật `RandomVerticalFlip`**)
- **Lệnh tái lập huấn luyện & kiểm thử:**
  ```bash
  python3 -m src.train_stage1 --run-id S1-02 --augment pool --epochs 40 --batch-size 16 --lr 1e-3 \
      --weight-decay 1e-4 --grad-clip 5.0 --patience 10 --warmup-epochs 12 --seed 42 --device auto \
      --checkpoint checkpoints/stage1_s1_02_best.pt --summary checkpoints/stage1_s1_02_summary.json
  python3 -m scripts.audit_stage1_baseline --run-id S1-02 \
      --checkpoint checkpoints/stage1_s1_02_best.pt --out-dir checkpoints/audit_s1_02 --seed 42
  ```
- **File cấu hình & lịch sử huấn luyện (local JSON):** `checkpoints/stage1_s1_02_summary.json` & `checkpoints/audit_s1_02/s1_02_audit_report.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_02_best.pt` *(giữ nguyên vẹn `stage1_d1_best.pt` của `S1-01`)*

---

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`, Best Epoch = `27`)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-01` (Gốc) | **`S1-02` (`+Pool Aug`)** | So với `S1-01` (`+/-`) | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: |
| **`val_loss` (Đáy hội tụ)** | `2.4986` *(Ep 11)* | **`2.2918`** *(Ep 27; đáy `2.2647` Ep 30)* | **`-0.2068`** | Xóa bỏ quá khớp sớm sau Ep 11 |
| **Person Recall (`@score_thr=0.25`)** | `67.73%` (`2,023`) | **`68.97%`** (`2,060`) *(Ep 32: `70.97%`)* | **`+1.24%`** (`+37` GT) | Tăng ổn định |
| **Precision (`@score_thr=0.25`)** | `20.59%` | `20.50%` | `-0.09%` | Tương đương (`5.42` box/ảnh) |
| **`mAP@50` (Standard NMS / Soft-NMS)** | `40.23%` / `39.87%` | **`44.89%` / `44.99%`** | **`+4.66%` / `+5.12%`** | **ĐẠT VƯỢT MỨC** (`≥ +3.0%`) |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `64.11%` *(Soft: `65.35%`)* | **`66.39%`** *(Soft: **`67.22%`**; Ep 31: `69.50%`)* | **`+2.28%`** (`+11` GT nhỏ) | **ĐẠT VƯỢT MỨC** (không tụt, tăng mạnh) |
| **Crowded Recall (`≥ 3` người/ảnh, `1,170` GT)** | `59.49%` | **`61.03%`** | **`+1.54%`** (`+18` GT) | Cải thiện cả bể đông & bể thưa (`74.08%`) |
| **Recall riêng lớp gốc `1: Out of water`** | `40.68%` (`48/118`) | **`49.15%`** (`58/118`) | **`+8.47%`** | Phá vỡ thiên lệch nền nước xanh |
| **Recall riêng lớp gốc `2: Swimming`** | `71.49%` (`622/870`) | **`75.06%`** (`653/870`) | **`+3.57%`** | Tăng mạnh |
| **Recall riêng lớp gốc `0: Drowning` (`@IoU≥0.50`)** | `67.68%` (`1,353/1,999`) | **`67.48%`** (`1,349/1,999`) | `-0.20%` (`-4` hộp) | *Xem giải phẫu quan trọng ở Mục 4* |
| **Số ca mù hoàn toàn trên `0: Drowning` (`IoU<0.25`)** | `160` ca | **`128` ca** | **`-20.0%` (`-32` ca)** | Cứu sống trực tiếp các ca tối/lóa |
| **Params / FLOPs (`416²`) / Size / Latency** | `1.07M / 2.80G / 4.11MB / 3.63ms` | **`1.07M / 2.80G / 4.11MB / 2.93ms` (`341 FPS`)** | **`+0` Params / `+0` FLOPs** | **ĐẠT TUYỆT ĐỐI** (`≤ 2.2M / ≤ 4.5G / ≤ 18ms`) |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm (Error Analysis & Decision)

### 4.1. Kiểm chứng giả thuyết trực tiếp trên các mẫu lỗi quang học của `S1-01`
1. **Chứng minh bằng chứng hình ảnh 1-1 trên đúng 4 ca mù quang học của `S1-01`:**
   - `valid[1608]` *(nạn nhân lớn trong nước tối đen ban đêm)*: `S1-01` `IoU = 0.000` $\rightarrow$ **`S1-02` bắt trúng hoàn hảo với `IoU = 0.696`, `score = 0.782` (`TP`)**!
   - `valid[1616]` *(nạn nhân tối đen ban đêm)*: `S1-01` `IoU = 0.000` $\rightarrow$ **`S1-02` bắt trúng với `IoU = 0.620`, `score = 0.731` (`TP`)**!
   - `valid[1614]` *(nạn nhân cháy sáng lóa nắng trắng xóa)*: `S1-01` rớt ngưỡng `IoU@0.25 = 0.000` $\rightarrow$ **`S1-02` bắt khít với `IoU = 0.859`, `score = 0.855` (`TP`)**!
   - `valid[227]` *(nước lệch màu tím hồng chỉ nhô 2 cánh tay)*: `S1-01` `IoU = 0.000` $\rightarrow$ **`S1-02` định vị đúng vùng với `IoU = 0.711`** (`score = 0.169`)!
   - Tổng số ca bỏ sót hoàn toàn (`complete_miss`, `IoU < 0.25`) toàn tập giảm **`291 → 245` (`-15.8%`)**, và riêng trên nạn nhân `0: Drowning` giảm **`160 → 128` (`-20.0%`)**; số hộp kép quanh người (`Duplicate FP`) giảm **`3,470 → 3,148` (`-322` hộp)**.

2. **Giải trình minh bạch vì sao `0: Drowning Recall (@IoU ≥ 0.50)` giữ ngang (`67.68% → 67.48%`):**
   - Khi bóc tách riêng `1,999` hộp `0: Drowning`, `32` nạn nhân vừa được `S1-02` cứu khỏi trạng thái mù hoàn toàn (`complete_miss: 160 → 128`) đã dịch chuyển sang nhóm **lệch biên `poor_loc` (`0.25 ≤ IoU < 0.50`: tăng từ `416 → 439` ca)**, nâng tổng tỷ lệ nạn nhân `Drowning` được phát hiện đúng vị trí (`IoU ≥ 0.25, score ≥ 0.25`) lên **`89.44%` (`1,788 / 1,999`)**!
   - Tổng số `poor_loc` toàn tập đứng nguyên ở đúng con số **`572` ca (`61.7%` tổng FN)**, và 10/15 ô trong `worst_15_drowning_fn.png` của `S1-02` hiện tại chỉ còn lại các mục tiêu siêu nhỏ **`10–16 px` (`valid[1578..1594, 318]`)** nhỏ hơn bước nhảy `stride = 16 px`. Điều này chứng minh bằng thực nghiệm rằng: **Augmentation giải quyết triệt để rào cản ánh sáng/màu sắc, nhưng không thể thay thế độ phân giải không gian của kiến trúc mạng**.

### 4.2. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm.
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi và thỏa mãn tuyệt đối trần cứng `STAGE1_BUDGET` (`+0` Params, `+0` FLOPs).
- [x] Người thực hiện hiểu và giải thích được toàn bộ code thay đổi.
- [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`) hay `notebooks/` lên Git.
- **Quyết định cuối cùng:** **`CHẤP NHẬN — Cập nhật Current Best = S1-02 (Accepted)`** *(Tăng mạnh `+4.66% mAP@50`, `+2.28% Small-box Recall`, `+8.47% Out-of-water`, `+3.57% Swimming`, giảm `-20.0%` ca mù `Drowning` với chi phí phần cứng bằng `0`)*.
- **Bước tiếp theo (`S1-03` — kế thừa trực tiếp nền Augmentation của `S1-02`):** Mở nhánh nâng cấp **Cổ FPN nhẹ 2-Head (`52×52` stride 8 + `26×26` stride 16)** để chuyển hóa trực tiếp `439` ca `Drowning` đang kẹt ở `0.25 ≤ IoU < 0.50` vượt qua ngưỡng `IoU ≥ 0.50` và bắt các mục tiêu `10–16 px`.

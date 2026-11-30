# Run S1-03: Bổ Sung Cổ Top-Down FPN Nhẹ 2-Head (`52×52` + `26×26` — `Stage1FPND2`)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S1-03`
- **Ngày chạy:** `2026-11-30`
- **Người thực hiện (Single Owner):** Phạm Nam Khánh
- **Liên kết Work Package:** `EXP-SLOT-2 (Stage 1)`
- **Nhánh Git / Commit Base:** `exp/S1-03-lightweight-fpn` *(tách từ `main @ bde626e`)*
- **Kế thừa từ Run:** `S1-02` (`Stage1BaselineD1 + Stage1PoolAugmentation` — `Current Best`)
- **Điểm yếu quan sát từ Run gốc (`S1-02`):**
  - Ở `S1-02`, dù Augmentation giảm `-20.0%` ca mù hoàn toàn trên lớp `0: Drowning` (`160 → 128`), `32` ca được cứu bị dồn vào nhóm lệch biên `poor_loc` (`0.25 ≤ IoU < 0.50`: `416 → 439` ca trên lớp `Drowning`; `572` ca toàn tập), giữ `0: Drowning Recall (@IoU≥0.50)` ở `67.48%`.
  - `10/15` ca bỏ sót `Drowning` tệ nhất còn lại là người ở xa rộng chỉ `10–15 px` (`valid[1578..1594, 318]`) — nhỏ hơn `stride = 16 px` của lưới `26×26`.
- **1 thay đổi duy nhất so với Run gốc:**
  - Nâng cấp kiến trúc từ 1-Head (`26×26`) lên **`Stage1FPND2` (`--arch d2_fpn`)** ([`src/models/stage1_fpn.py`](../../src/models/stage1_fpn.py)) có cổ Top-Down FPN nhẹ xuất **2 Detection Heads**: `P3 (52×52, stride 8 px)` cho mục tiêu nhỏ/vừa ($s_{\text{px}} \le 88\text{ px}$) và `P4 (26×26, stride 16 px)` cho mục tiêu vừa/lớn ($s_{\text{px}} \ge 44\text{ px}$).
  - Giữ cố định 100% `Stage1PoolAugmentation` (`--augment pool`), cấu trúc công thức hàm Loss (`Bounded Sigmoid + BCE + SmoothL1 + GIoU`), `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR`, `bs=16`, `clean Group Split` và `seed=42`.
- **Giả thuyết có thể bác bỏ:**
  - Bổ sung nhánh phân giải cao `P3 (52×52)` kết hợp ngữ nghĩa từ `P4 (26×26)` sẽ nâng mạnh `Small-box Recall`, kéo nhóm `poor_loc` vượt ngưỡng `IoU ≥ 0.50` để tăng đồng thời `mAP@50` và `0: Drowning Recall` trong trần `STAGE1_BUDGET`.
- **Tiêu chí Đạt / Bác bỏ định lượng *(chốt TRƯỚC khi chạy)*:**
  - **Đạt (`Accepted`):** `mAP@50 ≥ 47.89%` (`+3.0%`), `0: Drowning Recall ≥ 70.48%` (`+3.0%`), `Small-box Recall ≥ 69.89%` (`+3.5%`), `Crowded Recall ≥ 64.03%` (`+3.0%`), thỏa trần `STAGE1_BUDGET`.
  - **Bác bỏ (`Rejected`):** Không đạt ngưỡng cải thiện trên hoặc gây suy giảm `mAP@50` / `0: Drowning Recall`.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/stage1/manifest.json` — `8,655` `train` / `1,855` `valid`, `0%` chạm `test`)
- **Input size:** `416×416` (`RGB`, `float32 ∈ [0, 1]`)
- **Kiến trúc & Loss:** `Stage1FPND2` (`P3 52×52` + `P4 26×26`, `fpn_channels=96`) + `Stage1FPNLoss(pos_weight_p3=12.0, pos_weight_p4=15.0, box_weight=5.0)`
- **Optimizer / LR / Scheduler:** `AdamW(lr=1e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=40, eta_min=1e-5)` + `grad_clip=5.0`
- **Epochs / Batch Size / Seed:** Tối đa `40` epochs (`EarlyStopping` dừng tại **Epoch `23`**, **Best `mAP@50` Epoch = `13`**), `bs=16`, `seed=42`, `device=mps` (`53.04` phút)
- **Augmentation áp dụng:** `Stage1PoolAugmentation` (`--augment pool`, giống hệt `S1-02`; không `VerticalFlip`)
- **Lệnh tái lập:**
  ```bash
  python3 -m src.train_stage1 --run-id S1-03 --arch d2_fpn --augment pool --epochs 40 --batch-size 16 \
      --lr 1e-3 --weight-decay 1e-4 --grad-clip 5.0 --patience 10 --warmup-epochs 12 --seed 42 --device auto \
      --checkpoint checkpoints/stage1_s1_03_best.pt --summary checkpoints/stage1_s1_03_summary.json
  python3 -m scripts.audit_stage1_baseline --run-id S1-03 \
      --checkpoint checkpoints/stage1_s1_03_best.pt --out-dir checkpoints/audit_s1_03 --seed 42
  ```
- **File cấu hình & lịch sử huấn luyện (local JSON):** `checkpoints/stage1_s1_03_summary.json` & `checkpoints/audit_s1_03/s1_03_audit_report.json`
- **Vị trí lưu trọng số (git-ignored):** `checkpoints/stage1_s1_03_best.pt`

---

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`, Best `mAP@50` Epoch = `13`)

| Metric (Tổng thể & Phân khúc hiểm) | `S1-02` (`Current Best`) | **`S1-03` (`+2-Head FPN`)** | So với `S1-02` (`+/-`) | Đối chiếu ngưỡng Đạt / Trần |
| :--- | :---: | :---: | :---: | :---: |
| **Person Recall (`@score_thr=0.25`)** | **`68.97%`** *(Ep 32: `70.97%`)* | `62.60%` *(Ep 22: `69.40%`)* | **`-6.37%`** *(tại Ep 13)* | **KHÔNG ĐẠT** |
| **Precision (`@score_thr=0.25`)** | `20.50%` (`5.42` box/ảnh) | **`21.06%`** (`4.79` box/ảnh) | `+0.56%` (`-982` FP) | Giảm lượng hộp dư (`7,990 → 7,008`) |
| **`mAP@50` (`Standard NMS` / `Soft-NMS`)** | **`44.89%` / `44.99%`** | `41.70%` / `41.41%` | **`-3.19%` / `-3.58%`** | **BÁC BỎ** (mục tiêu `≥ 47.89%`) |
| **Small-box Recall (`< 32×32 px`, `482` GT)** | `66.39%` (`320/482`) | **`67.84%`** (`327/482`) *(Ep 22: **`72.61%`**!)* | **`+1.45%`** *(Peak **`+6.22%`**)* | **Xác nhận `P3 52×52` bắt vật nhỏ rất mạnh** |
| **Regular-box Recall (`≥ 32×32 px`, `2,505` GT)** | **`69.46%`** | `61.60%` *(Ep 22: `68.78%`)* | **`-7.86%`** *(tại Ep 13)* | Hiệu ứng phụ làm yếu nhóm người vừa/lớn |
| **Crowded Recall (`≥ 3` người/ảnh)** | **`61.03%`** | `57.95%` | `-3.08%` | **KHÔNG ĐẠT** |
| **Recall riêng lớp gốc `0: Drowning`** | **`67.48%`** (`1,349/1,999`) | `60.73%` (`1,214/1,999`) | **`-6.75%`** | **BÁC BỎ** (tổn hại nhóm an toàn sinh mạng) |
| **Recall riêng lớp gốc `1: Out of water`** | **`49.15%`** | `40.68%` | `-8.47%` | Sụt giảm |
| **Recall riêng lớp gốc `2: Swimming`** | **`75.06%`** | `69.89%` | `-5.17%` | Sụt giảm |
| **Params / FLOPs (`416²`) / Size / Latency** | **`1.07M / 2.80G / 4.11MB / 2.93ms`** | `1.26M / 3.78G / 4.86MB / 4.52ms` (`221 FPS`) | `+0.19M / +0.98G / +1.59ms` | Thỏa trần `STAGE1_BUDGET`, nhưng nặng hơn `S1-02` |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm (Empirical Falsification & Decision)

### 4.1. Tại sao `P3 (52×52)` tăng mạnh `Small-box Recall` (lên tới `72.61%` ở Ep 22) nhưng lại kéo tụt `mAP@50` (`-3.19%`) và `Drowning Recall`?
Thực nghiệm `S1-03` là minh chứng điển hình cho **Nguyên tắc 2 trong `Specs/experiment_rules.md`**: một nâng cấp kiến trúc hợp lý trên lý thuyết đã phát sinh **3 hiệu ứng phụ thực tế** khi kiểm tra trên dữ liệu và ảnh lỗi (`checkpoints/audit_s1_03/worst_15_background_fp.png`):

1. **Hiệu ứng phụ #1 — Phân mảnh bộ phận cơ thể (*Sub-part Fragmentation*) từ Head `P3 (52×52)`:**
   - Soi trực tiếp `valid[1684]` và `valid[418]` trong `worst_15_background_fp.png`: trên nạn nhân đuối nước có sải tay vùng vẫy rộng (`GT` lớn `~220×220 px`), Head `P3 (52×52)` có vùng nhìn nhỏ đã **bắt riêng bàn tay hoặc chỏm đầu đang đập nước thành một hộp nhỏ sắc nét với điểm tự tin cực cao (`score = 0.94`, `IoU = 0.06` so với hộp toàn thân)**.
   - Vì hộp bộ phận `score = 0.94` này nhỏ nên `IoU < 0.50` với hộp toàn thân của `P4` $\rightarrow$ **không bị NMS gộp bỏ**, lại chen lên đầu bảng xếp hạng Precision–Recall như một `False Positive` điểm `0.94`, kéo tụt trực tiếp diện tích `mAP@50` từ Ep 14 đến Ep 23 (dù `Person Recall` tăng từ `62.6%` lên `69.4%` và `Small-box Recall` đạt `72.61%` ở Ep 22!).
2. **Hiệu ứng phụ #2 — Chia nhỏ dữ liệu huấn luyện làm suy yếu Head `P4 (26×26)` trên người vừa/lớn:**
   - Ở `S1-02`, Head `26×26` duy nhất được học trên **100% số mẫu người**; sang `S1-03`, việc tách mẫu theo ngưỡng $s_{\text{px}}$ và chia đôi trọng số `0.5 × (loss_p3 + loss_p4)` làm tốc độ hội tụ của `P4` trên người vừa/lớn chậm đi rõ rệt (`Regular-box Recall` ở Ep 13 giảm `-7.86%`).
3. **Hiệu ứng phụ #3 — Lệch thang điểm tự tin (*Confidence Miscalibration*) giữa `2,704` ô `P3` và `676` ô `P4`:**
   - Do nhánh `Objectness` vẫn dùng nhãn nhị phân cứng `{0, 1}` độc lập với chất lượng khung bao thực tế (`IoU`), một ô `P3` nhìn thấy cạnh bàn tay rõ nét vẫn phát điểm `0.94` dù hộp nó vẽ chỉ đạt `IoU = 0.06` với GT!

### 4.2. Kiểm tra DoD & Quyết định cuối cùng
- [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm.
- [x] Đã kiểm tra đủ *Slicing Metrics*, soi 30 ca lỗi trực quan và kiểm tra cổng `STAGE1_BUDGET`.
- [x] Người thực hiện hiểu và giải trình đầy đủ cơ chế phát sinh hiệu ứng phụ của kiến trúc 2-Head FPN.
- [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`) hay `notebooks/` lên Git.
- **Quyết định cuối cùng:** **`LOẠI BỎ — Giữ nguyên mốc Current Best = S1-02 (Rejected)`**
  - *Lý do:* Tăng chi phí phần cứng (`+0.19M` params, `+0.98 GFLOPs`, `+1.59 ms`) nhưng vi phạm ngưỡng Đạt (`mAP@50` giảm `-3.19%`, `0: Drowning Recall` giảm `-6.75%` tại Best `mAP@50` Epoch). Giữ nguyên kiến trúc 1-Head gọn nhẹ `S1-02` (`1.07M / 2.80 GFLOPs`, `mAP@50 = 44.89%`) làm **`Current Best`**.
- **Định hướng đúc kết cho `S1-04` (Kế thừa trực tiếp từ `Current Best = S1-02`, `1-Head 26×26`):**
  - Cả `S1-02` và `S1-03` đều chỉ thẳng vào cùng **1 nút thắt gốc rễ ở hàm Loss**: nhánh `Objectness` đang học nhãn cứng `{0, 1}` tại duy nhất 1 ô tâm (tách rời khỏi `IoU` thực tế của hộp dự đoán). Thay đổi đúng 1 biến ở `S1-04` sang **IoU-aware Objectness + Gán nhãn lân cận tâm trên kiến trúc gọn `D1 (26×26)`** sẽ đồng thời căn chỉnh `score ≈ IoU` (tăng mạnh `mAP@50` & `Precision`) và kéo `439` ca `Drowning` ở vùng `0.25 ≤ IoU < 0.50` vượt ngưỡng `0.50` với **`+0` Params và `+0` FLOPs**!

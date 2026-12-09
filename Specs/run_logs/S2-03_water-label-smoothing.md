# Run S2-03: `water` + Label Smoothing (`0.05`)

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).

---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S2-03`
- **Ngày chạy:** `2026-12-06`.
- **Người thực hiện (Single Owner):** Phan Minh Duy.
- **Liên kết Work Package:** `WP-3.1` (Stage 2).
- **Nhánh Git / Commit Hash:** `exp/S2-02-stage2-baseline-options @ 6cee086`
- **Kế thừa từ Run:** `S2-02` (`Stage2Baseline` + augmentation `water`, không class weight, label smoothing `0`).
- **Điểm yếu quan sát từ Run gốc:** Current Best S2-02 có Drowning Recall `88.74%` và FAR `11.84%`; cần kiểm tra label smoothing có cải thiện thêm mà không đảo ngược hiệu quả này không.
- **1 thay đổi duy nhất so với Run gốc:** Thêm `label_smoothing=0.05` so với cấu hình S2-02; giữ nguyên `water`, kiến trúc, class weight và các hyperparameter khác.
- **Giả thuyết có thể bác bỏ:** Label smoothing sẽ giúp regularize xác suất lớp và cải thiện Drowning Recall / FAR so với S2-02 (`88.74%` / `11.84%`) mà không vượt ngân sách Stage 2.
- **Tiêu chí Đạt / Bác bỏ định lượng:**
  - **Đạt (`Accepted`):** So với S2-02, Drowning Recall `> 88.74%`, FAR `< 11.84%`, Params `≤ 1.30M`, FLOPs `≤ 0.18G/ROI`, Size `≤ 5MB`; latency được ghi theo thiết bị đo.
  - **Bác bỏ (`Rejected`):** Không đạt một trong hai điều kiện Recall/FAR hoặc vượt trần Params / FLOPs / Size.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/processed`); train `8,093 / 512 / 7,125`, valid `1,999 / 118 / 870` theo lớp `0 / 1 / 2`.
- **Input / ROI size:** `128×128`
- **Hàm mất mát (Loss):** `CrossEntropyLoss(label_smoothing=0.05)`, không class weight
- **Optimizer / LR / Scheduler:** `AdamW`, `lr=0.001`, `weight_decay=0.0001`, `CosineAnnealingLR`
- **Epochs / Batch Size / Seed:** tối đa `60`, early stop tại epoch `34`, best epoch `22`, patience `12`, batch size `64`, seed `42`
- **Augmentation áp dụng:** Train `water`: `Resize(128×128)` → `RandomHorizontalFlip(p=0.5)` → `ColorJitter(0.25, 0.25, 0.20, 0.04)` → `GaussianBlur(3×3, sigma 0.1–1.2, p=0.2)` → `ToTensor` → `RandomErasing(p=0.15, scale=0.02–0.12)`; không lật dọc.
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế:**
  ```bash
  python -m src.train_stage2_baseline --run-id S2-03 --model baseline --augment water --class-weight none --label-smoothing 0.05 --epochs 60 --patience 12 --batch-size 64 --lr 0.001 --weight-decay 0.0001 --num-workers 0 --seed 42 --device auto --run-log-dir Specs/run_logs
  ```
- **File cấu hình & lịch sử huấn luyện (local JSON):** [`runs/S2-03/results.json`], [`runs/S2-03/history.csv`].
- **Vị trí lưu trọng số (không commit lên Git):** `runs/S2-03/best.pt`

---

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`)

### Stage 2 (ROI Behavior Classifier)

| Metric | Giá trị đạt được | So với Current Best S2-02 | Đối chiếu ngưỡng Đạt/Trần |
| :--- | :---: | :---: | :---: |
| **`0: Drowning` Recall** *(Mục tiêu hệ thống `≥ 90%`)* | `87.19%` (1,743/1,999) | `−1.55 điểm %` | Thấp hơn Current Best |
| **`1: Person out of water` Recall** | `83.05%` (98/118) | `+8.47 điểm %` | — |
| **`2: Swimming` Recall** | `86.67%` (754/870) | `−1.26 điểm %` | — |
| **Macro F1-Score** | `84.53%` | `−0.01 điểm %` | — |
| **False Alarm Rate (FAR)** | `11.54%` (114/988) | `−0.30 điểm %` | Thấp hơn Current Best |
| **Params / FLOPs (`128²`) / Size (MB) / CPU latency N=22** | `1,178,195 / 0.1168G / 4.52 MiB (4.74 MB) / median 21.38ms, p95 22.73ms` | — | Params/FLOPs/Size đạt; latency là phép đo CPU, chưa có benchmark thiết bị triển khai |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm

- **Kiểm chứng giả thuyết & Hiệu ứng phụ:** So với Current Best S2-02, Drowning Recall giảm `1.55 điểm %` (`88.74% → 87.19%`), FAR giảm `0.30 điểm %` (`11.84% → 11.54%`) và Macro F1 giảm `0.01 điểm %` (`84.54% → 84.53%`). Recall của `Person out of water` tăng `8.47 điểm %` (`74.58% → 83.05%`), còn Recall của `Swimming` giảm `1.26 điểm %` (`87.93% → 86.67%`). FAR cải thiện nhưng Drowning Recall không đạt tiêu chí tăng so với S2-02; vì vậy giả thuyết không được xác nhận.
- **Mô hình vẫn đang sai ở đâu?** Confusion matrix của S2-06 ghi nhận `256` ca Drowning bị phân loại sai: `246` thành Swimming và `10` thành Person out of water. FAR là `114/988`: có `106` ca Swimming và `8` ca Person out of water bị gán Drowning. Trong lớp Person out of water còn `20` ca bị phân loại sai (`8` thành Drowning, `12` thành Swimming).
- **Kiểm tra DoD trước khi mở PR:**
  - [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm.
  - [x] Đã kiểm tra đủ *Slicing Metrics* và thỏa mãn trần cứng ngân sách Edge AI của Stage.
  - [x] Người thực hiện hiểu và giải thích được toàn bộ code thay đổi (kể cả phần Coding Agent sinh ra).
  - [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** `LOẠI BỎ — Giữ nguyên mốc cũ (Rejected)` — Drowning Recall giảm so với Current Best S2-02 dù FAR giảm; giữ S2-02 làm Current Best.
- **Gợi ý cho vòng tiếp theo:** Thử `smoothed class weights` để cải thiện Recall lớp `Person out of water`; so với Current Best S2-02, đồng thời giữ Drowning Recall ít nhất `88.74%` và FAR dưới `11.84%`.

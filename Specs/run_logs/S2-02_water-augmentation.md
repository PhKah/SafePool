# Run S2-02: Augmentation `water` trên Stage2Baseline

> **Quy tắc:** Nhật ký thực nghiệm bất biến (*Append-only*) theo chuẩn [`Specs/run_logs/_template.md`](_template.md) & [`Specs/experiment_rules.md`](../experiment_rules.md).


---

## 1. Thông Tin Định Danh & Giả Thuyết Kiểm Thử

- **Run ID:** `S2-02`
- **Ngày chạy:** `2026-12-06`.
- **Người thực hiện (Single Owner):** Phan Minh Duy.
- **Liên kết Work Package:** `WP-3.1` (Stage 2).
- **Nhánh Git / Commit Hash:** Branch hiện tại `exp/S2-02-stage2-baseline-options @ 31d44fd`.
- **Kế thừa từ Run:** `S2-01` (baseline chính thức; augmentation `none`).
- **Điểm yếu quan sát từ Run gốc:** S2-01 đạt Drowning Recall `81.99%` (1,639/1,999), FAR `15.28%` (151/988); có `345` ca Drowning → Swimming và `133` ca Swimming → Drowning.
- **1 thay đổi duy nhất so với Run gốc:** Bật augmentation `water`; giữ nguyên Stage2Baseline, CrossEntropy không weight/smoothing và các hyperparameter huấn luyện.
- **Giả thuyết có thể bác bỏ:** Các lỗi Drowning ↔ Swimming có thể một phần liên quan đến biến thiên màu, độ sáng và độ nét của ROI (nguyên nhân ảnh chưa được xác nhận). Nếu chỉ thêm augmentation `water`, Drowning Recall sẽ cao hơn `81.99%` và FAR thấp hơn `15.28%` trên cùng valid.
- **Tiêu chí Đạt / Bác bỏ định lượng:**
  - **Đạt (`Accepted`):** Drowning Recall `> 81.99%` và FAR `< 15.28%` so với S2-01; Params / FLOPs / Size nằm trong trần Stage 2. Ghi nhận riêng latency theo thiết bị đo.
  - **Bác bỏ (`Rejected`):** Không đạt một trong hai điều kiện Drowning Recall / FAR hoặc vượt trần Params / FLOPs / Size Stage 2.

---

## 2. Cấu Hình Tái Lập (Reproducibility Config)

- **Dữ liệu & Split:** `clean Group Split` (`data/processed`); train `8,093 / 512 / 7,125`, valid `1,999 / 118 / 870` theo lớp `0 / 1 / 2`.
- **Input / ROI size:** `128×128`
- **Hàm mất mát (Loss):** `CrossEntropyLoss`, không class weight, label smoothing `0`
- **Optimizer / LR / Scheduler:** `AdamW`, `lr=0.001`, `weight_decay=0.0001`, `CosineAnnealingLR`
- **Epochs / Batch Size / Seed:** tối đa `60`, early stop tại epoch `39`, best epoch `27`, patience `12`, batch size `64`, seed `42`
- **Augmentation áp dụng:** Train `water`: `Resize(128×128)` → `RandomHorizontalFlip(p=0.5)` → `ColorJitter(0.25, 0.25, 0.20, 0.04)` → `GaussianBlur(3×3, sigma 0.1–1.2, p=0.2)` → `ToTensor` → `RandomErasing(p=0.15, scale=0.02–0.12)`; không lật dọc.
- **Lệnh tái lập huấn luyện, hậu kiểm & kiểm định cơ chế:**
  ```bash
  python -m src.train_stage2_baseline --run-id S2-02 --model baseline --augment water --class-weight none --label-smoothing 0 --epochs 60 --patience 12 --batch-size 64 --lr 0.001 --weight-decay 0.0001 --num-workers 0 --seed 42 --device auto --run-log-dir Specs/run_logs
  ```
- **File cấu hình & lịch sử huấn luyện (local JSON):** [`runs/S2-02/results.json`], [`runs/S2-032/history.csv`]
- **Vị trí lưu trọng số (không commit lên Git):** `runs/S2-02/best.pt`

---

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`)

### Stage 2 (ROI Behavior Classifier)

| Metric | S2-02 | So với S2-01 | Đối chiếu ngưỡng Đạt/Trần |
| :--- | :---: | :---: | :---: |
| **`0: Drowning` Recall** | `88.74%` (1,774/1,999) | `+6.75 điểm %` | Tăng so với baseline |
| **`1: Person out of water` Recall** | `74.58%` (88/118) | `+0.85 điểm %` | — |
| **`2: Swimming` Recall** | `87.93%` (765/870) | `+3.91 điểm %` | — |
| **Macro F1-Score** | `84.54%` | `+5.16 điểm %` | — |
| **False Alarm Rate (FAR)** | `11.84%` (117/988) | `−3.44 điểm %` | Giảm so với baseline |
| **Params / FLOPs (`128²`) / Size / CPU latency N=22** | `1,178,195 / 0.1168G / 4.52 MiB (4.74 MB) / median 17.14ms, p95 20.43ms` | Cùng model size | Params/FLOPs/size đạt; CPU latency vượt `10ms` |

---

## 4. Phân Tích Lỗi & Kết Luận Thực Nghiệm

- **Kiểm chứng giả thuyết & Hiệu ứng phụ:** So với S2-01, Drowning Recall tăng từ `81.99%` lên `88.74%` (`+6.75 điểm %`), FAR giảm từ `15.28%` xuống `11.84%` (`−3.44 điểm %`); Drowning FN giảm `360 → 225`, false alarm giảm `151 → 117`. Hai metric giả thuyết cải thiện trên valid. Latency N=22 median `17.14ms` được đo trên CPU vì run này dùng `device=cpu`; chưa có benchmark trên phần cứng triển khai. Drowning Recall vẫn thấp hơn mục tiêu hệ thống `90%` `1.26 điểm %`.
- **Mô hình vẫn đang sai ở đâu?** Còn `219` ca Drowning bị dự đoán Swimming và `98` ca Swimming bị dự đoán Drowning. Drowning Recall vẫn thấp hơn mục tiêu hệ thống `90%` `1.26` điểm %.
- **Kiểm tra DoD trước khi mở PR:**
  - [x] Đã chạy trên đúng `clean Group Split` (`seed=42`) và cùng hàm eval chuẩn của nhóm; chỉ báo cáo valid, chưa dùng test.
  - [x] Đã kiểm tra đủ *Slicing Metrics* và thỏa mãn trần cứng ngân sách Edge AI của Stage. Chưa có benchmark latency trên phần cứng triển khai; CPU N=22 median `17.14ms` được ghi nhận riêng.
  - [x] Người thực hiện hiểu và giải thích được toàn bộ code thay đổi (kể cả phần Coding Agent sinh ra); artifacts không xác nhận.
  - [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Quyết định cuối cùng:** `CHẤP NHẬN — Cập nhật Current Best (Accepted)` — Drowning Recall tăng và FAR giảm so với S2-01; latency cao hơn là số đo trên CPU, cần benchmark riêng trên phần cứng triển khai.
- **Gợi ý cho vòng tiếp theo:** Đo lại latency trên phần cứng mục tiêu và xem các ROI Drowning ↔ Swimming còn nhầm; giữ seed `42` và chỉ thay một yếu tố mỗi run.

# SafePool — Bộ Quy Tắc & Nguyên Tắc Thực Nghiệm Khoa Học (Experiment Rules)

> Tuân thủ **Nguyên tắc 2** trong [`bare_minimum.md`](bare_minimum.md): Mọi thay đổi về kiến trúc, siêu tham số, hàm mất mát hay tiền xử lý/augmentation đều phải được ghi lại minh bạch kèm lý do kỹ thuật và kết quả trên **clean Group Split**.  
> **Cấu trúc tách bảng chống xung đột Git:**
> - **Stage 1 (Person Localizer):** [`Specs/experiment_log_stage1.md`](experiment_log_stage1.md)
> - **Stage 2 (ROI Behavior Classifier):** `Specs/experiment_log_stage2.md` *(do Team Stage 2 quản lý)*
> - **Run Log chi tiết từng lượt chạy:** [`Specs/run_logs/`](run_logs/_template.md) *(Append-only; file trọng số `*.pt`, `*.onnx` giữ cục bộ theo [`.gitignore`](../.gitignore))*

---

## 1. Phân Quyền & Quy Trình Thực Nghiệm Nhóm (2-Tier Git Workflow)

| Thành phần | Quyền chỉnh sửa | Quy tắc kiểm soát |
| :--- | :--- | :--- |
| **Run Log cá nhân** (`Specs/run_logs/<RunID>_<ten>_<ten-ngan>.md`) | **Mọi thành viên** | **Chỉ thêm mới (*Append-only*):** Ai chạy người đó tạo file từ [`_template.md`](run_logs/_template.md). Không xóa hay sửa đè số liệu run cũ; chạy lại $\rightarrow$ cấp ID mới (`S2-02b`). |
| **Bảng Tổng Hợp Theo Stage** (`experiment_log_stage1.md` / `experiment_log_stage2.md`) | **Phụ trách từng Stage / Tech Lead** | **Tách độc lập 2 Stage:** Team Stage 1 và Team Stage 2 cập nhật trên 2 file riêng biệt để không bao giờ xung đột Git khi chạy song song. |

### Quy trình 5 bước khi thực hiện cải tiến (Giai đoạn 3–4)
1. **Claim Run ID & Chốt giả thuyết có thể bác bỏ:** Kiểm tra WIP ($\le 1\text{--}2$ việc/người), lấy Run ID kế tiếp (`S1-xx` / `S2-xx`), chốt **1 biến thay đổi duy nhất** và **ngưỡng Đạt / Bác bỏ định lượng trước khi chạy** dựa trên *Error Analysis* của Run gốc.
2. **Nhánh riêng & Pipeline cố định:** Tạo branch riêng (vd: `exp/S1-03-lightweight-fpn`), chạy bằng script train/eval, `seed=42` & `clean Group Split` chuẩn chung của nhóm (tuyệt đối không đổi tập `valid` hay chạm vào tập `test` trước `WP-4.end`).
3. **Lưu log & Kiểm tra tại chỗ:** Tự động xuất cấu hình/lịch sử JSON kèm `commit hash`, `seed`, hyperparams, metrics tổng + *Slicing Metrics* và `Params / FLOPs / Size / FPS`. *(Giữ `.pt` tại local/Drive, không push lên Git).*
4. **Tạo Run Log & Mở PR:** Copy [`Specs/run_logs/_template.md`](run_logs/_template.md) thành file riêng của run đó, điền phần *Phân tích lỗi* và đề xuất **`Giữ (Accepted)`** hoặc **`Loại (Rejected)`**, rồi mở Pull Request.
5. **Duyệt & Cập nhật Bảng Stage:** Đối chiếu kết quả thực tế với ngưỡng Đạt/Bác bỏ ban đầu và trần phần cứng để ghi vào bảng tổng hợp của Stage tương ứng *(kể cả run `Loại (Rejected)` vẫn được ghi nhận minh bạch phục vụ bảng Ablation Study)*.

---

## 2. Bảy Nguyên Tắc Thực Nghiệm Cải Tiến Mô Hình Học Sâu

1. **Khóa cứng Mốc đối chứng (*Frozen Baseline & Sanity Check*):** Xây dựng Baseline tối giản trước tiên, vượt qua `Gate 2` Sanity Check 1-batch (`Loss → 0`), và khóa cứng cả chỉ số độ chính xác lẫn tài nguyên phần cứng làm vạch xuất phát cố định.
2. **Bác bỏ giả thuyết bằng thực nghiệm (*Hypothesis-Driven & Empirical Falsification*):**
   - Mọi suy luận lý thuyết chỉ được xem là **manh mối**; bắt buộc đi đúng chuỗi:
     `Soi 20–30 ca sai từ Run trước → Viết giả thuyết có ngưỡng Đạt/Bác bỏ định lượng TRƯỚC khi chạy → Kiểm thử độc lập → Kết luận bằng số liệu`.
   - Nếu số liệu thực tế không đạt ngưỡng kỳ vọng hoặc phát sinh hiệu ứng phụ làm tụt nhóm an toàn sinh mạng, **bác bỏ ngay giải pháp (`Loại / Rejected`)** và giữ nguyên mốc `Current Best` cũ.
3. **Cô lập đơn biến (*Controlled Single-Variable Ablation*):** Mỗi Run ID kế thừa từ `Current Best` và chỉ thay đổi **1 yếu tố chính** (`Current Best` vs `Current Best + Module X`) để giải trình chính xác đóng góp của từng kỹ thuật.
4. **Bảo toàn tính toàn vẹn Dữ liệu & Môi trường (*Data Integrity & Reproducibility*):** Khóa cố định `clean Group Split` (`0%` rò rỉ video nguồn) và cố định `seed = 42` trên mọi lượt chạy.
5. **Đánh giá đa chiều & Cổng loại trừ phần cứng (*Slicing Metrics & Hard Edge Gate*):**
   - Bắt buộc đo các **phân khúc hiểm**: `0: Drowning` Recall & `FAR` (Stage 2); `Small-box Recall (<32²)`, `Crowded Recall (≥3 người)`, `Precision (@0.25)` & Recall theo 3 lớp hành vi gốc (Stage 1).
   - Bất kỳ cải tiến nào làm **vượt trần ngân sách cứng của Stage đó** đều bị **loại bỏ**:
     - **Stage 1 (`416×416`):** `Params ≤ 2.20M` | `Size ≤ 9.00 MB` (FP32) | `FLOPs ≤ 4.50 GFLOPs` | `Latency ≤ 18.0 ms`.
     - **Stage 2 (`128×128`/ROI):** `Params ≤ 1.30M` | `Size ≤ 5.00 MB` (FP32) | `FLOPs ≤ 0.18 GFLOPs/ROI` | `Latency ≤ 10.0 ms` (batch).
6. **Nhật ký minh bạch & Tôn trọng kết quả âm tính (*Transparent Logging & Embracing Failures*):** Mọi thử nghiệm bị bác bỏ (`Rejected`) đều giữ nguyên trong `Specs/run_logs/` và bảng tổng hợp kèm giải trình nguyên nhân kỹ thuật.
7. **Lợi suất giảm dần & Điểm dừng kỹ thuật (*Diminishing Returns & Model Freeze*):**
   - **Nhịp chạy mục tiêu:** `30 phút – 2–3 giờ` / thử nghiệm; **Early Stopping:** `patience = 8–12 epochs` (kèm pha `warmup` cho `mAP@50`).
   - **Diminishing Returns:** Tối đa `3–5` giả thuyết trọng tâm sau Baseline; dừng mở thêm nếu `2` vòng liên tiếp tăng `< +0.5%–1.0%` nhưng làm tăng FLOPs/Params.
   - **Model Freeze:** Chậm nhất **cuối Tuần 6** chốt cặp trọng số tốt nhất thỏa mãn ngân sách tổng (`Size < 15 MB`, `Params < 5.0M`, `FLOPs < 9.0 GFLOPs` với $N \le 22$, `≥ 30 FPS`).

---

## 3. Đánh Giá Chuỗi End-to-End (`Stage 1 → NMS → Stage 2` — Chốt tại `WP-4.end`)

*Chỉ mở và đo trên tập `test` của **clean Group Split** một lần khi chốt Model Freeze cuối Tuần 6.*

| Eval ID | Ngày | Stage 1 + Stage 2 | Threshold / NMS | E2E `Drowning` Recall | E2E Macro F1 | FAR | Tổng Params | Tổng FLOPs ($N=1$ / $N=22$) | Tổng Size | FPS (ONNX) | Kết luận |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E2E-01` | — | `WP-4.end` Freeze | — | — | — | — | — | — | — | — | *Chờ chốt Tuần 6* |

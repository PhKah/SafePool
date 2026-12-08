# SafePool — Nhật Ký Thực Nghiệm Stage 2: ROI Behavior Classifier (`128×128`)


> **Ngân sách cứng WP-3.1:** `Params ≤ 1.30M` | `Size ≤ 5.00 MB` (FP32) | `FLOPs ≤ 0.18 GFLOPs/ROI` | `Latency ≤ 10 ms/batch ROI`.
> Metric an toàn ưu tiên: `Drowning Recall`, `FAR`, `Macro F1`. FAR thấp hơn là tốt hơn.

---

## 1. Bảng Tổng Hợp Thực Nghiệm Stage 2 (`valid` — clean Group Split)

*Các run dưới đây dùng cùng support valid `2,987 ROI` (Drowning `1,999`, Person out of water `118`, Swimming `870`), seed 42 và input `128×128`. Chỉ số valid được dùng để chọn checkpoint.

| Run ID | Ngày | Owner | Kế thừa | Thay đổi chính | Drowning Recall | FAR | Macro F1 | Params / FLOPs / Size | Latency GPU / CPU (B=22) | Trạng thái |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `S2-01` | `2026-11-29` | `—` | `—` | CNN baseline + CE | `81.19%` | **`11.64%`** | `79.37%` | `1,178,195 / 0.11679G / 4.520 MiB` | `1.639 ms / 15.429 ms` | Baseline |
| `S2-02` | `2026-12-08` | `—` | `S2-01` | GhostNetSmall chính thức: 5 GhostModule stride-2 + GAP adaptive | **`86.89%`** | `13.46%` | **`82.06%`** | **`47,283 / 0.01083G / 0.202 MiB`** | **`1.190 ms / 11.371 ms`** | Draft / pending review |



### 1.1 Chênh lệch so với baseline S2-01

| Metric | S2-01 | S2-02 GhostNetSmall | Δ (GhostNetSmall − baseline) | Nhận xét |
| :--- | ---: | ---: | ---: | :--- |
| Drowning Recall | 81.19% | 86.89% | **+5.70 điểm %** | Cải thiện; bỏ sót drowning giảm `376 → 262` |
| FAR | **11.64%** | 13.46% | **+1.82 điểm %** | Xấu hơn; báo động giả tăng `115 → 133` |
| Macro F1 | 79.37% | **82.06%** | **+2.69 điểm %** | Cải thiện |
| Params | 1,178,195 | **47,283** | −95.99% | Cải thiện đáng kể |
| FLOPs/ROI | 0.11679 G | **0.01083 G** | −90.72% | Cải thiện đáng kể |
| State dict | 4.520 MiB | **0.202 MiB** | −95.52% | Cải thiện đáng kể |
| GPU latency, B=22 | 1.639 ms | **1.190 ms** | −27.42% | Nhanh hơn trong phép đo hiện tại |
| CPU latency, B=22 | 15.429 ms | **11.371 ms** | −26.30% | Nhanh hơn, nhưng vẫn vượt ngưỡng 10 ms nếu ngân sách áp dụng cho CPU |

### 1.2 Quỹ đạo thử nghiệm và quyết định hiện tại

- GhostNetSmall chính thức tăng `Drowning Recall` và `Macro F1`, đồng thời giảm mạnh chi phí mô hình.
- Trade-off cần theo dõi là `FAR +1.82 điểm %`; đây chưa phải cải thiện đồng thời cả ba metric ưu tiên.
- `Person out of water Recall` giữ nguyên `69.49%`; `Swimming Recall` giảm nhẹ `87.13% → 86.67%` (`−0.46 điểm %`).
- Kết quả hiện có là một run, một seed, chọn checkpoint trên valid. Đề xuất trạng thái **candidate / provisional**, chưa đóng băng Stage 2.
- Quyết định cuối cùng: `[Owner điền: Accepted / Rejected / cần thêm run]`.

---

## 2. Ablation / so sánh có kiểm soát

| Run | Cấu hình thay đổi | Drowning Recall | FAR | Macro F1 | Params / FLOPs | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `S2-01` | Baseline CNN, CE | 81.19% | 11.64% | 79.37% | 1.178M / 0.11679G | Mốc đối chứng |
| `S2-02` | Thay kiến trúc bằng GhostNetSmall; các thiết lập train giữ tương đương | 86.89% | 13.46% | 82.06% | 0.0473M / 0.01083G | Tăng recall/F1, tăng FAR; giảm chi phí |

> Hai run có cùng split, seed, torch version, GPU và hyperparameters theo JSON.

---

## 3. Chốt mốc Stage 2

- **Current Best:** `[Chưa chốt — điền sau khi duyệt]`
- **Checkpoint chính thức:** `[đường dẫn local, không commit file .pt]`
- **Test set:** chưa dùng.
- **Việc còn lại trước khi freeze:** xác nhận run log; kiểm tra lỗi/ROI; chạy thêm seed; xác nhận latency budget áp dụng cho GPU hay CPU; đánh giá cuối theo quy trình nhóm.


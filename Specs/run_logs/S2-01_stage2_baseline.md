# Run <RUN_ID>: <Tên ngắn của thử nghiệm>

> **Quy tắc:** Sao chép mẫu này thành `Specs/run_logs/<RUN_ID>_<ten-tv>_<ten-ngan>.md` (ví dụ: `S2-02_minh_focal-loss.md`).  
> **Tính bất biến:** Không xóa hay sửa đè kết quả cũ; nếu chạy lại với cấu hình mới, tạo Run ID mới (`S2-02b`).

---

## 1. Thông Tin Định Danh & Giả Thuyết
 
- **Run ID:** `S2-01`
- **Ngày chạy:** `2026-11-29`
- **Người thực hiện (Single Owner):** `<Tên thành viên>`
- **Liên kết Work Package:** `WP-3.1`
- **Nhánh Git / Commit Hash:** `feat/wp-3.1-s2-01 @ 2380800` (nhánh con từ `main @ 9c64623`; `git_dirty = false` theo `S2-01.json`)
- **Kế thừa từ Run:** `—` (baseline đầu tiên của Stage 2; `S2-00` chỉ là sanity check overfit 1 batch)
- **1 thay đổi duy nhất so với Run gốc:** `—` (đây là mốc đối chứng: CNN tối giản, `CrossEntropyLoss` không class weight, không augmentation)
- **Giả thuyết kỹ thuật:** Không có giả thuyết cải tiến. Mục đích là tạo mốc `M1` để soi lỗi và chọn hướng cho Giai đoạn 3–4, đồng thời đo chi phí (Params, FLOPs/ROI, Size, tốc độ N=1 và N=22) của kiến trúc nền.
---
 
## 2. Cấu Hình Tái Lập (Reproducibility Config)
 
- **Dữ liệu & Split:** `clean Group Split` (`data/processed`, train → valid). Số ROI: train `8093 / 512 / 7125`, valid `1999 / 118 / 870` (lớp `0 / 1 / 2`).
- **Input / ROI size:** `128×128`
- **Hàm mất mát (Loss):** `nn.CrossEntropyLoss()` chuẩn (không class weight, không label smoothing)
- **Optimizer / LR / Scheduler:** `AdamW, lr=1e-3, weight_decay=1e-4, CosineAnnealingLR (T_max=60)`
- **Epochs / Batch Size / Seed:** `60 epochs tối đa (Early-stop tại epoch 39, patience=12, best epoch=27), bs=64, seed=42`
- **Chọn checkpoint:** `max(drowning_recall + macro_f1)` trên `valid`. Các số báo cáo bên dưới cũng tính trên `valid` (chưa dùng `test`).
- **Augmentation áp dụng:** `none` (không bật `RandomVerticalFlip`)
- **Kiến trúc:** `Stage2Baseline`, widths `(16, 32, 64, 128, 256)`, dropout `0.0`, GAP bằng `mean((2, 3))`, Linear 256 → 3
- **Vị trí lưu trọng số (không commit lên Git):** local `runs/S2-01/best.pt` (4,736,705 byte), SHA256 `a12040a63bba57e9fea4f7240c2595f6f82d6fcd52f85a505b8d0baad926ce60`
- **Môi trường:** Windows, Python 3.13.9, torch `2.15.0+cu132`, `NVIDIA GeForce RTX 3050 Laptop GPU`, CPU `Intel64 Family 6 Model 141` (6 threads)
- **Lệnh tái lập** (chạy một dòng từ thư mục gốc repo, sau khi `git checkout 2380800`):
```
python -m src.train_stage2_baseline --run-id S2-01 --epochs 60 --batch-size 64 --lr 1e-3 --seed 42 --run-log-dir Specs/run_logs
```
- **Tệp số liệu gốc:** `Specs/run_logs/S2-01.json` (ghi tự động), `runs/S2-01/results.json` và `history.csv` (không commit)
- **Ghi chú về lần chạy:** Có một lần chạy trước khi code được commit (`git_dirty = true`, commit `9c64623`). Lần chạy này (sau khi commit `2380800`) dùng cùng cấu hình và được dùng làm bản chính thức. Loss và metric từng epoch in ra màn hình trùng khớp giữa hai lần. Chỉ số tốc độ thì lệch nhẹ (xem mục 3).
---
 

## 3. Kết Quả Đo Đạc (`valid` — `clean Group Split`)
 
### Stage 2 (ROI Behavior Classifier)
| Metric | Giá trị đạt được | So với Run gốc (`+/-`) |
| :--- | :---: | :---: |
| **`0: Drowning` Recall** *(Mục tiêu hệ thống $\ge 90\%$)* | `82.0%` (1639/1999) | `—` (mốc đầu) |
| **`1: Person out of water` Recall** | `73.7%` (87/118) | `—` |
| **`2: Swimming` Recall** | `84.0%` (731/870) | `—` |
| **Macro F1-Score** | `79.4%` | `—` |
| **False Alarm Rate (FAR)** | `15.3%` (151/988) | `—` |
| **Params / FLOPs / Size (MB)** | `1,178,195 / 0.1168 GFLOPs/ROI / 4.52 MiB (4.74 MB)` | `—` |
 
Ghi chú định nghĩa: FAR = số mẫu không phải `Drowning` bị dự đoán `Drowning` / tổng mẫu không phải `Drowning` = (18 + 133) / (118 + 870) = 0.1528. Số này khớp với giá trị `far` do `src/metrics.py` trả về. FLOPs = 2 × MACs, chỉ tính Conv2d và Linear. Kích thước tính theo MiB (1024²), kèm MB thập phân.
 
### Chỉ số bổ sung (tính từ ma trận nhầm lẫn)
| Lớp | Precision | Recall | F1 | Support (valid) |
| :--- | :---: | :---: | :---: | :---: |
| `0: Drowning` | 91.6% | 82.0% | 86.5% | 1999 |
| `1: Person out of water` | 80.6% | 73.7% | 77.0% | 118 |
| `2: Swimming` | 67.1% | 84.0% | 74.6% | 870 |
 
Accuracy tổng 82.3% (2457/2987) chỉ để tham khảo, không dùng để chọn checkpoint.
 
### Ma trận nhầm lẫn (hàng = nhãn thật, cột = dự đoán)
| Thật \ Dự đoán | `0: Drowning` | `1: Person out of water` | `2: Swimming` |
| :--- | :---: | :---: | :---: |
| **`0: Drowning`** | 1639 | 15 | 345 |
| **`1: Person out of water`** | 18 | 87 | 13 |
| **`2: Swimming`** | 133 | 6 | 731 |
 
### Tốc độ suy luận (forward thuần, fp32, eval; `RTX 3050 Laptop GPU` và CPU 6 threads)
| Thiết bị | N=1 median (p95) | N=22 median (p95) | ms/ROI ở N=22 |
| :--- | :---: | :---: | :---: |
| GPU (cuda) | 1.47 ms (1.69) | 1.86 ms (3.04) | 0.085 |
| CPU | 1.88 ms (2.18) | 12.69 ms (14.26) | 0.577 |
 
Số tốc độ dao động giữa các lần đo trên cùng máy (lần chạy trước commit: GPU N=22 median 1.38 ms, p95 7.51; CPU N=22 median 13.31 ms). Đây là số trên laptop, chưa phải thiết bị biên mục tiêu.
 
### Đối chiếu ngân sách Stage 2 (bảng ngân sách WP-3.1, commit `9c64623`)
| Hạng mục | Trần | Đo được | Kết quả |
| :--- | :---: | :---: | :---: |
| Params | ≤ 1.3M | 1,178,195 (90.6% trần) | Đạt |
| FLOPs/ROI | ≤ 0.18 G | 0.1168 G (64.9% trần) | Đạt |
| Model Size (FP32) | ≤ 5.0 MB | 4.52 MiB (4.74 MB) | Đạt |
| Latency batch ROI | ≤ 10 ms | GPU N=22: 1.86 ms; CPU N=22: 12.69 ms | Đạt trên GPU; CPU vượt nếu trần áp dụng cho CPU |
| Mốc M1 (Params) | < 0.5M | 1,178,195 (≈ 2.36×) | **Không đạt** |
 
---

## 4. Phân Tích Lỗi & Kết Luận (Error Analysis & Decision)

## 4. Phân Tích Lỗi & Kết Luận (Error Analysis & Decision)
 
- **Mô hình đang sai ở đâu?** *(chỉ dựa trên ma trận nhầm lẫn và đường cong huấn luyện; chưa xem ảnh ROI bị nhầm)*
  - **Lỗi chính là nhầm giữa `Drowning` và `Swimming`.** Trong 360 ca `Drowning` bị bỏ sót, 345 ca (96%) bị gán `Swimming`. Trong 151 báo động giả, 133 ca (88%) là `Swimming` bị báo `Drowning`. Hai hướng này chiếm 478/530 lỗi (90%). Precision của `Swimming` chỉ 67.1%.
  - **`Person out of water`** có 31 lỗi (18 nhầm `Drowning`, 13 nhầm `Swimming`). Support chỉ 118 nên Recall 73.7% có khoảng tin cậy rộng (ước tính khoảng 65–81%) và các ROI từ cùng video không độc lập, nên chênh lệch vài điểm phần trăm giữa các run sau này chưa đáng tin.
  - **Phân bố lớp giữa train và valid lệch** (do clean Group Split): `Drowning` 51.5% (train) so với 66.9% (valid); `Swimming` 45.3% so với 29.1%. Cần tính đến khi so Precision và FAR.
  - **Nguyên nhân hình ảnh** (chói nắng, bọt nước, gợn sóng, người ở xa) vẫn là giả thuyết theo roadmap; chưa được kiểm chứng bằng cách xem các ROI bị nhầm.
- **Độ ổn định:** Chỉ số trên `valid` dao động mạnh giữa các epoch. Trong epoch 28–39, Drowning Recall từ 69.2% đến 80.7% (trung vị ≈ 77%), `Person out of water` Recall từ 55.9% đến 84.8%. Checkpoint tốt nhất (epoch 27, Drowning Recall 82.0%) nằm ở phía cao của khoảng dao động. Cần xem 82.0% là giá trị lạc quan do chọn checkpoint trên chính `valid`. Chạy 1 seed.
- **Quá khớp:** Train loss giảm đến 0.0079 (epoch 39) trong khi valid loss tăng từ mức thấp nhất 0.4559 (epoch 13) lên 0.75–1.3 ở các epoch sau, dù Macro F1 vẫn tăng. Early stop ở epoch 39 khi lr theo lịch cosine còn ≈ 2.7e-4 (tính theo công thức, `T_max=60`).
- **Kết luận so với mục tiêu:** Mô hình nằm trong trần ngân sách Stage 2 nhưng vượt mốc M1 < 0.5M params. Drowning Recall 82.0% **thấp hơn mục tiêu hệ thống 90%**. Ngưỡng 90% là mục tiêu cấp hệ thống, không phải tiêu chí đạt của WP-3.1, và đây không phải kết quả đạt 90%.
- **Kiểm tra DoD trước khi mở PR:**
  - [x] Đã chạy trên đúng `clean Group Split` và cùng hàm eval chuẩn của nhóm.
  - [x] Người thực hiện hiểu và giải thích được toàn bộ code thay đổi (kể cả phần Coding Agent sinh ra).
  - [x] Không đẩy file trọng số nặng (`.pt`, `.onnx`) lên Git.
- **Đề xuất quyết định:** Giữ làm mốc đối chứng S2-01 (baseline đầu tiên, chưa có Run trước để so sánh). Chưa cập nhật Current Best cho đến khi người có thẩm quyền duyệt.
- **Gợi ý cho vòng tiếp theo** (giả thuyết cần kiểm chứng, mỗi Run chỉ đổi một yếu tố):
  1. Xem các ROI `Swimming` bị báo `Drowning` và `Drowning` bị bỏ sót để xác định nguyên nhân hình ảnh trước khi chọn kiến trúc hoặc augmentation.
  2. Hiệu chỉnh ngưỡng quyết định cho lớp `Drowning` (đúng phương án dự phòng của roadmap). Chọn ngưỡng trên `valid`, báo cáo cuối trên `test`, theo dõi FAR đi kèm.
  3. Augmentation mô phỏng môi trường nước (ColorJitter, chói nắng bán trong suốt, blur nhẹ 3×3) nhắm vào nhầm lẫn `Drowning` ↔ `Swimming`; không bật `RandomVerticalFlip`.
  4. Khối chú ý (CBAM, Coordinate Attention) hoặc Residual: dư địa Params dưới trần chỉ còn ~121,800, trong khi lớp 256 kênh chiếm ~75% Params, nên cần thu hẹp lớp này hoặc dùng Depthwise Separable Conv để giữ ngân sách.
  5. Class-weight làm mịn hoặc Focal Loss nhắm lớp `Person out of water`: ưu tiên thấp vì lớp này không phải nguồn lỗi chính.
  6. Chạy ≥ 3 seed cho các mốc quan trọng để ước lượng nhiễu giữa các lần chạy.

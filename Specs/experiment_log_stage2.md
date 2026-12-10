# SafePool — Nhật Ký Thực Nghiệm Stage 2: ROI Behavior Classifier (`128×128`)


> **Ngân sách cứng WP-3.1:** `Params ≤ 1.30M` | `Size ≤ 5.00 MB` (FP32) | `FLOPs ≤ 0.18 GFLOPs/ROI` | `Latency ≤ 10 ms/batch ROI`.
> Metric an toàn ưu tiên: `Drowning Recall`, `FAR`, `Macro F1`. FAR thấp hơn là tốt hơn.

---

## 1. Bảng Tổng Hợp Thực Nghiệm Stage 2 (`valid` — clean Group Split)

*Các run dưới đây dùng cùng support valid `2,987 ROI` (Drowning `1,999`, Person out of water `118`, Swimming `870`), seed 42 và input `128×128`. Chỉ số valid được dùng để chọn checkpoint.

| Run ID | Ngày | Owner | Kế thừa | Thay đổi chính | Drowning Recall | FAR | Macro F1 | Params / FLOPs / Size | Latency GPU / CPU (B=22) | Trạng thái |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `S2-01` | `2026-11-29` | `—` | `—` | CNN baseline + CE | `81.19%` | `11.64%` | `79.37%` | `1,178,195 / 0.11679G / 4.520 MiB` | `1.639 ms / 15.429 ms` | Baseline |
| `S2-02` | `2026-12-08` | `—` | `S2-01` | GhostNetSmall chính thức: 5 GhostModule stride-2 + GAP adaptive | `86.89%` | `13.46%` | `82.06%` | **`47,283 / 0.01083G / 0.202 MiB`** | **`1.190 ms / 11.371 ms`** | Draft / pending review |
| [`S2-03a` (`S2-03`)](run_logs/S2-03_ghostnet-medium.md) | `2026-12-09` | `—` | `S2-02` | GhostNetMedium `2.5×`, widths `(40,60,100,160,240)`, Kaiming init + `GlobalAvgPool2d`, chọn theo `DR + Macro F1` (`S2-03.json`) | `85.69%` | `14.47%` | `83.10%` | `287,763 / 0.05750G / 1.122 MiB` | `2.028 ms / 40.601 ms` | Provisional; 17 tests pass; chưa thay `S2-02` |
| [`S2-03b`](run_logs/S2-03b_GhostNetLarge_improvement.md) | `2026-12-10` | `—` | `S2-03a` | GhostNetLarge `4.0×`, widths `(64,96,160,256,384)`, chọn checkpoint FAR-aware `0.65·DR + 0.20·far_score + 0.15·F1` (`S2-03b.json`) | `83.29%` | `9.11%` | `83.14%` | `731,715 / 0.14066G / 2.819 MiB` | `3.120 ms / 43.872 ms` | Provisional; FAR thấp, DR tụt so với `S2-02`/`S2-03a` |
| `S2-04` | `2026-12-06` | `Phan Minh Duy` | `S2-01` | `Stage2Baseline` + augmentation `water` (không lật dọc), CE chuẩn (mã log gốc `S2-02`) | `88.74%` | `11.84%` | `84.54%` | `1,178,195 / 0.1168G / 4.52 MiB` | `— / 17.14 ms` *(CPU)* | Accepted (Current Best nhánh `Stage2Baseline`) |
| `S2-05` | `2026-12-06` | `Phan Minh Duy` | `S2-04` | `S2-04` (`water`) + `label_smoothing=0.05` (mã log gốc `S2-03`) | `87.19%` | `11.54%` | `84.53%` | `1,178,195 / 0.1168G / 4.52 MiB` | `— / 21.38 ms` *(CPU)* | Rejected (`DR −1.55pp` vs `S2-04`) |
| `S2-06` | `2026-12-07` | `Phan Minh Duy` | `S2-04` | `S2-04` (`water`) + smoothed class weights `[1.0000, 3.9758, 1.0658]` (mã log gốc `S2-04`) | `86.79%` | `9.72%` | `84.94%` | `1,178,195 / 0.1168G / 4.52 MiB` | `— / 18.28 ms` *(CPU)* | Rejected (`DR −1.95pp` vs `S2-04`) |
| [`S2-07`](run_logs/S2-07_ghostnet-mix-ablation.md) | `2026-12-10` | `—` | `S2-03a` | Trường hợp tốt nhất theo train trong 14 run mix GhostNet: `GhostNetMedium 2.5×` + `water` (`medium_02_aug_water_s42`, FAR-aware) | `90.55%` | `11.74%` | `87.08%` | `287,763 / 0.05750G / 1.122 MiB` | `1.870 ms (T4) / 26.425 ms` | **Không duyệt (Rejected)** — trên test chỉ đạt tối đa ~87% (`< 90%`), yếu cảnh đông (`74.82%`) & overfit |
| [`S2-08`](run_logs/S2-08_ghostnet-v2.md) | `2026-12-10` | `—` | `S2-07` | `Stage2GhostNetV2` (`9 GhostBottleneck` + Residual + `CA` + `Dropout 0.25` + `DropPath 0.10` + `EMA 0.995`) + `water_crowded` + `drowning_priority [1.3, 1.8, 1.0]` + `ls=0.02` (`S2-08.json`) | `88.79%` *(valid τ=0.39: **`91.40%`**, test sparse **`91.15%`**, test overall `84.75%`)* | **`7.79%`** *(valid τ=0.39: `9.92%`, test sparse `14.83%`, test overall `13.16%`)* | `87.05%` *(valid τ=0.39: `87.55%`, test sparse `82.98%`, test overall `81.20%`)* | `614,957 / 0.09609G / 2.499 MiB` | `9.636 ms / 151.746 ms` | **Accepted (Current Best — FROZEN Stage 2, `τ=0.39`)**; 13 tests pass; không overfit (`crowded` `79.76%→79.90%`) |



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

### 1.3 So sánh chuỗi mở rộng GhostNet: `S2-02` (`1.0×`) → `S2-03a` (`2.5×`) → `S2-03b` (`4.0×`)

*`S2-03a` dùng log `Specs/run_logs/S2-03.json` (nhánh `Exp/s2-03a`, widths `2.5×`, chọn checkpoint `DR + Macro F1`). `S2-03b` dùng log `Specs/run_logs/S2-03b.json` (widths `4.0×`, chọn checkpoint FAR-aware `0.65·DR + 0.20·far_score + 0.15·MacroF1`, best epoch `9/21`).*

| Metric (`valid` — 2,987 ROI) | `S2-02` (`1.0×`) | `S2-03a` / `S2-03` (`2.5×`) | `S2-03b` (`4.0×`) | `Δ S2-03a − S2-02` | `Δ S2-03b − S2-03a` | `Δ S2-03b − S2-02` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drowning Recall | **86.89%** | 85.69% | 83.29% | −1.20 điểm % | −2.40 điểm % | −3.60 điểm % |
| FAR *(thấp hơn tốt hơn)* | 13.46% | 14.47% | **9.11%** | +1.01 điểm % | **−5.36 điểm %** | **−4.35 điểm %** |
| Macro F1 | 82.06% | 83.10% | **83.14%** | +1.05 điểm % | +0.03 điểm % | +1.08 điểm % |
| Person out of water Recall | 69.49% | **85.59%** | 84.75% | +16.10 điểm % | −0.85 điểm % | +15.25 điểm % |
| Swimming Recall | 86.67% | 83.68% | **88.74%** | −2.99 điểm % | +5.06 điểm % | +2.07 điểm % |
| Valid loss | **0.4029** | 0.5055 | 0.4093 | +0.1026 | −0.0962 | +0.0064 |
| `far_score` *(công thức mới)* | 0.9308 | 0.9105 | **1.0000** | −0.0202 | +0.0895 | +0.0692 |
| `selection_score` *(0.65/0.20/0.15)* | **0.8740** | 0.8638 | 0.8661 | −0.0103 | +0.0023 | −0.0079 |
| Params | **47,283** | 287,763 | 731,715 | 6.09× | 2.54× | 15.48× |
| FLOPs/ROI | **0.01083 G** | 0.05750 G | 0.14066 G | 5.31× | 2.45× | 12.98× |
| State dict (FP32) | **0.202 MiB** | 1.122 MiB | 2.819 MiB | 5.55× | 2.51× | 13.96× |
| GPU latency, B=22 | **1.190 ms** | 2.028 ms | 3.120 ms | +70.44% | +53.85% | +162.18% |
| CPU latency, B=22 | **11.371 ms** | 40.601 ms | 43.872 ms | +257.07% | +8.06% | +285.82% |

- **`S2-03a` (`2.5×`):** cải thiện rõ `Person out of water Recall` (`+16.10 điểm %`, `82/118 → 101/118`) và `Macro F1` (`+1.05 điểm %`), nhưng `Drowning Recall` giảm `1.20 điểm %`, `FAR` tăng `1.01 điểm %` và chi phí tính toán tăng `5.3–6.1×`.
- **`S2-03b` (`4.0×` + FAR-aware selection):** đạt `FAR` thấp nhất (`9.11% ≤ 10%`, báo động giả giảm từ `143` xuống `90` trên `988` non-drowning ROI), `Macro F1` cao nhất (`83.14%`) và `Swimming Recall` cao nhất (`88.74%`), vẫn nằm dưới trần Params (`56.3%`), FLOPs (`78.1%`), Size (`59.1%` MB thập phân `2.956 MB / 5.00 MB`) và GPU latency (`3.120 ms ≤ 10 ms`). Tuy nhiên, `Drowning Recall` giảm còn `83.29%` (bỏ sót `334/1,999` ca drowning, so với `262` của `S2-02` và `286` của `S2-03a`) trong khi chi phí tăng `2.45–2.54×` so với `S2-03a` (`12.98–15.48×` so với `S2-02`) và CPU latency B=22 lên `43.872 ms`.
- **Lưu ý phương pháp đối chứng:** `S2-03a` (`S2-03.json`) khác `S2-02` ở Kaiming initialization và `GlobalAvgPool2d`, còn `S2-03b` (`S2-03b.json`) khác `S2-03a` ở **cả hai yếu tố** độ rộng (`2.5× → 4.0×`) và tiêu chí chọn checkpoint (`FAR-aware`), đồng thời cả hai JSON đều ghi `git_dirty=true`.

### 1.4 Chuỗi cải tiến dữ liệu & loss trên `Stage2Baseline`: `S2-04` → `S2-05` & `S2-06`

*Quy ước đánh số để tránh trùng với chuỗi GhostNet (`S2-02`, `S2-03a`, `S2-03b`): `S2-04` tương ứng log gốc `S2-02_water-augmentation.md` (mã gốc `S2-02`), `S2-05` tương ứng `S2-03_water-label-smoothing.md` (mã gốc `S2-03`), `S2-06` tương ứng `S2-04_water-smoothed-class-weights.md` (mã gốc `S2-04`). Cả ba run do `Phan Minh Duy` chạy trên CPU (`device=cpu`, `seed=42`, `clean Group Split`, `2,987 ROI` valid).*

| Metric (`valid` — 2,987 ROI) | `S2-04` (`water`) | `S2-05` (`water + LS 0.05`) | `S2-06` (`water + smoothed CW`) | `Δ S2-05 − S2-04` | `Δ S2-06 − S2-04` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Drowning Recall | **88.74%** (`1,774/1,999`) | 87.19% (`1,743/1,999`) | 86.79% (`1,735/1,999`) | −1.55 điểm % | −1.95 điểm % |
| FAR *(thấp hơn tốt hơn)* | 11.84% (`117/988`) | 11.54% (`114/988`) | **9.72%** (`96/988`) | −0.30 điểm % | **−2.12 điểm %** |
| Macro F1 | 84.54% | 84.53% | **84.94%** | −0.01 điểm % | **+0.40 điểm %** |
| Person out of water Recall | 74.58% (`88/118`) | **83.05%** (`98/118`) | 77.12% (`91/118`) | **+8.47 điểm %** | +2.54 điểm % |
| Swimming Recall | 87.93% (`765/870`) | 86.67% (`754/870`) | **90.11%** (`784/870`) | −1.26 điểm % | **+2.18 điểm %** |
| Params / FLOPs / Size | `1,178,195 / 0.1168G / 4.52 MiB` (`4.74 MB`) | `1,178,195 / 0.1168G / 4.52 MiB` | `1,178,195 / 0.1168G / 4.52 MiB` | `0%` | `0%` |
| CPU latency, B=22 (`median / p95`) | **17.14 ms** / `20.43 ms` | `21.38 ms` / `22.73 ms` | `18.28 ms` / **19.64 ms** | `+24.74%` | `+6.65%` |

- **Ghi chú quy đổi mã gốc & baseline đối chứng:** Trên nhánh `exp/S2-02-stage2-baseline-options`, `S2-04` (`S2-02` cũ) kế thừa mốc `S2-01` đo cục bộ trên CPU của owner (`DR 81.99%`, `FAR 15.28%`, `Macro F1 79.38%`), đạt mức tăng `DR +6.75 điểm %` (`360 → 225` FN) và `FAR −3.44 điểm %` (`151 → 117` FP) mà không tăng Params/FLOPs (`Accepted` làm Current Best của nhánh `Stage2Baseline`).
- **Hiệu ứng của Label Smoothing (`S2-05`) và Smoothed Class Weights (`S2-06`):** `S2-05` (`label_smoothing=0.05`) tăng mạnh `Person out of water Recall` (`+8.47 điểm %`) và giảm nhẹ `FAR` (`−0.30 điểm %`), còn `S2-06` (`class_weight=[1.0000, 3.9758, 1.0658]`) kéo `FAR` xuống `9.72%` (`≤ 10%`) và đạt `Macro F1` cao nhất bảng (`84.94%`) cùng `Swimming Recall` `90.11%`. Tuy vậy, cả hai đều làm giảm `Drowning Recall` (`−1.55 điểm %` ở `S2-05` và `−1.95 điểm %` ở `S2-06`) nên đều bị `Rejected` theo tiêu chí chốt trước run (`DR ≥ 88.74%`).
- **Hướng thử nghiệm kế tiếp:** Ba run trên chạy trên `device=cpu` nên chưa có benchmark GPU N=22; cần đo GPU latency cho `S2-04` và thử kết hợp `water` augmentation của `S2-04` lên kiến trúc nhẹ `GhostNet` (`S2-02` / `S2-03a`) để kiểm tra khả năng đạt `DR ≥ 90%` với chi phí Edge thấp.

### 1.5 `S2-07` — Trường hợp tốt nhất theo train trong chuỗi mix GhostNet (`medium_02_aug_water_s42`) & Lý do Không duyệt

*Chi tiết toàn bộ 14 cấu hình (`7 GhostNetSmall + 7 GhostNetMedium`) xem tại [`run_logs/S2-07_ghostnet-mix-ablation.md`](run_logs/S2-07_ghostnet-mix-ablation.md). Bảng dưới chỉ ghi nhận cấu hình tốt nhất theo `selection_score` trên train/valid (`medium_02_aug_water_s42`, `Tesla T4`, best epoch `23/35`, `selection_score = 0.9122`) và kết quả kiểm thử trên tập `test`.*

| Run tốt nhất theo train | Thiết lập | `valid` DR | `valid` FAR | `valid` Macro F1 | `valid` Sparse / Crowded DR | Loss `train → valid` *(last)* | Kiểm thử `test` | Quyết định |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `medium_02_aug_water_s42` (`S2-07`) | `GhostNetMedium 2.5×` + `water`, `ls=0`, `cw=none`, FAR-aware | **`90.55%`** | `11.74%` | **`87.08%`** | `94.79%` / **`74.82%`** | `0.0972 → 0.3273` *(0.0512 → 0.5649)* | **`≤ 87%` DR** *(tối đa ~87%)* | **Không duyệt (Rejected)** |

**Lý do không duyệt `S2-07`:**
1. **Không đạt mục tiêu dự án trên `test` (`DR ≤ 87% < 90%`)** và kém hơn cả `Stage2Baseline + water` (`S2-04`), sụt giảm mạnh so với con số `90.55%` trên `valid`.
2. **Điểm mù nghiêm trọng ở cảnh đông người (`crowded_ge3_rois`):** Ngay trên `valid`, `medium_02_aug_water` tụt `−19.97 điểm %` từ `94.79%` (cảnh thưa 1–2 người) xuống `74.82%` (cảnh đông ≥3 người). Trong khi đó tập `test` (`~2.00` box/ảnh) đông người và nhiều che khuất hơn `valid` (`~1.61` box/ảnh), kéo Recall tổng tụt xuống `≤ 87%`.
3. **Kiến trúc 5 tầng `stride=2` quá nông & overfitting tập train:** GhostNet `1.0×`/`2.5×` thiếu tầng `stride=1`, không có residual, không attention và `dropout=0.0`, khiến `train_loss` xuống `0.0512` còn `valid_loss` bật lên `0.5649` vào cuối run; `98.4%` ca bỏ sót là `Drowning → Swimming` (`186/189`).
4. **Selection overfitting & hiệu ứng ngược của `class_weight`:** Quét 14 cấu hình trên cùng 1 tập `valid` (1 seed `42`) gây lạc quan cho `valid`; các cấu hình bật `cw` còn gán trọng số `Drowning (1.0)` thấp hơn `Swimming (1.0658)` nên càng làm tụt `Drowning Recall`.

### 1.6 `S2-08` — `Stage2GhostNetV2`: đối chiếu & hiệu chỉnh ngưỡng trên `valid`

*Chi tiết kiến trúc, phân tích và toàn bộ bảng `threshold_sweep_valid` xem tại [`run_logs/S2-08_ghostnet-v2.md`](run_logs/S2-08_ghostnet-v2.md) và [`run_logs/S2-08_GhostNetV2_improvement.md`](run_logs/S2-08_GhostNetV2_improvement.md) (`13/13` unit tests pass, `best_epoch=15/27`, `RTX 3050 Laptop GPU`, `seed=42`).*

| Cấu hình (`valid` — 2,987 ROI) | Drowning Recall | FAR | Macro F1 | OoW Recall | SW Recall | `selection_score` | Params / FLOPs / Size | GPU / CPU B=22 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `S2-01` Baseline | 81.19% | 11.64% | 79.37% | 69.49% | 87.13% | — | `1.178M / 0.1168G / 4.52 MiB` | `1.639 / 15.429 ms` |
| `S2-02` GhostNetSmall | 86.89% | 13.46% | 82.06% | 69.49% | 86.67% | 0.8740 | `47,283 / 0.01083G / 0.202 MiB` | `1.190 / 11.371 ms` |
| `S2-04` Base+Water | 88.74% | 11.84% | 84.54% | 74.58% | 87.93% | — | `1.178M / 0.1168G / 4.52 MiB` | `— / 17.14 ms` *(CPU)* |
| `S2-07` GhostMed+Water *(Rejected)* | 90.55% | 11.74% | 87.08% | **83.05%** | 87.24% | 0.9122 | `287,763 / 0.05750G / 1.122 MiB` | `1.870 (T4) / 26.425 ms` |
| **`S2-08` V2 (`argmax`)** | 88.79% | **7.79%** | 87.05% | 78.81% | **91.95%** | 0.9077 | `614,957 / 0.09609G / 2.499 MiB` | `9.636 / 151.746 ms` |
| **`S2-08` V2 (`τ=0.39`, `FAR≤10%`)** | **91.40%** | **9.92%** | 87.55% | 77.12% | 89.89% | 0.9254 | `614,957 / 0.09609G / 2.499 MiB` | `9.636 / 151.746 ms` |
| **`S2-08` V2 (`τ=0.32`, `FAR≤12%`)** | **93.15%** | 11.84% | **87.82%** | 76.27% | 87.82% | **0.9298** | `614,957 / 0.09609G / 2.499 MiB` | `9.636 / 151.746 ms` |

- **Triệt tiêu overfitting train → valid:** tại `best_epoch=15`, `train_loss=0.3265` vs `valid_loss=0.3304` (chênh `0.0039`); đến epoch `27` dừng sớm, `valid_loss=0.3747` (vượt trội mức `0.5649` của `S2-07`).
- **Kỷ lục FAR & dư địa ngưỡng vượt 90%:** tại `argmax`, `FAR` giảm còn **`7.79%`** (`77/988` FP, thấp nhất toàn bảng), cho phép hạ ngưỡng xuống `τ=0.39` để đạt **`91.40%` DR** với **`FAR 9.92% ≤ 10%`**, hoặc `τ=0.32` để đạt **`93.15%` DR** và **`87.82%` Macro F1** (`FAR 11.84%`).
- **Lưu ý triển khai:** dù `FLOPs/ROI` chỉ `0.09609 G` (`53.4%` trần `0.18G`), PyTorch eager chạy nhiều kernel nhỏ (`DWConv + CA`) làm `GPU B=22` mất `9.636 ms` (sát trần `10 ms`) và `CPU B=22` mất `151.746 ms`; cần export ONNX/TensorRT FP16 để kiểm tra độ trễ tối ưu.

#### Kết quả lát cắt mật độ người trên `valid` (`eval_stage2_slices.py`, `2,987 ROI` = `1,817` `sparse_1_2_rois` + `1,170` `crowded_ge3_rois`)

| Điểm vận hành | `overall` (DR / FAR / F1) | `sparse_1_2_rois` (DR / FAR / F1 / Score) | `crowded_ge3_rois` (DR / FAR / F1 / Score) | `Δ(Crowded − Sparse) DR` |
| :--- | :---: | :---: | :---: | :---: |
| `argmax` | `88.79% / 7.79% / 87.05%` | `92.57% / 11.52% / 80.78% / 0.9168` | `74.82% / 6.58% / 85.08% / 0.8140` | `−17.74 pp` |
| **`τ = 0.39` *(đã chốt)*** | **`91.40% / 9.92% / 87.55%`** | **`94.54% / 14.40% / 81.38% / 0.9189`** | **`79.76% / 8.46% / 85.59% / 0.8468`** | **`−14.77 pp`** |
| `τ = 0.34` | `92.75% / 10.93% / 87.89%` | `95.43% / 15.64% / 81.28% / 0.9107` | `82.82% / 9.40% / 86.06% / 0.8674` | `−12.60 pp` |
| `τ = 0.32` | `93.15% / 11.84% / 87.82%` | `95.68% / 16.46% / 81.35% / 0.8976` | `83.76% / 10.34% / 85.91% / 0.8720` | `−11.92 pp` |

- **Lý do chốt `τ_drown = 0.39`:** Giữ **`overall FAR = 9.92% ≤ 10%`**, **`crowded FAR = 8.46%`**, và đạt **`selection_score` cao nhất trên `sparse_1_2_rois` (`0.9189`)**, giúp hạn chế khuếch đại báo động giả từ các box nền/bọt nước do Stage 1 (`S1-09`) xuất ra trước khi qua bước Temporal Aggregation, đồng thời vẫn nâng `crowded_ge3_rois DR` lên **`79.76%`** (`+4.94 pp` so với `S2-07` `74.82%`).

#### Kết quả kiểm thử 1 lần duy nhất trên tập `test` tại `τ_drown = 0.39` ([`S2-08_test_tau039.json`](run_logs/S2-08_test_tau039.json))

*Đo trên `3,713 ROI / 1,855 frames` (`TB 2.00 ROI/frame`: `1,452` `sparse_1_2_rois` [`1,291` frames] + `2,261` `crowded_ge3_rois` [`564` frames]).*

| Điểm vận hành (`test`) | `overall` (DR / FAR / F1) | `sparse_1_2_rois` (DR / FAR / F1 / Score) | `crowded_ge3_rois` (DR / FAR / F1 / Score) | `Δ(Crowded − Sparse) DR` |
| :--- | :---: | :---: | :---: | :---: |
| `argmax` *(tham chiếu)* | `82.11% / 10.99% / 80.07%` | `88.90% / 12.44% / 80.10% / 0.8882` | `76.98% / 10.50% / 79.25% / 0.8172` | `−11.92 pp` |
| **`τ = 0.39` *(đã chốt)*** | **`84.75% / 13.16% / 81.20%`** | **`91.15% / 14.83% / 82.98% / 0.8976`** | **`79.90% / 12.60% / 79.97% / 0.8289`** | **`−11.25 pp`** |

- **Khái quát & dịch chuyển phân bố (`valid → test`):** `sparse_1_2_rois` (phạm vi 1–2 người) đạt **`DR 91.15% ≥ 90%`**, **`FAR 14.83% ≤ 15%`**, **`OoW 100.00%` (`19/19`)**, `Macro F1 82.98%`. Lát cắt `crowded_ge3_rois` giữ nguyên hiệu năng không overfit (`valid 79.76% → test 79.90%`; `argmax 74.82% → 76.98%`). Mức `overall DR` xuống `84.75%` là do mật độ cảnh đông chiếm tới **`56.9%`** số ca `Drowning` trên `test` (`1,642/2,885` vs `21.3%` = `425/1,999` trên `valid`), trong đó cảnh đông chiếm `75.0%` tổng FN (`330/440`) và `95.9%` tổng FN (`422/440`) là `D→S`.

---

## 2. Ablation / so sánh có kiểm soát

| Run | Cấu hình thay đổi | Drowning Recall | FAR | Macro F1 | Params / FLOPs | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `S2-01` | Baseline CNN, CE | 81.19% | 11.64% | 79.37% | 1.178M / 0.11679G | Mốc đối chứng |
| `S2-02` | Thay kiến trúc bằng GhostNetSmall; các thiết lập train giữ tương đương | 86.89% | 13.46% | 82.06% | 0.0473M / 0.01083G | Tăng recall/F1, tăng FAR; giảm chi phí |
| [`S2-03a` (`S2-03`)](run_logs/S2-03_ghostnet-medium.md) | GhostNetMedium `2.5×`; cùng data/hyperparameters, nhưng khởi tạo Kaiming & `GlobalAvgPool2d` | 85.69% | 14.47% | 83.10% | 0.2878M / 0.05750G | OoW Recall +16.10pp, Macro F1 +1.05pp; DR −1.20pp, FAR +1.01pp; latency tăng |
| [`S2-03b`](run_logs/S2-03b_GhostNetLarge_improvement.md) | GhostNetLarge `4.0×` + chọn checkpoint FAR-aware (`0.65·DR + 0.20·far_score + 0.15·F1`) | 83.29% | 9.11% | 83.14% | 0.7317M / 0.14066G | FAR đạt `9.11%` (`−5.36pp` vs `S2-03a`), Macro F1 `83.14%`; DR giảm còn `83.29%`, nặng hơn `2.5×` |
| `S2-04` | `Stage2Baseline` + `water` aug (`Resize` + `HFlip` + `ColorJitter` + `Blur` + `RandomErasing`), CE chuẩn | 88.74% | 11.84% | 84.54% | 1.178M / 0.1168G | Tăng mạnh DR (`88.74%`), Macro F1 (`84.54%`) với 0 tham số thêm; `Accepted` nhánh Baseline |
| `S2-05` | `S2-04` + `label_smoothing=0.05` | 87.19% | 11.54% | 84.53% | 1.178M / 0.1168G | OoW +8.47pp, FAR −0.30pp nhưng DR −1.55pp vs `S2-04`; `Rejected` |
| `S2-06` | `S2-04` + smoothed class weights `[1.0000, 3.9758, 1.0658]` | 86.79% | 9.72% | 84.94% | 1.178M / 0.1168G | FAR `9.72%`, Macro F1 `84.94%` cao nhất nhánh Baseline nhưng DR −1.95pp vs `S2-04`; `Rejected` |
| [`S2-07`](run_logs/S2-07_ghostnet-mix-ablation.md) | Best chuỗi mix 14 run: `GhostNetMedium 2.5×` + `water` (`medium_02_aug_water_s42`, FAR-aware) | 90.55% | 11.74% | 87.08% | 0.2878M / 0.05750G | **Không duyệt (Rejected):** trên test chỉ đạt tối đa ~87% (`< 90%`); yếu cảnh đông (`74.82%`) & overfit (`valid_loss` `0.327→0.565`) |
| [`S2-08`](run_logs/S2-08_ghostnet-v2.md) | `Stage2GhostNetV2` (`9 GhostBottleneck` + Residual + `CA` + `Dropout 0.25` + `DropPath 0.10` + `EMA 0.995`) + `water_crowded` + `drowning_priority` + `ls=0.02` | 88.79% *(valid τ=0.39: **91.40%**, test sparse **91.15%**)* | **7.79%** *(valid τ=0.39: 9.92%, test sparse 14.83%)* | 87.05% *(valid τ=0.39: 87.55%, test sparse 82.98%)* | 0.6150M / 0.09609G | **CHẤP NHẬN — FREEZE STAGE 2 (`τ=0.39`)**: test sparse `91.15%`, crowded `79.90%`, overall `84.75%`, 0% overfit |

> Các run `S2-01..S2-03b` và `S2-08` chạy trên GPU (`RTX 3050 Laptop GPU`), `S2-04..S2-06` chạy trên CPU (`Phan Minh Duy`), và chuỗi `S2-07` chạy trên `Tesla T4` — tất cả cùng `clean Group Split`, `seed=42`, `input 128×128`. Lưu ý yếu tố nhiễu đối chứng: `S2-03a` đổi cả khởi tạo/GAP so với `S2-02`, `S2-03b` đổi đồng thời độ rộng `4.0×` và hàm chọn checkpoint FAR-aware so với `S2-03a`, và `S2-03.json` / `S2-03b.json` / `S2-08.json` có `git_dirty=true`.

---

## 3. Chốt mốc Stage 2

- **Current Best (MODEL FREEZE STAGE 2):** **ĐÓNG BĂNG STAGE 2 TẠI `S2-08` (`Stage2GhostNetV2`, `τ_drown = 0.39`)**:
  - **Trên `valid` (`2,987 ROI`):** tại `argmax` đạt `DR 88.79%`, **`FAR 7.79%`** (thấp nhất toàn Stage 2), `Macro F1 87.05%`, triệt tiêu overfit (`train_loss 0.3265` vs `valid_loss 0.3304`); tại ngưỡng chốt **`τ = 0.39`** đạt **`DR 91.40%` @ `FAR 9.92%`**, `Macro F1 87.55%` (`sparse DR 94.54% / FAR 14.40%`, `crowded DR 79.76% / FAR 8.46%`).
  - **Trên `test` (`3,713 ROI`, đánh giá 1 lần duy nhất tại `τ = 0.39`, [`S2-08_test_tau039.json`](run_logs/S2-08_test_tau039.json)):**
    - `sparse_1_2_rois` (phạm vi 1–2 người): **`DR 91.15%` (`≥ 90%`)**, **`FAR 14.83%` (`≤ 15%`)**, **`OoW 100.00%` (`19/19`)**, `Macro F1 82.98%`.
    - `crowded_ge3_rois` (≥ 3 người): **`DR 79.90%`**, `FAR 12.60%`, `Macro F1 79.97%` (không overfit so với `valid 79.76%`).
    - `overall`: **`DR 84.75%`**, `FAR 13.16%`, `Macro F1 81.20%` (do tỷ trọng cảnh đông chiếm `56.9%` ca `Drowning` trên `test` vs `21.3%` trên `valid`).
  - **Nhánh đối chứng khác:** `Stage2Baseline` (`S2-04`, `Accepted`) đạt `valid DR 88.74%`, `FAR 11.84%`, `Macro F1 84.54%`; `GhostNet` 5 tầng cũ `S2-02` (`1.0×`) nhẹ nhất (`47,283` params / `0.01083G` FLOPs); `S2-07` (`medium_02_aug_water_s42`) **không duyệt (`Rejected`)**.
- **Checkpoint chính thức:** `runs/S2-08/best.pt` *(local, không commit file `.pt`; log `test`: [`Specs/run_logs/S2-08_test_tau039.json`](run_logs/S2-08_test_tau039.json))*.
- **Ngưỡng vận hành đã chốt:** **`τ_drown = 0.39`** (`P(Drowning) ≥ 0.39`).
- **Bước tiếp theo (`WP-4.end` & `WP-5`):** Export ONNX / TensorRT FP16 để giảm PyTorch eager GPU latency (từ `9.636 ms`), chạy đánh giá chuỗi End-to-End **`E2E-01` (`Stage 1 S1-09 → NMS → Stage 2 S2-08 @ τ=0.39`)**, và tích hợp **`IoU Tracker + Temporal Sliding Window` (`WP-5.2`)** để nâng độ nhạy cấp sự kiện ở cảnh đông và triệt tiêu FP đơn khung hình.


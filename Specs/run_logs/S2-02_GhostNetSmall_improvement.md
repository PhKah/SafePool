# Stage 2-02 — GhostNetSmall: mô tả cải tiến


## Vấn đề cần giải quyết

Baseline Stage 2 (`S2-01`) đạt `81.19%` Drowning Recall và `79.37%` Macro F1, với `1.18M` tham số và `0.1168 GFLOPs/ROI`. Mô hình nằm trong ngân sách Stage 2 nhưng còn nhiều chi phí tính toán và chưa đạt mục tiêu hệ thống Drowning Recall `90%`.

## Cải tiến kiến trúc

`S2-02` thay CNN baseline bằng GhostNetSmall chính thức:

```text
ROI 3×128×128
  → GhostModule(16, stride 2)
  → GhostModule(24, stride 2)
  → GhostModule(40, stride 2)
  → GhostModule(64, stride 2)
  → GhostModule(96, stride 2)
  → AdaptiveAvgPool2d(1)
  → Linear(96, 3)
  → logits: Drowning / Person out of water / Swimming
```

Mỗi GhostModule gồm convolution chính 3×3 tạo một phần kênh, theo sau là depthwise 3×3 tạo các kênh còn lại. Thiết kế này giảm số phép tính và trọng số. Model được train from scratch, không dùng pretrained weights. Cấu hình train giữ CE, AdamW, cosine schedule, seed 42, batch 64, input 128×128 và không augmentation như baseline.

## Kết quả chính trên valid

| Metric | Baseline S2-01 | GhostNetSmall S2-02 | Hiệu số |
| :--- | ---: | ---: | ---: |
| Drowning Recall | 81.19% | **86.89%** | **+5.70 điểm %** |
| FAR | **11.64%** | 13.46% | +1.82 điểm % (xấu hơn) |
| Macro F1 | 79.37% | **82.06%** | **+2.69 điểm %** |
| Parameters | 1,178,195 | **47,283** | **−95.99%** |
| FLOPs/ROI | 0.11679 G | **0.01083 G** | **−90.72%** |
| Model size | 4.520 MiB | **0.202 MiB** | **−95.52%** |
| GPU latency median B=22 | 1.639 ms | **1.190 ms** | −27.42% |
| CPU latency median B=22 | 15.429 ms | **11.371 ms** | −26.30% |

Trong valid confusion matrix, drowning false negatives giảm từ `376` xuống `262`, còn false positive drowning tăng từ `115` lên `133`. Person out of water recall giữ nguyên ở `69.49%`; Swimming recall giảm nhẹ `0.46 điểm %`, trong khi Swimming precision tăng `8.05 điểm %`.

## Diễn giải và giới hạn

Kết quả cho thấy GhostNetSmall đạt trade-off thuận lợi về kích thước/chi phí và cải thiện Drowning Recall cùng Macro F1. FAR tăng là điểm cần xử lý trước khi chọn làm Current Best. Log hiện có một seed và dùng valid để chọn checkpoint. 

**Trạng thái đề xuất:** `Candidate / provisional`, chưa freeze Stage 2. FAR tăng so với baseline, và kết quả mới có seed 42 trên valid.

## Kiểm thử và trạng thái xác nhận

- Unit tests trước khi train: `python -m pytest tests/test_stage2_GhostNetSmall.py -q` → **9 passed in 12.63s**.
- Huấn luyện dừng sớm tại epoch `30` theo patience `12`; checkpoint tốt nhất ở epoch `18`.
- Kết quả cuối từ checkpoint: Drowning Recall `86.89%`, OoW Recall `69.49%`, Swimming Recall `86.67%`, Macro F1 `82.06%`, FAR `13.46%`.
- Unit tests xác nhận code chạy đúng theo các kiểm tra hiện có; đây không phải đánh giá trên split test. Test set chưa dùng.
- Ngày ghi nhận phiên train: `2026-12-08`
- Dữ liệu train/eval dùng `data/processed` theo clean Group Split. Chi tiết nguồn bbox/cách tạo Oracle ROI chưa có trong console, cần xác nhận theo dataset pipeline.

## Tài liệu liên quan

- Bảng tổng hợp: [`experiment_log_stage2.md`](experiment_log_stage2.md)
- Run log chi tiết: [`run_logs/S2-02_ghostnet-small.md`](run_logs/S2-02_ghostnet-small.md)
- Số liệu gốc theo console: `Specs/run_logs/S2-02-cell-e.json` (source run ID `S2-02-cell-e`)
- Kiến trúc: [`../src/models/stage2_GhostNetSmall.py`](../src/models/stage2_GhostNetSmall.py)



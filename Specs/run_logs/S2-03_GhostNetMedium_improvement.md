# Stage 2-03 — GhostNetMedium: cải tiến và trade-off so với S2-02

## Mục tiêu

S2-03 khảo sát liệu GhostNetSmall có thể cải thiện Macro F1, đặc biệt ở lớp `Person out of water`, bằng cách tăng width multiplier từ `1.0×` lên `2.5×` mà vẫn ở trong ngân sách Stage 2.

## Thay đổi kiến trúc

GhostNetMedium giữ thiết kế năm GhostModule của GhostNetSmall, nhưng tăng số kênh từ `(16, 24, 40, 64, 96)` lên `(40, 60, 100, 160, 240)`. Mỗi khối dùng convolution chính 3×3 stride 2 và cheap depthwise convolution 3×3; sau năm lần giảm kích thước, GAP và Linear tạo logits cho ba lớp. Model train from scratch, không dùng pretrained, attention hay residual.

```text
GhostNetSmall S2-02                 GhostNetMedium S2-03
(16,24,40,64,96)                    (40,60,100,160,240)
       └── 5 GhostModule × stride 2 ─────┘
                      ↓
             GAP → Linear → 3 classes
```

Huấn luyện giữ seed 42, clean Group Split, input 128×128, batch 64, CE, AdamW (`lr=1e-3`, `weight_decay=1e-4`), cosine schedule và không augmentation. Lưu ý: code Medium dùng Kaiming initialization tùy chỉnh, còn Small dùng initialization mặc định PyTorch; vì vậy thay đổi không chỉ có width.

## Kết quả valid

| Metric | S2-02 GhostNetSmall | S2-03 GhostNetMedium | Hiệu số Medium − Small |
| :--- | ---: | ---: | ---: |
| Drowning Recall | **86.89%** | 85.69% | **−1.20 điểm %** |
| FAR | **13.46%** | 14.47% | **+1.01 điểm % (xấu hơn)** |
| Macro F1 | 82.06% | **83.10%** | **+1.05 điểm %** |
| Person out of water Recall | 69.49% | **85.59%** | **+16.10 điểm %** |
| Swimming Recall | **86.67%** | 83.68% | −2.99 điểm % |

Điểm tăng rõ là Macro F1 và recall lớp Person out of water. Tuy vậy, hai chỉ số ưu tiên khác là Drowning Recall và FAR đều xấu đi so với S2-02.

## Chi phí mô hình và latency

| Metric | S2-02 | S2-03 | Thay đổi |
| :--- | ---: | ---: | ---: |
| Parameters | 47,283 | 287,763 | `6.09×` |
| FLOPs/ROI | 0.01083 G | 0.05750 G | `5.31×` |
| Model size | 0.202 MiB | 1.122 MiB | `5.55×` |
| GPU median latency, B=22 | 1.190 ms | 2.028 ms | `+70.44%` |
| CPU median latency, B=22 | 11.371 ms | 40.601 ms | `+257.07%` |

Params, FLOPs và dung lượng vẫn dưới ngân sách Stage 2. GPU latency dưới 10 ms/batch; CPU latency vượt ngưỡng đáng kể nếu áp dụng ngưỡng cho CPU.

## Kết luận

GhostNetMedium là **trade-off để tăng năng lực phân loại lớp Person out of water**, không phải cải thiện toàn diện so với S2-02. Macro F1 tăng `1.05 điểm %`, nhưng Drowning Recall giảm `1.20 điểm %`, FAR tăng `1.01 điểm %` và chi phí inference tăng. Đề xuất giữ S2-03 làm ablation/provisional, chưa thay S2-02 làm Current Best.


## Tài liệu liên quan

- Bảng thực nghiệm Stage 2: [`experiment_log_stage2.md`](experiment_log_stage2.md)
- Run log: [`run_logs/S2-03_ghostnet-medium.md`](run_logs/S2-03_ghostnet-medium.md)
- Số liệu gốc: [`run_logs/S2-03.json`](run_logs/S2-03.json)
- Model: [`../src/models/stage2_GhostNetMedium.py`](../src/models/stage2_GhostNetMedium.py)


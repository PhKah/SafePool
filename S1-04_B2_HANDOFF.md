# Bàn giao B2 S1-04 trên Mac

B2 huấn luyện D1 với loss `iou_aware` trên Mac MPS, sau đó nạp checkpoint tốt nhất để audit. Mốc đối chứng là **S1-02**, cùng D1 một head 26×26, augmentation `pool`, clean split và seed 42. B3 dùng kết quả audit để quyết định có giữ S1-04 hay không.

## Thay đổi bàn giao từ B1

| File | Nội dung thay đổi |
| --- | --- |
| [stage1_iou_loss.py](src/models/stage1_iou_loss.py) | Loss mới cho D1. Mỗi GT có thể gán vào ô chính và tối đa hai ô lân cận hợp lệ. Ô chính được ưu tiên khi tranh ô. Objectness dùng nhãn mềm `sqrt(IoU.detach()).clamp(0.20, 1.0)` với `pos_weight=6`. Hồi quy box dùng Smooth L1 và `1 − CIoU`. |
| [stage1_baseline.py](src/models/stage1_baseline.py) và [train_stage1.py](src/train_stage1.py) | Thêm `--loss-type iou_aware` cho D1 và dùng `center_scale=2.0` khi train, validate và đo độ trễ. Checkpoint và summary ghi cả hai giá trị. Loss baseline giữ mặc định `center_scale=1.0`. Kiến trúc D1, số tham số và FLOPs của phần forward giữ nguyên. |
| [trainer.py](src/engine/trainer.py) | Cho phép giữ target trên CPU trong lượt dùng loss mới để gán ô trước khi chuyển các tensor cần thiết sang thiết bị train. |
| [audit_stage1_baseline.py](scripts/audit_stage1_baseline.py) và [edge_profiler.py](src/utils/edge_profiler.py) | Audit đọc cấu hình giải mã từ checkpoint, dùng `center_scale=1.0` với checkpoint cũ, tách `poor_loc` khỏi tranh ghép một-một và xuất nhóm lỗi theo nhãn hành vi. Thêm `--roi-target` để so ở số ROI/ảnh gần nhau và `--max-batches` cho smoke test. Đo forward, decode và NMS bằng checkpoint đã train trên ảnh `valid` thật. |
| [test_stage1_iou_loss.py](tests/test_stage1_iou_loss.py), [test_stage1_baseline.py](tests/test_stage1_baseline.py) và [test_stage1_fpn.py](tests/test_stage1_fpn.py) | Thêm test cho CIoU, gán ô, gradient, decode mặc định, audit và cổng latency. Smoke test D1/FPN kiểm tra pipeline đo được latency. Cổng 18 ms vẫn áp dụng khi nghiệm thu trên thiết bị đích. |

**Kết quả kiểm tra B1:** 40 test liên quan pass. Bốn smoke test chạy trực tiếp trên CPU Windows đều pass, gồm S1-04 train → lưu checkpoint → audit. Bộ test toàn repo và MPS chưa được xác nhận. Chạy mục 2 trên Mac trước khi train đầy đủ.

## 1. Chuẩn bị

Từ thư mục gốc SafePool trên Mac, kiểm tra đang dùng nhánh `exp/S1-04-iou-aware-loss` **có thay đổi B1**, với môi trường Python của dự án đã cài phụ thuộc. Dữ liệu cần gồm `data/raw/` và `data/stage1/manifest.json`. Nếu chỉ thiếu manifest Stage 1, chạy `python3 scripts/datasets/stage1/prepare_stage1_dataset.py` để tạo lại từ clean split đã lưu.

```bash
git branch --show-current
python3 -c 'import torch; assert torch.backends.mps.is_available(), "MPS unavailable"; print(torch.__version__, "MPS ready")'
python3 -m src.train_stage1 --help | grep -- '--loss-type'
```

## 2. Chạy thử trên MPS

Chạy một epoch giới hạn một batch để kiểm tra loss, lưu checkpoint và audit. File thử đi vào `checkpoints/s1_04_smoke/`.

```bash
caffeinate -i python3 -m src.train_stage1 \
  --run-id S1-04-smoke --arch d1 --loss-type iou_aware --augment pool \
  --device mps --epochs 1 --batch-size 4 --num-workers 0 --max-batches 1 --seed 42 \
  --checkpoint checkpoints/s1_04_smoke/best.pt \
  --summary checkpoints/s1_04_smoke/summary.json &&
caffeinate -i python3 -m scripts.audit_stage1_baseline \
  --run-id S1-04-smoke --device mps --seed 42 --max-batches 1 --roi-target 5.42 \
  --checkpoint checkpoints/s1_04_smoke/best.pt \
  --out-dir checkpoints/s1_04_smoke/audit
```

Chuyển sang lượt đầy đủ khi hai lệnh kết thúc thành công, train loss và valid loss hữu hạn, và JSON audit ghi `loss_type: iou_aware`, `center_scale: 2.0`. Chỉ số chất lượng từ vài batch dùng để kiểm tra luồng chạy.

## 3. Train đầy đủ và audit

Train từ đầu, tối đa 40 epoch, batch 16, warmup 16, patience 10. Script chọn checkpoint và audit trên clean `valid`. Dành tập `test` cho đánh giá cuối. Nếu đang giữ kết quả S1-04 trước đó, chọn tên đầu ra riêng trước khi chạy.

```bash
caffeinate -i python3 -m src.train_stage1 \
  --run-id S1-04 --arch d1 --loss-type iou_aware --augment pool \
  --device mps --epochs 40 --batch-size 16 --lr 0.001 --weight-decay 0.0001 \
  --grad-clip 5 --warmup-epochs 16 --patience 10 --seed 42 \
  --checkpoint checkpoints/stage1_s1_04_best.pt \
  --summary checkpoints/stage1_s1_04_summary.json &&
caffeinate -i python3 -m scripts.audit_stage1_baseline \
  --run-id S1-04 --device mps --seed 42 --roi-target 5.42 \
  --checkpoint checkpoints/stage1_s1_04_best.pt \
  --out-dir checkpoints/audit_s1_04
```

Audit giữ ngưỡng chính thức `0.25` và báo thêm kết quả ở mức gần **5,42 ROI/ảnh** của S1-02. Dùng kết quả bổ sung để xem Recall thay đổi thế nào khi số ROI chuyển sang Stage 2 tương đương.

## 4. Bàn giao sang B3

- Gửi `checkpoints/stage1_s1_04_summary.json` và `checkpoints/audit_s1_04/s1_04_audit_report.json`.
- Gửi hai ảnh `worst_15_drowning_fn.png` và `worst_15_background_fp.png` nếu audit sinh ra. Giữ checkpoint `checkpoints/stage1_s1_04_best.pt` ngoài Git.
- Ghi lại commit đang chạy và thiết bị. Nếu train hoặc audit lỗi, gửi đoạn log lỗi và các file đã sinh.

B3 đối chiếu **AP50 ≥ 46,89%**, **Precision@0,25 ≥ 24,50%**, **Recall định vị nhóm Drowning ≥ 69,00%**, **Small-box Recall ≥ 64,89%** và **latency ≤ 18 ms/frame**. So latency của checkpoint tốt nhất trên ảnh thật, cùng thiết bị khi đối chiếu S1-02. [Mốc S1-02](Specs/run_logs/S1-02_khanh_pool-augmentation.md)

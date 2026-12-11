# SafePool end-to-end pipeline

Đặt hai checkpoint đã huấn luyện vào các vị trí cố định trong thư mục này.

| Stage | Vị trí | Định dạng |
| --- | --- | --- |
| Stage 1 | `pipeline/checkpoints/stage1.pt` | Checkpoint S1-09 từ `src.train_stage1`, gồm `config` và `model_state_dict` |
| Stage 2 | `pipeline/checkpoints/stage2.pt` | `state_dict` của S2-01, tương thích với `Stage2Baseline` |

Thay file đúng tên để đổi trọng số. Chuẩn bị manifest Stage 1 và giữ ảnh cùng nhãn ba lớp gốc trong `data/raw/`.

Chạy từ thư mục gốc repo bằng môi trường Python có PyTorch và các dependency của dự án.

```powershell
python -m pipeline.evaluate --limit 5
python -m pipeline.evaluate
```

Lượt chạy mặc định đo trên `valid` và ghi `runs/pipeline/valid.json`. Lượt chạy giới hạn ghi `runs/pipeline/valid_smoke.json`. Dùng `--split test` sau khi khóa cấu hình tại WP-4.end.

Mỗi box dự đoán được ghép tối đa một lần với nhãn thật tại IoU 0.50. Báo cáo tách lỗi bỏ sót ở Stage 1, nhầm hành vi ở Stage 2 và báo động trên box không ghép được. Độ trễ tính cả tiền xử lý, Stage 1, NMS, crop ROI và Stage 2. Đọc file và ghép nhãn nằm ngoài thời gian đo.

## Chẩn đoán lỗi box

```powershell
python -m pipeline.evaluate --box-diagnostics
```

Báo cáo `runs/pipeline/valid_box_diagnostics.json` so sánh ghép theo điểm, ghép tối ưu một-một và ghép ở IoU 0.25 trên cùng dự đoán. Mục `box_diagnostics` tách box trùng theo hình học, box gần đúng và box có IoU thấp. Box có IoU thấp cần xem ảnh để phân biệt nền với người thiếu nhãn.

## Gate 5 · Chạy video

```powershell
python -m pip install -r pipeline/requirements-video.txt
python -m pipeline.video "data/video/Wavepool Lifeguard Rescue 9 - Spot the Drowning!.mp4" --sample-fps 4
python -m pipeline.video "rtsp://camera/stream" --live --sample-fps 4 --duration 60
```

Mỗi lượt ghi vào một thư mục riêng dưới `runs/gate5/`. Xem `overlay.mp4`, `timeline.png` ở chế độ MP4, `predictions.jsonl`, `events.csv` và `summary.json`. Dùng `--save-frames` với MP4 để lưu thêm ảnh mẫu trước overlay. Video chưa có nhãn vẫn chạy được và cung cấp thời điểm cảnh báo. TTD cần mốc bắt đầu sự kiện đã xác minh.

[Notebook soi pipeline video](inspect_video_pipeline.ipynb) gọi lại CLI trên cùng checkpoint, phát overlay, đối chiếu box Stage 1 với track và vẽ lịch sử từng ID. Mặc định chạy hết clip đã chọn với `DURATION_SECONDS = None`. Đặt một số giây để thử nhanh hoặc `RUN_PIPELINE = False` để đọc một phiên đã có.

Notebook mặc định dựng `overlay_smooth.mp4` ở FPS nguồn từ nhật ký của phiên MP4. Dấu `~` đánh dấu tọa độ box nội suy để phát lại. Ngưỡng, phiếu, trạng thái cảnh báo và tốc độ suy luận không bị thay đổi bởi bước dựng video. Đặt `SMOOTH_PREVIEW = False` để phát overlay chỉ gồm các frame đã suy luận. Có thể dựng lại trực tiếp với `python -m pipeline.render_replay <thu_muc_phien>`.

```powershell
python -m pipeline.export_onnx --out-dir runs/gate5/onnx-fp32
python -m pipeline.video "data/video/Wavepool Lifeguard Rescue 9 - Spot the Drowning!.mp4" --onnx-dir runs/gate5/onnx-fp32
```

ONNX chạy hai CNN trên CPU. Cách ghép ID, ngưỡng bỏ phiếu, kết quả kiểm tra và những hạng mục chưa được xác minh nằm trong [báo cáo triển khai](../.hoa/bao-cao-gate-5-video.md) của workspace.

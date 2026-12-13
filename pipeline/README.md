# SafePool end-to-end pipeline

Đặt hai checkpoint đã huấn luyện vào các vị trí cố định trong thư mục này.

| Stage | Vị trí | Định dạng |
| --- | --- | --- |
| Stage 1 | `pipeline/checkpoints/stage1.pt` | Checkpoint S1-09 từ `src.train_stage1`, gồm `config` và `model_state_dict` |
| Stage 2 | `pipeline/checkpoints/stage2.pt` | `state_dict` của `Stage2Baseline` hoặc `Stage2GhostNetV2` |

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

## Thử nghiệm cảnh báo

Thử nhiều chính sách trên cùng tập xác suất Stage 2 đã ghi. Lệnh chỉ cần Python và xuất `results.csv` để so sánh, `results.json` để đọc các khoảng cảnh báo và từng sự kiện có nhãn.

```powershell
python -m pipeline.alert_lab.evaluate runs/gate5/review-all-clips --out-dir runs/gate5/alert-lab-replay
python -m pipeline.alert_lab.evaluate runs/gate5/review-all-clips --profile votes60 --profile hysteresis80 --out-dir runs/gate5/alert-lab-compare
```

| Phương pháp | Cách bật và tắt |
| --- | --- |
| `votes` (mặc định) | Bật khi đủ K/N phiếu dương, tắt khi số phiếu giảm dưới K. |
| `hysteresis` | Bật theo K/N, tắt khi đủ số quan sát âm liên tiếp dưới ngưỡng tắt hoặc bằng chứng hết hạn. |
| `ema` | Làm mượt xác suất theo chênh lệch timestamp, dùng ngưỡng bật/tắt riêng và yêu cầu ít nhất K quan sát để bật. |

Chỉ các ROI đã phân loại và vượt kiểm tra hình học mới cung cấp bằng chứng. Quá hạn hoặc mất track làm tắt cảnh báo. Overlay đánh dấu `ALERT (LOST)` khi track còn cảnh báo nhưng frame hiện tại chỉ có box Kalman dự đoán.

Dùng `--profiles-json` để thêm cấu hình riêng, ví dụ `{"my-ema":{"method":"ema","probability":0.75,"release_threshold":0.5,"ema_tau":0.4}}`. Các khóa còn lại gồm `positives`, `window`, `max_age`, `release_votes` và `max_area`. Chế độ phát lại giữ nguyên ROI đã chọn, ID và xác suất nên đo riêng tác động của quy tắc cảnh báo. Chạy lại video khi thay tracker, ngưỡng detection, mô hình hoặc cách cấp lượt ROI. Quy tắc cảnh báo cũng có thể thay đổi việc chọn ROI do pipeline ưu tiên track đang cảnh báo.

```powershell
python -m pipeline.video "data/video/Wavepool Lifeguard Rescue 9 - Spot the Drowning!.mp4" --no-overlay --no-timeline --alert-method hysteresis --drowning-threshold 0.80 --release-threshold 0.55 --reserve-rois 4 --out-dir runs/gate5/my-alert-run
python -m pipeline.alert_lab.evaluate runs/gate5/my-alert-run --recorded --out-dir runs/gate5/my-alert-eval
```

`--reserve-rois` dành lượt Stage 2 cho track đã xác nhận, chưa cảnh báo và chờ lâu nhất trong số track có box thật. `--focus-rois` dành lượt để kiểm tra lại track chưa cảnh báo nhưng đã có ít nhất một phiếu dương còn hạn. Tổng hai phần dành riêng phải nằm trong `--max-rois`, mặc định mỗi phần là 0. `--focus-revisit-s` giãn khoảng cách giữa lần phân loại gần nhất với lần đủ điều kiện nhận lượt ưu tiên. Track vẫn có thể nhận lượt thường.

`--support-age` dùng với hysteresis để tắt khi quan sát dương gần nhất quá cũ. Cảnh báo bật lại khi có quan sát dương mới và đủ phiếu. Log ghi lý do `positive_support_expired`. Có thể thử trực tiếp với `--support-age 0.85` hoặc phát lại bằng `--profile hysteresis60_support85`. Profile JSON tùy chỉnh dùng khóa `support_age`.

`--strong-threshold` bổ sung đường bật nhanh cho hysteresis khi hai quan sát liên tiếp đã phân loại cùng vượt ngưỡng cao. `--strong-age` giới hạn khoảng cách giữa hai quan sát, mặc định 0,75 giây. Lý do bật trong log là `strong_evidence`. Ví dụ dùng `--strong-threshold 0.95` hoặc phát lại với `--profile hysteresis60_strong95`. Hai ngưỡng này có thể chạy cùng `--support-age`.

`--max-alert-box-area` loại bằng chứng của box phủ quá tỷ lệ cho phép trên khung hình. `source_run_p95_ms` trong bảng là độ trễ của lượt suy luận gốc. `source_frames_over_budget` đếm frame có thời gian xử lý lớn hơn chu kỳ lấy mẫu, với 4 FPS thì ngân sách là 250 ms. Chỉ số này đo vượt ngân sách trên log, sự cố bỏ frame live có thống kê riêng. Các bản ONNX xuất từ trước dùng trọng số tại thời điểm xuất. Đối chiếu `checkpoint_sha256` khi đọc kết quả.

### Chấm theo người gặp nạn

Truyền `--labels path/to/labels.json` để chấm recall sự kiện, TTD và cảnh báo lặp qua đổi ID. Khóa ngoài cùng là tên thư mục phiên. Lấy SHA-256 bằng `Get-FileHash <thu_muc_phien>/predictions.jsonl`. Mỗi lần chạy có thể sinh ID khác nên tệp nhãn phải gắn đúng log.

```json
{
  "clip-9": {
    "predictions_sha256": "<sha256 của predictions.jsonl>",
    "events": [
      {
        "id": "wavepool9",
        "start_s": 18,
        "end_s": 22,
        "tracks": [
          {"id": 505, "start_s": 18, "end_s": 20},
          {"id": null, "start_s": 20, "end_s": 22}
        ]
      }
    ],
    "reviewed_ranges": []
  }
}
```

Các khoảng dùng timestamp của log và lấy đến trước mốc kết thúc. Bổ sung đoạn ID mới vào cùng sự kiện nếu đã đối chiếu đúng người. `null` đánh dấu đoạn không có ID mục tiêu đã xác minh. TTD tính từ lúc sự kiện bắt đầu đến lúc cảnh báo đầu tiên khớp ID trong đoạn đã xác minh, bằng 0 nếu cảnh báo đã hoạt động khi sự kiện bắt đầu và đã khớp ID tại thời điểm đó. Kết quả JSON còn đếm frame mục tiêu có box, được phân loại và có tín hiệu dương. `reviewed_ranges` chỉ chứa các đoạn đã kiểm hết người và sự kiện. Khi bỏ trống, chỉ số báo giả trả về `null`. Số lần bật cảnh báo vẫn được báo cáo.

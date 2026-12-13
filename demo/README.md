# Chạy demo SafePool

Trên Windows, bấm đúp [`start-demo.cmd`](start-demo.cmd) để khởi động. Tệp này tự chuyển về thư mục gốc của dự án, dùng môi trường `course` nếu có và gọi `python -m demo` qua [`__main__.py`](__main__.py). Giao diện mở bằng trình duyệt.

## Khởi động trên máy Windows hiện tại

**1.** Bấm đúp `demo\start-demo.cmd` trong File Explorer. Nếu đang dùng PowerShell, chạy:

```powershell
Set-Location 'D:\BTL_DL\SafePool'
.\demo\start-demo.cmd
```

**2.** Chờ terminal in dòng `Mở http://127.0.0.1:8765`, rồi mở [giao diện demo](http://127.0.0.1:8765) trong Edge hoặc Chrome. Giữ terminal mở trong lúc dùng. Nhấn `Ctrl+C` để tắt máy chủ.

## Chọn nguồn video

- **Tệp có sẵn.** Nhấn **Chọn video**, duyệt đến thư mục bất kỳ hoặc dán đường dẫn đầy đủ vào ô **Tên tệp** của Windows. Có thể thử `data/video/Wavepool Lifeguard Rescue 9 - Spot the Drowning!.mp4`. Tệp gốc được phát ngay trong trình duyệt. Máy chủ cục bộ nhận từng khung lấy mẫu để suy luận.
- **Camera.** Nhấn **Bật camera** và chọn **Cho phép** khi trình duyệt hỏi. Nhấn **Dừng** để giải phóng camera và đóng phiên.
- **Trình chiếu.** Nhấn **Phóng video** để mở rộng cả video và lớp hộp dự đoán. Nhấn `Esc` hoặc **Thu nhỏ** để trở lại. Khi tua video hoặc đổi cấu hình, tracker bắt đầu phiên mới và có thể cấp ID khác.

Hộp đỏ biểu thị ID đang cảnh báo. Hộp nét đứt biểu thị track tạm mất hộp quan sát. Bảng bên phải hiển thị số track, số ROI đã phân loại, độ trễ xử lý và sự kiện bật/tắt cảnh báo.

| Cấu hình | Quy tắc trên video |
| --- | --- |
| **8 ROI · Bật nhanh** | Cấu hình mặc định. Dành lượt cho track chờ lâu và track nghi ngờ. Hai quan sát liên tiếp đạt xác suất từ 0,95 và cách nhau tối đa 0,75 giây có thể bật cảnh báo sớm. Cảnh báo có thể tắt khi bằng chứng dương đã quá 0,85 giây. |
| **22 ROI · Bỏ phiếu 3/5** | Luồng gốc. Bật khi có ít nhất 3 phiếu dương trong tối đa 5 quan sát còn hiệu lực. |

Video hiển thị theo tốc độ phát của trình duyệt. Demo nhắm lấy mẫu **4 Hz** và bỏ qua các khung trung gian khi máy chủ bận. Để chạy đánh giá tuần tự theo timestamp của video, dùng [`pipeline.video`](../pipeline/README.md).

## Chạy trên máy khác

Đặt checkpoint tại `pipeline/checkpoints/stage1.pt` và `pipeline/checkpoints/stage2.pt`. Stage 2 chấp nhận trọng số `Stage2Baseline` hoặc `Stage2GhostNetV2`. Trong môi trường Python đã có thư viện dự án, chạy `python -m demo` từ gốc repo.

Nếu đang dùng môi trường mới, cài thư viện trước:

```powershell
python -m pip install -r requirements.txt -r pipeline/requirements-video.txt
python -m demo
```

| Khi gặp lỗi | Cách xử lý |
| --- | --- |
| `attempted relative import with no known parent package` | Mở `demo\start-demo.cmd` hoặc chạy `python -m demo` từ gốc repo. |
| `No module named demo` | Mở terminal tại thư mục gốc `SafePool`, nơi có thư mục `demo`. |
| Thiếu `torch`, `av` hoặc `scipy` | Kiểm tra Python đang dùng. Trên máy hiện tại, dùng lệnh PowerShell ở đầu tài liệu, gồm cả `--deps-dir`. |
| Báo thiếu checkpoint | Kiểm tra hai file `stage1.pt` và `stage2.pt` trong `pipeline/checkpoints`. |
| Cổng 8765 đã được dùng | Thêm `--port 8766` vào lệnh khởi động và mở `http://127.0.0.1:8766`. |
| Camera bị chặn | Mở đúng địa chỉ `127.0.0.1` được in trong terminal, kiểm tra quyền camera của trang và đóng ứng dụng khác đang giữ camera. |
| Video không phát được | Thử MP4 dùng H.264 hoặc WebM mà trình duyệt đọc được. |

Xem tham số bằng `python -m demo --help`. Dùng `--device cpu` để chọn CPU hoặc `--onnx-dir <thư_mục_export>` để mở bản ONNX đã xuất từ pipeline.

"""Máy chủ demo SafePool chạy cục bộ và xử lý từng khung hình từ trình duyệt."""

import argparse
import io
import json
import logging
import math
import secrets
import sys
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter


STATIC_DIR = Path(__file__).resolve().parent
MAX_JPEG_BYTES = 2_000_000
SAMPLE_FPS = 4
PROFILES = {
    "edge": (8, dict(reserve_rois=3, focus_rois=4, focus_revisit_s=0.4),
             dict(method="hysteresis", strong_threshold=0.95, strong_age=0.75, support_age=0.85)),
    "baseline": (22, {}, {}),
}
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}


class RequestError(Exception):
    """Phản hồi lỗi có trạng thái HTTP và nội dung hiển thị trên giao diện."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass
class Session:
    token: str
    tracker: object
    votes: object
    max_rois: int
    scheduler: dict
    last_classified: dict
    timestamp: float = -1.0
    index: int = 0


class DemoEngine:
    def __init__(self, device, cpu_threads, onnx_dir):
        """Nạp một cặp mô hình dùng chung và chuẩn bị trạng thái độc lập cho mỗi phiên."""
        import av
        import torch
        from PIL import Image
        from pipeline.export_onnx import OnnxPipeline
        from pipeline.inference import TwoStagePipeline
        from pipeline.media import Frame
        from pipeline.temporal import TemporalVotes
        from pipeline.tracking import ByteTracker
        from pipeline.video import process_frame

        torch.set_num_threads(cpu_threads)
        self.model = (OnnxPipeline(onnx_dir, cpu_threads) if onnx_dir is not None
                      else TwoStagePipeline(device=device))
        self.backend = "ONNX Runtime" if onnx_dir is not None else "PyTorch"
        self.image = Image
        self.video_frame = av.VideoFrame
        self.frame = Frame
        self.tracker = ByteTracker
        self.votes = TemporalVotes
        self.process_frame = process_frame
        self.lock = Lock()
        self.session = None

    def start(self, profile):
        """Tạo tracker và bộ bỏ phiếu mới khi đổi nguồn, đổi cấu hình hoặc tua video."""
        if profile not in PROFILES:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Cấu hình cảnh báo không hợp lệ.")
        max_rois, scheduler, policy = PROFILES[profile]
        token = secrets.token_urlsafe(24)
        with self.lock:
            self.session = Session(token, self.tracker(.25, .10, .25, .30, .40, 1.0),
                                   self.votes(3, 5, 1.5, .60, **policy), max_rois, scheduler, {})
        return {"session": token, "sample_fps": SAMPLE_FPS, "max_rois": max_rois,
                "backend": self.backend, "device": str(self.model.device)}

    def stop(self, token):
        """Đóng đúng phiên đã gửi yêu cầu dừng, kể cả khi trình duyệt đổi nguồn liên tục."""
        with self.lock:
            if self.session is not None and token == self.session.token:
                self.session = None

    def infer(self, token, timestamp, body, received):
        """Chạy pipeline thật trên JPEG và trả lại hộp chuẩn hóa cùng sự kiện cảnh báo."""
        with self.lock:
            session = self.session
            if session is None or token != session.token:
                raise RequestError(HTTPStatus.CONFLICT, "Phiên đã đổi. Hãy chọn lại nguồn video hoặc camera.")
            if timestamp <= session.timestamp:
                raise RequestError(HTTPStatus.CONFLICT, "Timestamp phải tăng trong cùng phiên.")
            try:
                with self.image.open(io.BytesIO(body)) as source:
                    if source.format != "JPEG" or not all(1 <= side <= 1280 for side in source.size):
                        raise ValueError("invalid image")
                    frame = self.frame(session.index, timestamp, received,
                                       self.video_frame.from_image(source.convert("RGB")))
            except (OSError, ValueError, self.image.DecompressionBombError) as error:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Khung hình JPEG không hợp lệ.") from error

            _, record, changes = self.process_frame(
                self.model, session.tracker, session.votes, frame, session.max_rois,
                session.last_classified, **session.scheduler,
            )
            session.timestamp = timestamp
            session.index += 1
        return {
            "timestamp_s": timestamp, "tracks": record["tracks"], "roi_count": record["roi_count"],
            "roi_skipped": record["roi_skipped"], "latency_ms": record["latency_ms"]["total"],
            "events": [{"id": track, "event": event, "reason": reason} for track, event, reason in changes],
        }


class DemoHandler(BaseHTTPRequestHandler):
    timeout = 15

    def reply(self, status, body, content_type):
        """Trả nội dung cục bộ với loại dữ liệu rõ ràng và tránh dùng lại trạng thái cũ."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status, data):
        """Mã hóa phản hồi của API bằng UTF-8."""
        self.reply(status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                   "application/json; charset=utf-8")

    def local_request(self):
        """Giới hạn truy cập ở host chính xác của máy chủ demo."""
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin") in (None, f"http://{host}")

    def body(self, expected_type, limit):
        """Đọc yêu cầu có định dạng và kích thước phù hợp với endpoint."""
        if self.headers.get_content_type() != expected_type:
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Định dạng yêu cầu không hợp lệ.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= limit:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Kích thước yêu cầu không hợp lệ.")
        body = self.rfile.read(size)
        if len(body) != size:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Yêu cầu chưa gửi đủ dữ liệu.")
        return body

    def do_GET(self):
        """Chỉ phục vụ các tệp tĩnh của giao diện demo."""
        if not self.local_request():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        asset = STATIC_FILES.get(self.path)
        if asset is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        filename, content_type = asset
        self.reply(HTTPStatus.OK, (STATIC_DIR / filename).read_bytes(), content_type)

    def call_engine(self):
        """Đọc dữ liệu đầu vào và chuyển yêu cầu tới phiên đang hoạt động."""
        engine = self.server.engine
        token = self.headers.get("X-SafePool-Session", "")
        if self.path == "/api/session":
            try:
                request = json.loads(self.body("application/json", 1024))
            except (ValueError, UnicodeError) as error:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Cấu hình phiên không hợp lệ.") from error
            if not isinstance(request, dict) or not isinstance(request.get("profile"), str):
                raise RequestError(HTTPStatus.BAD_REQUEST, "Thiếu cấu hình cảnh báo.")
            return engine.start(request["profile"])
        if self.path == "/api/stop":
            engine.stop(token)
            return {}
        if self.path == "/api/frame":
            received = perf_counter()
            try:
                timestamp = float(self.headers.get("X-SafePool-Timestamp", "nan"))
            except ValueError:
                timestamp = math.nan
            if not math.isfinite(timestamp) or timestamp < 0:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Timestamp không hợp lệ.")
            return engine.infer(token, timestamp, self.body("image/jpeg", MAX_JPEG_BYTES), received)
        raise RequestError(HTTPStatus.NOT_FOUND, "Không tìm thấy endpoint.")

    def do_POST(self):
        """Xử lý phiên và khung hình, kể cả khi trình duyệt đã hủy yêu cầu cũ."""
        if not self.local_request():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        status = HTTPStatus.OK
        try:
            data = self.call_engine()
        except RequestError as error:
            status, data = error.status, {"error": str(error)}
        except TimeoutError:
            status, data = HTTPStatus.REQUEST_TIMEOUT, {"error": "Hết thời gian nhận khung hình."}
        except Exception:
            logging.exception("Lỗi xử lý demo")
            status, data = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Suy luận gặp lỗi. Xem terminal của demo."}
        try:
            self.reply_json(status, data)
        except (ConnectionAbortedError, BrokenPipeError, ConnectionResetError):
            pass

    def log_request(self, code="-", size="-"):
        """Giữ terminal gọn khi trình duyệt gửi nhiều khung trong một phiên."""
        if code == "-" or int(code) >= 400:
            super().log_request(code, size)


def main():
    """Khởi động demo cục bộ bằng checkpoint PyTorch hoặc bản xuất ONNX đã có."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--onnx-dir", type=Path)
    parser.add_argument("--deps-dir", type=Path, help="Thư mục phụ thuộc video đã cài cục bộ")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.cpu_threads < 1:
        parser.error("Cổng phải trong khoảng 1–65535 và số luồng CPU phải dương.")
    if args.deps_dir is not None:
        if not args.deps_dir.is_dir():
            parser.error(f"Thư mục phụ thuộc không tồn tại: {args.deps_dir}")
        sys.path.append(str(args.deps_dir.resolve()))
    print("Đang nạp hai mô hình SafePool…", flush=True)
    try:
        engine = DemoEngine(args.device, args.cpu_threads, args.onnx_dir)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Không khởi động được demo: {error}\n")
    with server:
        server.engine = engine
        print(f"Mở http://127.0.0.1:{server.server_port} · {engine.backend} · {engine.model.device}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

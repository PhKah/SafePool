"""Đọc video có timestamp, giữ frame mới nhất và ghi MP4 có overlay."""

from dataclasses import dataclass
from fractions import Fraction
from threading import Condition, Event, Thread
from time import perf_counter

import av
from PIL import ImageDraw


def render(image, record):
    """Vẽ ID, loại box, xác suất và phiếu đang có lên ảnh RGB."""
    draw = ImageDraw.Draw(image)
    width, height = image.size
    mode = record.get("preview_mode")
    header = f"{record['timestamp_s']:.2f}s  frame {record['frame_index']}"
    if mode:
        header += f"  |  replay: {mode}"
    draw.text((8, 8), header,
              fill="white", stroke_width=2, stroke_fill="black")
    for track in record["tracks"]:
        x1, y1, x2, y2 = track["box_xyxy"]
        coords = (x1 * width, y1 * height, x2 * width, y2 * height)
        probability = track["p_drowning"]
        color = "#ff574d" if track["alert"] else "#46efa1" if probability is not None else "#ffcc57"
        if track["observed"]:
            draw.rectangle(coords, outline=color, width=3)
        else:
            left, top, right, bottom = map(int, coords)
            for x in range(left, right, 12):
                draw.line((x, top, min(x + 7, right), top), fill=color, width=2)
                draw.line((x, bottom, min(x + 7, right), bottom), fill=color, width=2)
            for y in range(top, bottom, 12):
                draw.line((left, y, left, min(y + 7, bottom)), fill=color, width=2)
                draw.line((right, y, right, min(y + 7, bottom)), fill=color, width=2)
        label = f"#{track['id']} {track['association']}"
        if probability is not None:
            label += f" {track['label']} D={probability:.2f}"
        label += f" {track['positive_votes']}/{track['observations']}"
        if track["alert"]:
            label += " ALERT" if track["observed"] else " ALERT (LOST)"
        draw.text((coords[0], max(0, coords[1] - 14)), label,
                  fill=color, stroke_width=2, stroke_fill="black")


@dataclass
class Frame:
    index: int
    timestamp: float
    received: float
    video_frame: av.VideoFrame


def read_frames(source, live=False, input_format=None, stop=None, stats=None):
    """Đọc tuần tự video. File dùng PTS, luồng live dùng mốc monotonic khi decoder giao frame."""
    options = {"rtsp_transport": "tcp"} if source.lower().startswith("rtsp://") else {}
    kwargs = {"options": options, "format": input_format}
    if live:
        kwargs["timeout"] = (5, 3)
    with av.open(source, **kwargs) as container:
        stream = container.streams.video[0]
        nominal_fps = float(stream.average_rate) if stream.average_rate else None
        if stats is not None:
            stats.update(source_fps=nominal_fps, source_width=stream.width, source_height=stream.height)
        origin = None
        previous = -1
        for index, video_frame in enumerate(container.decode(stream)):
            received = perf_counter()
            if stop is not None and stop.is_set():
                break
            if live:
                raw_time = received
            elif video_frame.pts is not None and video_frame.time_base is not None:
                raw_time = float(video_frame.pts * video_frame.time_base)
            else:
                raise ValueError("MP4 frame has no presentation timestamp")
            if origin is None:
                origin = raw_time
            timestamp = raw_time - origin
            if timestamp <= previous:
                raise ValueError(f"Non-increasing frame timestamp at frame {index}")
            previous = timestamp
            if stats is not None:
                stats["decoded_frames"] += 1
                stats["last_decoded_seconds"] = timestamp
            yield Frame(index, timestamp, received, video_frame)


class LatestFrame:
    """Slot giữ frame mới nhất trong lúc worker suy luận đang bận."""

    def __init__(self, source, input_format, stats):
        """Chuẩn bị producer, tín hiệu dừng và bộ đệm chỉ giữ một frame mới nhất."""
        self.source = source
        self.input_format = input_format
        self.stats = stats
        self.condition = Condition()
        self.stop = Event()
        self.frame = None
        self.done = False
        self.error = None
        self.thread = Thread(target=self.read, name="video-reader", daemon=True)

    def read(self):
        """Giải mã ở luồng riêng, ghi đè frame chờ và thông báo lỗi hoặc lúc hết nguồn."""
        try:
            for frame in read_frames(self.source, True, self.input_format, self.stop, self.stats):
                with self.condition:
                    if self.frame is not None:
                        self.stats["overwritten_frames"] += 1
                    self.frame = frame
                    self.condition.notify()
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def __enter__(self):
        """Khởi động decoder nền và trả bộ đệm để caller lấy frame."""
        self.thread.start()
        return self

    def __exit__(self, *_):
        """Yêu cầu decoder dừng và chờ nó thoát trong khoảng hữu hạn."""
        self.stop.set()
        self.thread.join(timeout=6)

    def frames(self, rate):
        """Giao frame mới nhất theo giới hạn tần số và chuyển lỗi decoder lên caller."""
        next_start = 0
        while True:
            with self.condition:
                while True:
                    if self.error is not None:
                        raise self.error
                    delay = next_start - perf_counter()
                    if self.frame is not None and (delay <= 0 or self.done):
                        frame, self.frame = self.frame, None
                        break
                    if self.done:
                        return
                    self.condition.wait(timeout=max(0.001, delay) if self.frame is not None else None)
            next_start = perf_counter() + 1 / rate
            yield frame


def sample_file(frames, rate):
    """Chọn frame theo lịch giây của PTS và giữ nguyên timestamp ảnh đã chọn."""
    period = 1 / rate
    next_sample = 0
    for frame in frames:
        if frame.timestamp + 1e-8 >= next_sample:
            yield frame
            next_sample = (int((frame.timestamp + 1e-8) / period) + 1) * period


class OverlayWriter:
    def __init__(self, path, rate):
        """Mở MP4 và cấu hình encoder H.264 để ghi overlay có timestamp."""
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=Fraction(str(rate)).limit_denominator(1001))
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset": "ultrafast", "tune": "zerolatency", "crf": "23"}
        self.time_base = Fraction(1, 90000)
        self.started = False
        self.count = 0

    def write(self, image, timestamp):
        """Đổi ảnh overlay sang YUV420P rồi ghi H.264 với PTS suy từ timestamp."""
        if not self.started:
            self.stream.width = image.width + image.width % 2
            self.stream.height = image.height + image.height % 2
            self.stream.codec_context.time_base = self.time_base
            self.started = True
        frame = av.VideoFrame.from_image(image)
        frame = frame.reformat(width=self.stream.width, height=self.stream.height, format="yuv420p")
        frame.pts = round(timestamp / float(self.time_base))
        frame.time_base = self.time_base
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.count += 1

    def close(self):
        """Flush packet còn đệm và đóng container MP4."""
        try:
            if self.started:
                for packet in self.stream.encode():
                    self.container.mux(packet)
        finally:
            self.container.close()

    def __enter__(self):
        """Trả writer để caller ghi frame trong ngữ cảnh quản lý tài nguyên."""
        return self

    def __exit__(self, *_):
        """Flush và đóng container khi rời ngữ cảnh."""
        self.close()

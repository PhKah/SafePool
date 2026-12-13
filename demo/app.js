const byId = (id) => document.getElementById(id);
const stage = byId("stage");
const video = byId("video");
const overlay = byId("overlay");
const overlayContext = overlay.getContext("2d");
const snapshot = document.createElement("canvas");
const snapshotContext = snapshot.getContext("2d", { alpha: false });
const eventList = byId("events");
const profile = byId("profile");
const MAX_OVERLAY_AGE = 1.5;
const COLORS = { observed: "#52f2ae", pending: "#ffce64", alert: "#ff5364" };
const REASONS = {
  strong_evidence: "Hai quan sát điểm cao",
  vote_threshold: "Đủ phiếu dương",
  votes_below_threshold: "Số phiếu giảm",
  negative_streak: "Hai quan sát âm",
  positive_support_expired: "Bằng chứng dương quá hạn",
  evidence_expired: "Hết quan sát hợp lệ",
  track_expired: "ID hết hạn",
};

let mode = null;
let mediaURL = null;
let cameraStream = null;
let cameraStarted = 0;
let generation = 0;
let session = null;
let startQueue = Promise.resolve();
let inFlight = null;
let result = null;
let nextSlot = null;
let lastSent = -1;
let overlayWasVisible = false;

/** Cập nhật trạng thái kết nối hoặc thông báo lỗi. */
function status(text, tone = "normal") {
  const target = byId("status");
  if (target.textContent !== text) target.textContent = text;
  target.dataset.tone = tone;
}

/** Gửi yêu cầu nội bộ và giữ thông báo lỗi do API trả về. */
async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Lỗi ${response.status}`);
  return data;
}

/** Đóng đúng token cũ để thao tác dừng muộn không ảnh hưởng tới phiên mới. */
function release(token) {
  if (token) {
    void fetch("/api/stop", { method: "POST", headers: { "X-SafePool-Session": token } }).catch(() => {});
  }
}

/** Xóa kết quả cũ khi thay nguồn, tua hoặc đổi cấu hình. */
function resetTracking() {
  generation += 1;
  inFlight?.abort();
  inFlight = null;
  release(session?.session);
  session = null;
  result = null;
  nextSlot = null;
  lastSent = -1;
  eventList.replaceChildren();
  byId("no-events").hidden = false;
  for (const id of ["active", "track-count", "roi", "latency"]) byId(id).textContent = "—";
  byId("active").dataset.alert = "false";
  paint(null);
  return generation;
}

/** Xếp tuần tự các yêu cầu mở phiên để thao tác tua liên tục dùng đúng tracker. */
function startTracking(version) {
  const selectedProfile = profile.value;
  status("Đang mở phiên suy luận…");
  startQueue = startQueue.then(async () => {
    if (version !== generation || session !== null) return;
    try {
      const info = await request("/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile: selectedProfile }),
      });
      if (version !== generation) {
        release(info.session);
        return;
      }
      session = info;
      byId("backend").textContent = `${info.backend} · ${info.device} · ${info.sample_fps} Hz`;
      status(video.paused ? "Chờ phát video" : "Đang phân tích");
    } catch (error) {
      if (version === generation) status(error.message, "error");
    }
  });
  return startQueue;
}

/** Trả camera và URL tệp cho trình duyệt khi đóng hoặc đổi nguồn. */
function closeSource() {
  resetTracking();
  setExpanded(false);
  mode = null;
  video.pause();
  const closingStream = cameraStream;
  cameraStream = null;
  closingStream?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  video.removeAttribute("src");
  video.controls = false;
  video.load();
  if (mediaURL !== null) URL.revokeObjectURL(mediaURL);
  mediaURL = null;
  byId("empty").hidden = false;
  byId("source").textContent = "Chưa chọn nguồn";
  byId("backend").textContent = "Đang chờ nguồn";
  byId("stop").disabled = true;
  byId("fullscreen").disabled = true;
  status("Sẵn sàng");
}

/** Gắn tệp phát tại chỗ hoặc stream camera vào cùng giao diện. */
async function openSource(kind, file = null) {
  closeSource();
  const version = generation;
  mode = kind;
  byId("stop").disabled = false;
  try {
    if (kind === "camera") {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Không truy cập được camera trên trang này.");
      status("Đang chờ quyền camera…");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } },
        audio: false,
      });
      if (version !== generation) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      cameraStream = stream;
      video.muted = true;
      video.srcObject = stream;
      cameraStarted = performance.now();
      byId("source").textContent = stream.getVideoTracks()[0]?.label || "Camera thiết bị";
      for (const track of stream.getVideoTracks()) {
        track.addEventListener("ended", () => {
          if (cameraStream !== stream) return;
          closeSource();
          status("Camera đã ngắt kết nối.", "error");
        });
      }
    } else {
      mediaURL = URL.createObjectURL(file);
      video.muted = false;
      video.controls = true;
      video.src = mediaURL;
      byId("source").textContent = file.name;
    }
    byId("empty").hidden = true;
    byId("fullscreen").disabled = false;
    void startTracking(version);
    try {
      await video.play();
    } catch (error) {
      if (version !== generation) return;
      if (kind === "file" && error.name === "NotAllowedError") {
        status("Nhấn Play để phát video.");
        return;
      }
      throw error;
    }
  } catch (error) {
    if (version !== generation) return;
    closeSource();
    const message = error.name === "NotAllowedError" ? "Trình duyệt chưa được cấp quyền camera." : error.message;
    status(message, "error");
  }
}

/** Ghi nhận số liệu và các sự kiện mới của phiên. */
function updateResult(data) {
  result = data;
  const alertCount = data.tracks.filter((track) => track.alert).length;
  byId("active").textContent = String(alertCount);
  byId("active").dataset.alert = String(alertCount > 0);
  byId("track-count").textContent = String(data.tracks.length);
  byId("roi").textContent = `${data.roi_count}/${session.max_rois}`;
  byId("roi").title = `${data.roi_skipped} ROI chưa được cấp lượt`;
  byId("latency").textContent = `${data.latency_ms.toFixed(0)} ms`;
  for (const event of data.events) {
    const row = document.createElement("li");
    row.dataset.event = event.event;
    const title = document.createElement("strong");
    title.textContent = `${event.event === "start" ? "Bật" : "Tắt"} · ID ${event.id}`;
    row.title = REASONS[event.reason] || event.reason;
    const time = document.createElement("time");
    time.textContent = `${data.timestamp_s.toFixed(2)} s`;
    row.append(title, time);
    eventList.prepend(row);
  }
  while (eventList.children.length > 12) eventList.lastElementChild.remove();
  byId("no-events").hidden = eventList.children.length > 0;
}

/** Gửi một khung mới nhất, bỏ lượt gửi nếu request trước còn đang chạy. */
async function sendFrame(timestamp) {
  const current = session;
  const controller = new AbortController();
  inFlight = controller;
  lastSent = timestamp;
  const ratio = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
  snapshot.width = Math.max(1, Math.round(video.videoWidth * ratio));
  snapshot.height = Math.max(1, Math.round(video.videoHeight * ratio));
  snapshotContext.drawImage(video, 0, 0, snapshot.width, snapshot.height);
  try {
    const blob = await new Promise((resolve) => snapshot.toBlob(resolve, "image/jpeg", .90));
    if (!blob || current !== session || controller.signal.aborted) return;
    const data = await request("/api/frame", {
      method: "POST",
      headers: { "Content-Type": "image/jpeg", "X-SafePool-Session": current.session,
        "X-SafePool-Timestamp": String(timestamp) },
      body: blob,
      signal: controller.signal,
    });
    if (current === session) updateResult(data);
  } catch (error) {
    if (!controller.signal.aborted && current === session) {
      resetTracking();
      status(error.message, "error");
    }
  } finally {
    if (inFlight === controller) inFlight = null;
  }
}

/** Vẽ hộp đúng vùng ảnh khi video có viền đen do giữ tỷ lệ khung hình. */
function paint(data) {
  const bounds = overlay.getBoundingClientRect();
  const pixelRatio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(bounds.width * pixelRatio));
  const height = Math.max(1, Math.round(bounds.height * pixelRatio));
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width;
    overlay.height = height;
  }
  const ctx = overlayContext;
  ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  ctx.clearRect(0, 0, bounds.width, bounds.height);
  if (!data || !video.videoWidth || !video.videoHeight) return;
  const scale = Math.min(bounds.width / video.videoWidth, bounds.height / video.videoHeight);
  const contentWidth = video.videoWidth * scale;
  const contentHeight = video.videoHeight * scale;
  const shiftX = (bounds.width - contentWidth) / 2;
  const shiftY = (bounds.height - contentHeight) / 2;
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  const tracks = [...data.tracks].sort((a, b) => Number(a.alert) - Number(b.alert));
  for (const track of tracks) {
    const [x1, y1, x2, y2] = track.box_xyxy;
    const x = shiftX + x1 * contentWidth;
    const y = shiftY + y1 * contentHeight;
    const color = track.alert ? COLORS.alert : track.p_drowning === null ? COLORS.pending : COLORS.observed;
    ctx.strokeStyle = color;
    ctx.lineWidth = track.alert ? 3 : 1.5;
    ctx.setLineDash(track.observed ? [] : [6, 4]);
    ctx.strokeRect(x, y, (x2 - x1) * contentWidth, (y2 - y1) * contentHeight);
    const probability = track.p_drowning === null ? "" : ` · D ${Math.round(track.p_drowning * 100)}%`;
    const label = `#${track.id}${probability}${track.alert ? " · ALERT" : ""}${track.observed ? "" : " · LOST"}`;
    const tagWidth = ctx.measureText(label).width + 8;
    const tagX = Math.min(x, Math.max(0, bounds.width - tagWidth));
    const tagY = Math.max(shiftY, y - 18);
    ctx.fillStyle = "rgba(11, 22, 25, .90)";
    ctx.fillRect(tagX, tagY, tagWidth, 17);
    ctx.fillStyle = color;
    ctx.fillText(label, tagX + 4, tagY + 8.5);
  }
}

/** Đồng bộ overlay theo thời gian nguồn và chỉ lấy khung mới khi mô hình rảnh. */
function tick() {
  const timestamp = mode === "camera" ? (performance.now() - cameraStarted) / 1000 : video.currentTime;
  const age = result === null ? Infinity : timestamp - result.timestamp_s;
  const visible = age >= -0.02 && age <= MAX_OVERLAY_AGE;
  if (visible || overlayWasVisible) paint(visible ? result : null);
  overlayWasVisible = visible;
  if (session && !video.paused && !video.seeking && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    status(visible || !result ? "Đang phân tích" : "Đang chờ kết quả mới");
    const interval = 1 / session.sample_fps;
    if (nextSlot === null) nextSlot = timestamp;
    if (!inFlight && timestamp >= nextSlot && timestamp > lastSent) {
      nextSlot += (Math.floor((timestamp - nextSlot) / interval) + 1) * interval;
      void sendFrame(timestamp);
    }
  }
  requestAnimationFrame(tick);
}

byId("open-file").addEventListener("click", () => byId("file").click());
byId("file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) void openSource("file", file);
});
byId("camera").addEventListener("click", () => void openSource("camera"));
byId("stop").addEventListener("click", closeSource);

/** Phóng cả video và overlay trong cửa sổ trình duyệt, đồng thời giữ nút thoát. */
function setExpanded(expanded) {
  stage.classList.toggle("expanded", expanded);
  document.body.classList.toggle("preview-expanded", expanded);
  byId("close-preview").hidden = !expanded;
}

byId("fullscreen").addEventListener("click", () => setExpanded(true));
byId("close-preview").addEventListener("click", () => setExpanded(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && stage.classList.contains("expanded")) setExpanded(false);
});
profile.addEventListener("change", () => {
  if (mode && (mediaURL || cameraStream)) void startTracking(resetTracking());
});
video.addEventListener("seeking", () => {
  if (mode === "file" && mediaURL) resetTracking();
});
video.addEventListener("seeked", () => {
  if (mode === "file" && mediaURL) void startTracking(generation);
});
video.addEventListener("pause", () => {
  if (mode === "file" && mediaURL && !video.ended && session) status("Đang tạm dừng");
});
video.addEventListener("ended", () => {
  if (mode === "file" && mediaURL) status("Đã hết video");
});
video.addEventListener("error", () => {
  if (mode !== "file" || !mediaURL) return;
  closeSource();
  status("Trình duyệt không phát được video này. Hãy thử MP4 H.264 hoặc WebM.", "error");
});
window.addEventListener("pagehide", closeSource);
requestAnimationFrame(tick);

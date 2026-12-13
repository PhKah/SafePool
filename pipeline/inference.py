"""Chạy hai mô hình đã huấn luyện trên một ảnh RGB."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from scripts.prepare_roi_dataset import crop_roi_with_context
from src.engine.trainer import get_device
from src.metrics import NUM_CLASSES
from src.models.stage1_baseline import decode_stage1_outputs
from src.models.stage2_GhostNetV2 import Stage2GhostNetV2
from src.models.stage2_baseline import Stage2Baseline
from src.train_stage1 import build_stage1_model_and_loss


CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
STAGE1_PATH = CHECKPOINT_DIR / "stage1.pt"
STAGE2_PATH = CHECKPOINT_DIR / "stage2.pt"


def load_stage2(path: Path):
    """Nạp mô hình tương ứng với state_dict tại đường dẫn checkpoint cố định."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "blocks.0.ghost1.primary.0.weight" in state:
        model = Stage2GhostNetV2()
    elif "features.0.0.weight" in state:
        model = Stage2Baseline()
    else:
        raise ValueError(f"Unsupported Stage 2 state_dict: {path}")
    model.load_state_dict(state)
    return model


@dataclass
class Predictions:
    """Các mảng song song gồm box xyxy chuẩn hóa, điểm người và xác suất hành vi."""

    boxes: np.ndarray
    person_scores: np.ndarray
    probabilities: np.ndarray

    @property
    def labels(self) -> np.ndarray:
        """Trả ID của lớp hành vi có xác suất cao nhất cho từng ROI."""
        return self.probabilities.argmax(axis=1)


class TwoStagePipeline:
    def __init__(
        self, device: str = "auto", score_threshold: float = 0.25, nms: str = "nms",
    ) -> None:
        """Nạp checkpoint hai stage, chọn thiết bị và khôi phục cấu hình giải mã Stage 1."""
        missing = [str(path) for path in (STAGE1_PATH, STAGE2_PATH) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing checkpoint(s): " + ", ".join(missing))
        if not 0 <= score_threshold <= 1 or nms not in {"nms", "soft_nms"}:
            raise ValueError("Expected a score threshold in [0, 1] and nms or soft_nms")
        self.device = get_device(device)
        self.score_threshold = score_threshold
        self.nms = nms

        checkpoint = torch.load(STAGE1_PATH, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        self.arch = config["arch"]
        loss_type = config["loss_type"]
        stage1, _ = build_stage1_model_and_loss(self.arch, loss_type)
        stage1.load_state_dict(checkpoint["model_state_dict"])
        self.stage1 = stage1.to(self.device).eval()
        scale_default = 2.0 if loss_type in {"iou_aware", "iou_branch", "fpn_iou_aware"} else 1.0
        self.center_scale = float(config.get("center_scale", scale_default))
        self.logit_shifts = config.get("scale_logit_shifts")
        if self.logit_shifts is None and loss_type == "fpn_iou_aware":
            self.logit_shifts = (math.log(2.0), 0.0)

        self.stage2 = load_stage2(STAGE2_PATH).to(self.device).eval()

    def _forward_stage1(self, inputs):
        """Chạy backbone và các head phát hiện người bằng backend PyTorch."""
        return self.stage1(inputs)

    def _forward_stage2(self, inputs):
        """Tính logits hành vi cho lô ROI bằng backend PyTorch."""
        return self.stage2(inputs)

    @torch.inference_mode()
    def detect(self, image: Image.Image, score_threshold: float | None = None):
        """Trả box xyxy chuẩn hóa và điểm người sau khi giải mã, lọc ngưỡng và chạy NMS."""
        image = image.convert("RGB") if image.mode != "RGB" else image
        resized = image if image.size == (416, 416) else image.resize((416, 416))
        inputs = to_tensor(resized).unsqueeze(0).to(self.device)
        (detections,) = decode_stage1_outputs(
            self._forward_stage1(inputs),
            score_thr=self.score_threshold if score_threshold is None else score_threshold,
            nms_type=self.nms,
            center_scale=self.center_scale,
            scale_logit_shifts=self.logit_shifts,
        )
        return detections["boxes"], detections["scores"]

    @torch.inference_mode()
    def classify(self, image: Image.Image, boxes: np.ndarray) -> np.ndarray:
        """Cắt ROI thật từ ảnh gốc, gom batch và trả xác suất ba lớp theo thứ tự box."""
        if not len(boxes):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)

        image = image.convert("RGB") if image.mode != "RGB" else image
        rois = []
        for x1, y1, x2, y2 in boxes.tolist():
            roi = crop_roi_with_context(image, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            rois.append(to_tensor(roi))
        return self._forward_stage2(torch.stack(rois).to(self.device)).softmax(dim=1).cpu().numpy()

    def predict(self, image: Image.Image) -> Predictions:
        """Phát hiện người rồi phân loại toàn bộ box đã giữ cho luồng ảnh tĩnh."""
        boxes, scores = self.detect(image)
        return Predictions(boxes, scores, self.classify(image, boxes))

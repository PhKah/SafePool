"""Xuất hai CNN của Gate 5 và kiểm tra đầu ra trên CPU trước khi dùng."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .inference import STAGE1_PATH, STAGE2_PATH, TwoStagePipeline


def checksum(path):
    """Tính SHA-256 từ nội dung file để kiểm tra tính toàn vẹn."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class OnnxPipeline(TwoStagePipeline):
    """Giữ cùng tiền xử lý ảnh/ROI và NMS khi chuyển CNN sang ORT CPU."""

    def __init__(self, directory, threads):
        """Kiểm tra hash bản xuất và nạp hai phiên ONNX Runtime CPU."""
        import onnxruntime as ort

        metadata = json.loads((directory / "export.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.sessions = {}
        for name in ("stage1", "stage2"):
            path = directory / f"{name}.onnx"
            if checksum(path) != metadata["onnx_sha256"][name]:
                raise ValueError(f"Exported file differs from the verified digest: {path}")
            self.sessions[name] = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"],
            )
        self.arch = metadata["arch"]
        self.center_scale = metadata["center_scale"]
        self.logit_shifts = metadata["logit_shifts"]
        self.checkpoint_sha256 = metadata["checkpoint_sha256"]
        self.device = torch.device("cpu")
        self.score_threshold = 0.25
        self.nms = "nms"

    def _forward_stage1(self, inputs):
        """Chạy detector ONNX và trả tensor một head hoặc tuple nhiều head cho bộ giải mã."""
        values = self.sessions["stage1"].run(None, {"image": inputs.numpy()})
        outputs = tuple(torch.from_numpy(value) for value in values)
        return outputs[0] if len(outputs) == 1 else outputs

    def _forward_stage2(self, inputs):
        """Chạy bộ phân loại ONNX và trả logits ROI dạng tensor."""
        (values,) = self.sessions["stage2"].run(None, {"rois": inputs.numpy()})
        return torch.from_numpy(values)


def export(directory, threads=6):
    """Xuất hai CNN sang ONNX FP32 và lưu sai số đối chiếu với PyTorch trên CPU."""
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(threads)
    generator = torch.Generator().manual_seed(42)
    image = torch.rand(1, 3, 416, 416, generator=generator)
    rois = torch.rand(3, 3, 128, 128, generator=generator)
    model = TwoStagePipeline(device="cpu")
    directory.mkdir(parents=True)
    checks = {}
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    with torch.inference_mode():
        reference_stage1 = model.stage1(image)
        names_stage1 = ["p3", "p4"] if isinstance(reference_stage1, tuple) else ["person_grid"]
        models = (
            ("stage1", model.stage1, "image", image, names_stage1, None, (image,)),
            ("stage2", model.stage2, "rois", rois, ["logits"],
             {"rois": {0: "num_rois"}, "logits": {0: "num_rois"}}, (rois[:1], rois)),
        )
        for name, cnn, input_name, sample, outputs, dynamic, check_inputs in models:
            path = directory / f"{name}.onnx"
            torch.onnx.export(cnn, (sample,), str(path), input_names=[input_name],
                              output_names=outputs, dynamic_axes=dynamic, opset_version=17, dynamo=False)
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
            checks[name] = []
            for tensor in check_inputs:
                expected = cnn(tensor)
                if isinstance(expected, torch.Tensor):
                    expected = (expected,)
                observed = session.run(None, {input_name: tensor.numpy()})
                errors = []
                for reference, candidate in zip(expected, observed, strict=True):
                    ref = reference.numpy()
                    np.testing.assert_allclose(candidate, ref, rtol=1e-3, atol=2e-4)
                    errors.append(float(np.max(np.abs(candidate - ref))))
                checks[name].append({"input_shape": list(tensor.shape), "max_abs_error": max(errors)})
    metadata = {
        "arch": model.arch, "center_scale": model.center_scale, "logit_shifts": model.logit_shifts,
        "checkpoint_sha256": {"stage1": checksum(STAGE1_PATH), "stage2": checksum(STAGE2_PATH)},
        "onnx_sha256": {name: checksum(directory / f"{name}.onnx") for name in checks},
        "parity": checks, "opset": 17, "dtype": "float32",
    }
    (directory / "export.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main():
    """Đọc thư mục xuất và cấu hình CPU rồi chạy kiểm tra bản export."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="A new directory for the verified export")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("Require a positive thread count")
    export(args.out_dir, args.cpu_threads)


if __name__ == "__main__":
    main()

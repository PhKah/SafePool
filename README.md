# SafePool

**SafePool — Edge AI Drowning Detection & Early Warning System**: Hệ thống thị giác máy tính và học sâu phát hiện nguy cơ đuối nước trên thiết bị biên.

## Tài liệu đặc tả (Specs)

- [Danh mục tài liệu đặc tả](Specs/README.md)
- [Đặc tả yêu cầu tối thiểu (`bare_minimum.md`)](Specs/bare_minimum.md)
- [Đặc tả bộ dữ liệu & EDA (`dataset_specs.md`)](Specs/dataset_specs.md)
- [Lộ trình 5 giai đoạn 2-Stage From Scratch (`roadmap.md`)](Specs/roadmap.md)
- [Bộ quy tắc thực nghiệm (`experiment_rules.md`)](Specs/experiment_rules.md) & [Nhật ký thực nghiệm Stage 1 (`experiment_log_stage1.md`)](Specs/experiment_log_stage1.md)
- [Pipeline đánh giá ảnh và chạy video Gate 5](pipeline/README.md)
- [Demo trực tiếp qua video hoặc camera](demo/README.md)

---

## Cấu trúc thư mục dự án

Cây thư mục quy ước khi làm việc trên máy cá nhân / Google Colab (bao gồm cả các thư mục dữ liệu không đẩy lên Git):

```text
SafePool/
├── .github/          # [Tracked on Git] Mẫu GitHub Issue Forms cho nhóm
├── data/
│   ├── raw/          # [Local / Git-ignored] Ảnh gốc tải từ Roboflow (xem mục bên dưới)
│   ├── splits/       # [Tracked on Git] Bộ chia tập sạch (clean Group Split) dùng chung
│   ├── stage1/       # [Local / Git-ignored] Nhãn 1-lớp person & manifest Stage 1 (tự sinh bằng script)
│   ├── processed/    # [Local / Git-ignored] Ảnh ROI cắt cho Stage 2
│   └── video/        # [Local / Git-ignored] Video mẫu cho Gate 5
├── checkpoints/      # [Local / Git-ignored] Trọng số từ các lần huấn luyện
├── demo/             # Giao diện trình duyệt cho video và camera
├── pipeline/         # Đánh giá ảnh, suy luận video, tracking và export ONNX
├── runs/             # [Local / Git-ignored] Kết quả đánh giá và video overlay
├── src/              # Datasets, mô hình và vòng lặp huấn luyện
├── scripts/          # Chuẩn bị dữ liệu, sanity check và audit mô hình
├── tests/            # Unit test kiểm tra split, shape và metrics
└── Specs/            # Đặc tả kỹ thuật, roadmap và nhật ký thực nghiệm
```

> [!NOTE]
> Dữ liệu gốc, dữ liệu sinh ra, checkpoint và kết quả trong `runs/` được lưu cục bộ theo [`.gitignore`](.gitignore). Để đánh giá ảnh, cần chuẩn bị `data/raw/` và manifest Stage 1. Để chạy pipeline ảnh hoặc video, đặt checkpoint tương thích tại `pipeline/checkpoints/stage1.pt` và `pipeline/checkpoints/stage2.pt`.

---

## Dữ liệu (Dataset)

Dự án sử dụng bộ dữ liệu **Swimming and Drowning Detection** trên Roboflow Universe:

- **Liên kết duyệt dữ liệu:** https://universe.roboflow.com/university-g3h71/swimming-and-drowning-detection/browse?queryText=&pageSize=100&startingIndex=0&browseQuery=true
- **Trang dataset (v1):** https://universe.roboflow.com/university-g3h71/swimming-and-drowning-detection/dataset/1
- **Thông tin cơ bản:** `12,365` ảnh (`416×416`), **3 lớp** (`Drowning`, `Person out of water`, `Swimming`), giấy phép `CC BY 4.0`.
- **Định dạng yêu cầu:** **YOLOv8** (`yolov8`).

### Hướng dẫn tải dữ liệu (Định dạng YOLOv8)

#### Cách 1: Tải trực tiếp qua giao diện Web (Khuyên dùng)

1. Truy cập trang dataset trên Roboflow Universe:  
   [Swimming and Drowning Detection (Roboflow Universe)](https://universe.roboflow.com/university-g3h71/swimming-and-drowning-detection/browse?queryText=&pageSize=100&startingIndex=0&browseQuery=true)
2. Đăng nhập (hoặc đăng ký miễn phí) tài khoản **Roboflow**.
3. Chuyển sang mục **Dataset** (hoặc nhấn nút **Download Dataset**), chọn phiên bản **`v1`** (`2023-06-11 3:33pm`).
4. Tại hộp thoại tùy chọn tải xuống:
   - Mục **Format**: chọn **`YOLOv8`**.
   - Chọn **download zip to computer** rồi nhấn **Continue** để tải tệp `.zip` về máy.
5. Giải nén toàn bộ nội dung tệp `.zip` vào thư mục `data/raw/` trong repository.

#### Cách 2: Tải bằng Python (`roboflow` SDK)

1. Tại bước chọn định dạng **`YOLOv8`** trên Roboflow, chọn **show download code** để lấy `api_key` của tài khoản.
2. Cài đặt các thư viện trong `requirements.txt` từ thư mục gốc `SafePool/`:

```bash
pip install -r requirements.txt
```

`requirements.txt` bao gồm các thư viện dữ liệu, PyTorch, kiểm thử và tiện ích cho huấn luyện/demo. Backend CUDA không được cố định trong file này; nếu dùng GPU NVIDIA, hãy cài bản PyTorch tương thích với phiên bản CUDA/driver theo hướng dẫn cài đặt chính thức của PyTorch, rồi kiểm tra `torch.cuda.is_available()`.

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("university-g3h71").project("swimming-and-drowning-detection")
version = project.version(1)
dataset = version.download("yolov8", location="data/raw")
```

### Cấu trúc thư mục sau khi tải

Sau khi tải và giải nén đúng chuẩn **YOLOv8**, cấu trúc trong `data/raw/` sẽ như sau:

```text
SafePool/
└── data/
    └── raw/
        ├── data.yaml
        ├── README.dataset.txt
        ├── README.roboflow.txt
        ├── train/          # 10,140 ảnh
        │   ├── images/
        │   └── labels/
        ├── valid/          # 1,478 ảnh
        │   ├── images/
        │   └── labels/
        └── test/           # 747 ảnh
            ├── images/
            └── labels/
```

Xem chi tiết phân bố lớp và thống kê EDA tại [`Specs/dataset_specs.md`](Specs/dataset_specs.md).

---

## Hướng dẫn chạy & Tái lập nhanh (Quickstart)

Sau khi đã giải nén dữ liệu gốc vào `data/raw/`, thực hiện lần lượt từ thư mục gốc `SafePool/`:

### 1. Sinh dữ liệu sạch cho Stage 1 & Stage 2 (từ `clean Group Split`)

```bash
# Stage 1: Sinh nhãn 1-lớp (0: person) & data/stage1/manifest.json
python scripts/datasets/stage1/prepare_stage1_dataset.py

# Stage 2: Cắt ảnh ROI 128x128 (+20% ngữ cảnh) vào data/processed/
python scripts/prepare_roi_dataset.py
```

### 2. Chạy bộ kiểm thử tự động & Gate 2 Sanity Check

```bash
# Chạy toàn bộ unit tests của dự án
python -m pytest -v

# Chạy kiểm tra overfit 1 batch (Gate 2) cho cả Stage 2 và Stage 1
python -m scripts.sanity_check --stage all --sanity-check
```

### 3. Huấn luyện & Đánh giá Stage 1 — Person Localizer (`D1` Baseline)

```bash
# Huấn luyện đầy đủ mốc S1-01 (lưu trọng số tốt nhất tại checkpoints/stage1_d1_best.pt
# và tự động đối chiếu Standard NMS vs Gaussian Soft-NMS trên tập valid sạch)
python -m src.train_stage1

# Chạy thử vài batch và ghi ra hai file thử riêng
python -m src.train_stage1 --epochs 2 --max-batches 5 --checkpoint checkpoints/tmp_s1.pt --summary checkpoints/tmp_s1.json

# Kiểm thử cắt lát đa chiều (Slicing Metrics) & xuất 30 mẫu lỗi tệ nhất trên tập valid sạch
python -m scripts.audit_stage1_baseline
```

### 4. Huấn luyện & Đánh giá Stage 2 — ROI Behavior Classifier (`M1` Baseline)

Để tái lập cấu hình huấn luyện S2-01, dùng thư mục kết quả riêng. [Nhật ký S2-01](Specs/run_logs/S2-01_stage2_baseline.md)

```bash
python -m src.train_stage2_baseline --run-id S2-01 --out-dir runs/S2-01-reproduction --epochs 60 --batch-size 64 --lr 1e-3 --seed 42
```

### 5. Đánh giá ảnh và chạy video Gate 5

```bash
python -m pipeline.evaluate
python -m pip install -r pipeline/requirements-video.txt
python -m pipeline.video "data/video/Wavepool Lifeguard Rescue 9 - Spot the Drowning!.mp4" --sample-fps 4
```

Lượt đánh giá ảnh ghi `runs/pipeline/valid.json`. Lượt chạy video ghi overlay, timeline và log trong `runs/gate5/`. Xem [hướng dẫn pipeline](pipeline/README.md) để chọn nguồn RTSP hoặc xuất ONNX. [Notebook phân tích ảnh](pipeline/analyze_results.ipynb)

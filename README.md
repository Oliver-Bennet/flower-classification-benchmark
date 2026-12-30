# Flower Classification Benchmark

Framework PyTorch để huấn luyện và so sánh nhiều kiến trúc deep learning cho bài toán phân loại **Oxford Flowers 102**. Project hỗ trợ benchmark theo kiến trúc mô hình, optimizer, weight initialization và learning-rate scheduler.

## Tính năng

- Huấn luyện các mô hình `MLP`, `CNN`, `CNN + Transformer`, `ViT`, `Swin`, `ConvNeXt` và `MaxViT`.
- Cấu hình bằng YAML, không cần sửa code khi đổi experiment.
- Hỗ trợ Adam, AdamW, SGD, Cosine Annealing, StepLR và OneCycleLR.
- Data augmentation, ImageNet normalization, mixed precision và early stopping.
- Tự động lưu checkpoint tốt nhất, training history, summary JSON và biểu đồ.
- Đánh giá bằng accuracy, macro F1, weighted F1, classification report và confusion matrix.
- Có giao diện Streamlit để dự đoán ảnh và xem thông tin dataset/model.

## Cấu trúc thư mục

```text
flower-classification-benchmark/
├── app.py                    # Streamlit application
├── train.py                  # Entry point để huấn luyện
├── evaluate.py               # Đánh giá checkpoint trên test set
├── pyproject.toml            # Dependencies và thông tin project
├── uv.lock                   # Phiên bản dependency cố định
├── configs/
│   ├── config.yaml           # Cấu hình mặc định
│   └── experiments.yaml      # Các experiment E1-E15
├── data/flowers/             # Dataset local, không commit lên Git
│   ├── train/<class>/
│   ├── valid/<class>/
│   └── test/<class>/
├── datasets/                 # Dataset và transforms
├── models/                   # Model factory và các kiến trúc
├── engine/                   # Training, evaluation, inference, metrics
├── initialization/           # Weight initialization
├── optimizers/               # Optimizer factory
├── schedulers/               # Scheduler factory
├── utils/                    # Config, checkpoint, seed, visualization
└── outputs/                  # Checkpoint E3 và kết quả benchmark đã lưu
```

## Yêu cầu

- Windows, Linux hoặc macOS
- Python `3.13`
- GPU CUDA là tùy chọn; project tự chọn CUDA nếu khả dụng, nếu không sẽ dùng CPU
- [uv](https://docs.astral.sh/uv/) được khuyến nghị để cài dependency

## Cài đặt

Clone repository hoặc giải nén gói mã nguồn. Chạy các lệnh bên dưới từ thư mục gốc dự án.

```bash
git clone https://github.com/Oliver-Bennet/flower-classification-benchmark.git
cd flower-classification-benchmark
```

Cài môi trường và dependency bằng `uv`:

```bash
uv sync --locked
```

Kích hoạt môi trường ảo nếu cần:

```powershell
.\.venv\Scripts\Activate.ps1
```

Hoặc chạy trực tiếp mọi lệnh qua `uv run` mà không cần kích hoạt môi trường:

```bash
uv run python train.py --help
```

## Chuẩn bị dữ liệu

Project sử dụng Flower Classification Dataset được cung cấp trên Kaggle:

[Flower Classification Dataset – Kaggle](https://www.kaggle.com/datasets/shahriar26s/flower-classification-dataset)

Dataset phải có cấu trúc `ImageFolder` như sau:

```text
data/flowers/
├── train/
│   ├── 1/
│   │   ├── image_001.jpg
│   │   └── image_002.jpg
│   └── 2/
├── valid/
│   ├── 1/
│   └── 2/
└── test/
    ├── 1/
    └── 2/
```

Mỗi tập `train`, `valid` và `test` cần có đủ các thư mục lớp từ `1` đến `102`. `torchvision.datasets.ImageFolder` gán chỉ số theo thứ tự tên thư mục dạng chuỗi (`1`, `10`, `100`, …). Cột `id` trong `flower_info/flower_info.csv` bắt đầu từ 0, nên ID của thư mục `54` là `53` (`sunflower`).

Đường dẫn mặc định trong `configs/config.yaml` được tính từ thư mục làm việc. Nếu đặt dữ liệu ở vị trí khác, sửa `data.root` cho phù hợp.

```yaml
data:
  root: "data/flowers"
```

Project mặc định dùng ảnh `224 x 224`, 102 class và normalization theo ImageNet.

Để chạy lại EDA, mở `notebooks/01_explore_data.ipynb` trong Jupyter hoặc VS Code với một kernel Python có các thư viện trong `pyproject.toml`. Notebook xuất bảng CSV vào `notebooks/outputs/`.

## Huấn luyện

### Chạy một experiment

```bash
python train.py --experiment E2_cnn
```

Một số experiment tiêu biểu:

```bash
# So sánh kiến trúc
python train.py --experiment E1_mlp
python train.py --experiment E2_cnn
python train.py --experiment E3_cnn_transformer
python train.py --experiment E4_vit
python train.py --experiment E5_swin
python train.py --experiment E6_convnext
python train.py --experiment E7_maxvit

# So sánh optimizer
python train.py --experiment E8_sgd
python train.py --experiment E9_adam
python train.py --experiment E10_adamw

# So sánh weight initialization
python train.py --experiment E11_xavier
python train.py --experiment E12_kaiming

# So sánh scheduler
python train.py --experiment E13_steplr
python train.py --experiment E14_cosine
python train.py --experiment E15_onecycle
```

Có thể dùng tên đầy đủ theo nhóm trong YAML:

```bash
python train.py --experiment architecture.E4_vit
```

Đổi file config hoặc tên output:

```bash
python train.py \
	--config configs/config.yaml \
	--experiments configs/experiments.yaml \
	--experiment E2_cnn \
	--name cnn_trial_01
```

## Đánh giá checkpoint

Repo có sẵn checkpoint E3 tại `outputs/checkpoints/E3_cnn_transformer_best.pth`. Chuẩn bị đủ ba tập dữ liệu trước khi đánh giá. Lệnh sau dùng tên `E3_recheck` để giữ lại tệp kết quả gốc.

```bash
uv run python evaluate.py --experiment E3_cnn_transformer --checkpoint outputs/checkpoints/E3_cnn_transformer_best.pth --name E3_recheck
```

Kết quả được lưu trong `outputs/results/`, còn confusion matrix được lưu trong `outputs/figures/`. Chỉ số `inference_time_per_image_ms` lấy tổng thời gian của vòng đánh giá theo batch chia cho số ảnh. Phép đo gồm đọc và tiền xử lý ảnh, chuyển dữ liệu, chạy mô hình, tính loss và thu thập dự đoán.

## Kết quả đầu ra

Mỗi lần train có thể tạo:

```text
outputs/
├── checkpoints/
│   └── <experiment>_best.pth
├── logs/
│   ├── <experiment>_history.json
│   └── <experiment>_history.csv
├── figures/
│   └── <experiment>_curves.png
└── results/
    ├── <experiment>_summary.json
    └── <experiment>_test.json
```

Git bỏ qua dataset và các output mới sinh. Checkout của repo có sẵn checkpoint E3 cùng log, JSON và biểu đồ của benchmark.

## Chạy ứng dụng Streamlit

Ba tập dữ liệu cần cho huấn luyện và đánh giá. Gallery dùng ảnh mẫu từ dữ liệu nếu có, còn Predict có thể nhận ảnh tải lên hoặc ảnh camera ngay cả khi máy chỉ có checkpoint và mã nguồn.

```bash
uv run streamlit run app.py
```

Ứng dụng có các chức năng:

- upload ảnh hoa để dự đoán
- hiển thị top-k prediction
- xem gallery
- xem thông tin model
- xem thông tin dataset

## Tệp bàn giao

- Mã nguồn cùng `pyproject.toml`, `uv.lock`, `configs/`, `flower_info/` và `metadata/`.
- Checkpoint `outputs/checkpoints/E3_cnn_transformer_best.pth` có trong repo. Báo cáo PDF được nộp riêng cho trường.
- Log, kết quả JSON và biểu đồ của E1–E15 nằm trong `outputs/logs/`, `outputs/results/` và `outputs/figures/`. Muốn đánh giá lại E1, E2 hoặc E4–E15 cần lấy checkpoint tương ứng hoặc huấn luyện lại.
- Link Kaggle và cấu trúc thư mục ở mục chuẩn bị dữ liệu để người nhận có thể chạy EDA, train và evaluate.

## Luồng xử lý

```text
ImageFolder
		-> transforms
		-> DataLoader
		-> model
		-> CrossEntropyLoss
		-> backward + optimizer.step()
		-> validation
		-> checkpoint / metrics / plots
		-> test evaluation
```

`train.py` điều phối pipeline. `datasets/` chuẩn bị dữ liệu, `models/` xây dựng mạng, `engine/` xử lý train/evaluate, còn `utils/` phụ trách config, seed, checkpoint và visualization.


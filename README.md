# RTS-YOLOv8: Lightweight Safety Equipment Detection in Railway Traction Power Maintenance Scenarios

## Description

RTS-YOLOv8 is a lightweight object detection model for real-time safety equipment detection in railway traction power maintenance scenarios. Built on YOLOv8s, it detects eight categories: no helmet, helmet, safebelt, offground, ground, red armband, person, and safety clothes.

The proposed model introduces:

- a C2f-Universal Inverted Bottleneck (C2f-UIB) module with an enhanced coordinate attention mechanism (EnCoordAtt) and an SE-like gating mechanism in the backbone;
- anti-aliasing space-to-depth convolution (AA-SPDConv) for efficient downsampling;
- shallow feature P2 integration in the PAN-FPN neck;
- the Powerful-IoU v2 (PIoUv2) loss function for bounding box regression.

On the Railway Traction Protective Equipment (RTPE) dataset, RTS-YOLOv8s achieves mAP@0.5 of 0.949 and mAP@0.5:0.95 of 0.708 with 9.94M parameters.

## Dataset Information

### RTPE Dataset

The Railway Traction Protective Equipment (RTPE) dataset is a reorganized and annotated dataset for safety equipment detection in railway traction power maintenance scenarios.

- **Size**: 9,600 images
- **Classes (8)**: no helmet, helmet, safebelt, offground, ground, red armband, person, safety_clothes
- **Annotation format**: YOLO format
- **Input resolution**: 640 x 640
- **Split**: training 8,000 images, validation 800 images, test 800 images (10:1:1)
- **Download**: [`RTPE_Dataset.tar`](./RTPE_Dataset.tar) (stored with Git LFS; about 1.07 GB). Run `git lfs install` and `git lfs pull` before downloading.
- **License**: Creative Commons Attribution 4.0 International (CC-BY 4.0); see [`LICENSE.dataset`](./LICENSE.dataset) and https://creativecommons.org/licenses/by/4.0/legalcode

### Source Datasets

The RTPE dataset was constructed from the following three publicly available datasets. The source datasets remain under their respective licenses and terms of use.

1. **Safety Helmet Wearing Dataset (njvisionpower)** - https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset - MIT License
2. **High-Altitude Work and Safety Belt Wearing Dataset (Baidu AI Studio)** - https://aistudio.baidu.com/datasetdetail/95663 - see the dataset page for its terms of use
3. **SFCHD-SCALE Dataset** (Yu et al.) - https://github.com/lijfrank/SFCHD-SCALE - CC-BY 4.0; paper: arXiv:2306.02098 (https://arxiv.org/abs/2306.02098)

## Code Information

Repository structure:

```text
RTS-YOLOv8/
├── train.py                     # Training and validation script
├── predict.py                   # Batch inference script
├── requirements.txt             # Python dependencies
├── RTPE_dataset.yaml            # Dataset configuration (8 classes)
├── RTPE_Dataset.tar             # RTPE dataset archive (Git LFS)
├── rts_yolov8/                  # Model configuration files
│   ├── yolov8s.yaml
│   ├── yolov5s.yaml
│   ├── rts_yolov8s.yaml
│   ├── RTS-YOLOv8s+PIoU.yaml
│   ├── RTS-YOLOv8s+PIoU+P2.yaml
│   └── RTS-YOLOv8s+PIoU+P2+SPD.yaml
├── ultralytics_mod/             # Modified Ultralytics implementation and model configs
├── LICENSE                      # MIT License (code)
├── LICENSE.dataset              # CC-BY 4.0 (RTPE dataset)
└── README.md
```

- `train.py` trains and validates a model with the Ultralytics-style `YOLO` API. Set `dataset[0]` to the dataset YAML path and select the desired model configuration in `model_config`. The full RTS-YOLOv8s configuration is `./rts_yolov8/RTS-YOLOv8s+PIoU+P2+SPD.yaml`.
- `predict.py` runs batch inference on a directory of images. Update `image_dir`, `output_dir`, and `models` to match your local setup.
- `rts_yolov8/` contains configuration files for the baseline and ablation variants of RTS-YOLOv8.
- `ultralytics_mod/` contains the modified model implementation used by `train.py` and `predict.py`.

## Usage Instructions

### 1. Clone the repository

```bash
git lfs install
git clone https://github.com/onz-666/RTS-YOLOv8.git
cd RTS-YOLOv8
git lfs pull
```

### 2. Install dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Prepare the dataset

```bash
tar -xf RTPE_Dataset.tar
```

Extract the archive so that `images/train`, `images/val`, and `images/test` are available. Open `RTPE_dataset.yaml` and replace the placeholder `path:` with the local folder that contains `images/` (for example, `path: ./RTPE`). The file supplied in the repository contains an author-local absolute path and must be updated before training.

### 4. Train and validate

```bash
python train.py
```

Before running, edit `train.py` to set:

- `dataset[0]`: path to `RTPE_dataset.yaml`, for example `./RTPE_dataset.yaml`;
- `model_config`: the model configuration to train (use `./rts_yolov8/RTS-YOLOv8s+PIoU+P2+SPD.yaml` for the full RTS-YOLOv8s configuration);
- `project_save`: the output root directory;
- `name`: the run name.

The training configuration uses 300 epochs, batch size 8, SGD, momentum 0.9, learning rate 0.01, weight decay 0.0005, and input size 640 x 640. Weights and training logs (including `results.csv`) are written under the configured output directory (by default `./runs/detect_1012/RTS-YOLOv8s/`).

### 5. Inference

Edit `image_dir`, `output_dir`, and `models` in `predict.py`, then run:

```bash
python predict.py
```

Detection results are saved under `predict/results/`.

## Requirements

- Python 3.8.2
- PyTorch 2.4.1 and torchvision 0.19.1 (see `requirements.txt` for the CUDA build used in our environment)
- ultralytics 8.3.227
- tqdm 4.67.1
- seaborn 0.13.2
- pandas 2.0.3
- pytz 2025.2
- tzdata 2025.2

Install all dependencies with `pip install -r requirements.txt`.

## Methodology

### Data construction and preprocessing

Images were randomly sampled from the three source datasets: 2,400 images from the Safety Helmet Wearing Dataset, 2,400 from the High-Altitude Work and Safety Belt Wearing Dataset, and 4,800 from the SFCHD-SCALE Dataset, giving 9,600 images in total. All images were uniformly resized to 640 x 640 pixels. The source annotations were merged into the eight RTPE categories and converted to YOLO format. The dataset was randomly divided into training, validation, and test sets at a ratio of 10:1:1 (8,000, 800, and 800 images, respectively). Mosaic data augmentation was applied during training.

### Model

RTS-YOLOv8 is built on YOLOv8s. In the backbone, the C2f-UIB module combines the C2f structure with the Universal Inverted Bottleneck, and EnCoordAtt strengthens multi-scale feature representation. AA-SPDConv is used as the downsampling component, and the shallow feature P2 is integrated into the PAN-FPN neck for small-target detection. The CIoU regression loss is replaced by PIoUv2.

### Training setup

Experiments used an NVIDIA GeForce RTX 2080 Ti (11 GB), PyTorch 2.4.1, 300 epochs, batch size 8, SGD, momentum 0.9, learning rate 0.01, weight decay 0.0005, 640 x 640 input, and Mosaic augmentation.

## Citations

If you use this code or the RTPE dataset, please cite our manuscript:

```bibtex
@article{hao2025rts,
  title   = {RTS-YOLOv8: Lightweight Safety Equipment Detection in Railway Traction Power Maintenance Scenarios},
  author  = {Hao, Guicai and Lei, Zhe and Lu, Jian and Guo, Xinquan and Pei, Yalin},
  year    = {2025}
}
```

The three source datasets should also be cited:

1. njvisionpower. Safety Helmet Wearing Dataset. https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset
2. Baidu AI Studio. High-Altitude Work and Safety Belt Wearing Dataset. https://aistudio.baidu.com/datasetdetail/95663
3. Yu, F. et al. Large, Complex, and Realistic Safety Clothing and Helmet Detection: Dataset and Method. arXiv:2306.02098, 2023. https://arxiv.org/abs/2306.02098

Related software and methods include Ultralytics YOLOv8 (https://github.com/ultralytics/ultralytics), MobileNetV4, Coordinate Attention, and Powerful-IoU.

## License & Contribution Guidelines

- **Code**: MIT License; see [`LICENSE`](./LICENSE).
- **RTPE dataset**: Creative Commons Attribution 4.0 International (CC-BY 4.0); see [`LICENSE.dataset`](./LICENSE.dataset).
- **Third-party datasets**: the Safety Helmet Wearing Dataset, the High-Altitude Work and Safety Belt Wearing Dataset, and the SFCHD-SCALE Dataset remain subject to their own licenses and terms of use. See the links in **Dataset Information**.

Contributions are welcome. Please open an issue or a pull request on GitHub for bug reports, suggestions, or improvements. For questions, contact Zhe Lei at lei06z@163.com.

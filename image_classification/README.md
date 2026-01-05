```markdown
# Image Classification with PyTorch & ONNX (CIFAR-10)

This repository provides a production-ready, modular PyTorch image classification pipeline**
using the **CIFAR-10\*\* dataset.  
It demonstrates best practices for:

- dataset handling with train / validation / test splits
- transfer learning using ResNet-18
- training with logging, checkpointing, and best-model selection
- evaluation with accuracy and per-class metrics
- exporting trained models to ONNX
- running inference with ONNX Runtime
- containerized execution using Docker

The project is designed to be **easy to extend** to custom datasets and **ready for deployment**.

---

## Features

- **Dataset**: CIFAR-10 (automatic download)
- **Model**: ResNet-18 (transfer learning)
- **Training**: SGD + LR scheduling + checkpointing
- **Evaluation**: accuracy, confusion matrix, classification report
- **Export**: PyTorch → ONNX
- **Inference**: ONNX Runtime (CPU-friendly)
- **Structure**: clean, modular, testable
- **Deployment**: Docker-ready

---

## Project Structure
```

image-classification/
├── README.md
├── requirements.txt
├── Dockerfile
├── checkpoints/ # saved PyTorch and ONNX models
├── data/ # downloaded CIFAR-10 dataset
└── src/
├── **init**.py
├── data.py # dataset loading, transforms, splits
├── model.py # model definition (ResNet-18)
├── train.py # training & validation loop
├── evaluate.py # test evaluation & metrics
├── export_onnx.py # PyTorch → ONNX export
├── infer_onnx.py # ONNX Runtime inference example
└── utils.py # logging, seeding, metrics, checkpoints

````

---

## Data Architecture

### Dataset Source

- **CIFAR-10**
  - 60,000 RGB images (32×32)
  - 10 classes
  - Automatically downloaded via `torchvision.datasets.CIFAR10`

---

### Logical Dataset Split

The dataset is split **explicitly and reproducibly**:

| Split | Source | Purpose |
|-----|------|--------|
| Train | CIFAR-10 training set (90%) | Model fitting |
| Validation | CIFAR-10 training set (10%) | Model selection & early stopping |
| Test | CIFAR-10 test set (100%) | Final unbiased evaluation |

```text
CIFAR-10 (train=50,000)
├── Train (45,000)
└── Validation (5,000)

CIFAR-10 (test=10,000)
└── Test (10,000)
````

---

### Physical Data Layout (on disk)

After first run, data is stored as:

```
data/
└── cifar-10-batches-py/
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    ├── test_batch
    └── batches.meta
```

> ⚠️ You **do not need to manage these files manually**.
> `torchvision` handles reading and decoding internally.

---

### Data Loading Pipeline

**`src/data.py` responsibilities:**

1. Define image transformations
2. Download datasets (if missing)
3. Create train/validation split
4. Construct PyTorch `DataLoader`s

```python
train_loader, val_loader, test_loader, classes = get_datasets_and_loaders()
```

---

### Transforms & Augmentation

| Split      | Augmentation                 |
| ---------- | ---------------------------- |
| Train      | Random crop, horizontal flip |
| Val / Test | Normalization only           |

```text
Input: RGB image (32×32)
→ Tensor
→ Normalize(mean, std)
→ Batch (N × 3 × 32 × 32)
```

---

## Training

```bash
python -m src.train \
  --epochs 20 \
  --batch-size 128 \
  --pretrained \
  --use-cuda
```

### Outputs

- `checkpoints/best.pth` → best validation accuracy
- `checkpoints/final.pth` → final epoch weights

---

## Evaluation

```bash
python -m src.evaluate \
  --checkpoint-path checkpoints/best.pth \
  --use-cuda
```

Metrics reported:

- accuracy
- per-class precision / recall / F1
- confusion matrix

---

## ONNX Export

```bash
python -m src.export_onnx \
  --checkpoint-path checkpoints/best.pth \
  --onnx-path checkpoints/model.onnx
```

- Uses `torch.onnx.export`
- Supports dynamic batch size
- Compatible with ONNX Runtime

---

## ONNX Inference

```bash
python -m src.infer_onnx \
  --onnx-path checkpoints/model.onnx \
  --image-path examples/cat.jpg \
  --classes "airplane,automobile,bird,cat,deer,dog,frog,horse,ship,truck"
```

---

## Docker

Build and run:

```bash
docker build -t image-classifier .
docker run image-classifier
```

---

## Extending This Project

- Replace CIFAR-10 with `ImageFolder` for custom datasets
- Add experiment tracking (MLflow, W&B)
- Convert ONNX inference into a FastAPI microservice
- Add distributed training (DDP)

---

## License

MIT (or replace with your organization’s license)

```

---

If you want next steps, I can:

- redesign the **data architecture for a custom dataset** (medical, satellite, retail)
- add **dataset versioning** (DVC-style)
- add **experiment configs (YAML + Hydra)**
- turn this into a **production inference service**

Just tell me 👍
```

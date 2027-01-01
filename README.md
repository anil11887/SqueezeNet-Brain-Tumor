# Brain Tumor MRI Classification Using SqueezeNet 1.1

## 1. Project Introduction

This project implements a lightweight deep learning model for
brain tumor MRI classification using SqueezeNet 1.1.

The architecture is implemented from scratch using PyTorch and
custom Fire modules rather than directly importing the complete
Torchvision SqueezeNet model.

The project supports four-class MRI image classification:

- Glioma
- Meningioma
- No tumor
- Pituitary tumor

## 2. Problem Statement

Manual interpretation of brain MRI images requires specialized
expertise. Deep learning can support automated image classification.

However, large convolutional neural networks may require substantial
computational resources. This project investigates SqueezeNet 1.1
as a parameter-efficient architecture for brain tumor classification.

The model is intended for research and educational purposes,
not clinical diagnosis.

## 3. Dataset

Dataset: Brain Tumor MRI Dataset.

Source:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

### Class mapping

| Class      | Label |
| ---------- | ----- |
| Glioma     | 0     |
| Meningioma | 1     |
| No tumor   | 2     |
| Pituitary  | 3     |

### Preprocessing

- RGB conversion
- Image resizing to 224 x 224
- Tensor conversion
- ImageNet normalization
- Random rotation during training
- Mild brightness and contrast augmentation during training

### Dataset splitting

The training and validation subsets are generated using
stratified splitting with random_state=42.

Exact duplicate images are checked to reduce data leakage.

The current evaluation report contains 1,600 test images,
with 400 images per class. The provenance, independence and
balancing procedure of this test set must be verified before
claiming results on the official Kaggle testing partition.

## 4. Model Architecture

The model uses a custom implementation of SqueezeNet 1.1.

Its major components are:

- Initial 3x3 convolution
- Eight Fire modules
- Three max-pooling layers
- ReLU activation functions
- Dropout with probability 0.5
- Final 1x1 classification convolution
- Global average pooling

The final classification layer produces four unrestricted logits
for cross-entropy training.

### Architecture summary

| Layer                  | Output dimensions |
| ---------------------- | ----------------- |
| Input                  | 3 x 224 x 224     |
| Initial convolution    | 64 x 111 x 111    |
| Max pooling            | 64 x 55 x 55      |
| Fire 2                 | 128 x 55 x 55     |
| Fire 3                 | 128 x 55 x 55     |
| Max pooling            | 128 x 27 x 27     |
| Fire 4                 | 256 x 27 x 27     |
| Fire 5                 | 256 x 27 x 27     |
| Max pooling            | 256 x 13 x 13     |
| Fire 6                 | 384 x 13 x 13     |
| Fire 7                 | 384 x 13 x 13     |
| Fire 8                 | 512 x 13 x 13     |
| Fire 9                 | 512 x 13 x 13     |
| Classification layer   | 4 x 13 x 13       |
| Global average pooling | 4 x 1 x 1         |
| Flatten                | 4                 |

Total expected trainable parameters: 724,548.

## 5. Project Structure

```text
squeezenet-brain-tumor/
├── data/
├── models/
│   ├── __init__.py
│   ├── fire.py
│   └── squeezenet.py
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── engine.py
│   ├── metrics.py
│   └── utils.py
├── tests/
│   ├── test_dataset.py
│   ├── test_fire.py
│   ├── test_squeezenet.py
│   ├── test_engine.py
│   ├── test_metrics.py
│   └── test_utils.py
├── notebooks/
├── checkpoints/
├── results/
├── train.py
├── evaluate.py
├── finalize_results.py
├── requirements.txt
├── pytest.ini
├── .gitignore
└── README.md
```

## 6. Installation

Clone the GitHub repository:

```bash
git clone https://github.com/anil11887/SqueezeNet-Brain-Tumor.git
cd squeezenet-brain-tumor
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 7. Dataset Preparation

Download the dataset and extract it into:

```text
data/Training/
data/Testing/
```

Generate dataset manifests:

```bash
python -m src.dataset
```

## 8. Unit Testing

Execute all implemented tests:

```bash
python -m pytest tests/ -v
```

Execute Fire module tests:

```bash
python -m pytest tests/test_fire.py -v
```

Stop immediately after the first failure:

```bash
python -m pytest -x -v
```

## 9. Local Smoke Testing

Before full-scale training, an optional CPU smoke test can
verify the training pipeline:

```bash
python train.py --smoke-test --device cpu
```

Smoke testing is intended to verify implementation correctness.
Its accuracy is not used as a research performance metric.

## 10. Google Colab Training

Enable a GPU runtime and execute:

```python
!python train.py \
    --data-dir data \
    --epochs 100 \
    --batch-size 32 \
    --lr 0.001 \
    --device cuda \
    --num-workers 2 \
    --patience 10
```

The above command is a reproducible example configuration.
Record the actual hyperparameters used for each experiment.

### Training configuration

- Optimizer: Adam
- Loss function: CrossEntropyLoss
- Early stopping patience: 10
- Checkpoint selection: Validation accuracy
- Input image size: 224 x 224

The best and latest checkpoints are saved as:

```text
checkpoints/best.pth
checkpoints/last.pth
```

## 11. Evaluation

Evaluate the validation-selected checkpoint:

```bash
python evaluate.py \
    --data-dir data \
    --checkpoint checkpoints/best.pth \
    --device cuda
```

### Experimental results

| Metric               | SqueezeNet 1.1 |
| -------------------- | -------------- |
| Test accuracy        | 89.31%         |
| Macro precision      | 89.95%         |
| Macro recall         | 89.31%         |
| Macro F1-score       | 89.18%         |
| Weighted F1-score    | 89.18%         |
| Trainable parameters | 724,548        |

These results were obtained on the reported evaluation set
of 1,600 images.

### Class-wise performance

| Class      | Precision | Recall | F1-score |
| ---------- | --------- | ------ | -------- |
| Glioma     | 96.26%    | 77.25% | 85.71%   |
| Meningioma | 87.53%    | 86.00% | 86.76%   |
| No tumor   | 82.88%    | 99.25% | 90.33%   |
| Pituitary  | 93.12%    | 94.75% | 93.93%   |

### Training and validation loss

![Loss Curve](results/loss_curve.png)

### Training and validation accuracy

![Accuracy Curve](results/accuracy_curve.png)

### Confusion matrix

![Confusion Matrix](results/confusion_matrix.png)

## 12. Model Complexity

The expected parameter count is 724,548.

The theoretical FP32 parameter storage is approximately
2.90 MB, excluding optimizer states and serialization overhead.
Measure actual checkpoint size and inference latency using:

```bash
python finalize_results.py --device cpu
```

GPU benchmarking:

```bash
python finalize_results.py --device cuda
```

## 13. Limitations

- Image-level splitting may not guarantee patient-level independence.
- Exact duplicate detection cannot identify all near-duplicate images.
- Performance on independent external MRI datasets is not established.
- Glioma recall is lower than that of the other classes.
- The difference between validation and test performance requires
  further investigation.
- Classification does not provide tumor bounding boxes or segmentation.

## 15. Reference

Iandola et al., SqueezeNet: AlexNet-level accuracy with 50x fewer
parameters and <0.5MB model size.

https://arxiv.org/abs/1602.07360

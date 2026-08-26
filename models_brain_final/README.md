Brain Tumor MRI — ResNet-50 + BQPhy + Random Forest

Brain Tumor MRI classification model for four classes:

Glioma

Meningioma

No Tumor

Pituitary

Final Model

The inference pipeline is:

MRI Image
    ↓
ResNet-50
    ↓
2048-D features
    ↓
Feature Selection
    ↓
240 features
    ↓
BQPhy-QUBO
    ↓
34 features
    ↓
Random Forest
    ↓
Brain Tumor Class

Model Files

The brain/ directory contains the files required for inference:

brain/
├── brain_mri_resnet50_v0.1.0.pt
├── brain_bqphy_rf.joblib
├── selected_240.npy
└── bqphy_34.npy

File Description

File

Purpose

brain_mri_resnet50_v0.1.0.pt

Fine-tuned ResNet-50 model used for feature extraction

brain_bqphy_rf.joblib

Final Random Forest classifier

selected_240.npy

Feature-selection indices for 2048 → 240

bqphy_34.npy

BQPhy-selected indices for 240 → 34

Requirements

Recommended environment:

Python 3.12
PyTorch 2.13.0+cu130
CUDA 13.0
NVIDIA GPU

The model can also run on CPU, but GPU inference is recommended.

Installation

Create a Python environment:

py -3.12 -m venv brain_env

Activate it:

.\brain_env\Scripts\Activate.ps1

Upgrade pip:

python -m pip install --upgrade pip

NVIDIA GPU / CUDA Installation

python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

Install the remaining dependencies:

python -m pip install numpy pillow joblib scikit-learn

Verify PyTorch and CUDA

python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA:',torch.cuda.is_available()); print('CUDA version:',torch.version.cuda); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

Expected GPU output:

PyTorch: 2.13.0+cu130
CUDA: True
CUDA version: 13.0
GPU: NVIDIA GeForce RTX 3050 Laptop GPU

CPU execution is also supported.

Dataset

The model was developed using the Nickparvar Brain Tumor MRI Dataset.

Classes:

glioma
meningioma
notumor
pituitary

The training/testing dataset is NOT required for normal inference.

Running the Model

The repository should contain an inference script such as:

predict_brain.py

The intended command is:

python predict_brain.py "PATH_TO_IMAGE"

Example:

python predict_brain.py "G:\My Drive\brain_tumour\archive\Testing\glioma\Te-gl_10.jpg"

Expected output format:

BRAIN MRI PREDICTION

Prediction: GLIOMA
Confidence: 100.00%

Class probabilities:
glioma      : 100.00%
meningioma  : 0.00%
notumor      : 0.00%
pituitary   : 0.00%

Inference Requirements

Only these model artifacts are required for prediction:

brain_mri_resnet50_v0.1.0.pt
brain_bqphy_rf.joblib
selected_240.npy
bqphy_34.npy

The following are NOT required for inference:

Training dataset
Testing dataset
X_training_brain.npy
y_training_brain.npy
X_testing_brain.npy
y_testing_brain.npy
X_train_bqphy.npy
X_val_bqphy.npy
X_test_bqphy.npy

BQPhy itself is also NOT required for normal inference because the selected 34 feature indices are already stored in:

bqphy_34.npy

Feature Selection

The model uses:

ResNet-50
    ↓
2048 features
    ↓
240 selected features
    ↓
BQPhy
    ↓
34 selected features
    ↓
Random Forest

BQPhy was used during model development to determine the final feature subset. It does not need to be executed for every prediction.

Final Test Results

The complete raw-image test set contains:

Total images : 1600
Correct      : 1529
Incorrect    : 71

Final performance:

Metric

Result

Accuracy

95.56%

Precision

95.81%

Recall

95.56%

Weighted F1

95.46%

Macro F1

95.46%

Class-wise Accuracy

Class

Accuracy

Glioma

83.75%

Meningioma

98.50%

No Tumor

100.00%

Pituitary

100.00%

Confusion Matrix

Rows = Actual
Columns = Predicted

Actual

Glioma

Meningioma

No Tumor

Pituitary

Glioma

335

36

23

6

Meningioma

1

394

2

3

No Tumor

0

0

400

0

Pituitary

0

0

0

400

Hardware Used

GPU:
NVIDIA GeForce RTX 3050 Laptop GPU

CUDA:
13.0

PyTorch:
2.13.0+cu130

Important

The reported 95.56% accuracy was verified by running the complete 1,600-image test set through the raw-image inference pipeline.

The model is not expected to correctly classify every individual MRI. Glioma was the most difficult class in the test set.

Repository Structure

models_brain_final/
│
├── README.md
│
└── brain/
    ├── brain_mri_resnet50_v0.1.0.pt
    ├── brain_bqphy_rf.joblib
    ├── selected_240.npy
    └── bqphy_34.npy

Model Status

STATUS: COMPLETED

Validated on:

1600 test images

Final accuracy:

95.56%

Repository

GitHub:

https://github.com/skareef47/models_brain_final
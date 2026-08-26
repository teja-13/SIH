QuantumScan Trained Model Package
==================================

SEGMENTATION
------------
KiTS19 3D U-Net
TorchScript
3-class output:
0 = Background
1 = Kidney
2 = Tumor

CLASSIFICATION
--------------
Original features : 8204
SelectKBest        : 500
RFECV              : 500
BQPhy              : 192
Classifier         : RBF SVM
C                  : 1.0
Gamma              : scale
Threshold          : 0.9500000000000001

CLASS MAPPING
-------------
0 = NON-MALIGNANT
1 = MALIGNANT

PIPELINE
--------
CT
 ->
KiTS19 3D U-Net
 ->
Kidney/Tumor segmentation
 ->
10-mm physical ROI
 ->
Original 8204 features
 ->
StandardScaler
 ->
SelectKBest 500
 ->
RFECV 500
 ->
BQPhy 192
 ->
RBF SVM
 ->
Probability
 ->
Threshold
 ->
Classification

IMPORTANT
---------
The BQPhy/SVM deployment file contains the trained
classification components.

The KiTS19 TorchScript file contains the segmentation model.

The original 8204-feature extraction code must also be
included in the application source code to reproduce
CT-to-prediction inference.
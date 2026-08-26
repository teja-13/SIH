\# Lung Cancer Classification using Fine-Tuned EfficientNet-B0



A deep learning model for classifying lung CT image slices into three categories:



\- \*\*Benign\*\*

\- \*\*Malignant\*\*

\- \*\*Normal\*\*



The model was fine-tuned using the \*\*IQ-OTH/NCCD Lung Cancer Dataset\*\* with \*\*EfficientNet-B0\*\* and \*\*PyTorch\*\*.



> \*\*Research and educational use only. This model is not intended for clinical diagnosis or medical decision-making.\*\*



\---



\## Model Information



| Property | Value |

|---|---|

| Architecture | EfficientNet-B0 |

| Framework | PyTorch |

| Task | Lung CT Image Classification |

| Number of Classes | 3 |

| Input Size | 224 × 224 |

| Input Format | RGB |

| Dataset | IQ-OTH/NCCD |

| Training | Transfer Learning / Fine-Tuning |

| Model Size | 16.35 MB |



\### Classes



```text

0 -> benign

1 -> malignant

2 -> normal


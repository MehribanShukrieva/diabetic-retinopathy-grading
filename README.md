# Diabetic Retinopathy Grading Research

**Status: Research in Progress**

Multi-dataset study of deep learning methods for five-class diabetic retinopathy grading (0-4).

## Implemented Baselines
- EfficientNet-B0
- DeiT-S
- Cross-dataset external validation
- DDR preprocessing ablation

## Preliminary Results

### APTOS Internal Test
| Metric | EfficientNet-B0 | DeiT-S |
|---|---:|---:|
| Accuracy | 0.8251 | 0.8033 |
| QWK | 0.8674 | 0.8724 |
| Macro F1 | 0.6398 | 0.6299 |
| AUC | 0.9286 | 0.9214 |
| ECE | 0.1018 | 0.0508 |

### External Validation (QWK)
| Dataset | EfficientNet-B0 | DeiT-S |
|---|---:|---:|
| Messidor-2 | 0.4682 | 0.3440 |
| IDRiD | 0.5433 | 0.3149 |
| DDR | 0.3315 | 0.2400 |

## Proposed Architecture
A hybrid CNN-ViT architecture with cross-attention and ordinal learning (CORAL) is planned future work. It has not yet been implemented or evaluated.

## Datasets
APTOS (3,662 images), DDR (3,759), IDRiD (103), Messidor-2 (1,744). Dataset images are not included; users must obtain them from their respective sources and comply with their terms.

## Limitations
- Preliminary baseline results; single reported seed.
- External domain shift affects performance.
- Hybrid model remains future work.
- Not intended for clinical diagnosis.

## Environment
Python, PyTorch, torchvision, timm, NumPy, pandas, scikit-learn, Pillow. Experiments used Apple Silicon with MPS acceleration.

## Disclaimer
Academic research only. Not a medical device and not for clinical decision-making.

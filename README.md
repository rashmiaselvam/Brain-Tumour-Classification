# Brain Tumour Classification with AlexNet

A PyTorch computer-vision project that classifies brain MRI images into **tumour** and **no tumour** categories using AlexNet trained from scratch. Developed as a mini-project in the Applied Data Science and Machine Learning programme.

> **Educational research prototype, not a medical device.** Not validated for diagnosis, triage, or clinical decision-making.

## Results recorded in the original notebook

| Metric | Recorded result |
|---|---:|
| Total images | 253 |
| No-tumour images | 98 |
| Tumour images | 155 |
| Training images (stratified 80%) | 202 |
| Test images (stratified 20%) | 51 |
| Test accuracy | **82.35% (42/51)** |
| Tumour precision / recall / F1 | 0.82 / 0.90 / 0.86 |
| No-tumour precision / recall / F1 | 0.82 / 0.70 / 0.76 |
| Training configuration | AlexNet (`weights=None`), Adam (LR=0.0001), CrossEntropyLoss, 20 epochs, batch size 16 |

### Test-set confusion matrix

Rows are actual classes; columns are predicted classes.

| Actual \ Predicted | No tumour | Tumour |
|---|---:|---:|
| No tumour | 14 | 6 |
| Tumour | 3 | 28 |

![Confusion matrix reconstructed from the original notebook's printed counts](assets/confusion_matrix.png)

**Interpretation:** In the recorded test set, the classifier missed 3 of 31 tumour-positive images and incorrectly labelled 6 of 20 no-tumour images as tumour. These are results from a small educational dataset, not estimates of clinical performance.

## Workflow

1. Load MRI images from folders `no/` and `yes/`.
2. Label images as 0 (no tumour) and 1 (tumour).
3. Stratified 80/20 train/test split (`random_state=42`).
4. Build a two-output AlexNet with `torchvision.models.alexnet(weights=None)`.
5. Train using Adam and cross-entropy loss for 20 epochs.
6. Evaluate test accuracy, class-wise precision/recall/F1, confusion matrix and predictions.

## Run the notebook

Open [`brain_tumour_alexnet.ipynb`](brain_tumour_alexnet.ipynb) in Google Colab with a Python runtime (GPU recommended). Install dependencies if needed:

```bash
pip install -r requirements.txt
```

The notebook can download the dataset from an educational TalentSprint-hosted archive and extracts it locally. The external URL may change or become unavailable. Image data and trained weights are **not included** in this repository. Ensure you have permission to use the source dataset.

### Reproducibility limitation

The originally submitted notebook referenced an undefined `BrainTumorDataset` class and `device` variable, likely retained from an earlier interactive session. The GitHub notebook adds these definitions and a straightforward RGB resize-to-224×224 transform so it can run independently. **The original image preprocessing was not preserved**, so the published notebook may yield different scores upon retraining. Saved outputs are removed and the recorded metrics above are transcribed from the original notebook, **not newly reproduced**.

## Limitations and next steps

- **Small sample:** 253 images, including only 51 held-out test images.
- **Class imbalance:** 155 tumour vs 98 no-tumour examples.
- **Data leakage not ruled out:** Dataset identity and patient-level grouping were not recorded; an image-level random split may include correlated images across train and test.
- **Overfitting risk:** The recorded training accuracy approached 100%, considerably higher than test accuracy.
- Further work: validate patient-level split, use independent datasets and cross-validation, improve preprocessing, tune regularization/augmentation and report calibrated sensitivity/specificity.

## Repository structure

```text
brain_tumour_alexnet.ipynb
README.md
requirements.txt
.gitignore
assets/confusion_matrix.png
```
## Project Context

This project was developed as part of the Applied Data Science and Machine Learning programme offered by IITM Pravartak and TalentSprint.

The implementation covers the complete deep learning workflow, including MRI image preprocessing, AlexNet model development, training and performance evaluation using PyTorch.

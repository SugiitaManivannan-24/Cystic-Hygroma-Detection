# Hybrid ResNet50 + DenseNet169-CBAM for Cystic Hygroma Classification

This repository contains the training pipeline for a hybrid deep learning model that classifies ultrasound images as **cystic hygroma** or **normal**. The model combines a ResNet50 branch (transfer-learned on a breast ultrasound dataset) with a DenseNet169 branch enhanced with a CBAM (Convolutional Block Attention Module) attention mechanism, and averages their predictions for a final classification.

## Overview

The pipeline is implemented as a Google Colab notebook (`finalpaperpro.ipynb`) and consists of the following stages:

1. **Preprocessing** – Ultrasound images are loaded, converted to grayscale, cropped to the region of interest (ROI) via contour detection, contrast-enhanced with CLAHE, and resized to 256×256.
2. **Pretraining on BUSI** – A ResNet50 model is first trained on the [Breast Ultrasound Images Dataset (BUSI)](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) (benign / malignant / normal) to learn general ultrasound feature representations.
3. **Fine-tuning / Hybrid Training** – The BUSI-pretrained ResNet50 (repurposed to 2 output classes) is combined with a DenseNet169+CBAM model and jointly fine-tuned on the target dataset (cystic hygroma vs. normal) using 4-fold stratified cross-validation.
4. **Evaluation** – For each fold, the pipeline computes accuracy, sensitivity, specificity, precision, F1-score, and AUC, and saves confusion matrices, loss/accuracy curves, and ROC curves.

## Model Architecture

- **Branch 1 – ResNet50**: Pretrained on ImageNet, fine-tuned on BUSI (3-class), then repurposed with a new 2-class output layer.
- **Branch 2 – DenseNet169 + CBAM**: DenseNet169 backbone with a Convolutional Block Attention Module (channel + spatial attention) applied to the final feature map before global average pooling.
- **Fusion**: The softmax logits/outputs of both branches are averaged to produce the final prediction.

## Repository Structure

```
.
├── finalpaperpro.ipynb   # Main Colab notebook (preprocessing, training, evaluation)
└── README.md
```

> Note: This notebook was built for Google Colab and expects data/results to live on Google Drive (see **Setup** below). Trained weights, datasets, and result images are not included in this repo and should be excluded via `.gitignore`.

## Requirements

- Python 3.8+
- PyTorch, torchvision
- OpenCV (`opencv-python`)
- scikit-learn
- matplotlib, seaborn
- numpy, tqdm
- Kaggle API (`kaggle`) — for downloading the BUSI dataset
- Google Colab environment (for `google.colab.drive` and `google.colab.files`) — or adapt the notebook to run locally by replacing the Drive-mount cells with local paths

Install locally with:

```bash
pip install torch torchvision opencv-python scikit-learn matplotlib seaborn numpy tqdm kaggle
```

## Setup

1. **Mount Google Drive** (Colab) and set up the base project folder:
   ```
   /content/drive/MyDrive/paperproject/
   ├── data/                # raw cystic hygroma / normal images
   ├── preprocessed/         # output of the preprocessing step
   ├── busi/                 # BUSI dataset, organized by class after download
   ├── models/                # saved fold checkpoints
   └── results/                # metrics, plots, confusion matrices
   ```
2. **Kaggle API credentials**: Upload your `kaggle.json` (API token) when prompted so the notebook can download the BUSI dataset via the Kaggle CLI.
3. Run the notebook cells in order: preprocessing → BUSI download & organization → ResNet50 pretraining on BUSI → hybrid ResNet+DenseNet-CBAM training with cross-validation.

## Training Details

- **Cross-validation**: 4-fold stratified K-fold on the target dataset.
- **Epochs**: up to 1000, with early stopping (patience = 25 epochs based on validation accuracy).
- **Optimizer**: Adam, learning rate `1e-4`.
- **Loss**: Cross-entropy.
- **Batch size**: 16.
- **Outputs per fold**: best model checkpoints (`resnet_foldN.pth`, `densenet_foldN.pth`), confusion matrix, loss/accuracy curves, and an entry in `results/metrics.txt`.
- **Final report**: mean ± standard deviation across folds for accuracy, sensitivity, specificity, precision, F1, and AUC, plus a combined ROC curve.

## Results

After training, results are written to `results/metrics.txt` and corresponding plots (`cm_foldN.png`, `loss_curve_foldN.png`, `accuracy_curve_foldN.png`, `roc_curve.png`) are saved to the `results/` folder. Add a summary table or sample plots here once training is complete, e.g.:

| Fold | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|------|----------|--------------|--------------|-----------|----|-----|
| 1    |          |              |              |           |    |     |
| 2    |          |              |              |           |    |     |
| 3    |          |              |              |           |    |     |
| 4    |          |              |              |           |    |     |
| **Mean ± SD** |  |         |              |           |    |     |

## Dataset

- **BUSI (pretraining)**: [Breast Ultrasound Images Dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) on Kaggle (benign, malignant, normal classes). Masks are excluded during preprocessing.
- **Target dataset (cystic hygroma / normal)**: not publicly hosted in this repo — add details/source here if the data can be shared, or note that it is private/institutional data.

## Citation

If you use this code in your research, please cite this repository. *(Add your paper citation here once published.)*

## License

*(Add a license, e.g. MIT, Apache-2.0, or specify "All rights reserved" if unpublished research code.)*

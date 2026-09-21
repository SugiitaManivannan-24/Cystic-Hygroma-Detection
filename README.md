# Cystic Hygroma Detection from Ultrasound Images

Deep learning pipeline for classifying fetal ultrasound images as **cystic hygroma** or **normal**, using a hybrid ensemble of ResNet50 and DenseNet169 with a CBAM (Convolutional Block Attention Module) attention branch.

## Overview

Cystic hygroma is a congenital lymphatic malformation typically identified on prenatal ultrasound. This project builds an automated classifier to distinguish cystic hygroma cases from normal fetal ultrasound scans, aiming to support earlier and more consistent screening.

## Approach

- **Preprocessing:** grayscale conversion, ROI (region of interest) cropping via contour detection, CLAHE contrast enhancement, resize to 256x256.
- **Transfer pretraining:** a ResNet50 backbone is first pretrained on the [BUSI breast ultrasound dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) (benign / malignant / normal) so it learns general ultrasound texture features before seeing the target task.
- **Hybrid architecture:** the BUSI-pretrained ResNet50 branch is combined with a second DenseNet169 branch fitted with a CBAM attention module, and both branches are fine-tuned jointly on the cystic hygroma dataset.
- **Fusion:** the final prediction is the average of the two branches' outputs.
- **Evaluation:** 4-fold stratified cross-validation, so every fold preserves the class balance between cystic hygroma and normal cases.

## Results

4-fold stratified cross-validation:

| Fold          | Accuracy            | Sensitivity          | Specificity          | Precision            | F1 Score              | AUC                   |
|---------------|----------------------|-----------------------|-----------------------|-----------------------|------------------------|------------------------|
| 1             | 0.9598               | 0.9826                | 0.9153                | 0.9576                | 0.9700                 | 0.9901                 |
| 2             | 0.9653               | 0.9825                | 0.9322                | 0.9655                | 0.9739                 | 0.9729                 |
| 3             | 0.9711               | 0.9825                | 0.9492                | 0.9739                | 0.9782                 | 0.9804                 |
| 4             | 0.9595               | 1.0000                | 0.8793                | 0.9426                | 0.9705                 | 0.9753                 |
| **Mean ± SD** | **0.9639 ± 0.0047**  | **0.9869 ± 0.0076**   | **0.9190 ± 0.0258**   | **0.9599 ± 0.0115**   | **0.9731 ± 0.0033**    | **0.9797 ± 0.0066**    |

**Summary:** The hybrid model reaches a mean accuracy of 96.39% ± 0.47% across folds, with individual fold accuracies staying in a tight 95.95%-96.91% range — consistent performance across different train/validation splits. Sensitivity averages 98.69% ± 0.76% (one fold reaching 100%), meaning cystic hygroma cases are detected with very few false negatives. Specificity is the most variable metric, averaging 91.90% ± 2.58% across a wider 87.93%-94.29% range, suggesting that correctly identifying normal cases is more sensitive to which data split is used — likely reflecting the class imbalance between normal and cystic hygroma images. Precision (95.99% ± 1.15%) and F1 score (97.31% ± 0.33%) both stay high with low deviation, indicating a consistent balance between precision and recall. AUC stays above 0.97 in every fold, averaging 97.97% ± 0.66%, showing that the ResNet50 + DenseNet169-CBAM ensemble reliably separates the two classes throughout the four-fold validation.

## Files

- `finalpaperpro.ipynb` — full pipeline: preprocessing, BUSI pretraining, hybrid model construction, 4-fold training, and evaluation.

## Requirements
torch, torchvision, opencv-python, scikit-learn, matplotlib, seaborn, numpy, tqdm

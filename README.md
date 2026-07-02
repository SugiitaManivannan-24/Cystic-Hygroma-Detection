# Cystic Hygroma Detection from Ultrasound Images

Deep learning pipeline for classifying fetal ultrasound images as **cystic hygroma** or **normal**, using a hybrid of ResNet50 and DenseNet169 with a CBAM attention module.

## Approach

- Images are preprocessed: grayscale conversion, ROI cropping, CLAHE contrast enhancement, resized to 256x256.
- ResNet50 is first pretrained on the [BUSI breast ultrasound dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) (benign/malignant/normal) to learn general ultrasound features.
- This pretrained ResNet50 is combined with a DenseNet169 + CBAM branch, and both are fine-tuned together on the cystic hygroma dataset.
- Final prediction is the average of both branches' outputs.
- Evaluated with 4-fold stratified cross-validation.

## Results

| Fold | Accuracy | Sensitivity | Specificity | Precision | F1 | AUC |
|------|----------|--------------|--------------|-----------|--------|--------|
| 1    | 0.9598   | 0.9826       | 0.9153       | 0.9576    | 0.9700 | 0.9901 |
| 2    | 0.9653   | 0.9825       | 0.9322       | 0.9655    | 0.9739 | 0.9729 |
| 3    | 0.9711   | 0.9825       | 0.9492       | 0.9739    | 0.9782 | 0.9804 |
| 4    | 0.9595   | 1.0000       | 0.8793       | 0.9426    | 0.9705 | 0.9753 |
| **Mean ± SD** | **0.9639 ± 0.0047** | **0.9869 ± 0.0076** | **0.9190 ± 0.0258** | **0.9599 ± 0.0115** | **0.9731 ± 0.0033** | **0.9797 ± 0.0066** |

## Files

- `finalpaperpro.ipynb` — full pipeline: preprocessing, BUSI pretraining, hybrid training, evaluation

## Requirements

```
torch, torchvision, opencv-python, scikit-learn, matplotlib, seaborn, numpy, tqdm
```

## Notes

- Built for Google Colab; expects data on Google Drive under `/paperproject/`.
- BUSI dataset is used only for pretraining; the cystic hygroma dataset is not included in this repo.

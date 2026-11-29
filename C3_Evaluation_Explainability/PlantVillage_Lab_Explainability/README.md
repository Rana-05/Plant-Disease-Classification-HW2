
# PlantVillage Lab Explainability Experiment

## 1. Overview

This experiment evaluates the explainability of three trained plant disease classification models: FasterNet, EfficientViT, and GhostNet.

The objective is to measure how important the image regions identified by Grad-CAM are to each model's predictions and compare the results between controlled laboratory (PlantVillage) and real-field (PlantDoc) images.

This experiment extends the C3 evaluation and uses the pretrained checkpoints produced during C2 model training. No additional model training was performed.

## 2. Dataset

The laboratory evaluation uses 90 PlantVillage validation images, with 10 images randomly selected from each of the nine classes using random seed 42.

The field comparison uses the results obtained from 90 PlantDoc test images, also with 10 images per class.

All images were resized to 224 × 224 pixels and normalized using ImageNet statistics.

## 3. Models

Three fine-tuned classification models were evaluated:

- FasterNet-T0 (`fasternet_t0.in1k`)
- EfficientViT-B0 (`efficientvit_b0.r224_in1k`)
- GhostNet-1.0 (`ghostnet_100.in1k`)

The models use their saved best checkpoints from the C2 training stage.

## 4. Methodology

Grad-CAM was used to generate heatmaps highlighting the image regions that influenced each model's predicted class.

The explanation quality was evaluated using two metrics:

- **Insertion AUC:** Important pixels are progressively revealed from a black baseline image. Higher values are generally preferred.
- **Deletion AUC:** Important pixels are progressively removed from the original image. Lower values are generally preferred.

Evaluation settings:
- 90 images per dataset (10 per class)
- 20 intervals (21 evaluation points)
- Black RGB baseline
- Original predicted class as the evaluation target
- Trapezoidal integration to calculate AUC

The same evaluation settings were used for all three models.

## 5. Results

| Model | Lab Insertion | Field Insertion | Lab Deletion | Field Deletion |
|---|---:|---:|---:|---:|
| FasterNet | 0.7690 | 0.6117 | 0.3547 | 0.2542 |
| EfficientViT | 0.6564 | 0.5808 | 0.6021 | 0.3436 |
| GhostNet | 0.7234 | 0.6527 | 0.4208 | 0.2881 |

FasterNet achieved the highest Insertion AUC and lowest Deletion AUC on PlantVillage.

On PlantDoc, GhostNet achieved the highest Insertion AUC, while FasterNet achieved the lowest Deletion AUC.

All three models showed lower Insertion and Deletion AUC on PlantDoc than on PlantVillage. These findings describe differences in explanation behavior across the two datasets and do not establish statistical significance.

## 6. Repository Files

| File | Description |
|---|---|
| `PlantVillage_Lab_Insertion_Deletion.ipynb` | Complete Colab notebook containing the laboratory evaluation code |
| `selected_lab_90.csv` | Selected PlantVillage validation samples |
| `lab_auc_results.csv` | Individual Insertion and Deletion AUC results for 270 model-image evaluations |
| `lab_auc_summary.csv` | Mean and standard deviation of AUC results for each model |
| `lab_vs_field_auc.csv` | Laboratory-versus-field AUC comparison |
| `Lab_vs_Field_Insertion.png` | Insertion AUC comparison graph |
| `Lab_vs_Field_Deletion.png` | Deletion AUC comparison graph |
| `Lab_vs_Field_Interpretation.md` | Detailed analysis, findings, and limitations |

## 7. Reproducibility

The experiment was implemented in Google Colab using PyTorch, timm, and pretrained model checkpoints saved during C2.

To reproduce the laboratory evaluation:

1. Open `PlantVillage_Lab_Insertion_Deletion.ipynb` in Google Colab.
2. Enable a GPU runtime.
3. Mount Google Drive containing the prepared PlantVillage dataset and C2 model checkpoints.
4. Update the dataset and checkpoint paths to match your Drive setup.
5. Run the notebook cells in order to load the models, generate Grad-CAM heatmaps, and calculate Insertion and Deletion AUC.

The PlantDoc comparison values were obtained from the existing C3 field evaluation.

## 8. Limitations

- Only 90 images from each dataset were evaluated.
- The PlantVillage images were selected from the validation set, whereas PlantDoc images were selected from the field test set.
- Insertion and Deletion AUC measure how model confidence responds to pixel perturbations; they do not independently establish the biological correctness of highlighted regions.
- The comparisons are descriptive and do not establish statistical significance or causality.

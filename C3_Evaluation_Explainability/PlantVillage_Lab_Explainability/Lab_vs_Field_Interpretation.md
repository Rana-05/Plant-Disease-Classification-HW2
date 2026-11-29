# Lab vs Field Explainability Evaluation

## Experimental Setup
Grad-CAM explanations were evaluated using Insertion
and Deletion AUC for FasterNet, EfficientViT, and GhostNet.

The PlantVillage experiment used 90 validation images
(10 per class). The PlantDoc experiment used 90 field
images (10 per class).

## Results

| Model | Lab Insertion | Field Insertion | Lab Deletion | Field Deletion |
|---|---:|---:|---:|---:|
| FasterNet | 0.7690 | 0.6117 | 0.3547 | 0.2542 |
| EfficientViT | 0.6564 | 0.5808 | 0.6021 | 0.3436 |
| GhostNet | 0.7234 | 0.6527 | 0.4208 | 0.2881 |

## Interpretation

FasterNet achieved the highest Insertion AUC and
lowest Deletion AUC on PlantVillage.

On PlantDoc, GhostNet achieved the highest Insertion
AUC, while FasterNet achieved the lowest Deletion AUC.

All three models showed lower Insertion AUC on
PlantDoc compared with PlantVillage. However,
Deletion AUC was also lower on PlantDoc for all
three models.

These findings indicate differences in Grad-CAM
explanation behavior across the laboratory and
field image samples. They do not establish that
every explainability metric worsened in field
conditions.

## Limitations

- Each dataset was represented by 90 sampled images.
- PlantVillage results came from validation images.
- Insertion and Deletion AUC measure different
  aspects of explanation quality.
- Differences are descriptive and do not establish
  statistical significance or causality.

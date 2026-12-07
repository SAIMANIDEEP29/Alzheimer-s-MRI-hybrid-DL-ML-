# Development of a Hybrid Deep Learning and Machine Learning Model for Alzheimer's MRI Classification

**B.Tech final-year project report**

## Executive summary

We evaluated a hybrid deep learning and machine learning workflow for four-class classification of 2D MRI slices. Frozen ImageNet-pretrained ResNet18, ResNet34 and ResNet50 produced embeddings for class-weighted support vector machines. Duplicate-aware grouped evaluation retained 6,400 images, using 4,994 for development and 1,406 for holdout. The training-CV-selected configuration, Third + final block fusion + SVM, achieved 75.11% accuracy and 68.23% macro F1 on the image holdout. We also evaluated contrast enhancement, affine augmentation, feature fusion, reduced training-group budgets and a linear softmax head. The dataset contains no verified patient identifiers, so these measurements describe benchmark image classification. Patient-level generalization remains unmeasured.

## Objectives and scope

The project builds a four-class MRI slice classifier, tests how backbone depth and preprocessing affect its benchmark performance, and demonstrates inference in a local Streamlit app. The main classifier combines pretrained deep features with a tuned SVM.

## System design

```mermaid
flowchart LR
    A["Labeled MRI slices"] --> B["Hash audit and grouped split"]
    B --> C["Preprocessing and frozen ResNet"]
    C --> D["Fold-local scaling and SVM tuning"]
    C --> E["Linear softmax comparison"]
    D --> F["Holdout evaluation"]
    E --> F
    D --> G["Saved SVM and Streamlit demo"]
```

1. **Input and validation.** Read a labeled benchmark JPEG, decode its pixel data and record hash fingerprints.
2. **Split and audit.** Group duplicate-like slices, build the development and holdout partitions, then record each image's assignment.
3. **Feature extraction.** Apply the selected preprocessing and transform the image into a frozen ResNet embedding.
4. **Training.** Fit and tune the scaler and SVM on development data. Train the softmax comparison head with the selected backbone.
5. **Evaluation and deployment.** Save predictions, confusion matrices and serialized model files. In the app, preprocess the uploaded slice using the same code and display its predicted folder label.

## Dataset, preprocessing and experiment protocol

The experiment used the public Kaggle re-upload documented in [DATASET.md](DATASET.md). All 6,400 labeled JPEG instances matched a separate archived copy by class and SHA-256. The original listing's historical metadata identifies ODbL 1.0 for the database and credits the image contents to the original authors. The source archive lacked a patient mapping. Published work links the original collection to OASIS-1 [3].

We decoded grayscale images and computed file SHA-256, pixel SHA-256 and 64-bit difference hashes. The audit screened for unreadable files, exact duplicates and exact matches with conflicting labels. It found 0 unreadable and 0 excluded images. Difference hashes alone at Hamming distance four linked the entire dataset transitively. The final rule also required a mean absolute foreground difference of at most 8 grayscale levels on 32 × 32 thumbnails (foreground above 8 in either image). The cutoff was chosen from the similarity audit before reviewing model scores and retained 15 groups containing moderate-dementia images. Connected components of these links formed 1,707 groups, with 32 slices in the largest group. One fold of stratified five-fold grouped splitting was held out (seed 42), and three grouped folds of the remaining images were used for tuning. The holdout comprised 341 groups and the training set 1,366 groups. Hash and group disjointness were verified against the recorded manifest.

Images were resized to 224 × 224 by bilinear interpolation, copied to three channels, scaled by 255 and normalized using ImageNet statistics. CLAHE used an 8 × 8 grid and a clip limit of 2. The affine variant used one additional, seeded transform per training slice, with rotation limited to ±8°, translation to ±7 pixels and scale 0.96–1.04. Each fold excluded validation variants from fitting. ResNet-18, -34 and -50 used ImageNet V1 weights and fixed encoder parameters [1]. Global average pooling provided the final embedding. Fusion concatenated pooled block-three and block-four features.

Each inner fold fit its own standardizer and balanced SVM. The grid tested linear kernels at C = 0.01 and 0.1 and RBF kernels at C = 1 and 10 with scale-based gamma. Mean macro F1 determined hyperparameters, the backbone for ablations and the deployed model. The CNN baseline used the same selected baseline backbone and trained a class-weighted linear head for 25 epochs with AdamW. The nested 25%, 50% and 75% group budgets reused the full-development backbone choice and used subset-local model fitting. Budget selection used 2-fold grouped CV. Evaluation used the same untouched holdout for all predefined conditions.

## Measured results

| Condition | Train images | CV macro F1 | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet18 + SVM | 4,994 | 50.38% | 68.99% | 76.00% | 51.73% | 55.48% |
| ResNet34 + SVM | 4,994 | 46.15% | 69.49% | 76.99% | 53.18% | 56.78% |
| ResNet50 + SVM | 4,994 | 48.29% | 62.66% | 59.64% | 53.18% | 55.41% |
| CLAHE + SVM | 4,994 | 46.64% | 65.86% | 72.40% | 48.96% | 52.36% |
| Affine augmentation + SVM | 4,994 | 49.84% | 65.15% | 71.08% | 53.31% | 55.69% |
| CLAHE and affine augmentation + SVM | 4,994 | 48.45% | 67.64% | 75.42% | 51.99% | 55.47% |
| Third + final block fusion + SVM | 4,994 | 56.71% | 75.11% | 81.56% | 62.98% | 68.23% |
| Frozen backbone + softmax head | 4,994 | — | 58.32% | 44.68% | 52.39% | 46.15% |
| 25% group budget + SVM | 1,266 | 38.59% | 57.25% | 62.25% | 37.85% | 39.64% |
| 50% group budget + SVM | 2,478 | 48.04% | 58.82% | 65.19% | 40.51% | 42.42% |
| 75% group budget + SVM | 3,710 | 39.53% | 67.99% | 77.09% | 47.75% | 52.30% |

Baseline feature extraction, including image decoding and preprocessing, took 22.7 s for resnet18, 32.3 s for resnet34, 44.8 s for resnet50 on the NVIDIA GeForce RTX 3050 4GB Laptop GPU.

### Class support and selected model performance

| Class | Original | Retained | Train | Holdout | Demo precision | Demo recall | Demo F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NonDemented | 3,200 | 3,200 | 2,477 | 723 | 76.64% | 85.75% | 80.94% |
| VeryMildDemented | 2,240 | 2,240 | 1,743 | 497 | 70.85% | 63.58% | 67.02% |
| MildDemented | 896 | 896 | 724 | 172 | 78.77% | 66.86% | 72.33% |
| ModerateDemented | 64 | 64 | 50 | 14 | 100.00% | 35.71% | 52.63% |

### Selected model confusion matrix

| Actual ↓ / predicted → | Non | Very mild | Mild | Moderate |
| --- | ---: | ---: | ---: | ---: |
| NonDemented | 620 | 90 | 13 | 0 |
| VeryMildDemented | 167 | 316 | 14 | 0 |
| MildDemented | 22 | 35 | 115 | 0 |
| ModerateDemented | 0 | 5 | 4 | 5 |

## Interpretation and limitations

By training CV, the architecture comparison selected ResNet18 + SVM (50.38% CV macro F1). Relative to its 55.48% holdout macro F1, the preprocessing and fusion differences were CLAHE + SVM -3.12 pp, Affine augmentation + SVM +0.21 pp, CLAHE and affine augmentation + SVM -0.02 pp, Third + final block fusion + SVM +12.75 pp. The softmax head reached 46.15% macro F1, a difference of -9.33 pp relative to that SVM baseline. The 25%, 50% and 75% target budgets respectively used 1,266 images (39.64% macro F1), 2,478 images (42.42% macro F1), 3,710 images (52.30% macro F1). The largest descriptive holdout macro F1 across the tested conditions was 68.23% for Third + final block fusion + SVM. Deployment selection used CV and yielded Third + final block fusion + SVM.

The demo detected 5 of 14 moderate-dementia holdout slices. Small changes to that count can materially affect class recall and macro averages. The holdout kept the detected duplicate clusters together. The duplicate rule can miss different slices of the same patient, and it can also link unrelated slices with visually similar hashes. Research on 2D MRI splitting shows why this matters [2]. A single holdout and one realization of the training budgets provide descriptive comparisons. Patient-level uncertainty, cohort-independent performance and clinical decision-making remain unmeasured. The study's contribution is the controlled, reproducible comparison under a specified split and tuning protocol. Hybrid CNN–SVM MRI classification has prior precedent [4].

## Verification and deliverables

The archive comparison verified 6,400 labeled image matches. The results audit verified disjoint hash and duplicate groups, identical holdout paths across comparisons and consistent prediction counts. The [project README](README.md) covers setup, tests, training and local app launch. The [research paper draft](research-paper.md) records the same experiment in manuscript form.

## References

1. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016. [Paper](https://doi.org/10.1109/CVPR.2016.90)
2. Yagis E, et al. Effect of data leakage in brain MRI classification using 2D convolutional neural networks. Scientific Reports, 2021. [Paper](https://doi.org/10.1038/s41598-021-01681-w)
3. Santhoshkumar V, Lanitha B. Patient-level and duplicate-image data leakage inflate reported accuracy in OASIS and KAAD MRI benchmarks. Scientific Reports, 2026. [Paper](https://doi.org/10.1038/s41598-026-77108-1)
4. Deep and hybrid learning of MRI diagnosis for early detection of the progression stages in Alzheimer’s disease. [Paper](https://doi.org/10.1080/09540091.2022.2123450)

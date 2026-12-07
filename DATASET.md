# Dataset provenance and rights

The benchmark is the four-class, 2D JPEG Alzheimer MRI collection attributed to Kaggle uploader Sarvesh Dubey (`tourist55`), dataset ID 457093, version 1. The original download endpoint returned HTTP 403 on 7 December 2026. The run used the `psraju2024` Kaggle re-upload. Its 6,400 JPEGs matched all 6,400 labeled images in an independent GitHub copy by the pair (folder class, SHA-256 of file bytes). The GitHub repository also preserves a historical snapshot of the original Kaggle dataset page. The comparison establishes agreement between the two accessible copies. Direct comparison with a fresh archive from the original listing remains unavailable. [Original listing](https://www.kaggle.com/datasets/tourist55/alzheimers-dataset-4-class-of-images) · [Used re-upload](https://www.kaggle.com/datasets/psraju2024/alzheimers-dataset-4-class-of-images) · [Archived listing metadata and comparison copy](https://github.com/ish-097/Classification-of-Alzheimer-s-using-CNN-and-RNN/blob/main/alzheimers-dataset-4-class-of-images)

| Folder label | JPEGs in each archive |
| --- | ---: |
| NonDemented | 3,200 |
| VeryMildDemented | 2,240 |
| MildDemented | 896 |
| ModerateDemented | 64 |

The local archive inspection found 6,400 grayscale JPEGs, all 176 × 208 pixels. Pillow detected no EXIF records.

The historical Kaggle metadata distinguishes the database under the Open Database License 1.0 from image contents credited to the original authors. The image files remain outside the deliverable. The project treats the archive classification labels as benchmark labels. [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) · [Independent citation of the dataset license](https://pmc.ncbi.nlm.nih.gov/articles/PMC11623002/)

The archived listing gives a short description and no documented source cohort. Published provenance work links the counts and slice composition to OASIS-1. The downloaded archive contains JPEGs in class directories and no patient mapping. Filename numbers are insufficient to verify subject identity. Multiple slices from one patient can enter different folds even when exact and perceptual duplicate groups are disjoint. The study is a duplicate-aware image-level experiment. [Provenance analysis](https://www.nature.com/articles/s41598-026-77108-1) · [Published description of missing patient linkage](https://pmc.ncbi.nlm.nih.gov/articles/PMC11975380/)

## Archive fingerprints

| Archive | SHA-256 |
| --- | --- |
| Re-upload used for training | `e194afe3deaef87a1ac8a09805231d872d77ec4f71b9ff239ddd091c31984633` |
| GitHub comparison copy | `a4a45d0083d46d1c12f00feb914483d99e0b84da83e32a51aad96dd754f74db0` |

`python compare_archives.py reupload.zip metadata-mirror.zip` checks the labeled image multiset. To evaluate with patient grouping, supply a verified `path,patient_id` CSV covering every readable image. Paths must be relative to the dataset root and use forward slashes. The pipeline merges duplicate clusters and patient membership before assigning folds.

## Similarity threshold audit

Difference hash distance alone connected all 6,400 slices. With a secondary foreground pixel difference rule, a cutoff of 3 produced no links. The project selected 8 before reviewing any benchmark results. It grouped substantially more slices while maintaining 15 groups that contained moderate-dementia images. These counts describe similarity groups and cannot identify patients.

| Foreground mean absolute difference cutoff | Similarity links | Groups | Largest group | Groups containing moderate-dementia slices |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 0 | 6,400 | 1 | 64 |
| 6 | 316 | 6,084 | 14 | 60 |
| 7 | 2,451 | 3,949 | 30 | 43 |
| 8 | 4,693 | 1,707 | 32 | 15 |
| 9 | 5,420 | 997 | 32 | 6 |

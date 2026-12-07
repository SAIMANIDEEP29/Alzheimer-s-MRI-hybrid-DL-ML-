# Development of a Hybrid Deep Learning and Machine Learning Model for Alzheimer's MRI Classification

B.Tech research project on four-class classification of 2D MRI slices. Frozen, ImageNet-pretrained ResNet18, ResNet34 and ResNet50 produce feature vectors for a tuned SVM. The same project also evaluates a frozen CNN with a trainable linear softmax head. Dataset-label predictions are for an academic demonstration.

## Run the Streamlit demo

From the original Codex workspace, use the environment already installed for this project.

```powershell
& .\work\.venv\Scripts\python.exe -m streamlit run .\outputs\alzheimers-mri\app.py --server.address localhost
```

Use Python 3.12 in an isolated environment. Install the packages below from this directory. The supplied demo model uses CPU inference and runs without the original images or a weight download.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m streamlit run app.py --server.address localhost
```

Open the local URL printed by Streamlit. Upload a de-identified 2D JPEG or PNG benchmark slice. Only load joblib files from trusted sources.

## Reproduce training

The exact archive and license evidence are documented in [DATASET.md](DATASET.md). Unzip the benchmark into a local directory. The training command searches for images immediately inside the four named class directories at any folder depth. For GPU training, install the CUDA 12.4 build using the PyTorch index `https://download.pytorch.org/whl/cu124` in place of the CPU index. This run uses a 4 GB RTX 3050, Python 3.12, PyTorch 2.6 and batch size 32. Smaller batches reduce VRAM usage. A fresh output directory preserves existing runs.

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe train.py --data PATH_TO_EXTRACTED_DATASET --out reproduced --source psraju2024/alzheimers-dataset-4-class-of-images --archive-sha256 e194afe3deaef87a1ac8a09805231d872d77ec4f71b9ff239ddd091c31984633 --device cuda --batch-size 32 --jobs 3
```

Use `--device cpu` when CUDA is unavailable. The command downloads the official TorchVision ImageNet V1 weights on first use. To use pre-downloaded weights with the same official filenames, pass `--checkpoints PATH_TO_WEIGHTS`. To group known subjects, supply `--patient-csv PATH_TO_VERIFIED_MAPPING`.

## Experiment design

- **Split.** Decode and hash the images. Collapse exact grayscale-pixel duplicates when no patient map is supplied. Exclude perceptual clusters containing exact pixel matches with conflicting labels. Link two images when their 64-bit difference hashes are within Hamming distance four and the mean absolute difference over foreground pixels is at most 8 on 0–255 grayscale thumbnails (32 × 32). Foreground is any thumbnail pixel above 8 in either image. The second check limits links caused by coarse hash similarity alone. Use connected components as split groups. Use a held-out fold from stratified five-fold grouping and three inner grouped folds. The split seed search uses label coverage only. Record all assignments and group labels in the manifest.
- **Preprocessing.** Convert to grayscale, resize to 224 × 224 with bilinear interpolation, replicate to three channels and apply ImageNet normalization. The CLAHE condition uses a clip limit of 2 and an 8 × 8 tile grid. The affine condition adds one deterministic variant per training image using small rotation, translation and scale changes. Each CV fold trains on variants of its own training samples and scores clean originals from its validation groups.
- **Hybrid models.** Pool the last ResNet block, or concatenate pooled third and last blocks for fusion. Standardize each feature using fold training data only. Select among four class-weighted linear or RBF SVM settings by mean CV macro F1, then refit on the outer training partition.
- **Comparisons.** Evaluate the three backbone baselines. Use the best baseline by CV for contrast, affine augmentation, combined preprocessing, fusion, a class-weighted linear softmax head and data efficiency. The softmax head uses AdamW and fixed 25 epochs. Data budgets use nested training-group selections with per-class sampling, and tune SVM parameters inside each budget when two grouped folds cover all four classes. They share the backbone selected using the full training set, so the budget experiment measures classifier fit with that fixed backbone.
- **Evaluation.** Use the same holdout throughout. The app's SVM configuration is selected by CV macro F1. Report accuracy, macro precision, macro recall, macro F1, per-class support and confusion matrices. Group-disjoint images can still contain different slices of the same patient.

## Run artifacts

`results/run.json` records the environment, source and partition sizes. `environment-actual.txt` records the exact installed package versions. `audit.json` records input counts and exclusions. `manifest.csv` records image hashes, groups and fold assignments. `metrics.json` and the per-condition prediction CSVs are the evaluation record. The joblib models contain fitted scalers and SVMs. `softmax-head.pt` contains the trained linear head. Streamlit uses `demo.joblib` with `demo-backbone.pt` and the preprocessing in this project.

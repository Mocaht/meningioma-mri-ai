# Brain MRI Preprocessing & Tumor Segmentation

[🇹🇷 Türkçe](README.tr.md)

A **4-stage preprocessing pipeline** and **MONAI Attention U-Net** based tumor segmentation for brain MRI scans.

> For research and educational purposes only. Not intended for clinical use. This repository contains **no patient data or model weights**.

## Overview

```
DICOM or NIfTI  →  Preprocessing  →  Attention U-Net  →  Segmentation mask (.nii.gz)
```

### Preprocessing (`preprocessing.py`)

Inference adaptation of the training pipeline used in Colab:

| Step | Operation |
|------|-----------|
| 1 | DICOM → NIfTI (SimpleITK) |
| 2 | 1 mm isotropic resample + center crop/pad → 240×240×155 |
| 3 | T1ce / T2-FLAIR / T2 → T1 rigid registration, then SRI24 atlas registration (ANTs) |
| 4 | Skull stripping with antspynet |

Output is written in BraTS naming convention: `{case_id}-t1c.nii.gz`, `-t1n`, `-t2f`, `-t2w`.

If NIfTI input is provided, preprocessing is skipped (files are passed directly to the model).

### Segmentation model (`brats_model.py`)

- **Architecture:** MONAI `AttentionUnet` (2D slice-wise, multi-modal)
- **Input:** 4 modalities × 5 context slices = **20 channels**
- **Output:** 4 classes (background + NCR + ED + ET)
- **Inference:** Batch slice inference, small component filtering, volume calculation (mm³ / cm³)

## Installation

```powershell
cd meningioma-mri-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Note:** `antspynet` / `tensorflow` download the SRI24 template and skull-strip weights on first run. Preprocessing may take several minutes per case on CPU.

## Model weights

`.pth` files are **not included** in this repo (GitHub size limits). Place your trained checkpoint in the project root:

```
meningioma-mri-ai/
  best_epoch.pth          ← here
  preprocessing.py
  brats_model.py
  ...
```

You can later add a download link via GitHub Releases or Hugging Face.

## Usage

### Full pipeline (preprocessing + segmentation)

```powershell
python run_pipeline.py C:\path\to\dicom_folder --checkpoint best_epoch.pth
```

### Preprocessing only (Python)

```python
from preprocessing import run_preprocessing

result = run_preprocessing(
    raw_dir="path/to/dicom",
    out_dir="./preprocessed/case001",
    case_id="case001",
)
print(result["folder"])   # folder with BraTS-named NIfTI files
```

### Segmentation only (with preprocessed BraTS NIfTI)

```python
from brats_model import run_inference

result = run_inference(
    folder_path="./preprocessed/case001",
    checkpoint_path="best_epoch.pth",
    output_dir="./segmentation",
)
print(result["output_path"])
print(result["volumes"])
```

## Project structure

```
meningioma-mri-ai/
├── preprocessing.py      # 4-stage DICOM/NIfTI preprocessing
├── brats_model.py        # Attention U-Net definition + inference
├── run_pipeline.py       # Example CLI
├── requirements.txt
├── .gitignore
├── README.md             # English (this file)
└── README.tr.md          # Turkish
```

## Dependencies

| Package | Role |
|---------|------|
| MONAI + PyTorch | Attention U-Net, transforms |
| SimpleITK, nibabel, pydicom | Medical image I/O |
| ANTsPy, antspynet | Registration and skull stripping |

## Publishing to GitHub

```powershell
cd meningioma-mri-ai
git init
git add .
git commit -m "Add MRI preprocessing pipeline and Attention U-Net segmentation"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/meningioma-mri-ai.git
git push -u origin main
```

Create an **empty repo** on GitHub first (do not initialize with a README).

## Disclaimer

This software is not a medical device. It must not be used for diagnosis or treatment decisions. Real patient data must never be added to this repository.

## License

Author: [Add your name]. Consider adding a `LICENSE` file (e.g. MIT) to specify terms of use.

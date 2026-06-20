"""
Example CLI: DICOM or NIfTI input -> preprocessing -> Attention U-Net segmentation.

Usage:
  python run_pipeline.py path/to/dicom_folder --checkpoint best_epoch.pth

Model weights are NOT included in this repo. Place your .pth file locally or
download from the link in README.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from brats_model import run_inference
from preprocessing import run_preprocessing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MRI preprocessing + meningioma/brain tumor segmentation"
    )
    parser.add_argument(
        "input_dir",
        help="Folder with DICOM series or BraTS-format NIfTI files",
    )
    parser.add_argument(
        "--checkpoint",
        default="best_epoch.pth",
        help="Path to trained Attention U-Net checkpoint (.pth)",
    )
    parser.add_argument(
        "--case-id",
        default=None,
        help="Case identifier for output filenames (default: input folder name)",
    )
    parser.add_argument(
        "--work-dir",
        default="./outputs",
        help="Directory for preprocessed data and segmentation mask",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input folder not found: {input_dir}")

    case_id = args.case_id or input_dir.name
    work_dir = Path(args.work_dir).resolve()
    preprocessed_dir = work_dir / "preprocessed" / case_id
    segmentation_dir = work_dir / "segmentation"

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise SystemExit(
            f"Checkpoint not found: {checkpoint}\n"
            "Download model weights (see README.md) and pass --checkpoint."
        )

    print(f"[1/2] Preprocessing: {input_dir}")
    prep = run_preprocessing(
        raw_dir=str(input_dir),
        out_dir=str(preprocessed_dir),
        case_id=case_id,
    )
    print(f"      -> {prep['folder']}")

    print(f"[2/2] Segmentation (Attention U-Net)")
    result = run_inference(
        folder_path=prep["folder"],
        checkpoint_path=str(checkpoint),
        output_dir=str(segmentation_dir),
    )

    print(f"      Mask: {result['output_path']}")
    print("      Volumes (cm³):")
    for name, vol in result["volumes"].items():
        print(f"        {name}: {vol['cm3']}")


if __name__ == "__main__":
    main()

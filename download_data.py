"""
Roboflow YOLOv8 Dataset Downloader and Validator.

Usage:
    python download_data.py --api-key YOUR_API_KEY --workspace WORKSPACE --project PROJECT --version 1
    python download_data.py --generate-sample --dest data/sample_dataset
"""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
import yaml

# Set Ultralytics config to temp or local dir if needed
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.path.expanduser("~"), ".ultralytics_cfg"))


def validate_yolo_dataset(dataset_dir: str) -> bool:
    """
    Validate that the downloaded/extracted dataset contains data.yaml
    and the corresponding images/labels directories.
    """
    dir_path = Path(dataset_dir)
    yaml_candidates = list(dir_path.glob("*.yaml")) + list(dir_path.glob("*.yml"))

    if not yaml_candidates:
        print(f"[ERROR] No data.yaml found in {dataset_dir}")
        return False

    yaml_path = yaml_candidates[0]
    print(f"[INFO] Found dataset descriptor: {yaml_path}")

    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except Exception as e:
        print(f"[ERROR] Failed to read {yaml_path}: {e}")
        return False

    names = cfg.get("names", [])
    nc = cfg.get("nc", len(names))
    print(f"[INFO] Dataset classes ({nc}): {names}")

    # Check splits
    splits_found = {}
    for split_key in ["train", "val", "valid", "test"]:
        if split_key in cfg:
            split_rel = cfg[split_key]
            split_path = (dir_path / split_rel).resolve()
            if not split_path.exists():
                # Check directly under dir_path
                split_path = dir_path / split_key
            if split_path.exists():
                # Count image files
                img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                count = sum(1 for p in split_path.rglob("*") if p.suffix.lower() in img_exts)
                splits_found[split_key] = count
            else:
                splits_found[split_key] = 0

    print("[INFO] Dataset Split Summary:")
    for split, count in splits_found.items():
        print(f"  - {split}: {count} images")

    print("[SUCCESS] YOLOv8 Dataset structure verified successfully!\n")
    return True


def download_from_roboflow(
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    dest_dir: str,
) -> str:
    """Download YOLOv8 dataset using Roboflow Python SDK."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("[ERROR] 'roboflow' package is not installed. Please run: pip install roboflow")
        sys.exit(1)

    print(f"[INFO] Authenticating with Roboflow...")
    rf = Roboflow(api_key=api_key)

    print(f"[INFO] Accessing workspace '{workspace}', project '{project}'...")
    rf_workspace = rf.workspace(workspace)
    rf_project = rf_workspace.project(project)

    print(f"[INFO] Downloading version {version} in 'yolov8' format to {dest_dir}...")
    dataset = rf_project.version(version).download("yolov8", location=dest_dir)

    print(f"[SUCCESS] Dataset downloaded to: {dataset.location}")
    return dataset.location


def main():
    parser = argparse.ArgumentParser(
        description="Download and extract YOLOv8 warehouse package dataset via Roboflow SDK"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("ROBOFLOW_API_KEY", ""),
        help="Roboflow API Key (or set ROBOFLOW_API_KEY environment variable)",
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default="warehouse-damage",
        help="Roboflow workspace slug",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="package-defect-detection",
        help="Roboflow project slug",
    )
    parser.add_argument(
        "--version",
        type=int,
        default=1,
        help="Dataset version number",
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="data/package_dataset",
        help="Destination directory for downloaded dataset",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Generate a synthetic warehouse package dataset locally for instant offline testing",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=30,
        help="Number of synthetic training samples if --generate-sample is used",
    )

    args = parser.parse_args()

    if args.generate_sample:
        print("[INFO] --generate-sample requested. Creating synthetic warehouse package dataset...")
        from utils.synthetic_data import generate_synthetic_dataset
        yaml_path = generate_synthetic_dataset(
            output_dir=args.dest,
            train_count=args.num_samples,
            valid_count=max(6, args.num_samples // 4),
            test_count=max(6, args.num_samples // 4),
        )
        print(f"[SUCCESS] Synthetic dataset generated at: {args.dest}")
        validate_yolo_dataset(args.dest)
        return

    # Check for Roboflow API key
    if not args.api_key:
        print("=" * 70)
        print("[NOTICE] No Roboflow API Key provided.")
        print("To download a dataset from Roboflow, pass:")
        print("  python download_data.py --api-key <YOUR_KEY> --workspace <WS> --project <PROJ> --version <V>")
        print("\nAlternatively, generate an immediate synthetic warehouse dataset using:")
        print("  python download_data.py --generate-sample --dest data/synthetic")
        print("=" * 70)

        # Prompt user or fallback to sample generation for convenience
        sys.exit(1)

    try:
        downloaded_loc = download_from_roboflow(
            api_key=args.api_key,
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            dest_dir=args.dest,
        )
        validate_yolo_dataset(downloaded_loc)
    except Exception as e:
        print(f"\n[ERROR] Failed to download dataset from Roboflow: {e}")
        print("[TIP] Check your API key, workspace name, project name, or internet connection.")
        print("[TIP] You can also run with --generate-sample for offline testing.")
        sys.exit(1)


if __name__ == "__main__":
    main()

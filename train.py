"""
YOLOv8 Warehouse Package & Damage Detection Training Engine.

Trains YOLOv8s (or specified YOLO variant) with warehouse-specific augmentations:
- HSV shifts (overhead lighting variance and industrial spotlight glare)
- Rotation and horizontal flip (conveyor belt orientation invariance)
- Mosaic and early stopping
- Saves training curves, confusion matrix, PR curves, and best.pt weights.
"""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Any

# Ensure YOLO config directory does not fail on Windows permission boundaries
temp_yolo_dir = os.path.join(os.environ.get("TEMP", "C:/tmp"), "Ultralytics")
os.environ.setdefault("YOLO_CONFIG_DIR", temp_yolo_dir)

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] Ultralytics is not installed. Run: pip install ultralytics")
    sys.exit(1)


def get_default_data_yaml() -> str:
    """Find the first available data.yaml in data/ directories."""
    candidates = [
        "data/package_dataset/data.yaml",
        "data/synthetic/data.yaml",
        "data/offline_test/data.yaml",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "data/synthetic/data.yaml"


def train_package_detector(
    data_yaml: str,
    model_name: str = "yolov8s.pt",
    epochs: int = 50,
    batch_size: int = 16,
    img_size: int = 640,
    patience: int = 15,
    device: str = "",
    project: str = "runs/train",
    name: str = "package_damage_v8s",
    seed: int = 42,
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Train YOLOv8 with warehouse-tailored augmentations and early stopping.
    """
    data_path = Path(data_yaml).resolve()
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration file not found at: {data_yaml}.\n"
            f"Please run 'python download_data.py --generate-sample' first."
        )

    print("=" * 75)
    print("      WAREHOUSE PACKAGE DETECTION & DAMAGE ASSESSMENT - TRAINING")
    print("=" * 75)
    print(f"[*] Base Architecture : {model_name}")
    print(f"[*] Dataset Config    : {data_path}")
    print(f"[*] Training Epochs   : {epochs}")
    print(f"[*] Batch Size        : {batch_size}")
    print(f"[*] Image Resolution : {img_size}x{img_size}")
    print(f"[*] Early Stop Patience: {patience} epochs")
    print(f"[*] Target Directory  : {project}/{name}")
    print("-" * 75)
    print("[*] Warehouse Augmentations:")
    print("    - HSV-V (Brightness shifts) : 0.40  (simulates overhead spotlight/shadow variance)")
    print("    - HSV-S (Saturation shifts) : 0.50  (simulates sodium vapor vs cool LED lighting)")
    print("    - Rotation (degrees)        : 15.0  (simulates skewed conveyor orientation)")
    print("    - Horizontal Flip (fliplr)  : 0.50  (simulates bi-directional conveyor flow)")
    print("    - Mosaic Augmentation       : 1.00  (scale and multi-package density variance)")
    print("=" * 75)

    # Initialize model
    model = YOLO(model_name)

    # Train model
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        patience=patience,
        device=device if device else None,
        project=project,
        name=name,
        seed=seed,
        resume=resume,
        exist_ok=True,
        # Warehouse-specific augmentations
        hsv_h=0.015,       # subtle hue shift
        hsv_s=0.5,         # saturation shifts for warehouse lighting
        hsv_v=0.4,         # brightness shifts for overhead warehouse lamps
        degrees=15.0,      # conveyor angle rotation
        translate=0.1,     # camera perspective translation
        scale=0.5,         # package distance scaling
        fliplr=0.5,        # horizontal flip
        flipud=0.0,        # packages don't run upside down
        mosaic=1.0,        # mosaic augmentations
        close_mosaic=10,   # disable mosaic in final epochs for stable convergence
        save=True,
        plots=True,
        verbose=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    print("\n" + "=" * 75)
    print("                       TRAINING COMPLETE")
    print("=" * 75)
    print(f"[+] Output Directory   : {save_dir}")
    print(f"[+] Best Weights Saved : {best_weights} (Exists: {best_weights.exists()})")
    print(f"[+] Last Weights Saved : {last_weights} (Exists: {last_weights.exists()})")

    # Discover generated plot artifacts
    artifacts = [
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
    ]
    print("\n[+] Generated Diagnostic & Performance Artifacts:")
    for art in artifacts:
        p = save_dir / art
        status = "[SAVED]" if p.exists() else "[N/A]"
        print(f"    {status:<8} {art:<32} -> {p}")

    print("=" * 75)

    return {
        "save_dir": str(save_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 model for warehouse package detection & damage assessment"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=get_default_data_yaml(),
        help="Path to dataset data.yaml file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s.pt",
        help="YOLOv8 base model architecture (yolov8n.pt, yolov8s.pt, yolov8m.pt)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image resolution",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience (epochs without improvement)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Computation device ('cpu', '0', '0,1', etc.)",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/train",
        help="Save directory root project path",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="package_damage_v8s",
        help="Run identifier folder name",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic training",
    )

    args = parser.parse_args()

    # If data path doesn't exist, automatically generate synthetic dataset
    if not os.path.exists(args.data):
        print(f"[WARN] Data YAML '{args.data}' not found.")
        print("[INFO] Automatically generating a synthetic training dataset...")
        from utils.synthetic_data import generate_synthetic_dataset
        synth_dir = "data/synthetic"
        args.data = generate_synthetic_dataset(synth_dir, train_count=25, valid_count=6, test_count=6)
        print(f"[INFO] Generated synthetic dataset: {args.data}")

    train_package_detector(
        data_yaml=args.data,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        patience=args.patience,
        device=args.device,
        project=args.project,
        name=args.name,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

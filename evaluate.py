"""
YOLOv8 Model Evaluation Engine for Warehouse Package Inspection.

Runs validation/test evaluation and computes:
- mAP@50
- mAP@50-95
- Precision & Recall
- Per-class breakdown
- Inference latency breakdown in ms/frame and FPS
- Exports comprehensive JSON and CSV evaluation reports
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd

# Set Ultralytics temporary cache config
temp_yolo_dir = os.path.join(os.environ.get("TEMP", "C:/tmp"), "Ultralytics")
os.environ.setdefault("YOLO_CONFIG_DIR", temp_yolo_dir)

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] Ultralytics is not installed. Run: pip install ultralytics")
    sys.exit(1)


def find_default_weights() -> str:
    """Find the best available weights from recent training runs or fallback to default."""
    # Look for any best.pt in runs/
    runs_dir = Path("runs")
    if runs_dir.exists():
        found = list(runs_dir.rglob("best.pt"))
        if found:
            # Sort by modification time descending
            found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return str(found[0])

    candidates = [
        "runs/train/package_damage_v8s/weights/best.pt",
        "runs/detect/runs/train/package_damage_v8s/weights/best.pt",
        "yolov8s.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "yolov8s.pt"


def find_default_data() -> str:
    """Find default data.yaml."""
    candidates = [
        "data/package_dataset/data.yaml",
        "data/synthetic/data.yaml",
        "data/offline_test/data.yaml",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "data/synthetic/data.yaml"


def evaluate_model(
    weights: str,
    data_yaml: str,
    split: str = "test",
    img_size: int = 640,
    batch_size: int = 16,
    device: str = "",
    save_json_path: Optional[str] = "runs/evaluate/metrics.json",
    save_csv_path: Optional[str] = "runs/evaluate/metrics.csv",
    project: str = "runs/evaluate",
    name: str = "test_eval",
) -> Dict[str, Any]:
    """
    Run evaluation and extract mAP50, mAP50-95, Precision, Recall, and Latency.
    """
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Model weights not found at: {weights}")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Dataset YAML not found at: {data_yaml}")

    print("=" * 80)
    print("      WAREHOUSE PACKAGE DETECTION - MODEL VALIDATION & BENCHMARK")
    print("=" * 80)
    print(f"[*] Evaluation Weights : {weights}")
    print(f"[*] Dataset Config     : {data_yaml}")
    print(f"[*] Evaluation Split   : {split}")
    print(f"[*] Image Resolution   : {img_size}x{img_size}")
    print(f"[*] Device             : {device if device else 'auto'}")
    print("-" * 80)

    model = YOLO(weights)

    # Run validation
    metrics = model.val(
        data=data_yaml,
        split=split,
        imgsz=img_size,
        batch=batch_size,
        device=device if device else None,
        project=project,
        name=name,
        plots=True,
        save_json=False,
        exist_ok=True,
    )

    # Extract overall metrics
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    # F1 Score: harmonic mean of precision and recall
    f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Extract speed / latency metrics (in ms)
    speed = metrics.speed  # dictionary with 'preprocess', 'inference', 'loss', 'postprocess'
    preprocess_ms = float(speed.get("preprocess", 0.0))
    inference_ms = float(speed.get("inference", 0.0))
    postprocess_ms = float(speed.get("postprocess", 0.0))
    total_latency_ms = preprocess_ms + inference_ms + postprocess_ms
    fps = (1000.0 / total_latency_ms) if total_latency_ms > 0 else 0.0

    # Extract per-class metrics
    class_names = metrics.names
    class_metrics_list = []

    # Check if per-class mAP arrays exist
    if hasattr(metrics.box, "maps") and metrics.box.maps is not None:
        for cls_id, cls_name in class_names.items():
            cls_p = float(metrics.box.p[cls_id]) if len(metrics.box.p) > cls_id else 0.0
            cls_r = float(metrics.box.r[cls_id]) if len(metrics.box.r) > cls_id else 0.0
            cls_map50 = float(metrics.box.all_ap[cls_id][0]) if hasattr(metrics.box, "all_ap") and len(metrics.box.all_ap) > cls_id and len(metrics.box.all_ap[cls_id]) > 0 else 0.0
            cls_map = float(metrics.box.maps[cls_id]) if len(metrics.box.maps) > cls_id else 0.0

            class_metrics_list.append({
                "class_id": int(cls_id),
                "class_name": cls_name,
                "precision": round(cls_p, 4),
                "recall": round(cls_r, 4),
                "mAP50": round(cls_map50, 4),
                "mAP50_95": round(cls_map, 4),
            })

    # Prepare structured report
    eval_report = {
        "model_weights": weights,
        "dataset_yaml": data_yaml,
        "split": split,
        "overall_metrics": {
            "mAP@50": round(map50, 4),
            "mAP@50-95": round(map50_95, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1_score, 4),
        },
        "latency_profile": {
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "postprocess_ms": round(postprocess_ms, 2),
            "total_latency_ms_per_frame": round(total_latency_ms, 2),
            "throughput_fps": round(fps, 1),
        },
        "per_class_metrics": class_metrics_list,
    }

    # Print Formatted Results
    print("\n" + "=" * 80)
    print("                        EVALUATION RESULTS SUMMARY")
    print("=" * 80)
    print(f"  [+] mAP@50       : {map50:.4f}  ({map50 * 100:.2f}%)")
    print(f"  [+] mAP@50-95    : {map50_95:.4f}  ({map50_95 * 100:.2f}%)")
    print(f"  [+] Precision    : {precision:.4f}  ({precision * 100:.2f}%)")
    print(f"  [+] Recall       : {recall:.4f}  ({recall * 100:.2f}%)")
    print(f"  [+] F1 Score     : {f1_score:.4f}  ({f1_score * 100:.2f}%)")
    print("-" * 80)
    print("  [*] Latency & Throughput Benchmark:")
    print(f"      - Preprocess   : {preprocess_ms:.2f} ms")
    print(f"      - Inference    : {inference_ms:.2f} ms")
    print(f"      - Postprocess  : {postprocess_ms:.2f} ms")
    print(f"      - Total Latency: {total_latency_ms:.2f} ms/frame")
    print(f"      - Throughput   : {fps:.1f} FPS")

    if class_metrics_list:
        print("-" * 80)
        print("  [*] Per-Class Metrics Breakdown:")
        df_classes = pd.DataFrame(class_metrics_list)
        print(df_classes.to_string(index=False))

    print("=" * 80)

    # Export JSON
    if save_json_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_json_path)), exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(eval_report, f, indent=2)
        print(f"[SUCCESS] JSON report exported to: {save_json_path}")

    # Export CSV
    if save_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_csv_path)), exist_ok=True)
        # Create tabular representation
        rows = [
            {"category": "overall", "item": "mAP@50", "value": map50},
            {"category": "overall", "item": "mAP@50-95", "value": map50_95},
            {"category": "overall", "item": "precision", "value": precision},
            {"category": "overall", "item": "recall", "value": recall},
            {"category": "latency", "item": "preprocess_ms", "value": preprocess_ms},
            {"category": "latency", "item": "inference_ms", "value": inference_ms},
            {"category": "latency", "item": "postprocess_ms", "value": postprocess_ms},
            {"category": "latency", "item": "total_latency_ms", "value": total_latency_ms},
            {"category": "latency", "item": "throughput_fps", "value": fps},
        ]
        for c in class_metrics_list:
            rows.append({
                "category": f"class_{c['class_name']}",
                "item": "metrics",
                "value": f"P={c['precision']:.3f}, R={c['recall']:.3f}, mAP50={c['mAP50']:.3f}",
            })
        pd.DataFrame(rows).to_csv(save_csv_path, index=False)
        print(f"[SUCCESS] CSV report exported to: {save_csv_path}")

    return eval_report


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv8 warehouse package & damage detection model"
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=find_default_weights(),
        help="Path to trained weights file (.pt)",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=find_default_data(),
        help="Path to data.yaml dataset config",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["test", "val", "valid"],
        help="Dataset split to evaluate on",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image resolution",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Evaluation batch size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Device to run on ('cpu', '0', etc.)",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default="runs/evaluate/metrics.json",
        help="Path to save output JSON metrics report",
    )
    parser.add_argument(
        "--save-csv",
        type=str,
        default="runs/evaluate/metrics.csv",
        help="Path to save output CSV metrics report",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/evaluate",
        help="Project directory for outputs",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="test_eval",
        help="Run identifier name",
    )

    args = parser.parse_args()

    evaluate_model(
        weights=args.weights,
        data_yaml=args.data,
        split=args.split,
        img_size=args.imgsz,
        batch_size=args.batch,
        device=args.device,
        save_json_path=args.save_json,
        save_csv_path=args.save_csv,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()

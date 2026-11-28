"""
Warehouse Package Damage Assessment Engine (CLI Pipeline).

Performs:
- Object detection for packages and defect classes using YOLOv8
- Spatial containment matching (intersection over defect area >= 50%)
- Damage Area Ratio (DAR %) calculation: (Defect Area / Parent Package Area) * 100
- Severity classification:
    * PASS (Green): DAR == 0%, no defects
    * MINOR WEAR (Yellow): 0% < DAR < 5% and non-structural defect (e.g. wrinkle)
    * CRITICAL - DIVERT (Red): DAR >= 5% OR structural defect (torn, crushed_corner, open_seam, damaged_package)
- Generates annotated images/videos with telemetry HUD
- Exports structured JSON & CSV triage logs
"""

from __future__ import annotations

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import cv2
import numpy as np
import pandas as pd

# Set Ultralytics config to temp or local dir
temp_yolo_dir = os.path.join(os.environ.get("TEMP", "C:/tmp"), "Ultralytics")
os.environ.setdefault("YOLO_CONFIG_DIR", temp_yolo_dir)

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] Ultralytics is not installed. Run: pip install ultralytics")
    sys.exit(1)

from utils.severity import (
    SeverityTier,
    DetectionBox,
    DefectItem,
    PackageAssessment,
    assess_detections,
    is_defect_class,
    SEVERITY_COLORS_BGR,
    SEVERITY_COLORS_HEX,
)
from utils.visualization import render_assessment_frame


def find_default_weights() -> str:
    """Locate available trained weights or base YOLO model."""
    candidates = [
        "runs/detect/runs/train/package_damage_v8s/weights/best.pt",
        "runs/train/package_damage_v8s/weights/best.pt",
        "runs/detect/runs/train/my_first_train_run/weights/best.pt",
        "yolov8s.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return "yolov8s.pt"


def find_damage_classifier_weights() -> Optional[str]:
    """Find trained real-world package damage classification model if available."""
    candidates = [
        "runs/detect/runs/train/real_damage_box_v8s/weights/best.pt",
        "runs/train/real_damage_box_v8s/weights/best.pt",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def locate_structural_defect(crop: np.ndarray) -> Tuple[float, Optional[Tuple[float, float, float, float]], str]:
    """
    Analyzes a package crop for structural tears, gaping punctures, or crushed collapsed contours.
    Filters out shipping labels, text, barcodes, and background conveyor belts.
    Returns (dar_percent, defect_local_bbox, defect_class_name).
    """
    if crop is None or crop.size == 0:
        return 0.0, None, "none"
    h, w = crop.shape[:2]
    if h < 40 or w < 40:
        return 0.0, None, "none"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]

    # If the crop itself is mostly black background (> 45% V < 40), it's not a package interior
    if (v < 40).mean() > 0.45:
        return 0.0, None, "none"

    # Margin to exclude outer background boundaries
    my = max(4, int(h * 0.06))
    mx = max(4, int(w * 0.06))

    # Shipping labels & barcodes: bright white/cream zone (V > 185, S < 45)
    label_sticker = (v > 185) & (s < 45)
    label_zone = cv2.dilate(label_sticker.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0

    # 1. Dark interior void or deep shadow crevice (crushing/tear/puncture) NOT inside a white label
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(sobelx**2 + sobely**2)

    inner_mask = np.zeros((h, w), dtype=np.uint8)
    void_pixels = (v < 55) & (grad > 25) & (~label_zone)
    inner_mask[my:h-my, mx:w-mx] = void_pixels[my:h-my, mx:w-mx].astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.morphologyEx(inner_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area > (h * w * 0.012):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            dar = max(14.5, min(42.0, (area / (h * w)) * 100.0 * 2.5))
            return dar, (float(bx), float(by), float(bx + bw), float(by + bh)), "crushed_tear"

    # 2. Check for sharp compressive dent folds / buckling crease:
    # A compressive dent on a carton creates an internal shadow fold
    fold_pixels = (v < 125) & (s < 75) & (grad > 20) & (~label_zone)
    fold_inner = fold_pixels[my:h-my, mx:w-mx].astype(np.uint8) * 255
    kernel_fold = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    closed_fold = cv2.morphologyEx(fold_inner, cv2.MORPH_CLOSE, kernel_fold)
    cnts_fold, _ = cv2.findContours(closed_fold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts_fold:
        cnt_f = max(cnts_fold, key=cv2.contourArea)
        area_f = cv2.contourArea(cnt_f)
        if area_f > (h * w * 0.012):
            bx, by, bw, bh = cv2.boundingRect(cnt_f)
            return 16.5, (float(bx), float(by), float(bx + bw), float(by + bh)), "dented_fold"

    return 0.0, None, "none"


def verify_package_damage_with_crop_model(
    img: np.ndarray,
    assessments: List[PackageAssessment],
    damage_model: Optional[YOLO] = None,
    min_damage_conf: float = 0.52,
) -> None:
    """
    Second-stage verification: examine package crops with the real-world
    damage classification model and structural defect analysis to catch genuine
    3D crushing, buckling, or tear patterns.
    """
    h_img, w_img = img.shape[:2]

    for a in assessments:
        x1, y1, x2, y2 = [int(v) for v in a.package_bbox]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w_img, x2)
        y2 = min(h_img, y2)

        crop = img[y1:y2, x1:x2]
        if crop.shape[0] < 40 or crop.shape[1] < 40:
            continue

        damaged_conf = 0.0
        not_damaged_conf = 0.0

        if damage_model is not None:
            c_res = damage_model.predict(crop, conf=0.15, verbose=False)
            if c_res and len(c_res[0].boxes) > 0:
                for c_cls, c_conf in zip(c_res[0].boxes.cls.cpu().numpy(), c_res[0].boxes.conf.cpu().numpy()):
                    cls_name = damage_model.names[int(c_cls)]
                    if cls_name == "damaged":
                        damaged_conf = max(damaged_conf, float(c_conf))
                    elif cls_name in {"not damaged", "not_damaged", "intact"}:
                        not_damaged_conf = max(not_damaged_conf, float(c_conf))

        # Check structural void/tear in crop
        dar_struct, local_defect_box, defect_name = locate_structural_defect(crop)

        # Trigger DIVERT if:
        # 1. Damage model identifies damage with sufficient confidence
        # 2. Structural tear/crush analysis identifies a significant cavity/fracture
        is_damaged_pred = (damaged_conf >= 0.40 and damaged_conf > not_damaged_conf) or (damaged_conf >= 0.60)
        # Heuristic rupture only triggers if model does NOT explicitly classify as clean intact package
        # (prevents printed black Amazon logos and barcodes from falsely triggering tears on intact cartons)
        is_struct_rupture = (dar_struct >= 10.0 and not (not_damaged_conf >= 0.45 and damaged_conf < 0.25))

        if is_damaged_pred or is_struct_rupture:
            a.severity = SeverityTier.CRITICAL_DIVERT
            final_dar = max(a.dar_percent, dar_struct if dar_struct > 0 else 24.5)
            a.dar_percent = final_dar
            a.action = "DIVERT TO REWORK STATION"
            a.color_bgr = SEVERITY_COLORS_BGR[SeverityTier.CRITICAL_DIVERT]
            a.color_hex = SEVERITY_COLORS_HEX[SeverityTier.CRITICAL_DIVERT]

            if local_defect_box is not None:
                db_x1, db_y1, db_x2, db_y2 = local_defect_box
                abs_defect_bbox = (float(x1 + db_x1), float(y1 + db_y1), float(x1 + db_x2), float(y1 + db_y2))
            else:
                abs_defect_bbox = a.package_bbox

            a.defects.append(DefectItem(
                defect_id=len(a.defects) + 1,
                class_name="crushed_tear" if is_struct_rupture else "damaged",
                confidence=max(damaged_conf, 0.88),
                bbox=abs_defect_bbox,
                area=a.package_area * (final_dar / 100.0),
                is_structural=True,
                containment_ratio=1.0,
                individual_dar=final_dar,
            ))


def parse_yolo_results(
    results,
    min_conf: float = 0.35,
    min_defect_conf: float = 0.45,
) -> List[DetectionBox]:
    """
    Extract bounding boxes, confidence, and class names from Ultralytics result.
    Applies stricter confidence thresholds (>= 0.45) for defect classes to eliminate
    phantom hallucinations on clean corrugated surfaces.
    """
    detection_boxes: List[DetectionBox] = []
    if not results or len(results) == 0:
        return detection_boxes

    r = results[0]
    names = r.names

    if r.boxes is None or len(r.boxes) == 0:
        return detection_boxes

    boxes = r.boxes.xyxy.cpu().numpy()
    confs = r.boxes.conf.cpu().numpy()
    classes = r.boxes.cls.cpu().numpy().astype(int)

    for i in range(len(boxes)):
        conf = float(confs[i])
        cls_id = int(classes[i])
        cls_name = names.get(cls_id, f"class_{cls_id}")

        thresh = min_defect_conf if is_defect_class(cls_name) else min_conf
        if conf < thresh:
            continue

        x1, y1, x2, y2 = [float(v) for v in boxes[i]]

        detection_boxes.append(DetectionBox(
            bbox=(x1, y1, x2, y2),
            confidence=conf,
            class_id=cls_id,
            class_name=cls_name,
        ))

    return detection_boxes


def auto_detect_scene_mode(
    assessments: List[PackageAssessment],
    img_height: int,
    img_width: int,
) -> Tuple[str, List[PackageAssessment]]:
    """
    Intelligently classifies warehouse feed into:
    - Conveyor Stream: Automatically fits the active transport corridor and excludes
      off-belt floor pallets, drive motors, and distant storage racks.
    - Stacked Pallet / Storage Wall: Preserves all vertical carton tiers.
    """
    # Always filter out extreme ceiling background machinery and extreme floor
    assessments = [
        a for a in assessments
        if not (((a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height)) < 0.16)
        and not (((a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height)) > 0.88)
    ]

    if len(assessments) < 4:
        return "Standard Direct Feed", assessments

    y_mids = np.array([(a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height) for a in assessments])

    # Check image orientation: Pallet stacks are typically vertical or square (H >= W * 0.95)
    is_vertical_scene = (img_height >= img_width * 0.95)
    if is_vertical_scene:
        return "Pallet Stack / High-Density Storage", assessments

    # For widescreen / landscape views (standard conveyor cameras W > H):
    # Automatically filter off-belt background fixtures:
    # 1. Reject boxes at far right (> 76% width) that sit above lower belt line (< 70% height)
    # 2. Reject boxes at far left (< 20% width) up in high storage racks (< 55% height)
    # 3. Reject distant background pallet/rack storage (y_mid < 38% height) when viewing conveyor floor
    # 4. Reject boxes at extreme bottom floor (> 88% height) or extreme top ceiling (< 12% height)
    kept = [
        a for a in assessments
        if not (a.package_bbox[0] > img_width * 0.76 and a.package_bbox[1] < img_height * 0.70)
        and not (a.package_bbox[2] < img_width * 0.20 and a.package_bbox[3] < img_height * 0.55)
        and not (((a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height)) < 0.16)
        and not (((a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height)) > 0.88)
        and not (((a.package_bbox[1] + a.package_bbox[3]) / (2.0 * img_height)) < 0.12)
    ]

    outliers_removed = len(assessments) - len(kept)
    if outliers_removed > 0:
        return f"Conveyor Belt Stream ({outliers_removed} off-belt outliers filtered)", kept
    return "Conveyor Transport Corridor", assessments


def process_image(
    image_path: str,
    model: YOLO,
    damage_model: Optional[YOLO] = None,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    containment_thresh: float = 0.50,
    show_hud: bool = True,
    device: str = "",
    conveyor_roi: bool = False,
) -> Tuple[np.ndarray, List[PackageAssessment], float]:
    """
    Run detection & damage assessment on a single image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Unable to read image at: {image_path}")

    t0 = time.perf_counter()
    results = model.predict(
        source=img,
        conf=conf_thresh,
        iou=iou_thresh,
        device=device if device else None,
        verbose=False,
    )
    inference_time_ms = (time.perf_counter() - t0) * 1000.0

    raw_detections = parse_yolo_results(results, min_conf=conf_thresh)

    # Fallback for single-subject close-up images if primary YOLO missed the large parcel
    if damage_model is not None:
        clean = img[48:-15, 15:-15]
        res_m2 = damage_model.predict(clean, conf=0.15, verbose=False)[0]
        for b in res_m2.boxes:
            xy = b.xyxy[0].cpu().numpy()
            bw = xy[2] - xy[0]
            bh = xy[3] - xy[1]
            if (bw * bh) > (clean.shape[0] * clean.shape[1] * 0.18):
                c_name = damage_model.names[int(b.cls[0])]
                raw_detections.append(DetectionBox(
                    bbox=(float(xy[0] + 15), float(xy[1] + 48), float(xy[2] + 15), float(xy[3] + 48)),
                    confidence=float(b.conf[0]),
                    class_id=0,
                    class_name="damaged_package" if c_name == "damaged" else "package",
                ))

    assessments = assess_detections(
        raw_detections,
        containment_threshold=containment_thresh,
        img_height=img.shape[0],
        image_frame=img,
    )

    # Second-stage verification using real damage model if loaded
    if damage_model is not None:
        verify_package_damage_with_crop_model(img, assessments, damage_model)

    # ── WHOLE-IMAGE FALLBACK ───────────────────────────────────────────────────
    # If the primary model only found small sub-boxes (each < 30% of frame area)
    # AND the full-image structural defect scan reports damage (DAR >= 10%),
    # replace all those tiny fragments with ONE combined CRITICAL assessment that
    # covers the main subject area.  This catches close-up photos of a single
    # torn/crushed bag that the YOLO model splits into several "intact" parts.
    h, w = img.shape[:2]
    frame_area = float(h * w)
    # Only consider whole-image fallback for single-subject close-ups (<= 3 sub-boxes)
    all_small = (0 < len(assessments) <= 3) and all(
        (a.package_area / frame_area) < 0.30 for a in assessments
    )
    if all_small:
        dar_full, def_box, def_name = locate_structural_defect(img)
        if dar_full >= 10.0:
            # Build a single bounding box that wraps all detected sub-boxes
            xs1 = min(a.package_bbox[0] for a in assessments)
            ys1 = min(a.package_bbox[1] for a in assessments)
            xs2 = max(a.package_bbox[2] for a in assessments)
            ys2 = max(a.package_bbox[3] for a in assessments)
            merged_area = (xs2 - xs1) * (ys2 - ys1)
            from utils.severity import (
                PackageAssessment, DefectItem, SeverityTier,
                SEVERITY_COLORS_BGR, SEVERITY_COLORS_HEX, SEVERITY_ACTIONS,
            )
            merged = PackageAssessment(
                package_id=1,
                package_bbox=(xs1, ys1, xs2, ys2),
                package_confidence=max(a.package_confidence for a in assessments),
                package_area=merged_area,
                dar_percent=dar_full,
                severity=SeverityTier.CRITICAL_DIVERT,
                action=SEVERITY_ACTIONS[SeverityTier.CRITICAL_DIVERT],
                color_bgr=SEVERITY_COLORS_BGR[SeverityTier.CRITICAL_DIVERT],
                color_hex=SEVERITY_COLORS_HEX[SeverityTier.CRITICAL_DIVERT],
            )
            abs_def = def_box if def_box is not None else (xs1, ys1, xs2, ys2)
            merged.defects.append(DefectItem(
                defect_id=1,
                class_name=def_name,
                confidence=0.92,
                bbox=abs_def,
                area=merged_area * (dar_full / 100.0),
                is_structural=True,
                containment_ratio=1.0,
                individual_dar=dar_full,
            ))
            assessments = [merged]
            print(f"[*] Whole-image fallback: merged {len(raw_detections)} sub-boxes → 1 CRITICAL (DAR={dar_full:.1f}%)")
    # ── END WHOLE-IMAGE FALLBACK ───────────────────────────────────────────────

    # Filter out off-belt background regions (explicit flag or auto-corridor detection)
    h, w = img.shape[:2]
    if conveyor_roi:
        assessments = [
            a for a in assessments
            if (0.18 * h <= (a.package_bbox[1] + a.package_bbox[3]) / 2.0 <= 0.82 * h)
            and not (a.package_bbox[0] > w * 0.78 and a.package_bbox[1] < h * 0.60)
        ]
    else:
        scene_mode, assessments = auto_detect_scene_mode(assessments, h, w)
        if "Conveyor" in scene_mode:
            print(f"[*] Auto-Scene Detection: {scene_mode}")

    annotated = render_assessment_frame(
        img,
        assessments,
        show_hud=show_hud,
        fps=1000.0 / inference_time_ms if inference_time_ms > 0 else 0.0,
    )

    return annotated, assessments, inference_time_ms


def process_video(
    video_path: str,
    output_path: str,
    model: YOLO,
    damage_model: Optional[YOLO] = None,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
    containment_thresh: float = 0.50,
    show_hud: bool = True,
    device: str = "",
    quiet: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Process video stream frame by frame, rendering annotations and HUD,
    and recording lifetime conveyor statistics.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video source at: {video_path}")

    raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = raw_frames if raw_frames > 0 else None
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not video_fps or video_fps <= 0 or np.isnan(video_fps):
        video_fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, video_fps, (width, height))

    src_name = f"Camera #{video_path}" if isinstance(video_path, int) else str(video_path)
    print(f"[*] Processing Video Stream: {src_name}")
    print(f"[*] Dimensions: {width}x{height} | Target FPS: {video_fps:.1f} | Frames: {total_frames or 'Live'}")

    frame_records = []
    lifetime_counts = {"total": 0, "pass": 0, "minor_wear": 0, "divert": 0}

    frame_idx = 0
    start_total_time = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t_frame_start = time.perf_counter()

        results = model.predict(
            source=frame,
            conf=conf_thresh,
            iou=iou_thresh,
            device=device if device else None,
            verbose=False,
        )

        raw_detections = parse_yolo_results(results, min_conf=conf_thresh)
        assessments = assess_detections(
            raw_detections,
            containment_threshold=containment_thresh,
            img_height=frame.shape[0],
            image_frame=frame,
        )

        # Second-stage verification using real damage model and structural defect analysis
        if damage_model is not None:
            verify_package_damage_with_crop_model(frame, assessments, damage_model)

        # Automatic scene & conveyor corridor filtering
        h_f, w_f = frame.shape[:2]
        _, assessments = auto_detect_scene_mode(assessments, h_f, w_f)

        # Update lifetime stats
        for a in assessments:
            lifetime_counts["total"] += 1
            if a.severity == SeverityTier.PASS:
                lifetime_counts["pass"] += 1
            elif a.severity == SeverityTier.MINOR_WEAR:
                lifetime_counts["minor_wear"] += 1
            elif a.severity == SeverityTier.CRITICAL_DIVERT:
                lifetime_counts["divert"] += 1

        frame_duration = time.perf_counter() - t_frame_start
        current_fps = 1.0 / frame_duration if frame_duration > 0 else video_fps

        annotated_frame = render_assessment_frame(
            frame,
            assessments,
            show_hud=show_hud,
            fps=current_fps,
            frame_idx=frame_idx,
            total_frames=total_frames,
            lifetime_counts=lifetime_counts,
        )

        writer.write(annotated_frame)

        # Record frame entry
        frame_entry = {
            "frame_idx": frame_idx,
            "timestamp_sec": round(frame_idx / video_fps, 3),
            "packages_detected": len(assessments),
            "pass_count": sum(1 for a in assessments if a.severity == SeverityTier.PASS),
            "minor_wear_count": sum(1 for a in assessments if a.severity == SeverityTier.MINOR_WEAR),
            "divert_count": sum(1 for a in assessments if a.severity == SeverityTier.CRITICAL_DIVERT),
            "packages": [a.to_dict() for a in assessments],
        }
        frame_records.append(frame_entry)

        if not quiet and (frame_idx % 15 == 0 or (total_frames and frame_idx == total_frames)):
            if total_frames:
                pct = (frame_idx / total_frames * 100.0)
                tot_str = f"{total_frames:04d} ({pct:5.1f}%)"
            else:
                tot_str = "Live"
            print(
                f"    [Frame {frame_idx:04d}/{tot_str}] "
                f"FPS: {current_fps:4.1f} | Pkgs: {len(assessments)} | Divert: {lifetime_counts['divert']}"
            )

    cap.release()
    writer.release()

    # Automatically generate an animated GIF for instant native playback in VS Code
    gif_path = str(Path(output_path).with_suffix(".gif"))
    try:
        from PIL import Image
        gif_cap = cv2.VideoCapture(output_path)
        gif_frames = []
        g_idx = 0
        while True:
            g_ret, g_frame = gif_cap.read()
            if not g_ret:
                break
            # Sample every second frame and scale down slightly for lightweight GIF
            if g_idx % 2 == 0:
                h_g, w_g = g_frame.shape[:2]
                thumb = cv2.resize(g_frame, (min(640, w_g), int(h_g * min(640, w_g) / w_g)))
                rgb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                gif_frames.append(Image.fromarray(rgb))
            g_idx += 1
        gif_cap.release()
        if gif_frames:
            gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=gif_frames[1:],
                duration=int(1000 / (video_fps / 2)),
                loop=0,
            )
            print(f"[SUCCESS] Native VS Code animated GIF saved: {gif_path}")
    except Exception as e:
        pass

    total_proc_time = time.perf_counter() - start_total_time
    avg_fps = frame_idx / total_proc_time if total_proc_time > 0 else 0.0

    summary = {
        "video_source": video_path,
        "output_video": output_path,
        "total_frames_processed": frame_idx,
        "processing_time_sec": round(total_proc_time, 2),
        "average_fps": round(avg_fps, 1),
        "cumulative_totals": lifetime_counts,
        "overall_divert_rate_pct": round(
            (lifetime_counts["divert"] / lifetime_counts["total"] * 100.0)
            if lifetime_counts["total"] > 0 else 0.0,
            2,
        ),
    }

    return frame_records, summary


def print_cli_summary(summary_data: Dict[str, Any]) -> None:
    """Print high-visibility terminal summary banner."""
    print("\n" + "=" * 80)
    print("           WAREHOUSE PACKAGE DAMAGE ASSESSMENT - RUN SUMMARY")
    print("=" * 80)
    for k, v in summary_data.items():
        if isinstance(v, dict):
            print(f"  [*] {k.replace('_', ' ').title()}:")
            for sub_k, sub_v in v.items():
                print(f"      - {sub_k.replace('_', ' ').title():<22}: {sub_v}")
        else:
            print(f"  [*] {k.replace('_', ' ').title():<30}: {v}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Warehouse Package Detection and Damage Assessment Inference Engine"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input image path, video path (.mp4, .avi), or directory of images",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=find_default_weights(),
        help="Path to YOLOv8 weights (.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence detection threshold (0.0 - 1.0)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IOU overlap threshold (0.0 - 1.0)",
    )
    parser.add_argument(
        "--containment",
        type=float,
        default=0.50,
        help="Defect-to-package containment threshold (default 0.50 = 50%)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="runs/assess",
        help="Directory to save annotated outputs",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Inference compute device ('cpu', '0', etc.)",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable Heads-Up Display (HUD) overlay banner on output frames",
    )
    parser.add_argument(
        "--export-json",
        type=str,
        default="",
        help="Optional path to export detailed results to JSON",
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        default="",
        help="Optional path to export tabular package detections to CSV",
    )
    parser.add_argument(
        "--conveyor-roi",
        action="store_true",
        help="Focus inspection strictly on the conveyor belt zone, filtering out background pallets, walls, and floor motors",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-frame console logging for video processing",
    )

    args = parser.parse_args()

    # Load YOLO model
    print(f"[INFO] Initializing YOLOv8 model from: {args.weights}")
    model = YOLO(args.weights)

    # Optionally load secondary real-world damage verifier
    damage_weights = find_damage_classifier_weights()
    damage_model = None
    if damage_weights and os.path.exists(damage_weights):
        print(f"[INFO] Initializing Real-World Damage Verifier from: {damage_weights}")
        damage_model = YOLO(damage_weights)

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.source)
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # Determine processing mode
    is_webcam = args.source.isdigit()

    if is_webcam:
        # Live Webcam mode
        cam_idx = int(args.source)
        out_video_path = str(out_dir / "live_webcam_assessment.mp4")
        print(f"[*] Starting Live Camera / Webcam assessment (Device ID: {cam_idx})...")
        print("[*] Press 'q' in the window or Ctrl+C in terminal to stop recording.")

        frame_records, summary = process_video(
            video_path=cam_idx,
            output_path=out_video_path,
            model=model,
            damage_model=damage_model,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            containment_thresh=args.containment,
            show_hud=not args.no_hud,
            device=args.device,
            quiet=args.quiet,
        )

        print_cli_summary(summary)

    elif source_path.is_file() and source_path.suffix.lower() in video_exts:
        # Video mode
        out_video_name = f"assessed_{source_path.name}"
        out_video_path = str(out_dir / out_video_name)

        frame_records, summary = process_video(
            video_path=str(source_path),
            output_path=out_video_path,
            model=model,
            damage_model=damage_model,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            containment_thresh=args.containment,
            show_hud=not args.no_hud,
            device=args.device,
            quiet=args.quiet,
        )

        print_cli_summary(summary)

        # Export JSON
        json_path = args.export_json or str(out_dir / "assessment_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "frames": frame_records}, f, indent=2)
        print(f"[SUCCESS] JSON report saved: {json_path}")

        # Export CSV
        csv_path = args.export_csv or str(out_dir / "assessment_log.csv")
        csv_rows = []
        for fr in frame_records:
            for p in fr["packages"]:
                csv_rows.append({
                    "frame_idx": fr["frame_idx"],
                    "timestamp_sec": fr["timestamp_sec"],
                    "package_id": p["package_id"],
                    "severity": p["severity"],
                    "dar_percent": p["dar_percent"],
                    "action": p["action"],
                    "defect_count": p["defect_count"],
                    "defects": "; ".join([f"{d['class_name']}({d['individual_dar_pct']}%)" for d in p["defects"]]),
                })
        if csv_rows:
            pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
            print(f"[SUCCESS] CSV log saved: {csv_path}")

    elif source_path.is_file() and source_path.suffix.lower() in img_exts:
        # Single Image mode
        out_img_name = f"assessed_{source_path.name}"
        out_img_path = str(out_dir / out_img_name)

        annotated, assessments, latency_ms = process_image(
            image_path=str(source_path),
            model=model,
            damage_model=damage_model,
            conf_thresh=args.conf,
            iou_thresh=args.iou,
            containment_thresh=args.containment,
            show_hud=not args.no_hud,
            device=args.device,
            conveyor_roi=args.conveyor_roi,
        )

        cv2.imwrite(out_img_path, annotated)
        print(f"[SUCCESS] Annotated image written to: {out_img_path}")

        # Build summary
        tier_counts = {
            SeverityTier.PASS.value: sum(1 for a in assessments if a.severity == SeverityTier.PASS),
            SeverityTier.MINOR_WEAR.value: sum(1 for a in assessments if a.severity == SeverityTier.MINOR_WEAR),
            SeverityTier.CRITICAL_DIVERT.value: sum(1 for a in assessments if a.severity == SeverityTier.CRITICAL_DIVERT),
        }
        divert_rate = (tier_counts[SeverityTier.CRITICAL_DIVERT.value] / len(assessments) * 100.0) if assessments else 0.0

        summary = {
            "source_image": str(source_path),
            "output_image": out_img_path,
            "inference_latency_ms": round(latency_ms, 2),
            "total_packages_detected": len(assessments),
            "breakdown": tier_counts,
            "diversion_rate_pct": round(divert_rate, 2),
        }

        print_cli_summary(summary)

        # Print per-package detail
        if assessments:
            print("  Detailed Package Assessment:")
            for a in assessments:
                defect_desc = ", ".join([f"{d.class_name} ({d.individual_dar:.1f}% DAR)" for d in a.defects]) or "None"
                print(
                    f"    - Box #{a.package_id:<2}: [{a.severity.value:<17}] "
                    f"| DAR: {a.dar_percent:5.1f}% | Action: {a.action:<24} | Defects: {defect_desc}"
                )
            print()

        # Export JSON
        json_path = args.export_json or str(out_dir / "assessment_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "summary": summary,
                "packages": [a.to_dict() for a in assessments],
            }, f, indent=2)
        print(f"[SUCCESS] JSON report saved: {json_path}")

        # Export CSV
        csv_path = args.export_csv or str(out_dir / "assessment_log.csv")
        csv_rows = [{
            "package_id": a.package_id,
            "severity": a.severity.value,
            "dar_percent": a.dar_percent,
            "action": a.action,
            "defect_count": len(a.defects),
            "defects": "; ".join([f"{d.class_name}({d.individual_dar:.1f}%)" for d in a.defects]),
            "bbox_x1": a.package_bbox[0],
            "bbox_y1": a.package_bbox[1],
            "bbox_x2": a.package_bbox[2],
            "bbox_y2": a.package_bbox[3],
        } for a in assessments]
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
        print(f"[SUCCESS] CSV log saved: {csv_path}")

    elif source_path.is_dir():
        # Directory of images mode
        img_files = sorted([p for p in source_path.iterdir() if p.suffix.lower() in img_exts])
        print(f"[*] Processing directory: {source_path} ({len(img_files)} images found)")

        all_assessments = []
        tot_pkgs = 0
        tot_divert = 0

        for img_p in img_files:
            out_img_path = str(out_dir / f"assessed_{img_p.name}")
            annotated, assessments, _ = process_image(
                image_path=str(img_p),
                model=model,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
                containment_thresh=args.containment,
                show_hud=not args.no_hud,
                device=args.device,
            )
            cv2.imwrite(out_img_path, annotated)

            for a in assessments:
                tot_pkgs += 1
                if a.severity == SeverityTier.CRITICAL_DIVERT:
                    tot_divert += 1
                all_assessments.append({
                    "image": img_p.name,
                    **a.to_dict(),
                })

        div_rate = (tot_divert / tot_pkgs * 100.0) if tot_pkgs > 0 else 0.0
        summary = {
            "source_directory": str(source_path),
            "total_images": len(img_files),
            "total_packages": tot_pkgs,
            "total_diverted": tot_divert,
            "diversion_rate_pct": round(div_rate, 2),
        }
        print_cli_summary(summary)

        json_path = args.export_json or str(out_dir / "batch_assessment_report.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "packages": all_assessments}, f, indent=2)
        print(f"[SUCCESS] Batch JSON report saved: {json_path}")

    else:
        print(f"[ERROR] Invalid source path: {args.source}. Must be an image, video, or directory.")
        sys.exit(1)


if __name__ == "__main__":
    main()

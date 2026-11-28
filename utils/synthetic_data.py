"""
Synthetic Warehouse Conveyor Belt & Package Dataset Generator.

Generates realistic simulated warehouse conveyor-belt images, video,
and YOLOv8 annotation sets with cardboard boxes and defect classes:
- 0: intact_package
- 1: damaged_package
- 2: torn
- 3: wrinkle
- 4: dented_box
- 5: crushed_corner
- 6: open_seam
"""

from __future__ import annotations

import os
import random
import cv2
import numpy as np
import yaml
from typing import List, Tuple, Dict, Any, Optional

CLASS_NAMES = [
    "intact_package",
    "damaged_package",
    "torn",
    "wrinkle",
    "dented_box",
    "crushed_corner",
    "open_seam",
]

CLASS_MAP = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def create_conveyor_background(width: int = 1280, height: int = 720) -> np.ndarray:
    """Create a warehouse floor with a centered conveyor belt and metal rollers."""
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # Concrete floor background (dark gray with subtle noise)
    floor_color = np.random.normal(55, 5, (height, width, 3)).clip(40, 70).astype(np.uint8)
    img[:] = floor_color

    # Overhead warehouse lighting gradient (brighter in center)
    y_coords, x_coords = np.indices((height, width))
    center_x, center_y = width // 2, height // 2
    dist_from_center = np.sqrt(((x_coords - center_x) / (width * 0.6)) ** 2 + ((y_coords - center_y) / (height * 0.6)) ** 2)
    vignette = np.clip(1.2 - dist_from_center * 0.4, 0.7, 1.25)
    img = np.clip(img * vignette[:, :, None], 0, 255).astype(np.uint8)

    # Conveyor belt boundaries
    belt_y1 = int(height * 0.22)
    belt_y2 = int(height * 0.78)

    # Steel guide rails
    cv2.rectangle(img, (0, belt_y1 - 18), (width, belt_y1), (90, 95, 105), -1)
    cv2.rectangle(img, (0, belt_y2), (width, belt_y2 + 18), (90, 95, 105), -1)
    cv2.line(img, (0, belt_y1 - 18), (width, belt_y1 - 18), (140, 145, 155), 2)
    cv2.line(img, (0, belt_y2 + 18), (width, belt_y2 + 18), (60, 65, 70), 2)

    # Conveyor rubber belt / metal rollers
    belt_color = (32, 34, 38)
    cv2.rectangle(img, (0, belt_y1), (width, belt_y2), belt_color, -1)

    # Metal roller grooves / lines across the belt
    roller_spacing = 35
    for rx in range(0, width, roller_spacing):
        cv2.line(img, (rx, belt_y1), (rx, belt_y2), (25, 27, 30), 2)
        cv2.line(img, (rx + 2, belt_y1), (rx + 2, belt_y2), (50, 52, 58), 1)

    # Yellow safety border lines on floor
    cv2.line(img, (0, belt_y1 - 25), (width, belt_y1 - 25), (25, 180, 220), 4)
    cv2.line(img, (0, belt_y2 + 25), (width, belt_y2 + 25), (25, 180, 220), 4)

    return img


def draw_cardboard_box(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    base_color: Tuple[int, int, int] = (145, 185, 215),  # BGR for kraft cardboard
    has_tape: bool = True,
    has_label: bool = True,
) -> None:
    """Draw a realistic cardboard box with drop shadow, kraft texture, tape, and label."""
    # Drop shadow
    shadow_offset = 12
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (x1 + shadow_offset, y1 + shadow_offset),
        (x2 + shadow_offset, y2 + shadow_offset),
        (10, 10, 12),
        -1,
    )
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)

    # Cardboard body with subtle fiber texture
    box_w = x2 - x1
    box_h = y2 - y1
    b, g, r = base_color
    noise = np.random.normal(0, 4, (box_h, box_w, 3))
    box_patch = np.zeros((box_h, box_w, 3), dtype=np.float32)
    box_patch[:, :] = [b, g, r]
    box_patch = np.clip(box_patch + noise, 0, 255).astype(np.uint8)

    img[y1:y2, x1:x2] = box_patch

    # Box 3D Edge Bevels
    cv2.rectangle(img, (x1, y1), (x2, y2), (b - 35, g - 35, r - 35), 2)
    # Highlight top/left
    cv2.line(img, (x1, y1), (x2, y1), (min(255, b + 25), min(255, g + 25), min(255, r + 25)), 2)
    cv2.line(img, (x1, y1), (x1, y2), (min(255, b + 20), min(255, g + 20), min(255, r + 20)), 2)

    # Center packing tape seam
    if has_tape:
        tape_w = max(14, int(box_w * 0.12))
        tape_x1 = x1 + (box_w - tape_w) // 2
        tape_x2 = tape_x1 + tape_w
        # Amber/brown clear packing tape
        tape_patch = img[y1:y2, tape_x1:tape_x2].astype(np.float32)
        tape_overlay = np.zeros_like(tape_patch)
        tape_overlay[:, :] = (80, 140, 190)
        img[y1:y2, tape_x1:tape_x2] = (tape_patch * 0.4 + tape_overlay * 0.6).astype(np.uint8)
        cv2.line(img, (tape_x1, y1), (tape_x1, y2), (60, 110, 150), 1)
        cv2.line(img, (tape_x2, y1), (tape_x2, y2), (60, 110, 150), 1)

    # Shipping barcode label
    if has_label and box_w > 80 and box_h > 80:
        lw = min(90, int(box_w * 0.35))
        lh = min(60, int(box_h * 0.30))
        lx1 = x1 + int(box_w * 0.12)
        ly1 = y1 + int(box_h * 0.15)
        lx2 = lx1 + lw
        ly2 = ly1 + lh
        # White label
        cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (240, 242, 245), -1)
        cv2.rectangle(img, (lx1, ly1), (lx2, ly2), (180, 180, 180), 1)
        # Barcode lines
        bar_y1 = ly1 + 10
        bar_y2 = ly2 - 12
        for bx in range(lx1 + 8, lx2 - 8, 4):
            if random.random() > 0.3:
                cv2.line(img, (bx, bar_y1), (bx, bar_y2), (30, 30, 30), random.choice([1, 2]))


def inject_defect(
    img: np.ndarray,
    defect_type: str,
    pkg_x1: int,
    pkg_y1: int,
    pkg_x2: int,
    pkg_y2: int,
) -> Tuple[int, int, int, int]:
    """
    Synthesize visual defect onto the package and return its defect bounding box [dx1, dy1, dx2, dy2].
    """
    pkg_w = pkg_x2 - pkg_x1
    pkg_h = pkg_y2 - pkg_y1

    if defect_type == "wrinkle":
        # Minor crease line (< 4% area of package)
        dw = int(pkg_w * random.uniform(0.12, 0.20))
        dh = int(pkg_h * random.uniform(0.10, 0.18))
        dx1 = pkg_x1 + random.randint(int(pkg_w * 0.2), int(pkg_w * 0.6))
        dy1 = pkg_y1 + random.randint(int(pkg_h * 0.2), int(pkg_h * 0.6))
        dx2 = dx1 + dw
        dy2 = dy1 + dh

        # Draw jagged crease lines
        pts = [
            (dx1, dy1 + dh // 2),
            (dx1 + dw // 3, dy1 + dh // 4),
            (dx1 + 2 * dw // 3, dy1 + 3 * dh // 4),
            (dx2, dy1 + dh // 3),
        ]
        for i in range(len(pts) - 1):
            cv2.line(img, pts[i], pts[i + 1], (70, 95, 120), 2, cv2.LINE_AA)
            cv2.line(img, (pts[i][0] + 1, pts[i][1] + 1), (pts[i + 1][0] + 1, pts[i + 1][1] + 1), (220, 240, 255), 1, cv2.LINE_AA)

        return dx1, dy1, dx2, dy2

    elif defect_type == "torn":
        # Jagged cardboard tear showing dark corrugated interior (structural, >= 5%)
        dw = int(pkg_w * random.uniform(0.24, 0.38))
        dh = int(pkg_h * random.uniform(0.20, 0.35))
        dx1 = pkg_x1 + random.randint(int(pkg_w * 0.15), int(pkg_w * 0.55))
        dy1 = pkg_y1 + random.randint(int(pkg_h * 0.15), int(pkg_h * 0.55))
        dx2 = dx1 + dw
        dy2 = dy1 + dh

        # Dark puncture hole
        center_x = (dx1 + dx2) // 2
        center_y = (dy1 + dy2) // 2
        cv2.ellipse(img, (center_x, center_y), (dw // 2, dh // 2), random.randint(-20, 20), 0, 360, (25, 30, 40), -1)

        # Flapped cardboard edges
        num_teeth = 6
        for t in range(num_teeth):
            tx = random.randint(dx1, dx2)
            ty = random.randint(dy1, dy2)
            cv2.circle(img, (tx, ty), random.randint(3, 8), (110, 150, 190), -1)

        return dx1, dy1, dx2, dy2

    elif defect_type == "crushed_corner":
        # Compressed crushed corner (structural)
        cw = int(pkg_w * random.uniform(0.20, 0.32))
        ch = int(pkg_h * random.uniform(0.20, 0.32))

        corner = random.choice(["tl", "tr", "bl", "br"])
        if corner == "tl":
            dx1, dy1, dx2, dy2 = pkg_x1, pkg_y1, pkg_x1 + cw, pkg_y1 + ch
            poly = np.array([[dx1, dy1], [dx2, dy1], [dx1, dy2]], np.int32)
        elif corner == "tr":
            dx1, dy1, dx2, dy2 = pkg_x2 - cw, pkg_y1, pkg_x2, pkg_y1 + ch
            poly = np.array([[dx2, dy1], [dx1, dy1], [dx2, dy2]], np.int32)
        elif corner == "bl":
            dx1, dy1, dx2, dy2 = pkg_x1, pkg_y2 - ch, pkg_x1 + cw, pkg_y2
            poly = np.array([[dx1, dy2], [dx2, dy2], [dx1, dy1]], np.int32)
        else:
            dx1, dy1, dx2, dy2 = pkg_x2 - cw, pkg_y2 - ch, pkg_x2, pkg_y2
            poly = np.array([[dx2, dy2], [dx1, dy2], [dx2, dy1]], np.int32)

        # Fill corner with dented concave shadow
        cv2.fillPoly(img, [poly], (30, 45, 60))
        cv2.polylines(img, [poly], isClosed=True, color=(15, 20, 25), thickness=2)

        return dx1, dy1, dx2, dy2

    elif defect_type == "open_seam":
        # Open tape / seam split (structural)
        tape_w = max(16, int(pkg_w * 0.14))
        center_x = (pkg_x1 + pkg_x2) // 2
        dx1 = center_x - tape_w // 2
        dx2 = dx1 + tape_w
        dh = int(pkg_h * random.uniform(0.35, 0.60))
        dy1 = pkg_y1 + random.randint(int(pkg_h * 0.1), int(pkg_h * 0.3))
        dy2 = min(pkg_y2 - 5, dy1 + dh)

        # Draw deep dark slit
        cv2.rectangle(img, (dx1, dy1), (dx2, dy2), (18, 20, 24), -1)
        # Jagged detached tape flap
        cv2.line(img, (dx1, dy1), (dx1 - 6, dy1 + 15), (70, 120, 160), 2)
        cv2.line(img, (dx2, dy2), (dx2 + 8, dy2 - 10), (70, 120, 160), 2)

        return dx1, dy1, dx2, dy2

    elif defect_type == "dented_box":
        # Concave dent on box body
        dw = int(pkg_w * random.uniform(0.18, 0.30))
        dh = int(pkg_h * random.uniform(0.16, 0.28))
        dx1 = pkg_x1 + random.randint(int(pkg_w * 0.2), int(pkg_w * 0.6))
        dy1 = pkg_y1 + random.randint(int(pkg_h * 0.2), int(pkg_h * 0.6))
        dx2 = dx1 + dw
        dy2 = dy1 + dh

        # Shaded elliptical dent
        overlay = img.copy()
        cv2.ellipse(overlay, ((dx1 + dx2) // 2, (dy1 + dy2) // 2), (dw // 2, dh // 2), 25, 0, 360, (35, 50, 70), -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

        return dx1, dy1, dx2, dy2

    else:
        # Default fallback
        dw = int(pkg_w * 0.2)
        dh = int(pkg_h * 0.2)
        dx1 = pkg_x1 + int(pkg_w * 0.3)
        dy1 = pkg_y1 + int(pkg_h * 0.3)
        dx2 = dx1 + dw
        dy2 = dy1 + dh
        cv2.rectangle(img, (dx1, dy1), (dx2, dy2), (40, 50, 65), -1)
        return dx1, dy1, dx2, dy2


def generate_single_scene(
    width: int = 1280,
    height: int = 720,
    package_config: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Generate an image with packages and optional defects.
    Returns:
        (image, annotations_list)
        Each annotation: {class_name, class_id, bbox: [x1, y1, x2, y2]}
    """
    img = create_conveyor_background(width, height)
    annotations: List[Dict[str, Any]] = []

    if package_config is None:
        # Random configuration: 1 to 3 packages along conveyor
        num_pkgs = random.randint(1, 3)
        belt_y1 = int(height * 0.28)
        belt_y2 = int(height * 0.72)
        belt_h = belt_y2 - belt_y1

        slot_w = width // num_pkgs
        package_config = []

        for i in range(num_pkgs):
            pkg_w = random.randint(int(slot_w * 0.45), int(slot_w * 0.75))
            pkg_h = random.randint(int(belt_h * 0.55), int(belt_h * 0.85))

            slot_x1 = i * slot_w
            slot_x2 = (i + 1) * slot_w
            cx = random.randint(slot_x1 + pkg_w // 2 + 10, slot_x2 - pkg_w // 2 - 10)
            cy = random.randint(belt_y1 + pkg_h // 2, belt_y2 - pkg_h // 2)

            px1 = cx - pkg_w // 2
            py1 = cy - pkg_h // 2
            px2 = px1 + pkg_w
            py2 = py1 + pkg_h

            # Choose defect scenario
            scenario = random.choices(
                ["pass", "wrinkle", "torn", "crushed_corner", "open_seam", "dented_box"],
                weights=[0.35, 0.20, 0.15, 0.15, 0.10, 0.05],
                k=1,
            )[0]

            package_config.append({
                "bbox": [px1, py1, px2, py2],
                "scenario": scenario,
            })

    # Render each package and its defect
    for cfg in package_config:
        px1, py1, px2, py2 = cfg["bbox"]
        scenario = cfg.get("scenario", "pass")

        # Kraft cardboard color variation
        b = random.randint(130, 160)
        g = random.randint(170, 200)
        r = random.randint(200, 230)

        # Is directly classified as damaged_package?
        is_direct_damage = scenario == "damaged_package"
        pkg_class = "damaged_package" if is_direct_damage else "intact_package"

        draw_cardboard_box(img, px1, py1, px2, py2, base_color=(b, g, r))

        annotations.append({
            "class_name": pkg_class,
            "class_id": CLASS_MAP[pkg_class],
            "bbox": [px1, py1, px2, py2],
        })

        if scenario not in ["pass", "intact_package"] and not is_direct_damage:
            defect_type = scenario
            if defect_type in CLASS_MAP:
                dx1, dy1, dx2, dy2 = inject_defect(img, defect_type, px1, py1, px2, py2)
                annotations.append({
                    "class_name": defect_type,
                    "class_id": CLASS_MAP[defect_type],
                    "bbox": [dx1, dy1, dx2, dy2],
                })

    return img, annotations


def export_yolo_labels(annotations: List[Dict[str, Any]], img_w: int, img_h: int) -> str:
    """Format annotations into YOLO standard normalized lines."""
    lines = []
    for ann in annotations:
        cls_id = ann["class_id"]
        x1, y1, x2, y2 = ann["bbox"]
        cx = ((x1 + x2) / 2.0) / img_w
        cy = ((y1 + y2) / 2.0) / img_h
        w = (x2 - x1) / img_w
        h = (y2 - y1) / img_h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines)


def generate_synthetic_dataset(
    output_dir: str,
    train_count: int = 40,
    valid_count: int = 10,
    test_count: int = 10,
    width: int = 640,
    height: int = 640,
) -> str:
    """
    Generate complete YOLOv8 dataset structure with data.yaml, train, valid, and test sets.
    """
    os.makedirs(output_dir, exist_ok=True)

    splits = {
        "train": train_count,
        "valid": valid_count,
        "test": test_count,
    }

    for split, count in splits.items():
        img_dir = os.path.join(output_dir, split, "images")
        lbl_dir = os.path.join(output_dir, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        for i in range(count):
            img, annotations = generate_single_scene(width, height)
            base_name = f"pkg_synth_{split}_{i:04d}"

            img_path = os.path.join(img_dir, f"{base_name}.jpg")
            lbl_path = os.path.join(lbl_dir, f"{base_name}.txt")

            cv2.imwrite(img_path, img)
            label_text = export_yolo_labels(annotations, width, height)
            with open(lbl_path, "w", encoding="utf-8") as f:
                f.write(label_text)

    # Write data.yaml
    data_yaml_dict = {
        "path": os.path.abspath(output_dir).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }

    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_yaml_dict, f, sort_keys=False)

    return yaml_path


def generate_sample_images_and_video(
    samples_dir: str,
    width: int = 1280,
    height: int = 720,
) -> Dict[str, str]:
    """
    Generate representative sample images and a sample conveyor-belt MP4 video.
    """
    os.makedirs(samples_dir, exist_ok=True)
    generated_files = {}

    # 1. Intact Pass Image
    img_pass, _ = generate_single_scene(
        width,
        height,
        package_config=[{
            "bbox": [width // 2 - 160, height // 2 - 120, width // 2 + 160, height // 2 + 120],
            "scenario": "pass",
        }],
    )
    pass_path = os.path.join(samples_dir, "sample_intact_pass.jpg")
    cv2.imwrite(pass_path, img_pass)
    generated_files["pass_image"] = pass_path

    # 2. Minor Wear Image (Wrinkle < 5% DAR)
    img_minor, _ = generate_single_scene(
        width,
        height,
        package_config=[{
            "bbox": [width // 2 - 160, height // 2 - 120, width // 2 + 160, height // 2 + 120],
            "scenario": "wrinkle",
        }],
    )
    minor_path = os.path.join(samples_dir, "sample_minor_wear.jpg")
    cv2.imwrite(minor_path, img_minor)
    generated_files["minor_image"] = minor_path

    # 3. Critical Divert Image (Torn / Crushed Corner)
    img_crit, _ = generate_single_scene(
        width,
        height,
        package_config=[{
            "bbox": [width // 2 - 170, height // 2 - 130, width // 2 + 170, height // 2 + 130],
            "scenario": "torn",
        }],
    )
    crit_path = os.path.join(samples_dir, "sample_critical_divert.jpg")
    cv2.imwrite(crit_path, img_crit)
    generated_files["critical_image"] = crit_path

    # 4. Multi-Package Conveyor Image
    img_multi, _ = generate_single_scene(
        width,
        height,
        package_config=[
            {"bbox": [80, 240, 360, 480], "scenario": "pass"},
            {"bbox": [470, 230, 780, 490], "scenario": "wrinkle"},
            {"bbox": [890, 240, 1190, 480], "scenario": "crushed_corner"},
        ],
    )
    multi_path = os.path.join(samples_dir, "sample_conveyor_line.jpg")
    cv2.imwrite(multi_path, img_multi)
    generated_files["multi_image"] = multi_path

    # 5. Conveyor Belt Video (MP4) - 90 frames (~3 seconds @ 30 FPS)
    video_path = os.path.join(samples_dir, "conveyor_test.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 30.0
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    num_frames = 90
    box_w = 260
    box_h = 220
    cy = height // 2

    # A package moves horizontally across conveyor from left to right
    for f in range(num_frames):
        # Progress from x = -100 to x = width + 100
        progress = f / (num_frames - 1)
        cx = int(-100 + progress * (width + 200))
        px1 = cx - box_w // 2
        py1 = cy - box_h // 2
        px2 = px1 + box_w
        py2 = py1 + box_h

        # Clip box to frame for rendering
        r_x1 = max(0, px1)
        r_y1 = max(0, py1)
        r_x2 = min(width, px2)
        r_y2 = min(height, py2)

        frame = create_conveyor_background(width, height)

        if r_x2 > r_x1 and r_y2 > r_y1:
            draw_cardboard_box(frame, r_x1, r_y1, r_x2, r_y2, base_color=(140, 180, 215))
            # Inject a tear on the moving box
            if px1 + 40 < width and px2 - 40 > 0:
                dw = 70
                dh = 60
                dx1 = max(r_x1 + 10, px1 + 80)
                dx2 = min(r_x2 - 10, dx1 + dw)
                dy1 = py1 + 60
                dy2 = dy1 + dh
                if dx2 > dx1 and dy2 > dy1:
                    cv2.ellipse(frame, ((dx1 + dx2) // 2, (dy1 + dy2) // 2), ((dx2 - dx1) // 2, dh // 2), 15, 0, 360, (25, 30, 40), -1)

        out.write(frame)

    out.release()
    generated_files["video"] = video_path

    return generated_files


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Synthetic Warehouse Dataset Generator")
    parser.add_argument("--out-dir", type=str, default="data/synthetic", help="Output directory for dataset")
    parser.add_argument("--samples-dir", type=str, default="samples", help="Output directory for samples")
    parser.add_argument("--num-train", type=int, default=30, help="Train image count")
    parser.add_argument("--num-val", type=int, default=8, help="Val image count")
    parser.add_argument("--num-test", type=int, default=8, help="Test image count")
    args = parser.parse_args()

    print("[INFO] Generating synthetic dataset...")
    yaml_path = generate_synthetic_dataset(
        args.out_dir,
        train_count=args.num_train,
        valid_count=args.num_val,
        test_count=args.num_test,
    )
    print(f"[SUCCESS] Dataset generated at: {args.out_dir} (data.yaml: {yaml_path})")

    print("[INFO] Generating sample images and conveyor test video...")
    files = generate_sample_images_and_video(args.samples_dir)
    print(f"[SUCCESS] Sample assets generated in: {args.samples_dir}")
    for k, v in files.items():
        print(f"  - {k}: {v}")

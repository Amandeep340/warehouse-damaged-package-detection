"""
Rule-Based Severity Classification and Damage Area Ratio (DAR %) Calculation.

Target Classes:
- Intact Package: 'intact_package', 'no defect', 'package', 'box'
- Defect: 'damaged_package', 'torn', 'wrinkle', 'dented_box', 'crushed_corner', 'open_seam'

Rules:
- PASS (Green): DAR = 0%, no defects.
- MINOR WEAR (Yellow): 0% < DAR < 5% and non-structural defect (e.g., wrinkle).
- CRITICAL - DIVERT (Red): DAR >= 5% OR structural defect (torn, crushed_corner, open_seam, damaged_package).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Any, Optional, Set
import numpy as np
import cv2


class SeverityTier(str, enum.Enum):
    PASS = "PASS"
    MINOR_WEAR = "MINOR WEAR"
    CRITICAL_DIVERT = "CRITICAL - DIVERT"


# Standardized color definitions
# OpenCV uses BGR format
SEVERITY_COLORS_BGR: Dict[SeverityTier, Tuple[int, int, int]] = {
    SeverityTier.PASS: (34, 180, 34),              # Forest Green
    SeverityTier.MINOR_WEAR: (0, 215, 255),        # Amber / Yellow-Orange
    SeverityTier.CRITICAL_DIVERT: (30, 30, 230),   # Vibrant Red
}

SEVERITY_COLORS_HEX: Dict[SeverityTier, str] = {
    SeverityTier.PASS: "#22B422",
    SeverityTier.MINOR_WEAR: "#FFD700",
    SeverityTier.CRITICAL_DIVERT: "#E61E1E",
}

# Operational routing actions
SEVERITY_ACTIONS: Dict[SeverityTier, str] = {
    SeverityTier.PASS: "ROUTE TO SORTING",
    SeverityTier.MINOR_WEAR: "MONITOR / SHIP",
    SeverityTier.CRITICAL_DIVERT: "DIVERT TO REWORK STATION",
}

# Canonical class groupings
INTACT_CLASSES: Set[str] = {
    "intact_package",
    "intact package",
    "no defect",
    "no_defect",
    "not damaged",
    "not_damaged",
    "package",
    "box",
    "carton",
    "parcel",
    "cardboard_box",
    "cardboard box",
    "container",
}

DEFECT_CLASSES: Set[str] = {
    "damaged_package",
    "damaged package",
    "damaged",
    "torn",
    "tear",
    "wrinkle",
    "crease",
    "dented_box",
    "dented box",
    "dent",
    "crushed_corner",
    "crushed corner",
    "crushed",
    "open_seam",
    "open seam",
    "seam failure",
    "hole",
    "puncture",
}

STRUCTURAL_DEFECTS: Set[str] = {
    "damaged_package",
    "damaged package",
    "damaged",
    "torn",
    "tear",
    "crushed_corner",
    "crushed corner",
    "crushed",
    "open_seam",
    "open seam",
    "seam failure",
    "hole",
    "puncture",
}

NON_STRUCTURAL_DEFECTS: Set[str] = {
    "wrinkle",
    "crease",
    "scuff",
    "minor_dent",
    "dented_box",
    "dented box",
    "dent",
}


def normalize_class_name(name: str) -> str:
    """Normalize class string for case- and separator-insensitive matching."""
    return name.strip().lower().replace("-", " ")


def is_intact_class(name: str) -> bool:
    """Check if class is an intact package."""
    n = normalize_class_name(name)
    return n in INTACT_CLASSES or n.replace(" ", "_") in INTACT_CLASSES


def is_defect_class(name: str) -> bool:
    """Check if class is a defect."""
    n = normalize_class_name(name)
    return n in DEFECT_CLASSES or n.replace(" ", "_") in DEFECT_CLASSES


def is_structural_defect(name: str) -> bool:
    """Check if defect compromises package structural integrity."""
    n = normalize_class_name(name)
    return (n in STRUCTURAL_DEFECTS or n.replace(" ", "_") in STRUCTURAL_DEFECTS)


@dataclass
class DetectionBox:
    """Represents a raw detected bounding box from YOLO."""
    bbox: Tuple[float, float, float, float]  # [x1, y1, x2, y2] in pixels
    confidence: float
    class_id: int
    class_name: str

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y2(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class DefectItem:
    """Represents an identified defect mapped to a parent package."""
    defect_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    area: float
    is_structural: bool
    containment_ratio: float
    individual_dar: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "defect_id": self.defect_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "area_px": round(float(self.area), 2),
            "is_structural": self.is_structural,
            "containment_ratio": round(float(self.containment_ratio), 4),
            "individual_dar_pct": round(float(self.individual_dar), 2),
        }


@dataclass
class PackageAssessment:
    """Full operational damage assessment for a single package."""
    package_id: int
    package_bbox: Tuple[float, float, float, float]
    package_confidence: float
    package_area: float
    defects: List[DefectItem] = field(default_factory=list)
    dar_percent: float = 0.0
    severity: SeverityTier = SeverityTier.PASS
    action: str = ""
    color_bgr: Tuple[int, int, int] = (34, 180, 34)
    color_hex: str = "#22B422"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "package_id": self.package_id,
            "package_bbox": [round(float(v), 2) for v in self.package_bbox],
            "package_confidence": round(float(self.package_confidence), 4),
            "package_area_px": round(float(self.package_area), 2),
            "dar_percent": round(float(self.dar_percent), 2),
            "severity": self.severity.value,
            "action": self.action,
            "color_hex": self.color_hex,
            "defect_count": len(self.defects),
            "defects": [d.to_dict() for d in self.defects],
        }


def compute_intersection_area(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float]
) -> float:
    """
    Compute pixel intersection area between two boxes in [x1, y1, x2, y2] format.
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    return w * h


def compute_containment_ratio(
    defect_box: Tuple[float, float, float, float],
    package_box: Tuple[float, float, float, float]
) -> Tuple[float, float]:
    """
    Compute intersection area and the fraction of the defect box
    contained within the parent package box.

    Returns:
        (intersection_area, containment_ratio)
    """
    inter_area = compute_intersection_area(defect_box, package_box)
    w_d = max(0.0, defect_box[2] - defect_box[0])
    h_d = max(0.0, defect_box[3] - defect_box[1])
    defect_area = w_d * h_d

    if defect_area <= 0.0:
        return 0.0, 0.0

    containment = inter_area / defect_area
    return inter_area, containment


def calculate_dar(defect_area: float, parent_package_area: float) -> float:
    """
    Calculate Damage Area Ratio (DAR %):
    DAR (%) = (Area of Defect Bounding Box / Area of Parent Package Bounding Box) * 100
    """
    if parent_package_area <= 0.0:
        return 0.0
    ratio = (defect_area / parent_package_area) * 100.0
    return min(100.0, max(0.0, ratio))


def classify_package_severity(
    dar_percent: float,
    defects: List[DefectItem],
    is_directly_damaged_package: bool = False
) -> SeverityTier:
    """
    Classify operational severity tier based on defect type and DAR %.

    Rules:
    - PASS (Green): DAR == 0%, no defects detected.
    - MINOR WEAR (Yellow): 0% < DAR < 5% and defect is non-structural (e.g., wrinkle).
    - CRITICAL - DIVERT (Red): DAR >= 5% OR the defect is structural
      (torn, crushed_corner, open_seam, damaged_package).
    """
    # Direct damage classification flag
    if is_directly_damaged_package:
        return SeverityTier.CRITICAL_DIVERT

    if len(defects) == 0 or dar_percent <= 0.0:
        return SeverityTier.PASS

    # Check for any structural defect
    has_structural = any(d.is_structural for d in defects)

    if dar_percent >= 5.0 or has_structural:
        return SeverityTier.CRITICAL_DIVERT

    # Minor wear: 0 < DAR < 5% and strictly non-structural defects
    return SeverityTier.MINOR_WEAR


def match_defects_to_packages(
    package_boxes: List[DetectionBox],
    defect_boxes: List[DetectionBox],
    containment_threshold: float = 0.50
) -> Tuple[Dict[int, List[Tuple[DetectionBox, float, float]]], List[DetectionBox]]:
    """
    Map each defect bounding box to the best parent package bounding box
    if containment >= containment_threshold (default 50%).

    Returns:
        matched_dict: {package_index: [(defect_box, inter_area, containment_ratio)]}
        unmatched_defects: list of defect_boxes with no parent package meeting threshold.
    """
    matched: Dict[int, List[Tuple[DetectionBox, float, float]]] = {
        i: [] for i in range(len(package_boxes))
    }
    unmatched: List[DetectionBox] = []

    for defect in defect_boxes:
        best_pkg_idx = -1
        best_containment = -1.0
        best_inter_area = 0.0

        for pkg_idx, pkg in enumerate(package_boxes):
            inter_area, containment = compute_containment_ratio(defect.bbox, pkg.bbox)
            if containment >= containment_threshold and containment > best_containment:
                best_containment = containment
                best_pkg_idx = pkg_idx
                best_inter_area = inter_area

        if best_pkg_idx >= 0:
            matched[best_pkg_idx].append((defect, best_inter_area, best_containment))
        else:
            unmatched.append(defect)

    return matched, unmatched


def validate_package_surface(
    crop: np.ndarray,
    min_v: float = 35.0,
    max_s: float = 140.0,
    min_aspect: float = 0.22,
    max_aspect: float = 3.8,
) -> Tuple[bool, str]:
    """
    Validate if an image crop exhibits legitimate cardboard/mailer surface features.
    Filters out:
    - Pitch black metal cabinets/doors and dark machinery shadow voids (mean V < 35)
    - Hyper-saturated non-cardboard materials such as neon yellow floor rags, vests, or warning tarps (mean S > 140)
    - Extreme geometric aspect ratios from vertical metal bars or horizontal light strips
    """
    if crop is None or crop.size == 0:
        return False, "Empty crop"
    h, w = crop.shape[:2]
    if h < 15 or w < 15:
        return False, "Below minimum pixel dimensions"

    aspect = w / h if h > 0 else 0.0
    if aspect < min_aspect or aspect > max_aspect:
        return False, f"Extreme aspect ratio ({aspect:.2f})"

    crop_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_v = float(np.mean(crop_hsv[:, :, 2]))
    mean_s = float(np.mean(crop_hsv[:, :, 1]))

    if mean_v < min_v:
        return False, f"Extreme dark void / metal cabinet (V={mean_v:.1f} < {min_v})"
    if mean_s > max_s:
        return False, f"Hyper-saturated textile / plastic dunnage (S={mean_s:.1f} > {max_s})"

    # Filter out empty concrete floor lanes (desaturated gray cement S < 25 with low edge density)
    if mean_s < 22.0 and aspect < 0.85:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        edge_density = float(np.mean(edges > 0) * 100.0)
        if edge_density < 12.0:
            return False, f"Desaturated concrete floor corridor (S={mean_s:.1f}, Edge={edge_density:.1f}%)"

    return True, "Valid package surface"


def nms_boxes(
    boxes: List[DetectionBox],
    iou_threshold: float = 0.35,
    suppress_agglomerations: bool = True,
) -> List[DetectionBox]:
    """
    Apply Non-Maximum Suppression (NMS), sub-flap merging, and anti-agglomeration
    to eliminate duplicate overlapping package boxes, flaps, and umbrella cluster boxes.
    """
    if not boxes:
        return []

    # Anti-agglomeration: if an umbrella box encompasses smaller distinct boxes on a pallet or shelf,
    # discard the umbrella cluster box in favor of the granular individual packages.
    # Note: Only apply if there are 4+ total packages in a dense pallet stack (pallet scenes).
    if suppress_agglomerations and len(boxes) >= 4:
        agglom_indices = set()
        for i, b in enumerate(boxes):
            sub_boxes = []
            for j, other in enumerate(boxes):
                if i == j:
                    continue
                if other.area < b.area * 0.55:
                    inter = compute_intersection_area(b.bbox, other.bbox)
                    if inter / other.area >= 0.70:
                        sub_boxes.append(other)
            aspect = b.width / b.height if b.height > 0 else 0.0
            if len(sub_boxes) >= 2 or (len(sub_boxes) >= 1 and aspect > 2.0 and b.area > 15000):
                agglom_indices.add(i)

        boxes = [b for i, b in enumerate(boxes) if i not in agglom_indices]

    # Sort boxes by confidence in descending order (highest confidence true parcels first)
    sorted_boxes = sorted(boxes, key=lambda b: b.confidence, reverse=True)
    kept: List[DetectionBox] = []

    while sorted_boxes:
        best = sorted_boxes.pop(0)

        # Check if 'best' is actually a tiny fragment/corner inside a much larger real package in sorted_boxes (single-subject macro photos only)
        replaced = False
        if len(boxes) <= 2:
            for idx, other in enumerate(sorted_boxes):
                inter = compute_intersection_area(best.bbox, other.bbox)
                cont_best = inter / best.area if best.area > 0 else 0.0
                if cont_best >= 0.65 and other.area > (best.area * 3.0):
                    best = sorted_boxes.pop(idx)
                    replaced = True
                    break

        kept.append(best)

        remaining: List[DetectionBox] = []
        for other in sorted_boxes:
            inter = compute_intersection_area(best.bbox, other.bbox)
            union = best.area + other.area - inter
            iou = inter / union if union > 0 else 0.0

            # Containment check: is 'other' largely inside 'best', or is 'best' largely inside 'other'?
            cont_other = inter / other.area if other.area > 0 else 0.0
            cont_best = inter / best.area if best.area > 0 else 0.0

            # Flap check: if 'other' is largely within horizontal span of 'best' and overlaps vertically
            x_inter = max(0.0, min(best.bbox[2], other.bbox[2]) - max(best.bbox[0], other.bbox[0]))
            w_other = other.width
            h_ratio = x_inter / w_other if w_other > 0 else 0.0
            is_flap = (h_ratio >= 0.70) and (cont_other >= 0.35 or abs(best.bbox[1] - other.bbox[3]) < 40)

            # Keep only if not overlapping, not contained, and not a sub-flap
            if iou < iou_threshold and cont_other < 0.55 and cont_best < 0.55 and not is_flap:
                remaining.append(other)

        sorted_boxes = remaining

    return kept


def assess_detections(
    detections: List[DetectionBox],
    containment_threshold: float = 0.50,
    min_package_area_px: float = 500.0,
    img_height: Optional[int] = None,
    image_frame: Optional[np.ndarray] = None,
) -> List[PackageAssessment]:
    """
    Main evaluation pipeline that segregates packages from defects,
    validates package surfaces (if image_frame provided),
    applies NMS deduplication, calculates DAR % per package,
    and returns a structured list of PackageAssessment objects.
    """
    package_boxes: List[DetectionBox] = []
    defect_boxes: List[DetectionBox] = []
    direct_damaged_packages: List[DetectionBox] = []

    # Ceiling cutoff (ignore detections in the top 12% of the frame such as ceiling lamps)
    ceiling_y_limit = (img_height * 0.12) if img_height else 0.0

    for d in detections:
        # Filter out obvious ceiling fixtures
        if ceiling_y_limit > 0 and d.bbox[3] < ceiling_y_limit:
            continue

        c_name = normalize_class_name(d.class_name)
        if c_name in {"damaged_package", "damaged package", "damaged"}:
            direct_damaged_packages.append(d)
            package_boxes.append(d)
        elif is_intact_class(d.class_name):
            package_boxes.append(d)
        elif is_defect_class(d.class_name):
            defect_boxes.append(d)
        else:
            if any(term in c_name for term in ["box", "carton", "parcel", "package"]):
                package_boxes.append(d)
            else:
                defect_boxes.append(d)

    # 1. Surface validation filter (rejects metal cabinets, neon cloth, floor clutter)
    if image_frame is not None:
        filtered_packages = []
        for p in package_boxes:
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image_frame.shape[1], x2), min(image_frame.shape[0], y2)
            crop = image_frame[y1:y2, x1:x2]
            ok, _ = validate_package_surface(crop)
            if ok:
                filtered_packages.append(p)
        package_boxes = filtered_packages

    # 2. Filter out minuscule ghost detections
    valid_packages = [p for p in package_boxes if p.area >= min_package_area_px]

    # 3. Apply Non-Maximum Suppression (NMS) with anti-agglomeration to eliminate duplicate overlapping boxes
    valid_packages = nms_boxes(valid_packages, iou_threshold=0.35, suppress_agglomerations=True)

    # 3. Match defects to parent packages
    matched_dict, unmatched_defects = match_defects_to_packages(
        valid_packages, defect_boxes, containment_threshold=containment_threshold
    )

    assessments: List[PackageAssessment] = []

    for pkg_idx, pkg in enumerate(valid_packages):
        matched_items = matched_dict[pkg_idx]
        defects_list: List[DefectItem] = []
        total_defect_area = 0.0

        is_direct_damaged = pkg in direct_damaged_packages

        for d_idx, (defect_box, inter_area, containment) in enumerate(matched_items, start=1):
            norm_name = normalize_class_name(defect_box.class_name)
            d_area = defect_box.area

            # Physical plausibility check: A local defect like a corner, dent, hole, or wrinkle
            # cannot physically occupy > 60% of the parent package area.
            # An oversized "corner" is a duplicate bounding box of the whole package.
            if norm_name in {"crushed_corner", "crushed corner", "wrinkle", "crease", "dent", "dented_box", "hole"} and (d_area / pkg.area) > 0.60:
                continue

            is_struct = is_structural_defect(defect_box.class_name)
            total_defect_area += inter_area
            indiv_dar = calculate_dar(d_area, pkg.area)

            defects_list.append(DefectItem(
                defect_id=d_idx,
                class_name=defect_box.class_name,
                confidence=defect_box.confidence,
                bbox=defect_box.bbox,
                area=d_area,
                is_structural=is_struct,
                containment_ratio=containment,
                individual_dar=indiv_dar,
            ))

        # Overall package DAR calculation
        if is_direct_damaged and total_defect_area == 0.0:
            package_dar = 100.0
        else:
            package_dar = calculate_dar(total_defect_area, pkg.area)

        severity = classify_package_severity(
            dar_percent=package_dar,
            defects=defects_list,
            is_directly_damaged_package=is_direct_damaged,
        )

        assessments.append(PackageAssessment(
            package_id=pkg_idx + 1,
            package_bbox=pkg.bbox,
            package_confidence=pkg.confidence,
            package_area=pkg.area,
            defects=defects_list,
            dar_percent=package_dar,
            severity=severity,
            action=SEVERITY_ACTIONS[severity],
            color_bgr=SEVERITY_COLORS_BGR[severity],
            color_hex=SEVERITY_COLORS_HEX[severity],
        ))

    # 4. Handle genuine orphan defects (ignore low-confidence background noise)
    for idx, orphan in enumerate(unmatched_defects, start=len(assessments) + 1):
        # Ignore weak stray detections that don't belong to any package
        if orphan.confidence < 0.60 or orphan.area < 1500.0:
            continue

        is_struct = is_structural_defect(orphan.class_name)
        orphan_defect = DefectItem(
            defect_id=1,
            class_name=orphan.class_name,
            confidence=orphan.confidence,
            bbox=orphan.bbox,
            area=orphan.area,
            is_structural=is_struct,
            containment_ratio=1.0,
            individual_dar=100.0,
        )
        severity = SeverityTier.CRITICAL_DIVERT if is_struct else SeverityTier.MINOR_WEAR

        assessments.append(PackageAssessment(
            package_id=idx,
            package_bbox=orphan.bbox,
            package_confidence=orphan.confidence,
            package_area=orphan.area,
            defects=[orphan_defect],
            dar_percent=100.0 if is_struct else 4.0,
            severity=severity,
            action=SEVERITY_ACTIONS[severity],
            color_bgr=SEVERITY_COLORS_BGR[severity],
            color_hex=SEVERITY_COLORS_HEX[severity],
        ))

    return assessments

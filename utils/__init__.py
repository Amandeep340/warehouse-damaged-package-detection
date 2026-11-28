"""
Warehouse Package Detection and Damage Assessment Utilities
"""

from .severity import (
    SeverityTier,
    DetectionBox,
    DefectItem,
    PackageAssessment,
    calculate_dar,
    classify_package_severity,
    match_defects_to_packages,
    assess_detections,
    INTACT_CLASSES,
    DEFECT_CLASSES,
    STRUCTURAL_DEFECTS,
    NON_STRUCTURAL_DEFECTS,
    SEVERITY_COLORS_BGR,
    SEVERITY_COLORS_HEX,
    SEVERITY_ACTIONS,
)

from .visualization import (
    annotate_package,
    draw_conveyor_hud,
    render_assessment_frame,
    draw_text_pill,
)

__all__ = [
    "SeverityTier",
    "DetectionBox",
    "DefectItem",
    "PackageAssessment",
    "calculate_dar",
    "classify_package_severity",
    "match_defects_to_packages",
    "assess_detections",
    "INTACT_CLASSES",
    "DEFECT_CLASSES",
    "STRUCTURAL_DEFECTS",
    "NON_STRUCTURAL_DEFECTS",
    "SEVERITY_COLORS_BGR",
    "SEVERITY_COLORS_HEX",
    "SEVERITY_ACTIONS",
    "annotate_package",
    "draw_conveyor_hud",
    "render_assessment_frame",
    "draw_text_pill",
]

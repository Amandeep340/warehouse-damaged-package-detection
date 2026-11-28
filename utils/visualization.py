"""
Industrial Visualization Engine for Package Detection and Damage Assessment.

Renders:
- High-contrast color-coded bounding boxes according to SeverityTier
- Severity status pills with DAR % and defect breakdown
- Internal defect bounding boxes with confidence scores
- Conveyor Belt Heads-Up Display (HUD) with live triage counters and diversion rates
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np

from .severity import (
    SeverityTier,
    PackageAssessment,
    SEVERITY_COLORS_BGR,
)


def draw_rounded_rectangle(
    image: np.ndarray,
    top_left: Tuple[int, int],
    bottom_right: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = -1,
    radius: int = 5,
) -> None:
    """Draw a smooth rectangle with rounded corners on image."""
    x1, y1 = top_left
    x2, y2 = bottom_right

    if thickness == -1:
        # Filled
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        cv2.circle(image, (x1 + radius, y1 + radius), radius, color, -1)
        cv2.circle(image, (x2 - radius, y1 + radius), radius, color, -1)
        cv2.circle(image, (x1 + radius, y2 - radius), radius, color, -1)
        cv2.circle(image, (x2 - radius, y2 - radius), radius, color, -1)
    else:
        # Outlined
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
        cv2.circle(image, (x1 + radius, y1 + radius), radius, color, thickness)
        cv2.circle(image, (x2 - radius, y1 + radius), radius, color, thickness)
        cv2.circle(image, (x1 + radius, y2 - radius), radius, color, thickness)
        cv2.circle(image, (x2 - radius, y2 - radius), radius, color, thickness)


def draw_text_pill(
    image: np.ndarray,
    text: str,
    position: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
    padding: int = 4,
) -> Tuple[int, int, int, int]:
    """
    Draw a filled pill background behind text for maximum legibility.
    Position is the top-left coordinate of the pill.
    Returns (x1, y1, x2, y2) bounds of the pill.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    px, py = position
    h_img, w_img = image.shape[:2]

    # Ensure coordinates stay within frame
    px = max(2, min(px, w_img - text_w - 2 * padding - 4))
    py = max(2, min(py, h_img - text_h - 2 * padding - 4))

    x2 = px + text_w + 2 * padding
    y2 = py + text_h + 2 * padding + baseline

    # Draw pill
    draw_rounded_rectangle(image, (px, py), (x2, y2), bg_color, thickness=-1, radius=4)

    # Draw border
    cv2.rectangle(image, (px, py), (x2, y2), (20, 20, 20), 1, cv2.LINE_AA)

    # Put text
    text_y = py + text_h + padding
    cv2.putText(
        image,
        text,
        (px + padding, text_y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )

    return px, py, x2, y2


def annotate_package(
    image: np.ndarray,
    assessment: PackageAssessment,
    show_defects: bool = True,
    box_thickness: Optional[int] = None,
) -> None:
    """
    Annotate a single assessed package with smart adaptive text scaling
    to prevent label collisions on dense pallet stacks or small images.
    """
    h_img, w_img = image.shape[:2]
    pkg_box = [int(v) for v in assessment.package_bbox]
    x1, y1, x2, y2 = pkg_box
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    color = assessment.color_bgr

    # Dynamic line thickness
    if box_thickness is None:
        box_thickness = 1 if (box_w < 120 or w_img < 700) else (2 if w_img < 1400 else 3)

    # Draw primary package bounding box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, box_thickness, cv2.LINE_AA)

    # Accent brackets (only for sufficiently large boxes)
    if box_w > 120 and box_h > 100:
        bracket_len = min(20, box_w // 5, box_h // 5)
        cv2.line(image, (x1, y1), (x1 + bracket_len, y1), color, box_thickness + 1)
        cv2.line(image, (x1, y1), (x1, y1 + bracket_len), color, box_thickness + 1)
        cv2.line(image, (x2, y1), (x2 - bracket_len, y1), color, box_thickness + 1)
        cv2.line(image, (x2, y1), (x2, y1 + bracket_len), color, box_thickness + 1)
        cv2.line(image, (x1, y2), (x1 + bracket_len, y2), color, box_thickness + 1)
        cv2.line(image, (x1, y2), (x1, y2 - bracket_len), color, box_thickness + 1)
        cv2.line(image, (x2, y2), (x2 - bracket_len, y2), color, box_thickness + 1)
        cv2.line(image, (x2, y2), (x2, y2 - bracket_len), color, box_thickness + 1)

    # Adaptive label formatting
    is_compact = (box_w < 200 or w_img < 800)

    if is_compact:
        font_scale = 0.35 if w_img < 500 else 0.40
        pill_thickness = 1
        padding = 2

        if assessment.severity == SeverityTier.PASS:
            status_label = f"PASS #{assessment.package_id}"
        elif assessment.severity == SeverityTier.CRITICAL_DIVERT:
            status_label = f"DIVERT #{assessment.package_id} ({assessment.dar_percent:.0f}%)"
        else:
            status_label = f"WEAR #{assessment.package_id} ({assessment.dar_percent:.0f}%)"

        # Position pill INSIDE the top-left of the box to prevent collisions with adjacent boxes
        hud_clearance = 44 if w_img < 650 else 78
        pill_y = max(y1 + 2, hud_clearance) if y1 < hud_clearance else (y1 + 2)

        draw_text_pill(
            image=image,
            text=status_label,
            position=(x1 + 2, int(pill_y)),
            bg_color=color,
            text_color=(0, 0, 0) if assessment.severity == SeverityTier.MINOR_WEAR else (255, 255, 255),
            font_scale=font_scale,
            thickness=pill_thickness,
            padding=padding,
        )

    else:
        font_scale = 0.48 if w_img < 1400 else 0.54
        pill_thickness = 1 if w_img < 1400 else 2
        padding = 4
        status_label = f"[{assessment.severity.value}] Box #{assessment.package_id} | DAR: {assessment.dar_percent:.1f}%"
        pill_y = max(4, y1 - 25)

        draw_text_pill(
            image=image,
            text=status_label,
            position=(x1, pill_y),
            bg_color=color,
            text_color=(0, 0, 0) if assessment.severity == SeverityTier.MINOR_WEAR else (255, 255, 255),
            font_scale=font_scale,
            thickness=pill_thickness,
            padding=padding,
        )

        # Draw action pill only when there is vertical clearance
        if box_h > 110:
            action_text = f"ACTION: {assessment.action}"
            action_y = min(image.shape[0] - 22, y2 + 4)
            draw_text_pill(
                image=image,
                text=action_text,
                position=(x1, action_y),
                bg_color=(35, 35, 35),
                text_color=color,
                font_scale=font_scale * 0.85,
                thickness=1,
                padding=padding,
            )

    # Inner defect bounding boxes
    if show_defects and not is_compact:
        for defect in assessment.defects:
            dx1, dy1, dx2, dy2 = [int(v) for v in defect.bbox]
            defect_color = (0, 0, 255) if defect.is_structural else (0, 215, 255)
            cv2.rectangle(image, (dx1, dy1), (dx2, dy2), defect_color, 1, cv2.LINE_AA)


def draw_conveyor_hud(
    image: np.ndarray,
    assessments: List[PackageAssessment],
    fps: Optional[float] = None,
    frame_idx: Optional[int] = None,
    total_frames: Optional[int] = None,
    lifetime_counts: Optional[Dict[str, int]] = None,
) -> None:
    """
    Renders an industrial Heads-Up Display (HUD) at the top of the video or image frame.
    Shows operational throughput, counts per tier, and diversion rate.
    Automatically adapts height, layout, and font sizing for narrow/vertical frames.
    """
    h, w = image.shape[:2]
    is_narrow = (w < 650)
    hud_h = 42 if is_narrow else 75

    # Create semi-transparent HUD background
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (18, 20, 24), -1)
    cv2.line(overlay, (0, hud_h), (w, hud_h), (60, 65, 75), 1 if is_narrow else 2)

    # Blend overlay with original frame (alpha = 0.88)
    cv2.addWeighted(overlay, 0.88, image, 0.12, 0, image)

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Current Frame Stats
    cur_pass = sum(1 for a in assessments if a.severity == SeverityTier.PASS)
    cur_minor = sum(1 for a in assessments if a.severity == SeverityTier.MINOR_WEAR)
    cur_divert = sum(1 for a in assessments if a.severity == SeverityTier.CRITICAL_DIVERT)
    cur_total = len(assessments)

    # Use lifetime counts if supplied (for video stream tracking)
    if lifetime_counts:
        tot_pkg = lifetime_counts.get("total", cur_total)
        tot_pass = lifetime_counts.get("pass", cur_pass)
        tot_minor = lifetime_counts.get("minor_wear", cur_minor)
        tot_divert = lifetime_counts.get("divert", cur_divert)
    else:
        tot_pkg = cur_total
        tot_pass = cur_pass
        tot_minor = cur_minor
        tot_divert = cur_divert

    divert_rate = (tot_divert / tot_pkg * 100.0) if tot_pkg > 0 else 0.0

    if is_narrow:
        # Compact 2-line HUD for narrow or mobile/vertical images
        cv2.putText(
            image,
            "AI WAREHOUSE INSPECTION // DAMAGE HUD",
            (8, 16),
            font,
            0.36,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if fps is not None:
            cv2.putText(image, f"FPS: {fps:.1f}", (w - 65, 16), font, 0.34, (100, 220, 100), 1, cv2.LINE_AA)

        # Telemetry metrics row
        y_metric = 34
        cx = 8
        cv2.putText(image, f"TOT:{tot_pkg}", (cx, y_metric), font, 0.35, (220, 220, 220), 1, cv2.LINE_AA)
        cx += 56
        cv2.putText(image, f"PASS:{tot_pass}", (cx, y_metric), font, 0.35, (34, 180, 34), 1, cv2.LINE_AA)
        cx += 62
        if tot_minor > 0:
            cv2.putText(image, f"WEAR:{tot_minor}", (cx, y_metric), font, 0.35, (0, 215, 255), 1, cv2.LINE_AA)
            cx += 62
        cv2.putText(image, f"DIVERT:{tot_divert}", (cx, y_metric), font, 0.35, (30, 30, 230), 1, cv2.LINE_AA)
        cx += 68
        cv2.putText(image, f"RATE:{divert_rate:.0f}%", (cx, y_metric), font, 0.35, (180, 180, 255), 1, cv2.LINE_AA)

    else:
        # Standard wide HUD for conveyor belt cameras and 1080p+ streams
        cv2.putText(
            image,
            "AI WAREHOUSE INSPECTION // DAMAGE ASSESSMENT ENGINE",
            (16, 24),
            font,
            0.55,
            (230, 230, 230),
            2,
            cv2.LINE_AA,
        )

        col_x = 16
        y_metric = 55

        # Total Packages
        cv2.putText(image, f"TOTAL: {tot_pkg}", (col_x, y_metric), font, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
        col_x += 130

        # PASS (Green)
        cv2.putText(image, f"PASS: {tot_pass}", (col_x, y_metric), font, 0.52, (34, 180, 34), 2, cv2.LINE_AA)
        col_x += 130

        # MINOR WEAR (Amber)
        cv2.putText(image, f"MINOR WEAR: {tot_minor}", (col_x, y_metric), font, 0.52, (0, 215, 255), 2, cv2.LINE_AA)
        col_x += 170

        # CRITICAL DIVERT (Red)
        cv2.putText(image, f"DIVERT: {tot_divert}", (col_x, y_metric), font, 0.52, (30, 30, 230), 2, cv2.LINE_AA)
        col_x += 140

        # DIVERSION RATE
        cv2.putText(image, f"DIVERT RATE: {divert_rate:.1f}%", (col_x, y_metric), font, 0.52, (180, 180, 255), 2, cv2.LINE_AA)

        # Right-aligned performance indicators (FPS / Frame)
        perf_x = w - 240
        if fps is not None:
            cv2.putText(image, f"FPS: {fps:.1f}", (perf_x, 24), font, 0.50, (100, 220, 100), 1, cv2.LINE_AA)

        frame_str = ""
        if frame_idx is not None:
            if total_frames:
                frame_str = f"FRAME: {frame_idx}/{total_frames}"
            else:
                frame_str = f"FRAME: {frame_idx}"
            cv2.putText(image, frame_str, (perf_x, 55), font, 0.45, (170, 170, 170), 1, cv2.LINE_AA)


def render_assessment_frame(
    image: np.ndarray,
    assessments: List[PackageAssessment],
    show_hud: bool = True,
    fps: Optional[float] = None,
    frame_idx: Optional[int] = None,
    total_frames: Optional[int] = None,
    lifetime_counts: Optional[Dict[str, int]] = None,
) -> np.ndarray:
    """
    Annotate frame with package detections, defect boxes, DAR %, and HUD.
    Returns annotated frame (in-place modified copy).
    """
    annotated = image.copy()

    for assessment in assessments:
        annotate_package(annotated, assessment, show_defects=True)

    if show_hud:
        draw_conveyor_hud(
            annotated,
            assessments,
            fps=fps,
            frame_idx=frame_idx,
            total_frames=total_frames,
            lifetime_counts=lifetime_counts,
        )

    return annotated

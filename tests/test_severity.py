"""
Unit tests for utils/severity.py
"""

import unittest
from utils.severity import (
    DetectionBox,
    DefectItem,
    SeverityTier,
    calculate_dar,
    compute_containment_ratio,
    classify_package_severity,
    assess_detections,
    is_structural_defect,
)


class TestSeverityLogic(unittest.TestCase):

    def test_dar_calculation(self):
        # 100x100 defect in 200x200 package -> 10,000 / 40,000 = 25%
        dar = calculate_dar(10000.0, 40000.0)
        self.assertAlmostEqual(dar, 25.0, places=2)

        # 0 defect -> 0%
        self.assertEqual(calculate_dar(0.0, 40000.0), 0.0)

        # Negative or zero parent -> 0%
        self.assertEqual(calculate_dar(100.0, 0.0), 0.0)

    def test_containment_ratio(self):
        # Defect fully inside package
        defect_bbox = (50, 50, 100, 100)      # w=50, h=50 -> area=2500
        package_bbox = (0, 0, 200, 200)       # area=40000
        inter, containment = compute_containment_ratio(defect_bbox, package_bbox)
        self.assertEqual(containment, 1.0)
        self.assertEqual(inter, 2500.0)

        # Defect partially outside package (50% overlapping)
        partial_defect = (150, 50, 250, 100)  # w=100, h=50 -> area=5000. Overlap with (0..200): x goes 150..200 (w=50), h=50 -> inter=2500
        inter_part, cont_part = compute_containment_ratio(partial_defect, package_bbox)
        self.assertEqual(cont_part, 0.5)
        self.assertEqual(inter_part, 2500.0)

    def test_severity_rules(self):
        # Rule 1: PASS when DAR == 0%
        self.assertEqual(classify_package_severity(0.0, []), SeverityTier.PASS)

        # Rule 2: MINOR WEAR when 0% < DAR < 5% and non-structural defect (e.g. wrinkle)
        wrinkle = DefectItem(
            defect_id=1,
            class_name="wrinkle",
            confidence=0.85,
            bbox=(10, 10, 30, 30),
            area=400.0,
            is_structural=False,
            containment_ratio=1.0,
            individual_dar=3.2,
        )
        self.assertEqual(classify_package_severity(3.2, [wrinkle]), SeverityTier.MINOR_WEAR)

        # Rule 3a: CRITICAL - DIVERT when DAR >= 5% (even if non-structural)
        big_wrinkle = DefectItem(
            defect_id=1,
            class_name="wrinkle",
            confidence=0.90,
            bbox=(10, 10, 80, 80),
            area=4900.0,
            is_structural=False,
            containment_ratio=1.0,
            individual_dar=6.5,
        )
        self.assertEqual(classify_package_severity(6.5, [big_wrinkle]), SeverityTier.CRITICAL_DIVERT)

        # Rule 3b: CRITICAL - DIVERT when defect is structural (e.g., torn) even if DAR < 5%
        small_torn = DefectItem(
            defect_id=1,
            class_name="torn",
            confidence=0.92,
            bbox=(10, 10, 20, 20),
            area=100.0,
            is_structural=True,
            containment_ratio=1.0,
            individual_dar=1.5,
        )
        self.assertEqual(classify_package_severity(1.5, [small_torn]), SeverityTier.CRITICAL_DIVERT)

    def test_full_pipeline_assessment(self):
        # 3 Packages:
        # P1: intact box -> PASS
        # P2: box with small wrinkle (DAR = 2.0%) -> MINOR WEAR
        # P3: box with crushed corner -> CRITICAL - DIVERT
        detections = [
            DetectionBox(bbox=(10, 10, 210, 210), confidence=0.95, class_id=0, class_name="box"),
            DetectionBox(bbox=(250, 10, 450, 210), confidence=0.92, class_id=0, class_name="box"),
            DetectionBox(bbox=(500, 10, 700, 210), confidence=0.91, class_id=0, class_name="package"),
            # Defect on P2: wrinkle (w=20, h=40 -> 800px / 40000px = 2%)
            DetectionBox(bbox=(260, 20, 280, 60), confidence=0.88, class_id=2, class_name="wrinkle"),
            # Defect on P3: crushed_corner
            DetectionBox(bbox=(500, 10, 540, 50), confidence=0.87, class_id=3, class_name="crushed_corner"),
        ]

        results = assess_detections(detections)
        self.assertEqual(len(results), 3)

        res_p1 = next(r for r in results if r.package_bbox[0] == 10)
        self.assertEqual(res_p1.severity, SeverityTier.PASS)
        self.assertEqual(res_p1.dar_percent, 0.0)

        res_p2 = next(r for r in results if r.package_bbox[0] == 250)
        self.assertEqual(res_p2.severity, SeverityTier.MINOR_WEAR)
        self.assertAlmostEqual(res_p2.dar_percent, 2.0, places=1)

        res_p3 = next(r for r in results if r.package_bbox[0] == 500)
        self.assertEqual(res_p3.severity, SeverityTier.CRITICAL_DIVERT)

    def test_package_surface_validation(self):
        import numpy as np
        from utils.severity import validate_package_surface

        # Legitimate brown cardboard crop (approx HSV: H=20, S=80, V=130)
        cardboard = np.full((100, 100, 3), (90, 115, 140), dtype=np.uint8)
        ok, msg = validate_package_surface(cardboard)
        self.assertTrue(ok)

        # Pitch black metal cabinet (V < 35)
        black_cabinet = np.full((100, 100, 3), (12, 14, 16), dtype=np.uint8)
        ok_dark, msg_dark = validate_package_surface(black_cabinet)
        self.assertFalse(ok_dark)
        self.assertIn("dark", msg_dark.lower())

        # Hyper-saturated neon yellow cloth (S > 140)
        neon_cloth = np.full((100, 100, 3), (0, 240, 255), dtype=np.uint8)
        ok_neon, msg_neon = validate_package_surface(neon_cloth)
        self.assertFalse(ok_neon)
        self.assertIn("saturated", msg_neon.lower())

    def test_anti_agglomeration_nms(self):
        from utils.severity import nms_boxes
        # Large umbrella box spanning (10, 10, 400, 200) -> area 74100
        umbrella = DetectionBox(bbox=(10, 10, 400, 200), confidence=0.99, class_id=0, class_name="box")
        # Sub-box 1 inside umbrella -> area 13300
        sub1 = DetectionBox(bbox=(20, 20, 160, 180), confidence=0.95, class_id=0, class_name="box")
        # Sub-box 2 inside umbrella -> area 13300
        sub2 = DetectionBox(bbox=(220, 20, 360, 180), confidence=0.94, class_id=0, class_name="box")

        kept = nms_boxes([umbrella, sub1, sub2], suppress_agglomerations=True)
        # The umbrella agglomeration box must be discarded, keeping the 2 individual sub-boxes
        self.assertEqual(len(kept), 2)
        kept_boxes = [b.bbox for b in kept]
        self.assertIn(sub1.bbox, kept_boxes)
        self.assertIn(sub2.bbox, kept_boxes)
        self.assertNotIn(umbrella.bbox, kept_boxes)


if __name__ == "__main__":
    unittest.main()

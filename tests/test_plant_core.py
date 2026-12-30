import csv
import io
import unittest
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
from PIL import Image

from plant_core import (
    load_catalog, align_catalog, class_scores, assess, read_image, inspect_quality,
    make_report, export_history, Quality, UNSPECIFIED, fingerprint,
)


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()
        self.quality = Quality(400, 400, 120, 10, ())

    def candidates(self, class_id, score=0.9, second=0.05):
        other = (class_id + 1) % 44
        scores = np.full(44, (1 - score - second) / 42)
        scores[class_id] = score
        scores[other] = second
        return class_scores(SimpleNamespace(probs=SimpleNamespace(data=scores)), self.catalog)

    def test_catalog_has_all_checkpoint_labels(self):
        self.assertEqual(set(self.catalog), set(range(44)))
        self.assertEqual(self.catalog[22].label, "Wheat Brown leaf rust")
        aligned = align_catalog({k: v.label for k, v in self.catalog.items()}, self.catalog)
        self.assertEqual(aligned, self.catalog)

    def test_unknown_label_is_rejected(self):
        names = {k: v.label for k, v in self.catalog.items()}
        names[5] = "unknown"
        with self.assertRaises(ValueError):
            align_catalog(names, self.catalog)

    def test_reordered_labels_stay_matched(self):
        names = {k: v.label for k, v in self.catalog.items()}
        names[0], names[1] = names[1], names[0]
        aligned = align_catalog(names, self.catalog)
        self.assertEqual(aligned[0].id, 1)

    def test_non_crop_specific_labels_not_rejected(self):
        for class_id, crop in [(5, "Rice"), (6, "Maize"), (9, "Maize"), (20, "Rice")]:
            with self.subTest(class_id=class_id):
                result = assess(self.candidates(class_id), self.quality, crop)
                self.assertEqual(result.status, "Possible match")

    def test_crop_mismatch(self):
        result = assess(self.candidates(0), self.quality, "Wheat")
        self.assertEqual(result.status, "Review needed")

    def test_confidence_and_margin(self):
        self.assertEqual(assess(self.candidates(0, .55, .25), self.quality).status, "Review needed")
        self.assertEqual(assess(self.candidates(0, .51, .48), self.quality,
                                score_min=.5).status, "Review needed")

    def test_photo_quality_review(self):
        quality = replace(self.quality, issues=("Very dark",))
        self.assertEqual(assess(self.candidates(0), quality).status, "Review needed")

    def test_healthy_does_not_rule_out_disease(self):
        result = assess(self.candidates(10), self.quality, "Maize")
        self.assertEqual(result.status, "Healthy-class match")
        self.assertIn("cannot rule out", result.reason)

    def test_invalid_classifier_output(self):
        with self.assertRaises(ValueError):
            class_scores(SimpleNamespace(probs=SimpleNamespace(data=np.zeros(44))), self.catalog)
        with self.assertRaises(ValueError):
            class_scores(SimpleNamespace(probs=None), self.catalog)

    def test_top_three_and_original_label(self):
        result = self.candidates(22)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0].source_label, "Wheat Brown leaf rust")
        self.assertGreater(result[0].score, result[1].score)

    def test_image_validation(self):
        rng = np.random.default_rng(7)
        image = Image.fromarray(rng.integers(0, 256, (240, 320, 3), dtype=np.uint8))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        loaded = read_image(buffer.getvalue())
        self.assertEqual(loaded.size, (320, 240))
        self.assertEqual(loaded.mode, "RGB")
        self.assertFalse(inspect_quality(loaded).issues)
        with self.assertRaises(ValueError):
            read_image(b"not a photo")
        dark = Image.new("RGB", (240, 240), "black")
        self.assertTrue(inspect_quality(dark).issues)

    def test_exports(self):
        a = assess(self.candidates(0), self.quality, "Cotton")
        report = make_report(a, "Cotton", "Plot 1", "New marks", "2026-12-30", self.catalog[0])
        self.assertIn("Plot 1", report)
        self.assertIn("not a confirmed diagnosis", report)
        raw = export_history([{"field": "=1+1", "notes": "ordinary"}])
        row = next(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        self.assertEqual(row["field"], "'=1+1")
        self.assertEqual(row["notes"], "ordinary")
        self.assertNotEqual(fingerprint(b"sample", "Rice"), fingerprint(b"sample", "Maize"))


if __name__ == "__main__":
    unittest.main()

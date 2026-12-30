"""Integration smoke test, not a model accuracy evaluation."""
import unittest
import numpy as np
from PIL import Image
from model_engine import ModelEngine


class CheckpointSmokeTest(unittest.TestCase):
    def test_original_checkpoint_inference(self):
        engine = ModelEngine()
        self.assertEqual(len(engine.catalog), 44)
        rng = np.random.default_rng(7)
        photo = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
        candidates = engine.predict(photo)
        self.assertEqual(len(candidates), 3)
        self.assertGreaterEqual(candidates[0].score, candidates[1].score)
        self.assertEqual(candidates[0].source_label, engine.catalog[candidates[0].class_id].label)


if __name__ == "__main__":
    unittest.main()

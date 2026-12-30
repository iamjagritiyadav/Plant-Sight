"""Load the repository checkpoint once; avoid sharing concurrent predictor calls."""
from pathlib import Path
from threading import RLock
from plant_core import align_catalog, class_scores, load_catalog, MODEL_SIZE, ROOT


class ModelEngine:
    def __init__(self, checkpoint: Path | str = ROOT / "best.pt"):
        from ultralytics import YOLO
        # Only a trusted, repository-owned checkpoint; user uploads are photos only.
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError("The repository checkpoint best.pt is missing.")
        self.model = YOLO(str(checkpoint), task="classify")
        if self.model.task != "classify":
            raise ValueError("Plant Sight requires its original classification checkpoint.")
        self.catalog = align_catalog(self.model.names, load_catalog())
        self.lock = RLock()

    def predict(self, image):
        with self.lock:
            results = self.model.predict(source=image, imgsz=MODEL_SIZE, device="cpu", verbose=False, save=False)
            if not results:
                raise ValueError("The model returned no result.")
            return class_scores(results[0], self.catalog)

"""Pure helpers for Plant Sight's existing 44-class classification checkpoint."""
from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

CROPS = ("Cotton", "Rice", "Wheat", "Maize", "Sugarcane")
UNSPECIFIED = "Not specified"
MIN_SCORE = 0.70
MIN_MARGIN = 0.15
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 24_000_000
MODEL_SIZE = 224
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ClassInfo:
    id: int
    label: str
    name: str
    crop: str
    association: str
    kind: str
    signs: tuple[str, ...]
    monitoring: tuple[str, ...]


@dataclass(frozen=True)
class Candidate:
    class_id: int
    name: str
    score: float
    crop: str
    association: str
    kind: str
    source_label: str


@dataclass(frozen=True)
class Quality:
    width: int
    height: int
    brightness: float
    detail: float
    issues: tuple[str, ...]


@dataclass(frozen=True)
class Assessment:
    status: str
    reason: str
    candidates: tuple[Candidate, ...]
    quality: Quality
    margin: float


# Explicit names are authoritative; aliases with no crop word are NOT used to
# reject a predicted class. Associations are informational, not training labels.
ASSOCIATIONS = {
    5: "Often associated with rice",
    6: "Often associated with maize",
    8: "Often associated with wheat",
    9: "Often associated with maize",
    13: "Several crops may exhibit leaf curling",
    14: "Crop not specified in the training label",
    20: "Associated with rice",
    2: "Pest name used across multiple crops",
    31: "Wilt can have multiple causes and hosts",
}

PEST_IDS = {0, 2, 7, 23, 24, 27, 35, 36, 37, 39, 40, 41, 42, 43}
HEALTHY_IDS = {10, 11, 12, 19}

# Keep the authors' class IDs and original labels; display names fix typos only.
DISPLAY = {
    0: "American bollworm on cotton", 2: "Armyworm", 3: "Bacterial blight in cotton",
    4: "Bacterial blight in rice", 5: "Brown spot", 6: "Common rust",
    8: "Flag smut", 9: "Gray leaf spot", 13: "Leaf curl", 14: "Leaf smut",
    15: "Sugarcane mosaic", 16: "Sugarcane red rot", 17: "Sugarcane red rust",
    19: "Healthy sugarcane", 20: "Tungro", 21: "Wheat brown leaf rust",
    22: "Wheat brown leaf rust", 30: "Wheat yellow rust", 31: "Wilt",
    32: "Sugarcane yellow rust", 33: "Bacterial blight in cotton",
    34: "Cotton boll rot", 43: "Cotton thrips",
}


def normalize_name(name):
    # Use only for matching checkpoint labels to the supplied guide.
    return re.sub(r"[^a-z0-9]+", " ", str(name).casefold()).strip()


def _safe_lines(details, section):
    """Display observation-only parts of the original guide, not treatments."""
    current = ""
    lines = []
    for raw in str(details).splitlines():
        raw = raw.strip()
        if raw.endswith(":") and not raw.startswith("-"):
            current = raw[:-1].casefold()
        elif current == section.casefold() and raw.startswith("-"):
            line = raw[1:].strip()
            # Monitoring text occasionally mixes observation with spray advice.
            if not re.search(r"\b(?:apply|spray\w*|treat\w*|burn\w*|pesticide\w*|fungicide\w*|insecticide\w*|bactericide\w*|chemical\w*|dose\w*|destroy|release)\b", line, re.I):
                lines.append(line)
    return tuple(lines[:4])


def load_catalog(path: Path | str = ROOT / "labels_remedies.yaml") -> dict[int, ClassInfo]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError("Invalid class guide")
    catalog = {}
    for k, row in data.items():
        i = int(k)
        label = str(row["name"])
        crop = next((c for c in CROPS if c.casefold() in label.casefold()), UNSPECIFIED)
        name = DISPLAY.get(i, label.replace("_", " ").strip())
        kind = "Healthy" if i in HEALTHY_IDS else "Pest" if i in PEST_IDS else "Disease / symptom"
        catalog[i] = ClassInfo(i, label, name, crop, ASSOCIATIONS.get(i, ""), kind,
                               _safe_lines(row.get("details", ""), "Symptoms"),
                               _safe_lines(row.get("details", ""), "Monitoring"))
    if set(catalog) != set(range(44)):
        raise ValueError("Expected the existing 44-class guide")
    return catalog


def align_catalog(names: Mapping | list, catalog: Mapping[int, ClassInfo]):
    """Read names from the checkpoint. Never silently attach guidance by ID."""
    names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else {int(k): str(v) for k, v in names.items()}
    if set(names) != set(range(len(catalog))):
        raise ValueError("Checkpoint class indices disagree with the 44-class guide")
    aligned = {}
    for i, raw in names.items():
        # Preserve the source IDs where the exact label agrees. This also
        # distinguishes the two existing wheat brown rust capitalization variants.
        if i in catalog and str(raw) == catalog[i].label:
            aligned[i] = catalog[i]
            continue
        exact = [entry for entry in catalog.values() if entry.label == str(raw)]
        normalized = [entry for entry in catalog.values() if normalize_name(entry.label) == normalize_name(raw)]
        matches = exact if exact else normalized
        if len(matches) != 1:
            raise ValueError(f"Unmatched or ambiguous checkpoint label: {raw}")
        aligned[i] = matches[0]
    if len({x.id for x in aligned.values()}) != len(catalog):
        raise ValueError("Checkpoint labels do not map one-to-one to the guide")
    return aligned


def read_image(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Choose an image up to 12 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Use a JPG, PNG or WebP photo.")
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("Image has too many pixels. Resize it before uploading.")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("Use a single still photo, not an animation.")
                img = ImageOps.exif_transpose(source).convert("RGB")
                img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ValueError("This image could not be opened. Try a different file.") from e
    if min(img.size) < 64:
        raise ValueError("Photo is too small. Use a clearer close-up (at least 64 pixels per side).")
    # Remove metadata from the image sent to inference and displayed.
    return Image.fromarray(np.asarray(img).copy())


def inspect_quality(image: Image.Image) -> Quality:
    w, h = image.size
    thumb = ImageOps.contain(image.convert("L"), (256, 256))
    gray = np.asarray(thumb, dtype=np.float32)
    brightness = float(gray.mean())
    # This is an engineering photo-detail heuristic, not a validated blur detector.
    detail = float((np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()) / 2)
    issues = []
    if min(w, h) < MODEL_SIZE:
        issues.append("Small image — a sharper close-up may help.")
    if brightness < 32:
        issues.append("Very dark image — try daylight or more even lighting.")
    if brightness > 235:
        issues.append("Very bright image — avoid glare and overexposure.")
    if detail < 2.0:
        issues.append("Very little visible detail — refocus on the affected plant part.")
    return Quality(w, h, brightness, detail, tuple(issues))


def class_scores(result, aligned: Mapping[int, ClassInfo]) -> tuple[Candidate, ...]:
    """Handle Ultralytics classification Probs.data (not object-detection boxes)."""
    probs = getattr(result, "probs", None)
    if probs is None:
        raise ValueError("Expected a classification checkpoint, not bounding-box detection")
    data = getattr(probs, "data", None)
    if data is None:
        raise ValueError("Classifier returned no probabilities")
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    scores = np.asarray(data, dtype=np.float64).reshape(-1)
    if len(scores) != len(aligned) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Classifier returned unexpected scores")
    if abs(float(scores.sum()) - 1.0) > .02:
        raise ValueError("Classifier returned scores outside the expected probability distribution")
    order = np.argsort(-scores, kind="stable")
    return tuple(Candidate(int(i), aligned[int(i)].name, float(scores[i]), aligned[int(i)].crop,
                           aligned[int(i)].association, aligned[int(i)].kind, aligned[int(i)].label)
                 for i in order[:3])


def assess(candidates, quality, crop=UNSPECIFIED, score_min=MIN_SCORE, margin_min=MIN_MARGIN):
    if not candidates:
        raise ValueError("No class predictions")
    top = candidates[0]
    margin = top.score - (candidates[1].score if len(candidates) > 1 else 0)
    if crop in CROPS and top.crop in CROPS and top.crop != crop:
        status, reason = "Review needed", f"The leading label names {top.crop}, but you selected {crop}."
    elif quality.issues:
        status, reason = "Review needed", "Photo quality checks flagged a possible issue. Retake the photo before interpreting the result."
    elif top.score < score_min:
        status, reason = "Review needed", "The leading score is below the screening threshold."
    elif margin < margin_min:
        status, reason = "Review needed", "The first two candidates have similar scores."
    elif top.crop == UNSPECIFIED:
        status, reason = "Possible match", "The training label does not specify a crop. Confirm the crop and symptoms before acting."
    elif top.kind == "Healthy":
        status, reason = "Healthy-class match", "The photo resembles the trained healthy class. This cannot rule out pests or disease."
    else:
        status, reason = "Possible match", "The score passed the screening checks; field confirmation is still required."
    return Assessment(status, reason, tuple(candidates), quality, margin)


def fingerprint(raw, crop):
    return hashlib.sha256(raw + crop.encode("utf-8")).hexdigest()


def make_report(assessment, crop, field, notes, timestamp, guide=None):
    top = assessment.candidates[0]
    lines = [
        "PLANT SIGHT | FIELD SCAN", f"Recorded: {timestamp}", f"Field: {field or 'Not specified'}",
        f"Selected crop: {crop}", f"Status: {assessment.status}", f"Reason: {assessment.reason}",
        "", "Leading classifier candidates:"
    ]
    lines += [f"{i}. {c.name} — {c.score:.1%} (class {c.class_id})" for i, c in enumerate(assessment.candidates, 1)]
    lines += ["", f"Photo: {assessment.quality.width} × {assessment.quality.height} pixels"]
    lines += list(assessment.quality.issues)
    if guide is not None and assessment.status != "Review needed" and guide.signs:
        lines += ["", "Signs to compare (existing field guide, not confirmed):", *["- " + s for s in guide.signs]]
    lines += ["", f"Field notes: {notes or 'None'}", "",
              "This is an image-classification screening result, not a confirmed diagnosis, severity estimate or pesticide recommendation.",
              "The model cannot reliably identify out-of-distribution photos. Please confirm with a local agricultural extension officer before applying treatments.",
              "No photos are included in this report."]
    return "\n".join(lines)


def _csv_value(value):
    # Protect exported spreadsheets from formula execution via free-text notes.
    s = str(value)
    return "'" + s if s.lstrip().startswith(("=", "+", "-", "@")) else s


def export_history(history):
    buf = io.StringIO()
    fields = ["timestamp", "field", "crop", "status", "candidate", "score", "reason", "notes"]
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    for item in history:
        writer.writerow({k: _csv_value(item.get(k, "")) for k in fields})
    return buf.getvalue().encode("utf-8-sig")

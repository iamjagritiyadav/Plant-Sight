<div align="center">

# Plant Sight

**AI-Powered Crop Health Intelligence & Field Scouting**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Classification-198754?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

**[Live Application](https://plant-sight.streamlit.app/)**

</div>

---

## 1. Overview

Plant Sight is an AI-powered crop-health screening application designed for farmers, agronomists and agricultural extension workers. It uses a trained **YOLOv8s image classifier** to identify possible crop diseases, pest-related conditions and healthy classes from field photographs.

The application supports **44 trained classes across five major crop groups**: cotton, rice, wheat, maize and sugarcane. Some original labels are not crop-specific.

## 2. Core Features

| Feature | Functionality |
|---|---|
| Crop Health Scan | Upload an image or capture a photo directly using the camera |
| AI Classification | Ranked top-three model predictions with confidence scores |
| Screening Checks | Photo quality, confidence, top-two margin and crop consistency |
| Field Guidance | Symptom comparisons, monitoring observations and next steps |
| Field Notebook | Session-based scan history, crop filters and CSV export |
| Crop Library | Searchable reference for all 44 original model labels |
| Model Insights | Training provenance, historical evaluation and checkpoint verification |

## 3. System Architecture

```mermaid
flowchart LR
    A[Upload or capture photo] --> B[Image validation]
    B --> C[YOLOv8s classifier]
    C --> D[Top 3 model scores]
    D --> E[Review checks]
    E --> F[Field screening report]
    F --> G[Session notebook]
    G --> H[CSV export]
```

## 4. Model Performance

| Parameter | Details |
|---|---|
| Model | YOLOv8s-cls |
| Input resolution | 224 × 224 |
| Output classes | 44 |
| Training epochs | 100 |
| Checkpoint | `best.pt` (original trained weights) |

**Historical notebook evaluation**

| Evaluation | Images evaluated | Accuracy |
|---|---:|---:|
| Validation image check | 2,710 | 99.48% |
| Test image check | 2,789 | 99.46% |
| Random test subset | 168 | 98.81% |

These results were recorded in `20k-multiclass.ipynb` and have not been recomputed for this release. Image-level evaluation does not establish performance on unseen farms or unrelated images.

## 5. Technology Stack

- **Machine Learning:** YOLOv8, Ultralytics, PyTorch
- **Image Processing:** Pillow, NumPy
- **Application:** Python, Streamlit
- **Field Reference:** YAML class catalog
- **Deployment:** Streamlit Community Cloud

## 6. Local Setup

```bash
git clone https://github.com/iamjagritiyadav/Plant-Sight.git
cd Plant-Sight
pip install -r requirements.txt
streamlit run app.py
```

Run the software and original-checkpoint smoke tests:

```bash
python -m unittest discover -s tests -v
```

## 7. Responsible Use

Plant Sight provides preliminary image-based screening, not a confirmed diagnosis or severity estimate. Model scores and review thresholds are not calibrated disease probabilities and cannot reliably reject unrelated photos. Confirm findings with a qualified agricultural extension worker before treatment. Uploaded photos are not saved to disk by the app; field records remain in the current session unless exported.

---

**Developed by Jagriti Yadav**

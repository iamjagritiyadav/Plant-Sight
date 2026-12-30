"""Plant Sight: field-first crop image screening with the existing YOLOv8 checkpoint."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import streamlit as st

from plant_core import (
    ROOT, CROPS, UNSPECIFIED, MIN_SCORE, MIN_MARGIN, assess, export_history,
    fingerprint, inspect_quality, load_catalog, make_report, read_image,
)
from model_engine import ModelEngine

st.set_page_config(
    page_title="Plant Sight | Crop Health Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)
LOG = logging.getLogger(__name__)

CSS = """
<style>
    .block-container {max-width:1220px;padding-top:2.2rem;padding-bottom:2.5rem;}
    [data-testid="stSidebar"] {background:#153c2d;}
    [data-testid="stSidebar"] :is(p,label,h1,h2,h3,h4,strong,small,span) {color:#e8f2e8;}
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {gap:.35rem;}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      padding:.55rem .55rem;border-radius:10px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {background:#315e43;}
    .ps-brand {font-weight:800;font-size:26px;letter-spacing:-1px;color:#f4f9f3;}
    .ps-brand span {color:#c5e39a!important;}
    .ps-side-note {font-size:12px;line-height:1.5;color:#c4d4c5!important;}
    .ps-hero {background:linear-gradient(113deg,#143e30 0%,#20563b 60%,#326545 100%);
      padding:33px 32px 32px;border-radius:22px;margin:0 0 20px;color:#f5f9f1;
      min-height:180px;display:flex;align-items:center;justify-content:space-between;gap:20px;}
    .ps-hero h1 {font-size:clamp(28px,4vw,44px);line-height:1.08;letter-spacing:-1.6px;
      margin:.4rem 0 .65rem;color:white;padding:0;font-weight:760;max-width:680px;}
    .ps-hero p {font-size:15px;line-height:1.45;margin:0;color:#cce5d5;max-width:630px;}
    .ps-eyebrow {letter-spacing:1.8px;font-size:10px;font-weight:750;color:#c4e99c;}
    .ps-mark {font-size:44px;border-radius:26px;display:grid;place-items:center;
      width:98px;height:98px;background:#ffffff10;border:1px solid #ffffff20;flex-shrink:0;}
    .ps-crop-chips {display:flex;gap:7px;flex-wrap:wrap;margin:14px 0 4px;}
    .ps-crop-chips span {padding:6px 10px;border-radius:18px;background:#e5eee1;color:#27543d;
      border:1px solid #d6e4d0;font-size:12px;font-weight:620;}
    .ps-placeholder {background:#edf3e8;padding:24px;border:1px dashed #cfdfc7;border-radius:15px;
      margin:12px 0 8px;text-align:center;color:#43624a;min-height:175px;
      display:flex;flex-direction:column;align-items:center;justify-content:center;}
    .ps-placeholder b{font-size:16px;color:#234f35;margin:7px 0;}
    .ps-placeholder small{max-width:280px;line-height:1.5;}
    .ps-footer{color:#718374;font-size:12px;text-align:center;padding-top:12px;}
    .ps-result {border-radius:13px;padding:16px 17px;margin:8px 0 13px;
      background:#e5f0df;border:1px solid #c8dfbf;}
    .ps-result.review {background:#fff2d8;border-color:#edd7a0;}
    .ps-result span {color:#33543e;font-size:11px;font-weight:730;letter-spacing:.5px;}
    .ps-result.review span {color:#82551f;}
    .ps-result h3 {font-size:22px;letter-spacing:-.5px;color:#214b35;padding:4px 0 0;margin:0;}
    .ps-result.review h3 {color:#80551d;}
    [data-testid="stMetric"] {border:1px solid #dce5d7;border-radius:14px;
      background:#fff;padding:13px 15px;}
    [data-testid="stMetric"] [data-testid="stMetricValue"] {font-size:1.8rem;color:#214b35;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-color:#dce5d7!important;}
    [data-testid="stFileUploaderDropzone"] {border:1px dashed #86aa88;background:#f1f6ed;border-radius:13px;}
    .stButton button[kind="primary"],.stDownloadButton button[kind="primary"] {font-weight:650;}
    .stButton button,.stDownloadButton button{border-radius:10px;}
    [data-testid="stDataFrame"]{border-radius:12px;overflow:hidden;}
    @media(max-width:720px){.block-container{padding:1rem .9rem 1.5rem;}
     .ps-hero{padding:23px 21px;min-height:0;}.ps-hero h1{font-size:30px}.ps-mark{display:none;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

CATALOG = load_catalog()


@st.cache_resource(show_spinner=False)
def get_engine():
    return ModelEngine(ROOT / "best.pt")


def navigation():
    with st.sidebar:
        st.markdown('<div class="ps-brand">Plant<span>Sight</span></div><div class="ps-side-note">CROP HEALTH INTELLIGENCE</div>', unsafe_allow_html=True)
        st.divider()
        page = st.radio("Workspace", ("Crop scan", "Field notebook", "Crop library", "Model insights"), label_visibility="collapsed")
        st.divider()
        st.markdown("**YOLOv8s · Classification**")
        st.caption("44 trained classes · 5 crop groups")
        if st.session_state.get("engine_ready"):
            st.markdown('<p class="ps-side-note" style="color:#c5e39a!important;font-weight:650;">● Model loaded on server</p>', unsafe_allow_html=True)
        elif (ROOT / "best.pt").is_file():
            st.caption("Existing checkpoint available")
        st.markdown('<p class="ps-side-note">Session-only field records.<br>Photos are processed on the app server and are not saved by this application.</p>', unsafe_allow_html=True)
        return page


def hero():
    st.markdown(
        """<section class="ps-hero"><div><span class="ps-eyebrow">FIELD SCOUTING</span>
        <h1>Understand your crop.</h1>
        <p>Photograph an affected plant part, compare possible crop-health conditions,
        and build a field record for follow-up.</p></div><div class="ps-mark" aria-hidden="true">🌿</div></section>""",
        unsafe_allow_html=True,
    )


def crop_chips():
    st.markdown(
        '<div class="ps-crop-chips"><span>🌾 Rice</span><span>🌿 Wheat</span><span>🌽 Maize</span><span>🌱 Cotton</span><span>🍃 Sugarcane</span></div>',
        unsafe_allow_html=True,
    )


def safe_result_visual(a):
    # Only fixed strings in styled HTML; actual checkpoint names are rendered
    # separately via Streamlit plain text.
    kind = " review" if a.status == "Review needed" else ""
    labels = {"Review needed": "REVIEW NEEDED", "Possible match": "POSSIBLE MATCH", "Healthy-class match": "HEALTHY-CLASS MATCH"}
    st.markdown(f'<div class="ps-result{kind}"><span>SCREENING RESULT</span><h3>{labels[a.status]}</h3></div>', unsafe_allow_html=True)


def show_result(record):
    a = record["assessment"]
    top = a.candidates[0]
    safe_result_visual(a)
    st.subheader(top.name)
    st.caption(f"Checkpoint class {top.class_id} · {top.kind} · Crop in label: {top.crop}")
    if top.association:
        st.caption(top.association + " (informational; not part of the training label).")
    if a.status == "Review needed":
        st.warning(a.reason)
    else:
        st.info(a.reason)
    metric_a, metric_b = st.columns(2)
    metric_a.metric("Leading model score", f"{top.score:.1%}")
    metric_b.metric("Top-two separation", f"{a.margin:.1%}")
    st.caption("Model scores are not calibrated disease probabilities or severity measures.")
    st.markdown("**Top 3 candidates**")
    for cand in a.candidates:
        st.write(f"{cand.name} · #{cand.class_id} — {cand.score:.1%}")
        st.progress(min(1.0, max(0.0, cand.score)))
    guide = next((entry for entry in CATALOG.values() if entry.label == top.source_label), None)
    if a.status == "Review needed":
        st.markdown("#### Next steps")
        st.write("• Capture a clear close-up in even daylight.")
        st.write("• Photograph several affected plants and note where symptoms occur.")
        st.write("• Ask your local agricultural extension service to confirm the issue.")
    else:
        st.markdown("#### What to check in the field")
        if top.kind == "Healthy":
            st.write("Inspect nearby plants and continue regular scouting. A healthy-class match cannot rule out early disease.")
        elif guide:
            for sign in guide.signs:
                st.write("• " + sign)
            if not guide.signs:
                st.write("Compare the visible symptoms on several plants.")
            if guide.monitoring:
                with st.expander("Monitoring checklist"):
                    for item in guide.monitoring:
                        st.write("• " + item)
        st.markdown("**Practical next step**")
        st.write("Document the affected area and compare multiple plants. Seek confirmation from an agricultural extension officer before treating or removing plants.")
    st.caption("Field-guide signs come from the existing project catalog. Do not select or apply chemicals using an image classification alone.")
    st.download_button("Download field report", record["report"], file_name=f"plantsight_{record['notes']['timestamp'][:10]}.txt", mime="text/plain", width="stretch")


def scan_page():
    hero()
    a, b, c = st.columns(3)
    a.metric("Supported model labels", len(CATALOG))
    b.metric("Crop groups", len(CROPS))
    c.metric("Scans this session", len(st.session_state.history))
    crop_chips()
    with st.expander("Photo tips  ·  फोटो लेने का तरीका"):
        st.write("Use natural light, focus on the affected leaf, stem, boll or ear, and keep the crop part prominent. Avoid unrelated subjects.")
        st.write("प्राकृतिक रोशनी में प्रभावित पत्ती, तने या फल का साफ़ फोटो लें। धुंधले फोटो और दूसरी चीज़ों से बचें।")
    left, right = st.columns([1.06, 0.94], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("### Scan a crop")
            crop = st.selectbox("Crop (optional, if known)", [UNSPECIFIED, *CROPS], help="Used to flag an explicit crop mismatch, not to change the classifier's scores.")
            source = st.radio("Photo source", ("Upload photo", "Take photo"), horizontal=True)
            if source == "Take photo":
                upload = st.camera_input("Capture affected plant part")
            else:
                upload = st.file_uploader("Upload a close-up crop photo", type=["jpg", "jpeg", "png", "webp"], help="Up to 12 MB; no image is saved to disk by Plant Sight.")
            image, quality, raw, scan_id = None, None, b"", ""
            if upload is not None:
                try:
                    raw = upload.getvalue()
                    image = read_image(raw)
                    quality = inspect_quality(image)
                    scan_id = fingerprint(raw, crop)
                    st.image(image, caption=f"Scan photo · {image.width} × {image.height} px", width="stretch")
                    if quality.issues:
                        with st.expander("Photo quality checks", expanded=True):
                            for issue in quality.issues:
                                st.warning(issue)
                    else:
                        st.caption("Basic photo checks passed; this does not establish that the image contains a supported crop.")
                except ValueError as exc:
                    st.error(str(exc))
            with st.expander("Field notes (optional)"):
                field = st.text_input("Field or plot name", max_chars=70, placeholder="e.g. Plot 4")
                notes = st.text_area("Observation", max_chars=300, placeholder="e.g. Spots on lower leaves after rain")
            agree = st.checkbox("I confirm this is a photo of a crop or crop symptom.")
            analyze = st.button("Analyze crop", type="primary", disabled=not (image is not None and agree), width="stretch")
            st.caption("Screening aid only. Unrelated images can still receive high classifier scores.")
            if analyze and image is not None:
                if len(st.session_state.history) >= 100:
                    st.warning("The session record limit is 100 scans. Download or clear your field notebook.")
                else:
                    st.session_state.last_scan = None
                    try:
                        with st.spinner("Analyzing with the trained YOLOv8 model…"):
                            engine = get_engine()
                            st.session_state.engine_ready = True
                            candidates = engine.predict(image)
                            result = assess(candidates, quality, crop=crop)
                        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                        note = {
                            "timestamp": stamp, "field": field, "crop": crop,
                            "status": result.status, "candidate": result.candidates[0].name,
                            "score": round(result.candidates[0].score, 4), "reason": result.reason, "notes": notes
                        }
                        report = make_report(result, crop, field, notes, stamp, engine.catalog[result.candidates[0].class_id])
                        st.session_state.last_scan = {"fingerprint": scan_id, "assessment": result, "report": report, "notes": note}
                        st.session_state.history.append(note)
                        st.rerun()
                    except Exception:
                        LOG.exception("Plant Sight inference failed")
                        st.error("The model could not complete this scan. Check the checkpoint and runtime installation or try again.")
    with right:
        with st.container(border=True):
            st.markdown("### Scan result")
            record = st.session_state.get("last_scan")
            if record and record["fingerprint"] == scan_id:
                show_result(record)
            else:
                st.markdown('<div class="ps-placeholder"><span style="font-size:36px">◉</span><b>Ready for your crop photo</b><small>Choose a photo and run analysis to see possible matches and field observations.</small></div>', unsafe_allow_html=True)
                st.markdown("#### What you will receive")
                st.write("• Ranked model scores with a review-needed state.")
                st.write("• Photo-quality and crop-consistency checks.")
                st.write("• Field observation checklist and a downloadable report.")
                st.caption("No confidence score is a guarantee of a correct diagnosis.")


def history_page():
    st.title("Field notebook")
    st.caption("Review the scans made during this browser session. No uploaded photos are stored in the notebook.")
    history = st.session_state.history
    if not history:
        st.info("No scans yet. Run a crop scan to build your field notebook.")
        return
    a, b, c = st.columns(3)
    a.metric("Total scans", len(history))
    b.metric("Review needed", sum(x["status"] == "Review needed" for x in history))
    c.metric("Other screening results", sum(x["status"] != "Review needed" for x in history))
    left, right = st.columns(2)
    crop = left.selectbox("Filter crop", ["All crops", UNSPECIFIED, *CROPS])
    status = right.selectbox("Filter status", ["All statuses", "Review needed", "Possible match", "Healthy-class match"])
    rows = [x for x in reversed(history) if (crop == "All crops" or x["crop"] == crop) and (status == "All statuses" or x["status"] == status)]
    if rows:
        st.dataframe([{
            "Scanned (UTC)": x["timestamp"], "Field": x["field"] or "—", "Selected crop": x["crop"],
            "Screening result": x["candidate"], "Status": x["status"], "Model score": f"{x['score']:.1%}", "Notes": x["notes"] or "—"
        } for x in rows], width="stretch", hide_index=True)
    else:
        st.info("No records match these filters.")
    st.download_button("Export complete notebook (.csv)", export_history(history), "plantsight_field_notebook.csv", "text/csv", type="primary", width="stretch")
    with st.expander("Clear session records"):
        if st.checkbox("I understand that exported records will not be affected."):
            if st.button("Clear notebook"):
                st.session_state.history = []
                st.session_state.last_scan = None
                st.rerun()


def library_page():
    st.title("Crop library")
    st.caption("Explore the actual 44 training labels. Some labels are not crop-specific, and duplicate naming is retained for model compatibility.")
    a, b, c = st.columns([1, 1, 1.2])
    crop = a.selectbox("Crop in label", ["All", *CROPS, UNSPECIFIED])
    kind = b.selectbox("Class type", ["All", "Disease / symptom", "Pest", "Healthy"])
    query = c.text_input("Search class", placeholder="e.g. rust").strip().casefold()
    matches = [x for x in CATALOG.values() if (crop == "All" or x.crop == crop) and (kind == "All" or x.kind == kind)
               and (not query or query in (x.label + " " + x.name + " " + x.association).casefold())]
    st.caption(f"{len(matches)} of {len(CATALOG)} trained labels")
    for entry in matches:
        with st.expander(f"{entry.name} · class {entry.id}"):
            st.caption(f"{entry.kind} · Crop in label: {entry.crop}")
            if entry.association:
                st.write(entry.association + " (informational).")
            st.markdown("**Signs to compare**")
            for sign in entry.signs:
                st.write("• " + sign)
            if not entry.signs:
                st.write("Inspect the crop and seek field confirmation.")
            if entry.monitoring:
                st.markdown("**Monitoring observations**")
                for line in entry.monitoring:
                    st.write("• " + line)
    st.caption("The original catalog is indicative, not a substitute for agronomic diagnosis.")


def model_page():
    st.title("Model insights")
    st.caption("Training provenance and screening methodology")
    a, b, c = st.columns(3)
    a.metric("Architecture", "YOLOv8s-cls")
    b.metric("Classes", 44)
    c.metric("Input size", "224 px")
    st.subheader("Historical notebook evaluation")
    st.dataframe([
        {"Evaluation": "Validation image check", "Correct / checked": "2,696 / 2,710", "Accuracy": "99.48%"},
        {"Evaluation": "Test image check", "Correct / checked": "2,774 / 2,789", "Accuracy": "99.46%"},
        {"Evaluation": "Small random test subset", "Correct / checked": "166 / 168", "Accuracy": "98.81%"},
    ], hide_index=True, width="stretch")
    st.caption("Values are recorded in the repository training notebook; they were not recomputed for this release. Image-level splits do not establish field-level, farm-level or out-of-distribution generalization.")
    st.subheader("Review checks")
    st.write(f"• Top score at least {MIN_SCORE:.0%}\n\n• Margin from second score at least {MIN_MARGIN:.0%}\n\n• Basic image-quality checks\n\n• Explicit crop-label consistency when a crop was selected")
    st.warning("These are conservative engineering heuristics, not calibrated validation or an out-of-distribution detector. A confident classification can still be wrong.")
    st.markdown("**Model and data**")
    st.write("Existing best.pt checkpoint · original 20k multiclass crop-disease training notebook · 44-label class guide.")
    st.write("For crop protection decisions, use field monitoring and qualified local extension advice. The application does not calculate chemical dosages or recommend pesticide application.")
    if st.button("Check checkpoint"):
        try:
            with st.spinner("Verifying checkpoint and classes…"):
                engine = get_engine()
            st.session_state.engine_ready = True
            st.success(f"Checkpoint loaded. {len(engine.catalog)} labels matched to the field guide.")
        except Exception:
            LOG.exception("Checkpoint verification failed")
            st.error("Checkpoint verification failed. Check the runtime and model artifact.")


if "history" not in st.session_state:
    st.session_state.history = []
if "last_scan" not in st.session_state:
    st.session_state.last_scan = None

page = navigation()
if page == "Crop scan":
    scan_page()
elif page == "Field notebook":
    history_page()
elif page == "Crop library":
    library_page()
else:
    model_page()

st.markdown('<div class="ps-footer">Plant Sight · Developed by Jagriti Yadav · Field screening, not confirmed diagnosis</div>', unsafe_allow_html=True)

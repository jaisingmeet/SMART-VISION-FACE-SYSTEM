import streamlit as st
import tempfile
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import urllib.request
import zipfile

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMART VISION FACE SYSTEM",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Project Path Setup ────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "Models"

EXTRATREES_PATH = MODELS_DIR / "ExtraTrees_Tuned_VideoLevel_30Frames.pkl"
EMOTION_PATH = MODELS_DIR / "emotion_model.pkl"
GENDER_PATH = MODELS_DIR / "gender_model.pkl"
SCALER_PATH = MODELS_DIR / "Prepared_Data" / "scaler.pkl"
LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"

# ── Download FaceMesh Task File if Missing ────────────────────────────────────
if not LANDMARKER_PATH.exists():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with st.spinner("Downloading MediaPipe FaceLandmarker model..."):
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, LANDMARKER_PATH)

# ── MediaPipe Core Setup ──────────────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

@st.cache_resource(show_spinner=False)
def get_facelandmarker():
    base_options = python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    return vision.FaceLandmarker.create_from_options(options)

# ── Auto-Extract .pkl from .zip if Missing ───────────────────────────────────
def extract_if_missing(pkl_path, zip_path):
    if not pkl_path.exists() and zip_path.exists():
        with st.spinner(f"Extracting {pkl_path.name}..."):
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(pkl_path.parent)

extract_if_missing(EXTRATREES_PATH, MODELS_DIR / "extratrees.zip")
extract_if_missing(EMOTION_PATH, MODELS_DIR / "emotion.zip")

# ── Pretrained Models Load & Cache ────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_extratrees_model():
    return joblib.load(EXTRATREES_PATH)

@st.cache_resource(show_spinner=False)
def get_emotion_model():
    return joblib.load(EMOTION_PATH)

@st.cache_resource(show_spinner=False)
def get_gender_model():
    return joblib.load(GENDER_PATH)

@st.cache_resource(show_spinner=False)
def get_scaler():
    return joblib.load(SCALER_PATH)

# ── Global Model Setup ────────────────────────────────────────────────────────
detector = get_facelandmarker()
et_model = get_extratrees_model()
em_model = get_emotion_model()
ge_model = get_gender_model()
scaler = get_scaler()

# Landmark indices used in training (94 landmarks)
LANDMARKS = [0, 1, 7, 10, 13, 14, 17, 33, 46, 52, 53, 55, 61, 63, 65, 66, 70, 78, 81, 82, 84, 87, 88, 91, 95, 105, 107, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 178, 181, 185, 191, 246, 249, 263, 267, 269, 270, 276, 282, 283, 285, 291, 293, 295, 296, 300, 308, 310, 311, 312, 317, 318, 321, 324, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 402, 405, 409, 415, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477]

# Dynamically construct 5640 feature column names in order
FEATURE_COL_NAMES = []
for f in range(1, 31):
    for idx in LANDMARKS:
        FEATURE_COL_NAMES.append(f"x_{idx}_f{f}")
        FEATURE_COL_NAMES.append(f"y_{idx}_f{f}")

# Mappings
ENGAGEMENT_LABELS = {1: "Boredom", 2: "Engagement", 3: "Confusion", 4: "Frustration"}
GENDER_LABELS = {0: "female", 1: "male"}

# Theme Colors
HEX_COLORS = {
    1: "#E3B341",   # Boredom - Amber
    2: "#3FB950",   # Engagement - Green
    3: "#58A6FF",   # Confusion - Blue
    4: "#F85149",   # Frustration - Red
}
BADGE_BG = {
    1: "rgba(227, 179, 65, 0.15)",
    2: "rgba(63, 185, 80, 0.15)",
    3: "rgba(88, 166, 255, 0.15)",
    4: "rgba(248, 81, 73, 0.15)",
}
BAR_GRAD = {
    1: "linear-gradient(90deg, #7D5300, #E3B341)",
    2: "linear-gradient(90deg, #1A4D2E, #3FB950)",
    3: "linear-gradient(90deg, #0D3B7A, #58A6FF)",
    4: "linear-gradient(90deg, #8B0000, #F85149)",
}
EMOTION_COLORS = {
    0: "#F85149",   # angry - Red
    1: "#7928CA",   # fear - Purple
    2: "#FF0080",   # happy - Pink
    3: "#58A6FF",   # neutral - Blue
    4: "#8B949E",   # sad - Grey
    5: "#FF8A00",   # surprise - Orange
}
EMOTION_GRAD = {
    0: "linear-gradient(90deg, #8B0000, #F85149)",
    1: "linear-gradient(90deg, #4c0099, #7928CA)",
    2: "linear-gradient(90deg, #99004d, #FF0080)",
    3: "linear-gradient(90deg, #0D3B7A, #58A6FF)",
    4: "linear-gradient(90deg, #484F58, #8B949E)",
    5: "linear-gradient(90deg, #B24E00, #FF8A00)",
}

# ── Styling HTML Inject ───────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif !important;
        background-color: #0D1117 !important;
        color: #E6EDF3 !important;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #161B22 0%, #0D1117 100%) !important;
        border-right: 1px solid #21262D !important;
    }
    [data-testid="stSidebar"] * { color: #C9D1D9 !important; }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 { color: #58A6FF !important; }

    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #58A6FF 0%, #BC8CFF 50%, #00D9FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.2;
        margin-bottom: 0.3rem;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #8B949E;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: #161B22;
        border-radius: 12px;
        padding: 4px;
        gap: 4px;
        border: 1px solid #21262D;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 8px;
        color: #8B949E !important;
        font-weight: 500;
        font-size: 0.95rem;
        padding: 10px 20px;
        border: none !important;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #21262D;
        color: #C9D1D9 !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #1F6FEB 0%, #A371F7 100%) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    .glass-card {
        background: rgba(22, 27, 34, 0.8);
        border: 1px solid #30363D;
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #161B22 0%, #1C2128 100%);
        border: 1px solid #30363D;
        border-radius: 14px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 0.5rem;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.4);
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8B949E;
        text-transform: uppercase;
        font-weight: 600;
        letter-spacing: 0.08em;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        margin-top: 0.5rem;
    }

    .bar-wrapper { margin-bottom: 1rem; }
    .bar-label {
        font-size: 0.88rem;
        font-weight: 600;
        color: #C9D1D9;
        margin-bottom: 4px;
        display: flex;
        justify-content: space-between;
    }
    .bar-track {
        width: 100%;
        height: 22px;
        background: #21262D;
        border-radius: 8px;
        overflow: hidden;
        border: 1px solid #30363D;
    }
    .bar-fill {
        height: 100%;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 8px;
        font-size: 0.78rem;
        font-weight: 700;
        color: white;
        transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
    }

    .engagement-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 50px;
        font-size: 1rem;
        font-weight: 700;
        margin-top: 8px;
        letter-spacing: 0.03em;
    }

    .glow-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #58A6FF55, transparent);
        margin: 1.5rem 0;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #1F6FEB, #A371F7) !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1.5rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(31, 111, 235, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(31, 111, 235, 0.5) !important;
    }
    .stButton > button {
        background: #21262D !important;
        border: 1px solid #30363D !important;
        border-radius: 10px !important;
        color: #C9D1D9 !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        background: #30363D !important;
        border-color: #58A6FF !important;
        color: #58A6FF !important;
    }

    [data-testid="stFileUploader"] {
        background: #161B22;
        border: 2px dashed #30363D;
        border-radius: 14px;
        transition: border-color 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover { border-color: #58A6FF; }
    [data-testid="stFileUploader"] label { color: #8B949E !important; }

    [data-testid="stCameraInput"] {
        border-radius: 14px;
        overflow: hidden;
        border: 2px solid #30363D;
    }

    .section-heading {
        font-size: 1.2rem;
        font-weight: 700;
        color: #C9D1D9;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #21262D;
    }

    .block-container { padding-top: 2rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Helper Functions ──────────────────────────────────────────────────────────

def get_frame_landmarks(frame: np.ndarray) -> tuple[list | None, list | None]:
    """Extract coordinates and bbox for the first face detected."""
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    if not result.face_landmarks:
        return None, None

    face_landmarks = result.face_landmarks[0]
    coords = []
    x_pixels = []
    y_pixels = []

    for idx in LANDMARKS:
        lm = face_landmarks[idx]
        coords.append(lm.x)
        coords.append(lm.y)
        x_pixels.append(int(lm.x * w))
        y_pixels.append(int(lm.y * h))

    # Bounding Box
    x1, y1 = max(0, min(x_pixels)), max(0, min(y_pixels))
    x2, y2 = min(w, max(x_pixels)), min(h, max(y_pixels))

    # Add 10% padding margin around the face
    mw = int((x2 - x1) * 0.1)
    mh = int((y2 - y1) * 0.1)
    x1 = max(0, x1 - mw)
    y1 = max(0, y1 - mh)
    x2 = min(w, x2 + mw)
    y2 = min(h, y2 + mh)

    return coords, [x1, y1, x2, y2]

def draw_landmarks_on_frame(frame: np.ndarray, landmarks_coords: list) -> np.ndarray:
    """Draws the 94 landmarks as green dots on the frame copy."""
    annotated = frame.copy()
    h, w = frame.shape[:2]
    for i in range(0, len(landmarks_coords), 2):
        x = int(landmarks_coords[i] * w)
        y = int(landmarks_coords[i+1] * h)
        cv2.circle(annotated, (x, y), 2, (0, 255, 0), -1)
    return annotated

def predict_gender_emotion(frame: np.ndarray, bbox: list) -> tuple[list | None, list | None]:
    """Extract face crop, resize to 128x128 gray, and predict gender and emotion."""
    x1, y1, x2, y2 = bbox
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_crop = gray[y1:y2, x1:x2]

    if face_crop.size == 0:
        return None, None

    face_resized = cv2.resize(face_crop, (128, 128)).flatten().reshape(1, -1)

    # Gender prediction (expects [0, 1] scale)
    g_probs = ge_model.predict_proba(face_resized / 255.0)[0].tolist()

    # Emotion prediction (expects raw [0, 255] scale)
    e_probs = em_model["model"].predict_proba(face_resized)[0].tolist()

    return g_probs, e_probs

def sample_frames_uniformly(video_path: Path, n: int = 30) -> list:
    """Read video and slice out exactly 30 uniformly spaced BGR frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []

    indices = np.linspace(0, total_frames - 1, n, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(frame)
        elif frames:
            frames.append(frames[-1].copy())

    cap.release()

    while len(frames) < n:
        frames.append(frames[-1].copy() if frames else np.zeros((480, 640, 3), dtype=np.uint8))

    return frames[:n]

def predict_from_video(video_path: Path) -> dict:
    """Temporal 30-frame sequence prediction pipeline."""
    frames = sample_frames_uniformly(video_path, 30)
    if not frames:
        raise RuntimeError("Failed to extract video frames.")

    video_features = []
    gender_list = []
    emotion_list = []
    last_good_landmarks = None
    annotated_frames = []

    for frame in frames:
        landmarks, bbox = get_frame_landmarks(frame)

        if landmarks is not None:
            ann_frame = draw_landmarks_on_frame(frame, landmarks)
            last_good_landmarks = landmarks
        else:
            if last_good_landmarks is not None:
                ann_frame = draw_landmarks_on_frame(frame, last_good_landmarks)
                landmarks = last_good_landmarks
            else:
                ann_frame = frame.copy()
                landmarks = [0.0] * 188

        annotated_frames.append(ann_frame)
        video_features.extend(landmarks)

        if bbox is not None:
            g_probs, e_probs = predict_gender_emotion(frame, bbox)
            if g_probs is not None:
                gender_list.append(g_probs)
                emotion_list.append(e_probs)

    # Flattened feature scaling & prediction
    X = pd.DataFrame([video_features], columns=FEATURE_COL_NAMES)
    X_scaled = scaler.transform(X)

    prediction = int(et_model.predict(X_scaled)[0])
    proba = et_model.predict_proba(X_scaled)[0]
    confidence = float(proba[prediction - 1])
    all_probs = {int(cls): float(p) for cls, p in zip(et_model.classes_, proba)}

    # Aggregating Demographics & Facial Emotions
    if gender_list:
        mean_g_probs = np.mean(gender_list, axis=0).tolist()
        mean_e_probs = np.mean(emotion_list, axis=0).tolist()

        g_pred = int(np.argmax(mean_g_probs))
        g_label = GENDER_LABELS.get(g_pred, "Unknown")
        g_conf = mean_g_probs[g_pred]

        e_pred = int(np.argmax(mean_e_probs))
        e_label = em_model["labels"][e_pred]
        e_conf = mean_e_probs[e_pred]
    else:
        mean_g_probs = [0.5, 0.5]
        mean_e_probs = [1.0/6.0] * 6
        g_pred, g_label, g_conf = -1, "Unknown", 0.0
        e_pred, e_label, e_conf = -1, "Unknown", 0.0

    return {
        "prediction": prediction,
        "label": ENGAGEMENT_LABELS.get(prediction, "Unknown"),
        "confidence": confidence,
        "all_probs": all_probs,
        "gender": {
            "prediction": g_pred,
            "label": g_label,
            "confidence": g_conf,
            "all_probs": {int(k): float(v) for k, v in enumerate(mean_g_probs)}
        },
        "emotion": {
            "prediction": e_pred,
            "label": e_label,
            "confidence": e_conf,
            "all_probs": {int(k): float(v) for k, v in enumerate(mean_e_probs)}
        },
        "annotated_frames": annotated_frames
    }

def predict_from_image(img_bgr: np.ndarray) -> tuple[dict, np.ndarray]:
    """Single frame inference pipeline (mirrors 30-frame structure)."""
    landmarks, bbox = get_frame_landmarks(img_bgr)
    
    if landmarks is not None:
        ann_img = draw_landmarks_on_frame(img_bgr, landmarks)
    else:
        ann_img = img_bgr.copy()
        landmarks = [0.0] * 188

    # Repeat features 30 times
    video_features = landmarks * 30
    X = pd.DataFrame([video_features], columns=FEATURE_COL_NAMES)
    X_scaled = scaler.transform(X)

    prediction = int(et_model.predict(X_scaled)[0])
    proba = et_model.predict_proba(X_scaled)[0]
    confidence = float(proba[prediction - 1])
    all_probs = {int(cls): float(p) for cls, p in zip(et_model.classes_, proba)}

    g_pred, g_label, g_conf = -1, "Unknown", 0.0
    g_probs = [0.5, 0.5]
    e_pred, e_label, e_conf = -1, "Unknown", 0.0
    e_probs = [1.0/6.0] * 6

    if bbox is not None:
        gp, ep = predict_gender_emotion(img_bgr, bbox)
        if gp is not None:
            g_probs = gp
            e_probs = ep
            g_pred = int(np.argmax(g_probs))
            g_label = GENDER_LABELS.get(g_pred, "Unknown")
            g_conf = g_probs[g_pred]

            e_pred = int(np.argmax(e_probs))
            e_label = em_model["labels"][e_pred]
            e_conf = e_probs[e_pred]

    result = {
        "prediction": prediction,
        "label": ENGAGEMENT_LABELS.get(prediction, "Unknown"),
        "confidence": confidence,
        "all_probs": all_probs,
        "gender": {
            "prediction": g_pred,
            "label": g_label,
            "confidence": g_conf,
            "all_probs": {int(k): float(v) for k, v in enumerate(g_probs)}
        },
        "emotion": {
            "prediction": e_pred,
            "label": e_label,
            "confidence": e_conf,
            "all_probs": {int(k): float(v) for k, v in enumerate(e_probs)}
        }
    }
    return result, ann_img

def render_results(result: dict):
    """Renders the formatted prediction stats, demographics, and probabilities."""
    pred_idx   = result["prediction"]
    pred_label = result["label"]
    confidence = result["confidence"]
    all_probs  = result["all_probs"]
    color      = HEX_COLORS[pred_idx]
    badge_bg   = BADGE_BG[pred_idx]

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted State</div>
            <div class="metric-value" style="color:{color};">{pred_label}</div>
            <span class="engagement-badge"
                  style="background:{badge_bg}; color:{color}; border:1px solid {color}33;">
                Level {pred_idx}
            </span>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Confidence Score</div>
            <div class="metric-value" style="color:#58A6FF;">{confidence * 100:.1f}%</div>
            <span class="engagement-badge"
                  style="background:rgba(88,166,255,0.12); color:#58A6FF;
                         border:1px solid #58A6FF33;">
                ExtraTrees Tuned Classifier
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">👤 Demographics & Sentiment</div>', unsafe_allow_html=True)

    g_col, e_col = st.columns(2)
    gender_info = result.get("gender", {})
    emotion_info = result.get("emotion", {})

    g_label = gender_info.get("label", "Unknown")
    g_conf = gender_info.get("confidence", 0.0)
    e_label = emotion_info.get("label", "Unknown").capitalize()
    e_conf = emotion_info.get("confidence", 0.0)

    g_icon = "👨" if g_label == "Male" else "👩" if g_label == "Female" else "👤"
    e_icons = {
        "angry": "😠", "fear": "😨", "happy": "😊",
        "neutral": "😐", "sad": "😢", "surprise": "😲",
    }
    e_icon = e_icons.get(e_label.lower(), "😶")

    with g_col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Gender</div>
            <div class="metric-value" style="color:#BC8CFF;">{g_icon} {g_label}</div>
            <span class="engagement-badge"
                  style="background:rgba(188,140,255,0.12); color:#BC8CFF; border:1px solid #BC8CFF33;">
                Confidence: {g_conf * 100:.1f}%
            </span>
        </div>
        """, unsafe_allow_html=True)

    with e_col:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Predicted Emotion</div>
            <div class="metric-value" style="color:#00D9FF;">{e_icon} {e_label}</div>
            <span class="engagement-badge"
                  style="background:rgba(0,217,255,0.12); color:#00D9FF; border:1px solid #00D9FF33;">
                Confidence: {e_conf * 100:.1f}%
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
    col_prob_left, col_prob_right = st.columns(2)

    with col_prob_left:
        st.markdown('<div class="section-heading">📊 State Probabilities</div>', unsafe_allow_html=True)
        for cls_idx, label in ENGAGEMENT_LABELS.items():
            prob = all_probs.get(cls_idx, 0.0)
            pct  = prob * 100
            c    = HEX_COLORS[cls_idx]
            g    = BAR_GRAD[cls_idx]
            st.markdown(f"""
            <div class="bar-wrapper">
                <div class="bar-label">
                    <span>{label}</span>
                    <span style="color:{c}; font-weight:700;">{pct:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width:{pct}%; background:{g};">
                        {"" if pct < 10 else f"{pct:.0f}%"}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_prob_right:
        st.markdown('<div class="section-heading">📊 Emotion Probabilities</div>', unsafe_allow_html=True)
        e_labels = em_model["labels"]
        e_all_probs = emotion_info.get("all_probs", {})

        for cls_idx, label in e_labels.items():
            prob = e_all_probs.get(cls_idx, 0.0)
            pct  = prob * 100
            c    = EMOTION_COLORS.get(cls_idx, "#8B949E")
            g    = EMOTION_GRAD.get(cls_idx, "linear-gradient(90deg, #484F58, #8B949E)")
            st.markdown(f"""
            <div class="bar-wrapper">
                <div class="bar-label">
                    <span>{label.capitalize()}</span>
                    <span style="color:{c}; font-weight:700;">{pct:.1f}%</span>
                </div>
                <div class="bar-track">
                    <div class="bar-fill" style="width:{pct}%; background:{g};">
                        {"" if pct < 10 else f"{pct:.0f}%"}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

def compile_annotated_video(frames: list, fps: float = 10) -> Path:
    """Compile frames into a downloadable .mp4 video."""
    temp_dir = tempfile.gettempdir()
    out_path = Path(temp_dir) / "annotated_output.mp4"
    if not frames:
        return out_path

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    for frame in frames:
        writer.write(frame)
    writer.release()
    return out_path

# ── Sidebar Info ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:1rem 0;">
        <div style="font-size:3rem;">🎓</div>
        <div style="font-size:1.3rem; font-weight:800; color:#58A6FF; margin-top:0.3rem;">
            SMART VISION SYSTEM
        </div>
        <div style="font-size:0.82rem; color:#8B949E; margin-top:0.2rem;">
            FaceMesh + ML Inference
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("### 🔍 About")
    st.markdown("""
    Analyzes student engagement/states in real-time from:
    - 🎬 Video clips
    - 🖼️ Images
    - 📸 Webcam capture/Live feed
    
    Built using **MediaPipe FaceMesh (94 landmarks)** and an **ExtraTrees Tuned Classifier** to predict Boredom, Engagement, Confusion, or Frustration.
    """)
    st.divider()
    st.markdown("""
    <div style="font-size:0.85rem; color:#8B949E;">
        <div>🤖 <b>Landmarks:</b> 94 mesh points</div>
        <div>🌲 <b>Core Model:</b> ExtraTrees (Tuned)</div>
        <div>👥 <b>Demographics:</b> Gender + 6 Emotions</div>
    </div>
    """, unsafe_allow_html=True)

# ── Main Header ───────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Smart Vision System</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Detect student engagement and emotion states from video, image, or live webcam.</div>', unsafe_allow_html=True)
st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)

# ── Tabs Setup ────────────────────────────────────────────────────────────────
tab_video, tab_image, tab_snapshot, tab_live = st.tabs([
    "🎬 Video Upload",
    "🖼️ Image Upload",
    "📸 Webcam Snapshot",
    "🎥 Live Webcam Feed"
])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 ─ VIDEO UPLOAD
# ════════════════════════════════════════════════════════════════════════════════
with tab_video:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-heading">📁 Upload Video Clip</div>', unsafe_allow_html=True)
        uploaded_video = st.file_uploader(
            "Upload a student video",
            type=["mp4", "avi", "mov"],
            key="video_uploader"
        )

        if uploaded_video is not None:
            st.video(uploaded_video)

            if st.button("🚀 Analyze Student Video", type="primary", use_container_width=True):
                # Save uploaded file to temp path
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_video.read())
                video_path = Path(tfile.name)

                with st.spinner("Processing video (sampling 30 frames & running FaceMesh)..."):
                    try:
                        result = predict_from_video(video_path)
                        st.session_state["video_result"] = result
                        st.session_state["video_temp_path"] = video_path
                        st.session_state["video_name"] = uploaded_video.name
                        st.success("✅ Analysis completed!")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        if video_path.exists():
                            os.unlink(video_path)

    with col_right:
        st.markdown('<div class="section-heading">📊 Analysis Results</div>', unsafe_allow_html=True)
        if "video_result" in st.session_state:
            res = st.session_state["video_result"]
            render_results(res)

            st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">🎥 Annotated Video Output</div>', unsafe_allow_html=True)

            if st.button("🎬 Generate Annotated Video", use_container_width=True):
                with st.spinner("Compiling annotated video..."):
                    out_p = compile_annotated_video(res["annotated_frames"], fps=10)

                if out_p.exists():
                    st.success("✅ Annotated video generated!")
                    with open(out_p, "rb") as f:
                        v_bytes = f.read()
                    st.download_button(
                        label="📥 Download Annotated Video",
                        data=v_bytes,
                        file_name=f"annotated_{st.session_state['video_name']}",
                        mime="video/mp4",
                        use_container_width=True
                    )
                else:
                    st.error("Failed to generate annotated video.")
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:3rem 1.5rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">🎬</div>
                <div style="color:#8B949E; font-size:1rem;">
                    Upload a video clip on the left and click<br>
                    <b style="color:#58A6FF;">"Analyze Student Video"</b> to see results.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 ─ IMAGE UPLOAD
# ════════════════════════════════════════════════════════════════════════════════
with tab_image:
    col_img_left, col_img_right = st.columns([1, 1], gap="large")

    with col_img_left:
        st.markdown('<div class="section-heading">🖼️ Upload Student Photo</div>', unsafe_allow_html=True)
        uploaded_image = st.file_uploader(
            "Upload image file",
            type=["jpg", "jpeg", "png", "webp"],
            key="image_uploader"
        )

        if uploaded_image is not None:
            # Decode file bytes for OpenCV BGR
            file_bytes = np.frombuffer(uploaded_image.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Original Image", use_container_width=True)

            if st.button("🚀 Analyze Student Image", type="primary", use_container_width=True):
                with st.spinner("Extracting FaceMesh and predicting..."):
                    res, ann_img = predict_from_image(img_bgr)
                    st.session_state["image_result"] = res
                    st.session_state["image_annotated"] = ann_img
                    st.success("✅ Analysis completed!")

    with col_img_right:
        st.markdown('<div class="section-heading">📊 Image Analysis Results</div>', unsafe_allow_html=True)
        if "image_result" in st.session_state:
            render_results(st.session_state["image_result"])

            st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">🖼️ FaceMesh Landmarks Overlay</div>', unsafe_allow_html=True)
            st.image(
                cv2.cvtColor(st.session_state["image_annotated"], cv2.COLOR_BGR2RGB),
                caption="FaceMesh 94 landmarks",
                use_container_width=True
            )
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:3rem 1.5rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">🖼️</div>
                <div style="color:#8B949E; font-size:1rem;">
                    Upload an image on the left and click<br>
                    <b style="color:#58A6FF;">"Analyze Student Image"</b> to see results.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 ─ WEBCAM SNAPSHOT
# ════════════════════════════════════════════════════════════════════════════════
with tab_snapshot:
    col_snap_left, col_snap_right = st.columns([1, 1], gap="large")

    with col_snap_left:
        st.markdown('<div class="section-heading">📸 Capture a Snapshot</div>', unsafe_allow_html=True)
        cam_image = st.camera_input("Take student snapshot", key="camera_widget")

        if cam_image is not None:
            # Decode file bytes for OpenCV BGR
            file_bytes = np.frombuffer(cam_image.getvalue(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if st.button("🚀 Analyze Webcam Snapshot", type="primary", use_container_width=True):
                with st.spinner("Extracting FaceMesh and predicting..."):
                    res, ann_img = predict_from_image(img_bgr)
                    st.session_state["snap_result"] = res
                    st.session_state["snap_annotated"] = ann_img
                    st.success("✅ Analysis completed!")

    with col_snap_right:
        st.markdown('<div class="section-heading">📊 Snapshot Analysis Results</div>', unsafe_allow_html=True)
        if "snap_result" in st.session_state:
            render_results(st.session_state["snap_result"])

            st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
            st.markdown('<div class="section-heading">📸 FaceMesh Landmarks Overlay</div>', unsafe_allow_html=True)
            st.image(
                cv2.cvtColor(st.session_state["snap_annotated"], cv2.COLOR_BGR2RGB),
                caption="Webcam snapshot FaceMesh",
                use_container_width=True
            )
        else:
            st.markdown("""
            <div class="glass-card" style="text-align:center; padding:3rem 1.5rem;">
                <div style="font-size:3rem; margin-bottom:1rem;">📸</div>
                <div style="color:#8B949E; font-size:1rem;">
                    Take a camera snapshot on the left and click<br>
                    <b style="color:#58A6FF;">"Analyze Webcam Snapshot"</b> to see results.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 ─ LIVE WEBCAM FEED
# ════════════════════════════════════════════════════════════════════════════════
with tab_live:
    st.markdown('<div class="section-heading">🎥 Real-time Webcam Feed</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.85rem; color:#8B949E; margin-bottom:1.5rem;">
        Check the checkbox below to enable the live webcam analysis loop.
        The model collects a rolling window of 30 frames to output the temporal engagement prediction.
    </div>
    """, unsafe_allow_html=True)

    run_feed = st.checkbox("Enable Live Webcam Loop", key="run_feed_checkbox")
    
    if run_feed:
        # Establish webcam capture context
        cap = cv2.VideoCapture(0)
        
        # Placeholders
        st_frame = st.empty()
        
        # Rolling queue for 30 frames of landmarks
        landmarks_history = []
        
        while run_feed:
            ret, frame = cap.read()
            if not ret:
                st.error("❌ Failed to access local webcam.")
                break
                
            # Mirror frame for intuitive webcam view
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            
            # Extract landmarks & bounding box
            landmarks, bbox = get_frame_landmarks(frame)
            
            if landmarks is not None:
                ann_frame = draw_landmarks_on_frame(frame, landmarks)
                landmarks_history.append(landmarks)
            else:
                if landmarks_history:
                    ann_frame = draw_landmarks_on_frame(frame, landmarks_history[-1])
                    landmarks_history.append(landmarks_history[-1])
                else:
                    ann_frame = frame.copy()
                    landmarks_history.append([0.0] * 188)
            
            # Bound queue length to 30
            if len(landmarks_history) > 30:
                landmarks_history.pop(0)
                
            # Gender and Emotion inference on single frame
            g_label, e_label = "Unknown", "Unknown"
            g_conf, e_conf = 0.0, 0.0
            if bbox is not None:
                g_probs, e_probs = predict_gender_emotion(frame, bbox)
                if g_probs is not None:
                    g_pred = int(np.argmax(g_probs))
                    g_label = GENDER_LABELS.get(g_pred, "Unknown")
                    g_conf = g_probs[g_pred]

                    e_pred = int(np.argmax(e_probs))
                    e_label = em_model["labels"][e_pred]
                    e_conf = e_probs[e_pred]
            
            # Temporal engagement inference on accumulated history
            engagement_label = "Calibrating (need 30 frames)..."
            engagement_conf = 0.0
            engagement_color = (139, 148, 158)
            
            if len(landmarks_history) == 30:
                flat_history = []
                for item in landmarks_history:
                    flat_history.extend(item)
                
                # Scaler & ExtraTrees prediction
                X = pd.DataFrame([flat_history], columns=FEATURE_COL_NAMES)
                X_scaled = scaler.transform(X)
                
                prediction = int(et_model.predict(X_scaled)[0])
                proba = et_model.predict_proba(X_scaled)[0]
                engagement_label = ENGAGEMENT_LABELS.get(prediction, "Unknown")
                engagement_conf = proba[prediction - 1]
                
                # Map colors for drawing (BGR order)
                c_map = {
                    1: (65, 179, 227),  # Boredom - Amber (RGB: 227, 179, 65 -> BGR: 65, 179, 227)
                    2: (80, 185, 63),   # Engagement - Green (BGR)
                    3: (255, 166, 88),  # Confusion - Blue (BGR)
                    4: (73, 81, 248),   # Frustration - Red (BGR)
                }
                engagement_color = c_map.get(prediction, (255, 255, 255))
            
            # Draw HUD panel on output frame
            cv2.rectangle(ann_frame, (0, 0), (w, 100), (22, 27, 34), -1)
            cv2.putText(
                ann_frame,
                f"Engagement: {engagement_label} ({engagement_conf*100:.0f}%)",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                engagement_color,
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                ann_frame,
                f"Gender: {g_label} ({g_conf*100:.1f}%) | Emotion: {e_label.capitalize()} ({e_conf*100:.1f}%)",
                (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (201, 209, 217),
                2,
                cv2.LINE_AA
            )
            
            # Display image in Streamlit placeholder
            st_frame.image(cv2.cvtColor(ann_frame, cv2.COLOR_BGR2RGB), use_container_width=True)
            
            # A tiny sleep to prevent CPU bottlenecking
            import time
            time.sleep(0.03)
            
        cap.release()
        st_frame.empty()
        st.info("ℹ️ Live webcam feed stopped.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown('<div class="glow-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#484F58; font-size:0.82rem; padding:0.5rem 0 1rem;">
    Built with ❤️ using MediaPipe FaceMesh · ExtraTrees Tuned · Streamlit &nbsp;|&nbsp; DAiSEE Dataset
</div>
""", unsafe_allow_html=True)

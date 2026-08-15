# 🎓 Smart Vision System — Student Engagement Detection

A real-time computer vision system that detects **student engagement states** (Boredom, Engagement, Confusion, Frustration) along with **gender** and **emotion** from video, image, or live webcam feed — built on the [DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) dataset.

**🔗 Live Demo:** [smart-vision-face-system-isfjet3p4yzyr23yotu4fu.streamlit.app](https://smart-vision-face-system-isfjet3p4yzyr23yotu4fu.streamlit.app/)

---

## 📸 Screenshots

### Webcam Snapshot Analysis
![Snapshot Analysis](screenshots/snapshot_analysis.png)

### State & Emotion Probabilities
![Probabilities](screenshots/probabilities.png)

### FaceMesh Landmarks Overlay
![FaceMesh Overlay](screenshots/facemesh_overlay.png)

---

## 🧠 About the Project

This project analyzes a student's facial behavior to predict their engagement level during a learning session — a common problem in online/remote education, where instructors can't gauge student attention in real time.

The system supports four input modes:
- 🎬 **Video Upload** — analyzes a 30-frame temporal sequence from an uploaded clip
- 🖼️ **Image Upload** — single-frame analysis
- 📸 **Webcam Snapshot** — capture and analyze instantly
- 🎥 **Live Webcam Feed** — real-time rolling-window engagement detection

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| Face landmark detection | MediaPipe FaceLandmarker (94 facial landmarks) |
| Engagement classifier | ExtraTrees (Tuned) — trained on 30-frame temporal features |
| Gender classifier | PCA + SVM pipeline (raw 128×128 pixel features) |
| Emotion classifier | RandomForest (raw 128×128 pixel features) |
| Dataset | [DAiSEE](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) (engagement) + Kaggle FER dataset (emotion/gender) |
| Frontend | Streamlit |

## 🔄 Project Workflow

1. **Data Collection** — Downloaded the DAiSEE video dataset (student engagement labels: Boredom, Engagement, Confusion, Frustration)
2. **Label Cleaning** — Extracted dominant labels per video clip
3. **Frame Sampling** — Sampled 30 uniformly-spaced frames per video
4. **Feature Extraction** — Ran MediaPipe FaceMesh on each frame to extract 94 facial landmarks (x, y coordinates)
5. **Video-Level Feature Creation** — Flattened 30-frame landmark sequences into a single feature vector (5,640 features per video)
6. **Model Training & Evaluation** — Trained and compared ExtraTrees, RandomForest, XGBoost classifiers; selected the tuned ExtraTrees model as the final engagement classifier
7. **GUI Development** — Built an interactive Streamlit interface supporting video, image, and live webcam analysis

## 📁 Repository Structure

```
├── GUI/                  # Streamlit app (app.py)
├── Models/               # Trained models (large models stored as .zip, auto-extracted at runtime)
├── Notebooks/            # Full development notebooks (data prep → training → GUI)
├── Reports/              # Feature importance reports
├── Metadata/             # Dataset metadata
└── requirements.txt      # Pinned dependencies
```

## 🚀 Running Locally

```bash
git clone https://github.com/jaisingmeet/SMART-VISION-FACE-SYSTEM.git
cd SMART-VISION-FACE-SYSTEM
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
streamlit run GUI/app.py
```

## 📊 Dataset

- **DAiSEE** (engagement labels): [Official source](https://people.iith.ac.in/vineethnb/resources/daisee/index.html) — not included in this repo due to size; download from the source above.
- **Kaggle FER dataset** (emotion/gender): used to train the demographic classifiers.

## ⚠️ Known Limitations

- The **emotion classifier** uses raw flattened pixel features (not deep-learning based), so its accuracy is noticeably lower than the core engagement model — predictions can be inconsistent, especially in low-light conditions.
- The **Image/Webcam Snapshot** tabs feed a single frame into a model trained on 30-frame temporal sequences (by repeating the frame), so predictions are less reliable than the **Video Upload** tab, which uses genuine temporal data.
- Best results come from the **Video Upload** tab with good lighting and a clearly visible face.

## 👤 Author

Built by **Meet Jaising** — MSc AI/ML, Gujarat University (SESTECH)

# CP-Detect AI
## Early Prediction of Infant Cerebral Palsy Using Pose Estimation

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install flask numpy opencv-python mediapipe ultralytics tensorflow scikit-learn

# 2. Run the app
python run.py

# 3. Open browser
http://localhost:5000

# 4. Login
Email:    doctor@cpdetect.ai
Password: doctor123
```

---

## 📁 Project Structure

```
CP_Major_Project/
├── app.py                    ← Flask backend (all routes)
├── run.py                    ← Entry point
├── requirements.txt
│
├── pose/
│   ├── pose_estimation.py    ← YOLOv8 + BlazePose + AlphaPose
│   └── pose_analysis.py      ← 7 biomechanical feature extraction
│
├── inference/
│   └── predict_cp.py         ← LSTM model + clinical rule engine
│
├── models/
│   ├── lstm_model.py         ← LSTM architecture definition
│   ├── train_lstm.py         ← Training script
│   └── cp_lstm.h5            ← Trained model (generated after training)
│
├── data/
│   ├── infant_pose_dataset.csv ← Training dataset (500 samples)
│   ├── prepare_sequences.py
│   └── history.json          ← Runtime analysis history
│
├── templates/
│   ├── login.html            ← Login page
│   ├── dashboard.html        ← Main dashboard
│   ├── upload.html           ← Upload & analyze
│   ├── pose.html             ← Analysis results (core page)
│   ├── suggestions.html      ← Doctor report
│   ├── history.html          ← All records
│   ├── search.html           ← Search by Infant ID
│   ├── graphs.html           ← Charts & analytics
│   ├── download.html         ← PDF/CSV download
│   ├── help.html             ← Usage guide & FAQ
│   └── logout.html
│
├── static/
│   ├── css/main.css          ← Design system (black + sky blue)
│   ├── uploads/              ← Uploaded images
│   └── pose/                 ← Annotated pose images
│
└── yolov8n-pose.pt           ← YOLOv8 model weights
```

---

## 🤖 AI Models

| Model | Keypoints | Accuracy | Notes |
|-------|-----------|----------|-------|
| YOLOv8 Pose | 17 (COCO) | 89.2% | Fastest |
| BlazePose | 33 → 17 | 92.7% | MediaPipe |
| AlphaPose | 17 (COCO) | 94.1% | Best accuracy |

### Train LSTM Model
```bash
python models/train_lstm.py
```

---

## 🧠 CP Type Classification Rules

| Type | Key Indicators |
|------|----------------|
| Normal | Symmetry < 15°, all angles normal |
| Spastic Hemiplegia | Arm > 130° + Arm diff > 30° |
| Spastic Diplegia | Leg diff > 35°, arm ok |
| Dyskinetic | Symmetry diff > 35° |
| Ataxic | Leg diff > 35° + Head tilt > 15° |
| Mixed CP | Symmetry > 25° + Arm diff > 30° |

---

## 🔐 Demo Credentials

| Role | Email | Password |
|------|-------|----------|
| Doctor | doctor@cpdetect.ai | doctor123 |
| Admin | admin@cpdetect.ai | admin123 |

---

## ⚠️ Disclaimer
This is an early screening research tool. Not FDA/CE cleared.
All results must be verified by a qualified Pediatric Neurologist.

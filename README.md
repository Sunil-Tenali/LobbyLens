# LobbyLens: Privacy-Aware Visitor Analytics & Re-Identification System

LobbyLens is an AI/ML computer vision project for analyzing CCTV-style indoor or lobby video. It detects visitors, generates appearance/face embeddings, assigns anonymized visitor IDs, persists sightings in SQLite, and produces structured event logs for later analysis.

> This is a portfolio/interview project, not a production surveillance system. Use it only on consent-based or demo footage.

---

## Problem Statement

Manual review of lobby, corridor, or entrance videos is slow and inconsistent. LobbyLens explores how an AI/ML pipeline can convert video into explainable visitor analytics: unique visitor count, repeat appearances, event timestamps, and tracking summaries.

The focus is not just model inference. The project demonstrates the full engineering path from video input to detection, embeddings, re-identification, persistence, logging, privacy controls, and evaluation planning.

---

## Why I Built This

I built LobbyLens to understand how real-world ML-backed systems go beyond running a model on a single frame. The project combines computer vision, embedding similarity, tracking, database design, configuration management, structured logging, and privacy-aware engineering.

---

## Use Case

Example use cases:

- Lobby or corridor visitor analytics
- Small-store footfall estimation prototype
- Repeat-visitor detection in consent-based demo videos
- Interview-ready AI/ML systems engineering demonstration

---

## System Architecture

```text
Video Input
    ↓
Frame Sampling / Resizing
    ↓
YOLO Person Detection
    ↓
Face Embedding or Appearance Fallback
    ↓
Cosine Similarity + IoU Tracking
    ↓
Visitor ID Assignment
    ↓
SQLite Persistence
    ↓
JSONL Event Logs / Optional Video Output
    ↓
Evaluation + Interview Explanation
```

---

## ML Pipeline

1. **Detection**  
   YOLOv8 is used to detect people by default. Standard `yolov8n.pt` is a general object detector, not a dedicated face detector.

2. **Embedding Generation**  
   InsightFace is used when a visible face exists inside a detected person crop. If no face is found, the system can use a simple color-histogram fallback for demo tracking.

3. **Re-Identification**  
   Visitor embeddings are compared using cosine similarity. Existing visitor IDs are reused when similarity exceeds the configured threshold.

4. **Tracking Stability**  
   IoU matching is also used to stabilize IDs across nearby frames.

5. **Persistence**  
   SQLite stores visitors, sightings, and processing runs.

---

## Features

- YOLO-based person detection
- InsightFace embedding support
- Optional histogram fallback for demo tracking
- Anonymized visitor labels such as `Visitor-001`
- Cosine similarity based re-identification
- IoU-assisted short-term tracking
- Config-driven thresholds and paths
- CLI support for video path, display, and output saving
- SQLite database with visitors, sightings, and runs
- JSONL structured event logging
- Cooldown-based logging to avoid repeated events every frame
- Privacy mode to avoid saving raw crops by default
- Optional annotated output video
- Documentation for architecture, evaluation, and interviews

---

## Tech Stack

- Python
- OpenCV
- YOLOv8 / Ultralytics
- InsightFace
- NumPy
- SQLite
- JSON Lines logging
- Optional Streamlit dashboard placeholder

---

## Folder Structure

```text
LobbyLens/
├── main.py
├── app.py
├── config.json
├── sample_config.json
├── requirements.txt
├── README.md
├── .gitignore
│
├── utils/
│   ├── detector.py
│   ├── recognizer.py
│   ├── tracker.py
│   ├── db.py
│   ├── logger.py
│   └── analytics.py
│
├── docs/
│   ├── architecture.md
│   ├── evaluation.md
│   └── interview_notes.md
│
├── data/       # local videos, ignored by Git
├── models/     # local model weights, ignored by Git
└── outputs/    # runtime outputs, ignored by Git
```

---

## How to Run

### 1. Create environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add model weights

Download YOLOv8n weights and place them here:

```text
models/yolov8n.pt
```

### 4. Add a local demo video

Place a consent-based or synthetic demo video here:

```text
data/sample.mp4
```

### 5. Run

```bash
python main.py --config config.json --video data/sample.mp4
```

With preview window:

```bash
python main.py --config config.json --video data/sample.mp4 --display
```

Save annotated output video:

```bash
python main.py --config config.json --video data/sample.mp4 --save-output
```

---

## Configuration

Key settings in `config.json`:

```json
{
  "frame_skip": 3,
  "confidence_threshold": 0.35,
  "embedding_similarity_threshold": 0.45,
  "privacy_mode": true,
  "save_crops": false,
  "log_cooldown_seconds": 5,
  "target_classes": ["person"]
}
```

Important threshold tradeoff:

- Lower similarity threshold: fewer missed matches, but more risk of merging different people.
- Higher similarity threshold: fewer false matches, but more duplicate visitor IDs.

---

## Database Design

LobbyLens stores three main tables:

### visitors

Stores one row per anonymized visitor ID.

### sightings

Stores frame-level or event-level appearances of visitors.

### runs

Stores processing metadata such as video source, FPS, frame skip, and thresholds.

---

## Output Structure

After running, outputs may include:

```text
outputs/
├── lobbylens.db
├── events.jsonl
└── lobbylens_output.mp4
```

Raw crops are disabled by default for privacy.

---

## Evaluation Plan

Metrics to measure on a manually labeled sample video:

| Metric | Why It Matters |
|---|---|
| Actual unique visitors | Ground truth count |
| Predicted unique visitors | System estimate |
| Duplicate IDs | Same person assigned multiple IDs |
| Missed visitors | People not detected/tracked |
| False detections | Non-visitors counted incorrectly |
| ID switches | Tracking stability issue |
| FPS | Runtime performance |

Do not claim production accuracy until these are measured.

---

## Current Limitations

- `yolov8n.pt` is a general person detector, not a face detector.
- InsightFace embeddings require visible faces and may fail on blurry, side-facing, or occluded people.
- Histogram fallback is only a lightweight demo aid, not a real re-identification model.
- The current tracker is simple and should be replaced with ByteTrack/DeepSORT for stronger production-style tracking.
- Evaluation metrics must be measured on labeled footage before making accuracy claims.

---

## Privacy and Ethics

LobbyLens is designed as a consent-based demo project. Privacy-aware choices include:

- anonymized visitor IDs
- disabled crop saving by default
- privacy mode enabled by default
- structured logs instead of raw image storage
- optional blurring if crops are saved
- explicit limitations around surveillance use

---

## Interview Talking Points

Use this project to discuss:

- detection vs recognition vs tracking
- why YOLOv8n is not a face detector
- how embeddings represent identity or appearance
- cosine similarity and threshold tuning
- ID switches and duplicate visitor IDs
- database-backed ML systems
- privacy-aware ML logging
- evaluation metrics for computer vision systems

---

## Future Improvements

- Replace histogram fallback with a proper person re-identification model
- Add ByteTrack or DeepSORT
- Add a dedicated face detector
- Add a Streamlit dashboard
- Add labeled test clips and metrics
- Add Docker support
- Add unit tests for tracker, logger, and database modules

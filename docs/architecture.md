# LobbyLens Architecture

LobbyLens is organized as a modular AI/ML video-processing pipeline.

## Data Flow

```text
Video Input
  → Frame Sampling
  → Person Detection
  → Embedding Generation
  → Visitor Tracking/Re-ID
  → Database Persistence
  → Structured Event Logs
  → Analytics Summary
```

## Components

### `main.py`

Coordinates the full pipeline. It loads configuration, validates local paths, opens the video, processes frames, draws annotations, writes logs, and prints a final summary.

### `utils/detector.py`

Wraps YOLO inference and returns structured detection objects:

- bounding box
- confidence
- class ID
- class name

The default target class is `person`.

### `utils/recognizer.py`

Attempts to generate embeddings from detected person crops. It uses InsightFace when faces are visible and optionally falls back to a simple color histogram.

### `utils/tracker.py`

Assigns stable anonymized visitor IDs. It combines cosine similarity over embeddings with IoU-based short-term matching.

### `utils/db.py`

Stores visitors, sightings, and processing runs in SQLite.

### `utils/logger.py`

Writes JSONL event logs with cooldown logic. Privacy mode prevents raw crop saving by default.

### `utils/analytics.py`

Contains simple helpers for line-crossing and run summaries.

## Extension Points

- Replace YOLOv8n with a face detector or custom detector.
- Replace histogram fallback with a trained person re-ID model.
- Replace simple tracker with ByteTrack or DeepSORT.
- Add a Streamlit dashboard for visualization.

# LobbyLens Interview Notes

## 1. Detection vs Recognition vs Tracking

Detection finds people in a frame. Recognition or re-identification decides whether a detected person matches someone seen before. Tracking keeps identity stable across frames.

## 2. Why YOLOv8n Is Not a Face Detector

The default YOLOv8n model is trained for general object detection on classes such as person, car, dog, etc. It detects people, not faces specifically. For face detection, use RetinaFace, InsightFace detection, or a YOLO face model.

## 3. Embeddings

An embedding is a numerical vector that represents visual identity or appearance. Similar-looking examples should have closer vectors.

## 4. Cosine Similarity

Cosine similarity compares the direction of two vectors. It is commonly used for normalized embeddings because it focuses on similarity of representation rather than raw vector magnitude.

## 5. Threshold Tuning

A lower threshold can match more repeat appearances but may merge different people. A higher threshold reduces false matches but can create duplicate IDs for the same person.

## 6. ID Switches

ID switches happen when the system changes a person’s assigned ID during tracking. Causes include blur, occlusion, poor lighting, pose changes, and weak embeddings.

## 7. Frame Skipping

Frame skipping improves speed by processing fewer frames, but too much skipping can hurt tracking continuity.

## 8. Database Persistence

Persisting visitors and embeddings allows the system to recognize repeat visitors across processing runs instead of starting from zero every time.

## 9. Privacy

Since the project processes people in video, discuss consent, anonymized IDs, avoiding raw image storage, crop blurring, and limited retention.

## 10. How to Explain LobbyLens in 60 Seconds

LobbyLens is a privacy-aware computer vision pipeline for visitor analytics. It uses YOLO-based person detection, InsightFace embedding support, cosine similarity matching, IoU-assisted tracking, SQLite persistence, and structured event logging. I built it to show how ML systems are engineered beyond raw inference: configuration, tracking stability, database design, privacy controls, and evaluation planning.

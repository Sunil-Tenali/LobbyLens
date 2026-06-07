"""Embedding generation for detected visitors.

InsightFace works best on aligned face crops. Because LobbyLens uses YOLO person
detection by default, not every person crop will contain a clear face. This
module attempts face embeddings first and can optionally fall back to a simple
color-histogram appearance embedding for tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import cv2
import numpy as np

try:
    from insightface.app import FaceAnalysis
except Exception:  # pragma: no cover - useful when installing lightweight deps
    FaceAnalysis = None

from utils.detector import Detection


@dataclass
class VisitorEmbedding:
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    confidence: float
    source: str  # "face" or "histogram" (legacy compatibility)
    embedding_type: str = "unknown"  # "face" | "histogram"
    model_name: str = "unknown"  # "buffalo_l" | "hsv_histogram"
    embedding_dim: int = 0  # 512 or 256


def _safe_normalize(vector: np.ndarray) -> Optional[np.ndarray]:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or not np.isfinite(norm):
        return None
    return vector.astype("float32") / norm


class VisitorRecognizer:
    """Generates visitor embeddings from detection crops."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.use_face_embeddings = bool(self.config.get("use_face_embeddings", True))
        self.use_histogram_fallback = bool(self.config.get("use_histogram_fallback", True))
        self.face_model = None

        if self.use_face_embeddings and FaceAnalysis is not None:
            self.face_model = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            self.face_model.prepare(ctx_id=0)

    def _crop(self, frame, bbox: tuple[int, int, int, int]):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def _face_embedding(self, crop) -> Optional[np.ndarray]:
        """Extract face embedding using InsightFace buffalo_l model (512-dim)."""
        if self.face_model is None:
            return None
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            faces = self.face_model.get(rgb)
        except Exception:
            return None

        if not faces:
            return None

        # Use the highest-confidence face in the crop.
        best_face = max(faces, key=lambda face: getattr(face, "det_score", 0.0))
        if getattr(best_face, "det_score", 0.0) < 0.4:
            return None
        
        return _safe_normalize(best_face.embedding)

    def _histogram_embedding(self, crop) -> Optional[np.ndarray]:
        """Lightweight non-biometric appearance fallback for demo tracking.

        This is not a substitute for real person re-identification. It helps keep
        IDs stable in simple videos when a face embedding cannot be extracted.
        Returns 256-dimensional HSV histogram (8×8×4 bins).
        """
        try:
            resized = cv2.resize(crop, (64, 128))
            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256])
            hist_256d = hist.flatten()
            return _safe_normalize(hist_256d)
        except Exception:
            return None

    def generate_embeddings(self, frame, detections: Iterable[Detection]) -> List[VisitorEmbedding]:
        """Generate one embedding per usable detection."""
        embeddings: list[VisitorEmbedding] = []

        for detection in detections:
            crop = self._crop(frame, detection.bbox)
            if crop is None:
                continue

            # Try face embedding first
            embedding = self._face_embedding(crop)
            embedding_type = "face"
            model_name = "buffalo_l"
            embedding_dim = 512

            # Fall back to histogram if face fails
            if embedding is None and self.use_histogram_fallback:
                embedding = self._histogram_embedding(crop)
                embedding_type = "histogram"
                model_name = "hsv_histogram"
                embedding_dim = 256

            if embedding is None:
                continue

            embeddings.append(
                VisitorEmbedding(
                    embedding=embedding,
                    bbox=detection.bbox,
                    confidence=detection.confidence,
                    source=embedding_type,  # Legacy compatibility
                    embedding_type=embedding_type,
                    model_name=model_name,
                    embedding_dim=len(embedding),  # Validate actual dimension
                )
            )

        return embeddings



FaceRecognizer = VisitorRecognizer

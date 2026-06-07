"""Tracking and re-identification logic for LobbyLens."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from utils.recognizer import VisitorEmbedding


def safe_cosine_similarity(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Return cosine similarity between normalized vectors.
    
    Returns None if vectors are incompatible (different dimension, zero-norm, or non-finite).
    This is a pure numerical helper - semantic checking (type/model compatibility)
    must be done by the caller.
    """
    if a.shape != b.shape:
        return None
    
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not np.isfinite(denom):
        return None
    return float(np.dot(a, b) / denom)


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union for short-term bbox continuity."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return 0.0 if union == 0 else inter_area / union


@dataclass
class Track:
    """Visitor track that may contain both face and appearance embeddings.
    
    Face embeddings (buffalo_l, 512-dim) are for persistent identity matching.
    Appearance embeddings (histogram, 256-dim) are for temporary within-video tracking.
    
    Invariants:
    - Never average face embedding with histogram embedding
    - Never compare face embedding with histogram embedding
    - Never overwrite face embedding with histogram embedding (or vice versa)
    """
    visitor_id: str
    latest_bbox: tuple[int, int, int, int]
    first_seen_frame: int
    last_seen_frame: int
    sightings_count: int = 1
    
    # Face embedding (persistent identity, 512-dim, buffalo_l model)
    face_embedding: Optional[np.ndarray] = None
    face_model: str = "unknown"
    
    # Appearance embedding (temporary session tracking, 256-dim, histogram)
    appearance_embedding: Optional[np.ndarray] = None
    appearance_model: str = "unknown"
    appearance_dim: int = 0

    def update(
        self, 
        embedding: np.ndarray, 
        bbox: tuple[int, int, int, int], 
        frame_id: int, 
        embedding_type: str,
        model_name: str,
        embedding_dim: int
    ) -> None:
        """Update track with new embedding (face or appearance, NOT mixed)."""
        
        if embedding_type == "face" and model_name == "buffalo_l":
            # Update face embedding only (weighted running average)
            if self.face_embedding is None:
                self.face_embedding = embedding.astype("float32")
            else:
                updated = (self.face_embedding * self.sightings_count + embedding) / (self.sightings_count + 1)
                norm = np.linalg.norm(updated)
                if norm > 0:
                    updated = updated / norm
                self.face_embedding = updated.astype("float32")
            self.face_model = model_name
        
        elif embedding_type == "histogram" and model_name == "hsv_histogram":
            # Update appearance embedding only (weighted running average)
            if self.appearance_embedding is None:
                self.appearance_embedding = embedding.astype("float32")
            else:
                updated = (self.appearance_embedding * self.sightings_count + embedding) / (self.sightings_count + 1)
                norm = np.linalg.norm(updated)
                if norm > 0:
                    updated = updated / norm
                self.appearance_embedding = updated.astype("float32")
            self.appearance_model = model_name
            self.appearance_dim = embedding_dim
        
        self.latest_bbox = bbox
        self.last_seen_frame = frame_id
        self.sightings_count += 1

    def as_dict(self) -> dict[str, Any]:
        """Export track to dictionary for database/logging."""
        result = {
            "id": self.visitor_id,
            "visitor_id": self.visitor_id,
            "bbox": self.latest_bbox,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "sightings_count": self.sightings_count,
        }
        
        # Include face embedding if available
        if self.face_embedding is not None:
            result["face_embedding"] = self.face_embedding
            result["embedding_type"] = "face"
            result["embedding_model"] = self.face_model
            result["embedding_dim"] = 512
        
        # Include appearance embedding if available (but not for DB persistence)
        if self.appearance_embedding is not None:
            result["appearance_embedding"] = self.appearance_embedding
        
        return result


class VisitorTracker:
    """Semantic visitor tracker that keeps face and appearance embeddings separate.
    
    - Face embeddings (buffalo_l, 512-dim) for persistent identity matching
    - Appearance embeddings (histogram, 256-dim) for temporary within-video tracking
    - Never compares face-to-histogram, never mixes feature spaces
    - Uses IoU only for within-frame continuity, not identity matching
    """

    def __init__(self, config: dict[str, Any] | None = None, known_visitors: dict[str, np.ndarray] | None = None):
        self.config = config or {}
        # Separate thresholds for different feature types
        self.face_sim_threshold = float(self.config.get("face_similarity_threshold", 0.45))
        self.histogram_sim_threshold = float(self.config.get("histogram_similarity_threshold", 0.40))
        self.iou_threshold = float(self.config.get("iou_similarity_threshold", 0.30))
        
        self.frame_count = 0
        self.tracks: list[Track] = []
        self.next_id = 1

        # Initialize with known face visitors from database
        if known_visitors:
            for visitor_id, embedding in known_visitors.items():
                self.tracks.append(
                    Track(
                        visitor_id=visitor_id,
                        latest_bbox=(0, 0, 0, 0),
                        first_seen_frame=0,
                        last_seen_frame=0,
                        sightings_count=1,
                        face_embedding=embedding.astype("float32"),
                        face_model="buffalo_l",
                        appearance_embedding=None,
                        appearance_model="unknown",
                    )
                )
                try:
                    number = int(visitor_id.split("-")[-1])
                    self.next_id = max(self.next_id, number + 1)
                except Exception:
                    pass

    def _new_visitor_id(self) -> str:
        visitor_id = f"Visitor-{self.next_id:03d}"
        self.next_id += 1
        return visitor_id

    def _find_match(self, item: VisitorEmbedding) -> Optional[Track]:
        """Match embeddings only within the same feature space (face-to-face or histogram-to-histogram).
        
        Returns the best matching track, or None if no suitable match found.
        """
        best_track = None
        best_score = -1.0
        threshold = -1.0
        
        # Select threshold based on embedding type
        if item.embedding_type == "face":
            threshold = self.face_sim_threshold
        elif item.embedding_type == "histogram":
            threshold = self.histogram_sim_threshold
        else:
            return None  # Unknown type, no match
        
        for track in self.tracks:
            sim_score = -1.0
            
            # Match face-to-face ONLY
            if item.embedding_type == "face" and track.face_embedding is not None:
                if item.model_name == track.face_model:
                    sim = safe_cosine_similarity(item.embedding, track.face_embedding)
                    if sim is not None:
                        sim_score = sim
            
            # Match histogram-to-histogram ONLY (temporary within-video)
            elif item.embedding_type == "histogram" and track.appearance_embedding is not None:
                if item.model_name == track.appearance_model:
                    sim = safe_cosine_similarity(item.embedding, track.appearance_embedding)
                    if sim is not None:
                        sim_score = sim
            
            # Use IoU only for within-frame spatial continuity (both types)
            iou_score = iou(item.bbox, track.latest_bbox) if track.latest_bbox != (0, 0, 0, 0) else 0.0
            
            # Combined score: prefer embedding similarity, but allow IoU as tiebreaker
            combined_score = max(sim_score, iou_score if iou_score >= self.iou_threshold else -1.0)
            
            if combined_score > best_score and (sim_score >= threshold or iou_score >= self.iou_threshold):
                best_score = combined_score
                best_track = track
        
        return best_track

    def update(self, embeddings: Iterable[VisitorEmbedding], frame_id: int | None = None) -> list[dict[str, Any]]:
        """Update tracker with new embeddings and return current tracked visitors."""
        if frame_id is None:
            self.frame_count += 1
            frame_id = self.frame_count
        else:
            self.frame_count = frame_id

        tracked: list[dict[str, Any]] = []
        for item in embeddings:
            match = self._find_match(item)

            if match is None:
                # Create new track
                match = Track(
                    visitor_id=self._new_visitor_id(),
                    latest_bbox=item.bbox,
                    first_seen_frame=frame_id,
                    last_seen_frame=frame_id,
                    sightings_count=1,
                    face_embedding=item.embedding.astype("float32") if item.embedding_type == "face" else None,
                    face_model="buffalo_l" if item.embedding_type == "face" else "unknown",
                    appearance_embedding=item.embedding.astype("float32") if item.embedding_type == "histogram" else None,
                    appearance_model="hsv_histogram" if item.embedding_type == "histogram" else "unknown",
                    appearance_dim=item.embedding_dim if item.embedding_type == "histogram" else 0,
                )
                self.tracks.append(match)
            else:
                # Update existing track
                match.update(
                    item.embedding,
                    item.bbox,
                    frame_id,
                    item.embedding_type,
                    item.model_name,
                    item.embedding_dim,
                )

            output = match.as_dict()
            output["confidence"] = item.confidence
            output["embedding_source"] = item.source  # Legacy compatibility
            tracked.append(output)

        return tracked


FaceTracker = VisitorTracker

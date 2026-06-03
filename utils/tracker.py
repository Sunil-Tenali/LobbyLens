"""Tracking and re-identification logic for LobbyLens."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from utils.recognizer import VisitorEmbedding


def safe_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return cosine similarity while guarding against zero vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or not np.isfinite(denom):
        return -1.0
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
    visitor_id: str
    avg_embedding: np.ndarray
    latest_bbox: tuple[int, int, int, int]
    first_seen_frame: int
    last_seen_frame: int
    sightings_count: int = 1
    embedding_source: str = "unknown"

    def update(self, embedding: np.ndarray, bbox: tuple[int, int, int, int], frame_id: int, source: str) -> None:
        # Weighted running average keeps the ID stable while adapting over time.
        updated = (self.avg_embedding * self.sightings_count + embedding) / (self.sightings_count + 1)
        norm = np.linalg.norm(updated)
        if norm > 0:
            updated = updated / norm
        self.avg_embedding = updated.astype("float32")
        self.latest_bbox = bbox
        self.last_seen_frame = frame_id
        self.sightings_count += 1
        self.embedding_source = source

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.visitor_id,
            "visitor_id": self.visitor_id,
            "bbox": self.latest_bbox,
            "embedding": self.avg_embedding,
            "first_seen_frame": self.first_seen_frame,
            "last_seen_frame": self.last_seen_frame,
            "sightings_count": self.sightings_count,
            "embedding_source": self.embedding_source,
        }


class VisitorTracker:
    """Simple embedding + IoU visitor tracker.

    Cosine similarity compares the direction of two embedding vectors. Higher
    thresholds reduce false matches but can create duplicate IDs for the same
    person. Lower thresholds improve recall but risk merging different visitors.
    """

    def __init__(self, config: dict[str, Any] | None = None, known_visitors: dict[str, np.ndarray] | None = None):
        self.config = config or {}
        self.sim_threshold = float(self.config.get("embedding_similarity_threshold", 0.45))
        self.iou_threshold = float(self.config.get("iou_similarity_threshold", 0.30))
        self.frame_count = 0
        self.tracks: list[Track] = []
        self.next_id = 1

        if known_visitors:
            for visitor_id, embedding in known_visitors.items():
                self.tracks.append(
                    Track(
                        visitor_id=visitor_id,
                        avg_embedding=embedding.astype("float32"),
                        latest_bbox=(0, 0, 0, 0),
                        first_seen_frame=0,
                        last_seen_frame=0,
                        sightings_count=1,
                        embedding_source="database",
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
        best_track = None
        best_score = -1.0

        for track in self.tracks:
            sim_score = safe_cosine_similarity(item.embedding, track.avg_embedding)
            iou_score = iou(item.bbox, track.latest_bbox) if track.latest_bbox != (0, 0, 0, 0) else 0.0

            # Embeddings are primary; IoU helps stabilize adjacent frames.
            combined_score = max(sim_score, iou_score if iou_score >= self.iou_threshold else -1.0)
            if combined_score > best_score and (sim_score >= self.sim_threshold or iou_score >= self.iou_threshold):
                best_score = combined_score
                best_track = track

        return best_track

    def update(self, embeddings: Iterable[VisitorEmbedding], frame_id: int | None = None) -> list[dict[str, Any]]:
        if frame_id is None:
            self.frame_count += 1
            frame_id = self.frame_count
        else:
            self.frame_count = frame_id

        tracked: list[dict[str, Any]] = []
        for item in embeddings:
            match = self._find_match(item)

            if match is None:
                match = Track(
                    visitor_id=self._new_visitor_id(),
                    avg_embedding=item.embedding.astype("float32"),
                    latest_bbox=item.bbox,
                    first_seen_frame=frame_id,
                    last_seen_frame=frame_id,
                    sightings_count=1,
                    embedding_source=item.source,
                )
                self.tracks.append(match)
            else:
                match.update(item.embedding, item.bbox, frame_id, item.source)

            output = match.as_dict()
            output["confidence"] = item.confidence
            tracked.append(output)

        return tracked


# Backward-compatible class name for the original project.
FaceTracker = VisitorTracker

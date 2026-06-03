"""Visitor/person detection utilities for LobbyLens.

The default YOLOv8n model is a general object detector, not a dedicated face
model. Therefore this project treats detection as *person/visitor detection* by
default. Face embeddings are extracted later from the detected person crops when
a visible face is found.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List

from ultralytics import YOLO


@dataclass
class Detection:
    """Structured detector output used by the rest of the pipeline."""

    bbox: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "confidence": self.confidence,
            "class_id": self.class_id,
            "class_name": self.class_name,
        }


class VisitorDetector:
    """YOLO-based detector for visitor analytics.

    By default, this filters detections to the COCO `person` class. For true
    face-only detection, replace the model with a face detector such as
    RetinaFace, InsightFace detection, or a YOLO face model.
    """

    def __init__(self, config: dict[str, Any]):
        self.model = YOLO(config["model_path"])
        self.conf_threshold = float(config.get("confidence_threshold", 0.35))
        self.target_classes = set(config.get("target_classes", ["person"]))
        self.min_box_size = int(config.get("min_box_size", 20))

    def _class_allowed(self, class_id: int, class_name: str) -> bool:
        if not self.target_classes:
            return True
        return class_name in self.target_classes or class_id in self.target_classes

    def detect_people(self, frame) -> List[Detection]:
        """Return person/visitor detections for a frame."""
        results = self.model.predict(source=frame, conf=self.conf_threshold, verbose=False)
        detections: list[Detection] = []

        for result in results:
            names = result.names or getattr(self.model, "names", {})
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                width, height = x2 - x1, y2 - y1
                if width < self.min_box_size or height < self.min_box_size:
                    continue

                class_id = int(box.cls[0]) if box.cls is not None else -1
                class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
                confidence = float(box.conf[0]) if box.conf is not None else 0.0

                if self._class_allowed(class_id, class_name):
                    detections.append(
                        Detection(
                            bbox=(x1, y1, x2, y2),
                            confidence=confidence,
                            class_id=class_id,
                            class_name=class_name,
                        )
                    )

        return detections

    # Backward-compatible alias for older code.
    def detect_faces(self, frame):
        return [det.bbox for det in self.detect_people(frame)]


# Backward-compatible class name for the original project.
FaceDetector = VisitorDetector

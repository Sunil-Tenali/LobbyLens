"""Privacy-aware structured event logging for LobbyLens."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2


class EventLogger:
    def __init__(self, config: dict[str, Any]):
        self.output_dir = Path(config.get("output_dir", "outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.entries_dir = self.output_dir / "entries"
        self.entries_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "events.jsonl"

        self.save_crops = bool(config.get("save_crops", False))
        self.privacy_mode = bool(config.get("privacy_mode", True))
        self.blur_saved_faces = bool(config.get("blur_saved_faces", True))
        self.cooldown = timedelta(seconds=float(config.get("log_cooldown_seconds", 5)))
        self.last_logged: dict[str, datetime] = {}

    def _should_log(self, visitor_id: str, now: datetime) -> bool:
        last = self.last_logged.get(visitor_id)
        return last is None or now - last >= self.cooldown

    def _save_crop(self, frame, visitor: dict[str, Any], timestamp: str) -> str | None:
        if not self.save_crops or self.privacy_mode:
            return None

        x1, y1, x2, y2 = visitor["bbox"]
        crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if crop.size == 0:
            return None

        if self.blur_saved_faces:
            crop = cv2.GaussianBlur(crop, (31, 31), 0)

        date_dir = self.entries_dir / datetime.now().strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        file_path = date_dir / f"{visitor['visitor_id']}_{timestamp}.jpg"
        cv2.imwrite(str(file_path), crop)
        return str(file_path)

    def log_events(self, frame, tracked_visitors: list[dict[str, Any]], frame_id: int, event_type: str = "sighting") -> list[dict[str, Any]]:
        """Write deduplicated JSONL events and optionally save privacy-safe crops."""
        now = datetime.now()
        timestamp = now.isoformat(timespec="seconds")
        saved_events: list[dict[str, Any]] = []

        with self.log_path.open("a", encoding="utf-8") as file:
            for visitor in tracked_visitors:
                visitor_id = visitor["visitor_id"]
                if not self._should_log(visitor_id, now):
                    continue

                image_path = self._save_crop(frame, visitor, timestamp.replace(":", "-"))
                event = {
                    "timestamp": timestamp,
                    "visitor_id": visitor_id,
                    "frame_id": int(frame_id),
                    "bbox": list(map(int, visitor["bbox"])),
                    "confidence": float(visitor.get("confidence", 0.0)),
                    "event_type": event_type,
                    "embedding_source": visitor.get("embedding_source", "unknown"),
                    "image_path": image_path,
                }
                file.write(json.dumps(event) + "\n")
                self.last_logged[visitor_id] = now
                saved_events.append(event)

        return saved_events

"""Simple analytics helpers for LobbyLens."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EntryLineCounter:
    """Counts simple line-crossing events based on bbox center movement."""

    enabled: bool = False
    orientation: str = "horizontal"
    position_ratio: float = 0.55
    previous_positions: dict[str, float] = field(default_factory=dict)
    counted_visitors: set[str] = field(default_factory=set)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "EntryLineCounter":
        entry_line = config.get("entry_line", {}) or {}
        return cls(
            enabled=bool(entry_line.get("enabled", False)),
            orientation=str(entry_line.get("orientation", "horizontal")),
            position_ratio=float(entry_line.get("position", 0.55)),
        )

    def _center_value(self, bbox: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = bbox
        if self.orientation == "vertical":
            return (x1 + x2) / 2
        return (y1 + y2) / 2

    def update(self, visitor: dict[str, Any], frame_shape) -> bool:
        """Return True when a visitor crosses the configured entry line."""
        if not self.enabled:
            return False

        height, width = frame_shape[:2]
        line_value = width * self.position_ratio if self.orientation == "vertical" else height * self.position_ratio
        visitor_id = visitor["visitor_id"]
        current = self._center_value(visitor["bbox"])
        previous = self.previous_positions.get(visitor_id)
        self.previous_positions[visitor_id] = current

        if previous is None or visitor_id in self.counted_visitors:
            return False

        crossed = (previous < line_value <= current) or (current < line_value <= previous)
        if crossed:
            self.counted_visitors.add(visitor_id)
        return crossed


def compute_basic_summary(processed_frames: int, elapsed_seconds: float, unique_visitors: int, total_sightings: int) -> dict[str, float | int]:
    fps = processed_frames / elapsed_seconds if elapsed_seconds > 0 else 0.0
    return {
        "processed_frames": processed_frames,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "fps": round(fps, 2),
        "unique_visitors": unique_visitors,
        "total_sightings": total_sightings,
    }

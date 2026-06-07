"""SQLite persistence for LobbyLens visitors, sightings, and processing runs."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np


class VisitorDatabase:
    def __init__(self, db_path: str):
        self.db_path = db_path
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.create_tables()

    def create_tables(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS visitors (
                visitor_id TEXT PRIMARY KEY,
                first_seen TEXT,
                last_seen TEXT,
                total_sightings INTEGER DEFAULT 0,
                avg_embedding TEXT,
                embedding_type TEXT DEFAULT 'unknown',
                embedding_model TEXT DEFAULT 'unknown',
                embedding_dim INTEGER DEFAULT 0,
                exemplar_image_path TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sightings (
                sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                visitor_id TEXT,
                timestamp TEXT,
                frame_id INTEGER,
                bbox_x1 INTEGER,
                bbox_y1 INTEGER,
                bbox_x2 INTEGER,
                bbox_y2 INTEGER,
                confidence REAL,
                event_type TEXT,
                FOREIGN KEY(visitor_id) REFERENCES visitors(visitor_id)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_source TEXT,
                started_at TEXT,
                completed_at TEXT,
                processed_frames INTEGER,
                unique_visitors INTEGER,
                fps REAL,
                frame_skip INTEGER,
                confidence_threshold REAL,
                embedding_similarity_threshold REAL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sightings_visitor_id ON sightings(visitor_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sightings_timestamp ON sightings(timestamp)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_visitors_last_seen ON visitors(last_seen)")
        self.conn.commit()

    def start_run(self, video_source: str, config: dict[str, Any]) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT INTO runs (
                video_source, started_at, frame_skip, confidence_threshold,
                embedding_similarity_threshold
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                video_source,
                datetime.now().isoformat(timespec="seconds"),
                int(config.get("frame_skip", 1)),
                float(config.get("confidence_threshold", 0.35)),
                float(config.get("embedding_similarity_threshold", 0.45)),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def complete_run(self, run_id: int, processed_frames: int, unique_visitors: int, fps: float) -> None:
        self.conn.execute(
            """
            UPDATE runs
            SET completed_at=?, processed_frames=?, unique_visitors=?, fps=?
            WHERE run_id=?
            """,
            (datetime.now().isoformat(timespec="seconds"), processed_frames, unique_visitors, fps, run_id),
        )
        self.conn.commit()

    def load_known_visitors(self) -> dict[str, np.ndarray]:
        """Load known face visitors from database.
        
        Only loads face embeddings (buffalo_l model, 512-dim).
        Histogram embeddings are temporary session tracks and not persisted.
        """
        cur = self.conn.cursor()
        rows = cur.execute(
            "SELECT visitor_id, avg_embedding, embedding_dim FROM visitors "
            "WHERE avg_embedding IS NOT NULL AND embedding_model='buffalo_l' AND embedding_dim=512"
        ).fetchall()
        
        visitors: dict[str, np.ndarray] = {}
        for row in rows:
            try:
                vector = np.array(json.loads(row["avg_embedding"]), dtype="float32")
                # Validate dimension is exactly 512
                if len(vector) != 512:
                    continue
                norm = np.linalg.norm(vector)
                if norm > 0:
                    visitors[row["visitor_id"]] = vector / norm
            except Exception:
                continue
        
        return visitors

    def upsert_visitor(self, visitor: dict[str, Any], exemplar_image_path: str | None = None) -> None:
        """Save visitor to database. Only saves face embeddings for persistent identity.
        
        Histogram-only tracks are not saved (remain temporary session tracks).
        """
        # Only save if we have a face embedding
        face_embedding = visitor.get("face_embedding")
        embedding_type = visitor.get("embedding_type")
        embedding_model = visitor.get("embedding_model")
        embedding_dim = visitor.get("embedding_dim", 0)
        
        # Skip histogram-only tracks (not for persistent identity)
        if embedding_type == "histogram" or face_embedding is None:
            return
        
        visitor_id = visitor["visitor_id"]
        now = datetime.now().isoformat(timespec="seconds")
        embedding_json = json.dumps(face_embedding.tolist()) if face_embedding is not None else None

        self.conn.execute(
            """
            INSERT INTO visitors (
                visitor_id, first_seen, last_seen, total_sightings, avg_embedding,
                embedding_type, embedding_model, embedding_dim, exemplar_image_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(visitor_id) DO UPDATE SET
                last_seen=excluded.last_seen,
                total_sightings=visitors.total_sightings + 1,
                avg_embedding=COALESCE(excluded.avg_embedding, visitors.avg_embedding),
                embedding_type=COALESCE(excluded.embedding_type, visitors.embedding_type),
                embedding_model=COALESCE(excluded.embedding_model, visitors.embedding_model),
                embedding_dim=COALESCE(excluded.embedding_dim, visitors.embedding_dim),
                exemplar_image_path=COALESCE(visitors.exemplar_image_path, excluded.exemplar_image_path)
            """,
            (
                visitor_id,
                now,
                now,
                1,
                embedding_json,
                embedding_type,
                embedding_model,
                embedding_dim,
                exemplar_image_path,
            ),
        )
        self.conn.commit()

    def insert_sighting(self, visitor: dict[str, Any], frame_id: int, event_type: str = "sighting") -> None:
        x1, y1, x2, y2 = visitor["bbox"]
        self.conn.execute(
            """
            INSERT INTO sightings (
                visitor_id, timestamp, frame_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                confidence, event_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                visitor["visitor_id"],
                datetime.now().isoformat(timespec="seconds"),
                int(frame_id),
                int(x1),
                int(y1),
                int(x2),
                int(y2),
                float(visitor.get("confidence", 0.0)),
                event_type,
            ),
        )
        self.conn.commit()

    # Backward-compatible update method.
    def update(self, tracked_visitors: list[dict[str, Any]], frame_id: int = 0) -> None:
        for visitor in tracked_visitors:
            visitor.setdefault("visitor_id", visitor.get("id"))
            self.upsert_visitor(visitor)
            self.insert_sighting(visitor, frame_id)

    def get_summary(self) -> dict[str, int]:
        cur = self.conn.cursor()
        unique_visitors = cur.execute("SELECT COUNT(*) FROM visitors").fetchone()[0]
        total_sightings = cur.execute("SELECT COUNT(*) FROM sightings").fetchone()[0]
        return {"unique_visitors": unique_visitors, "total_sightings": total_sightings}

    def close(self) -> None:
        self.conn.close()

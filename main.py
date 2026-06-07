"""LobbyLens main video-processing entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2

from utils.analytics import EntryLineCounter, compute_basic_summary
from utils.db import VisitorDatabase
from utils.detector import VisitorDetector
from utils.logger import EventLogger
from utils.recognizer import VisitorRecognizer
from utils.tracker import VisitorTracker


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LobbyLens visitor analytics pipeline")
    parser.add_argument("--config", default="config.json", help="Path to config JSON")
    parser.add_argument("--video", default=None, help="Override video path from config")
    parser.add_argument("--display", action="store_true", help="Show OpenCV preview window")
    parser.add_argument("--save-output", action="store_true", help="Save annotated output video")
    return parser.parse_args()


def validate_paths(config: dict[str, Any], video_path: Path, model_path: Path) -> None:
    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}\n"
            "Place a local demo video under data/ or pass --video path/to/video.mp4"
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Download YOLO weights such as yolov8n.pt and place them under models/"
        )
    Path(config.get("output_dir", "outputs")).mkdir(parents=True, exist_ok=True)


def draw_visitors(frame, tracked_visitors: list[dict[str, Any]]) -> None:
    for visitor in tracked_visitors:
        x1, y1, x2, y2 = map(int, visitor["bbox"])
        label = visitor["visitor_id"]
        source = visitor.get("embedding_source", "unknown")
        confidence = visitor.get("confidence", 0.0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 255, 100), 2)
        cv2.putText(
            frame,
            f"{label} {confidence:.2f} [{source}]",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (100, 255, 100),
            1,
            cv2.LINE_AA,
        )


def main() -> int:
    args = parse_args()

    try:
        config = load_config(args.config)
        video_path = Path(args.video or config.get("video_source", ""))
        model_path = Path(config.get("model_path", ""))
        validate_paths(config, video_path, model_path)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    display = bool(args.display or config.get("display", False))
    save_output = bool(args.save_output or config.get("save_output", False))
    output_dir = Path(config.get("output_dir", "outputs"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {video_path}")
        return 1

    width = int(config.get("resize_width", 640))
    height = int(config.get("resize_height", 360))
    frame_skip = max(1, int(config.get("frame_skip", 1)))

    writer = None
    if save_output:
        output_video = output_dir / "lobbylens_output.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(str(output_video), fourcc, source_fps / frame_skip, (width, height))
        print(f"[INFO] Annotated video will be saved to: {output_video}")

    db = VisitorDatabase(config["database_path"])
    run_id = db.start_run(str(video_path), config)
    known_visitors = db.load_known_visitors()

    detector = VisitorDetector(config)
    recognizer = VisitorRecognizer(config)
    tracker = VisitorTracker(config, known_visitors=known_visitors)
    logger = EventLogger(config)
    entry_counter = EntryLineCounter.from_config(config)

    print("[INFO] LobbyLens started")
    print(f"[INFO] Video: {video_path}")
    print(f"[INFO] Loaded {len(known_visitors)} known face visitors from database")
    if len(known_visitors) == 0:
        print("[INFO] Starting with fresh database (no known visitors yet)")

    start_time = time.time()
    frame_id = 0
    processed_frames = 0
    skipped_frames = 0
    entry_events = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_id += 1
            frame = cv2.resize(frame, (width, height))

            if frame_id % frame_skip != 0:
                skipped_frames += 1
                continue

            detections = detector.detect_people(frame)
            embeddings = recognizer.generate_embeddings(frame, detections)
            tracked_visitors = tracker.update(embeddings, frame_id=frame_id)

            for visitor in tracked_visitors:
                event_type = "entry" if entry_counter.update(visitor, frame.shape) else "sighting"
                if event_type == "entry":
                    entry_events += 1
                db.upsert_visitor(visitor)
                db.insert_sighting(visitor, frame_id, event_type=event_type)

            logger.log_events(frame, tracked_visitors, frame_id)
            draw_visitors(frame, tracked_visitors)

            cv2.putText(
                frame,
                f"Unique visitors: {len(tracker.tracks)} | Frame: {frame_id}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(frame)

            if display:
                cv2.imshow("LobbyLens", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"[INFO] Progress: {processed_frames} frames processed, {len(tracker.tracks)} unique visitors tracked")

    finally:
        elapsed = time.time() - start_time
        db_summary = db.get_summary()
        summary = compute_basic_summary(
            processed_frames=processed_frames,
            elapsed_seconds=elapsed,
            unique_visitors=db_summary["unique_visitors"],
            total_sightings=db_summary["total_sightings"],
        )
        db.complete_run(run_id, processed_frames, db_summary["unique_visitors"], summary["fps"])
        db.close()
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    print("\n================ LobbyLens Summary ================")
    print(f"Unique visitors     : {summary['unique_visitors']}")
    print(f"Total sightings     : {summary['total_sightings']}")
    print(f"Entry events        : {entry_events}")
    print(f"Processed frames    : {processed_frames}")
    print(f"Skipped frames      : {skipped_frames}")
    print(f"Average FPS         : {summary['fps']}")
    print(f"Elapsed seconds     : {summary['elapsed_seconds']}")
    print("===================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

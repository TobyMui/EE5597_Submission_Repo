"""Prototype: sample video, detect potholes, and alert an iPhone over WebSocket.

From the transfer repository, run:
    python scripts/live_pothole_alert.py --source csi
    python scripts/live_pothole_alert.py --source /path/to/ride.mp4
    python scripts/live_pothole_alert.py --source 0  # OpenCV USB camera
"""

from __future__ import annotations

import argparse
import asyncio
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import yaml
from aiohttp import web
from ultralytics import YOLO

import iphone_alert_test as alerts


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/hailo/pothole_train640_infer640_conf001_hailo_model"


@dataclass
class Detection:
    x: float  # normalized horizontal center
    bottom: float  # normalized bottom of box
    confidence: float
    box: tuple[float, float, float, float] | None = None


@dataclass
class Track:
    id: int
    x: float
    bottom: float
    last_seen: float
    hits: int = 1
    alerted: bool = False


class AlertTracker:
    """Small one-to-one association baseline for a forward-facing bike camera."""

    def __init__(self, min_hits: int = 1):
        self.min_hits = min_hits
        self.tracks: dict[int, Track] = {}
        self.next_id = 0
        self.last_associations: list[tuple[Track, Detection]] = []

    def update(self, detections: list[Detection], now: float) -> list[tuple[Track, Detection]]:
        # Keep alerted tracks through brief missed detections so they cannot beep again.
        self.tracks = {key: track for key, track in self.tracks.items()
                       if now - track.last_seen <= 2.0}
        candidates = []
        for index, det in enumerate(detections):
            for track in self.tracks.values():
                gap = now - track.last_seen
                dx = abs(det.x - track.x)
                dy = abs(det.bottom - track.bottom)
                # A pothole grows and moves down the image as the bike approaches.
                if (dx <= 0.18 + 0.05 * gap and dy <= 0.28 + 0.12 * gap
                        and det.bottom >= track.bottom - 0.08):
                    candidates.append((dx + dy, index, track.id))
        matched_detections: set[int] = set()
        matched_tracks: set[int] = set()
        associations: list[tuple[Track, Detection]] = []
        for _, index, track_id in sorted(candidates):
            if index in matched_detections or track_id in matched_tracks:
                continue
            track = self.tracks[track_id]
            det = detections[index]
            track.x, track.bottom, track.last_seen = det.x, det.bottom, now
            track.hits += 1
            matched_detections.add(index)
            matched_tracks.add(track_id)
            associations.append((track, det))
        for index, det in enumerate(detections):
            if index not in matched_detections:
                self.next_id += 1
                track = Track(self.next_id, det.x, det.bottom, now)
                self.tracks[track.id] = track
                associations.append((track, det))
        self.last_associations = associations
        alerts_to_send = []
        for track, det in associations:
            if not track.alerted and track.hits >= self.min_hits:
                track.alerted = True
                alerts_to_send.append((track, det))
        return alerts_to_send


class CsiCapture:
    """Supply unencoded BGR frames from a Raspberry Pi Camera Module 3."""

    def __init__(self) -> None:
        try:
            from libcamera import controls
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "CSI capture needs python3-picamera2 and a Pi Python environment "
                "with access to system site packages."
            ) from exc

        camera = Picamera2()
        try:
            # Picamera2's RGB888 stream returns BGR bytes for OpenCV and YOLO.
            config = camera.create_video_configuration(
                main={"size": (1280, 720), "format": "RGB888"},
                raw=None,
                queue=False,
                controls={"FrameRate": 20, "AfMode": controls.AfModeEnum.Manual,
                          "LensPosition": 0.0},
            )
            camera.configure(config)
            camera.start(show_preview=False)
        except BaseException:
            camera.close()
            raise
        self.camera = camera

    def read(self):
        try:
            return True, self.camera.capture_array("main", wait=1.0)
        except TimeoutError as exc:
            raise RuntimeError("Timed out waiting for a CSI camera frame") from exc

    def release(self) -> None:
        self.camera.close()


class LatestFrame:
    """Read continuously so inference never waits behind stale camera frames."""

    def __init__(self, capture: cv2.VideoCapture | CsiCapture, replay_fps: float | None = None):
        self.capture = capture
        self.replay_fps = replay_fps
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.frame = None
        self.sequence = 0
        self.captured_at = 0.0
        self.error = None
        self.finished = False
        self.thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _read(self) -> None:
        file_source = self.replay_fps is not None
        fps = self.replay_fps or 0
        period = 1 / fps if 1 <= fps <= 240 else 1 / 30
        next_read = time.monotonic()
        try:
            while not self.stop.is_set():
                if file_source:
                    self.stop.wait(max(0, next_read - time.monotonic()))
                    if self.stop.is_set():
                        break
                    next_read += period
                ok, frame = self.capture.read()
                if not ok:
                    if not file_source:
                        self.error = "Camera read failed"
                    break
                captured_at = time.monotonic()
                with self.lock:
                    self.frame = frame
                    self.captured_at = captured_at
                    self.sequence += 1
        except Exception as exc:
            self.error = f"Capture failed: {exc}"
        finally:
            with self.lock:
                self.finished = True

    def newest(self):
        with self.lock:
            return (self.sequence, self.captured_at,
                    None if self.frame is None else self.frame.copy(), self.finished)

    def close(self) -> None:
        if self.stop.is_set():
            return
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
        self.capture.release()


def model_size(path: Path) -> int:
    if not path.is_dir() or not path.name.endswith("_hailo_model"):
        raise ValueError("--model must be a Hailo export directory ending in _hailo_model")
    metadata = path / "metadata.yaml"
    hefs = list(path.glob("*.hef"))
    if not metadata.is_file() or len(hefs) != 1:
        raise ValueError("Hailo export needs metadata.yaml and exactly one .hef file")
    dimensions = yaml.safe_load(metadata.read_text(encoding="utf-8"))["imgsz"]
    if len(dimensions) != 2 or dimensions[0] != dimensions[1]:
        raise ValueError(f"Expected a square Hailo model input, got {dimensions}")
    return dimensions[0]


def detections_from_result(result, width: int, height: int) -> list[Detection]:
    return [Detection((left + right) / 2, bottom, confidence, (left, top, right, bottom))
            for left, top, right, bottom, confidence in preview_boxes(result, width, height)]


def preview_boxes(result, width: int, height: int) -> list[tuple[float, float, float, float, float]]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    return [(float(x1 / width), float(y1 / height), float(x2 / width), float(y2 / height),
             float(confidence)) for (x1, y1, x2, y2), confidence in zip(coordinates, confidences)]


def annotate_frame(frame, boxes: list[tuple[float, float, float, float, float]],
                   alerted_ids: list[int], inference_ms: float | None,
                   sample_age_ms: float | None):
    """Draw the latest sampled detections over the current preview frame."""
    height, width = frame.shape[:2]
    for x1, y1, x2, y2, confidence in boxes:
        left, top, right, bottom = (int(x1 * width), int(y1 * height),
                                    int(x2 * width), int(y2 * height))
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, f"Pothole {confidence:.2f}", (left, max(20, top - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    status = (f"ALERT track {','.join(map(str, alerted_ids))}" if alerted_ids
              else (f"Inference {inference_ms:.0f} ms; boxes {sample_age_ms:.0f} ms old"
                    if inference_ms is not None else "Waiting for first inference"))
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 0, 255) if alerted_ids else (255, 255, 255), 2)
    return frame


async def preview_loop(app: web.Application) -> None:
    """Show camera frames independently of the slower inference schedule."""
    source = app["frame_source"]
    last_sequence = 0
    try:
        while app["preview_enabled"]:
            sequence, captured_at, frame, finished = source.newest()
            if frame is not None and sequence != last_sequence:
                last_sequence = sequence
                if frame.shape[1] > 960:
                    preview_height = round(frame.shape[0] * 960 / frame.shape[1])
                    frame = cv2.resize(frame, (960, preview_height), interpolation=cv2.INTER_AREA)
                state = app["preview_state"]
                now = time.monotonic()
                alerted_ids = (state["alerted_ids"] if now - state["alert_at"] < 0.7 else [])
                age_ms = (now - state["sample_at"]) * 1000 if state["sample_at"] else None
                annotate_frame(frame, state["boxes"], alerted_ids, state["inference_ms"], age_ms)
                try:
                    cv2.imshow("Pothole detection - Pi preview", frame)
                except cv2.error as exc:
                    print(f"Preview disabled: {exc}", flush=True)
                    app["preview_enabled"] = False
                    return
            try:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    app["preview_enabled"] = False
                    return
            except cv2.error as exc:
                print(f"Preview disabled: {exc}", flush=True)
                app["preview_enabled"] = False
                return
            if finished and sequence == last_sequence:
                return
            await asyncio.sleep(1 / 30)
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


async def detect_loop(app: web.Application) -> None:
    args = app["detector_args"]
    source = app["frame_source"]
    tracker = AlertTracker(min_hits=args.min_hits)
    try:
        model = app["model"]
        last_sequence = 0
        interval = args.interval_ms / 1000
        next_sample = time.monotonic()
        while True:
            await asyncio.sleep(max(0, next_sample - time.monotonic()))
            next_sample = time.monotonic() + interval
            sequence, captured_at, frame, finished = source.newest()
            if sequence != last_sequence and frame is not None:
                last_sequence = sequence
                started = time.monotonic()
                predict = partial(model.predict, frame, imgsz=app["model_size"],
                                  conf=args.confidence, verbose=False, batch=1)
                result = await asyncio.get_running_loop().run_in_executor(app["worker"], predict)
                elapsed_ms = (time.monotonic() - started) * 1000
                if elapsed_ms > args.interval_ms:
                    print(f"Inference exceeded interval: {elapsed_ms:.1f} ms", flush=True)
                found = detections_from_result(result[0], frame.shape[1], frame.shape[0])
                new_alerts = tracker.update(found, captured_at)
                completed = time.monotonic()
                status = app["detector_status"]
                status.update(message="Running", last_prediction=completed)
                if app["sample_writer"] is not None:
                    writer = app["sample_writer"]
                    alerted = {track.id for track, _ in new_alerts}
                    prefix = (sequence, captured_at, round(elapsed_ms, 2))
                    for track, det in tracker.last_associations:
                        writer.writerow((*prefix, *det.box, det.confidence,
                                         track.id, track.hits, track.id in alerted))
                    if not found:
                        writer.writerow((*prefix, "", "", "", "", "", "", "", False))
                    app["sample_file"].flush()
                if args.preview:
                    state = app["preview_state"]
                    state["boxes"] = [(*det.box, det.confidence) for det in found]
                    state["inference_ms"] = elapsed_ms
                    state["sample_at"] = captured_at
                    if new_alerts:
                        state["alerted_ids"] = [track.id for track, _ in new_alerts]
                        state["alert_at"] = completed
                for track, det in new_alerts:
                    print(f"Pothole track={track.id} confidence={det.confidence:.2f} "
                          f"bottom={det.bottom:.2f} inference_ms={elapsed_ms:.1f}", flush=True)
                    await alerts.broadcast(app)
            if finished:
                message = source.error or "Video ended"
                app["detector_status"]["message"] = message
                print(message, flush=True)
                return
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        message = f"Detector stopped: {type(exc).__name__}: {exc}"
        app["detector_status"]["message"] = message
        print(message, flush=True)


async def start_detector(app: web.Application) -> None:
    app["model"] = await asyncio.get_running_loop().run_in_executor(
        app["worker"], YOLO, str(app["detector_args"].model))
    print(f"Hailo detector ready: {app['detector_args'].model}", flush=True)
    app["frame_source"].start()
    app["detector_task"] = asyncio.create_task(detect_loop(app))
    if app["detector_args"].preview:
        app["preview_task"] = asyncio.create_task(preview_loop(app))


async def stop_detector(app: web.Application) -> None:
    if "preview_task" in app:
        app["preview_task"].cancel()
        try:
            await app["preview_task"]
        except asyncio.CancelledError:
            pass
    app["detector_task"].cancel()
    try:
        await app["detector_task"]
    except asyncio.CancelledError:
        pass
    app["frame_source"].close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True,
                        help="csi for the Raspberry Pi Camera Module 3, a video file, or an OpenCV camera index")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Hailo export directory; .pt checkpoints are not accepted")
    parser.add_argument("--interval-ms", type=float, default=250)
    parser.add_argument("--confidence", type=float, default=0.10,
                        help="Detection confidence threshold (default: %(default)s)")
    parser.add_argument("--min-hits", type=int, default=1,
                        help="Detections required before alert; 1 minimizes delay")
    parser.add_argument("--sample-log", type=Path, help="Write a new CSV of sampled frames and track assignments")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preview", action="store_true",
                        help="Show sampled video and detections in a Pi desktop window; press q to close")
    args = parser.parse_args()
    if args.interval_ms <= 0:
        parser.error("--interval-ms must be positive")
    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be greater than 0 and at most 1")
    if args.min_hits < 1:
        parser.error("--min-hits must be positive")
    if args.preview and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        parser.error("--preview needs a Pi desktop session (DISPLAY or WAYLAND_DISPLAY)")
    args.model = args.model.resolve()
    if not args.model.exists():
        parser.error(f"Model does not exist: {args.model}")
    try:
        size = model_size(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if args.source == "csi":
        try:
            source = LatestFrame(CsiCapture())
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(f"Cannot start the CSI camera: {exc}")
    else:
        camera_index = int(args.source) if args.source.isdecimal() else None
        capture = cv2.VideoCapture(camera_index if camera_index is not None else args.source)
        if not capture.isOpened():
            capture.release()
            parser.error(f"Cannot open video source: {args.source}")
        replay_fps = (capture.get(cv2.CAP_PROP_FPS)
                      if camera_index is None and Path(args.source).is_file() else None)
        source = LatestFrame(capture, replay_fps=replay_fps)
    app = web.Application()
    app["clients"] = set()
    app["state"] = {"next_id": 0, "periodic_task": None, "sent_ns": {}}
    app["interval"] = 5
    app["count"] = 20
    app["detector_args"] = args
    app["model_size"] = size
    app["frame_source"] = source
    app["preview_enabled"] = args.preview
    app["preview_state"] = {"boxes": [], "inference_ms": None, "sample_at": None,
                            "alerted_ids": [], "alert_at": 0.0}
    app.add_routes([web.get("/", alerts.index), web.get("/ws", alerts.websocket),
                    web.post("/trigger", alerts.trigger), web.post("/run", alerts.run_alerts)])
    app.on_startup.append(start_detector)
    app.on_cleanup.extend((stop_detector, alerts.stop_periodic))
    print("Open the iPhone alert page at:", flush=True)
    for url in alerts.phone_urls(args.port):
        print(f"  {url}", flush=True)
    app["detector_status"] = {"message": "Waiting for first prediction", "last_prediction": None}
    app["worker"] = ThreadPoolExecutor(max_workers=1)
    app["sample_writer"] = None
    try:
        if args.sample_log:
            app["sample_file"] = args.sample_log.open("x", newline="", encoding="utf-8")
            app["sample_writer"] = csv.writer(app["sample_file"])
            app["sample_writer"].writerow(("frame", "capture_monotonic_s", "inference_ms", "left", "top", "right",
                                           "bottom", "confidence", "track_id", "hits", "alert_triggered"))
        web.run_app(app, host="0.0.0.0", port=args.port)
    finally:
        app["worker"].shutdown(wait=True)
        if "sample_file" in app:
            app["sample_file"].close()
        source.close()


if __name__ == "__main__":
    main()

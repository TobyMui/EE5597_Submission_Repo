"""Save annotated video passes of 640x640 Hailo pothole detection."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import cv2
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/hailo/pothole_train640_infer640_conf001_hailo_model"
SIZE = 640


def annotate(frame, boxes, interval_ms, age_ms):
    for left, top, right, bottom, confidence, _ in boxes:
        x1, y1, x2, y2 = map(round, (left, top, right, bottom))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(frame, f"pothole {confidence:.2f}", (x1, max(16, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2, cv2.LINE_AA)

    status = "new inference" if age_ms == 0 else f"held result ({age_ms:.0f} ms old)"
    cv2.rectangle(frame, (0, 0), (SIZE, 35), (0, 0, 0), cv2.FILLED)
    cv2.putText(frame, f"{interval_ms} ms interval | {status}", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def run_pass(model, source, output, interval_ms, confidence):
    capture = cv2.VideoCapture(str(source))
    writer = None
    temporary = output.with_suffix(".partial.mp4")
    letterbox = LetterBox(new_shape=(SIZE, SIZE))
    interval_us = interval_ms * 1000
    next_sample_us = 0
    frame_count = frames_with_detections = 0
    latencies = []
    first_us = last_us = None

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Cannot read video or determine frame rate: {source}")

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_us = round(capture.get(cv2.CAP_PROP_POS_MSEC) * 1000)
            if first_us is None:
                first_us = timestamp_us
            position_us = timestamp_us - first_us
            if last_us is not None and position_us <= last_us:
                raise RuntimeError(f"Non-increasing video timestamp at frame {frame_count + 1}")
            last_us = position_us
            square = letterbox(image=frame)

            if position_us >= next_sample_us:
                if frame_count == 0:
                    model.predict(square, imgsz=SIZE, conf=confidence, verbose=False)
                started = perf_counter()
                result = model.predict(square, imgsz=SIZE, conf=confidence, verbose=False)[0]
                latencies.append((perf_counter() - started) * 1000)
                boxes = result.boxes.data.cpu().tolist()
                frames_with_detections += bool(boxes)
                sample_us = position_us
                next_sample_us = (position_us // interval_us + 1) * interval_us

            if writer is None:
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (SIZE, SIZE))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open MP4 writer: {temporary}")
            annotate(square, boxes, interval_ms, (position_us - sample_us) / 1000)
            writer.write(square)
            frame_count += 1

        if not frame_count:
            raise RuntimeError(f"Cannot decode any frames from {source}")
        writer.release()
        temporary.rename(output)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        temporary.unlink(missing_ok=True)

    return {
        "interval_ms": interval_ms,
        "output_frames": frame_count,
        "inferred_frames": len(latencies),
        "inferred_frames_with_detections": frames_with_detections,
        "mean_prediction_ms": round(mean(latencies), 2),
        "video": output.name,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the MP4s and CSV")
    parser.add_argument("--interval-ms", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--confidence", type=float, default=0.4)
    args = parser.parse_args()
    if min(args.interval_ms) <= 0 or len(set(args.interval_ms)) != len(args.interval_ms):
        parser.error("intervals must be positive and distinct")
    if not 0 < args.confidence <= 1:
        parser.error("confidence must be in (0, 1]")
    if not args.source.is_file():
        parser.error(f"video file does not exist: {args.source}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = YOLO(str(MODEL), task="detect")
    rows = []
    for interval in args.interval_ms:
        output = args.output_dir / f"{args.source.stem}_{interval}ms.mp4"
        print(f"Running {interval} ms pass on Hailo-8", flush=True)
        row = run_pass(model, args.source, output, interval, args.confidence)
        rows.append(row)
        print(f"Saved {output} ({row['inferred_frames']} inferred frames, "
              f"{row['inferred_frames_with_detections']} with detections)", flush=True)

    with (args.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

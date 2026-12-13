"""Compare detection quality and application inference latency across input sizes.

Use a .pt checkpoint for a workstation screening run. On a Raspberry Pi AI HAT+,
run this with a compiled Hailo export directory and its single fixed input size.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = (
    ROOT / "models/pothole_yolo11n_960.pt"
    if (ROOT / "models/pothole_yolo11n_960.pt").is_file()
    else ROOT / "runs/detect/runs/detect/pothole_roboflow_test/weights/best.pt"
)
DEFAULT_DATA = ROOT / "datasets/pothole_roboflow/data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--sizes", nargs="+", type=int, default=[960, 768, 640, 512, 416, 320])
    parser.add_argument("--device", default=None, help="Default: CUDA 0 for .pt when available; CPU otherwise.")
    parser.add_argument("--batch", type=int, default=1, help="Validation batch size; latency always uses batch 1.")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--frames", type=int, default=100, help="Timed predictions per input size.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--interval-ms", type=float, default=0,
                        help="Start one prediction per interval, dropping no frames. 0 runs back-to-back.")
    parser.add_argument("--meter-pause", action="store_true",
                        help="Pause after validation and warmup so a USB power meter can be reset before timing.")
    parser.add_argument("--output", type=Path, default=None,
                        help="New output directory (default: timestamped directory under runs/benchmarks).")
    return parser.parse_args()


def split_images(data: Path, split: str) -> list[Path]:
    dataset = check_det_dataset(str(data), autodownload=False, split=split)
    source = dataset[split]
    if isinstance(source, (list, tuple)):
        roots = [Path(item) for item in source]
    else:
        roots = [Path(source)]
    images = sorted(
        path for root in roots
        for path in (root.rglob("*") if root.is_dir() else [root])
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found for {split}: {roots}")
    return images


def percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * percent / 100
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def sync_cuda(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def time_predictions(model: YOLO, images: list[Path], size: int, args: argparse.Namespace,
                     device: str) -> dict:
    # Decode once. The timed section measures preprocessing, inference, NMS and
    # Python call overhead, but excludes disk I/O and camera capture.
    frame_paths = images[: min(len(images), args.frames)]
    frames = [cv2.imread(str(path)) for path in frame_paths]
    if any(frame is None for frame in frames):
        raise ValueError("At least one latency image could not be decoded")
    predict_args = {"imgsz": size, "verbose": False, "conf": 0.25, "batch": 1}
    if device != "cpu" and args.model.suffix.lower() == ".pt":
        predict_args["device"] = device

    for index in range(args.warmup):
        model.predict(frames[index % len(frames)], **predict_args)
    sync_cuda(device)
    if args.meter_pause:
        input("Reset the meter's mWh counter, then press Enter to start timed inference: ")

    interval = args.interval_ms / 1000
    latencies = []
    idle_seconds = 0.0
    missed_intervals = 0
    anchor = time.perf_counter()
    for index in range(args.frames):
        if interval:
            wait = anchor + index * interval - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
                idle_seconds += wait
        sync_cuda(device)
        started = time.perf_counter()
        model.predict(frames[index % len(frames)], **predict_args)
        sync_cuda(device)
        ended = time.perf_counter()
        latencies.append((ended - started) * 1000)
        if interval and ended > anchor + (index + 1) * interval:
            missed_intervals += 1
    if interval:
        wait = anchor + args.frames * interval - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
            idle_seconds += wait
    elapsed = time.perf_counter() - anchor
    if args.meter_pause:
        print(f"Timed inference finished after {elapsed:.1f} s; record the meter's mWh reading now.",
              flush=True)
    return {
        "frames": args.frames,
        "warmup": args.warmup,
        "interval_ms": args.interval_ms,
        "mean_ms": statistics.mean(latencies),
        "median_ms": statistics.median(latencies),
        "p95_ms": percentile(latencies, 95),
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "elapsed_s": elapsed,
        "idle_s": idle_seconds,
        "busy_fraction": sum(latencies) / (elapsed * 1000),
        "missed_intervals": missed_intervals,
        "latencies_ms": latencies,
    }


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    data = args.data.resolve()
    if not model_path.exists() or not data.is_file():
        raise FileNotFoundError(f"Model or dataset YAML missing: {model_path}, {data}")
    if not args.sizes or any(size <= 0 or size % 32 for size in args.sizes):
        raise ValueError("Every input size must be a positive multiple of 32")
    if len(set(args.sizes)) != len(args.sizes):
        raise ValueError("Input sizes must be unique")
    if model_path.is_dir() and len(args.sizes) != 1:
        raise ValueError("A Hailo export has one fixed size; pass exactly one --sizes value")
    if model_path.is_dir():
        if not model_path.name.endswith("_hailo_model"):
            raise ValueError(
                "Ultralytics recognizes Hailo export directories only when their name ends "
                f"in '_hailo_model': {model_path}"
            )
        metadata_file = model_path / "metadata.yaml"
        if not metadata_file.is_file() or not list(model_path.glob("*.hef")):
            raise ValueError("A Hailo export directory must contain metadata.yaml and a .hef file")
        metadata = yaml.safe_load(metadata_file.read_text(encoding="utf-8"))
        exported_size = metadata.get("imgsz")
        if exported_size != [args.sizes[0], args.sizes[0]]:
            raise ValueError(f"Requested {args.sizes[0]}px, but the HEF is compiled for {exported_size}")
    if args.batch < 1 or args.frames < 1 or args.warmup < 0 or args.interval_ms < 0:
        raise ValueError("Batch/frames must be positive; warmup/interval must be nonnegative")
    device = args.device or ("0" if model_path.suffix.lower() == ".pt" and torch.cuda.is_available() else "cpu")
    images = split_images(data, args.split)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or ROOT / "runs/benchmarks" / f"image_sizes_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = {
        "model": str(model_path), "data": str(data), "split": args.split,
        "validation_images": len(images), "sizes": args.sizes, "device": device,
        "platform": platform.platform(), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "started_utc": datetime.now(timezone.utc).isoformat(),
        "runs": [],
    }
    summary_path = output / "summary.json"
    csv_path = output / "summary.csv"
    columns = ["size", "precision", "recall", "map50", "map50_95", "val_inference_ms",
               "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "busy_fraction",
               "missed_intervals"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for size in args.sizes:
            print(f"Validating {size}px on {len(images)} {args.split} images", flush=True)
            model = YOLO(str(model_path))
            metrics = model.val(data=str(data), split=args.split, imgsz=size, batch=args.batch,
                                device=device, workers=args.workers, plots=False, verbose=False,
                                project=str(output), name=f"val_{size}", exist_ok=False)
            print(f"Timing {args.frames} predictions at {size}px", flush=True)
            latency = time_predictions(model, images, size, args, device)
            entry = {
                "size": size,
                "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
                "val_speed_ms": dict(metrics.speed), "latency": latency,
            }
            results["runs"].append(entry)
            writer.writerow({
                "size": size, "precision": entry["precision"], "recall": entry["recall"],
                "map50": entry["map50"], "map50_95": entry["map50_95"],
                "val_inference_ms": metrics.speed.get("inference"),
                "latency_mean_ms": latency["mean_ms"],
                "latency_median_ms": latency["median_ms"],
                "latency_p95_ms": latency["p95_ms"],
                "busy_fraction": latency["busy_fraction"],
                "missed_intervals": latency["missed_intervals"],
            })
            handle.flush()
            summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(f"  mAP50={entry['map50']:.3f}, recall={entry['recall']:.3f}, "
                  f"median={latency['median_ms']:.1f} ms, p95={latency['p95_ms']:.1f} ms", flush=True)
    results["finished_utc"] = datetime.now(timezone.utc).isoformat()
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results: {csv_path}", flush=True)


if __name__ == "__main__":
    main()

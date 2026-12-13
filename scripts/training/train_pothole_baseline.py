"""Train the active one-class pothole baseline on the Roboflow dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "pothole_roboflow_465_comparison" / "data.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "train"
DEFAULT_LOCAL_MODEL = PROJECT_ROOT / "models" / "pretrained" / "yolo11n.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--model",
        default=str(DEFAULT_LOCAL_MODEL) if DEFAULT_LOCAL_MODEL.is_file() else "yolo11n.pt",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument(
        "--batch", type=int, default=-1, help="-1 lets Ultralytics choose a safe batch size."
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default="pothole_roboflow_yolo11n_960")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=25)
    return parser.parse_args()


def resolve_from_root(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    args = parse_args()
    data = resolve_from_root(args.data).resolve()
    project = resolve_from_root(args.project).resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data}")

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project),
        name=args.name,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        pretrained=True,
        plots=True,
    )


if __name__ == "__main__":
    main()

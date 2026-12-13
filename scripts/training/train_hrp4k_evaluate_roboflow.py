"""Train YOLO11n on HRP4K, then evaluate its best weights on Roboflow test."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path,
                        default=ROOT / "datasets/HRP4K/data/data_local.yaml")
    parser.add_argument("--test-data", type=Path,
                        default=ROOT / "datasets/pothole_roboflow_465_comparison/data.yaml")
    parser.add_argument("--model", type=Path,
                        default=ROOT / "models/pretrained/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=-1,
                        help="-1 lets Ultralytics choose a batch size")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="hrp4k_yolo11n_1280_all")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_data, test_data, weights = (
        args.train_data.resolve(), args.test_data.resolve(), args.model.resolve()
    )
    for path in (train_data, test_data, weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    source = check_det_dataset(str(train_data), autodownload=False)
    target = check_det_dataset(str(test_data), autodownload=False, split="test")
    train_images = sorted(Path(source["train"]).glob("*.jpg"))
    test_images = [path for path in Path(target["test"]).iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    if not train_images or not test_images:
        raise ValueError("Training and test image folders must both contain images")
    train_dir = ROOT / "runs/train" / args.name
    eval_dir = ROOT / "runs/eval" / f"{args.name}_roboflow_test"
    if train_dir.exists() or eval_dir.exists():
        raise FileExistsError(f"Refusing to reuse an existing run folder: {train_dir} or {eval_dir}")

    print(f"Training on {len(train_images)} HRP4K images: {source['train']}", flush=True)
    print(f"Validation: {source['val']}", flush=True)
    print(f"Held-out Roboflow test: {len(test_images)} images: {target['test']}", flush=True)
    print(f"Starting weights: {weights}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    model = YOLO(str(weights))
    model.train(
        data=str(train_data), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, device=args.device, workers=args.workers,
        project=str(ROOT / "runs/train"), name=args.name, exist_ok=False,
        patience=args.patience, seed=args.seed, deterministic=True,
        pretrained=True, plots=True,
    )
    best = Path(model.trainer.best).resolve()
    if not best.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {best}")
    print(f"Training complete. Best checkpoint: {best}", flush=True)

    metrics = YOLO(str(best)).val(
        data=str(test_data), split="test", imgsz=args.imgsz,
        batch=8, device=args.device, workers=args.workers,
        project=str(ROOT / "runs/eval"),
        name=f"{args.name}_roboflow_test", exist_ok=False,
        plots=True,
    )
    summary = {
        "train_data": str(train_data),
        "train_images": len(train_images),
        "train_validation": source["val"],
        "starting_weights": str(weights),
        "best_checkpoint": str(best),
        "test_data": str(test_data),
        "test_split": target["test"],
        "test_images": len(test_images),
        "image_size": args.imgsz,
        "configured_epochs": args.epochs,
        "completed_epochs": int(model.trainer.epoch) + 1,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "roboflow_test": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
        },
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    report = eval_dir / "summary.json"
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Roboflow test result: {summary['roboflow_test']}", flush=True)
    print(f"Summary: {report}", flush=True)


if __name__ == "__main__":
    main()

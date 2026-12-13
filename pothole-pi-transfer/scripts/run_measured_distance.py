"""Evaluate the field photos with the Pi's Hailo-8, defaulting to 640/640."""

import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "assets/measured_distance"
REFERENCE = ROOT / "results/measured_distance_workstation.json"
HOST_NMS_IOU = 0.50
HOST_NESTED_MIN_IOU = 0.25
HOST_NESTED_COVERAGE = 0.90


def boxes_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    width = min(ax2, bx2) - max(ax1, bx1)
    height = min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return False

    intersection = width * height
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    iou = intersection / (a_area + b_area - intersection)
    smaller_box_coverage = intersection / min(a_area, b_area)
    return iou >= HOST_NMS_IOU or (
        iou >= HOST_NESTED_MIN_IOU and smaller_box_coverage >= HOST_NESTED_COVERAGE
    )


def keep_box_indices(boxes):
    """Keep the highest-confidence same-class box in each overlapping pair."""
    kept = []
    for index in sorted(range(len(boxes)), key=lambda i: -boxes[i]["confidence"]):
        candidate = boxes[index]
        if any(
            candidate["label"] == boxes[i]["label"]
            and boxes_overlap(candidate["xyxy"], boxes[i]["xyxy"])
            for i in kept
        ):
            continue
        kept.append(index)
    return kept


def verify_export(folder, size, checkpoint_hash, nms_iou):
    import yaml

    hef, = folder.glob("*.hef")
    manifest = json.loads((folder / "build_info.json").read_text(encoding="utf-8-sig"))
    metadata = yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))
    nms = json.loads((folder / "nms_config.json").read_text(encoding="utf-8-sig"))
    if metadata["imgsz"] != [size, size] or nms["nms_iou_th"] != nms_iou:
        raise ValueError(f"Unexpected input size or NMS IoU in {folder}")
    if manifest["source_checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"{folder} was exported from a different checkpoint")
    hef_hash = hashlib.sha256(hef.read_bytes()).hexdigest()
    if hef_hash != manifest["hef_sha256"]:
        raise ValueError(f"HEF checksum mismatch for {hef}")
    return hef_hash


def predict_size(folder, size, photos, output, confidence, nms_iou, raw_boxes):
    from ultralytics import YOLO

    model = YOLO(str(folder), task="detect")
    (output / str(size)).mkdir()
    predictions = []
    for distance, photo in photos.items():
        result, = model.predict(
            str(photo), imgsz=size, conf=confidence, iou=nms_iou,
            rect=False, batch=1, device="cpu", verbose=False,
        )
        overlay = Path(str(size)) / photo.name
        boxes = [
            {"label": result.names[int(class_id)], "confidence": score, "xyxy": xyxy}
            for *xyxy, score, class_id in result.boxes.data.cpu().tolist()
        ]
        if boxes and not raw_boxes:
            kept = keep_box_indices(boxes)
            result.boxes = result.boxes[kept]
            boxes = [boxes[i] for i in kept]
        result.save(filename=str(output / overlay))
        predictions.append({
            "image": photo.name, "distance_ft": distance, "input_px": size,
            "overlay": overlay.as_posix(), "predictions": boxes,
        })
        print(f"{distance:2} ft at {size:3} px: {len(boxes)} boxes", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-size", type=int, choices=[320, 640, 960], default=640)
    parser.add_argument("--sizes", type=int, nargs="+", choices=[320, 640, 960], default=[640],
                        help="Inference input sizes (default: 640)")
    parser.add_argument("--raw-boxes", action="store_true",
                        help="Skip the additional overlap filter for images and benchmark counts")
    args = parser.parse_args()

    import ultralytics

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    workstation = {
        (row["distance_ft"], row["input_px"]): row for row in reference["predictions"]
    }
    sizes = list(dict.fromkeys(args.sizes))
    confidence = reference["confidence_threshold"]
    nms_iou = reference["nms_iou"]
    photos = {
        distance: PHOTOS / (
            "40ft (5).jpg" if distance == 40 else workstation[distance, sizes[0]]["image"]
        )
        for distance in sorted({distance for distance, _ in workstation})
    }
    for path in photos.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    photo_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in photos.values()
    }

    checkpoint = ROOT / "models" / (
        "pothole_yolo11n_960.pt" if args.training_size == 960
        else f"pothole_yolo11n_{args.training_size}_batch11.pt"
    )
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    exports = {
        size: ROOT / "models/hailo" / (
            f"pothole_{size}_conf001_hailo_model" if args.training_size == 960
            else f"pothole_train{args.training_size}_infer{size}_conf001_hailo_model"
        ) for size in sizes
    }
    hashes = {
        size: verify_export(folder, size, checkpoint_hash, nms_iou)
        for size, folder in exports.items()
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "runs/measured_distance" / stamp
    output.mkdir(parents=True, exist_ok=False)
    pi_results = []
    for size, folder in exports.items():
        pi_results.extend(predict_size(
            folder, size, photos, output, confidence, nms_iou, args.raw_boxes,
        ))

    pi_results.sort(key=lambda row: (row["distance_ft"], row["input_px"]))
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "distance_ft", "input_px", "image", "workstation_boxes",
            "workstation_max_confidence", "pi_hailo_boxes", "pi_hailo_max_confidence",
        ])
        for row in pi_results:
            distance, size = row["distance_ft"], row["input_px"]
            workstation_boxes = (
                workstation[distance, size]["predictions"]
                if (checkpoint_hash == reference["checkpoint_sha256"]
                    and row["image"] == workstation[distance, size]["image"]) else None
            )
            if workstation_boxes and not args.raw_boxes:
                kept = keep_box_indices(workstation_boxes)
                workstation_boxes = [workstation_boxes[i] for i in kept]
            pi_boxes = row["predictions"]
            writer.writerow([
                distance, size, row["image"],
                len(workstation_boxes) if workstation_boxes is not None else None,
                max((box["confidence"] for box in workstation_boxes), default=None)
                if workstation_boxes is not None else None,
                len(pi_boxes), max((box["confidence"] for box in pi_boxes), default=None),
            ])

    results = {
        "backend": "Hailo-8 HEF", "platform": platform.platform(),
        "ultralytics_version": ultralytics.__version__, "training_size_px": args.training_size,
        "source_checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "source_checkpoint_sha256": checkpoint_hash, "hef_sha256_by_input_px": hashes,
        "input_sizes_px": sizes, "confidence_threshold": confidence, "nms_iou": nms_iou,
        "host_box_filter": None if args.raw_boxes else {
            "iou_threshold": HOST_NMS_IOU,
            "nested_min_iou": HOST_NESTED_MIN_IOU,
            "nested_smaller_box_coverage": HOST_NESTED_COVERAGE,
        },
        "padding": "square letterbox", "coordinates": "xyxy in original image pixels",
        "photo_sha256_by_filename": photo_hashes,
        "predictions": pi_results,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()

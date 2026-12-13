"""Compile one YOLO11n checkpoint/input-size pair into a Hailo-8 HEF.

Run this on the Linux x86_64 Hailo DFC host from the transfer repository root.
The output directory is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import yaml
from hailo_sdk_client import ClientRunner
from ultralytics import YOLO


ROOT = Path.cwd()
DATA = ROOT / "datasets/pothole_roboflow/data.yaml"
ORIGINAL_LOAD = ClientRunner.load_model_script


def load_model_script_for_960(self, model_script=None, append=False):
    if isinstance(model_script, str) and "allocator_param(width_splitter_defuse=disabled)" in model_script:
        model_script += "\nperformance_param(compiler_optimization_level=0)"
        print("Using compiler_optimization_level=0 for 960 px allocation", flush=True)
    return ORIGINAL_LOAD(self, model_script, append=append)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, choices=(640, 320), required=True)
    parser.add_argument("--infer-size", type=int, choices=(960, 640, 320), required=True)
    parser.add_argument("--finalize-existing", action="store_true",
                        help="Write the manifest for an already compiled export.")
    args = parser.parse_args()

    checkpoint = ROOT / f"models/pothole_yolo11n_{args.train_size}_batch11.pt"
    output = ROOT / "models/hailo" / (
        f"pothole_train{args.train_size}_infer{args.infer_size}_conf001_hailo_model"
    )
    intermediate = checkpoint.with_name(f"{checkpoint.stem}_hailo_model")
    if not checkpoint.is_file() or not DATA.is_file():
        raise FileNotFoundError(f"Missing checkpoint or calibration YAML: {checkpoint}, {DATA}")
    if args.finalize_existing:
        if not output.is_dir() or (output / "build_info.json").exists():
            raise FileNotFoundError(f"Expected an export without a manifest: {output}")
        generated = output
    else:
        if output.exists() or intermediate.exists():
            raise FileExistsError(f"Refusing to overwrite {output} or {intermediate}")
        if args.infer_size == 960:
            ClientRunner.load_model_script = load_model_script_for_960
        print(f"Compiling train={args.train_size}, infer={args.infer_size}", flush=True)
        result = YOLO(str(checkpoint)).export(
            format="hailo",
            name="hailo8",
            imgsz=args.infer_size,
            data=str(DATA),
            split="train",
            conf=0.001,
        )
        generated = Path(result)
    if not generated.is_dir():
        raise RuntimeError(f"Exporter did not return a directory: {result}")
    metadata_path = generated / "metadata.yaml"
    hefs = list(generated.glob("*.hef"))
    if not metadata_path.is_file() or len(hefs) != 1:
        raise RuntimeError(f"Incomplete Hailo export in {generated}")
    metadata = yaml.safe_load(metadata_path.read_text())
    if metadata.get("imgsz") != [args.infer_size, args.infer_size]:
        raise RuntimeError(f"Unexpected HEF metadata input size: {metadata.get('imgsz')}")

    if not args.finalize_existing:
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(generated), str(output))
    hef = next(output.glob("*.hef"))
    manifest = {
        "training_input_size": args.train_size,
        "inference_input_size": args.infer_size,
        "target": "hailo8",
        "source_checkpoint": str(checkpoint.relative_to(ROOT)),
        "source_checkpoint_sha256": sha256(checkpoint),
        "calibration_dataset": str(DATA.relative_to(ROOT)),
        "calibration_split": "train",
        "calibration_images": len(list((ROOT / "datasets/pothole_roboflow/train/images").glob("*.jpg"))),
        "export_confidence": 0.001,
        "ultralytics_version": version("ultralytics"),
        "hailo_dataflow_compiler_version": version("hailo-dataflow-compiler"),
        "compiler_optimization_level": 0 if args.infer_size == 960 else "default",
        "hef_sha256": sha256(hef),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "build_info.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {output} ({hef.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()

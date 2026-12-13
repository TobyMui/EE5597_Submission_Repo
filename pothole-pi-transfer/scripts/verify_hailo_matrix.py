"""Verify the nine HEF exports and write a deployment inventory."""

import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = []
    for directory in sorted((ROOT / "models/hailo").iterdir()):
        if not directory.is_dir():
            continue
        manifest = json.loads((directory / "build_info.json").read_text())
        metadata = yaml.safe_load((directory / "metadata.yaml").read_text())
        hefs = list(directory.glob("*.hef"))
        assert len(hefs) == 1, f"Expected one HEF: {directory}"
        hef = hefs[0]
        assert digest(hef) == manifest["hef_sha256"], f"HEF hash mismatch: {hef}"
        checkpoint = ROOT / manifest["source_checkpoint"]
        assert digest(checkpoint) == manifest["source_checkpoint_sha256"], checkpoint
        training = manifest.get("training_input_size", 960)
        inference = manifest.get("inference_input_size", manifest.get("input_size"))
        assert metadata["imgsz"] == [inference, inference], directory
        assert manifest["target"] == "hailo8", directory
        assert manifest["calibration_split"] == "train", directory
        assert manifest["calibration_images"] == 463, directory
        assert manifest["export_confidence"] == 0.001, directory
        rows.append({
            "training_input_size": training,
            "inference_input_size": inference,
            "export_directory": directory.relative_to(ROOT).as_posix(),
            "hef": hef.relative_to(ROOT).as_posix(),
            "hef_bytes": hef.stat().st_size,
            "hef_sha256": manifest["hef_sha256"],
            "source_checkpoint": manifest["source_checkpoint"],
            "source_checkpoint_sha256": manifest["source_checkpoint_sha256"],
            "compiler_optimization_level": manifest["compiler_optimization_level"],
        })
        print(f"Verified train={training}, infer={inference}: {hef.name}")
    expected = {(train, infer) for train in (960, 640, 320) for infer in (960, 640, 320)}
    actual = {(row["training_input_size"], row["inference_input_size"]) for row in rows}
    assert len(rows) == 9 and actual == expected, f"Incomplete matrix: {actual}"
    inventory = ROOT / "results/hef_matrix_inventory.json"
    inventory.parent.mkdir(exist_ok=True)
    with inventory.open("w", newline="\n") as handle:
        handle.write(json.dumps(sorted(rows, key=lambda r: (-r["training_input_size"], -r["inference_input_size"])), indent=2) + "\n")
    print(f"All nine exports verified. Inventory: {inventory}")


if __name__ == "__main__":
    main()

"""Evaluate all nine HEFs on the Pi validation split and save one table."""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    if args.frames < 1 or args.warmup < 0:
        parser.error("frames must be positive and warmup nonnegative")
    inventory = json.loads((ROOT / "results/hef_matrix_inventory.json").read_text())
    expected = {(t, s) for t in (960, 640, 320) for s in (960, 640, 320)}
    assert len(inventory) == 9
    assert {(r["training_input_size"], r["inference_input_size"]) for r in inventory} == expected
    for item in inventory:
        if not (ROOT / item["hef"]).is_file():
            raise FileNotFoundError(ROOT / item["hef"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "runs/benchmarks" / f"hef_matrix_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in inventory:
        training, inference = item["training_input_size"], item["inference_input_size"]
        run_dir = output / f"train{training}_infer{inference}"
        print(f"Evaluating train={training}, infer={inference}", flush=True)
        subprocess.run([
            sys.executable, str(ROOT / "scripts/benchmark_image_sizes.py"),
            "--model", str(ROOT / item["export_directory"]),
            "--data", str(ROOT / "datasets/pothole_roboflow/data.yaml"),
            "--split", "val", "--sizes", str(inference), "--device", "cpu",
            "--batch", "1", "--workers", "0", "--frames", str(args.frames),
            "--warmup", str(args.warmup), "--output", str(run_dir),
        ], cwd=ROOT, check=True)
        summary = json.loads((run_dir / "summary.json").read_text())
        result = summary["runs"][0]
        rows.append({
            "training_input_size": training, "inference_input_size": inference,
            "precision": result["precision"], "recall": result["recall"],
            "map50": result["map50"], "map50_95": result["map50_95"],
            "latency_mean_ms": result["latency"]["mean_ms"],
            "latency_median_ms": result["latency"]["median_ms"],
            "latency_p95_ms": result["latency"]["p95_ms"],
            "validation_images": summary["validation_images"],
            "hef_sha256": item["hef_sha256"],
            "summary_json": (run_dir / "summary.json").relative_to(ROOT).as_posix(),
        })
        with (output / "matrix.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "matrix.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Completed all nine runs: {output / 'matrix.csv'}", flush=True)


if __name__ == "__main__":
    main()

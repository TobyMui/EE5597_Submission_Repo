# Bicycle pothole detection — EE 5597

Toby Mui · Submission snapshot prepared December 12, 2026.

YOLO11n pothole detection on a Raspberry Pi 5 with the 26 TOPS Hailo-8
AI HAT+. The report compares models trained at 320, 640, and 960 pixels,
each evaluated at all three inference resolutions, and examines field
photographs, prediction latency, system energy, and browser alerts.

## Start here

- [Workstation setup and commands](docs/workstation.md)
- [Raspberry Pi setup and commands](pothole-pi-transfer/README.md)
- [Results and source records](results/README.md)
- [Dataset and model information](docs/data-and-models.md)
- [Submission checks](docs/validation.md)

## Layout

| Path | Contents |
| --- | --- |
| `scripts/` | Workstation training and validation code |
| `models/` | Three Roboflow checkpoints, pretrained YOLO11n weights, and the exploratory HRP4K checkpoint |
| `datasets/` | The common 465/133/67 train/validation/test split |
| `pothole-pi-transfer/` | Pi acquisition, inference, alert and compilation code, Hailo exports, and Pi input data |
| `results/` | Selected training records, validation summaries, field predictions, and power records |

The Pi folder is an ordinary part of this repository, not a Git submodule.
It preserves the original scripts' directory structure. Python code and model
binaries are copied without changes. The workstation dataset YAML uses local
relative paths so the copied dataset can be found from this checkout.

The report is submitted separately. Available experimental records and their
limitations are described in [results/README.md](results/README.md).

## Attribution

The dataset's original source and ODbL v1.0 attribution are retained beside
each dataset copy. YOLO11n and its runtime are provided by Ultralytics;
Hailo compilation/runtime and Raspberry Pi camera software are separate
dependencies. See [data and models](docs/data-and-models.md).

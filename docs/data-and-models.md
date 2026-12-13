# Data and models

## Dataset

The active dataset is Roboflow `brad-dwyer/pothole-voxrl`, version 1:
<https://universe.roboflow.com/brad-dwyer/pothole-voxrl/dataset/1>.
Original provider: Atikur Rahman Chitholian. Source metadata identifies the
license as ODbL v1.0. The original `README.dataset.txt`, `README.roboflow.txt`,
and Roboflow metadata in `data.yaml` are preserved.

Both code areas include the same 465 training, 133 validation, and 67 test
image/label pairs. They are copied into the locations the original scripts
expect, so workstation and Pi folders can be used separately. Reported
validation is not a held-out test evaluation.

`datasets/pothole_roboflow_465_comparison/comparison_provenance.json` records
the two training pairs restored after an earlier annotation review. Existing
HEFs were calibrated on the earlier 463-image training snapshot. To reconstruct
that calibration image list from the 465-image set, exclude the two
`restored_pairs` entries (and their matching labels). The supplied exporters
use their current dataset configuration; they do not automatically reconstruct
the earlier calibration list.

Dataset configurations use paths relative to their YAML directory. The
workstation YAML's original `../train` style paths were normalized for this
checkout; image and label bytes were preserved.

## Models

Three supplied checkpoints are copied into `models/` for workstation use
and `pothole-pi-transfer/models/` for Pi tools. Copies are byte-identical.
The generic starting weights are in `models/pretrained/yolo11n.pt`.
The HRP4K checkpoint used for the exploratory test-set comparison is in
`models/exploratory/hrp4k_yolo11n_1280.pt`; its training dataset is not bundled.
Nine HEF folders are under `pothole-pi-transfer/models/hailo/`; each retains
its model, input-size metadata, NMS settings, and build manifest.

`pothole-pi-transfer/results/hef_matrix_inventory.json` maps training and
inference sizes to file names and SHA-256 hashes. Some HEF file names include
`960` because of the original checkpoint name; use the containing directory,
inventory, and `metadata.yaml` to identify the actual input resolution.

Training/inference uses Ultralytics YOLO11n. Its software and pretrained
weights retain their upstream terms; this submission does not assign a new
license to third-party data, software, or models. Hailo and Raspberry Pi
runtime software are installed separately.

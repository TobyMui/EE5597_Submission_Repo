# Workstation

Run commands from the repository root. Recorded environment: Windows,
Python 3.12, CUDA PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
Ultralytics 8.4.162, and an NVIDIA RTX 5070 Ti.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` describes the recorded CUDA workstation environment.
Use a PyTorch build appropriate to another platform if needed; the Pi setup
is separate.

## Train

The three report models used the same split, seed 42, maximum 120 epochs,
patience 25, and effective batch 11. The initial 960 run selected batch 11
automatically; specify 11 explicitly to repeat the comparison. These commands
start new training runs from the generic pretrained YOLO11n weights:

```powershell
foreach ($size in 960,640,320) {
  .venv\Scripts\python.exe scripts/training/train_pothole_baseline.py --imgsz $size --batch 11 --epochs 120 --patience 25 --seed 42 --name "pothole_report_$size"
}
```

The supplied starting weights are `models/pretrained/yolo11n.pt`.
The already trained Roboflow report checkpoints are in `models/`.

## Validate the supplied checkpoints

```powershell
$models = @('models/pothole_yolo11n_960.pt', 'models/pothole_yolo11n_640_batch11.pt', 'models/pothole_yolo11n_320_batch11.pt')
foreach ($model in $models) {
  .venv\Scripts\python.exe scripts/benchmarks/benchmark_image_sizes.py --model $model --sizes 960 640 320 --split val --batch 8 --device 0 --frames 100 --warmup 10
}
```

The benchmark writes new timestamped folders in `runs/benchmarks/`. Latency
uses batch 1 and decoded images, excluding disk reads and camera capture.
The provided report matrix is in `results/workstation/validation/`.
The test split is supplied but was not used for the reported resolution matrix.

## Exploratory HRP4K comparison

The report also evaluates an HRP4K-trained checkpoint on the same 67 Roboflow
test images as the Roboflow baseline, at 1280 pixels. The saved HRP4K
checkpoint and both original test summaries are included. To repeat evaluation:

```powershell
.venv\Scripts\yolo.exe detect val model=models/exploratory/hrp4k_yolo11n_1280.pt data=datasets/pothole_roboflow_465_comparison/data.yaml split=test imgsz=1280 batch=8 device=0 workers=4
.venv\Scripts\yolo.exe detect val model=models/pothole_yolo11n_960.pt data=datasets/pothole_roboflow_465_comparison/data.yaml split=test imgsz=1280 batch=8 device=0 workers=4
```

The HRP4K training script is included as well, but its curated 2,273-image
training snapshot and 900-image validation split are not bundled. Training it
again requires those inputs and a matching `--train-data` configuration.
The D40 checkpoint and three photos for the separate exploratory visual
comparison have not yet been identified for inclusion.

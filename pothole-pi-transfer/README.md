# Raspberry Pi implementation

Run the following commands from this `pothole-pi-transfer/` directory.
Target hardware: Raspberry Pi 5, 26 TOPS AI HAT+ (Hailo-8), and Camera Module 3.
Use the Pi's working HailoRT/Picamera2 environment when available. The commands
below describe a fresh environment; a fresh installation was not exercised
as part of preparing this submission.

## Environment

On compatible 64-bit Raspberry Pi OS, install the OS Hailo-8 runtime and
camera packages, then reboot if required by that installation:

```sh
sudo apt install python3-venv hailo-all python3-picamera2
hailortcli fw-control identify
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements.txt
```

Do not install the workstation CUDA requirements on the Pi. Hailo driver,
firmware, and runtime must be compatible with each other. The model build
manifests record Hailo Dataflow Compiler 3.34.0. The Hailo runtime itself is
provided by the Pi OS installation rather than this repository.

## Verify models and run the validation matrix

```sh
.venv/bin/python scripts/verify_hailo_matrix.py
.venv/bin/python scripts/run_hef_matrix.py --frames 100 --warmup 10
```

The supplied report matrix is `results/hef_matrix_20261106T010358Z.csv`.
New runs go under `runs/benchmarks/`. The model inventory identifies all
nine training/input combinations and the exact checkpoint and HEF hashes.

## Field photographs

Five original photos are included in `assets/measured_distance/`.

```sh
for size in 320 640 960; do
  .venv/bin/python scripts/run_measured_distance.py --training-size "$size" --sizes 320 640 960 || break
done
```

This uses confidence 0.10, square letterboxing, and the runner's documented
overlapping-box filter. Use `--raw-boxes` to omit that extra filter. The final
40 ft image is `40ft (5).jpg`; reference annotations and archived predictions
are in the parent repository's `results/field/` folder.

## Camera and alerts

```sh
.venv/bin/python scripts/live_pothole_alert.py --source csi --interval-ms 200
```

This selects the 640-trained, 640-input HEF. Camera frames are 1280 × 720 at
20 fps with focus locked at infinity. For the indoor power conditions, select
the intended export with `--model`, vary `--interval-ms`, and measure system
input energy with an external meter. The script does not measure watts.

For the separate 100-message browser delivery test:

```sh
.venv/bin/python scripts/iphone_alert_test.py --interval 0.5 --count 100
```

Connect the iPhone to the same local network, open the URL printed by the
server, enable and test sound, wait for clock synchronization, then start a
timed run and export the CSV. This measures estimated send-to-browser delay,
not camera-to-audible-warning time. Keep the Python server and matching HTML
client together.

Photo/video phone controllers and boot-recorder scripts are included under
`scripts/`. Use their `--help` output to choose acquisition settings. Run one
camera user at a time. Service files are templates requiring installation on
the Pi; copying this repository does not enable any service.

## Hailo compilation

The supplied HEFs are ready for the Hailo-8. Recompilation requires a separate
Linux x86_64 Hailo DFC environment with Ultralytics 8.4.162 and the licensed
Hailo compiler installation. From this directory, for example:

```sh
python scripts/export_hailo_matrix.py --train-size 640 --infer-size 640
```

The exporter refuses to overwrite an existing export. `export_hailo_960.py`
contains the original 960-input allocation workaround, and
`compile_remaining_matrix.sh` handles the six exports trained at 320/640.
Existing exports used a 463-image calibration snapshot; the included current
training dataset has 465 images. See the parent `docs/data-and-models.md`
before treating a new compilation as an exact reproduction of an archived HEF.

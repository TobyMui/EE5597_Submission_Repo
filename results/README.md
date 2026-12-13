# Results and provenance

Files are copied from the working project without changing recorded results.
Original absolute paths inside archived JSON/YAML are historical metadata;
they are not configuration paths for a new run.

| Report evidence | Source in this repository |
| --- | --- |
| Workstation 3 × 3 resolution matrix | `workstation/validation/training_inference_*/summary.csv` and `.json` |
| Three training histories and settings | `workstation/training/train960/`, `train640/`, `train320/` |
| Pi 3 × 3 matrix | `../pothole-pi-transfer/results/hef_matrix_20261106T010358Z.csv` |
| Model identities and compiler settings | `../pothole-pi-transfer/results/hef_matrix_inventory.json` and export `build_info.json` files |
| Earlier Pi prediction-latency sessions | `../pothole-pi-transfer/results/pi_hef_inference_runs.csv` |
| 600-call latency table, trained at 960 pixels | `pi_latency/image_sizes_20261023T061054Z/` (320 input), `image_sizes_20261023T061128Z/` (640), `image_sizes_20261023T061219Z/` (960) |
| Exploratory HRP4K/Roboflow test comparison | `exploratory/hrp4k/roboflow_test_summary.json` and `exploratory/roboflow_test_1280_reference.json`; HRP4K training settings/history in `exploratory/hrp4k/training/` |
| Final five-photo Pi predictions, all nine configurations | `field/final/<original-run-id>/results.json` and `summary.csv` |
| Earlier distance-photo records | `field/earlier/<original-run-id>/`; retained separately from the final 40 ft analysis |
| Reference annotations and matching summaries | `field/annotations/` |
| Indoor camera power measurements | `power/live_camera_power.csv` |
| Available CPU/Hailo and energy notes | `power/manual-notes/source-1.png`, `source-2.png` |
| Browser alert delivery measurements | [Original CSV](alerts/iphone-alert-test.csv) and [verified summary](alerts/summary.json) |

Final field records preserve input-photo, checkpoint, and HEF hashes.
`final-40ft-matrix-matches.csv` identifies the original run summaries used
for its rows. Runs originally under `runs/measured_distance_predictions/`
are supplied under `field/final/`, retaining the same run IDs.
The 40 ft annotations are in `40ft-replacement-reference.json`.
Earlier distance matching uses `distance-reference-boxes.json`; retain the
image/run distinction when comparing these analyses.

## Browser alert run

The original export contains 121 data records. The first 21 are earlier
records marked `not armed`; the final 100 form the timed run, with IDs 1–100
in order, no missing or duplicate IDs, the page visible, and audio status
`started` throughout. The reported analysis uses data records 22–121
(CSV lines 23–122 including the header), not all 121 records.

For `estimated_one_way_ms`, the timed run gives median 10.045 ms, p95
20.3615 ms, and maximum 32.27 ms. Rounded to two decimal places, these match
the report's 10.05, 20.36, and 32.27 ms. The p95 uses linear interpolation
at sorted index `(n - 1) * 0.95`. The run spans December 11, 2026,
05:46:41.036–05:47:30.655 UTC. Audio status records browser behavior;
it does not measure acoustic output timing or rider audibility.

## Available-record limitations

The core Roboflow resolution experiments have their input data, selected
models, benchmark code, and saved results. The alert CSV and indoor power
readings support recalculation of those reported summaries. Exact hardware
timing and power still require the physical setup and need not repeat exactly.

The collection does not yet reproduce every experiment or illustration in
the report. The exact D40 checkpoint and three early field photos used for
the exploratory visual comparison have not been identified for inclusion.
The curated HRP4K training snapshot is not bundled, although its selected
checkpoint, training records, training code, and test evaluation summaries are.
Original footage/extraction steps for the bicycle-blur illustration are
also outside this submission.

Manual CPU/Hailo notes contain three
energy readings per backend but incomplete per-run latency entries. The
preliminary energy notes also do not resolve all timing/frame-count details.
These records should not be interpreted as complete machine-readable logs.
The exact Pi runtime/camera package versions and original `aiohttp` version
are not recorded here, and a fresh Pi installation has not been tested.

## Scope

This collection omits generated videos and repeated overlays, compiler
intermediates, environment folders, unrelated demonstrations, and unselected
training runs. The report and
images used only for its presentation are submitted separately. Input photos
for the field evaluation remain in `../pothole-pi-transfer/assets/measured_distance/`.

# Submission preparation checks

Checked locally on December 12, 2026:

- Original source, model, image, and result bytes are preserved, except for the documented
  normalization of dataset YAML paths.
- All 14 Python files parse successfully. Workstation training and benchmark
  commands, and the Pi field-photo runner, display their command-line help.
- All nine Hailo exports match their recorded SHA-256 hashes and input-size
  metadata. The three checkpoint identities match the export inventory.
- Both included datasets contain 465 training, 133 validation, and 67 test
  images, each paired with its label file. Configured split paths resolve
  inside the copied dataset directories.
- The three final field runs' input-image hashes match the supplied photos.
- The supplied browser CSV reproduces the report's 100-alert statistics:
  median 10.05 ms, p95 20.36 ms, and maximum 32.27 ms, using the final
  100 records with IDs 1–100. The 21 earlier `not armed` records are retained
  in the raw export and excluded from that analysis.
- The three archived 600-call latency logs reproduce the displayed table:
  median/p95 of 7.5/7.7 ms (320 input), 21.2/21.5 ms (640), and
  52.2/53.8 ms (960), all with the 960-trained model.
- The HRP4K and Roboflow exploratory test summaries record mAP@0.5 of
  0.058 and 0.770 at 1280-pixel input on 67 Roboflow test images.
  Their selected checkpoints are included; these evaluations were not rerun
  during the packaging check.
- Relative Markdown links resolve. Shell scripts use LF line endings.

This checks the assembled code, data, models, and results. Model training, fresh Pi
installation, hardware inference, power measurements, and phone alert delivery
were not repeated while preparing the submission. Available-record gaps are
listed in `../results/README.md`.

The local repository is initialized on `main`; GitHub publishing and
instructor view access remain to be completed.

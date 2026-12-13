#!/usr/bin/env bash
set -euo pipefail

# Run in an activated Linux Hailo DFC environment; completed exports are skipped.
build_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python=${PYTHON:-python}
export_script="$build_root/scripts/export_hailo_matrix.py"
logs="$build_root/runs/hailo_build"
mkdir -p "$logs"
cd "$build_root"

for pair in '640 640' '640 320' '320 320' '640 960' '320 640' '320 960'; do
    read -r train_size infer_size <<< "$pair"
    name="pothole_train${train_size}_infer${infer_size}_conf001_hailo_model"
    source_dir="models/hailo/$name"
    if [[ -f "$source_dir/build_info.json" ]]; then
        echo "Skipping completed export $name"
        continue
    fi
    if [[ -e "$source_dir" ]]; then
        echo "Incomplete export exists: $source_dir" >&2
        exit 1
    fi
    echo "Compiling $name"
    PYTHONUNBUFFERED=1 "$python" "$export_script" \
        --train-size "$train_size" --infer-size "$infer_size" \
        > "$logs/$name.log" 2>&1
    source_hash=$(sha256sum "$source_dir"/*.hef | cut -d ' ' -f 1)
    echo "Completed $name: $source_hash"
done

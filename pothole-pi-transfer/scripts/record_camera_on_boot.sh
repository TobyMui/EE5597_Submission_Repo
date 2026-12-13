#!/usr/bin/env bash
# Record timestamped clips until the service is stopped or storage is low.
set -euo pipefail

CAMERA_TYPE=${CAMERA_TYPE:-csi}
OUTPUT_DIR=${OUTPUT_DIR:-"$HOME/Videos/pothole"}
CLIP_SECONDS=${CLIP_SECONDS:-60}
MIN_FREE_MB=${MIN_FREE_MB:-2048}
WIDTH=${WIDTH:-1280}
HEIGHT=${HEIGHT:-720}
FPS=${FPS:-20}
USB_DEVICE=${USB_DEVICE:-/dev/video0}

for value in CLIP_SECONDS MIN_FREE_MB WIDTH HEIGHT FPS; do
    if ! [[ ${!value} =~ ^[1-9][0-9]*$ ]]; then
        echo "$value must be a positive integer" >&2
        exit 2
    fi
done

case "$CAMERA_TYPE" in
    csi) command -v rpicam-vid >/dev/null || { echo 'rpicam-vid is missing' >&2; exit 2; } ;;
    usb) command -v ffmpeg >/dev/null || { echo 'ffmpeg is missing' >&2; exit 2; } ;;
    *) echo 'CAMERA_TYPE must be csi or usb' >&2; exit 2 ;;
esac

mkdir -p -- "$OUTPUT_DIR"
echo "Recording $CAMERA_TYPE camera to $OUTPUT_DIR" >&2

while true; do
    free_kb=$(df -Pk -- "$OUTPUT_DIR" | awk 'NR == 2 {print $4}')
    if ! [[ $free_kb =~ ^[0-9]+$ ]]; then
        echo 'Could not check free disk space' >&2
        exit 1
    fi
    if (( free_kb < MIN_FREE_MB * 1024 )); then
        echo "Stopping: less than $MIN_FREE_MB MB free on recording filesystem" >&2
        exit 0
    fi

    stamp=$(date -u +%Y%m%dT%H%M%S%NZ)
    output="$OUTPUT_DIR/clip_${stamp}.mp4"
    if [[ -e $output ]]; then
        echo "Refusing to overwrite $output" >&2
        exit 1
    fi
    echo "Starting $output" >&2
    if [[ $CAMERA_TYPE == csi ]]; then
        rpicam-vid --nopreview --timeout "$((CLIP_SECONDS * 1000))" \
            --width "$WIDTH" --height "$HEIGHT" --framerate "$FPS" \
            --codec libav --output "$output"
    else
        ffmpeg -hide_banner -loglevel warning -f v4l2 \
            -framerate "$FPS" -video_size "${WIDTH}x${HEIGHT}" \
            -i "$USB_DEVICE" -t "$CLIP_SECONDS" \
            -c:v libx264 -preset veryfast -pix_fmt yuv420p "$output"
    fi
    echo "Finished $output" >&2
done

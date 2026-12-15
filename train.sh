#!/usr/bin/env bash
# Train in separate processes so each task starts with a fresh GPU context.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p weights
for task in seg obb; do
    file="weights/yolo26s-$task.pt"
    if [[ ! -f "$file" ]]; then
        curl -fLsS --retry 2 -o "$file.tmp" "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-$task.pt"
        mv "$file.tmp" "$file"
    fi
done
sha256sum --check weights.sha256
for task in seg obb; do
    if [[ ! -f "runs/baseline200/$task/training.json" ]]; then
        python train.py "$task"
    fi
done
python train.py compare

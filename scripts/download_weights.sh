#!/usr/bin/env bash
# Downloads the pre-trained YOLOv3 weights (about 248 MB) into models/
set -euo pipefail
cd "$(dirname "$0")/.."
curl -fL --retry 3 -o models/yolov3.weights.part https://pjreddie.com/media/files/yolov3.weights
mv models/yolov3.weights.part models/yolov3.weights
echo "Saved models/yolov3.weights"

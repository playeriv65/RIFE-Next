#!/bin/bash
# Speed of a LiteRT file on the GPU of an Android phone, with LiteRT's own benchmark program: tools/phone.sh FILE.tflite
# 32-bit floats: the places at which a picture is read do not fit into 16 bits. It fails if the GPU does not take every operator.
set -euo pipefail
file=$1; folder=/data/local/tmp/rife-litert
url=https://storage.googleapis.com/litert/binaries/2.5.0/android_arm64/benchmark_model
program=$(mktemp); trap 'rm -f "$program"; adb shell rm -rf "$folder"' EXIT
curl -sSfo "$program" "$url"
adb shell mkdir -p "$folder"
adb push "$program" "$folder/benchmark_model"
adb push "$file" "$folder/model.tflite"
adb shell chmod +x "$folder/benchmark_model"
adb shell "$folder/benchmark_model" --graph="$folder/model.tflite" --use_gpu=true --use_cpu=false --require_full_delegation=true --gpu-precision=fp32 \
  --warmup_min_secs=5 --min_secs=5 --num_runs=20

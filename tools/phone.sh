#!/bin/bash
# Speed of a LiteRT file on the GPU of an Android phone, with LiteRT's own benchmark program: tools/phone.sh FILE.tflite
# 32-bit floats: the places at which a picture is read do not fit into 16 bits. The output says how many operators the GPU delegate took.
set -euo pipefail
file=$1; folder=/data/local/tmp/rife-litert
url=https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
program=$(mktemp); trap 'rm -f "$program"; adb shell rm -rf "$folder"' EXIT
curl -sSfo "$program" "$url"
adb shell mkdir -p "$folder"
adb push "$program" "$folder/benchmark_model"
adb push "$file" "$folder/model.tflite"
adb shell chmod +x "$folder/benchmark_model"
adb shell "$folder/benchmark_model" --graph="$folder/model.tflite" --use_gpu=true --gpu_precision_loss_allowed=false --use_xnnpack=false \
  --warmup_min_secs=5 --min_secs=5 --num_runs=100

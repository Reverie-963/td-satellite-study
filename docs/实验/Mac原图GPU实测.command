#!/bin/zsh
set -eu
cd "${0:A:h}"
export PYTORCH_ENABLE_MPS_FALLBACK=0
python_bin="${TD_PYTHON:-$HOME/.local/share/venvs/swing-ai-vision/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi
archive="${1:-../../datasets.zip}"
mkdir -p .artifacts
log=".artifacts/native-mps-$(date +%Y%m%d-%H%M%S)-$$.log"
print "使用 640×640 课程原图和标准 FCOS ResNet-50-FPN 验证 GPU 训练与预测。日志 $log"
set -o pipefail
"$python_bin" check_native_gpu.py "$archive" --device mps 2>&1 | tee "$log"

#!/bin/zsh
set -eu -o pipefail
cd "${0:A:h}"
py="${TD_PYTHON:-$HOME/.local/share/venvs/swing-ai-vision/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
if ! "$py" -c 'import scipy' 2>/dev/null; then
  ver=$("$py" -c 'import sys; print("%d.%d"%sys.version_info[:2])')
  export PYTHONPATH="$PWD/.artifacts/native-python-$ver${PYTHONPATH:+:$PYTHONPATH}"
fi
model="${2:-fcos_transfer}"
case "$model" in
  fcos_transfer|retina_transfer) ;;
  *) print -u2 "未知的 Mac 训练配置：$model"; exit 2 ;;
esac
if ! "$py" -c 'import torch, torchvision, scipy; assert torch.backends.mps.is_available()' ; then
  print -u2 "请在可使用 MPS 的 Mac 本机训练终端运行。"
  exit 1
fi
base="$HOME/Library/Application Support/TD-Satellite"
exec /usr/bin/caffeinate -i "$py" -u three_device_results.py train \
  --archive "${1:-../../datasets.zip}" --model "$model" --device mps \
  --runs "$base/native640-v1" --out "$base/task123-inbox"

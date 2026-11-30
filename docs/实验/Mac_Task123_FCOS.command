#!/bin/zsh
set -eu -o pipefail
cd "${0:A:h}"
py="${TD_PYTHON:-$HOME/.local/share/venvs/swing-ai-vision/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
if ! "$py" -c 'import scipy' 2>/dev/null; then
  ver=$("$py" -c 'import sys; print("%d.%d"%sys.version_info[:2])')
  export PYTHONPATH="$PWD/.artifacts/native-python-$ver${PYTHONPATH:+:$PYTHONPATH}"
fi
base="$HOME/Library/Application Support/TD-Satellite"
exec /usr/bin/caffeinate -i "$py" -u three_device_results.py train \
  --archive "${1:-../../datasets.zip}" --model fcos_transfer --device mps \
  --runs "$base/native640-v1" --out "$base/task123-inbox"

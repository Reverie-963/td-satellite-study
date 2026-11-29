#!/bin/zsh
set -eu -o pipefail
cd "${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
py="${TD_PYTHON:-$HOME/.local/share/venvs/swing-ai-vision/bin/python}"
if [[ ! -x "$py" ]]; then py="$(command -v python3)"; fi
if ! "$py" -c 'import scipy' 2>/dev/null; then
  ver=$("$py" -c 'import sys; print("%d.%d"%sys.version_info[:2])')
  scipy_pkg="$HOME/.local/share/venvs/adp-rtmpose/lib/python$ver/site-packages/scipy"
  if [[ -d "$scipy_pkg" ]]; then
    mkdir -p ".artifacts/native-python-$ver"
    ln -sfn "$scipy_pkg" ".artifacts/native-python-$ver/scipy"
    export PYTHONPATH="$PWD/.artifacts/native-python-$ver${PYTHONPATH:+:$PYTHONPATH}"
  fi
fi
"$py" -c 'import torch,torchvision,scipy; assert torch.backends.mps.is_available(), "请在有 GPU 访问权限的 Mac 终端运行"'
archive="${1:-../../datasets.zip}"
out="${TD_RUN_DIR:-$HOME/Library/Application Support/TD-Satellite/native640-v1}"
mkdir -p "$out"
exec 3>>"$out/queue.log"
print "结果和断点目录：$out"
failed=0
for model in fcos yolo cnn retina unet corner faster ssd detr sparse; do
  print "$(date) $model" >&3
  if ! /usr/bin/caffeinate -i "$py" -u train_native.py "$archive" --model "$model" --output "$out" 2>&1 | /usr/bin/tee -a "$out/$model.log"; then
    print "$model failed" >&3
    failed=1
  fi
done
exit $failed

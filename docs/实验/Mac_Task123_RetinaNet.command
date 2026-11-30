#!/bin/zsh
set -eu -o pipefail
cd "${0:A:h}"
archive="${1:-../../datasets.zip}"
base="$HOME/Library/Application Support/TD-Satellite"
/bin/zsh ./Mac_Task123_FCOS.command "$archive" retina_transfer
python3 three_device_results.py collect --archive "$archive" --inbox "$base/task123-inbox" \
  --models fcos_transfer retina_transfer --out "$base/task123-fcos-retina.csv"

#!/bin/bash
# Download the CIFAR-FS pickles released with MetaOptNet (public Google Drive file, 167 MB)
# into the directory given as $1 (default ./cifar_fs). Needs gdown (pip install gdown).
set -euo pipefail
dest="${1:-./cifar_fs}"
mkdir -p "$dest"
tmpzip="$(mktemp -d)/CIFAR-FS.zip"
gdown 1GjGMI0q3bgcpcB_CjI40fX54WgLPuTpS -O "$tmpzip"
unzip -q -j "$tmpzip" '*.pickle' -d "$dest"
rm -f "$tmpzip"
ls -la "$dest"

#!/bin/bash
# Draws the still and the clip of the run each level shows, one level after the other, on GPU 1.   bash tools/level_films.sh [LEVEL SEED ...]
cd "$(dirname "$0")/.."; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; PY=~/Documents/papers/embodiome/notebook-venv/bin/python
if [ $# -gt 0 ]; then L=$(printf '%s %s\n' "$@"); else L=$($PY tools/build_arc_wall.py shown); fi
while read -r k s; do $PY -W ignore poster/levels.py still "$k" "$s" 0.6 2>&1 | grep done; $PY -W ignore poster/levels.py clip "$k" "$s" 1 2>&1 | grep done; done <<< "$L"

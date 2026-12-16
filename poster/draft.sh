#!/bin/bash
# bash poster/draft.sh QUALITY NAME...   renders scenes on GPU 1
cd "$(dirname "$0")/.."; export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1; q=$1; shift
for n in "$@"; do s=$(date +%s); ~/Documents/papers/embodiome/notebook-venv/bin/python poster/scenes.py $n $q 2>&1 | tail -n 4; echo "$n $(( $(date +%s) - s )) s"; done

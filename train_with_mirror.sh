#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
source /home/hnu1/anaconda3/etc/profile.d/conda.sh
conda activate restored_auto
cd /mnt/vdd/wcc/Ader
python run.py "$@"

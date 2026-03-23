#!/bin/bash
source /anaconda3/etc/profile.d/conda.sh && conda activate ader && export HF_ENDPOINT=https://hf-mirror.com && CUDA_VISIBLE_DEVICES=0 python run.py -c configs/vitad/vitad_realiad.py -m test --vis --vis_dir quick_vis_output data.cls_names="['audiojack', 'pcb', 'zipper']" logging.test_log_per=5 trainer.data.num_workers_per_gpu=2

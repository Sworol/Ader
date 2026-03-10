#!/usr/bin/env bash
set -euo pipefail

cd /root/ADer

run_vis() {
  local name="$1"
  local config="$2"
  local ckpt="$3"
  local vis_dir="$4"
  shift 4

  if [[ -d "$vis_dir" ]] && [[ "$(find "$vis_dir" -type f | wc -l)" -gt 0 ]]; then
    echo "[SKIP] ${name} -> ${vis_dir} already has outputs"
    return 0
  fi

  echo "=================================================="
  echo "[RUN] ${name}"
  echo "config: ${config}"
  echo "ckpt:   ${ckpt}"
  echo "out:    ${vis_dir}"

  CUDA_VISIBLE_DEVICES=0 python run.py -c "${config}" -m test vis=True "vis_dir=${vis_dir}" data.root=data/visa "model.kwargs.checkpoint_path=${ckpt}" "$@"
}

run_vis "CFA" \
  "configs/benchmark/cfa/cfa_256_100e.py" \
  "runs/CFATrainer_configs_benchmark_cfa_cfa_256_100e_20260304-092539/net.pth" \
  "runs/cfa_vis_v2"

run_vis "CFLOW" \
  "configs/benchmark/cflow/cflow_256_100e.py" \
  "runs/CFLOWTrainer_configs_benchmark_cflow_cflow_256_100e_20260303-162545/net.pth" \
  "runs/cflow_vis_v2"

run_vis "DRAEM" \
  "configs/benchmark/draem/draem_256_100e.py" \
  "runs/DRAEMTrainer_configs_benchmark_draem_draem_256_100e_20260302-222837/net.pth" \
  "runs/draem_vis_v2"

run_vis "InvAD" \
  "configs/benchmark/invad/invad_256_100e.py" \
  "runs/InvADTrainer_configs_benchmark_invad_invad_256_100e_20260302-152602/net.pth" \
  "runs/invad_vis_v2"

run_vis "RD++" \
  "configs/benchmark/rd++/rd++_256_100e.py" \
  "runs/RDPTrainer_configs_benchmark_rd++_rd++_256_100e_20260303-151624/net.pth" \
  "runs/rdpp_vis_v2"

run_vis "RD" \
  "configs/benchmark/rd/rd_256_100e.py" \
  "runs/RDTrainer_configs_benchmark_rd_rd_256_100e_20260309-105526/net.pth" \
  "runs/rd_vis_v2"

run_vis "SimpleNet" \
  "configs/benchmark/simplenet/simplenet_256_100e.py" \
  "runs/SimpleNetTrainer_configs_benchmark_simplenet_simplenet_256_100e_20260306-181516/net.pth" \
  "runs/simplenet_vis_v2" \
  "batch_test_per=1"

run_vis "UniAD" \
  "configs/benchmark/uniad/uniad_256_100e.py" \
  "runs/UniADTrainer_configs_benchmark_uniad_uniad_256_100e_20260307-100727/net.pth" \
  "runs/uniad_vis_v2"

run_vis "ViTAD" \
  "configs/benchmark/vitad/vitad_256_100e.py" \
  "runs/ViTADTrainer_configs_benchmark_vitad_vitad_256_100e_20260303-114344/net.pth" \
  "runs/vitad_vis_v2"

echo "=================================================="
echo "All visualization reruns finished."

#!/bin/bash
#SBATCH --job-name=fixed-q-chi
#SBATCH --time=02:00:00
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --chdir=/nfs/jbailey5/baileyweb/cmeiersc/Projects/transmission-sim
set -euo pipefail
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
output_root=$1
shift
.venv/bin/python -u "$output_root/source/run_fixed_q_chi_case.py" "$@"

#!/bin/bash
#SBATCH --job-name=malaria-1m-nhlog-q20
#SBATCH --output=sbatch/logs-sim/beta_nhlog_q20_%A_%a.out
#SBATCH --error=sbatch/logs-sim/beta_nhlog_q20_%A_%a.err
#SBATCH --time=48:00:00
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --array=0-2%3
#SBATCH --chdir=/nfs/jbailey5/baileyweb/cmeiersc/Projects/transmission-sim
set -euo pipefail

repo=/nfs/jbailey5/baileyweb/cmeiersc/Projects/transmission-sim
run_dir="$repo/outputs/transmission_120gen_1m_beta_nhlog1000_10000_q20_pinit_beta1_9_v3"
cd "$run_dir/source"
export PYTHONPATH="$run_dir/source"
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
# Reuse same-shape compilations across the three split jobs.
export JAX_COMPILATION_CACHE_DIR="$run_dir/jax_cache"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1

case "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}" in
  0) split=train; batches=8000; seed=2026112001 ;;
  1) split=validation; batches=800; seed=2026112002 ;;
  2) split=test; batches=800; seed=2026112003 ;;
  *) exit 1 ;;
esac

sha256sum --check SHA256SUMS
test ! -e "$run_dir/${split}.zarr"
# Exercise the largest Q at production batch size before writing a split.
"$repo/.venv/bin/python" -u - <<'PY'
import time
import jax
import numpy as np
from omegaconf import OmegaConf
from examples.build_malaria_dataset import _build_simulator
assert all(device.platform == 'gpu' for device in jax.devices()), jax.devices()
print('Devices:', jax.devices(), flush=True)
sim = _build_simulator(OmegaConf.load('examples/configs/malaria_beta_nhlog1000_10000_q20.yaml'))
assert sim.p_init.kwargs == {'a': 1.0, 'b': 9.0}, sim.p_init
start = time.monotonic()
batch = sim.simulate_batch(jax.random.key(98765), num_generations=120,
                          num_simulations=125, num_transmitted_alleles=20, p_init=.10)
counts = np.asarray(batch.num_hosts_by_state)
assert counts.shape == (125,120,62)
names = batch.parameter_names
nh = np.asarray(batch.parameters)[:, names.index('num_hosts')].astype(int)
assert np.all((nh >= 1000) & (nh <= 10000)) and len(np.unique(nh)) > 1
assert np.all(counts >= 0)
np.testing.assert_array_equal(counts.sum(-1), np.broadcast_to(nh[:, None], counts.shape[:2]))
print('Preflight Nh range:', nh.min(), nh.max(), flush=True)
print('Q=20 GPU preflight passed; seconds:', time.monotonic()-start, flush=True)
PY

"$repo/.venv/bin/python" -u -m examples.build_malaria_dataset \
  --config-name malaria_beta_nhlog1000_10000_q20 \
  seed="$seed" num_batches="$batches" \
  output.store="$run_dir/${split}.zarr" \
  hydra.run.dir="$run_dir/hydra/${split}"

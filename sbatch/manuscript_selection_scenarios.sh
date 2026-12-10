#!/bin/bash
#SBATCH --job-name=manuscript-scenarios
#SBATCH --output=sbatch/logs-sim/manuscript_scenarios_%j.out
#SBATCH --error=sbatch/logs-sim/manuscript_scenarios_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu-he
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --chdir=/nfs/jbailey5/baileyweb/cmeiersc/Projects/transmission-sim
set -euo pipefail
uv run --frozen --extra cuda12 python -u -m examples.manuscript_selection_scenarios

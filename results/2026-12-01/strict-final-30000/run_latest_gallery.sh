#!/usr/bin/env bash
#SBATCH --job-name=metro-gallery-latest
#SBATCH --account=csail
#SBATCH --partition=tig-cpu
#SBATCH --qos=tig-main
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --array=0-3
#SBATCH --output=inference-%A_%a.out
set -euo pipefail
umask 077
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
export PYTHONPATH=/data/scratch/jhliang/subway-designer-20261130-straight-round-v11/subway-designer
/data/scratch/jhliang/subway-designer-20261128-v1/subway-designer/.venv/bin/python "$SLURM_SUBMIT_DIR/infer_latest_gallery.py" --task "$SLURM_ARRAY_TASK_ID"

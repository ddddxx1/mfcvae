#!/bin/bash
#SBATCH --job-name=ENRCcmnist-DDMC-training
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/sbatch/slurm-ENRCcmnist-DDMC_%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/sbatch/slurm-ENRCcmnist-DDMC_%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

PROJECT_DIR="/home/d/dongxu/projects/mfcvae"
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python"
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"

export WANDB_DIR="$PROJECT_DIR/wandb/ENRC/cmnist/run-ENRCcmnist-DDMC" # pathchange
mkdir -p "$WANDB_DIR"

SEED="$SLURM_ARRAY_TASK_ID"
if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_training_notifications "$SEED" \
        "$PROJECT_DIR/logs/sbatch/slurm-ENRCcmnist-DDMC_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
fi

echo "Training C-MNIST with seed ${SEED}."

# 默认使用 C-MNIST 配置；提交时追加的参数可以覆盖默认值。
"$PYTHON" -u train.py \
    --config_args_path configs/enrc_cmnist.yml \
    --seed "$SEED" "$@"

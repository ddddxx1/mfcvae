#!/bin/bash
#SBATCH --job-name=ENRCgtsrb-training
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCgtsrb-multiview_%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCgtsrb-multiview_%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

PROJECT_DIR="/home/d/dongxu/projects/mfcvae"
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python"
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"

# W&B 的运行、日志和模型保存在此目录下的 wandb/run-.../files 中。
export WANDB_DIR="$PROJECT_DIR/wandb/ENRC/gtsrb/run-ENRCgtsrb-multiview" # pathchange

SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_training_notifications "$SEED" "slurm-ENRCgtsrb-multiview_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
fi

mkdir -p "$WANDB_DIR"
echo "Training GTSRB with seed ${SEED}."

# 默认不再使用针对gtsrb单独优化的 gtsrb_color_decoder 和 ROI 方法。
"$PYTHON" -u train.py \
    --config_args_path configs/enrc_gtsrb.yml \
    --multiview_enabled true \
    --seed "$SEED" \
    --ROI false "$@"
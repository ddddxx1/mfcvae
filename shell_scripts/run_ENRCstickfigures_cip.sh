#!/bin/bash
#SBATCH --job-name=ENRCstickfigures-training
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
# pathchange
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/sbatch/slurm-ENRCstickfigures-multiview_%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/sbatch/slurm-ENRCstickfigures-multiview_%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

PROJECT_DIR="/home/d/dongxu/projects/mfcvae" # pathchange
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python" # pathchange
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"

# W&B 的运行、日志和模型保存在此目录下的 wandb/run-.../files 中。
export WANDB_DIR="$PROJECT_DIR/wandb/ENRC/stickfigures/run-ENRCstickfigures-multiview" # pathchange
mkdir -p "$WANDB_DIR"
# Slurm 在脚本开始前打开日志；提交前需先创建 $PROJECT_DIR/logs。

SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_training_notifications "$SEED" "slurm-ENRCstickfigures-multiview_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
fi
echo "Training Stickfigures with seed ${SEED}."

# 默认使用 Stickfigures 配置；提交时追加的参数可以覆盖默认值。
# pathchange: train.py 和配置文件均相对于项目根目录。
"$PYTHON" -u train.py \
    --config_args_path configs/enrc_stickfigures.yml \
    --multiview_enabled true \
    --seed "$SEED" "$@"

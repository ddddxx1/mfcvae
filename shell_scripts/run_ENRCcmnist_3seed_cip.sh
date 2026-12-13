#!/bin/bash
#SBATCH --job-name=ENRCcmnist-training
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCcmnist-multiview_%A_%a.out
# pathchange
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCcmnist-multiview_%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

PROJECT_DIR="/home/d/dongxu/projects/mfcvae"
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python"
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"

# W&B 的运行、日志和模型保存在此目录下的 wandb/run-.../files 中。
export WANDB_DIR="$PROJECT_DIR/wandb/ENRC/cmnist/run-ENRCcmnist-multiview" # pathchange
mkdir -p "$WANDB_DIR"
# Slurm 在脚本开始前打开日志；提交前需先创建 $PROJECT_DIR/logs。

SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_training_notifications "$SEED" "slurm-ENRCcmnist-multiview_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
fi
echo "Training C-MNIST with seed ${SEED}."

# 默认使用 C-MNIST 配置；提交时追加的参数可以覆盖默认值。
# pathchange: train.py 和配置文件均相对于项目根目录。
"$PYTHON" -u train.py \
    --config_args_path configs/enrc_cmnist.yml \
    --multiview_enabled true \
    --seed "$SEED" "$@"

# todo: 当前实现仅借鉴了 DDMC 的粗粒度解耦思想，在 MFCVAE 的 Encoder 前引入多视图数据增强与混合机制，尚未完整实现 DDMC 的可学习混合权重、HSIC 独立性约束、细粒度解耦及 EM 聚类优化机制。

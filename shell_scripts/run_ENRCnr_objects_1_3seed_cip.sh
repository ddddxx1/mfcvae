#!/bin/bash
#SBATCH --job-name=ENRCnr_objects_1-training
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
# pathchange
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCnr_objects_1_%A_%a.out
# pathchange
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/slurm-ENRCnr_objects_1_%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

PROJECT_DIR="/home/d/dongxu/projects/mfcvae" # pathchange
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python" # pathchange
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"

# W&B 的运行、日志和模型保存在此目录下的 wandb/run-.../files 中。
export WANDB_DIR="$PROJECT_DIR/wandb/run-ENRCnr_objects-main-v1/config1" # pathchange
mkdir -p "$WANDB_DIR"
# Slurm 在脚本开始前打开日志；提交前需先创建 $PROJECT_DIR/logs。

# 通知失败不影响训练；隔离 notify.sh 的 ERR trap。
notify() (
    [[ -f "$PROJECT_DIR/notify/notify.sh" ]] || exit 0
    source "$PROJECT_DIR/notify/notify.sh"
    trap - ERR
    send_bark "$@" || echo "通知发送失败" >&2
)

SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"

notify "集群任务开始 🔛" \
    "任务: ${SLURM_JOB_NAME}，任务 ID: ${SLURM_JOB_ID}，子任务: ${SLURM_ARRAY_TASK_ID}，Seed: ${SEED}"
echo "Training NRObjects config1 with seed ${SEED}."

# 默认使用 NRObjects config1 配置；提交时追加的参数可以覆盖默认值。
# pathchange: train.py 和配置文件均相对于项目根目录。
"$PYTHON" -u train.py \
    --config_args_path configs/enrc_nr_objects_1.yml \
    --seed "$SEED" "$@"

LOG_FILE="slurm-ENRCnr_objects_1_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
notify "集群任务完成 🎉" \
    "任务: ${SLURM_JOB_NAME}，任务 ID: ${SLURM_JOB_ID}，子任务: ${SLURM_ARRAY_TASK_ID}，Seed: ${SEED} 已成功跑完！日志: ${LOG_FILE}"

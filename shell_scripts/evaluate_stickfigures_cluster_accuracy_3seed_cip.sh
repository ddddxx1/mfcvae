#!/bin/bash
#SBATCH --job-name=ENRCstickfigures-DDMC-cluster-acc
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/stickfigures/DDMC/slurm-ENRCstickfigures-DDMC-cluster-acc-%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/stickfigures/DDMC/slurm-ENRCstickfigures-DDMC-cluster-acc-%A_%a.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail

# CIP 的 NvidiaAll 分区使用节点分配，没有 GPU GRES。
# 在使用 sbatch 提交之前，创建 --output/--error 目录。
PROJECT_DIR="/home/d/dongxu/projects/mfcvae"
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python"
cd "$PROJECT_DIR"
export MPLBACKEND=Agg
export BARK_PYTHON="$PYTHON"
export PYTHONPATH="$PWD:$PWD/evaluation${PYTHONPATH:+:$PYTHONPATH}"

RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results/ENRC/stickfigures/DDMC}" # pathchange
WANDB_DIR="$PROJECT_DIR/wandb/ENRC/stickfigures/run-ENRCstickfigures-DDMC" # pathchange
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
# 默认按 seed 查找唯一的 DDMC 模型，也可用 sbatch --array=0-2 SCRIPT MODEL0 MODEL1 MODEL2。
MODEL_PATH="$("$PYTHON" shell_scripts/find_ddmc_checkpoint.py "$WANDB_DIR/wandb" "$TASK_ID" "$@")"

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_evaluation_notifications "${SLURM_JOB_NAME:-Stickfigures评估}" "$TASK_ID" \
        "$MODEL_PATH" "$RESULTS_DIR"
fi

mkdir -p "$RESULTS_DIR"
"$PYTHON" -u evaluation/evaluate_stickfigures_cluster_accuracy.py \
    --model_path "$MODEL_PATH" \
    --data_file "$PROJECT_DIR/data/enrc_data/stickfigures/stickfigures_3sub.data" \
    --results_dir "$RESULTS_DIR" \
    --output_prefix "seed${TASK_ID}" \
    --device cuda:0 \
    --batch_size 500 \
    --split test

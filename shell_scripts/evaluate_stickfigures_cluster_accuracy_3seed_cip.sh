#!/bin/bash
#SBATCH --job-name=ENRCstickfiguresmultiview-cluster-acc
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/stickfigures/multiview/slurm-ENRCstickfiguresmultiview-cluster-acc-%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/stickfigures/multiview/slurm-ENRCstickfiguresmultiview-cluster-acc-%A_%a.err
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
RESULTS_DIR="${RESULTS_DIR:-$PWD/results/ENRC/stickfigures/multiview/}"  # pathchange

# 默认按 seed 查找 run-*/files/save_dict.pt。同一 seed 有多个模型时请显式传入路径。
# sbatch --array=0-2 SCRIPT MODEL0 MODEL1 MODEL2
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( $# > 0 )); then
    MODEL_PATHS=("$@")
    if (( TASK_ID < 0 || TASK_ID >= $# )); then
        echo "No model for array task $TASK_ID; adjust --array to match MODEL_PATHS." >&2
        exit 1
    fi
    MODEL_PATH="${MODEL_PATHS[$TASK_ID]}"
else
    MODEL_PATH="$("$PYTHON" shell_scripts/find_multiview_checkpoint.py \
        "wandb/ENRC/stickfigures/run-ENRCstickfigures-multiview/wandb" "$TASK_ID")"  # pathchange
fi
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Missing checkpoint: $MODEL_PATH" >&2
    exit 1
fi

# pathchange: checkpoint 使用项目内的 data/enrc_data/stickfigures 数据路径。
# 从 PROJECT_DIR 运行，以正确解析 checkpoint 中的相对数据路径。
mkdir -p "$RESULTS_DIR"

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_evaluation_notifications "${SLURM_JOB_NAME:-Stickfigures评估}" "$TASK_ID" "$MODEL_PATH" "$RESULTS_DIR"
fi
"$PYTHON" -u evaluation/evaluate_stickfigures_cluster_accuracy.py \
    --model_path "$MODEL_PATH" \
    --data_file "$PROJECT_DIR/data/enrc_data/stickfigures/stickfigures_3sub.data" \
    --results_dir "$RESULTS_DIR" \
    --output_prefix "seed${TASK_ID}" \
    --device cuda:0 \
    --batch_size 500 \
    --split test

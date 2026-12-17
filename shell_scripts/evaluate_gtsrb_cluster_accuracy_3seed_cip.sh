#!/bin/bash
#SBATCH --job-name=ENRCgtsrb-DDMC-cluster-acc
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/gtsrb/DDMC/slurm-ENRCgtsrb-DDMC-cluster-acc-%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/gtsrb/DDMC/slurm-ENRCgtsrb-DDMC-cluster-acc-%A_%a.err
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

RESULTS_DIR="${RESULTS_DIR:-$PROJECT_DIR/results/ENRC/gtsrb/DDMC}" # pathchange
WANDB_DIR="$PROJECT_DIR/wandb/ENRC/gtsrb/run-ENRCgtsrb-DDMC" # pathchange
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
# 默认按 seed 查找唯一的 DDMC 模型，也可用 sbatch --array=0-2 SCRIPT MODEL0 MODEL1 MODEL2。
MODEL_PATH="$("$PYTHON" shell_scripts/find_ddmc_checkpoint.py "$WANDB_DIR/wandb" "$TASK_ID" "$@")"

JOB_TMP="$(mktemp -d "/tmp/mfcvae-gtsrb-eval-${SLURM_JOB_ID:-local}.XXXXXX")"
cleanup_job_tmp() {
    rm -rf -- "$JOB_TMP"
}
trap cleanup_job_tmp EXIT
if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_evaluation_notifications "${SLURM_JOB_NAME:-GTSRB评估}" "$TASK_ID" \
        "$MODEL_PATH" "$RESULTS_DIR" cleanup_job_tmp
fi

mkdir -p "$JOB_TMP/gtsrb" "$RESULTS_DIR"
rsync -r --no-perms --no-owner --no-group \
    "$PROJECT_DIR/data/enrc_data/gtsrb/" "$JOB_TMP/gtsrb/"

"$PYTHON" -u evaluation/evaluate_gtsrb_cluster_accuracy.py \
    --model_path "$MODEL_PATH" \
    --data_root "$JOB_TMP/gtsrb" \
    --results_dir "$RESULTS_DIR" \
    --output_prefix "seed${TASK_ID}" \
    --device cuda:0 \
    --batch_size 500 \
    --split test

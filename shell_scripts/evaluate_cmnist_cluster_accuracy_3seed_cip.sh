#!/bin/bash
#SBATCH --job-name=ENRCcmnist-cluster-acc
#SBATCH --array=0-2
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
# pathchange
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/cmnist/multiview/slurm-ENRCcmnistmultiview-cluster-acc-%A_%a.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/cluster_accuracy/cmnist/multiview/slurm-ENRCcmnistmultiview-cluster-acc-%A_%a.err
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
RESULTS_DIR="${RESULTS_DIR:-$PWD/results/ENRC/cmnist/multiview/}"  # pathchange

# 每个数组任务一个模型。编辑此列表，或在脚本后传递模型路径。
# 单个：sbatch --array=0 SCRIPT [MODEL_PATH]
# 多个：sbatch --array=0-2 SCRIPT MODEL0 MODEL1 MODEL2
MODEL_PATHS=( # pathchange
    "wandb/ENRC/cmnist/run-ENRCcmnist-multiview/wandb/run-20261212_172511-0lhjn7h4/files/save_dict.pt"
    "wandb/ENRC/cmnist/run-ENRCcmnist-multiview/wandb/run-20261212_172512-ttrnri7p/files/save_dict.pt"
    "wandb/ENRC/cmnist/run-ENRCcmnist-multiview/wandb/run-20261212_172513-ly75y3qo/files/save_dict.pt"
)
if (( $# > 0 )); then
    MODEL_PATHS=("$@")
fi
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#MODEL_PATHS[@]} )); then
    echo "No model for array task $TASK_ID; adjust --array to match MODEL_PATHS." >&2
    exit 1
fi
MODEL_PATH="${MODEL_PATHS[$TASK_ID]}"
if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Missing checkpoint: $MODEL_PATH" >&2
    exit 1
fi

# Stage data locally; --data_root overrides the path stored during training.
JOB_TMP="$(mktemp -d "/tmp/mfcvae-cmnist-eval-${SLURM_JOB_ID:-local}.XXXXXX")"
cleanup_job_tmp() {
    rm -rf -- "$JOB_TMP"
}
trap cleanup_job_tmp EXIT
mkdir -p "$JOB_TMP/cmnist" "$RESULTS_DIR"
rsync -r --no-perms --no-owner --no-group \
    "$PROJECT_DIR/data/enrc_data/cmnist/" "$JOB_TMP/cmnist/"
# Fast_CMNIST 的缓存位于数据目录的上一级；已有缓存可避免重复预处理。
for CACHE_PATH in "$PROJECT_DIR"/data/enrc_data/cmnist_cache_gray_*x*.pt; do
    if [[ -f "$CACHE_PATH" ]]; then
        rsync --no-perms --no-owner --no-group "$CACHE_PATH" "$JOB_TMP/"
    fi
done

if [[ -f "$PROJECT_DIR/notify/notify.sh" ]]; then
    source "$PROJECT_DIR/notify/notify.sh"
    setup_evaluation_notifications "${SLURM_JOB_NAME:-CMNIST评估}" "$TASK_ID" "$MODEL_PATH" "$RESULTS_DIR" cleanup_job_tmp
fi
"$PYTHON" -u evaluation/evaluate_cmnist_cluster_accuracy.py \
    --model_path "$MODEL_PATH" \
    --data_root "$JOB_TMP/cmnist" \
    --results_dir "$RESULTS_DIR" \
    --output_prefix "seed${TASK_ID}" \
    --device cuda:0 \
    --batch_size 500 \
    --split test

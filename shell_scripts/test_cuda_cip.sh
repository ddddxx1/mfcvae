#!/bin/bash
#SBATCH --job-name=test_cuda
#SBATCH --partition=NvidiaAll
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --chdir=/home/d/dongxu/projects/mfcvae
#SBATCH --output=/home/d/dongxu/projects/mfcvae/logs/test_cuda-%j.out
#SBATCH --error=/home/d/dongxu/projects/mfcvae/logs/test_cuda-%j.err
#SBATCH --export=ALL,TMPDIR=/tmp

set -euo pipefail
# todo: 修复开始通知，关闭这个任务的output和error输出
source /home/d/dongxu/projects/mfcvae/notify/notify.sh
send_bark "集群任务开始 🔛" \
    "任务: ${SLURM_JOB_NAME}" || echo "开始通知发送失败" >&2

# CIP's NvidiaAll partition has no GPU GRES and uses node allocations.
# Create the logs directory before sbatch; Slurm opens logs before this runs.
cd /home/d/dongxu/projects/mfcvae
PYTHON="/home/d/dongxu/venvs/mfcvae/bin/python"

echo "========== NODE =========="
hostname

echo "========== CUDA ENV =========="
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

echo "========== NVIDIA SMI =========="
nvidia-smi

echo "========== PYTORCH =========="
"$PYTHON" -u - <<'PY'
import torch

print('PyTorch version:', torch.__version__)
print('CUDA version:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())

assert torch.cuda.is_available(), 'CUDA is unavailable on the allocated node'
print('GPU name:', torch.cuda.get_device_name(0))
x = torch.randn(100, 100, device='cuda:0')
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all().item(), 'GPU computation produced invalid values'
print('GPU computation successful:', y.shape)
PY

squeue -h -r -u "$(id -un)" -t R,PD -o '%t' >&2 \
    || echo "squeue 退出码: $?" >&2

echo "CUDA test completed successfully. Job ID: ${SLURM_JOB_ID:-<unset>}"

send_bark "集群任务完成 🎉" "任务: ${SLURM_JOB_NAME}，任务 ID: ${SLURM_JOB_ID}，子任务: ${SLURM_ARRAY_TASK_ID}，Seed: ${SEED} 已成功跑完！日志: ${LOG_FILE}" || echo "完成通知发送失败" >&2

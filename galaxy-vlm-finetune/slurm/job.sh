#!/bin/bash
#SBATCH --job-name=galaxy-vlm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
# Example Slurm job: runs whatever command follows the script name. Add the partition or account of your cluster.
#   sbatch slurm/job.sh python lora_train.py --model 4b --manifest data/ceers.csv --out runs/lora_4b
# If the GPU nodes have no internet, download the model on a login node first (hf download Qwen/Qwen3-VL-4B-Instruct)
# and uncomment:
# export HF_HUB_OFFLINE=1
set -e
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
nvidia-smi --query-gpu=name --format=csv,noheader
"$@"

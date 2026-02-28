#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-08:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --account=meisam-lab
#SBATCH --job-name=rmia-mnist-dp
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# LOAD MODULES
module purge
module load python/3.9

# ACTIVATE VENV
source /work/LAS/meisam-lab/hosen/envs/PLRVO/bin/activate

# DIAGNOSTICS (optional but useful)
echo "Running on node(s): $SLURM_NODELIST"
echo "Number of GPUs allocated: $SLURM_GPUS_ON_NODE"
nvidia-smi
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Working directory: $(pwd)"

# RUN PROGRAM
python rmia_dp.py

echo "Job completed successfully"

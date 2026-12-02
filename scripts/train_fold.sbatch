#!/bin/bash
#SBATCH --job-name=hvm_nnunet
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out

FOLD=${1:-0}
PROJ=$HOME/projects/Liver_segmentation

# activate the environment (batch jobs don't read conda's setup from .bashrc reliably)
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate nnunet

export nnUNet_raw=$PROJ/nnUNet_raw
export nnUNet_preprocessed=$PROJ/nnUNet_preprocessed
export nnUNet_results=$PROJ/nnUNet_results
export nnUNet_n_proc_DA=12            # 12 CPU workers build training patches
export nnUNet_compile=f               # same as the Kaggle pilot
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # stop each worker using many threads

TR=nnUNetTrainer_save10
OUT=$nnUNet_results/Dataset501_HVM/${TR}__nnUNetPlans__3d_fullres/fold_$FOLD
[ -f "$OUT/checkpoint_final.pth" ] && { echo "fold $FOLD already finished"; exit 0; }
RESUME=""; [ -f "$OUT/checkpoint_latest.pth" ] && RESUME="--c"

echo "node: $(hostname) | fold: $FOLD | resume: ${RESUME:-no} | start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
nnUNetv2_train 501 3d_fullres $FOLD -tr $TR --npz $RESUME
echo "finished: $(date)"

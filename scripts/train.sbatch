#!/bin/bash
#SBATCH --job-name=nnunet_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# usage: sbatch scripts/train.sbatch <fold> <plans> <trainer> [dataset id, default 501] [npz]
FOLD=${1:-0}; PLANS=${2:-nnUNetPlans}; TR=${3:-nnUNetTrainer_save10}; DS=${4:-501}; NPZ=${5:-}
PROJ=$HOME/projects/Liver_segmentation
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate nnunet
export nnUNet_raw=$PROJ/nnUNet_raw nnUNet_preprocessed=$PROJ/nnUNet_preprocessed nnUNet_results=$PROJ/nnUNet_results
export nnUNet_n_proc_DA=12 nnUNet_compile=f PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DSNAME=$(basename $(ls -d $nnUNet_preprocessed/Dataset${DS}_* | head -n 1))
OUT=$nnUNet_results/$DSNAME/${TR}__${PLANS}__3d_fullres/fold_$FOLD
[ -f "$OUT/checkpoint_final.pth" ] && { echo "$DSNAME fold $FOLD ($PLANS, $TR) already finished"; exit 0; }
RESUME=""; [ -f "$OUT/checkpoint_latest.pth" ] && RESUME="--c"
EXTRA=""; [ "$NPZ" = "npz" ] && EXTRA="--npz"
echo "node $(hostname) | $DSNAME | fold $FOLD | plans $PLANS | trainer $TR | resume ${RESUME:-no} | ${EXTRA:-no npz} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
nnUNetv2_train $DS 3d_fullres $FOLD -p $PLANS -tr $TR $RESUME $EXTRA
echo "finished $(date)"

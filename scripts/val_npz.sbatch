#!/bin/bash
#SBATCH --job-name=val_npz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x_%j.out
# Re-run validation of folds 1-4 for nnU-Net and Skeleton Recall, this time saving probabilities (--npz),
# so the soft ensemble can be tuned on folds 1-4 and tested on fold 0. One GPU, models run one after another.
# Model folders are taken from models_hvm.txt (the fold_0 validation folders). Finished folds are skipped.
# usage: sbatch scripts/val_npz.sbatch ["1 2 3 4"]
FOLDS=${1:-"1 2 3 4"}
PROJ=$HOME/projects/Liver_segmentation
cd $PROJ
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate nnunet
export nnUNet_raw=$PROJ/nnUNet_raw nnUNet_preprocessed=$PROJ/nnUNet_preprocessed nnUNet_results=$PROJ/nnUNet_results
export nnUNet_n_proc_DA=12 nnUNet_compile=f PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "node $(hostname) | folds $FOLDS | $(date)"
for NAME in "nnU-Net" "Skeleton Recall"; do
  V0=$(grep -E "^\s*$NAME\s*=" models_hvm.txt | head -n 1 | cut -d= -f2- | xargs)
  T=$(basename $(dirname $(dirname "$V0")))            # <trainer>__<plans>__3d_fullres
  [ -n "$V0" ] && [[ "$T" == *__*__3d_fullres ]] || { echo "cannot read the $NAME folder from models_hvm.txt ($V0)"; exit 1; }
  REST=${T#*__}; echo "$NAME -> trainer ${T%%__*}, plans ${REST%%__*}"
done
for F in $FOLDS; do
  for NAME in "nnU-Net" "Skeleton Recall"; do
    V0=$(grep -E "^\s*$NAME\s*=" models_hvm.txt | head -n 1 | cut -d= -f2- | xargs)
    T=$(basename $(dirname $(dirname "$V0"))); TR=${T%%__*}; REST=${T#*__}; PLANS=${REST%%__*}
    D=$(dirname $(dirname "$V0"))/fold_$F
    [ -f "$D/checkpoint_final.pth" ] || { echo "skip $NAME fold $F: no checkpoint_final.pth in $D"; continue; }
    NNII=$(ls $D/validation/*.nii.gz 2>/dev/null | wc -l); NNPZ=$(ls $D/validation/*.npz 2>/dev/null | wc -l)
    if [ "$NNPZ" -gt 0 ] && [ "$NNPZ" -eq "$NNII" ]; then echo "$NAME fold $F already has $NNPZ npz"; continue; fi
    S=$(date +%s)
    nnUNetv2_train 501 3d_fullres $F -p $PLANS -tr $TR --val --npz
    echo ">>> $NAME fold $F: $(ls $D/validation/*.npz | wc -l) npz in $(( ($(date +%s) - S) / 60 )) min, $(du -sh $D/validation | cut -f1) on disk"
  done
done
echo "finished $(date)"

#!/bin/bash
#SBATCH --job-name=ircad_pred
#SBATCH --partition=gpu
#SBATCH --gres=gpu:pascal:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

FOLD=${1:-0}
PROJ=$HOME/projects/Liver_segmentation
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate nnunet
export nnUNet_raw=$PROJ/nnUNet_raw nnUNet_preprocessed=$PROJ/nnUNet_preprocessed nnUNet_results=$PROJ/nnUNet_results
export nnUNet_compile=f PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1

OUT=$PROJ/predictions/ircad_ensemble
mkdir -p $OUT
echo "node: $(hostname) | fold $FOLD | start $(date)"
nnUNetv2_predict -i $PROJ/test_ircad/imagesTs -o $OUT \
    -d 501 -c 3d_fullres -tr nnUNetTrainer_save10 -f 0 1 2 3 4
nnUNetv2_evaluate_simple $PROJ/test_ircad/labelsTs $OUT -l 1 2
echo "finished $(date)"

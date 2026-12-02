#!/bin/bash
#SBATCH --job-name=extra7
#SBATCH --partition=gpu
#SBATCH --gres=gpu:volta:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Predict the 7 recovered HVM cases (hvm_extra7/imagesTs) with every fold-0 model, one after another on ONE GPU.
# Skips models whose final checkpoint does not exist yet (e.g. SegResNet rerun) and models already predicted.
PROJ=$HOME/projects/Liver_segmentation; cd $PROJ
source $HOME/miniforge3/etc/profile.d/conda.sh; conda activate nnunet
export nnUNet_raw=$PROJ/nnUNet_raw nnUNet_preprocessed=$PROJ/nnUNet_preprocessed nnUNet_results=$PROJ/nnUNet_results
R=$nnUNet_results/Dataset501_HVM
while read NAME TR PLANS; do
  OUT=predictions/extra7_$NAME
  [ -f $R/${TR}__${PLANS}__3d_fullres/fold_0/checkpoint_final.pth ] || { echo "skip $NAME: not finished"; continue; }
  [ "$(ls $OUT/*.nii.gz 2>/dev/null | wc -l)" -ge 7 ] && { echo "skip $NAME: already predicted"; continue; }
  echo "== $NAME $(date)"
  nnUNetv2_predict -i hvm_extra7/imagesTs -o $OUT -d 501 -c 3d_fullres -f 0 -tr $TR -p $PLANS
done <<LIST
nnUNet nnUNetTrainer_save10 nnUNetPlans
ResEncL nnUNetTrainer_save10 nnUNetResEncUNetLPlans
SkeletonRecall nnUNetTrainerSkeletonRecall_save10 nnUNetPlans
SwinUNETR nnUNetTrainerSwinUNETR nnUNetPlans
MedNeXt nnUNetTrainerMedNeXt nnUNetPlans
SegResNet nnUNetTrainerSegResNet nnUNetPlans
LIST
echo "done $(date)"

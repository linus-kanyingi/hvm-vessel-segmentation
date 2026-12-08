#!/bin/bash
#SBATCH --job-name=soft_ens
#SBATCH --partition=nodes
#SBATCH --cpus-per-task=24
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
# CPU only. 1) tune on folds 1-4, 2) apply the chosen settings to fold 0, extra7 and IRCAD, 3) score them.
# Results go to results/*_softens.csv, so the main summary tables are not overwritten.
PROJ=$HOME/projects/Liver_segmentation
cd $PROJ
source $HOME/miniforge3/etc/profile.d/conda.sh
conda activate nnunet
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
set -e
python scripts/soft_ensemble.py tune --models_file models_hvm.txt --workers 8
for SET in hvm extra7 ircad; do
  OUT=predictions/${SET}_SoftEnsemble
  python scripts/soft_ensemble.py apply --models_file models_${SET}.txt --out $OUT --workers 8
  # compare: nnU-Net, Skeleton Recall, the plain ensemble (if listed) and the soft ensemble
  grep -E "^\s*(nnU-Net|Skeleton Recall|Ensemble[^=]*)\s*=" models_${SET}.txt > models_softens_${SET}.txt || true
  echo "Soft ensemble = $OUT" >> models_softens_${SET}.txt
  cat models_softens_${SET}.txt
  python scripts/collect_results.py --set $SET --models_file models_softens_${SET}.txt --baseline "nnU-Net" --tag _softens
done
echo "finished $(date)"

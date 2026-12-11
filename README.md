# Hepatic vs portal vein segmentation on HVM

Code for benchmarking 3D segmentation models that separate hepatic veins from portal veins on contrast-enhanced CT,
using the Hepatic Vessel Map (HVM) dataset (Xie et al., *Scientific Data* 2026), with 3D-IRCADb as external test.
Linus Kanyingi (CSC 722 Machine Learning Fundamentals, University of South Dakota), with Vanessa Mukita, supervised by
Dr. Debesh Jha.

**No imaging data, labels or model weights are in this repository.** Download the datasets from their sources and
respect their licences (HVM: CC BY 4.0; 3D-IRCADb: CC BY-NC-ND 4.0; LIRCAD labels: CC BY 4.0).

## Main results (HVM fold 0, 56 unseen cases, hepatic / portal)

| Model | Dice | clDice | Skeleton recall |
| --- | --- | --- | --- |
| nnU-Net v2 (baseline) | 0.756 / 0.817 | 0.786 / 0.775 | 0.735 / 0.709 |
| nnU-Net ResEnc L | 0.762 / 0.821 | 0.795 / 0.783 | 0.739 / 0.715 |
| SegResNet | 0.749 / 0.815 | 0.777 / 0.774 | 0.723 / 0.707 |
| MedNeXt-B | 0.750 / 0.812 | 0.778 / 0.764 | 0.724 / 0.701 |
| SwinUNETR | 0.746 / 0.808 | 0.767 / 0.757 | 0.705 / 0.686 |
| nnU-Net + Skeleton Recall loss | 0.745 / 0.797 | 0.781 / 0.765 | **0.817 / 0.824** |
| Ensemble (nnU-Net + Skeleton Recall, 50/50) | 0.757 / 0.816 | **0.792 / 0.785** | 0.780 / 0.774 |

No architecture beats nnU-Net; about 90% of missed vessel centreline is in vessels under 1.5 mm radius. The Skeleton
Recall loss raises skeleton recall in every case (273/273 in 5-fold cross-validation, 7/7 held-out, 20/20 IRCAD), and
the ensemble keeps nnU-Net's Dice while adding 3–7 points of recall on all three test sets.

## Environment

Tested with:

| Component | Version |
| --- | --- |
| Python | 3.11.18 |
| PyTorch | 2.5.1 (CUDA 12.1) |
| nnU-Net v2 (`nnunetv2`) | 2.5.2 |
| MONAI | 1.5.2 |
| GPU | NVIDIA V100 32 GB (one per model), Slurm cluster |

Exact package list: `requirements.txt` (`pip freeze` of the environment used).

```bash
conda create -n nnunet python=3.11 -y && conda activate nnunet
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Random seeds and reproducibility

- **Data split:** 5-fold cross-validation on 273 cases, stratified by hospital, seed **12345**; the split is fixed in
  `splits/splits_final.json` and used by every model.
- **Statistics:** bootstrap 95% confidence intervals use seed **0** (`collect_results.py`); Wilcoxon tests are exact.
- **Training:** nnU-Net v2 trains on GPU with non-deterministic cuDNN kernels and data-augmentation workers, so a
  re-run gives very close but not bit-identical numbers. To make every reported number checkable, the per-case scores
  of every model are saved in `results/` (`results/cache/*.csv`), and all scoring is done by one script.

## Data setup

1. **HVM** (Zenodo, doi:10.5281/zenodo.19885789). Released image and label file numbers do not correspond in
   Centre 2; `splits/hvm_image_annotation_pairing_v2.csv` gives the correct image for each annotation. 280 of 282
   pairs are valid: 024 (duplicate images 004/041) and 049 (no matching image) are excluded.
2. Arrange the 273 cross-validation cases as nnU-Net dataset `Dataset501_HVM` (`imagesTr/HVM_C1_001_0000.nii.gz`,
   `labelsTr/HVM_C1_001.nii.gz`; labels 0 background, 1 hepatic vein, 2 portal vein). The 7 Centre 2 cases recovered
   later (008, 029, 053, 087, 096, 164, 171) go to `hvm_extra7/imagesTs` and `hvm_extra7/labelsTs` as a held-out set.
3. Preprocess and fix the split:
   ```bash
   nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
   nnUNetv2_plan_experiment -d 501 -pl nnUNetPlannerResEncL      # for ResEnc L only
   cp splits/splits_final.json $nnUNet_preprocessed/Dataset501_HVM/
   ```
4. **3D-IRCADb-01** (https://www.ircad.fr/research/data-sets/liver-segmentation-3d-ircadb-01/) with the LIRCAD
   hepatic/portal labels (Zenodo, doi:10.5281/zenodo.13897086):
   `extract_ircad.py` → `prep_ircad.py` → `ircad_liver_masks.py` builds `test_ircad/` (images, labels, liver masks).

## Training

Copy the trainers into nnU-Net, then train fold 0 of each model (one GPU each):

```bash
cp scripts/nnUNetTrainerSOTA.py scripts/nnUNetTrainerSkeletonRecall_save10.py \
   $(python -c "import nnunetv2,os;print(os.path.dirname(nnunetv2.__file__))")/training/nnUNetTrainer/variants/

sbatch scripts/train.sbatch 0 nnUNetPlans            nnUNetTrainer_save10                # nnU-Net baseline
sbatch scripts/train.sbatch 0 nnUNetResEncUNetLPlans nnUNetTrainer_save10                # ResEnc L
sbatch scripts/train.sbatch 0 nnUNetPlans            nnUNetTrainerSkeletonRecall_save10  # Skeleton Recall loss
sbatch scripts/train.sbatch 0 nnUNetPlans            nnUNetTrainerSegResNet
sbatch scripts/train.sbatch 0 nnUNetPlans            nnUNetTrainerMedNeXt
sbatch scripts/train.sbatch 0 nnUNetPlans            nnUNetTrainerSwinUNETR
```

All models use the same preprocessing, patch size (96 × 160 × 160), augmentation, Dice + cross-entropy loss and
1,000 epochs. Optimisers: SGD lr 0.01 (nnU-Net, ResEnc L, Skeleton Recall, MedNeXt); AdamW lr 1e-4, weight decay
1e-5 (SwinUNETR, SegResNet, UNETR). `train.sbatch` resumes from the last checkpoint (saved every 10 epochs).
Folds 1–4 are trained the same way (first argument = fold).

## Prediction and evaluation

```bash
sbatch scripts/predict_extra7.sbatch                      # 7 held-out cases, every fold-0 model
nnUNetv2_predict -i test_ircad/imagesTs -o predictions/ircad_<model> -d 501 -c 3d_fullres -f 0 -tr <trainer> -p <plans> --save_probabilities

python scripts/collect_results.py --set hvm    --models_file models_hvm.txt    --baseline "nnU-Net"
python scripts/collect_results.py --set extra7 --models_file models_extra7.txt --baseline "nnU-Net"
python scripts/collect_results.py --set ircad  --models_file models_ircad.txt  --baseline "nnU-Net"
```

Models files list one `Name = prediction_folder` per line. Outputs: `results/summary_<set>.csv` (mean ± sd),
`results/radius_<set>.csv` (centreline recall by vessel radius), `results/paired_<set>.csv` (paired differences,
bootstrap CI, Wilcoxon) and per-case scores in `results/cache/`.

**Ensemble and ensemble tuning**

```bash
python scripts/postprocess_probs.py --a nnU-Net=<fold0 nnU-Net validation dir> --b "Skeleton Recall"=<fold0 SR validation dir> --out predictions/pp_fold0
sbatch scripts/val_npz.sbatch                              # folds 1-4 validation with saved probabilities
sbatch scripts/soft_ensemble.sbatch                        # tune 28 combinations on folds 1-4, test on fold 0
python scripts/fuse_by_size.py --base nnU-Net=<dir> --thin "Skeleton Recall"=<dir> --out predictions/fuse_fold0
```

## Code (`scripts/`)

| File | Purpose |
| --- | --- |
| `train.sbatch` | Slurm job: `sbatch scripts/train.sbatch <fold> <plans> <trainer> [dataset] [npz]`, resumes from checkpoints |
| `nnUNetTrainerSkeletonRecall_save10.py` | Skeleton Recall loss (Kirchhoff et al., ECCV 2024) as an nnU-Net v2 trainer |
| `nnUNetTrainerSOTA.py` | SwinUNETR, SegResNet, MedNeXt, UNETR inside the nnU-Net pipeline (MONAI networks) |
| `collect_results.py` | Dice, clDice, skeleton recall, recall by vessel radius, paired statistics vs a baseline |
| `predict_extra7.sbatch` | Predict the 7 held-out cases with every fold-0 model on one GPU |
| `postprocess_probs.py` | Threshold sweep and two-model ensemble from saved probability maps |
| `val_npz.sbatch`, `soft_ensemble.py`, `soft_ensemble.sbatch` | Ensemble tuning on folds 1–4, applied to fold 0 |
| `fuse_by_size.py` | Size-aware fusion (adds only thin branches from the recall model) |
| `qual_figure.py` | Ground truth vs models figure (axial slice + coronal vessel-tree projection) |
| `extract_ircad.py`, `prep_ircad.py`, `ircad_liver_masks.py` | 3D-IRCADb + LIRCAD test set preparation |
| `vessel_radius_recall.py`, `eval_cldice.py`, `compare_fold0.py`, `score_ircad.py` | Earlier evaluation scripts |
| `compact_probs.py`, `make_meshes.py`, `mesh_all.py`, `render_meshes.py` | Probability maps to smooth watertight STL meshes |

STU-Net, U-Mamba, DINOv2, BiomedCLIP and UNETR were trained and scored by Vanessa Mukita with the same splits and
`collect_results.py`; see the report for those results.

# Hepatic vs portal vein segmentation on HVM

Code for benchmarking 3D segmentation models that separate hepatic veins from portal veins on contrast-enhanced CT,
using the Hepatic Vessel Map (HVM) dataset (Xie et al., *Scientific Data* 2026), with 3D-IRCADb as external test.
Research project of Linus Kanyingi and Vanessa Mukita, supervised by Dr. Debesh Jha.

**No imaging data, labels or model weights are in this repository.** Download the datasets from their sources and
respect their licences (HVM: CC BY 4.0; 3D-IRCADb: CC BY-NC-ND 4.0; LIRCAD labels: CC BY 4.0).

## Main findings so far (fold 0, hepatic / portal)

| Model | Dice | Skeleton recall |
| --- | --- | --- |
| nnU-Net v2 (baseline) | 0.756 / 0.817 | 0.735 / 0.709 |
| nnU-Net ResEnc L | 0.762 / 0.821 | 0.739 / 0.715 |
| MedNeXt-B | 0.750 / 0.812 | 0.724 / 0.701 |
| SwinUNETR | 0.746 / 0.808 | 0.705 / 0.686 |
| nnU-Net + Skeleton Recall loss | 0.745 / 0.797 | **0.817 / 0.824** |

Architectures stay within about ±3 points of nnU-Net; the Skeleton Recall loss raises centreline recall in every case
on validation (56/56), held-out HVM (7/7) and IRCAD (20/20), at a cost of 1–4 Dice points.

## Data setup

- `splits/hvm_image_annotation_pairing_v2.csv`: which HVM image belongs to which annotation (released file numbers
  do not correspond in Centre 2). 280 of 282 pairs are valid: 024 (duplicate images 004/041) and 049 (no matching
  image) are excluded.
- `splits/splits_final.json`: 5-fold cross-validation on 273 cases, stratified by centre (seed 12345).
- 7 Centre 2 cases recovered after the splits were fixed (008, 029, 053, 087, 096, 164, 171) form an extra held-out
  test set (`hvm_extra7/`, not in the repo).
- Labels: 0 background, 1 hepatic vein, 2 portal vein. nnU-Net dataset `Dataset501_HVM`.

## Code (`scripts/`)

| File | Purpose |
| --- | --- |
| `train.sbatch` | Slurm job: `sbatch scripts/train.sbatch <fold> <plans> <trainer> [dataset] [npz]`, resumes from checkpoints |
| `nnUNetTrainerSkeletonRecall_save10.py` | Skeleton Recall loss (Kirchhoff et al., ECCV 2024) as an nnU-Net v2 trainer |
| `nnUNetTrainerSOTA.py` | SwinUNETR, SegResNet, MedNeXt, UNETR inside the nnU-Net pipeline (MONAI networks) |
| `collect_results.py` | Dice, clDice, skeleton recall, recall by vessel radius, paired statistics vs a baseline |
| `predict_extra7.sbatch` | Predict the 7 held-out cases with every fold-0 model on one GPU |
| `postprocess_probs.py` | Threshold sweep and two-model ensemble from saved probability maps |
| `qual_figure.py` | Ground truth vs models figure (axial slice + coronal vessel-tree projection) |
| `vessel_radius_recall.py`, `eval_cldice.py`, `compare_fold0.py`, `score_ircad.py` | Earlier evaluation scripts |
| `compact_probs.py`, `make_meshes.py`, `mesh_all.py`, `render_meshes.py` | Probability maps to smooth watertight STL meshes |
| `extract_ircad.py`, `prep_ircad.py`, `ircad_liver_masks.py` | 3D-IRCADb + LIRCAD test set preparation |

Trainers are installed by copying them into `nnunetv2/training/nnUNetTrainer/variants/` (nnU-Net v2.6, PyTorch 2.5).

## Results (`results/`)

Per-case and summary CSVs written by `collect_results.py` (`summary_*.csv`, `paired_*.csv`, `radius_*.csv`) for
`hvm` (fold 0), `ircad` (inside the liver) and `extra7`.

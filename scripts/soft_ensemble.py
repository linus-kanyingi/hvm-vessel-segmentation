"""Size-aware SOFT ensemble of two models (A = nnU-Net, B = Skeleton Recall), tuned without touching the test data.

Plain ensemble: p = 0.5*pA + 0.5*pB everywhere, vessel if p(hep)+p(por) > 0.5.
Here B's weight can depend on WHERE we are: on thin vessels B gets more say (it finds them), on thick vessels both
stay at 0.5 (nnU-Net is already good there). It stays soft, so a branch still needs some support from A, which is
what protected clDice in the plain ensemble (hard fusion lost it).

  local radius r(x): radius (mm) of the nearest centreline point of the union of both models' vessels
  wB(x) = 0.5 + (w_thin - 0.5) * ramp, ramp = 1 for r < R - 0.25 mm, 0 for r > R + 0.25 mm, linear between

Variants compared (all scored per vessel class):
  A only / B only (t 0.5), global weight wB in 0.3-0.7 x t in {0.4, 0.5}, max and geometric mean of the vessel
  probability, and size-aware w_thin in {0.6, 0.7, 0.8} x R in {1.5, 2.0} mm x t in {0.4, 0.5}.

Selection rule (fixed in advance): per vessel class, the variant with the highest mean clDice on folds 1-4.
The chosen settings are then applied, unchanged, to fold 0, the 7 held-out cases and IRCAD.

usage:
  tune : python scripts/soft_ensemble.py tune  --models_file models_hvm.txt --folds 1 2 3 4
  apply: python scripts/soft_ensemble.py apply --models_file models_extra7.txt --out predictions/extra7_SoftEnsemble
Model folders are read from the models file ("nnU-Net = dir", "Skeleton Recall = dir"); for tuning, the fold-0
validation folder path is reused with fold_0 replaced by fold_1..4. Folders must contain <case>.npz + <case>.nii.gz.
"""
import argparse
import json
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

GT_DIR = 'nnUNet_preprocessed/Dataset501_HVM/gt_segmentations'
CLS = {1: 'hep', 2: 'por'}
CHOICE = 'results/soft_ensemble_choice.json'


def variants():
    v = {'A only t0.5': ('global', 0.0, 0.5), 'B only t0.5': ('global', 1.0, 0.5)}
    for w in (0.3, 0.4, 0.5, 0.6, 0.7):
        for t in (0.4, 0.5):
            v[f'mean wB{w} t{t}'] = ('global', w, t)
    for t in (0.4, 0.5):
        v[f'max t{t}'] = ('max', None, t)
        v[f'geo t{t}'] = ('geo', None, t)
    for wt in (0.6, 0.7, 0.8):
        for r in (1.5, 2.0):
            for t in (0.4, 0.5):
                v[f'size wthin{wt} R{r} t{t}'] = ('size', (wt, r), t)
    return v


def read_models(path):
    d = {}
    for line in open(path):
        line = line.split('#')[0].strip()
        if '=' in line:
            n, p = [x.strip() for x in line.split('=', 1)]
            d[n] = p
    return d


def radius_map(mask, sp):
    """radius (mm) of the nearest centreline voxel, for every voxel"""
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    edt = ndi.distance_transform_edt(mask, sampling=sp).astype(np.float32)
    sk = skeletonize(mask) > 0
    if not sk.any():
        return np.where(mask, edt, np.inf).astype(np.float32)
    idx = ndi.distance_transform_edt(~sk, return_distances=False, return_indices=True)
    return edt[tuple(idx)]


def combine(pa, pb, kind, w, t, rad):
    if kind in ('global', 'size'):
        if kind == 'global':
            wb = w
        else:
            wt, r = w
            wb = 0.5 + (wt - 0.5) * np.clip((r + 0.25 - rad) / 0.5, 0, 1)
        p1 = (1 - wb) * pa[1] + wb * pb[1]
        p2 = (1 - wb) * pa[2] + wb * pb[2]
        fg = p1 + p2
    else:
        p1, p2 = (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2
        fa, fb = pa[1] + pa[2], pb[1] + pb[2]
        fg = np.maximum(fa, fb) if kind == 'max' else np.sqrt(fa * fb)
    seg = np.zeros(fg.shape, np.uint8)
    m = fg > t
    seg[m] = np.where(p1[m] >= p2[m], 1, 2)
    return seg


def load_pair(case, da, db, gt=None):
    """probabilities (C, z, y, x), cropped to the vessel region; spacing in the same (z, y, x) order"""
    ref = nib.load(f'{da}/{case}.nii.gz')
    sp = tuple(float(s) for s in ref.header.get_zooms()[:3][::-1])
    pa = np.load(f'{da}/{case}.npz')['probabilities'].astype(np.float32)
    pb = np.load(f'{db}/{case}.npz')['probabilities'].astype(np.float32)
    roi = ((pa[1] + pa[2]) > 0.05) | ((pb[1] + pb[2]) > 0.05)
    if gt is not None:
        roi |= gt > 0
    full = pa.shape[1:]
    if roi.any():
        nz = [np.flatnonzero(roi.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
        sl = tuple(slice(max(a[0] - 5, 0), a[-1] + 6) for a in nz)
    else:
        sl = tuple(slice(0, s) for s in full)
    return ref, sp, pa[(slice(None),) + sl], pb[(slice(None),) + sl], sl, full


def rad_for(pa, pb, sp):
    union = ((pa[1] + pa[2]) > 0.5) | ((pb[1] + pb[2]) > 0.5)
    return radius_map(union, sp)


# ---------------------------------------------------------------- tune
def tune_case(args):
    case, da, db, fold = args
    gt = np.asarray(nib.load(f'{GT_DIR}/{case}.nii.gz').dataobj).astype(np.uint8).transpose(2, 1, 0)
    ref, sp, pa, pb, sl, _ = load_pair(case, da, db, gt)
    g = gt[sl]
    rad = rad_for(pa, pb, sp)
    gsk = {c: (skeletonize(g == c) > 0 if (g == c).any() else None) for c in CLS}
    rows = []
    for name, (kind, w, t) in variants().items():
        seg = combine(pa, pb, kind, w, t, rad)
        row = {'case': case, 'fold': fold, 'variant': name}
        for c, n in CLS.items():
            G, P = g == c, seg == c
            s = G.sum() + P.sum()
            row[f'{n}_dice'] = 2 * (G & P).sum() / s if s else np.nan
            sg = gsk[c]
            spd = skeletonize(P) > 0 if P.any() else None
            tsens = (sg & P).sum() / sg.sum() if sg is not None and sg.any() else np.nan
            tprec = (spd & G).sum() / spd.sum() if spd is not None and spd.any() else np.nan
            row[f'{n}_skel_recall'] = tsens
            row[f'{n}_cldice'] = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) > 0 else 0.0
        rows.append(row)
    return rows


def tune(x):
    m = read_models(x.models_file)
    a0, b0 = m[x.a], m[x.b]
    jobs = []
    for f in x.folds:
        da, db = a0.replace('fold_0', f'fold_{f}'), b0.replace('fold_0', f'fold_{f}')
        cases = sorted(c[:-4] for c in os.listdir(da) if c.endswith('.npz') and os.path.exists(f'{db}/{c}'))
        print(f'fold {f}: {len(cases)} cases with probabilities from both models ({da} | {db})')
        jobs += [(c, da, db, f) for c in cases]
    rows = []
    with Pool(x.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(tune_case, jobs), 1):
            rows += r
            if i % 10 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    df = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    df.to_csv('results/soft_ensemble_tune_cases.csv', index=False)
    summ = df.drop(columns=['case', 'fold']).groupby('variant').mean().round(4)
    summ.to_csv('results/soft_ensemble_tune_summary.csv')
    pd.set_option('display.width', 250)
    print(f'\n=== TUNING (folds {x.folds}, {df.case.nunique()} cases): mean per variant ===')
    print(summ.sort_values('hep_cldice', ascending=False).to_string())
    choice, V = {}, variants()
    for c, n in CLS.items():
        best = summ[f'{n}_cldice'].idxmax()
        kind, w, t = V[best]
        choice[n] = {'variant': best, 'kind': kind, 'w': w, 't': t}
        base = summ.loc['A only t0.5']
        print(f'\n{n}: chosen "{best}"  clDice {summ.loc[best, f"{n}_cldice"]:.4f} (A {base[f"{n}_cldice"]:.4f}), '
              f'Dice {summ.loc[best, f"{n}_dice"]:.4f} (A {base[f"{n}_dice"]:.4f}), '
              f'skel recall {summ.loc[best, f"{n}_skel_recall"]:.4f} (A {base[f"{n}_skel_recall"]:.4f})')
    json.dump(choice, open(CHOICE, 'w'), indent=1)
    print(f'\nwrote results/soft_ensemble_tune_*.csv and {CHOICE}')


# ---------------------------------------------------------------- apply
def apply_case(args):
    case, da, db, out, choice = args
    ref, sp, pa, pb, sl, full = load_pair(case, da, db)
    rad = rad_for(pa, pb, sp)
    sh = combine(pa, pb, choice['hep']['kind'], choice['hep']['w'], choice['hep']['t'], rad)
    sp_ = combine(pa, pb, choice['por']['kind'], choice['por']['w'], choice['por']['t'], rad)
    crop = np.zeros(sh.shape, np.uint8)
    crop[sp_ == 2] = 2
    crop[sh == 1] = 1                     # rare overlap: hepatic wins
    seg = np.zeros(full, np.uint8)
    seg[sl] = crop
    img = nib.Nifti1Image(seg.transpose(2, 1, 0), ref.affine, ref.header)
    img.set_data_dtype(np.uint8)
    nib.save(img, f'{out}/{case}.nii.gz')
    return case


def apply(x):
    m = read_models(x.models_file)
    da, db = m[x.a], m[x.b]
    choice = json.load(open(CHOICE))
    for n, c in choice.items():
        if isinstance(c['w'], list):
            c['w'] = tuple(c['w'])
        print(f'{n}: {c["variant"]}')
    cases = sorted(c[:-4] for c in os.listdir(da) if c.endswith('.npz') and os.path.exists(f'{db}/{c}'))
    if not cases:
        raise SystemExit(f'no <case>.npz in both {da} and {db}: these predictions were saved without probabilities')
    print(f'{len(cases)} cases ({da} | {db}) -> {x.out}')
    os.makedirs(x.out, exist_ok=True)
    with Pool(x.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(apply_case, [(c, da, db, x.out, choice) for c in cases]), 1):
            if i % 10 == 0:
                print(f'{i}/{len(cases)}', flush=True)
    print('done')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['tune', 'apply'])
    ap.add_argument('--models_file', required=True)
    ap.add_argument('--a', default='nnU-Net')
    ap.add_argument('--b', default='Skeleton Recall')
    ap.add_argument('--folds', nargs='+', type=int, default=[1, 2, 3, 4])
    ap.add_argument('--out')
    ap.add_argument('--workers', type=int, default=6)
    x = ap.parse_args()
    tune(x) if x.mode == 'tune' else apply(x)


if __name__ == '__main__':
    main()

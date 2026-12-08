"""Inference-only improvements from saved probability maps (no retraining):
  * threshold sweep: call a voxel vessel when p(hepatic)+p(portal) > t, class = the larger of the two
  * ensemble: average the probabilities of two models (e.g. nnU-Net and Skeleton Recall), then threshold

Input: nnU-Net validation folders that contain <case>.npz (probabilities) and <case>.nii.gz (segmentation),
made with `nnUNetv2_train ... --val --npz`. Output: one folder of segmentations per variant, to score with
collect_results.py (a models file listing them all is written too).

Sanity check: for each model, the argmax segmentation rebuilt from the npz is compared with nnU-Net's own .nii.gz
(should agree on ~100% of voxels); if not, the axis order is wrong and nothing else should be trusted.

usage: python scripts/postprocess_probs.py --a nnU-Net=DIR --b "Skeleton Recall"=DIR --out predictions/pp_fold0
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np

THR = [0.3, 0.4, 0.5, 0.6, 0.7]
W = [0.5]                      # ensemble weight of model a


def probs(d, case):
    p = np.load(f'{d}/{case}.npz')['probabilities'].astype(np.float32)   # (C, z, y, x) for NibabelIO
    return p


def to_seg(p, t):
    fg = (p[1] + p[2]) > t
    seg = np.zeros(p.shape[1:], np.uint8)
    seg[fg] = np.where(p[1][fg] >= p[2][fg], 1, 2)
    return seg


def save(seg_zyx, ref, path):
    out = nib.Nifti1Image(seg_zyx.transpose(2, 1, 0), ref.affine, ref.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, path)


def one(args):
    case, a_name, a_dir, b_name, b_dir, out = args
    ref = nib.load(f'{a_dir}/{case}.nii.gz')
    pa, pb = probs(a_dir, case), probs(b_dir, case)
    msg = []
    for name, d, p in ((a_name, a_dir, pa), (b_name, b_dir, pb)):   # sanity check vs nnU-Net's own output
        own = np.asarray(nib.load(f'{d}/{case}.nii.gz').dataobj).transpose(2, 1, 0)
        agree = (np.argmax(p, 0).astype(np.uint8) == own).mean() if own.shape == p.shape[1:] else -1
        msg.append(f'{name} argmax agreement {agree:.5f}')
    variants = {}
    for t in THR:
        variants[f'{a_name} t{t}'] = to_seg(pa, t)
        variants[f'{b_name} t{t}'] = to_seg(pb, t)
        for w in W:
            variants[f'Ensemble w{w} t{t}'] = to_seg(w * pa + (1 - w) * pb, t)
    for v, seg in variants.items():
        d = f'{out}/{v.replace(" ", "_")}'
        os.makedirs(d, exist_ok=True)
        save(seg, ref, f'{d}/{case}.nii.gz')
    return case, ' | '.join(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=3)
    x = ap.parse_args()
    (an, ad), (bn, bd) = x.a.split('=', 1), x.b.split('=', 1)
    cases = sorted(f[:-4] for f in os.listdir(ad) if f.endswith('.npz') and os.path.exists(f'{bd}/{f}'))
    print(f'{len(cases)} cases with probabilities in both folders')
    with Pool(x.workers) as pool:
        for case, msg in pool.imap(one, [(c, an, ad, bn, bd, x.out) for c in cases]):
            print(case, msg, flush=True)
    names = sorted(os.listdir(x.out))
    with open(f'{x.out}/models.txt', 'w') as f:
        for n in names:
            if os.path.isdir(f'{x.out}/{n}'):
                f.write(f'{n} = {x.out}/{n}\n')
    print(f'wrote {len(names)} variants and {x.out}/models.txt')


if __name__ == '__main__':
    main()

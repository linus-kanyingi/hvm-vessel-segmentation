"""Size-aware fusion: keep the base model (nnU-Net) for everything it found, and add ONLY the thin new branches
that a recall model (Skeleton Recall) found and the base model missed.

Why not just average: averaging blurs both models everywhere, including the trunks where nnU-Net is already good.
Here nnU-Net's trunks and boundaries stay exactly as they are; the recall model only contributes new thin branches.

Per vessel class c (1 hepatic, 2 portal):
  extra  = voxels the recall model labels c, where the base model has no vessel at all
  new    = extra outside a k-voxel band around the base model's vessels   (drops mere thickening of existing vessels)
  keep   = connected pieces of `new` whose maximum thickness (distance to wall, mm) is < r   (thin branches only)
  added  = keep + the extra voxels within k voxels of it                                    (re-attach to the tree)
Variants: r in RADII (mm), k in BANDS (voxels). Output: one folder per variant + models.txt for collect_results.py.

usage: python scripts/fuse_by_size.py --base nnU-Net=DIR --thin "Skeleton Recall"=DIR --out predictions/fuse_fold0
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

RADII = [1.5, 2.0, 99.0]       # 99 = no size limit (all new branches)
BANDS = [1, 2]
STRUCT = ndi.generate_binary_structure(3, 1)


def fuse(base, thin, sp, r, k):
    out = base.copy()
    for c in (1, 2):
        T = thin == c
        extra = T & (base == 0)
        if not extra.any():
            continue
        near = ndi.binary_dilation(base > 0, STRUCT, iterations=k)
        new = extra & ~near
        lab, n = ndi.label(new, STRUCT)
        if n == 0:
            continue
        thick = ndi.distance_transform_edt(T, sampling=sp)
        mx = ndi.maximum(thick, lab, index=np.arange(1, n + 1))
        keep = np.isin(lab, np.flatnonzero(np.asarray(mx) < r) + 1)
        added = keep | (extra & ndi.binary_dilation(keep, STRUCT, iterations=k))
        out[added & (out == 0)] = c
    return out


def one(args):
    case, bdir, tdir, out = args
    b = nib.load(f'{bdir}/{case}')
    base = np.asarray(b.dataobj).astype(np.uint8)
    thin = np.asarray(nib.load(f'{tdir}/{case}').dataobj).astype(np.uint8)
    sp = b.header.get_zooms()[:3]
    nz = np.argwhere((base > 0) | (thin > 0))                 # work on the vessel bounding box only
    lo, hi = np.maximum(nz.min(0) - 5, 0), nz.max(0) + 6
    sl = tuple(slice(a, z) for a, z in zip(lo, hi))
    for r in RADII:
        for k in BANDS:
            res = base.copy()
            res[sl] = fuse(base[sl], thin[sl], sp, r, k)
            name = f'Fusion_r{"all" if r > 50 else r}_k{k}'
            os.makedirs(f'{out}/{name}', exist_ok=True)
            img = nib.Nifti1Image(res, b.affine, b.header)
            img.set_data_dtype(np.uint8)
            nib.save(img, f'{out}/{name}/{case}')
    return case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--thin', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    x = ap.parse_args()
    (bn, bd), (tn, td) = x.base.split('=', 1), x.thin.split('=', 1)
    cases = sorted(f for f in os.listdir(bd) if f.endswith('.nii.gz') and os.path.exists(f'{td}/{f}'))
    print(f'{len(cases)} cases in both folders')
    with Pool(x.workers) as pool:
        for i, c in enumerate(pool.imap(one, [(c, bd, td, x.out) for c in cases]), 1):
            if i % 10 == 0:
                print(f'{i}/{len(cases)}', flush=True)
    with open(f'{x.out}/models.txt', 'w') as f:
        f.write(f'{bn} = {bd}\n{tn} = {td}\n')
        for n in sorted(os.listdir(x.out)):
            if os.path.isdir(f'{x.out}/{n}'):
                f.write(f'{n} = {x.out}/{n}\n')
    print(f'wrote variants and {x.out}/models.txt')


if __name__ == '__main__':
    main()

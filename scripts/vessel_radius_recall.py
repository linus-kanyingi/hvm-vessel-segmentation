"""Centreline recall split by vessel radius: which vessel sizes does the model miss?

For each ground-truth vessel class (1 = hepatic, 2 = portal):
  1. skeletonize the GT vessel  -> centreline voxels
  2. distance transform (in mm) -> each centreline voxel gets the local vessel radius
  3. a centreline voxel is "found" if the prediction has the same class there
Recall is then reported per radius bin (0.5 mm steps), pooled over all cases.

usage: python vessel_radius_recall.py <pred_dir> <gt_dir> <liver_dir or -> <out.csv>
The CSV keeps per-case counts so two models can be compared case by case later.
"""
import os
import sys
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

CLASSES = {1: 'hep', 2: 'por'}
EDGES = np.r_[np.arange(0, 5.01, 0.5), np.inf]   # radius bins in mm: 0-0.5, ..., 4.5-5, >=5
NB = len(EDGES) - 1


def load(path):
    img = nib.load(path)
    return np.asarray(img.dataobj).astype(np.uint8), img.header.get_zooms()[:3]


def one(args):
    case, pdir, gdir, ldir = args
    g, zooms = load(os.path.join(gdir, case))
    p, _ = load(os.path.join(pdir, case))
    if ldir:                                       # IRCAD: score inside the liver only
        m, _ = load(os.path.join(ldir, case))
        g, p = g * (m > 0), p * (m > 0)
    nz = np.argwhere(g > 0)
    rows = []
    if len(nz) == 0:
        return rows, zooms
    lo, hi = np.maximum(nz.min(0) - 3, 0), nz.max(0) + 4     # crop around the vessels (fast)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    g, p = g[sl], p[sl]
    for c, name in CLASSES.items():
        gc = g == c
        if not gc.any():
            continue
        sk = skeletonize(gc) > 0
        radius = ndi.distance_transform_edt(gc, sampling=zooms)[sk]   # mm to nearest non-vessel voxel
        hit = p[sk] == c
        b = np.clip(np.digitize(radius, EDGES) - 1, 0, NB - 1)
        n = np.bincount(b, minlength=NB)
        tp = np.bincount(b, weights=hit, minlength=NB)
        for i in range(NB):
            if n[i]:
                rows.append((case, name, EDGES[i], int(n[i]), int(tp[i])))
    return rows, zooms


def main():
    pdir, gdir, ldir, out = sys.argv[1:5]
    ldir = None if ldir == '-' else ldir
    cases = sorted(f for f in os.listdir(pdir) if f.endswith('.nii.gz'))
    with Pool(8) as pool:
        res = pool.map(one, [(c, pdir, gdir, ldir) for c in cases])
    rows = [r for rr, _ in res for r in rr]
    zooms = np.array([z for _, z in res])
    with open(out, 'w') as f:
        f.write('case,cls,r_lo_mm,n_skel,n_found\n')
        for r in rows:
            f.write('%s,%s,%.1f,%d,%d\n' % r)

    print(f'{len(cases)} cases | median voxel spacing (mm): {np.round(np.median(zooms, 0), 2)}')
    for name in CLASSES.values():
        n = np.zeros(NB)
        tp = np.zeros(NB)
        for case, cls, rlo, nn, tt in rows:
            if cls == name:
                i = int(np.searchsorted(EDGES, rlo))
                n[i] += nn
                tp[i] += tt
        miss = n - tp
        print(f'\n{name}: overall centreline recall {tp.sum() / n.sum():.3f}')
        print(f'{"radius mm":>10} {"centreline":>11} {"recall":>7} {"share of misses":>16}')
        for i in range(NB):
            if n[i]:
                lab = f'>={EDGES[i]:.1f}' if np.isinf(EDGES[i + 1]) else f'{EDGES[i]:.1f}-{EDGES[i + 1]:.1f}'
                print(f'{lab:>10} {int(n[i]):>11} {tp[i] / n[i]:>7.3f} {miss[i] / miss.sum():>16.1%}')
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()

"""Qualitative figure: ground truth (radiologist) vs one or more models, same cases side by side.

For each selected case, two rows:
  * axial CT slice (the slice with the most true vessel) with hepatic (teal) / portal (red) overlay
  * coronal projection of the whole vessel tree (3D overview, no CT needed)
Columns: Ground truth | model 1 | model 2 | ...  Each model panel shows that case's Dice (hepatic / portal).
Display is radiological: patient's right on image left, anterior at top (axial), superior at top (coronal).

Cases: --cases A B C, or automatically the best, median and worst case by the FIRST model's mean Dice.
Use --list to only print the per-case Dice ranking (fast way to choose cases, e.g. before uploading CTs).

usage:
  python scripts/qual_figure.py --gt GTDIR --img IMGDIR --model nnU-Net=DIR [--model "ResEnc L"=DIR ...]
         [--mask LIVERDIR] [--cases X.nii.gz ...] [--n 3] [--list] --out qc/figure.png
  Image files are <case>_0000.nii.gz in IMGDIR; a missing CT is drawn as black (labels still shown).
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np

COL = {1: np.array([0.16, 0.62, 0.66]), 2: np.array([0.86, 0.25, 0.32])}   # hepatic teal, portal red


def load(p):
    img = nib.as_closest_canonical(nib.load(p))
    return np.asarray(img.dataobj), img.header.get_zooms()[:3]


def dice(g, p, c):
    a, b = g == c, p == c
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else np.nan


def score(args):
    case, gt, pred, mask = args
    g, _ = load(f'{gt}/{case}')
    p, _ = load(f'{pred}/{case}')
    if mask:
        m, _ = load(f'{mask}/{case}')
        g, p = g * (m > 0), p * (m > 0)
    return case, dice(g, p, 1), dice(g, p, 2)


def overlay(ct, lab, alpha=0.65):
    """ct 2D (any range, already windowed 0-1), lab 2D ints -> RGB."""
    rgb = np.repeat(ct[..., None], 3, axis=2)
    for c, col in COL.items():
        m = lab == c
        rgb[m] = (1 - alpha) * rgb[m] + alpha * col
    return rgb


def radiological(a2d):
    """canonical (x, y) or (x, z) slice -> image with patient right on the LEFT, anterior/superior on top."""
    return np.fliplr(np.rot90(a2d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', required=True)
    ap.add_argument('--img', default=None)
    ap.add_argument('--model', action='append', required=True, help='NAME=PRED_DIR (first one picks cases)')
    ap.add_argument('--mask', default=None, help='optional liver masks (same file names) to score/show inside the liver')
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--n', type=int, default=3)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--out', default='qc/qualitative.png')
    a = ap.parse_args()
    models = [m.split('=', 1) for m in a.model]

    first = models[0][1]
    all_cases = sorted(f for f in os.listdir(first) if f.endswith('.nii.gz'))
    with Pool(8) as pool:
        sc = pool.map(score, [(c, a.gt, first, a.mask) for c in all_cases])
    sc.sort(key=lambda r: np.nanmean(r[1:]))
    if a.list or not a.cases:
        print(f'{models[0][0]}: per-case Dice (hepatic / portal), worst to best')
        for c, h, p in sc:
            print(f'  {c:28s} {h:.3f} / {p:.3f}')
    if a.list:
        return
    cases = a.cases or [sc[-1][0], sc[len(sc) // 2][0], sc[0][0]][:a.n]   # best, median, worst
    print('cases in figure:', cases)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ncol = 1 + len(models)
    fig, ax = plt.subplots(2 * len(cases), ncol, figsize=(2.9 * ncol, 2.9 * 2 * len(cases)))
    ax = np.atleast_2d(ax)
    for r, case in enumerate(cases):
        g, sp = load(f'{a.gt}/{case}')
        m = load(f'{a.mask}/{case}')[0] > 0 if a.mask else None
        if m is not None:
            g = g * m
        cid = case[:-7]
        ip = f'{a.img}/{cid}_0000.nii.gz' if a.img else None
        ct = load(ip)[0].astype(np.float32) if ip and os.path.exists(ip) else np.full(g.shape, -1000, np.float32)
        ct = np.clip((ct + 100) / 400, 0, 1)                       # window -100 .. 300 HU
        labs = [('Ground truth', g, '')]
        for name, d in models:
            p = load(f'{d}/{case}')[0]
            if m is not None:
                p = p * m
            labs.append((name, p, f'Dice {dice(g, p, 1):.2f} / {dice(g, p, 2):.2f}'))

        z = int(np.argmax((g > 0).sum((0, 1))))                    # axial slice with most true vessel
        xy = np.argwhere(g[:, :, z] > 0)
        x0, y0 = np.maximum(xy.min(0) - 25, 0)
        x1, y1 = np.minimum(xy.max(0) + 25, g.shape[:2])
        vz = np.argwhere(g > 0)                                    # coronal crop around the whole tree
        cx0, cz0 = np.maximum(vz[:, [0, 2]].min(0) - 10, 0)
        cx1, cz1 = np.minimum(vz[:, [0, 2]].max(0) + 10, (g.shape[0], g.shape[2]))
        for k, (name, lab, sub) in enumerate(labs):
            A, Cn = ax[2 * r, k], ax[2 * r + 1, k]
            A.imshow(radiological(overlay(ct[x0:x1, y0:y1, z], lab[x0:x1, y0:y1, z])), aspect=sp[1] / sp[0])
            proj = np.zeros((cx1 - cx0, cz1 - cz0, 3))
            for c in (2, 1):                                       # portal first, hepatic drawn on top
                hit = (lab[cx0:cx1, :, cz0:cz1] == c).any(axis=1)
                proj[hit] = COL[c]
            Cn.imshow(radiological(proj), aspect=sp[2] / sp[0])
            A.set_title(f'{name}\n{sub}' if sub else f'{name}\n{cid}', fontsize=9)
            for b in (A, Cn):
                b.set_xticks([]), b.set_yticks([])
        ax[2 * r, 0].set_ylabel('axial slice', fontsize=9)
        ax[2 * r + 1, 0].set_ylabel('coronal projection', fontsize=9)
    fig.suptitle('Ground truth vs model predictions  (teal = hepatic vein, red = portal vein; Dice hepatic / portal)',
                 fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

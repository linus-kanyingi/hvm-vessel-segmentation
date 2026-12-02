"""LiTS training CT (Kaggle mirror, 2 zips) + Zhang et al. Couinaud labels -> nnU-Net Dataset505_LiTS_Couinaud.

131 cases. Labels: 0 background, 1-8 = Couinaud segments I-VIII (Zhang et al., MIT licence).
LiTS images: CC BY-NC-SA 4.0. Each volume-N.nii is read straight from the zip, checked to share the
label's exact grid (shape + affine), and written as compressed .nii.gz (no 30 GB unpacked copy).

Anatomy check, as for MSD: segment centroid relative to liver centre, patient RAS coordinates
(mm: +x = patient RIGHT, +y = ANTERIOR, +z = SUPERIOR), averaged over cases.
QC image: qc/lits_couinaud_overlay.png (patient left on image LEFT).

usage: python scripts/lits_couinaud_to_nnunet.py downloads/lits downloads/couinaud/zhang_couinaud/Datasets/LiTS/label
"""
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from multiprocessing import Pool

import nibabel as nib
import numpy as np

NAMES = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']
OUT = os.path.join(os.environ['nnUNet_raw'], 'Dataset505_LiTS_Couinaud')


def index_zips(zdir):
    vols = {}
    for zp in sorted(os.listdir(zdir)):
        if zp.endswith('.zip'):
            for f in zipfile.ZipFile(os.path.join(zdir, zp)).namelist():
                m = re.search(r'volume-(\d+)\.nii$', f)
                if m:
                    vols[int(m.group(1))] = (os.path.join(zdir, zp), f)
    return vols


def one(args):
    k, zp, member, lab_dir = args
    cid = f'LiTS_{k:03d}'
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR', '/tmp'))
    try:
        p = zipfile.ZipFile(zp).extract(member, tmp)
        a = nib.load(p)
        L = nib.load(f'{lab_dir}/LiTS-{k}.nii.gz')
        if a.shape != L.shape or not np.allclose(a.affine, L.affine, atol=1e-3):
            return cid, None, f'grid mismatch {a.shape} vs {L.shape}'
        img = np.asarray(a.dataobj)
        if np.issubdtype(img.dtype, np.floating) and np.allclose(img[::8, ::8, ::4], np.round(img[::8, ::8, ::4])):
            img = img.astype(np.int16)                    # HU stored as float -> int16 (smaller, lossless)
        nib.save(nib.Nifti1Image(img, a.affine), f'{OUT}/imagesTr/{cid}_0000.nii.gz')
        lab = np.asarray(L.dataobj).astype(np.uint8)
        nib.save(nib.Nifti1Image(lab, L.affine), f'{OUT}/labelsTr/{cid}.nii.gz')

        C = nib.as_closest_canonical(nib.Nifti1Image(lab, L.affine))
        A, labc = C.affine, np.asarray(C.dataobj)
        to_mm = lambda v: v @ A[:3, :3].T + A[:3, 3]
        idx = np.argwhere(labc > 0)
        centre = to_mm(idx.mean(0))
        rel = {}
        for s in range(1, 9):
            pk = np.argwhere(labc == s)
            if len(pk):
                rel[s] = to_mm(pk.mean(0)) - centre
        ml = len(idx) * abs(np.linalg.det(A[:3, :3])) / 1000
        return cid, (rel, ml, a.header.get_zooms()[:3]), ''
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    zdir, lab_dir = sys.argv[1:3]
    os.makedirs(OUT + '/imagesTr', exist_ok=True)
    os.makedirs(OUT + '/labelsTr', exist_ok=True)
    os.makedirs('qc', exist_ok=True)
    vols = index_zips(zdir)
    assert sorted(vols) == list(range(131)), f'expected volumes 0-130, found {len(vols)}'
    with Pool(4) as pool:
        res = pool.map(one, [(k, *vols[k], lab_dir) for k in range(131)])

    bad = [(c, msg) for c, r, msg in res if r is None]
    ok = [(c, r) for c, r, _ in res if r is not None]
    with open(f'{OUT}/dataset.json', 'w') as f:
        json.dump({'channel_names': {'0': 'CT'},
                   'labels': {'background': 0, **{f'segment_{n}': k for k, n in enumerate(NAMES, 1)}},
                   'numTraining': len(ok), 'file_ending': '.nii.gz',
                   'description': 'LiTS training CT (CC BY-NC-SA 4.0) with Couinaud labels from Zhang et al. (MIT)'},
                  f, indent=2)
    print(f'{len(ok)} cases -> {OUT} | failed: {len(bad)} {bad[:5]}')
    ml = [r[1] for _, r in ok]
    zs = np.array([r[2] for _, r in ok])
    print(f'labelled liver volume: median {np.median(ml):.0f} mL (range {min(ml):.0f}-{max(ml):.0f})')
    print(f'slice spacing: median {np.median(zs[:, 2]):.2f} mm (range {zs[:, 2].min():.2f}-{zs[:, 2].max():.2f}); '
          f'in-plane median {np.median(zs[:, 0]):.2f} mm')
    print('\nsegment centroid relative to liver centre, mean over cases (mm; +x RIGHT, +y ANTERIOR, +z SUPERIOR)')
    print(f'{"label":>5} {"seg":>5} {"x (R+)":>8} {"y (A+)":>8} {"z (S+)":>8} {"cases missing":>14}')
    for s in range(1, 9):
        v = [r[0][s] for _, r in ok if s in r[0]]
        if not v:
            print(f'{s:>5} {NAMES[s - 1]:>5} {"absent in all cases":>26} {len(ok):>14}')
            continue
        m = np.mean(v, 0)
        print(f'{s:>5} {NAMES[s - 1]:>5} {m[0]:8.0f} {m[1]:8.0f} {m[2]:8.0f} {len(ok) - len(v):>14}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 5, figsize=(16, 7))
    for a in ax.ravel():
        a.axis('off')
    for a, (cid, _) in zip(ax.ravel(), ok[::13][:10]):
        im = np.asarray(nib.as_closest_canonical(nib.load(f'{OUT}/imagesTr/{cid}_0000.nii.gz')).dataobj)
        lb = np.asarray(nib.as_closest_canonical(nib.load(f'{OUT}/labelsTr/{cid}.nii.gz')).dataobj)
        z = int(np.argmax([len(np.unique(lb[:, :, k])) for k in range(lb.shape[2])]))
        a.imshow(np.rot90(np.clip(im[:, :, z], -100, 250)), cmap='gray')
        a.imshow(np.rot90(np.ma.masked_equal(lb[:, :, z], 0)), cmap='tab10', vmin=0.5, vmax=10.5, alpha=0.45)
        a.set_title(f'{cid}  segs {sorted(int(v) for v in np.unique(lb[:, :, z]) if v)}', fontsize=8)
    fig.suptitle('LiTS Couinaud labels (patient left on image LEFT). tab10 colours: '
                 '1 blue, 2 orange, 3 green, 4 red, 5 purple, 6 brown, 7 pink, 8 grey')
    fig.tight_layout()
    fig.savefig('qc/lits_couinaud_overlay.png', dpi=100)
    print('\nQC image: qc/lits_couinaud_overlay.png')


if __name__ == '__main__':
    main()

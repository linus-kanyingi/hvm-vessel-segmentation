"""MSD Task08 CT + Tian et al. Couinaud labels  ->  nnU-Net Dataset504_MSD_Couinaud (193 cases).

Labels: 0 background, 1-8 = Couinaud segments I-VIII (as delivered by Tian et al., MIT licence).
Images are copied from MSD imagesTr / imagesTs (the labels already share their exact grid; checked).

Anatomy check (the main QC): for every case, each segment's centroid is expressed relative to the
liver centroid in patient RAS coordinates (mm: +x = patient RIGHT, +y = ANTERIOR, +z = SUPERIOR) and
averaged over cases. Couinaud anatomy predicts:
  I   caudate      : near midline, posterior
  II  left lateral : far left, superior         III left lateral : far left, inferior
  IV  left medial  : slightly left, anterior
  V   right ant.   : right, anterior, inferior   VI  right post. : right, posterior, inferior
  VII right post.  : right, posterior, superior VIII right ant. : right, anterior, superior
Also writes qc/msd_couinaud_overlay.png (coloured segments on CT, 10 cases).

usage: python scripts/msd_couinaud_to_nnunet.py downloads/Task08_HepaticVessel downloads/couinaud/couinaud_annotation
"""
import json
import os
import shutil
import sys

import nibabel as nib
import numpy as np

NAMES = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII']


def main():
    msd, lab_dir = sys.argv[1:3]
    out = os.path.join(os.environ['nnUNet_raw'], 'Dataset504_MSD_Couinaud')
    os.makedirs(out + '/imagesTr', exist_ok=True)
    os.makedirs(out + '/labelsTr', exist_ok=True)
    os.makedirs('qc', exist_ok=True)
    cases = sorted(f for f in os.listdir(lab_dir) if f.endswith('.nii.gz'))

    rel = {k: [] for k in range(1, 9)}
    missing = {k: 0 for k in range(1, 9)}
    vox_ml = []
    qc = []
    for i, c in enumerate(cases):
        cid = c[:-7]
        img = next(f'{msd}/{s}/{c}' for s in ('imagesTr', 'imagesTs') if os.path.exists(f'{msd}/{s}/{c}'))
        shutil.copyfile(img, f'{out}/imagesTr/{cid}_0000.nii.gz')
        L = nib.load(f'{lab_dir}/{c}')
        lab = np.asarray(L.dataobj).astype(np.uint8)
        nib.save(nib.Nifti1Image(lab, L.affine, L.header), f'{out}/labelsTr/{c}')   # uint8, same grid

        A = nib.as_closest_canonical(L).affine          # orientation-independent RAS positions
        labc = np.asarray(nib.as_closest_canonical(L).dataobj).astype(np.uint8)
        idx = np.argwhere(labc > 0)
        to_mm = lambda v: v @ A[:3, :3].T + A[:3, 3]
        liver_c = to_mm(idx.mean(0))
        vox = abs(np.linalg.det(A[:3, :3])) / 1000
        vox_ml.append(len(idx) * vox)
        for k in range(1, 9):
            pk = np.argwhere(labc == k)
            if len(pk) == 0:
                missing[k] += 1
                continue
            rel[k].append(to_mm(pk.mean(0)) - liver_c)
        if i % 19 == 0 and len(qc) < 10:
            qc.append((cid, img, f'{lab_dir}/{c}'))

    with open(f'{out}/dataset.json', 'w') as f:
        json.dump({'channel_names': {'0': 'CT'},
                   'labels': {'background': 0, **{f'segment_{n}': k for k, n in enumerate(NAMES, 1)}},
                   'numTraining': len(cases), 'file_ending': '.nii.gz',
                   'description': 'MSD Task08 CT with Couinaud labels from Tian et al. (MLMI 2019, MIT licence)'},
                  f, indent=2)

    print(f'{len(cases)} cases -> {out}')
    print(f'labelled liver volume: median {np.median(vox_ml):.0f} mL (range {min(vox_ml):.0f}-{max(vox_ml):.0f})')
    print('\nsegment centroid relative to liver centre, mean over cases (mm; +x RIGHT, +y ANTERIOR, +z SUPERIOR)')
    print(f'{"label":>5} {"seg":>5} {"x (R+)":>8} {"y (A+)":>8} {"z (S+)":>8} {"cases missing":>14}')
    for k in range(1, 9):
        if not rel[k]:
            print(f'{k:>5} {NAMES[k - 1]:>5} {"absent in all cases":>26} {missing[k]:>14}')
            continue
        m = np.mean(rel[k], 0)
        print(f'{k:>5} {NAMES[k - 1]:>5} {m[0]:8.0f} {m[1]:8.0f} {m[2]:8.0f} {missing[k]:>14}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 5, figsize=(16, 7))
    for a in ax.ravel():
        a.axis('off')
    for a, (cid, img, lab) in zip(ax.ravel(), qc):
        im = np.asarray(nib.as_closest_canonical(nib.load(img)).dataobj)
        lb = np.asarray(nib.as_closest_canonical(nib.load(lab)).dataobj)
        z = int(np.argmax([len(np.unique(lb[:, :, k])) for k in range(lb.shape[2])]))  # slice with most segments
        a.imshow(np.rot90(np.clip(im[:, :, z], -100, 250)), cmap='gray')
        a.imshow(np.rot90(np.ma.masked_equal(lb[:, :, z], 0)), cmap='tab10', vmin=0.5, vmax=10.5, alpha=0.45)
        a.set_title(f'{cid}  segs {sorted(int(v) for v in np.unique(lb[:, :, z]) if v)}', fontsize=8)
    fig.suptitle('MSD Couinaud labels (patient left on image LEFT). tab10 colours: '
                 '1 blue, 2 orange, 3 green, 4 red, 5 purple, 6 brown, 7 pink, 8 grey')
    fig.tight_layout()
    fig.savefig('qc/msd_couinaud_overlay.png', dpi=100)
    print('\nQC image: qc/msd_couinaud_overlay.png')


if __name__ == '__main__':
    main()

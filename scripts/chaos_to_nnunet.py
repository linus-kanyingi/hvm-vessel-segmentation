"""Convert the CHAOS MR training set (DICOM + PNG labels) into two nnU-Net datasets (liver only).

  Dataset502_CHAOS_T1 : 2 channels  _0000 = T1 in-phase, _0001 = T1 out-phase (same T1-DUAL scan)
  Dataset503_CHAOS_T2 : 1 channel   _0000 = T2-SPIR
  label: 0 background, 1 liver   (CHAOS grey value 63; we accept 55-70 as in the challenge docs)

How the geometry is kept right:
  * SimpleITK/GDCM reads each DICOM series and sorts slices by their real position (not file name),
    and stores origin, spacing and direction in the NIfTI header.
  * each label PNG has the same base name as its DICOM slice, so labels are stacked in exactly the
    order SimpleITK used for the image, then given the image's geometry.
  * out-phase is checked to sit on the same grid as in-phase (same scan, interleaved slices).

usage: python scripts/chaos_to_nnunet.py downloads/chaos/CHAOS_Train_Sets.zip
       (writes into $nnUNet_raw, extracts MR files to downloads/chaos/MR, QC images to qc/)
"""
import json
import os
import sys
import zipfile

import numpy as np
import SimpleITK as sitk
from PIL import Image

LIVER = (55, 70)
KNOWN = {0, 63, 126, 189, 252}


def extract_mr(zip_path, dest):
    if os.path.isdir(dest):
        return
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist() if n.startswith('Train_Sets/MR/')]
        z.extractall(os.path.dirname(dest) + '/_tmp', members)
    os.rename(os.path.dirname(dest) + '/_tmp/Train_Sets/MR', dest)


def read_series(folder):
    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(folder)
    assert len(ids) == 1, f'{folder}: expected 1 DICOM series, found {len(ids)}'
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(folder, ids[0])   # sorted by slice position
    r = sitk.ImageSeriesReader()
    r.SetFileNames(files)
    return r.Execute(), files


def read_labels(files, ground, ref):
    """Stack the PNG matching each DICOM file, in the same order; return liver mask with ref geometry."""
    sl, odd = [], set()
    for f in files:
        png = os.path.join(ground, os.path.basename(f)[:-4] + '.png')
        assert os.path.exists(png), f'no label for {f}'
        a = np.array(Image.open(png))
        if a.ndim == 3:
            a = a[..., 0]
        odd |= set(np.unique(a).tolist()) - KNOWN
        sl.append(a)
    lab = np.stack(sl)
    assert lab.shape == sitk.GetArrayFromImage(ref).shape, (lab.shape, ref.GetSize())
    liver = ((lab >= LIVER[0]) & (lab <= LIVER[1])).astype(np.uint8)
    out = sitk.GetImageFromArray(liver)
    out.CopyInformation(ref)
    return out, odd


def same_grid(a, b, tol=0.1):
    return (a.GetSize() == b.GetSize()
            and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol)
            and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-3)
            and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-3))


def write_json(folder, channels, n):
    with open(os.path.join(folder, 'dataset.json'), 'w') as f:
        json.dump({'channel_names': channels, 'labels': {'background': 0, 'liver': 1},
                   'numTraining': n, 'file_ending': '.nii.gz',
                   'description': 'CHAOS MR (ISBI 2019) training set, liver only'}, f, indent=2)


def qc_montage(items, path, title):
    """items: list of (case, image, mask). Slice with most liver, contour overlay, one tile per case."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cols = 5
    rows = int(np.ceil(len(items) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for a in ax.ravel():
        a.axis('off')
    for a, (case, img, msk) in zip(ax.ravel(), items):
        im, m = sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(msk)
        k = int(m.sum((1, 2)).argmax())
        a.imshow(im[k], cmap='gray', vmin=np.percentile(im[k], 1), vmax=np.percentile(im[k], 99))
        a.contour(m[k], levels=[0.5], colors='r', linewidths=0.8)
        a.set_title(f'{case}  z={k}', fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    zip_path = sys.argv[1]
    raw = os.environ['nnUNet_raw']
    mr = os.path.join(os.path.dirname(zip_path), 'MR')
    extract_mr(zip_path, mr)
    d1 = os.path.join(raw, 'Dataset502_CHAOS_T1')
    d2 = os.path.join(raw, 'Dataset503_CHAOS_T2')
    for d in (d1, d2):
        os.makedirs(d + '/imagesTr', exist_ok=True)
        os.makedirs(d + '/labelsTr', exist_ok=True)
    os.makedirs('qc', exist_ok=True)

    qc1, qc2 = [], []
    pats = sorted(os.listdir(mr), key=int)
    print(f'{"case":10} {"seq":3} {"size (x,y,z)":>16} {"spacing mm":>20} {"liver mL":>9}  notes')
    for p in pats:
        case = f'CHAOS_{int(p):03d}'
        base = os.path.join(mr, p)

        # ---- T1 DUAL: in-phase defines the grid and the labels; out-phase must match it
        t1in, files = read_series(f'{base}/T1DUAL/DICOM_anon/InPhase')
        t1out, _ = read_series(f'{base}/T1DUAL/DICOM_anon/OutPhase')
        note = ''
        if not same_grid(t1in, t1out):
            note = 'out-phase resampled onto in-phase grid'
            t1out = sitk.Resample(t1out, t1in, sitk.Transform(), sitk.sitkLinear, 0.0, t1out.GetPixelID())
        else:
            t1out.CopyInformation(t1in)
        lab1, odd1 = read_labels(files, f'{base}/T1DUAL/Ground', t1in)
        if odd1:
            note += f' unexpected grey values {sorted(odd1)}'
        sitk.WriteImage(t1in, f'{d1}/imagesTr/{case}_0000.nii.gz')
        sitk.WriteImage(t1out, f'{d1}/imagesTr/{case}_0001.nii.gz')
        sitk.WriteImage(lab1, f'{d1}/labelsTr/{case}.nii.gz')
        ml = sitk.GetArrayFromImage(lab1).sum() * np.prod(t1in.GetSpacing()) / 1000
        print(f'{case:10} {"T1":3} {str(t1in.GetSize()):>16} {str(tuple(round(s, 2) for s in t1in.GetSpacing())):>20} {ml:9.0f}  {note}')
        qc1.append((case, t1in, lab1))

        # ---- T2 SPIR
        t2, files = read_series(f'{base}/T2SPIR/DICOM_anon')
        lab2, odd2 = read_labels(files, f'{base}/T2SPIR/Ground', t2)
        sitk.WriteImage(t2, f'{d2}/imagesTr/{case}_0000.nii.gz')
        sitk.WriteImage(lab2, f'{d2}/labelsTr/{case}.nii.gz')
        ml = sitk.GetArrayFromImage(lab2).sum() * np.prod(t2.GetSpacing()) / 1000
        note = f'unexpected grey values {sorted(odd2)}' if odd2 else ''
        print(f'{case:10} {"T2":3} {str(t2.GetSize()):>16} {str(tuple(round(s, 2) for s in t2.GetSpacing())):>20} {ml:9.0f}  {note}')
        qc2.append((case, t2, lab2))

    write_json(d1, {'0': 'T1_inphase', '1': 'T1_outphase'}, len(pats))
    write_json(d2, {'0': 'T2_SPIR'}, len(pats))
    qc_montage(qc1, 'qc/chaos_T1_overlay.png', 'CHAOS T1 in-phase + liver label')
    qc_montage(qc2, 'qc/chaos_T2_overlay.png', 'CHAOS T2-SPIR + liver label')
    print(f'\n{len(pats)} patients -> {d1}, {d2}\nQC images: qc/chaos_T1_overlay.png, qc/chaos_T2_overlay.png')


if __name__ == '__main__':
    main()

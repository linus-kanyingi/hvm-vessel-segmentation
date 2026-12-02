"""Step 2 (compute node): check each IRCAD case and convert the LIRCAD labels
to our convention. LIRCAD: 1 = portal, 2 = hepatic. Ours: 1 = hepatic, 2 = portal."""
import os, numpy as np, nibabel as nib
OUT = os.path.expanduser("~/projects/Liver_segmentation/test_ircad")
os.makedirs(f"{OUT}/labelsTs", exist_ok=True)

for k in range(1, 21):
    new = f"IRCAD_{k:02d}"
    img = nib.load(f"{OUT}/imagesTs/{new}_0000.nii.gz")
    lab = nib.load(f"{OUT}/labels_lircad_original/{new}.nii.gz")
    I = np.asanyarray(img.dataobj)
    L = np.asanyarray(lab.dataobj).astype(np.uint8)

    # checks: same voxel grid? CT in Hounsfield units? which label values?
    same_grid = img.shape == lab.shape and np.allclose(img.affine, lab.affine, atol=1e-3)
    vals = {int(v): int(n) for v, n in zip(*np.unique(L, return_counts=True))}

    # swap 1 <-> 2 and save on the scan's grid
    swapped = L.copy(); swapped[L == 1] = 2; swapped[L == 2] = 1
    nib.save(nib.Nifti1Image(swapped, img.affine), f"{OUT}/labelsTs/{new}.nii.gz")

    sp = tuple(round(float(s), 2) for s in img.header.get_zooms()[:3])
    print(f"{new} shape {img.shape} spacing {sp} | same grid: {same_grid}"
          f" | CT {I.min():.0f}..{I.max():.0f} | LIRCAD label counts {vals}")
print("done:", len(os.listdir(f"{OUT}/labelsTs")), "converted labels")

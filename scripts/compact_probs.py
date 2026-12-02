"""Compact nnU-Net validation probability maps: keep hepatic + portal only, crop to the
vessel region, store as uint8 NIfTI (scale 1/255 -> readers see 0-1) in patient coordinates."""
import os, sys, glob, pickle, numpy as np, nibabel as nib
from concurrent.futures import ProcessPoolExecutor

RES = os.path.expanduser("~/projects/Liver_segmentation/nnUNet_results/Dataset501_HVM/"
                         "nnUNetTrainer_save10__nnUNetPlans__3d_fullres")
OUT = os.path.expanduser("~/projects/Liver_segmentation/probs_compact")

def work(npz):
    cid = os.path.basename(npz)[:-4]
    if all(os.path.exists(f"{OUT}/{cid}_{n}.nii.gz") for n in ("hepatic", "portal")):
        return f"{cid} already done"
    p = np.load(npz)["probabilities"]                                    # (class, z, y, x)
    A = pickle.load(open(npz[:-4] + ".pkl", "rb"))["nibabel_stuff"]["original_affine"]
    nz = np.argwhere((p[1] > 0.01) | (p[2] > 0.01))
    lo = np.maximum(nz.min(0) - 3, 0)
    hi = np.minimum(nz.max(0) + 4, p.shape[1:])
    shift = np.eye(4); shift[:3, 3] = lo[::-1]                           # crop offset in (i, j, k)
    for c, n in [(1, "hepatic"), (2, "portal")]:
        q = p[c, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        u8 = np.round(q * 255).astype(np.uint8).transpose(2, 1, 0)       # (z,y,x) -> NIfTI (i,j,k)
        img = nib.Nifti1Image(u8, A @ shift)
        img.header.set_slope_inter(1 / 255, 0)
        nib.save(img, f"{OUT}/{cid}_{n}.nii.gz")
        back = np.asanyarray(nib.load(f"{OUT}/{cid}_{n}.nii.gz").dataobj).transpose(2, 1, 0)
        assert np.abs(back - q).max() <= 0.5 / 255 + 1e-6, f"{cid} {n}: values differ"
        rest = p[c].copy(); rest[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 0
        assert rest.max() <= 0.01 + 1e-6, f"{cid} {n}: vessel probability outside crop"
    return f"{cid} ok, crop {tuple(int(v) for v in hi - lo)} of {p.shape[1:]}"

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(f"{RES}/fold_*/validation/*.npz"))
    print(len(files), "probability maps", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for msg in ex.map(work, files):
            print(msg, flush=True)
    print("compact files:", len(glob.glob(f"{OUT}/*.nii.gz")), "(expect", 2 * len(files), ")")

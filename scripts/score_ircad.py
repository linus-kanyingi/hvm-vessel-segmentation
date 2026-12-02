"""Dice on 3D-IRCADb-01: raw (full LIRCAD labels) and intrahepatic
(prediction and reference both restricted to the IRCAD liver mask)."""
import sys, numpy as np, SimpleITK as sitk
T, P = "test_ircad", sys.argv[1]
arr = lambda p: sitk.GetArrayFromImage(sitk.ReadImage(p))
def dice(a, b):
    s = a.sum() + b.sum()
    return 2 * (a & b).sum() / s if s else float("nan")

rows = []
print(f"scoring {P}")
for k in range(1, 21):
    new = f"IRCAD_{k:02d}"
    G, R = arr(f"{T}/labelsTs/{new}.nii.gz"), arr(f"{P}/{new}.nii.gz")
    M = arr(f"{T}/liver/{new}.nii.gz") > 0
    r = [dice(R == c, G == c) for c in (1, 2)] + [dice((R == c) & M, (G == c) & M) for c in (1, 2)]
    rows.append(r)
    print(f"  {new}  raw: hepatic {r[0]:.3f} portal {r[1]:.3f} | intrahepatic: hepatic {r[2]:.3f} portal {r[3]:.3f}")
m = np.nanmean(np.array(rows), axis=0)
print(f"MEAN raw: hepatic {m[0]:.3f} portal {m[1]:.3f} | intrahepatic: hepatic {m[2]:.3f} portal {m[3]:.3f}")

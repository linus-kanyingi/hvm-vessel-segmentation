"""Resample the 3D-IRCADb-01 liver masks (DICOM) onto the LIRCAD scan grid,
so hepatic-vein scoring can be restricted to the liver (excluding the IVC)."""
import zipfile, io, os, tempfile, numpy as np, SimpleITK as sitk
PROJ = os.path.expanduser("~/projects/Liver_segmentation")
Z = zipfile.ZipFile(f"{PROJ}/test_ircad/3Dircadb1.zip")
os.makedirs(f"{PROJ}/test_ircad/liver", exist_ok=True)

for p in range(1, 21):
    new = f"IRCAD_{p:02d}"
    masks = zipfile.ZipFile(io.BytesIO(Z.read(f"3Dircadb1/3Dircadb1.{p}/MASKS_DICOM.zip")))
    with tempfile.TemporaryDirectory(dir=f"{PROJ}/test_ircad") as tmp:
        for n in masks.namelist():
            if n.startswith("MASKS_DICOM/liver/") and not n.endswith("/"):
                masks.extract(n, tmp)
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(os.path.join(tmp, "MASKS_DICOM", "liver")))
        liver = sitk.Cast(reader.Execute() > 0, sitk.sitkUInt8)

    ref = sitk.ReadImage(f"{PROJ}/test_ircad/imagesTs/{new}_0000.nii.gz")
    liver_on_ref = sitk.Resample(liver, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    sitk.WriteImage(liver_on_ref, f"{PROJ}/test_ircad/liver/{new}.nii.gz")

    L = sitk.GetArrayFromImage(liver_on_ref) > 0
    G = sitk.GetArrayFromImage(sitk.ReadImage(f"{PROJ}/test_ircad/labelsTs/{new}.nii.gz"))
    vol = L.sum() * np.prod(ref.GetSpacing()) / 1000
    print(f"{new}: liver {vol:.0f} cm3 | portal label inside liver {np.mean(L[G==2]):.0%}"
          f" | hepatic label inside liver {np.mean(L[G==1]):.0%}")

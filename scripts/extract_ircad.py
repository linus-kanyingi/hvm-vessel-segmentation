"""Step 1 (login node, file copying only): take the 20 IRCAD scans and their
LIRCAD labels out of the zip, unchanged. image054 = IRCAD patient 1, ..."""
import zipfile, os, shutil
ZIP = "/tmp/lircad_t3h9/LIRCAD_SIMBIOTX.zip"
OUT = os.path.expanduser("~/projects/Liver_segmentation/test_ircad")
os.makedirs(f"{OUT}/imagesTs", exist_ok=True)
os.makedirs(f"{OUT}/labels_lircad_original", exist_ok=True)

z = zipfile.ZipFile(ZIP)
names = z.namelist()
for k, i in enumerate(range(54, 74), start=1):
    cid, new = f"image{i:03d}", f"IRCAD_{k:02d}"
    lab = [n for n in names if n.startswith("Labels/") and cid in n and n.endswith(".nii.gz")]
    assert len(lab) == 1, (cid, lab)
    for member, target in [(f"CT/{cid}_0000.nii.gz", f"{OUT}/imagesTs/{new}_0000.nii.gz"),
                           (lab[0], f"{OUT}/labels_lircad_original/{new}.nii.gz")]:
        with z.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(new, "<-", cid, "|", lab[0])

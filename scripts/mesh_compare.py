"""Meshes from the compact probability maps, comparing smoothing options.
Usage: python mesh_compare.py <case_id>"""
import sys, os, numpy as np, nibabel as nib, trimesh
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter

cid = sys.argv[1]
SRC = os.path.expanduser("~/projects/Liver_segmentation/probs_compact")
OUT = os.path.expanduser(f"~/projects/Liver_segmentation/meshes/{cid}")
os.makedirs(OUT, exist_ok=True)

def mesh_from(q, A, level=0.5):
    q = np.pad(q, 1)                                   # zero border closes surfaces at the scan edge
    v, f, _, _ = marching_cubes(q, level=level)
    m = trimesh.Trimesh(trimesh.transform_points(v - 1, A), f, process=True)
    if m.volume < 0:
        m.invert()                                     # normals point outwards
    return m

def describe(m):
    ang = np.degrees(m.face_adjacency_angles)
    return f"volume {m.volume/1000:6.2f} cm3 | roughness {ang.mean():4.1f} deg | watertight {m.is_watertight}"

for name in ["hepatic", "portal"]:
    img = nib.load(f"{SRC}/{cid}_{name}.nii.gz")
    q = np.asanyarray(img.dataobj).astype(np.float32)  # probabilities 0-1, NIfTI (i, j, k) order
    raw = mesh_from(q, img.affine)
    base = raw.volume
    print(f"\n{cid} {name}")
    print(f"  raw              {describe(raw)}")
    raw.export(f"{OUT}/{cid}_{name}_raw.stl")
    for it in (5, 10, 20):
        m = raw.copy()
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=it)
        print(f"  taubin {it:2d}        {describe(m)} | change {100*(m.volume/base-1):+5.1f}%")
        m.export(f"{OUT}/{cid}_{name}_taubin{it}.stl")
    for s in (0.5, 1.0):
        m = mesh_from(gaussian_filter(q, s), img.affine)
        print(f"  gauss sigma {s}   {describe(m)} | change {100*(m.volume/base-1):+5.1f}%")
        m.export(f"{OUT}/{cid}_{name}_gauss{s}.stl")

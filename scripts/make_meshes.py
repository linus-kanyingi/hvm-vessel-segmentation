"""Probability map -> marching cubes (level 0.5) -> Taubin smoothing -> STL,
in patient coordinates (RAS, mm). Usage: python make_meshes.py <case.npz> <out_dir> [level]"""
import sys, os, pickle, numpy as np, trimesh
from skimage.measure import marching_cubes

npz, out = sys.argv[1], sys.argv[2]
level = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
os.makedirs(out, exist_ok=True)
cid = os.path.basename(npz)[:-4]
p = np.load(npz)["probabilities"]                              # (class, z, y, x)
props = pickle.load(open(npz[:-4] + ".pkl", "rb"))
A = props["nibabel_stuff"]["original_affine"]                 # voxel (i, j, k) -> RAS mm
vox_mm3 = float(np.prod(props["spacing"]))

for c, name in [(1, "hepatic"), (2, "portal")]:
    q = p[c]
    nz = np.argwhere(q > 0.05)                                 # crop around the vessels
    lo, hi = np.maximum(nz.min(0) - 2, 0), nz.max(0) + 3
    crop = q[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    verts, faces, _, _ = marching_cubes(crop, level=level)     # vertices in (z, y, x) voxel units
    ijk = (verts + lo)[:, ::-1]                                # -> (i, j, k), the NIfTI voxel order
    raw = trimesh.Trimesh(trimesh.transform_points(ijk, A), faces, process=True)
    if raw.volume < 0:
        raw.invert()                                           # make the normals point outwards
    smooth = raw.copy()
    trimesh.smoothing.filter_taubin(smooth, lamb=0.5, nu=-0.53, iterations=20)
    raw.export(f"{out}/{cid}_{name}_raw.stl")
    smooth.export(f"{out}/{cid}_{name}_taubin20.stl")

    parts = sorted((len(x.faces) for x in raw.split(only_watertight=False)), reverse=True)
    nvox = int((q > level).sum())
    print(f"{cid} {name}: voxels>{level} {nvox} = {nvox*vox_mm3/1000:.1f} cm3 | mesh volume raw "
          f"{raw.volume/1000:.1f} cm3, smoothed {smooth.volume/1000:.1f} cm3 | {len(raw.vertices)} vertices |"
          f" {len(parts)} pieces (largest, in faces: {parts[:4]}) | watertight {raw.is_watertight}")

"""Vessel surface meshes for every case, from the compact probability maps:
marching cubes at p = 0.5 -> Taubin smoothing (5 iterations, lambda 0.5, mu -0.53) -> volume
correction (outward offset along normals = lost volume / area). Patient coordinates (RAS, mm).
Writes meshes/<case>/<case>_{hepatic,portal}.stl and meshes/mesh_summary.csv"""
import os, sys, glob, csv, numpy as np, nibabel as nib, trimesh
from skimage.measure import marching_cubes
from concurrent.futures import ProcessPoolExecutor

P = os.path.expanduser("~/projects/Liver_segmentation")
SRC, OUT = f"{P}/probs_compact", f"{P}/meshes"

def make(q, A):
    v, f, _, _ = marching_cubes(np.pad(q, 1), level=0.5)
    raw = trimesh.Trimesh(trimesh.transform_points(v - 1, A), f, process=True)
    if raw.volume < 0:
        raw.invert()
    m = raw.copy()
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=5)
    d = (raw.volume - m.volume) / m.area
    m.vertices = m.vertices + m.vertex_normals * d
    return raw, m, d

def work(cid):
    rows = []
    os.makedirs(f"{OUT}/{cid}", exist_ok=True)
    for name in ("hepatic", "portal"):
        img = nib.load(f"{SRC}/{cid}_{name}.nii.gz")
        q = np.asanyarray(img.dataobj).astype(np.float32)
        nvox = int((q > 0.5).sum())
        if nvox == 0:                                   # nothing predicted for this vessel
            rows.append([cid, name, 0] + [""] * 7)
            continue
        raw, m, d = make(q, img.affine)
        m.export(f"{OUT}/{cid}/{cid}_{name}.stl")
        rows.append([cid, name,
                     round(nvox * float(np.prod(img.header.get_zooms()[:3])) / 1000, 3),
                     round(raw.volume / 1000, 3), round(m.volume / 1000, 3), round(m.area / 100, 2),
                     round(d, 3), len(m.split(only_watertight=False)), m.is_watertight,
                     round(float(np.degrees(m.face_adjacency_angles).mean()), 2)])
    return rows

if __name__ == "__main__":
    cases = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in glob.glob(f"{SRC}/*_hepatic.nii.gz")})
    print(len(cases), "cases", flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as ex, \
         open(f"{OUT}/mesh_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "vessel", "voxel_volume_cm3", "raw_mesh_volume_cm3", "final_mesh_volume_cm3",
                    "surface_area_cm2", "volume_correction_mm", "pieces", "watertight", "roughness_deg"])
        for i, rows in enumerate(ex.map(work, cases), 1):
            w.writerows(rows)
            fh.flush()
            print(f"[{i}/{len(cases)}] {rows[0][0]}", flush=True)
    print("done", flush=True)

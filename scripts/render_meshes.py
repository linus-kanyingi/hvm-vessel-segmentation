"""Render hepatic (blue) and portal (green) vessel meshes in three views (anterior, superior,
right lateral) with matplotlib. Usage: python render_meshes.py [case ...]
Without cases: best, median and worst case per centre by cross-validation Dice."""
import sys, os, json, numpy as np, trimesh, matplotlib
matplotlib.use("Agg")                                   # draw to files, no screen needed
import matplotlib.pyplot as plt

P = os.path.expanduser("~/projects/Liver_segmentation")
CV = (f"{P}/nnUNet_results/Dataset501_HVM/nnUNetTrainer_save10__nnUNetPlans__3d_fullres/"
      "crossval_results_folds_0_1_2_3_4/summary.json")
OUT = f"{P}/renders"
os.makedirs(OUT, exist_ok=True)
COL = {"hepatic": "#2b6cb0", "portal": "#2f855a"}
VIEWS = [("anterior", 0, 90), ("superior", 90, 90), ("right lateral", 0, 0)]   # (title, elev, azim)
MIN_PIECE_MM3 = 20                                      # hide tiny fragments in the pictures only

dice = {}
for c in json.load(open(CV))["metric_per_case"]:
    cid = os.path.basename(c["reference_file"]).replace(".nii.gz", "")
    dice[cid] = (c["metrics"]["1"]["Dice"], c["metrics"]["2"]["Dice"])

cases = sys.argv[1:]
if not cases:
    for centre in ("C1", "C2"):
        r = sorted((k for k in dice if f"_{centre}_" in k), key=lambda k: sum(dice[k]))
        cases += [r[-1], r[len(r) // 2], r[0]]          # best, median, worst

for cid in cases:
    meshes = {}
    for n in ("hepatic", "portal"):
        m = trimesh.load(f"{P}/meshes/{cid}/{cid}_{n}.stl")
        keep = [p for p in m.split(only_watertight=False) if abs(p.volume) >= MIN_PIECE_MM3]
        meshes[n] = trimesh.util.concatenate(keep) if keep else m
    allv = np.vstack([m.vertices for m in meshes.values()])
    centre_pt, half = (allv.min(0) + allv.max(0)) / 2, (allv.max(0) - allv.min(0)).max() / 2

    fig = plt.figure(figsize=(15, 5.5))
    for i, (title, elev, azim) in enumerate(VIEWS):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        for n, m in meshes.items():
            v = m.vertices
            ax.plot_trisurf(v[:, 0], v[:, 1], v[:, 2], triangles=m.faces, color=COL[n],
                            shade=True, linewidth=0, antialiased=False)
        for setlim, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            setlim(centre_pt[k] - half, centre_pt[k] + half)
        ax.set_box_aspect((1, 1, 1))                    # equal scale in all directions
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(title)
    h, p = dice.get(cid, (float("nan"), float("nan")))
    fig.suptitle(f"{cid}  |  hepatic (blue) Dice {h:.2f}  |  portal (green) Dice {p:.2f}"
                 f"  |  fragments < {MIN_PIECE_MM3} mm³ hidden")
    fig.savefig(f"{OUT}/{cid}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("saved", f"{OUT}/{cid}.png", flush=True)

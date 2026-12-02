"""Dice, clDice and skeleton recall per vessel class.
Usage: python eval_cldice.py <pred_dir> <gt_dir> <liver_dir or -> <out.csv>
skeleton recall = share of the label's centreline covered by the prediction (missed branches lower it)."""
import sys, os, glob, csv, numpy as np, nibabel as nib
from skimage.morphology import skeletonize
from concurrent.futures import ProcessPoolExecutor

PRED, GT, LIVER, OUT = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
LIVER = None if LIVER == "-" else LIVER

def crop(p, g):                                    # work only around the vessels (much faster)
    m = p | g
    if not m.any():
        return p, g
    nz = np.argwhere(m); lo = np.maximum(nz.min(0) - 2, 0); hi = nz.max(0) + 3
    s = tuple(slice(a, b) for a, b in zip(lo, hi))
    return p[s], g[s]

def scores(p, g):
    p, g = crop(p, g)
    sp, sg = skeletonize(p) > 0, skeletonize(g) > 0
    dice = 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)
    tprec = (sp & g).sum() / max(sp.sum(), 1)      # predicted centreline inside the label
    tsens = (sg & p).sum() / max(sg.sum(), 1)      # label centreline found = skeleton recall
    cl = 2 * tprec * tsens / max(tprec + tsens, 1e-8)
    return dice, cl, tsens

def work(f):
    cid = os.path.basename(f)[:-7]
    P = np.asanyarray(nib.load(f).dataobj)
    G = np.asanyarray(nib.load(f"{GT}/{cid}.nii.gz").dataobj)
    if LIVER:                                      # intrahepatic scoring (IRCAD)
        L = np.asanyarray(nib.load(f"{LIVER}/{cid}.nii.gz").dataobj) > 0
        P, G = P * L, G * L
    row = [cid]
    for c in (1, 2):
        row += [round(float(x), 4) for x in scores(P == c, G == c)]
    return row

if __name__ == "__main__":
    files = sorted(f for f in glob.glob(f"{PRED}/*.nii.gz"))
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(work, files))
    head = ["case", "hep_dice", "hep_cldice", "hep_skel_recall", "por_dice", "por_cldice", "por_skel_recall"]
    with open(OUT, "w", newline="") as fh:
        csv.writer(fh).writerows([head] + rows)
    m = np.array([r[1:] for r in rows]).mean(0)
    print(f"{PRED}: {len(rows)} cases")
    print(f"  hepatic: Dice {m[0]:.3f}  clDice {m[1]:.3f}  skeleton recall {m[2]:.3f}")
    print(f"  portal : Dice {m[3]:.3f}  clDice {m[4]:.3f}  skeleton recall {m[5]:.3f}")

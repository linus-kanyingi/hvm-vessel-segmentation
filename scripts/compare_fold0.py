"""Paired, case-by-case comparison of two fold-0 models on the same 56 HVM validation cases.
Usage: python compare_fold0.py <base_validation_dir> <new_validation_dir> <base_cldice.csv> <new_cldice.csv>"""
import sys, os, json, csv, numpy as np
from scipy.stats import wilcoxon
bv, nv, bc, nc = sys.argv[1:5]

def dice(d):
    out = {}
    for c in json.load(open(f"{d}/summary.json"))["metric_per_case"]:
        cid = os.path.basename(c["reference_file"]).replace(".nii.gz", "")
        out[cid] = {"hep_dice": c["metrics"]["1"]["Dice"], "por_dice": c["metrics"]["2"]["Dice"]}
    return out

def merge(d, f):
    for r in csv.DictReader(open(f)):
        d[r["case"]].update({k: float(v) for k, v in r.items() if k not in ("case", "hep_dice", "por_dice")})
    return d

B, N = merge(dice(bv), bc), merge(dice(nv), nc)
cases = sorted(set(B) & set(N))
rng = np.random.default_rng(0)
print(f"{len(cases)} paired cases | difference = new - baseline")
for m in ["hep_dice", "hep_cldice", "hep_skel_recall", "por_dice", "por_cldice", "por_skel_recall"]:
    d = np.array([N[c][m] - B[c][m] for c in cases])
    boot = rng.choice(d, (10000, len(d))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    by = "  ".join(f"{cen}: {np.mean([N[c][m] - B[c][m] for c in cases if f'_{cen}_' in c]):+.3f}" for cen in ("C1", "C2"))
    print(f"{m:16s} base {np.mean([B[c][m] for c in cases]):.3f} -> new {np.mean([N[c][m] for c in cases]):.3f} | "
          f"diff {d.mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f}) | improved {int((d > 0).sum())}/{len(d)} | p={p:.3f} | {by}")

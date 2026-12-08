"""One table for all models: Dice, clDice, skeleton recall, recall by vessel radius, and paired statistics
against a baseline. Same code for everyone (Linus and Vanessa), so all models are scored identically.

Per case and per vessel class (1 = hepatic, 2 = portal):
  dice            2|P∩G| / (|P|+|G|)
  cldice          2·Tprec·Tsens / (Tprec+Tsens), Tprec = |skel(P)∩G|/|skel(P)|, Tsens = |skel(G)∩P|/|skel(G)|
  skel_recall     Tsens  (share of the true centreline the model finds)
Radius table: true centreline split by local vessel radius (distance transform, mm), recall per bin, pooled.
Paired comparison vs baseline on the cases both models have: mean difference, bootstrap 95% CI (10,000, seed 0),
cases improved, Wilcoxon signed-rank p, and the difference per centre (C1 / C2 from the case name).

Scores are cached per model in results/cache/<set>__<model>.csv, so re-running only scores new models.

usage:
  python scripts/collect_results.py --set hvm   --models_file models_hvm.txt   --baseline "nnU-Net"
  python scripts/collect_results.py --set ircad --models_file models_ircad.txt --baseline "nnU-Net"
models file: one "Name = prediction_folder" per line (# comments allowed). Missing or empty folders are skipped,
so you can list models that are still training.
Sets: hvm   -> GT nnUNet_preprocessed/Dataset501_HVM/gt_segmentations, no mask
      extra7 -> GT hvm_extra7/labelsTs (7 recovered HVM Centre 2 cases, never used in training), no mask
      ircad -> GT test_ircad/labelsTs, scored inside the liver (test_ircad/liver)
"""
import argparse
import os
import re
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import wilcoxon
from skimage.morphology import skeletonize

SETS = {'hvm': ('nnUNet_preprocessed/Dataset501_HVM/gt_segmentations', None),
        'ircad': ('test_ircad/labelsTs', 'test_ircad/liver'),
        'extra7': ('hvm_extra7/labelsTs', None)}   # 7 recovered Centre 2 cases, held out from all training
CLS = {1: 'hep', 2: 'por'}
RBINS = [0.5, 1.0, 1.5, 2.0, 2.5, np.inf]
RLAB = ['0.5-1', '1-1.5', '1.5-2', '2-2.5', '>=2.5']
METRICS = ['dice', 'cldice', 'skel_recall']


def load(p):
    img = nib.load(p)
    return np.asarray(img.dataobj).astype(np.uint8), img.header.get_zooms()[:3]


def score_case(args):
    case, pred_dir, gt_dir, mask_dir = args
    g, sp = load(f'{gt_dir}/{case}')
    p, _ = load(f'{pred_dir}/{case}')
    if mask_dir:
        m = load(f'{mask_dir}/{case}')[0] > 0
        g, p = g * m, p * m
    nz = np.argwhere((g > 0) | (p > 0))
    row = {'case': case[:-7]}
    if len(nz):
        lo, hi = np.maximum(nz.min(0) - 3, 0), nz.max(0) + 4
        sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        g, p = g[sl], p[sl]
    for c, n in CLS.items():
        G, P = g == c, p == c
        s = G.sum() + P.sum()
        row[f'{n}_dice'] = 2 * (G & P).sum() / s if s else np.nan
        sg = skeletonize(G) > 0 if G.any() else np.zeros_like(G)
        spd = skeletonize(P) > 0 if P.any() else np.zeros_like(P)
        tsens = (sg & P).sum() / sg.sum() if sg.any() else np.nan
        tprec = (spd & G).sum() / spd.sum() if spd.any() else np.nan
        row[f'{n}_skel_recall'] = tsens
        row[f'{n}_cldice'] = 2 * tprec * tsens / (tprec + tsens) if (tprec + tsens) > 0 else 0.0
        if sg.any():                                         # centreline recall by radius
            r = ndi.distance_transform_edt(G, sampling=sp)[sg]
            hit = P[sg]
            b = np.digitize(r, RBINS) - 1
            for i, lab in enumerate(RLAB):
                k = b == i
                row[f'{n}_r{lab}_n'] = int(k.sum())
                row[f'{n}_r{lab}_hit'] = int(hit[k].sum())
    return row


def model_scores(name, pred_dir, gt_dir, mask_dir, set_name, pool):
    cache = f'results/cache/{set_name}__{re.sub(r"[^A-Za-z0-9_.-]", "_", name)}.csv'
    cases = sorted(f for f in os.listdir(pred_dir) if f.endswith('.nii.gz'))
    if os.path.exists(cache):
        df = pd.read_csv(cache)
        if len(df) == len(cases) and os.path.getmtime(cache) > max(os.path.getmtime(f'{pred_dir}/{c}') for c in cases):
            return df
    df = pd.DataFrame(pool.map(score_case, [(c, pred_dir, gt_dir, mask_dir) for c in cases]))
    os.makedirs('results/cache', exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def paired(base, new, col, rng):
    m = base[['case', col]].merge(new[['case', col]], on='case', suffixes=('_b', '_n')).dropna()
    d = (m[f'{col}_n'] - m[f'{col}_b']).to_numpy()
    if len(d) < 3:
        return None
    boot = rng.choice(d, (10000, len(d))).mean(1)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    cen = {k: (d[sel].mean() if (sel := m.case.str.contains(k).to_numpy()).any() else np.nan) for k in ('_C1_', '_C2_')}
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), (d > 0).sum(), len(d), p, cen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', choices=SETS, required=True)
    ap.add_argument('--models_file', required=True)
    ap.add_argument('--baseline', default=None)
    ap.add_argument('--tag', default='', help='suffix for output CSVs, e.g. _softens (keeps the main tables)')
    a = ap.parse_args()
    tag = a.tag
    gt_dir, mask_dir = SETS[a.set]
    models = []
    for line in open(a.models_file):
        line = line.split('#')[0].strip()
        if '=' in line:
            n, d = [x.strip() for x in line.split('=', 1)]
            if os.path.isdir(d) and any(f.endswith('.nii.gz') for f in os.listdir(d)):
                models.append((n, d))
            else:
                print(f'skip {n}: no predictions yet in {d}')
    scores = {}
    with Pool(8) as pool:
        for n, d in models:
            scores[n] = model_scores(n, d, gt_dir, mask_dir, a.set, pool)
            print(f'scored {n}: {len(scores[n])} cases')

    # ---- summary table (mean ± sd)
    rows = []
    for n, df in scores.items():
        r = {'model': n, 'cases': len(df)}
        for c in CLS.values():
            for m in METRICS:
                v = df[f'{c}_{m}']
                r[f'{c}_{m}'] = f'{v.mean():.3f} ± {v.std():.3f}'
        r['mean_dice'] = f'{((df.hep_dice + df.por_dice) / 2).mean():.3f}'
        rows.append(r)
    summ = pd.DataFrame(rows)
    os.makedirs('results', exist_ok=True)
    summ.to_csv(f'results/summary_{a.set}{tag}.csv', index=False)
    pd.set_option('display.width', 250)
    print(f'\n=== {a.set.upper()}: mean ± sd per model ===')
    print(summ.to_string(index=False))

    # ---- radius table
    print(f'\n=== {a.set.upper()}: centreline recall by vessel radius (mm), pooled ===')
    rr = []
    for n, df in scores.items():
        r = {'model': n}
        for c in CLS.values():
            for lab in RLAB:
                nn_, hh = df.get(f'{c}_r{lab}_n'), df.get(f'{c}_r{lab}_hit')
                r[f'{c} {lab}'] = f'{hh.sum() / nn_.sum():.2f}' if nn_ is not None and nn_.sum() else '-'
        rr.append(r)
    rad = pd.DataFrame(rr)
    rad.to_csv(f'results/radius_{a.set}{tag}.csv', index=False)
    print(rad.to_string(index=False))

    # ---- paired comparison vs baseline
    if a.baseline and a.baseline in scores:
        rng = np.random.default_rng(0)
        out = []
        print(f'\n=== {a.set.upper()}: paired difference vs {a.baseline} (new - baseline) ===')
        for n, df in scores.items():
            if n == a.baseline:
                continue
            for c in CLS.values():
                for m in METRICS:
                    res = paired(scores[a.baseline], df, f'{c}_{m}', np.random.default_rng(0))
                    if res is None:
                        continue
                    mean, lo, hi, up, k, p, cen = res
                    out.append({'model': n, 'metric': f'{c}_{m}', 'diff': round(mean, 4), 'ci_low': round(lo, 4),
                                'ci_high': round(hi, 4), 'improved': f'{up}/{k}', 'p_wilcoxon': round(p, 4),
                                'C1': round(cen['_C1_'], 4) if not np.isnan(cen['_C1_']) else None,
                                'C2': round(cen['_C2_'], 4) if not np.isnan(cen['_C2_']) else None})
        pt = pd.DataFrame(out)
        pt.to_csv(f'results/paired_{a.set}{tag}.csv', index=False)
        if len(pt):
            print(pt.to_string(index=False))
    print(f'\nwrote results/summary_{a.set}{tag}.csv, results/radius_{a.set}{tag}.csv'
          + (f', results/paired_{a.set}{tag}.csv' if a.baseline else ''))


if __name__ == '__main__':
    main()

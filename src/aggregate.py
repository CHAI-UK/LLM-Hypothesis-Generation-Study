"""Summarise the per-paper scores into one table per experiment.

For every (topic, cell, run, metric), the generated papers' values are set
against the topic's held-out real papers:

    ratio  = median(generated) / median(held-out)
    z      = (median(generated) - mean(held-out)) / std(held-out)
    cles   = P(generated > held-out) + 0.5 P(equal), over all pairs
             (0.5 = indistinguishable from real papers)

Raw values are not comparable across topics (each topic has its own spread),
so the figures use cles and ratio. Each row also carries the topic's draw
flags (holdout_short, holdout_dup_of_pca, ...).

Writes, next to the ONS outputs (<data_root>/<experiment>/ons/pca<N>/):
    aggregate.csv   one row per topic x cell x run x metric
    per_paper.csv   one row per generated paper
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .ons import NS, ONS, SC

METRICS = [(ONS, 'ONS (untruncated PCA)'),
           (SC, 'Distance to seed centroid'),
           (NS, 'Distance to nearest seed')]
FLAGS = ('n_papers', 'n_excluded', 'pca_size', 'pca_n_components',
         'pca_n_components_max', 'holdout_size', 'holdout_short',
         'holdout_dup_of_pca', 'holdout_scored')


def cles(a, b):
    """P(X > Y) + 0.5 P(X == Y) for X ~ a, Y ~ b. Rank-based, O(n log n)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return np.nan
    joint = rankdata(np.concatenate([a, b]))
    r_a = joint[:a.size].sum()
    u = r_a - a.size * (a.size + 1) / 2.0
    return u / (a.size * b.size)


def summarise(generated, heldout):
    g = np.asarray(generated, dtype=float)
    out = {
        'n_generated': int(g.size),
        'generated_median': float(np.median(g)) if g.size else np.nan,
        'generated_mean': float(np.mean(g)) if g.size else np.nan,
        'generated_std': float(np.std(g, ddof=1)) if g.size > 1 else np.nan,
        'generated_q25': float(np.percentile(g, 25)) if g.size else np.nan,
        'generated_q75': float(np.percentile(g, 75)) if g.size else np.nan,
    }
    if heldout is None or len(heldout) == 0:
        out.update({'n_heldout': 0, 'heldout_median': np.nan, 'heldout_mean': np.nan,
                    'heldout_std': np.nan, 'ratio': np.nan, 'z': np.nan, 'cles': np.nan})
        return out
    h = np.asarray(heldout, dtype=float)
    h_med, h_mean, h_std = np.median(h), np.mean(h), np.std(h, ddof=1)
    out.update({
        'n_heldout': int(h.size),
        'heldout_median': float(h_med),
        'heldout_mean': float(h_mean),
        'heldout_std': float(h_std),
        'ratio': float(out['generated_median'] / h_med) if h_med else np.nan,
        'z': float((out['generated_median'] - h_mean) / h_std) if h_std else np.nan,
        'cles': float(cles(g, h)),
    })
    return out


def _load(p):
    with open(p) as f:
        return json.load(f)


def aggregate(exp, pca_n=None, out_dir=None):
    """-> (aggregate DataFrame, per-paper DataFrame), also written as CSVs."""
    pca_n = pca_n or exp.ons['pca_n']
    ons_dir = exp.ons_dir(pca_n)
    axis = exp.axis_columns()
    cells, runs = exp.cells(), list(exp.runs)
    rows, per = [], []
    bases = sorted(glob.glob(os.path.join(ons_dir, '*', '*', '*', 'baselines.json')))
    for bpath in bases:
        tdir = os.path.dirname(bpath)
        field, subfield, topic = os.path.relpath(tdir, ons_dir).split(os.sep)
        b = _load(bpath)
        for cell in cells:
            for run in runs:
                p = os.path.join(tdir, cell.name, f'{run}.json')
                if not os.path.exists(p):
                    continue
                g = _load(p)
                key = {'field': field, 'subfield': subfield, 'topic': topic,
                       'cell': cell.name, **{c: cell.axis.get(c) for c in axis},
                       'run': run, 'model': g['model']}
                for pp in g['per_paper']:
                    per.append({**key, 'sample_idx': pp['sample_idx'],
                                **{m: pp[m] for m, _ in METRICS}})
                for m, label in METRICS:
                    rec = {**key, 'metric': m, 'metric_label': label,
                           **{f: b[f] for f in FLAGS}}
                    rec.update(summarise([pp[m] for pp in g['per_paper']], b[m]))
                    rows.append(rec)
    agg, pp = pd.DataFrame(rows), pd.DataFrame(per)
    out_dir = out_dir or ons_dir
    os.makedirs(out_dir, exist_ok=True)
    agg.to_csv(os.path.join(out_dir, 'aggregate.csv'), index=False)
    pp.to_csv(os.path.join(out_dir, 'per_paper.csv'), index=False)
    print(f'{exp.name} pca{pca_n}: {len(bases)} topics, {len(agg)} rows -> '
          f'{os.path.join(out_dir, "aggregate.csv")}')
    _report(agg, axis)
    return agg, pp


def _report(agg, axis):
    if agg.empty:
        return
    topics = agg.drop_duplicates(['field', 'subfield', 'topic'])
    short = topics[topics.holdout_short.astype(bool)]
    if len(short):
        print(f'[flag] held-out set below the configured size in {len(short)} '
              f'topic(s): ' + ', '.join(f'{r.subfield}/{r.topic} ({r.holdout_scored})'
                                         for r in short.itertuples()))
    rank = topics[topics.pca_n_components < topics.pca_n_components_max]
    if len(rank):
        print(f'[flag] duplicate papers in the PCA set of {len(rank)} topic(s) '
              f'(min {int(rank.pca_n_components.min())} directions)')
    dup = topics[topics.holdout_dup_of_pca > 0]
    if len(dup):
        print(f'[flag] {int(dup.holdout_dup_of_pca.sum())} held-out paper(s) '
              f'identical to a PCA paper dropped, in {len(dup)} topic(s)')
    by = ['run', 'metric'] + (axis or ['field'])
    print('\nmedian CLES over topics:')
    print(agg.groupby(by).cles.median().unstack(by[-1]).round(3).to_string())

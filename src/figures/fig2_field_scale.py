"""Figure 2 -- eight generators across six fields (field_scale).

  * a 3 x 2 grid of the six domains (`--ncol 3`: a 2 x 3 grid);
  * three metric sub-rows per panel;
  * the eight generators as marker shapes;
  * P(pseudo > comparator) on one x-axis shared by all panels;
  * a marker filled where its 95% CI clears 0.5 (`--no-sig-fill`: all solid);
  * cells balanced across each domain's subfields.

    orange  distance to the seed centroid   how far out the hypothesis sits
    yellow  distance to the nearest seed    how far from the closest real work
    blue    ONS, untruncated PCA            how much of that leaves the span of
                                            200 (or --pca-n) random real papers
                                            of the topic

All three rows compare the generated papers with ONE human set per topic: the
held-out papers (1000 drawn from the topic minus its 20 focal papers, minus
any paper identical to one of the PCA papers). The distances are measured to
the centroid of the whole topic and to the nearest paper of the whole topic.

    python run.py figures fig2                     # the figure (PCA 200)
    python run.py figures fig2 --pca-n 100         # 100 PCA papers
    python run.py figures fig2 --pool unweighted   # per-topic twin
"""
import argparse
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402

from .. import config                                             # noqa: E402
from .common import MODELS                                        # noqa: E402

N_TOPICS, N_GENERATED = 1325, 50

# --- metrics ------------------------------------------------------------------
SC = 'distance_to_seed_centroid'
NS = 'distance_to_nearest_seed'
ONS = 'ons'

# --- style ----------------------------------------------------------------------
SC_COLOR, NS_COLOR, ONS_COLOR = '#66c2a5', '#fc8d62', '#8da0cb'
METRIC_COLOR = {SC: SC_COLOR, NS: NS_COLOR, ONS: ONS_COLOR}
METRIC_LABEL = {SC: 'Distance to seed centroid',
                NS: 'Distance to nearest seed',
                ONS: 'ONS'}
INK, INK_2, INK_MUTED = '#1a1a1a', '#4d4d4d', '#808080'
GRID, AXIS = '#e2e2e2', '#c8c8c8'
SURFACE = '#ffffff'
FIG_W = 6.75
DOMAIN_LABEL = {
    'Biochemistry_Genetics_and_Molecular_Biology':
        'Biochemistry, Genetics and Molecular Biology',
    'Chemistry': 'Chemistry',
    'Earth_and_Planetary_Sciences': 'Earth and Planetary Sciences',
    'Materials_Science': 'Materials Science',
    'Medicine': 'Medicine',
    'Physics_and_Astronomy': 'Physics and Astronomy',
}
# Family order, smaller model first.
MODEL_ORDER = ['gemini-3.1-flash-lite', 'gemini-3.8-flash', 'gpt-5.4-nano', 'gpt-5.4',
               'qwen3.5-9b', 'qwen3.5-35b-a3b', 'deepseek-v4-flash', 'deepseek-v4-pro']

REF = 0.5
# A minimum span; `_fit_axis` widens it at the same step if a CI runs out.
XLIM, XTICKS = (0.15, 0.85), [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
NCOL = 2             # set from --ncol; the rows follow from the domain count
WSPACE = 0.07        # between panels, as a fraction of a panel's width
YSTEP = 1.0          # between metric sub-rows (data units)
MODEL_SPAN = 0.64    # the generators' spread inside one sub-row (data units)
YPAD = 0.30          # above the top sub-row and below the bottom one
UNIT_IN = 0.72       # inches per data unit
HEAD_IN = 0.30       # domain header above each panel, for a one-line name
HEAD_LINE_IN = 0.14  # each further line of a wrapped domain name
HEAD_FS, TOPIC_FS = 8.2, 6.6
HEAD_GAP_IN = 0.12   # between a header's last line and its topic count
TOP_IN, BOT_IN = 0.10, 1.50
XLAB_IN = 1.20       # top of the axis name, from the bottom edge
LEG_IN = {'metric': 0.95, 'model': 0.69, 'sig': 0.30}

SIG_FILL = True      # set from --sig-fill / --no-sig-fill
N_BOOT, SEED, ALPHA = 2000, 0, 0.05


# --- style ----------------------------------------------------------------------
def set_style(sig_fill=True):
    global SIG_FILL
    SIG_FILL = bool(sig_fill)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'xtick.color': AXIS, 'xtick.labelcolor': INK_2,
        'xtick.major.size': 3, 'xtick.major.width': 0.6,
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE,
        'savefig.facecolor': SURFACE, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })


def tidy(ax):
    """Light vertical grid under the data, no y grid."""
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.grid(axis='y', visible=False)


def filled(lo, hi, ref):
    return (not SIG_FILL) or (lo > ref) or (hi < ref)


def dot(ax, at, p, lo, hi, color, model, ref=1.0, zorder=4):
    """Horizontal whisker + marker, filled iff the CI clears ref."""
    st = MODELS[model]
    if not np.isfinite(p):
        return
    ax.plot([lo, hi], [at, at], color=color, linewidth=1.1, alpha=0.75,
            zorder=zorder, solid_capstyle='round')
    ax.plot([p], [at], marker=st['marker'], markersize=st['ms'], color=color,
            markerfacecolor=color if filled(lo, hi, ref) else SURFACE,
            markeredgecolor=color, markeredgewidth=1.2, linestyle='none',
            zorder=zorder + 1)


def metric_handles(metrics):
    return [Line2D([], [], color=METRIC_COLOR[m], linewidth=2.4,
                   solid_capstyle='round', label=METRIC_LABEL[m])
            for m in metrics]


def model_handles(models):
    return [Line2D([], [], color=INK_2, marker=MODELS[m]['marker'],
                   linestyle='none', markersize=MODELS[m]['ms'],
                   markerfacecolor=INK_2, label=MODELS[m]['label'])
            for m in models]


def sig_handles():
    return [Line2D([], [], marker='o', linestyle='none', markersize=4.4,
                   color=INK_2, markerfacecolor=INK_2,
                   label='95% CI significant'),
            Line2D([], [], marker='o', linestyle='none', markersize=4.4,
                   color=INK_2, markerfacecolor=SURFACE, markeredgewidth=1.2,
                   label='95% CI not significant')]


# --- pooling --------------------------------------------------------------------
def boot_ci(v):
    """Median of the topics, with a percentile bootstrap 95% CI."""
    v = np.asarray(v, dtype=float)
    if not v.size:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(SEED)
    b = np.median(rng.choice(v, size=(N_BOOT, v.size), replace=True), axis=1)
    return (float(np.median(v)), float(np.percentile(b, 100 * ALPHA / 2)),
            float(np.percentile(b, 100 * (1 - ALPHA / 2))))


def balanced_ci(groups):
    """Median of the per-group medians. Topics are resampled WITHIN each group
    and the groups are never resampled."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    if not groups:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(SEED)
    point = [np.median(g) for g in groups]
    boots = [np.median(rng.choice(g, size=(N_BOOT, g.size), replace=True), axis=1)
             for g in groups]
    b = np.median(np.stack(boots), axis=0)
    return (float(np.median(point)), float(np.percentile(b, 100 * ALPHA / 2)),
            float(np.percentile(b, 100 * (1 - ALPHA / 2))))


def domain_cell(df, metric, domain, col='cles', balanced=True):
    """One (domain, metric) cell: subfield-balanced across that domain."""
    d = df[(df.metric == metric) & (df.field == domain)]
    v = d[col].dropna()
    if v.empty:
        return np.nan, np.nan, np.nan
    if not balanced:
        return boot_ci(v.values)
    return balanced_ci([g[col].dropna().values for _, g in d.groupby('subfield')])


def two_level_ci(df, col='ratio', outer='field', inner='subfield',
                 n_boot=2000, alpha=0.05, seed=0):
    """Median of the per-domain medians, each domain's median balanced across
    its subfields."""
    rng = np.random.default_rng(seed)
    dom_point, dom_boots = [], []
    for _, dg in df.groupby(outer):
        sub_point, sub_boots = [], []
        for _, sg in dg.groupby(inner):
            v = sg[col].dropna().values.astype(float)
            if not v.size:
                continue
            sub_point.append(np.median(v))
            sub_boots.append(np.median(rng.choice(v, size=(n_boot, v.size),
                                                  replace=True), axis=1))
        if not sub_point:
            continue
        dom_point.append(np.median(sub_point))
        dom_boots.append(np.median(np.stack(sub_boots), axis=0))
    if not dom_point:
        return np.nan, np.nan, np.nan
    boots = np.median(np.stack(dom_boots), axis=0)
    return (float(np.median(dom_point)),
            float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))))


def _fit_axis(lo_hi, ticks, values, pad_frac=0.12):
    """Widen a declared axis until it holds every CI whole, keeping the
    declared tick step."""
    step = ticks[1] - ticks[0]
    lo, hi = lo_hi
    vals = [v for v in values if np.isfinite(v)]
    if vals:
        pad = pad_frac * step
        while min(vals) - pad < lo:
            lo -= step
        while max(vals) + pad > hi:
            hi += step
    out = list(ticks)
    while out[0] - step >= lo:
        out.insert(0, out[0] - step)
    while out[-1] + step <= hi:
        out.append(out[-1] + step)
    return (lo, hi), out


# --- data -----------------------------------------------------------------------
def load(models, pca_n=200, root=None):
    """-> ({model: one table of the three metrics' rows}, [problems])."""
    q = os.path.join(root or config.paths()['results'], 'field_scale', f'pca{pca_n}',
                     'aggregate.csv')
    if not os.path.exists(q):
        sys.exit(f'{q} missing -- run: python run.py aggregate field_scale '
                 f'--pca-n {pca_n} --to-results')
    allrows = pd.read_csv(q)
    data, problems = {}, []
    for m in models:
        t = allrows[(allrows.run == m) & allrows.metric.isin([SC, NS, ONS])]
        for met in [SC, NS, ONS]:
            r = t[t.metric == met]
            n = r.topic.nunique()
            short = int((r.n_generated < N_GENERATED).sum())
            if n < N_TOPICS:
                problems.append(f'{m}: {met} covers {n} of {N_TOPICS} topics')
            if short:
                problems.append(f'{m}: {met} has {short} topic(s) with fewer than '
                                f'{N_GENERATED} generated papers')
        data[m] = t
    return data, problems


def domain_order(df):
    present = set(df.field.unique())
    return [d for d in DOMAIN_LABEL if d in present]


# --- figure ---------------------------------------------------------------------
_MEASURE = None


def text_w_in(s, fontsize, weight='normal'):
    """Rendered width of one line of text, in inches."""
    global _MEASURE
    if _MEASURE is None:
        f = plt.figure()
        _MEASURE = (f, f.canvas.get_renderer())
    f, r = _MEASURE
    t = f.text(0, 0, s, fontsize=fontsize, fontweight=weight)
    w = t.get_window_extent(r).width / f.dpi
    t.remove()
    return w


def wrap_header(label, full_in, last_in):
    """Break a domain name into lines that fit the panel width, the last one
    also leaving room for the topic count beside it."""
    fits = lambda s, w: text_w_in(s, HEAD_FS, 'bold') <= w      # noqa: E731
    lines = []
    for word in label.split():
        if lines and fits(f'{lines[-1]} {word}', full_in):
            lines[-1] += f' {word}'
        else:
            lines.append(word)
    while not fits(lines[-1], last_in) and ' ' in lines[-1]:
        head, word = lines[-1].rsplit(' ', 1)
        lines[-1:] = [head, word]
    return '\n'.join(lines)


def estimates(data, models, doms, metrics, balanced):
    return {(dom, met, mo): domain_cell(data[mo], met, dom, 'cles', balanced)
            for dom in doms for met in metrics for mo in models}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pca-n', type=int, default=200,
                    help='untruncated PCA size: reads results/field_scale/pca<N>/')
    ap.add_argument('--pool', choices=['balanced', 'unweighted'],
                    default='balanced',
                    help='within a domain, balance across subfields (default) '
                         'or pool its topics unweighted')
    ap.add_argument('--sig-fill', action=argparse.BooleanOptionalAction,
                    default=True,
                    help='fill a marker iff its 95%% CI is significant (default). '
                         '--no-sig-fill draws every marker solid, drops the '
                         'significance legend row and adds "_solid" to the name')
    ap.add_argument('--ncol', type=int, choices=[2, 3], default=2,
                    help='panel columns: 2 (default) gives a 3 x 2 grid, 3 a '
                         '2 x 3 grid and adds "_3col" to the name')
    ap.add_argument('--results', default=None,
                    help='results root (default: results in configs/paths.yaml)')
    ap.add_argument('--allow-stale', action='store_true',
                    help='draw even if an input fails its checks; adds "_draft" '
                         'to the output name')
    ap.add_argument('--out-dir', default=None,
                    help='default: figures in configs/paths.yaml')
    ap.add_argument('--name', default=None)
    args = ap.parse_args(argv)
    balanced = args.pool == 'balanced'
    metrics = [SC, NS, ONS]
    global NCOL
    NCOL = args.ncol

    set_style(sig_fill=args.sig_fill)
    models = MODEL_ORDER
    data, problems = load(models, args.pca_n, args.results)
    if problems:
        print('\nINPUT CHECKS FAILED:' if not args.allow_stale else
              '\nINPUT CHECKS FAILED (--allow-stale: drawing a DRAFT anyway):')
        for p in problems:
            print('  ' + p)
        if not args.allow_stale:
            sys.exit('\nFix the inputs above, or pass --allow-stale for a draft.')
    doms = domain_order(data[models[0]])
    nrow = -(-len(doms) // NCOL)
    est = estimates(data, models, doms, metrics, balanced)
    lim, ticks = _fit_axis(XLIM, XTICKS, [b for v in est.values() for b in v[1:]])

    ypos = [YSTEP * (len(metrics) - 1) / 2 - YSTEP * i for i in range(len(metrics))]
    offs = np.linspace(-MODEL_SPAN / 2, MODEL_SPAN / 2, len(models))
    ylim = (min(ypos) - MODEL_SPAN / 2 - YPAD, max(ypos) + MODEL_SPAN / 2 + YPAD)
    panel_in = (ylim[1] - ylim[0]) * UNIT_IN
    # Without the significance row everything under the grid moves down by one
    # legend row and the page loses that much height.
    gap = 0.0 if SIG_FILL else LEG_IN['metric'] - LEG_IN['model']
    bot_in, xlab_in = BOT_IN - gap, XLAB_IN - gap
    leg_in = {k: v - gap for k, v in LEG_IN.items() if SIG_FILL or k != 'sig'}
    L, R = 0.03, 0.985
    # Full domain names wrap to the panel width; every header gets the height
    # of the longest.
    ax_in = (R - L) * FIG_W / (NCOL + (NCOL - 1) * WSPACE)
    topics = {dom: _topics(data, models, dom, metrics) for dom in doms}
    heads = {dom: wrap_header(DOMAIN_LABEL[dom], ax_in,
                              ax_in - text_w_in(topics[dom], TOPIC_FS)
                              - HEAD_GAP_IN)
             for dom in doms}
    head_in = HEAD_IN + HEAD_LINE_IN * max(h.count('\n') for h in heads.values())
    H = TOP_IN + nrow * (head_in + panel_in) + bot_in
    fig, axes = plt.subplots(nrow, NCOL, figsize=(FIG_W, H), sharex=True,
                             squeeze=False,
                             gridspec_kw={'hspace': head_in / panel_in,
                                          'wspace': WSPACE, 'left': L, 'right': R,
                                          'top': 1 - (TOP_IN + head_in) / H,
                                          'bottom': bot_in / H})

    for k, dom in enumerate(doms):
        ax = axes.flat[k]
        ax.axvline(REF, color=INK_MUTED, linewidth=0.9,
                   linestyle=(0, (3, 2.5)), zorder=2)
        for i, met in enumerate(metrics):
            for mo, off in zip(models, offs):
                dot(ax, ypos[i] - off, *est[(dom, met, mo)],
                    METRIC_COLOR[met], mo, ref=REF)
        ax.set_xlim(*lim)
        ax.set_ylim(*ylim)
        ax.set_yticks([])
        ax.set_xticks(ticks)
        tidy(ax)
        for side in ('left', 'right', 'top'):
            ax.spines[side].set_visible(False)
        if k < len(doms) - NCOL:
            ax.tick_params(axis='x', length=0)
        ax.text(0.0, 1.03, heads[dom], transform=ax.transAxes,
                ha='left', va='bottom', fontsize=HEAD_FS, color=INK,
                fontweight='bold')
        ax.text(1.0, 1.03, topics[dom],
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=TOPIC_FS, color=INK_MUTED)
    for ax in axes.flat[len(doms):]:
        ax.set_visible(False)

    xmid = (L + R) / 2
    fig.text(xmid, xlab_in / H, 'P(pseudo > comparator)', ha='center', va='top',
             fontsize=8, color=INK_2)
    keys = (('metric', metric_handles(metrics), len(metrics)),
            ('model', model_handles(models), (len(models) + 1) // 2),
            ('sig', sig_handles(), 2))
    for key, handles, ncol in keys:
        if key not in leg_in:
            continue
        leg = fig.legend(handles=handles, loc='upper center',
                         bbox_to_anchor=(xmid, leg_in[key] / H), ncol=ncol,
                         frameon=False, handletextpad=0.5, columnspacing=2.0,
                         fontsize=7)
        if key == 'metric':
            for txt, met in zip(leg.get_texts(), metrics):
                txt.set_color(METRIC_COLOR[met])
        fig.add_artist(leg)

    figure_note(_note(est, data, models, doms, metrics, balanced, args.pca_n))
    name = args.name or (
        'fig2_field_scale' + ('' if args.pca_n == 200 else f'_pca{args.pca_n}')
        + ('' if balanced else '_unweighted')
        + ('' if SIG_FILL else '_solid')
        + ('' if NCOL == 2 else f'_{NCOL}col')
        + ('_draft' if problems else ''))
    out_dir = args.out_dir or config.paths()['figures']
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'{name}.{ext}')
        fig.savefig(p, dpi=300, facecolor=SURFACE)
        print('  wrote ' + p)
    summary(est, data, models, doms, metrics, balanced)


def _topics(data, models, dom, metrics):
    """'101 topics', or '68-101 topics' where some input is short of some."""
    n = [data[mo][(data[mo].metric == met) & (data[mo].field == dom)]
         .topic.nunique() for mo in models for met in metrics]
    lo, hi = min(n), max(n)
    return f'{hi} topics' if lo == hi else f'{lo}–{hi} topics'


def _side(v):
    """+1 / -1 where the CI clears 0.5 above / below, 0 where it covers it."""
    _, lo, hi = v
    return 1 if lo > REF else (-1 if hi < REF else 0)


def _tally(est, met, doms, models, below):
    v = [est[(d, met, mo)] for d in doms for mo in models]
    hit = sum((p < REF) if below else (p > REF) for p, _, _ in v)
    sig = sum((hi < REF) if below else (lo > REF) for _, lo, hi in v)
    return len(v), hit, sig


def _note(est, data, models, doms, metrics, balanced, pca_n):
    sc, ns, ons = metrics
    n, ns_hi, ns_sig = _tally(est, ns, doms, models, below=False)
    _, on_lo, on_sig = _tally(est, ons, doms, models, below=True)
    scv = [est[(d, sc, mo)] for d in doms for mo in models]
    sc_lo = sum(hi < REF for _, lo, hi in scv)
    sc_hi = sum(lo > REF for _, lo, hi in scv)
    clash = sum(_side(est[(d, met, a)]) * _side(est[(d, met, b)]) < 0
                for d in doms for met in metrics
                for a, b in combinations(models, 2))
    onsv = [est[(d, ons, mo)][0] for d in doms for mo in models]
    n_top = sorted({min(data[mo][data[mo].metric == met].topic.nunique()
                        for met in metrics) for mo in models})
    n_top = (f'{n_top[0]}' if n_top[0] == n_top[-1]
             else f'{n_top[0]}–{n_top[-1]}')
    pool = 'balanced across subfields' if balanced else 'unweighted over topics'
    return (f'Over {n} domain × generator cells: nearest seed above 0.5 in '
            f'{ns_hi} ({ns_sig} significant);\nONS below it in {on_lo} '
            f'({on_sig} significant), CLES {min(onsv):.2f}–{max(onsv):.2f}; '
            f'seed centroid significantly below in {sc_lo}, above in {sc_hi}.\n'
            f'Generator pairs with opposite significant signs in one cell: '
            f'{clash}.\n'
            f'{len(models)} generators, 6 domains, {n_top} '
            f'topics per generator; 20 focal papers in, 50 hypotheses out, '
            f'scored against the whole domain.\n'
            f'ONS: untruncated PCA: all directions spanned by {pca_n} random papers '
            f'of the topic ({pca_n - 1} unless duplicates).\n'
            f'Comparator papers: all three rows against the same held-out human '
            f'papers per topic.\n'
            f'Cell median {pool}; 95% bootstrap CI.')


def figure_note(text):
    print('\nfigure note (not drawn; for the caption)\n')
    for line in text.split('\n'):
        print('  ' + line)


def summary(est, data, models, doms, metrics, balanced):
    print(f'\nP(pseudo > comparator), '
          f'{"subfield-balanced" if balanced else "unweighted"} within domain, '
          f'95% CI.  * = 95% CI significant\n')
    w = 22
    wl = max(len(DOMAIN_LABEL[d]) for d in doms) + 2
    for met in metrics:
        print(f'  {METRIC_LABEL[met]}')
        print(f'    {"":{wl}s}' + ''.join(f'{MODELS[m]["short"]:>{w}s}'
                                        for m in models))
        for dom in doms + ['__balanced__']:
            cells = []
            for mo in models:
                if dom == '__balanced__':
                    sub = data[mo]
                    sub = sub[sub.metric == met]
                    p, lo, hi = (two_level_ci(sub, 'cles') if balanced
                                 else balanced_ci([g['cles'].dropna().values
                                                   for _, g in sub.groupby('field')]))
                else:
                    p, lo, hi = est[(dom, met, mo)]
                star = '*' if (lo > REF or hi < REF) else ' '
                cells.append(f'{p:.3f} [{lo:.3f},{hi:.3f}]{star}'.rjust(w))
            lbl = 'BALANCED' if dom == '__balanced__' else DOMAIN_LABEL[dom]
            print(f'    {lbl:{wl}s}' + ''.join(cells))
        print()


if __name__ == '__main__':
    main()

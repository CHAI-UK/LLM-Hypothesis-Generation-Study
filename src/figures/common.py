"""Shared loading, pooling and style for the figures.

Every figure reads the aggregate tables in results/<experiment>/pca<N>/
(written by `python run.py aggregate <experiment> --to-results`). Three
metrics per topic, all scored against the same held-out real papers:

    distance_to_seed_centroid   ||x - mean of the topic's papers||
    distance_to_nearest_seed    distance to the topic's closest paper
    ons                         ONS outside every direction spanned by the
                                topic's PCA papers (untruncated PCA)

The quantity drawn is P(generated > held-out) (CLES; parity 0.5) or
median(generated) / median(held-out) (parity 1.0), pooled over topics as a
median with a percentile-bootstrap 95% CI (2000 resamples, seed 0).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import pandas as pd                                               # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402

from .. import config                                             # noqa: E402

N_TOPICS = 86

# --- metrics ------------------------------------------------------------------
SC = 'distance_to_seed_centroid'
NS = 'distance_to_nearest_seed'
ONS = 'ons'
METRICS = [SC, NS, ONS]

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
    'Biochemistry_Genetics_and_Molecular_Biology': 'Biochem./Gen.',
    'Chemistry': 'Chemistry',
    'Earth_and_Planetary_Sciences': 'Earth Sci.',
    'Materials_Science': 'Materials',
    'Medicine': 'Medicine',
    'Physics_and_Astronomy': 'Physics/Astro.',
}

# --- the generators ---------------------------------------------------------------
# Keyed by run name (configs/experiments/*.yaml). Marker shape is the generator.
MODELS = {
    'gemini-3.1-flash-lite': dict(label='Gemini 3.1 Flash Lite', short='Gemini',
                                  marker='o', ms=4.6),
    'gemini-3.8-flash':      dict(label='Gemini 3.8 Flash', short='Gemini 3.8',
                                  marker='D', ms=4.0),
    'gpt-5.4-nano':          dict(label='GPT-5.4 Nano', short='GPT', marker='s', ms=4.2),
    'gpt-5.4':               dict(label='GPT-5.4', short='GPT-5.4', marker='*', ms=6.4),
    'qwen3.5-9b':            dict(label='Qwen3.5 9B', short='Qwen', marker='^', ms=4.8),
    'qwen3.5-35b-a3b':       dict(label='Qwen3.5 35B-A3B', short='Qwen 35B',
                                  marker='v', ms=4.8),
    'deepseek-v4-flash':     dict(label='DeepSeek V4 Flash', short='DeepSeek',
                                  marker='P', ms=5.0),
    'deepseek-v4-pro':       dict(label='DeepSeek V4 Pro', short='DeepSeek Pro',
                                  marker='X', ms=5.0),
}
# The two generators of figures 3-6.
MODEL_ORDER = ['gemini-3.1-flash-lite', 'gpt-5.4-nano']

# --- the experiments ------------------------------------------------------------
# `sweep` is the column that names the arm, `arms` its values, `n_generated`
# the generated papers per topic per arm per generator.
FOCAL_COUNTS = [5, 10, 20, 50, 100]
SELECTION_METHODS = ['closest', 'random', 'farthest']
TURNS = [1, 2, 3, 4, 5]
EXPERIMENTS = {
    'focal_count':     dict(sweep='focal_count', arms=FOCAL_COUNTS, n_generated=50),
    'focal_selection': dict(sweep='method', arms=SELECTION_METHODS, n_generated=50),
    'dialogue':        dict(sweep='turn', arms=TURNS, n_generated=20),
    'personas':        dict(sweep='turn', arms=TURNS, n_generated=20),
}
PERSONA_ARMS = ['conservative_ideator', 'radical_ideator',
                'conservative_judge', 'radical_judge']
PERSONA_LABEL = {'conservative_ideator': 'Conservative ideator',
                 'radical_ideator': 'Radical ideator',
                 'conservative_judge': 'Conservative judge',
                 'radical_judge': 'Radical judge'}


def results_dir(exp, pca_n=200, root=None):
    return os.path.join(root or config.paths()['results'], exp, f'pca{pca_n}')


# --- style ----------------------------------------------------------------------
# Off by default: every marker solid and no significance legend row. On
# (--sig-fill), a marker is filled iff its 95% CI clears parity.
SIG_FILL = False     # set by set_style, from --sig-fill / --no-sig-fill


def set_style(sig_fill=False):
    global SIG_FILL
    SIG_FILL = bool(sig_fill)
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'xtick.color': INK_2, 'xtick.labelcolor': INK_2,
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


def sig_suffix():
    """Output-name suffix, so a significance-fill build never overwrites the
    solid one."""
    return '_sigfill' if SIG_FILL else ''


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


def metric_handles(metrics, label=None, colors=None):
    cs = colors or [METRIC_COLOR[m] for m in metrics]
    return [Line2D([], [], color=c, linewidth=2.4, solid_capstyle='round',
                   label=(label or METRIC_LABEL)[m])
            for m, c in zip(metrics, cs)]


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


# --- command line ---------------------------------------------------------------
def parser():
    """The flags every sweep figure takes."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', choices=['balanced', 'unweighted'],
                    default='balanced',
                    help='median of the six domain medians (default) or the '
                         'plain 86-topic pool')
    ap.add_argument('--sig-fill', action=argparse.BooleanOptionalAction,
                    default=False,
                    help='fill a marker iff its 95%% CI is significant, add '
                         'the significance legend row and "_sigfill" to the '
                         'name. Default --no-sig-fill: every marker solid')
    ap.add_argument('--pca-n', type=int, default=200,
                    help='read results/<experiment>/pca<N>/ (default 200)')
    ap.add_argument('--results', default=None,
                    help='results root (default: results in configs/paths.yaml)')
    ap.add_argument('--allow-stale', action='store_true',
                    help='draw even if an input fails its checks; adds '
                         '"_draft" to the output name')
    ap.add_argument('--out-dir', default=None,
                    help='default: figures in configs/paths.yaml')
    ap.add_argument('--name', default=None)
    return ap


def out_dir(args):
    return args.out_dir or config.paths()['figures']


# --- data -----------------------------------------------------------------------
def _read(exp, pca_n, root, name='aggregate.csv'):
    q = os.path.join(results_dir(exp, pca_n, root), name)
    if not os.path.exists(q):
        sys.exit(f'{q} missing -- run: python run.py aggregate {exp} --pca-n {pca_n} '
                 f'--to-results')
    return q, pd.read_csv(q)


def load(exp, models=None, pca_n=200, root=None):
    """-> ({model: aggregate table}, [problems]) for one experiment.

    A problem is anything that would make the figure silently wrong: a missing
    metric, fewer than 86 topics, or a missing arm."""
    spec = EXPERIMENTS[exp]
    q, d_all = _read(exp, pca_n, root)
    out, problems = {}, []
    for m in models or MODEL_ORDER:
        d = d_all[d_all.run == m]
        if d.empty:
            problems.append(f'{m}/{exp}: no rows in {q}')
        groups = [(None, d)] if exp != 'personas' else [(a, d[d.arm == a]) for a in PERSONA_ARMS]
        for arm, g in groups:
            tag = f'{m}/{exp}' + (f'/{arm}' if arm else '')
            for met in METRICS:
                r = g[g.metric == met]
                if r.empty:
                    problems.append(f'{tag}: no {met} rows')
                    continue
                n = r.topic.nunique()
                if n < N_TOPICS:
                    problems.append(f'{tag}: {met} covers {n} of {N_TOPICS} topics')
                missing = set(spec['arms']) - set(r[spec['sweep']])
                if missing:
                    problems.append(f'{tag}: {met} has no rows for '
                                    f'{spec["sweep"]} = {sorted(missing)}')
            # A topic-arm short of generated papers is the generation run's,
            # not a stale input, so it is reported, not refused. Counted on
            # one metric: all three share it.
            short = g[(g.metric == ONS) & (g.n_generated < spec['n_generated'])]
            for _, row in short.iterrows():
                print(f'  note: {tag} {row.topic} {spec["sweep"]} = '
                      f'{row[spec["sweep"]]} has {row.n_generated} of '
                      f'{spec["n_generated"]} generated papers')
        out[m] = d
    return out, problems


def per_paper(exp, pca_n=200, root=None):
    """Every generated paper's three metric values (figure 5's turn-1 column)."""
    _, d = _read(exp, pca_n, root, 'per_paper.csv')
    missing = [c for c in METRICS if c not in d.columns]
    if missing:
        sys.exit(f'{exp}: per_paper.csv lacks {missing}')
    return d


def cles(a, b):
    """P(a > b), ties counted 1/2 -- the aggregates' definition."""
    a = np.asarray(a, dtype=float)[:, None]
    b = np.asarray(b, dtype=float)[None, :]
    return float(np.mean((a > b) + 0.5 * (a == b)))


def turn1_contrast(exp, models=None, pca_n=200, root=None):
    """-> {model: table} of P(turn r > turn 1) per topic and metric.

    The model against its own first draft: per topic, turn r's papers against
    turn 1's on each metric. All five turns are scored against one PCA, so the
    contrast is like-for-like on every metric, ONS included. Rows carry the
    aggregate's grammar (field, subfield, topic, turn, metric) with the CLES
    in `cles_turn1`, so `sweep_cell` reads them unchanged."""
    pp = per_paper(exp, pca_n, root)
    out = {}
    for m in models or MODEL_ORDER:
        d = pp[pp.run == m]
        if d.empty:
            sys.exit(f'{exp}: no generated papers for {m} in per_paper.csv')
        rows = []
        for (dom, sub, top), g in d.groupby(['field', 'subfield', 'topic']):
            base = g[g.turn == 1]
            for t, gt in g.groupby('turn'):
                for met in METRICS:
                    rows.append(dict(field=dom, subfield=sub, topic=top,
                                     turn=t, metric=met,
                                     cles_turn1=cles(gt[met], base[met])))
        out[m] = pd.DataFrame(rows)
    return out


def where(df, spec):
    """`df` restricted to the rows matching every column = value in `spec`."""
    if not spec:
        return df
    m = np.ones(len(df), dtype=bool)
    for k, v in spec.items():
        m &= (df[k] == v).values
    return df[m]


# --- pooling --------------------------------------------------------------------
N_BOOT, SEED, ALPHA = 2000, 0, 0.05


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


def sweep_cell(df, metric, value, col='cles', balanced=True,
               sweep='focal_count'):
    """One (arm, metric) cell of a sweep: point estimate + 95% CI.

    The 86-topic experiments have one topic per subfield, so the pooling is
    across domains: the median of the six domain medians, topics resampled
    within a domain and the domains never resampled."""
    g = df[(df.metric == metric) & (df[sweep] == value)]
    v = g[col].dropna()
    if v.empty:
        return np.nan, np.nan, np.nan
    if not balanced:
        return boot_ci(v.values)
    return balanced_ci([d[col].dropna().values
                        for _, d in g.groupby('field')])


# --- the sweep-rows figure (figures 3, 4, 5 and 6) -------------------------------
SWEEP_COLS = ['cles', 'ratio']
SWEEP_TITLE = {'cles': 'P(pseudo > comparator)',
               'ratio': 'median(pseudo) / median(comparator)',
               'turn1': 'P(turn r > turn 1)'}
REF = {'cles': 0.5, 'ratio': 1.0, 'turn1': 0.5, 'cles_turn1': 0.5}


class Col:
    """One column of a sweep-rows figure.

    `key`    identifies the column in `est`, `xlim` and `xticks`.
    `data`   the table column actually read ('cles', 'ratio', 'cles_turn1').
    `colors` overrides `METRIC_COLOR`.
    `blank`  (arm, text) for a cell that is a definition, not a measurement.
    `where`  {column: value} restricting the table to this column's rows.
    `axis`   the ruler this column shares, defaulting to its own `key`.
    `frames` {model: table} to read instead of the figure's own data -- figure
             5's turn-1 column, whose rows are not in the aggregate tables.
    """

    def __init__(self, key, metrics, data=None, title=None, ref=None,
                 blank=None, colors=None, where=None, axis=None, frames=None):
        self.key, self.metrics = key, list(metrics)
        self.data = data or key
        self.title = title or SWEEP_TITLE[key]
        self.ref = ref if ref is not None else REF.get(key, REF.get(self.data))
        self.blank = blank
        self.where = where
        self.axis = axis or key
        self.frames = frames
        self.colors = list(colors) if colors else [METRIC_COLOR[m]
                                                   for m in self.metrics]


def default_cols(metrics):
    """Figures 3 and 4's two columns over one shared metric list."""
    return [Col(k, metrics) for k in SWEEP_COLS]


ROW_H = 0.89          # per arm row, including the gap above it
TOP_IN = 0.66         # column titles
BOT_IN = 1.14         # tick labels and three legend rows
TITLE_IN = 0.40       # column title, above the grid
LEG_IN = {'metric': 0.82, 'model': 0.55, 'sig': 0.30}   # from the bottom edge
YSTEP, YOFF = 1.0, 0.24   # metric sub-rows, and the model offset within one
XLAB_IN = 0.30            # a shared value axis named once, under the grid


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


def sweep_rows_figure(data, *, sweep, order, row_labels, models,
                      xlim, xticks, row_axis, metrics=None, columns=None,
                      balanced=True, ylim_pad=0.62, legend_label=None,
                      wspace=0.10, extra_bottom=0.0, title_size=8.6,
                      x_label=None):
    """The arm-per-row dot grid. -> (fig, est, axes).

    `est` is keyed (arm, column key, metric, model) -> (p, lo, hi)."""
    cols = columns or default_cols(metrics)
    n_met = len(cols[0].metrics)
    if any(len(c.metrics) != n_met for c in cols):
        raise ValueError('every column needs the same number of metrics: the '
                         'sub-rows are shared across the grid')

    frames = {(co.key, mo): where((co.frames or data)[mo], co.where)
              for co in cols for mo in models}
    est = {(arm, co.key, met, mo): sweep_cell(frames[(co.key, mo)], met, arm,
                                              co.data, balanced, sweep)
           for arm in order for co in cols
           for met in co.metrics for mo in models}
    by_key = {co.key: co for co in cols}
    rulers = {}
    for co in cols:
        rulers.setdefault(co.axis, []).append(co.key)
    lim, tks = {}, {}
    for ruler, keys in rulers.items():
        ends = [b for (arm, c, _, _), v in est.items()
                if c in keys and not _is_blank(by_key[c], arm) for b in v[1:]]
        lim[ruler], tks[ruler] = _fit_axis(xlim[ruler], xticks[ruler], ends)

    gap = 0.0 if SIG_FILL else LEG_IN['model'] - LEG_IN['sig']
    leg_in = {k: v - gap for k, v in LEG_IN.items()
              if SIG_FILL or k != 'sig'}
    bot_in = BOT_IN - gap + extra_bottom + (XLAB_IN if x_label else 0.0)
    H = len(order) * ROW_H + TOP_IN + bot_in
    L, R = 0.072, 0.985
    TOP, BOT = 1 - TOP_IN / H, bot_in / H
    fig, axes = plt.subplots(len(order), len(cols), figsize=(FIG_W, H),
                             sharex='col', squeeze=False,
                             gridspec_kw={'hspace': 0.34, 'wspace': wspace,
                                          'left': L, 'right': R,
                                          'top': TOP, 'bottom': BOT})
    xmid = (L + R) / 2
    ypos = [YSTEP * (n_met - 1) / 2 - YSTEP * i for i in range(n_met)]
    offs = (np.linspace(-YOFF, YOFF, len(models)) if len(models) > 1 else [0.0])

    for r, arm in enumerate(order):
        for c, co in enumerate(cols):
            ax = axes[r, c]
            ax.axvline(co.ref, color=INK_MUTED, linewidth=0.9,
                       linestyle=(0, (3, 2.5)), zorder=2)
            if _is_blank(co, arm):
                ax.text(co.ref, 0.0, '  ' + co.blank[1], ha='left',
                        va='center', fontsize=6.6, color=INK_MUTED,
                        fontstyle='italic', zorder=5)
            else:
                for i, met in enumerate(co.metrics):
                    for mo, off in zip(models, offs):
                        dot(ax, ypos[i] - off, *est[(arm, co.key, met, mo)],
                            co.colors[i], mo, ref=co.ref)
            ax.set_xlim(*lim[co.axis])
            ax.set_ylim(min(ypos) - ylim_pad, max(ypos) + ylim_pad)
            ax.set_yticks([])
            ax.set_xticks(tks[co.axis])
            tidy(ax)
            for side in ('left', 'right', 'top'):
                ax.spines[side].set_visible(False)
        axes[r, 0].text(0.0, 1.05, row_labels[arm],
                        transform=axes[r, 0].transAxes, ha='left', va='bottom',
                        fontsize=8.2, color=INK, fontweight='bold')

    fig.text(0.008, (TOP + BOT) / 2, row_axis, rotation=90, ha='left',
             va='center', fontsize=8, color=INK_2)
    for c, co in enumerate(cols):
        # Panel letter in bold; the title hangs from its top right corner, so
        # the gap stays two spaces whatever the letter's width and a title
        # broken over two lines wraps under the letter's line.
        letter = fig.text(axes[0, c].get_position().x0, TOP + TITLE_IN / H,
                          'abcd'[c], ha='left', va='bottom',
                          fontsize=title_size, color=INK, fontweight='bold')
        axes[0, c].annotate(f'  {co.title}'.replace('\n', '\n  '),
                            xy=(1, 1), xycoords=letter, ha='left', va='top',
                            fontsize=title_size, color=INK,
                            annotation_clip=False)

    if x_label:
        fig.text(xmid, (leg_in['metric'] + extra_bottom + 0.20) / H, x_label,
                 ha='center', va='bottom', fontsize=8, color=INK_2)

    key_metrics = cols[0].metrics
    keys = (('metric', metric_handles(key_metrics, legend_label,
                                      cols[0].colors)),
            ('model', model_handles(models)),
            ('sig', sig_handles()))
    for key, handles in keys:
        if key not in leg_in:
            continue
        leg = fig.legend(handles=handles, loc='upper center',
                         bbox_to_anchor=(xmid,
                                         (leg_in[key] + extra_bottom) / H),
                         ncol=len(handles), frameon=False, handletextpad=0.5,
                         columnspacing=2.0, fontsize=7)
        if key == 'metric':
            for txt, col_ in zip(leg.get_texts(), cols[0].colors):
                txt.set_color(col_)
        fig.add_artist(leg)
    return fig, est, axes


def _is_blank(col, arm):
    return col.blank is not None and col.blank[0] == arm


# --- reporting ------------------------------------------------------------------
def check(problems, allow_stale):
    """Stop on failed input checks unless --allow-stale. -> draft suffix."""
    if not problems:
        return ''
    print('\nINPUT CHECKS FAILED:' if not allow_stale else
          '\nINPUT CHECKS FAILED (--allow-stale: drawing a DRAFT anyway):')
    for p in problems:
        print('  ' + p)
    if not allow_stale:
        sys.exit('\nFix the inputs above, or pass --allow-stale for a draft.')
    return '_draft'


def figure_note(text):
    """The figure's summary sentence, on the console rather than the figure."""
    print('\nfigure note (not drawn; for the caption)\n')
    for line in text.split('\n'):
        print('  ' + line)


def sweep_tally(est, metric, col, order, models, below=True, ref=None):
    """(n cells, n on the claimed side, n of those with a CI excluding parity)."""
    r = REF[col] if ref is None else ref
    vals = [est[(a, col, metric, mo)] for a in order for mo in models
            if (a, col, metric, mo) in est]
    vals = [v for v in vals if np.isfinite(v[0])]
    hit = sum((v[0] < r) if below else (v[0] > r) for v in vals)
    sig = sum((v[2] < r) if below else (v[1] > r) for v in vals)
    return len(vals), hit, sig


def sweep_span(est, metric, col, order, models):
    """(min, max) of the drawn point estimates."""
    v = [est[(a, col, metric, mo)][0] for a in order for mo in models
         if (a, col, metric, mo) in est]
    v = [x for x in v if np.isfinite(x)]
    return (min(v), max(v)) if v else (np.nan, np.nan)


def deficit_phrase(ratios):
    """'deficit 16-18%' -- or the raw span when some arm sits ABOVE parity."""
    lo, hi = min(ratios), max(ratios)
    if hi > 1.0:
        return f'ratio {lo:.2f}–{hi:.2f}'
    return f'deficit {(1 - hi) * 100:.0f}–{(1 - lo) * 100:.0f}%'


def comparator_phrase(data):
    """'≈ 998 held-out papers (982–1000)', read from the rows drawn."""
    n = pd.concat([d.n_heldout for d in data.values()])
    return (f'{n.median():.0f} held-out papers per topic '
            f'({n.min()}–{n.max()})')


def sweep_summary(est, order, row_labels, models, balanced, metrics=None,
                  columns=None, title='sweep'):
    """The drawn grid as a text table."""
    cols = columns or default_cols(metrics)
    print(f'\n{title}, {"domain-balanced" if balanced else "unweighted"}, '
          f'95% CI.  * = 95% CI significant\n')
    for co in cols:
        print(f'  {co.title}   (parity {co.ref})')
        print('    ' + f'{"":36s}'
              + ''.join(f'{row_labels[a]:>24s}' for a in order))
        for met in co.metrics:
            for mo in models:
                cells = []
                for a in order:
                    if _is_blank(co, a):
                        cells.append('reference'.rjust(24))
                        continue
                    p, lo, hi = est[(a, co.key, met, mo)]
                    star = '*' if (lo > co.ref or hi < co.ref) else ' '
                    cells.append(f'{p:.3f} [{lo:.3f},{hi:.3f}]{star}'.rjust(24))
                lbl = f'{METRIC_LABEL[met]} / {MODELS[mo]["short"]}'
                print(f'    {lbl:36s}' + ''.join(cells))
        print()


def save(fig, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        p = os.path.join(out_dir, f'{name}.{ext}')
        fig.savefig(p, dpi=300, facecolor=SURFACE)
        print('  wrote ' + p)

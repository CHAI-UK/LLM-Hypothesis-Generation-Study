"""Figure 6 -- the ideator's persona or the judge's (personas).

Four columns, the 2 x 2 of role x persona: the ideator arms vary the ideator
with the judge on the dialogue experiment's neutral prompt; the judge arms vary
the judge with the ideator on the neutral prompt.

    a   Conservative ideator
    b   Radical ideator
    c   Conservative judge
    d   Radical judge

Five rows, one per dialogue turn; P(pseudo > comparator) on one shared ruler,
named once under the grid; three metric sub-rows, colour = metric, marker
shape = generator, every marker solid (`--sig-fill` fills a marker only if
its 95% CI clears parity); median of the six domain medians.

    green   distance to the seed centroid
    orange  distance to the nearest seed
    blue    ONS, untruncated PCA -- every direction spanned by 200 random
            papers of the topic (199), drawn once per topic

All four arms share one focal set per topic, so they share one held-out set
and one PCA per topic: all twenty cells of a generator are scored against the
same real papers through the same 199 directions.

    python run.py figures fig6                    # the figure
    python run.py figures fig6 --pool unweighted  # its 86-topic twin
"""
import numpy as np

from . import common as C
from .common import NS, ONS, SC

# One ruler for all four columns -- one quantity in four slices. Tick step 0.2,
# as seven labels per ~1.4 in panel collide.
AXIS = 'cles'
XLIM = {AXIS: (0.17, 0.835)}
XTICKS = {AXIS: [0.2, 0.4, 0.6, 0.8]}

METRICS = [SC, NS, ONS]
XLABEL = 'P(pseudo > comparator)'


def main(argv=None):
    args = C.parser().parse_args(argv)
    balanced = args.pool == 'balanced'

    C.set_style(sig_fill=args.sig_fill)
    models = C.MODEL_ORDER
    pers, problems = C.load('personas', models, args.pca_n, args.results)
    draft = C.check(problems, args.allow_stale)
    order = C.TURNS
    labels = {t: f'turn {t}' for t in order}
    n_top = pers[models[0]].topic.nunique()
    n_dom = pers[models[0]].field.nunique()

    cols = [C.Col(arm, METRICS, data='cles', ref=0.5, axis=AXIS,
                  title=C.PERSONA_LABEL[arm], where={'arm': arm})
            for arm in C.PERSONA_ARMS]

    fig, est, _ = C.sweep_rows_figure(
        pers, sweep='turn', order=order, row_labels=labels, columns=cols,
        models=models, xlim=XLIM, xticks=XTICKS,
        row_axis='dialogue turn (ideator ↔ judge)', balanced=balanced,
        wspace=0.12, title_size=8.0, x_label=XLABEL)
    C.figure_note(_footer(est, order, cols, models, balanced, pers,
                          n_top, n_dom, args.pca_n))

    C.save(fig, args.name or ('fig6_personas'
                              + ('' if balanced else '_unweighted')
                              + C.sig_suffix() + draft), C.out_dir(args))
    C.sweep_summary(est, order, labels, models, balanced, columns=cols,
                    title='persona arms, P(pseudo > comparator)')


def _tally(est, metric, cols, order, models, below=True):
    """`sweep_tally` summed over the four arm columns."""
    n = hit = sig = 0
    for co in cols:
        a, b, c = C.sweep_tally(est, metric, co.key, order, models,
                                below=below, ref=co.ref)
        n, hit, sig = n + a, hit + b, sig + c
    return n, hit, sig


def _ons_ratios(pers, cols, order, models, balanced):
    """The ONS median ratios behind the drawn rank statistic, through the same
    cell function the markers use."""
    return [C.sweep_cell(C.where(pers[mo], co.where), ONS, t, 'ratio',
                         balanced, 'turn')[0]
            for co in cols for t in order for mo in models]


def _footer(est, order, cols, models, balanced, pers, n_top, n_dom, pca_n):
    n, ns_hi, ns_sig = _tally(est, NS, cols, order, models, below=False)
    _, on_lo, on_sig = _tally(est, ONS, cols, order, models)
    sc = [est[(t, co.key, SC, mo)] for co in cols for t in order
          for mo in models]
    sc_sig = sum((v[1] > 0.5 or v[2] < 0.5) for v in sc if np.isfinite(v[0]))
    sc_lo = min(v[0] for v in sc if np.isfinite(v[0]))
    sc_hi = max(v[0] for v in sc if np.isfinite(v[0]))
    deficit = C.deficit_phrase(_ons_ratios(pers, cols, order, models, balanced))
    pool = ('median of the six domain medians' if balanced
            else 'unweighted over topics')
    return (f'Over {n} cells (arm × turn × generator): nearest seed above '
            f'parity in {ns_hi} ({ns_sig} sig.); ONS below it in '
            f'{on_lo} ({on_sig} sig.), {deficit}.\n'
            f'Seed centroid spans {sc_lo:.2f}–{sc_hi:.2f}, significant in '
            f'{sc_sig}.  {_split(est, order, models, cols)}\n'
            f'The ideator arms vary the ideator with the judge on the neutral '
            f'prompt; the judge arms vary the judge with the ideator on it — so c '
            f'and d differ at turn 1 by sampling alone.\n'
            f'{n_top} topics in {n_dom} domains, 50 focal papers and 20 '
            f'hypotheses per topic per turn; comparator '
            f'{C.comparator_phrase(pers)}, shared by all four arms.\n'
            f'{pool.capitalize()}, 95% bootstrap CI.  ONS: untruncated PCA on '
            f'{pca_n} random papers of the topic, one PCA for all arms and turns.\n'
            f'x is P(pseudo > comparator), as in figures 3–5 column a: displacement '
            f'reads ABOVE parity, the direction deficit below it.')


def _split(est, order, models, cols):
    """How often the radical arm's point estimate sits further from parity than
    the conservative arm's at the same turn, metric and generator (turns 2-5)."""
    out = []
    for role, (conservative, radical) in (('ideator', (cols[0], cols[1])),
                                          ('judge', (cols[2], cols[3]))):
        later = [t for t in order if t != 1]
        n = w = 0
        for t in later:
            for met in METRICS:
                for mo in models:
                    a = est[(t, conservative.key, met, mo)][0]
                    b = est[(t, radical.key, met, mo)][0]
                    if not (np.isfinite(a) and np.isfinite(b)):
                        continue
                    n += 1
                    w += abs(b - 0.5) > abs(a - 0.5)
        out.append(f'{role} {w}/{n}')
    return ('Radical arm further from parity than conservative, turns 2–5: '
            + ', '.join(out) + '.')


if __name__ == '__main__':
    main()

"""Figure 5 -- five turns of critique (dialogue).

One row per dialogue turn, three metric sub-rows, colour = metric, marker
shape = generator, every marker solid (`--sig-fill` fills a marker only if its
95% CI clears parity), median of the six domain medians. Three columns:

    a   P(pseudo > comparator)               against the held-out real papers
    b   median(pseudo) / median(comparator)  the same contrast in units
    c   P(turn r > turn 1)             the model against ITS OWN first draft

    green   distance to the seed centroid
    orange  distance to the nearest seed
    blue    ONS, untruncated PCA -- every direction spanned by 200 random
            papers of the topic (199), drawn once per topic

a and b come from the aggregate table: every turn is scored against the same
real papers (1000 held-out, minus the 50 focal papers, minus copies of PCA
papers) through the same PCA.

c is computed here, from the per-paper values (results/dialogue/pca<N>/
per_paper.csv): per topic, turn r's 20 papers against turn 1's 20, ties 1/2.
Turn 1 against turn 1 is 0.5 by construction and is labelled, not drawn.

    python run.py figures fig5                    # the figure
    python run.py figures fig5 --pool unweighted  # its 86-topic twin
"""
import numpy as np

from . import common as C
from .common import NS, ONS, SC

# a and b are centred on their own parity; c has its own ruler, since it is a
# different comparator and a cell in c is not to be read against its neighbour.
XLIM = {'cles': (0.19, 0.74), 'ratio': (0.79, 1.11), 'turn1': (0.29, 0.77)}
XTICKS = {'cles': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
          'ratio': [0.80, 0.90, 1.00, 1.10],
          'turn1': [0.3, 0.4, 0.5, 0.6, 0.7]}

METRICS = [SC, NS, ONS]


def main(argv=None):
    args = C.parser().parse_args(argv)
    balanced = args.pool == 'balanced'

    C.set_style(sig_fill=args.sig_fill)
    models = C.MODEL_ORDER
    data, problems = C.load('dialogue', models, args.pca_n, args.results)
    draft = C.check(problems, args.allow_stale)
    t1 = C.turn1_contrast('dialogue', models, args.pca_n, args.results)
    order = C.TURNS
    labels = {t: f'turn {t}' for t in order}
    n_top = data[models[0]].topic.nunique()
    n_dom = data[models[0]].field.nunique()

    cols = [C.Col('cles', METRICS),
            C.Col('ratio', METRICS,
                  title='median(pseudo) /\nmedian(comparator)'),
            C.Col('turn1', METRICS, data='cles_turn1', frames=t1,
                  blank=(1, 'reference'))]

    fig, est, _ = C.sweep_rows_figure(
        data, sweep='turn', order=order, row_labels=labels, columns=cols,
        models=models, xlim=XLIM, xticks=XTICKS,
        row_axis='dialogue turn (ideator ↔ judge)', balanced=balanced,
        wspace=0.13, title_size=8.2)
    C.figure_note(_footer(est, order, models, balanced, n_top, n_dom,
                          C.comparator_phrase(data), args.pca_n))

    C.save(fig, args.name or ('fig5_dialogue'
                              + ('' if balanced else '_unweighted')
                              + C.sig_suffix() + draft), C.out_dir(args))
    C.sweep_summary(est, order, labels, models, balanced, columns=cols,
                    title='dialogue sweep')


def _footer(est, order, models, balanced, n_top, n_dom, comparator, pca_n):
    n, ns_hi, ns_sig = C.sweep_tally(est, NS, 'cles', order, models,
                                     below=False)
    _, on_lo, on_sig = C.sweep_tally(est, ONS, 'cles', order, models)
    # The centroid row straddles parity, so it is counted in BOTH directions.
    sc = [est[(t, 'cles', SC, mo)] for t in order for mo in models]
    sc_sig = sum((v[1] > 0.5 or v[2] < 0.5) for v in sc if np.isfinite(v[0]))
    sc_lo, sc_hi = C.sweep_span(est, SC, 'cles', order, models)
    deficit = C.deficit_phrase([est[(t, 'ratio', ONS, mo)][0]
                                for t in order for mo in models])
    pool = ('median of the six domain medians' if balanced
            else 'unweighted over topics')
    return (f'Over {n} turn × generator cells in a–b: nearest seed above '
            f'parity in {ns_hi} ({ns_sig} significant); ONS below it in '
            f'{on_lo} ({on_sig} significant), {deficit};\nseed centroid spans '
            f'{sc_lo:.2f}–{sc_hi:.2f} and is significant in {sc_sig}.  '
            f'{_moved(est, order, models)}\n'
            f'{n_top} topics in {n_dom} domains, 50 focal papers and 20 '
            f'hypotheses per topic per turn; comparator in a–b {comparator}, '
            f'the same at every turn.\n'
            f'{pool.capitalize()}, 95% bootstrap CI.  ONS: untruncated PCA on '
            f'{pca_n} random papers of the topic, one PCA for all turns and all '
            f'three columns;\nc compares each turn\'s 20 hypotheses with turn '
            f'1\'s, per topic.')


def _moved(est, order, models):
    """Column c, per generator: how many of its drawn cells actually shifted,
    over turns 2-5 (turn 1 is the reference and is not drawn)."""
    later = [t for t in order if t != 1]
    out = []
    for mo in models:
        v = [est[(t, 'turn1', m, mo)] for t in later for m in METRICS]
        v = [x for x in v if np.isfinite(x[0])]
        sig = sum((lo > 0.5 or hi < 0.5) for _, lo, hi in v)
        out.append(f'{C.MODELS[mo]["short"]} {sig}/{len(v)}')
    return ('In c, cells shifting significantly over turns 2–5: '
            + ', '.join(out) + '.')


if __name__ == '__main__':
    main()

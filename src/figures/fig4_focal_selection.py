"""Figure 4 -- which 20 papers the model is shown (focal_selection).

One row per selection arm -- narrow search (the 20 papers closest to the
topic centroid), random search (20 at random), distant search (the 20
farthest) -- the two columns P(pseudo > comparator) and median(pseudo) /
median(comparator), three metric sub-rows, colour = metric, marker shape =
generator, every marker solid (`--sig-fill` fills a marker only if its 95% CI
clears parity), median of the six domain medians.

    green   distance to the seed centroid
    orange  distance to the nearest seed
    blue    ONS, untruncated PCA -- every direction spanned by 200 random
            papers of the topic (199), drawn once per topic

All three are scored against the same real papers: 1000 held-out papers from
the topic minus the UNION of the three arms' focal sets (up to 60 papers),
minus any copy of a PCA paper. So the comparator and the PCA are the same for
all three arms.

    python run.py figures fig4                    # the figure
    python run.py figures fig4 --pool unweighted  # its 86-topic twin
"""
import numpy as np

from . import common as C
from .common import NS, ONS, SC

# Wider than figure 3's on both axes: `farthest` moves displacement well past
# figure 3's ruler. The two figures therefore do NOT share a scale.
XLIM = {'cles': (0.19, 0.91), 'ratio': (0.795, 1.205)}
XTICKS = {'cles': [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
          'ratio': [0.80, 0.90, 1.00, 1.10, 1.20]}

ARM_LABEL = {'closest': 'narrow search', 'random': 'random search',
             'farthest': 'distant search'}


def main(argv=None):
    args = C.parser().parse_args(argv)
    balanced = args.pool == 'balanced'
    metrics = [SC, NS, ONS]

    C.set_style(sig_fill=args.sig_fill)
    models = C.MODEL_ORDER
    data, problems = C.load('focal_selection', models, args.pca_n, args.results)
    draft = C.check(problems, args.allow_stale)
    order = C.SELECTION_METHODS
    n_top = data[models[0]].topic.nunique()
    n_dom = data[models[0]].field.nunique()

    fig, est, _ = C.sweep_rows_figure(
        data, sweep='method', order=order, row_labels=ARM_LABEL,
        metrics=metrics, models=models, xlim=XLIM, xticks=XTICKS,
        row_axis='focal paper selection method',
        balanced=balanced)
    C.figure_note(_footer(est, order, models, balanced, n_top, n_dom,
                          C.comparator_phrase(data), args.pca_n))

    C.save(fig, args.name or ('fig4_focal_selection'
                              + ('' if balanced else '_unweighted')
                              + C.sig_suffix() + draft), C.out_dir(args))
    C.sweep_summary(est, order, ARM_LABEL, models, balanced, metrics=metrics,
                    title='focal-selection sweep (N = 20)')


def _footer(est, order, models, balanced, n_top, n_dom, comparator, pca_n):
    n, ns_hi, ns_sig = C.sweep_tally(est, NS, 'cles', order, models,
                                     below=False)
    _, on_lo, on_sig = C.sweep_tally(est, ONS, 'cles', order, models)
    sc = [est[(a, 'cles', SC, mo)] for a in order for mo in models]
    sc = [v for v in sc if np.isfinite(v[0])]
    sc_sig = sum((v[1] > 0.5 or v[2] < 0.5) for v in sc)
    deficit = C.deficit_phrase([est[(a, 'ratio', ONS, mo)][0]
                                for a in order for mo in models])
    pool = ('median of the six domain medians' if balanced
            else 'unweighted over topics')
    return (f'Over {n} arm × generator cells: nearest seed above parity in '
            f'{ns_hi} ({ns_sig} significant);\nONS below it in {on_lo} '
            f'({on_sig} significant), {deficit}; seed '
            f'centroid spans {min(v[0] for v in sc):.2f}–'
            f'{max(v[0] for v in sc):.2f} and is significant in {sc_sig}.\n'
            f'{n_top} topics in {n_dom} domains, 20 focal papers and 50 '
            f'hypotheses per topic per arm; comparator {comparator}, the same '
            f'for every arm and all three metrics.\n'
            f'{pool.capitalize()}, 95% bootstrap CI. ONS: untruncated PCA on '
            f'{pca_n} random papers of the topic, fixed across arms.')


if __name__ == '__main__':
    main()

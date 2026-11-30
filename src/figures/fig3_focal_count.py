"""Figure 3 -- how many papers the model is shown (focal_count).

One ROW per focal count N = 5, 10, 20, 50, 100; two columns,
P(pseudo > comparator) and median(pseudo) / median(comparator); three metric
sub-rows (colour = metric), marker shape = generator; every marker solid
(`--sig-fill` fills a marker only if its 95% CI clears parity); the median of
the six domain medians, topics resampled within a domain.

    green   distance to the seed centroid
    orange  distance to the nearest seed
    blue    ONS, untruncated PCA -- every direction spanned by 200 random
            papers of the topic (199), drawn once per topic

All three are scored against the same real papers: 1000 held-out papers from
the topic minus the union of its focal sets (focal_100), minus any copy of a
PCA paper. The PCA and the comparator are therefore the SAME at every N, so
along the rows only the generated papers change.

    python run.py figures fig3                    # the figure
    python run.py figures fig3 --pool unweighted  # its 86-topic twin
"""
import numpy as np

from . import common as C
from .common import NS, ONS, SC

# Minimum spans, centred on each column's parity; `_fit_axis` widens them at
# the same step if a CI runs out.
XLIM = {'cles': (0.205, 0.685), 'ratio': (0.793, 1.087)}
XTICKS = {'cles': [0.2, 0.3, 0.4, 0.5, 0.6],
          'ratio': [0.80, 0.85, 0.90, 0.95, 1.00, 1.05]}


def main(argv=None):
    args = C.parser().parse_args(argv)
    balanced = args.pool == 'balanced'
    metrics = [SC, NS, ONS]

    C.set_style(sig_fill=args.sig_fill)
    models = C.MODEL_ORDER
    data, problems = C.load('focal_count', models, args.pca_n, args.results)
    draft = C.check(problems, args.allow_stale)
    order = C.FOCAL_COUNTS
    labels = {n: f'N = {n}' for n in order}
    n_top = data[models[0]].topic.nunique()
    n_dom = data[models[0]].field.nunique()

    fig, est, _ = C.sweep_rows_figure(
        data, sweep='focal_count', order=order, row_labels=labels,
        metrics=metrics, models=models, xlim=XLIM, xticks=XTICKS,
        row_axis='number of focal papers shown to the model',
        balanced=balanced)
    C.figure_note(_footer(est, order, models, balanced, n_top, n_dom,
                          C.comparator_phrase(data), args.pca_n))

    C.save(fig, args.name or ('fig3_focal_count'
                              + ('' if balanced else '_unweighted')
                              + C.sig_suffix() + draft), C.out_dir(args))
    C.sweep_summary(est, order, labels, models, balanced, metrics=metrics,
                    title='focal-count sweep')


def _footer(est, order, models, balanced, n_top, n_dom, comparator, pca_n):
    n, ns_hi, ns_sig = C.sweep_tally(est, NS, 'cles', order, models,
                                     below=False)
    _, on_lo, on_sig = C.sweep_tally(est, ONS, 'cles', order, models)
    sc = [est[(a, 'cles', SC, mo)] for a in order for mo in models]
    sc_sig = sum((v[1] > 0.5 or v[2] < 0.5) for v in sc if np.isfinite(v[0]))
    deficit = C.deficit_phrase([est[(a, 'ratio', ONS, mo)][0]
                                for a in order for mo in models])
    pool = ('median of the six domain medians' if balanced
            else 'unweighted over topics')
    return (f'Over {n} N × generator cells: nearest seed above parity in '
            f'{ns_hi} ({ns_sig} significant);\nONS below it in {on_lo} '
            f'({on_sig} significant), {deficit}; seed '
            f'centroid significant in {sc_sig}.\n'
            f'{n_top} topics in {n_dom} domains, 50 hypotheses per topic per N; '
            f'comparator {comparator}, the same at every N and for all three '
            f'metrics.\n'
            f'{pool.capitalize()}, 95% bootstrap CI. ONS: untruncated PCA on '
            f'{pca_n} random papers of the topic, fixed at every N.')


if __name__ == '__main__':
    main()

"""Figures 2-6. Each module has main(argv); `python run.py figures <name>` runs it."""
FIGURES = {
    'fig2': 'fig2_field_scale',
    'fig3': 'fig3_focal_count',
    'fig4': 'fig4_focal_selection',
    'fig5': 'fig5_dialogue',
    'fig6': 'fig6_personas',
}
# What each figure reads from results/<experiment>/pca<N>/.
RESULTS = {
    'field_scale': ['aggregate.csv'],
    'focal_count': ['aggregate.csv'],
    'focal_selection': ['aggregate.csv'],
    'dialogue': ['aggregate.csv', 'per_paper.csv'],
    'personas': ['aggregate.csv'],
}

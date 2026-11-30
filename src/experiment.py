"""An experiment: its focal sets, cells, runs and output layout.

A CELL is one condition whose generated papers are scored together, e.g.
`focal_20`, `closest/focal_20`, `turn_3` or `radical_judge/turn_3`. Each cell
names the focal set its papers were generated from and its value on the
experiment's axis (the column the figures sweep over).

Outputs, under <data_root>/<experiment>/:
    focal/<F>/<S>/<T>/<focal set>.json                  focal papers + indices
    runs/<run>/generations/<F>/<S>/<T>/...              generated papers
        batch mode:    <cell>.jsonl, <cell>.meta.json
        dialogue mode: [<arm>/]turn_<r>_papers.jsonl, turn_<r>_critique.json,
                       transcript.json
    runs/<run>/embeddings/<F>/<S>/<T>/<cell>.pkl         generated-paper embeddings
    ons/pca<N>/<F>/<S>/<T>/baselines.json                held-out papers, draws
    ons/pca<N>/<F>/<S>/<T>/<cell>/<run>.json             generated papers' scores
    ons/pca<N>/per_paper.csv, aggregate_<run>.csv        tables
"""
import os
from collections import namedtuple

from . import config
from .corpus import Corpus

Cell = namedtuple('Cell', 'name focal axis arm turn')


class Experiment:
    def __init__(self, name_or_path, data_root=None):
        self.cfg = config.experiment(name_or_path)
        self.name = self.cfg['name']
        self.data_root = data_root or config.paths()['data_root']
        self.corpus = Corpus(self.cfg['corpus'], self.data_root)
        self.root = os.path.join(self.data_root, self.name)
        self.gen = self.cfg['generation']
        self.mode = self.gen['mode']                       # 'batch' | 'dialogue'
        self.runs = self.cfg['runs']
        self.ons = self.cfg['ons']

    # --- focal sets and cells -------------------------------------------------
    def focal_sets(self):
        """Names of the focal sets drawn per topic, e.g. ['focal_20']."""
        f = self.cfg['focal']
        if f['strategy'] == 'centroid_selection':
            return [f'{m}/focal_{f["size"]}' for m in f['methods']]
        return [f'focal_{n}' for n in f['sizes']]

    def arms(self):
        """Dialogue arms: [None] for a single arm, or the configured names."""
        return list(self.cfg.get('arms') or [None])

    def cells(self):
        f = self.cfg['focal']
        if self.mode == 'dialogue':
            focal = self.focal_sets()[0]
            out = []
            for arm in self.arms():
                for r in range(1, self.gen['n_turns'] + 1):
                    name = f'turn_{r}' if arm is None else f'{arm}/turn_{r}'
                    axis = {'turn': r} if arm is None else {'arm': arm, 'turn': r}
                    out.append(Cell(name, focal, axis, arm, r))
            return out
        if f['strategy'] == 'centroid_selection':
            return [Cell(s, s, {'method': s.split('/')[0]}, None, None)
                    for s in self.focal_sets()]
        if len(f['sizes']) > 1:
            return [Cell(f'focal_{n}', f'focal_{n}', {'focal_count': n}, None, None)
                    for n in f['sizes']]
        return [Cell(s, s, {}, None, None) for s in self.focal_sets()]

    def axis_columns(self):
        cols = []
        for c in self.cells():
            cols += [k for k in c.axis if k not in cols]
        return cols

    # --- runs -----------------------------------------------------------------
    def model_id(self, key):
        return config.models()['models'][key]['id']

    def run_model_id(self, run):
        """The model a run's papers come from: the generator, or in dialogue
        mode the ideator."""
        r = self.runs[run]
        return self.model_id(r['ideator']['model'] if self.mode == 'dialogue'
                             else r['model'])

    # --- paths ----------------------------------------------------------------
    def _tp(self, t):
        return os.path.join(t.field, t.subfield, t.topic)

    def focal_path(self, t, focal_set):
        return os.path.join(self.root, 'focal', self._tp(t), f'{focal_set}.json')

    def generation_dir(self, run, t, arm=None):
        d = os.path.join(self.root, 'runs', run, 'generations', self._tp(t))
        return os.path.join(d, arm) if arm else d

    def generated_path(self, run, t, cell):
        """The JSON Lines file holding a cell's generated papers."""
        if self.mode == 'dialogue':
            return os.path.join(self.generation_dir(run, t, cell.arm),
                                f'turn_{cell.turn}_papers.jsonl')
        return os.path.join(self.generation_dir(run, t), f'{cell.name}.jsonl')

    def embedding_path(self, run, t, cell):
        return os.path.join(self.root, 'runs', run, 'embeddings', self._tp(t),
                            f'{cell.name}.pkl')

    def ons_dir(self, pca_n=None):
        return os.path.join(self.root, 'ons', f'pca{pca_n or self.ons["pca_n"]}')

    def ons_topic_dir(self, t, pca_n=None):
        return os.path.join(self.ons_dir(pca_n), self._tp(t))

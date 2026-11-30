"""Focal sets: the real papers a model is shown.

Strategies (configs/experiments/*.yaml, `focal`):
    random              sorted(random.Random(seed).sample(range(n), size)), per size
    nested_random       one sorted random sample of max(sizes); focal_N is its first N
    centroid_selection  per method: `random` as above; `closest` / `farthest` are
                        the `size` papers nearest to / farthest from the mean of
                        the topic's embeddings (needs the corpus embeddings)
Indices point into the corpus's paper order (src/corpus.py).

Output: <data_root>/<experiment>/focal/<F>/<S>/<T>/<focal set>.json
        {metadata: {..., focal_indices, n_seed_total}, focal_papers: [{title, abstract}]}
A file with the same strategy, size and seed is kept unless force=True.
"""
import json
import os
import random

import numpy as np

from .llm import write_json


def _random(n, size, seed):
    return sorted(random.Random(seed).sample(range(n), size))


def _by_centroid(emb, size, farthest):
    centroid = emb.mean(axis=0)
    d = np.linalg.norm(emb - centroid, axis=1)
    order = np.argsort(d)
    if farthest:
        order = order[::-1]
    return sorted(int(i) for i in order[:size])


def draw(exp, t, n):
    """-> {focal set name: (indices, extra metadata)} for one topic."""
    f = exp.cfg['focal']
    seed = f['seed']
    if f['strategy'] == 'random':
        return {f'focal_{s}': (_random(n, s, seed), {}) for s in f['sizes']}
    if f['strategy'] == 'nested_random':
        top = max(f['sizes'])
        base = _random(n, top, seed)
        return {f'focal_{s}': (base[:s], {'max_focal': top, 'nested_prefix_of': f'focal_{top}'})
                for s in f['sizes']}
    if f['strategy'] == 'centroid_selection':
        out, emb = {}, None
        for m in f['methods']:
            if m == 'random':
                idx = _random(n, f['size'], seed)
            else:
                if emb is None:
                    emb = exp.corpus.load_embeddings(t)
                    if emb.shape[0] != n:
                        raise ValueError(f'{t}: {emb.shape[0]} embeddings for {n} papers')
                idx = _by_centroid(emb, f['size'], farthest=(m == 'farthest'))
            out[f'{m}/focal_{f["size"]}'] = (idx, {'method': m})
        return out
    raise ValueError(f'unknown focal strategy {f["strategy"]!r}')


def _up_to_date(path, strategy, n_focal, seed):
    if not os.path.exists(path):
        return False
    try:
        with open(path) as fh:
            m = json.load(fh)['metadata']
    except (json.JSONDecodeError, KeyError):
        return False
    return (m.get('strategy') == strategy and m.get('n_focal') == n_focal
            and m.get('random_seed') == seed)


def sample_topic(exp, t, force=False):
    f = exp.cfg['focal']
    paths = {fs: exp.focal_path(t, fs) for fs in exp.focal_sets()}
    if not force and all(_up_to_date(p, f['strategy'], int(fs.rsplit('_', 1)[1]), f['seed'])
                         for fs, p in paths.items()):
        return 0
    papers, display = exp.corpus.load(t)
    n = len(papers)
    for fs, (idx, extra) in draw(exp, t, n).items():
        write_json(paths[fs], {
            'metadata': {'field': t.field, 'subfield': t.subfield, 'topic': t.topic,
                         'topic_display_name': display, 'corpus': exp.corpus.name,
                         'strategy': f['strategy'], **extra,
                         'n_seed_total': n, 'n_focal': len(idx), 'random_seed': f['seed'],
                         'focal_indices': idx},
            'focal_papers': [{'title': papers[i]['title'].strip(),
                              'abstract': papers[i]['abstract'].strip()} for i in idx]},
            ensure_ascii=False, indent=2)
    return len(paths)


def run(exp, topics, force=False):
    done = 0
    for i, t in enumerate(topics, 1):
        k = sample_topic(exp, t, force)
        done += bool(k)
        print(f'-- [{i}/{len(topics)}] {t.field}/{t.subfield}/{t.topic}: '
              f'{"wrote " + str(k) + " focal set(s)" if k else "up to date"}', flush=True)
    print(f'{exp.name}: focal sets written for {done} of {len(topics)} topics')

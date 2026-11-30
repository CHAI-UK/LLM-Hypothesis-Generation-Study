"""Untruncated-PCA ONS and the two distances, scored against held-out papers.

Per topic the real papers are split into three DISJOINT sets:

    excluded  every focal paper of the topic (the union of its focal sets)
    held-out  holdout_n papers drawn from the rest          default_rng(holdout_seed)
    PCA       pca_n papers drawn from what remains          default_rng(pca_seed)

A PCA is fit on the pca_n PCA papers and keeps EVERY direction they span,
pca_n - 1 (fewer only if some of them are exact duplicates). There is no top-k
cut. For a paper x, with mean = the PCA papers' mean:

    ONS(x) = ||(x - mean) outside the spanned directions||^2 / ||x - mean||^2

ONS is scored for every generated paper and for the held-out papers; neither
set was used to fit the PCA. Two distances are scored for the same papers:

    distance_to_seed_centroid   ||x - mean of ALL the topic's papers||
    distance_to_nearest_seed    distance to the closest of ALL the topic's
                                papers; for a held-out paper, zero distances
                                (itself and exact copies) are skipped

One draw per topic serves every cell and run, so all generated papers of a
topic are compared with the same held-out papers through the same PCA.

Small topics: when the non-excluded papers number fewer than holdout_n +
pca_n, the PCA still gets pca_n and the held-out set gets the remainder
(`holdout_short`). Held-out papers byte-identical to a PCA paper lie inside
the span by construction (ONS = 0) and are dropped before scoring
(`holdout_dup_of_pca`); `holdout_scored` papers remain.

Outputs, under <data_root>/<experiment>/ons/pca<N>/<F>/<S>/<T>/:
    baselines.json        the draw (every index used) and the held-out scores
    <cell>/<run>.json     the generated papers' scores
baselines.json is written last; a topic whose files all exist with the same
parameters is skipped unless --force.
"""
import json
import os
import pickle

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

ONS = 'ons'
SC = 'distance_to_seed_centroid'
NS = 'distance_to_nearest_seed'
METRICS = (ONS, SC, NS)


# --- the estimator ----------------------------------------------------------------

def project_and_residual(H, pca):
    Hc = H - pca.mean_
    coords = Hc @ pca.components_.T
    Hp = Hc - coords @ pca.components_
    return Hc, Hp


def ons_ratio(Hc, Hp):
    sq_total = (Hc ** 2).sum(axis=1)
    sq_perp = (Hp ** 2).sum(axis=1)
    return np.where(sq_total > 0, sq_perp / sq_total, 0.0)


def draw_sets(n_papers, excluded, holdout_n, pca_n, holdout_seed, pca_seed):
    """Excluded out, then held-out, then PCA; the three sets are disjoint.

    The two draws use separate generators, so changing pca_seed re-draws only
    the PCA papers. Returns (holdout_idx, pca_idx, holdout_short), sorted."""
    rest = np.setdiff1d(np.arange(n_papers), excluded)
    if rest.size < pca_n + 1:
        raise ValueError(f'{rest.size} non-excluded papers: too few for a '
                         f'{pca_n}-paper PCA plus any held-out paper')
    n_hold = min(holdout_n, rest.size - pca_n)
    holdout_idx = np.sort(np.random.default_rng(holdout_seed).choice(
        rest, size=n_hold, replace=False))
    rest = np.setdiff1d(rest, holdout_idx)
    pca_idx = np.sort(np.random.default_rng(pca_seed).choice(
        rest, size=pca_n, replace=False))
    return holdout_idx, pca_idx, bool(n_hold < holdout_n)


def fit_untruncated_pca(X):
    """PCA keeping every direction the papers span: min(n - 1, d), or the
    numerical rank if exact-duplicate papers make it lower (the directions past
    it have zero variance and would absorb arbitrary parts of every scored
    paper). svd_solver='full' is the exact LAPACK SVD, so the result does not
    depend on a random seed. Returns (pca, n_components, n_components_max)."""
    X = X.astype(np.float64)
    k_max = int(min(X.shape[0] - 1, X.shape[1]))
    pca = PCA(n_components=k_max, svd_solver='full')
    pca.fit(X)
    sv = pca.singular_values_
    tol = sv.max() * max(X.shape) * np.finfo(np.float64).eps
    k = int((sv > tol).sum())
    if k < k_max:
        pca = PCA(n_components=k, svd_solver='full')
        pca.fit(X)
    return pca, k, k_max


def distance_to_point(X, p):
    return np.linalg.norm(X - p, axis=1)


def nearest_distance(Q, X, exclude_copies, X64=None, x2=None, k=8, chunk=128):
    """Distance from each row of Q to its nearest row of X, equal to the
    minimum of scipy's cdist over all of X, but fast: one float64 BLAS product
    ranks the candidates (|x|^2 - 2 q.x) and the k best are re-measured with
    cdist, so the minimum is cdist's own number. With exclude_copies, zero
    distances are skipped; if all k candidates are zero-distance copies, k
    grows until a non-copy is found."""
    Q = np.asarray(Q, dtype=np.float32)
    if X64 is None:
        X64 = X.astype(np.float64)
    if x2 is None:
        x2 = np.einsum('ij,ij->i', X64, X64)
    n = X.shape[0]
    out = np.empty(Q.shape[0], dtype=np.float32)
    for s in range(0, Q.shape[0], chunk):
        q = Q[s:s + chunk]
        g = q.astype(np.float64) @ X64.T
        g *= -2.0
        g += x2
        kk = min(k, n)
        cand = np.argpartition(g, kk - 1, axis=1)[:, :kk]
        for i in range(q.shape[0]):
            k_i, c = kk, cand[i]
            while True:
                d = cdist(q[i:i + 1], X[c], metric='euclidean').astype(np.float32)[0]
                if exclude_copies:
                    d = np.where(d == 0.0, np.inf, d)
                if np.isfinite(d).any() or k_i >= n:
                    break
                k_i = min(4 * k_i, n)
                c = np.argpartition(g[i], k_i - 1)[:k_i]
            out[s + i] = d.min()
    return out


# --- one topic --------------------------------------------------------------------

def _write_json(path, obj):
    # Write-then-rename: a job killed mid-write leaves no truncated file.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _params(exp, pca_n):
    o = exp.ons
    return {'excluded_focal_sets': exp.focal_sets(),
            'holdout_n': int(o['holdout_n']), 'holdout_seed': int(o['holdout_seed']),
            'pca_n': int(pca_n), 'pca_seed': int(o['pca_seed'])}


def _load_focal_meta(exp, t):
    out = []
    for fs in exp.focal_sets():
        with open(exp.focal_path(t, fs)) as f:
            out.append((fs, json.load(f)['metadata']))
    return out


def _done(paths, base_path, params):
    if not (os.path.exists(base_path) and all(os.path.exists(p) for p in paths)):
        return False
    with open(base_path) as f:
        return json.load(f).get('params') == params


def score_topic(exp, t, runs, pca_ns, force=False, log=print):
    """Score one topic for every (cell, run) that has generated embeddings,
    once per PCA size in pca_ns. Returns the number of PCA sizes computed."""
    jobs = []   # (cell, run, embedding pkl)
    for cell in exp.cells():
        for run in runs:
            pkl = exp.embedding_path(run, t, cell)
            if os.path.exists(pkl):
                jobs.append((cell, run, pkl))
    if not jobs:
        log(f'  [skip] no generated embeddings')
        return 0

    def out_path(pca_n, cell, run):
        return os.path.join(exp.ons_topic_dir(t, pca_n), cell.name, f'{run}.json')

    todo = []
    for pca_n in pca_ns:
        base_path = os.path.join(exp.ons_topic_dir(t, pca_n), 'baselines.json')
        if not force and _done([out_path(pca_n, c, r) for c, r, _ in jobs],
                               base_path, _params(exp, pca_n)):
            log(f'  [skip] pca{pca_n}: outputs exist')
        else:
            todo.append(pca_n)
    if not todo:
        return 0

    focal_meta = _load_focal_meta(exp, t)
    excluded = np.unique(np.concatenate([
        np.asarray(m['focal_indices'], dtype=np.int64) for _, m in focal_meta]))
    X = exp.corpus.load_embeddings(t)
    n, dim = X.shape
    if excluded.max() >= n:
        raise ValueError(f'{t}: focal index {excluded.max()} out of range for '
                         f'{n} papers')
    for fs, m in focal_meta:
        if m.get('n_seed_total') is not None and int(m['n_seed_total']) != n:
            raise ValueError(f'{t}: {fs} says {m["n_seed_total"]} papers, the '
                             f'embeddings have {n}')

    # Shared by every PCA size: the topic in float64 for the nearest-paper
    # search, its centroid, and every generated paper's two distances.
    centroid = X.mean(axis=0)
    X64 = X.astype(np.float64)
    x2 = np.einsum('ij,ij->i', X64, X64)
    generated = []
    for cell, run, pkl in jobs:
        with open(pkl, 'rb') as f:
            rec = pickle.load(f)
        P = np.asarray(rec['embeddings'], dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != dim:
            raise ValueError(f'{t}: {pkl} has shape {P.shape}, expected (*, {dim})')
        P32 = np.asarray(rec['embeddings'], dtype=np.float32)
        generated.append((cell, run, P, list(rec['sample_idx']),
                          distance_to_point(P32, centroid),
                          nearest_distance(P32, X, False, X64, x2)))
    nearest_cache = {}   # held-out row -> nearest-paper distance (PCA-size independent)

    model_of = {r: exp.run_model_id(r) for r in runs}
    for pca_n in todo:
        o = exp.ons
        holdout_idx, pca_idx, short = draw_sets(
            n, excluded, o['holdout_n'], pca_n, o['holdout_seed'], o['pca_seed'])
        pca, k, k_max = fit_untruncated_pca(X[pca_idx])
        fit_rows = {r.tobytes() for r in X[pca_idx]}
        is_dup = np.array([r.tobytes() in fit_rows for r in X[holdout_idx]], dtype=bool)
        scored = holdout_idx[~is_dup]
        Hc, Hp = project_and_residual(X[scored].astype(np.float64), pca)
        base_ons = ons_ratio(Hc, Hp)
        base_sc = distance_to_point(X[scored], centroid)
        new = [i for i in scored if int(i) not in nearest_cache]
        if new:
            for i, d in zip(new, nearest_distance(X[new], X, True, X64, x2)):
                nearest_cache[int(i)] = d
        base_ns = np.array([nearest_cache[int(i)] for i in scored], dtype=np.float32)

        if short:
            log(f'  [flag] pca{pca_n}: {n} papers, held-out set is '
                f'{holdout_idx.size} (not {o["holdout_n"]})')
        if k < k_max:
            log(f'  [flag] pca{pca_n}: the PCA papers span {k} directions, not '
                f'{k_max} (duplicate embeddings)')
        if is_dup.any():
            log(f'  [flag] pca{pca_n}: dropped {int(is_dup.sum())} held-out '
                f'paper(s) identical to a PCA paper')

        meta = {'field': t.field, 'subfield': t.subfield, 'topic': t.topic,
                'n_papers': int(n), 'n_excluded': int(excluded.size),
                'pca_size': int(pca_idx.size), 'pca_seed': int(o['pca_seed']),
                'pca_n_components': int(k), 'pca_n_components_max': int(k_max),
                'holdout_size': int(holdout_idx.size), 'holdout_short': short,
                'holdout_dup_of_pca': int(is_dup.sum()),
                'holdout_scored': int(scored.size)}
        for cell, run, P, sample_idx, g_sc, g_ns in generated:
            Hc, Hp = project_and_residual(P, pca)
            g_ons = ons_ratio(Hc, Hp)
            per_paper = [{'sample_idx': int(sample_idx[i]), ONS: float(g_ons[i]),
                          SC: float(g_sc[i]), NS: float(g_ns[i])}
                         for i in range(P.shape[0])]
            _write_json(out_path(pca_n, cell, run), {
                'run': run, 'model': model_of[run], 'cell': cell.name, **cell.axis,
                'n_generated': int(P.shape[0]), **meta, 'per_paper': per_paper})
        _write_json(os.path.join(exp.ons_topic_dir(t, pca_n), 'baselines.json'), {
            **meta,
            'excluded_indices': [int(i) for i in excluded],
            'holdout_seed': int(o['holdout_seed']),
            'holdout_indices': [int(i) for i in holdout_idx],
            'holdout_dropped_indices': [int(i) for i in holdout_idx[is_dup]],
            'pca_indices': [int(i) for i in pca_idx],
            # aligned with holdout_indices minus holdout_dropped_indices
            ONS: [float(x) for x in base_ons],
            SC: [float(x) for x in base_sc],
            NS: [float(x) for x in base_ns],
            'params': _params(exp, pca_n)})
        log(f'  pca{pca_n}: {len(generated)} cell-run(s); held-out {scored.size}, '
            f'PCA {pca_idx.size} papers -> {k} directions')
    return len(todo)


def run(exp, runs=None, pca_ns=None, fields=None, subfields=None,
        limit_topics=None, force=False):
    runs = runs or list(exp.runs)
    pca_ns = pca_ns or [exp.ons['pca_n']]
    topics = exp.corpus.topics(fields, subfields)
    if limit_topics:
        by_sub = {}
        for t in topics:
            by_sub.setdefault((t.field, t.subfield), []).append(t)
        topics = [t for ts in by_sub.values() for t in ts[:limit_topics]]
    print(f'{exp.name}: {len(topics)} topics, runs {", ".join(runs)}, '
          f'PCA sizes {", ".join(map(str, pca_ns))}', flush=True)
    for i, t in enumerate(topics, 1):
        print(f'-- [{i}/{len(topics)}] {t.field}/{t.subfield}/{t.topic}', flush=True)
        score_topic(exp, t, runs, pca_ns, force)

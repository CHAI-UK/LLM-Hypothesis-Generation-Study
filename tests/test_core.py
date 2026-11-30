#!/usr/bin/env python3
"""Fast checks of the core computations on synthetic data (no data, no network).

    python tests/test_core.py        # or: python -m pytest tests/
"""
import os
import random
import sys

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.aggregate import cles, summarise                                    # noqa: E402
from src.llm import extract_json_array, valid_papers                          # noqa: E402
from src.ons import (draw_sets, fit_untruncated_pca, nearest_distance,       # noqa: E402
                     ons_ratio, project_and_residual)


def test_ons_inside_and_outside_the_span():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 768))
    pca, k, k_max = fit_untruncated_pca(X)
    assert k == k_max == 49
    inside = X.mean(0) + 0.3 * (X[3] - X.mean(0)) + 0.7 * (X[8] - X.mean(0))
    basis = pca.components_
    v = rng.normal(size=768)
    outside = pca.mean_ + (v - basis.T @ (basis @ v))     # orthogonal to every direction
    ons = ons_ratio(*project_and_residual(np.vstack([inside, outside]), pca))
    assert ons[0] < 1e-12 and abs(ons[1] - 1.0) < 1e-12


def test_untruncated_pca_drops_duplicate_directions():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 768))
    assert fit_untruncated_pca(X)[1] == 199
    X[10:13] = X[0]                                       # three exact duplicates
    pca, k, k_max = fit_untruncated_pca(X)
    assert (k, k_max) == (196, 199)


def test_draw_sets_disjoint_and_short_topics():
    excluded = np.arange(0, 100, 5)
    hold, pca_idx, short = draw_sets(5000, excluded, 1000, 200, 42, 42)
    assert len(hold) == 1000 and len(pca_idx) == 200 and not short
    assert not set(hold) & set(pca_idx)
    assert not (set(hold) | set(pca_idx)) & set(excluded)
    hold, pca_idx, short = draw_sets(800, excluded, 1000, 200, 42, 42)
    assert short and len(pca_idx) == 200 and len(hold) == 800 - 20 - 200
    # A new pca_seed redraws only the PCA papers.
    hold_b, pca_b, _ = draw_sets(5000, excluded, 1000, 200, 42, 7)
    hold_a, pca_a, _ = draw_sets(5000, excluded, 1000, 200, 42, 42)
    assert np.array_equal(hold_a, hold_b) and not np.array_equal(pca_a, pca_b)


def test_nearest_distance_matches_brute_force():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(3000, 64)).astype(np.float32)
    X[100:110] = X[5]                                     # one paper with ten copies
    Q = rng.normal(size=(300, 64)).astype(np.float32)
    assert np.array_equal(nearest_distance(Q, X, False),
                          cdist(Q, X).astype(np.float32).min(1))
    D = cdist(X[:400], X).astype(np.float32)
    D[D == 0] = np.inf                                    # skip itself and its copies
    assert np.array_equal(nearest_distance(X[:400], X, True), D.min(1))


def test_cles_and_summary():
    assert cles([2.0], [1.0]) == 1.0 and cles([1.0], [1.0]) == 0.5
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=50), rng.normal(size=1000)
    brute = np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None]))
    assert abs(cles(a, b) - brute) < 1e-12
    s = summarise([1.0, 2.0, 3.0], [2.0, 2.0, 4.0])
    assert s['ratio'] == 1.0 and s['n_generated'] == 3 and s['n_heldout'] == 3


def test_focal_sets_are_nested_and_reproducible():
    base = sorted(random.Random(42).sample(range(10000), 100))
    again = sorted(random.Random(42).sample(range(10000), 100))
    assert base == again and base[:20] == sorted(base[:20])


def test_json_salvage_from_a_truncated_answer():
    text = '```json\n[{"title": "A", "abstract": "x"}, {"title": "B", "abstract": "y"}, {"title": "C", "abs'
    items = extract_json_array(text)
    assert [p['title'] for p in valid_papers(items)] == ['A', 'B']


def test_quoted_key_is_cleaned_and_a_rejected_key_stops_the_run():
    import httpx
    import openai
    from src.llm import LLMClient
    os.environ['OPENROUTER_API_KEY'] = '"sk-or-v1-test"'
    client = LLMClient('gemini-3.1-flash-lite', 'openrouter')
    assert client.client.api_key == 'sk-or-v1-test'
    calls = []

    def reject(**kwargs):
        calls.append(1)
        request = httpx.Request('POST', 'https://openrouter.ai/api/v1/chat/completions')
        raise openai.AuthenticationError('Missing Authentication header',
                                         response=httpx.Response(401, request=request),
                                         body=None)
    client.client.chat.completions.create = reject
    try:
        client.chat([{'role': 'user', 'content': 'x'}], 0.8, 10)
        raise AssertionError('expected the run to stop')
    except SystemExit as e:
        assert 'OPENROUTER_API_KEY' in str(e) and len(calls) == 1   # no retries
    finally:
        del os.environ['OPENROUTER_API_KEY']


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_')]
    for name, fn in tests:
        fn()
        print(f'ok  {name}')
    print(f'{len(tests)} tests passed')

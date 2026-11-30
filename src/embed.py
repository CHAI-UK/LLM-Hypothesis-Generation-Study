"""SPECTER2 embeddings for corpus papers and generated papers.

One recipe for everything (configs/embedding.yaml): title.lower() + [SEP] +
abstract.lower(), truncated to max_length tokens, [CLS] vector of
allenai/specter2_base with the allenai/specter2 proximity adapter, float32.
Runs on a GPU when one is visible, otherwise on CPU.

    corpus:     <data_root>/corpus/<name>/embeddings/<F>/<S>/<T>.pkl
                {embeddings, titles, model, adapter, max_len}
    generated:  <data_root>/<experiment>/runs/<run>/embeddings/<F>/<S>/<T>/<cell>.pkl
                {embeddings, sample_idx, titles, model}
Existing files are kept unless force=True.
"""
import json
import logging
import os
import pickle
import time

import numpy as np

from . import config


def load_model():
    """-> (tokenizer, model, device, embedding config)."""
    import torch
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer
    cfg = config.embedding()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(cfg['base_model'], revision=cfg['base_revision'])
    model = AutoAdapterModel.from_pretrained(cfg['base_model'], revision=cfg['base_revision'])
    model.load_adapter(cfg['adapter'], source='hf', load_as='specter2', set_active=True,
                       version=cfg['adapter_revision'])
    model.to(device).eval()
    logging.info('SPECTER2 on %s', device)
    return tok, model, device, cfg


def paper_text(p, sep):
    return p['title'].lower() + sep + p['abstract'].lower()


def embed_texts(texts, tok, model, device, batch_size, max_length):
    import torch
    chunks, start = [], time.monotonic()
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], max_length=max_length, truncation=True,
                    padding=True, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model(**batch)[0][:, 0, :]
        chunks.append(out.detach().cpu().numpy().astype(np.float32))
        del batch, out
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        done = min(i + batch_size, len(texts))
        if done == len(texts) or done % (batch_size * 10) == 0:
            logging.info('embedded %d/%d (%.0fs)', done, len(texts), time.monotonic() - start)
    return np.concatenate(chunks, axis=0)


def _save(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(record, f)
    os.replace(tmp, path)


def embed_corpus(corpus, topics, force=False, model=None, batch_size=None):
    tok, mdl, device, cfg = model or load_model()
    batch_size = batch_size or cfg['batch_size_corpus']
    for i, t in enumerate(topics, 1):
        out = corpus.embeddings_path(t)
        if os.path.exists(out) and not force:
            print(f'-- [{i}/{len(topics)}] {t.field}/{t.subfield}/{t.topic}: exists', flush=True)
            continue
        papers, _ = corpus.load(t)
        print(f'-- [{i}/{len(topics)}] {t.field}/{t.subfield}/{t.topic}: '
              f'{len(papers)} papers', flush=True)
        emb = embed_texts([paper_text(p, tok.sep_token) for p in papers], tok, mdl,
                          device, batch_size, cfg['max_length'])
        _save(out, {'embeddings': emb, 'titles': [p['title'] for p in papers],
                    'model': cfg['base_model'], 'adapter': cfg['adapter'],
                    'max_len': cfg['max_length']})


def load_generated(path):
    """A JSON Lines file of generated papers, sorted by sample_idx."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda r: r['sample_idx'])


def embed_generated(exp, runs, topics, force=False, model=None, batch_size=None):
    loaded = model
    for run in runs:
        model_id = exp.run_model_id(run)
        for t in topics:
            for cell in exp.cells():
                src = exp.generated_path(run, t, cell)
                out = exp.embedding_path(run, t, cell)
                if not os.path.exists(src) or (os.path.exists(out) and not force):
                    continue
                papers = load_generated(src)
                if not papers:
                    continue
                loaded = loaded or load_model()
                tok, mdl, device, cfg = loaded
                emb = embed_texts([paper_text(p, tok.sep_token) for p in papers], tok,
                                  mdl, device, batch_size or cfg['batch_size_generated'],
                                  cfg['max_length'])
                _save(out, {'embeddings': emb,
                            'sample_idx': [p['sample_idx'] for p in papers],
                            'titles': [p['title'] for p in papers], 'model': model_id})
                print(f'  {run} {t.field}/{t.subfield}/{t.topic} {cell.name}: '
                      f'{len(papers)} papers', flush=True)

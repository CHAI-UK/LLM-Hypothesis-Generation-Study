"""A corpus of real papers: its topics, their papers and their embeddings.

A topic is addressed by three path parts, (field, subfield, topic):
    openalex_10k   topic = OpenAlex topic id, e.g. ('Chemistry', 'Analytical_Chemistry', 'T10640')
    openalex_full  topic = slugified display name, e.g. (..., 'Arctic_and_Antarctic_ice_dynamics')

Paper i of a topic is row i of its embedding matrix, and focal indices point
into the same order. For openalex_10k that order is the stored papers with any
empty title or abstract dropped; for openalex_full it is the stored rows.
"""
import glob
import json
import os
import pickle
from collections import namedtuple

import numpy as np

from . import config

Topic = namedtuple('Topic', 'field subfield topic')


class Corpus:
    def __init__(self, name_or_path, data_root=None):
        self.cfg = config.corpus(name_or_path)
        self.name = self.cfg['name']
        self.format = self.cfg['format']                     # 'json' | 'jsonl'
        self.drop_empty = bool(self.cfg.get('drop_empty_title_or_abstract'))
        root = data_root or config.paths()['data_root']
        self.root = os.path.join(root, 'corpus', self.name)

    # --- paths ------------------------------------------------------------------
    def papers_path(self, t):
        return os.path.join(self.root, 'papers', t.field, t.subfield,
                            f'{t.topic}.{self.format}')

    def embeddings_path(self, t):
        return os.path.join(self.root, 'embeddings', t.field, t.subfield,
                            f'{t.topic}.pkl')

    # --- topics -----------------------------------------------------------------
    def topics(self, fields=None, subfields=None):
        """Every topic, sorted by (field, subfield, topic). A corpus config with
        a `topics` list defines its topics; otherwise they are the paper files
        present on disk."""
        if self.cfg.get('topics'):
            out = [Topic(t['field'], t['subfield'], t['topic_id'])
                   for t in self.cfg['topics']]
        else:
            pat = os.path.join(self.root, 'papers', '*', '*', f'*.{self.format}')
            out = [Topic(*os.path.relpath(p, os.path.join(self.root, 'papers'))
                         [:-len(self.format) - 1].split(os.sep))
                   for p in glob.glob(pat)]
        out = [t for t in out
               if (not fields or t.field in fields)
               and (not subfields or t.subfield in subfields)]
        return sorted(out)

    # --- papers -----------------------------------------------------------------
    def load(self, t):
        """-> (papers, topic_display_name). Each paper is {'title', 'abstract'},
        in the corpus's index order (see the module docstring)."""
        path = self.papers_path(t)
        if self.format == 'json':
            with open(path) as f:
                data = json.load(f)
            rows = data['papers']
            display = data.get('metadata', {}).get('topic_display_name', t.topic)
        else:
            with open(path) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            meta = path[:-len('.jsonl')] + '.metadata.json'
            display = t.topic
            if os.path.exists(meta):
                with open(meta) as f:
                    display = json.load(f).get('topic_display_name', t.topic)
        if self.drop_empty:
            papers = []
            for p in rows:
                title = (p.get('title') or '').strip()
                abstract = (p.get('abstract') or '').strip()
                if title and abstract:
                    papers.append({'title': title, 'abstract': abstract})
        else:
            papers = [{'title': p.get('title') or '', 'abstract': p.get('abstract') or ''}
                      for p in rows]
        return papers, display

    def load_embeddings(self, t):
        """The topic's embedding matrix, float32, one row per paper."""
        with open(self.embeddings_path(t), 'rb') as f:
            rec = pickle.load(f)
        return np.asarray(rec['embeddings'], dtype=np.float32)

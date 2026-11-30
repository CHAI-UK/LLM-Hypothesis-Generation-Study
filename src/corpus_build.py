"""Build a topic corpus from a local copy of the OpenAlex works snapshot.

The snapshot must be split by primary topic (README, "Corpora"):
    <snapshot>/manifest.json            {"format": "parquet", "entity": "works",
                                         "layout": "primary_topic", "date": ..., ...}
    <snapshot>/topics.json              {"topics": [{"id": "https://openalex.org/T...", ...}]}
    <snapshot>/data/topic_id=<T>/*.parquet

For each topic of the corpus config, the works passing the filters
(publication date, type, language, an abstract) are ordered by DuckDB's
hash(id || ':' || seed); the first count * oversample_factor are read, and the
first `count` that parse cleanly (title, abstract, English, no markup dump) are
written to <data_root>/corpus/<name>/papers/<F>/<S>/<T>.json.
"""
import html
import json
import logging
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path

from .llm import write_json

LATEX_DOCUMENT_PATTERNS = ('\\documentclass', '\\begin{document}', '\\end{document}',
                           '\\usepackage', '\\newtheorem', '\\pagestyle', '\\fancyhead',
                           '\\fancyfoot')
PARQUET_COLUMNS = {'title': ['display_name'], 'abstract': ['abstract_inverted_index'],
                   'publication_date': ['publication_date'],
                   'publication_venue': ['primary_location', 'locations']}


# --- parsing one work -----------------------------------------------------------------

def reconstruct_abstract(inverted_index):
    if not isinstance(inverted_index, dict) or not inverted_index:
        return None
    max_position = -1
    for positions in inverted_index.values():
        if not isinstance(positions, list):
            return None
        for position in positions:
            if not isinstance(position, int) or position < 0:
                return None
            max_position = max(max_position, position)
    if max_position < 0:
        return None
    words = [None] * (max_position + 1)
    for word, positions in inverted_index.items():
        if not isinstance(word, str):
            return None
        for position in positions:
            words[position] = word
    if any(word is None for word in words):
        return None
    return ' '.join(word for word in words if word is not None)


def _contains_cjk_text(text):
    return any('぀' <= c <= 'ヿ' or '㐀' <= c <= '䶿'
               or '一' <= c <= '鿿' or '가' <= c <= '힯' for c in text)


def _is_latin_letter(c):
    return ('A' <= c <= 'Z' or 'a' <= c <= 'z' or 'À' <= c <= 'ɏ'
            or 'Ḁ' <= c <= 'ỿ')


def looks_like_english(text):
    if _contains_cjk_text(text):
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return len([c for c in letters if _is_latin_letter(c)]) / len(letters) >= 0.85


def looks_like_clean_abstract(text):
    lower = html.unescape(text).lower()
    if any(p in lower for p in LATEX_DOCUMENT_PATTERNS):
        return False
    if lower.count('<br>') > 5:
        return False
    if len(re.findall(r'<[a-z][^>]*>', lower)) > 5:
        return False
    if len(re.findall(r'\\[a-zA-Z]+', text)) > 12:
        return False
    return True


def clean_text(text):
    cleaned = html.unescape(text)
    cleaned = re.sub(r'<br\s*/?>', ' ', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'</?(?:div|span|p|section|article)[^>]*>', ' ', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'</?[a-z][^>]*>', ' ', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip()


def _location_venue(location):
    source = location.get('source')
    if isinstance(source, dict):
        name = source.get('display_name')
        if isinstance(name, str) and name.strip():
            return clean_text(name)
    raw = location.get('raw_source_name')
    if isinstance(raw, str) and raw.strip():
        return clean_text(raw)
    return None


def publication_venue(work):
    primary = work.get('primary_location')
    if isinstance(primary, dict):
        venue = _location_venue(primary)
        if venue:
            return venue
    locations = work.get('locations')
    if isinstance(locations, list):
        for loc in locations:
            if isinstance(loc, dict):
                venue = _location_venue(loc)
                if venue:
                    return venue
    return None


def parse_paper(work, b):
    """-> (paper or None, skip reasons). `b` is the corpus config's `build`."""
    fields, required = b['fields'], b['required_fields']
    parsed, skip = {}, []
    if 'title' in fields:
        title = work.get('display_name')
        if isinstance(title, str) and title.strip():
            parsed['title'] = clean_text(title)
        elif 'title' in required:
            skip.append('missing_title')
    if 'abstract' in fields:
        abstract = reconstruct_abstract(work.get('abstract_inverted_index'))
        if abstract:
            parsed['abstract'] = clean_text(abstract)
        elif 'abstract' in required:
            skip.append('missing_abstract')
    if 'publication_date' in fields:
        pd_ = work.get('publication_date')
        if isinstance(pd_, str) and pd_.strip():
            parsed['publication_date'] = pd_
        elif 'publication_date' in required:
            skip.append('missing_publication_date')
        else:
            parsed['publication_date'] = None
    if 'publication_venue' in fields:
        venue = publication_venue(work)
        if venue:
            parsed['publication_venue'] = venue
        elif 'publication_venue' in required:
            skip.append('missing_publication_venue')
        else:
            parsed['publication_venue'] = None
    if b['require_english_text'] and b['language'] == 'en':
        for k in ('title', 'abstract'):
            v = parsed.get(k)
            if isinstance(v, str) and not looks_like_english(v):
                skip.append(f'non_english_{k}')
    if b['require_clean_text']:
        a = parsed.get('abstract')
        if isinstance(a, str) and not looks_like_clean_abstract(a):
            skip.append('unclean_abstract')
    return (None, skip) if skip else (parsed, [])


def decode_snapshot_work(row):
    """Snapshot scalars -> API-shaped values (abstract index as a dict, date as text)."""
    work = dict(row)
    inverted = work.get('abstract_inverted_index')
    if isinstance(inverted, str):
        try:
            inverted = json.loads(inverted)
        except json.JSONDecodeError:
            return None, 'malformed_abstract_json'
        if not isinstance(inverted, dict):
            return None, 'malformed_abstract_json'
        work['abstract_inverted_index'] = inverted
    d = work.get('publication_date')
    if isinstance(d, (date, datetime)):
        work['publication_date'] = (d.date() if isinstance(d, datetime) else d).isoformat()
    return work, None


# --- the snapshot ---------------------------------------------------------------------

def open_snapshot(path):
    """-> (snapshot dir, manifest, set of topic ids in topics.json)."""
    path = Path(path).expanduser().resolve()
    manifest = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('format') != 'parquet' or manifest.get('entity') != 'works':
        raise ValueError(f'{path}/manifest.json does not describe works in Parquet format')
    if manifest.get('layout') != 'primary_topic':
        raise ValueError(f'{path} is not split by primary topic (manifest layout '
                         f'{manifest.get("layout")!r}); see README, "Corpora"')
    topics = json.loads((path / 'topics.json').read_text(encoding='utf-8')).get('topics') or []
    return path, manifest, {t['id'] for t in topics if isinstance(t, dict) and 'id' in t}


def _query(b):
    columns = ['id', 'primary_topic']
    for f in b['fields']:
        columns += PARQUET_COLUMNS[f]
    columns = list(dict.fromkeys(columns))
    select = ['CAST(publication_date AS VARCHAR) AS publication_date'
              if c == 'publication_date' else c for c in columns]
    select.append('COUNT(*) OVER () AS total_matching_snapshot_count')
    filters = ['publication_date >= CAST(? AS DATE)', '"type" = ?', 'language = ?',
               'abstract_inverted_index IS NOT NULL', 'id IS NOT NULL']
    params = [b['from_publication_date'], b['work_type'], b['language']]
    if b['to_publication_date']:
        filters.insert(1, 'publication_date <= CAST(? AS DATE)')
        params.insert(1, b['to_publication_date'])
    sql = f"""
        SELECT {', '.join(select)}
        FROM read_parquet(?, hive_partitioning = false)
        WHERE {' AND '.join(filters)}
        ORDER BY hash(id || ':' || CAST(? AS VARCHAR)), id
        LIMIT ?
    """
    return sql, params


def fetch_topic(snapshot, manifest, b, topic, out_path):
    """Fetch one topic (an entry of the corpus config's `topics`)."""
    import duckdb
    tid = topic['topic_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', tid):
        raise ValueError(f'unsafe topic id {tid!r}')
    part = snapshot / 'data' / f'topic_id={tid}'
    if not next(part.glob('*.parquet'), None):
        raise FileNotFoundError(f'no Parquet files in {part}')
    count = b['count']
    sample_size = max(count, count * b['oversample_factor'])
    sql, params = _query(b)
    papers, skipped, reasons, seen, total = [], 0, {}, 0, None
    con = duckdb.connect(database=':memory:')
    try:
        res = con.execute(sql, [str(part / '*.parquet'), *params, topic['seed'], sample_size])
        cols = [d[0] for d in res.description]
        while len(papers) < count:
            batch = res.fetchmany(10_000)
            if not batch:
                break
            for values in batch:
                row = dict(zip(cols, values))
                if total is None:
                    total = row.get('total_matching_snapshot_count')
                row.pop('total_matching_snapshot_count', None)
                seen += 1
                work, err = decode_snapshot_work(row)
                if work is None:
                    skipped += 1
                    reasons[err] = reasons.get(err, 0) + 1
                    continue
                paper, why = parse_paper(work, b)
                if paper is None:
                    skipped += 1
                    for w in why:
                        reasons[w] = reasons.get(w, 0) + 1
                    continue
                papers.append(paper)
                if len(papers) >= count:
                    break
    finally:
        con.close()
    write_json(out_path, {
        'metadata': {
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'source': 'OpenAlex snapshot',
            'snapshot_manifest_date': manifest.get('date'),
            'topic_id': f'https://openalex.org/{tid}',
            'topic_display_name': topic['topic'],
            'subfield_id': f'https://openalex.org/subfields/{topic["subfield_id"]}',
            'subfield_display_name': topic['subfield_name'],
            'filters': {'from_publication_date': b['from_publication_date'],
                        'to_publication_date': b['to_publication_date'],
                        'type': b['work_type'], 'language': b['language'],
                        'has_abstract': True},
            'requested': count, 'sample_size': sample_size,
            'sample_seed': topic['seed'], 'written': len(papers),
            'sampled_seen': seen, 'skipped': skipped, 'skip_reasons': reasons,
            'total_matching_snapshot_count': total},
        'papers': papers}, indent=2, ensure_ascii=False)
    return len(papers), seen, skipped, total


def build(corpus, snapshot_path, fields=None, force=False):
    cfg = corpus.cfg
    if not cfg.get('build'):
        raise SystemExit(f'corpus {corpus.name} has no build settings in its config')
    b = cfg['build']
    snapshot, manifest, known = open_snapshot(snapshot_path)
    if str(manifest.get('date')) != str(b.get('snapshot_date')):
        logging.warning('snapshot date %s differs from the configured %s: the corpus '
                        'will differ from the published one', manifest.get('date'),
                        b.get('snapshot_date'))
    topics = [t for t in cfg['topics'] if not fields or t['field'] in fields]
    for i, topic in enumerate(topics, 1):
        from .corpus import Topic
        t = Topic(topic['field'], topic['subfield'], topic['topic_id'])
        out = corpus.papers_path(t)
        label = f'[{i}/{len(topics)}] {t.field}/{t.subfield}/{t.topic}'
        if os.path.exists(out) and not force:
            print(f'-- {label}: exists', flush=True)
            continue
        if f'https://openalex.org/{t.topic}' not in known:
            raise ValueError(f'{t.topic} is not in {snapshot}/topics.json')
        n, seen, skipped, total = fetch_topic(snapshot, manifest, b, topic, out)
        print(f'-- {label}: {n} papers (read {seen}, skipped {skipped}, '
              f'{total} matching in the snapshot)', flush=True)

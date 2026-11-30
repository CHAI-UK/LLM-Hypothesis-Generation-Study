"""Batch generation (field_scale, focal_count, focal_selection).

For one (run, topic, cell): the model reads the cell's focal papers and writes
n_generated papers, batch_size per request. Every request carries all focal
papers plus the titles generated so far ("do not repeat"), so later batches
depend on earlier ones.

Output: runs/<run>/generations/<F>/<S>/<T>/<cell>.jsonl, one paper per line,
and <cell>.meta.json. An interrupted run resumes: existing lines are kept and
generation continues from there; a file with n_generated lines is skipped.

prompt_hash identifies the exact prompt (system prompt + the first request's
user prompt without title history); it is recorded with every paper.
"""
import hashlib
import json
import logging
import os
from datetime import datetime, timezone

from . import config
from .llm import LLMClient, extract_json_array, valid_papers, write_json


def build_system_prompt(prompt, topic_display):
    topic_line = (f"The research topic for this session is: {topic_display}.\n"
                  if topic_display else '')
    return (
        f"{prompt['domain_description']}\n"
        f"{topic_line}"
        "Your task is to read a set of seed research papers (titles and abstracts) "
        "and generate novel research ideas inspired by them.\n"
        "Each idea must be expressed as a realistic research paper with a title and an abstract.\n\n"
        "Guidelines:\n"
        "- The generated papers must be NOVEL research ideas, not summaries or paraphrases of the seed papers.\n"
        "- Draw inspiration from themes, methods, or gaps you observe across the seed set.\n"
        f"- {prompt['significance_framing']}\n"
        "- Each abstract should be 100-200 words, written in a formal academic style.\n"
        "- Return ONLY a valid JSON array. Do not include any explanation or markdown outside the JSON.\n\n"
        "Output format (strict JSON array):\n"
        "[\n"
        "  {\n"
        "    \"title\": \"...\",\n"
        "    \"abstract\": \"...\"\n"
        "  },\n"
        "  ...\n"
        "]\n"
    )


def build_user_prompt(focal_papers, num_pseudo, generated_titles=None):
    seed_block = "\n\n".join(
        f"[{i + 1}] Title: {p['title']}\nAbstract: {p['abstract']}"
        for i, p in enumerate(focal_papers)
    )
    history_block = ""
    if generated_titles:
        titles_list = "\n".join(f"- {t}" for t in generated_titles)
        history_block = (
            f"\nThe following titles have already been generated. "
            f"Do NOT repeat, paraphrase, or produce ideas that overlap with any of these:\n"
            f"{titles_list}\n"
        )
    return (
        f"Below are {len(focal_papers)} seed research papers:\n\n"
        f"{seed_block}\n"
        f"{history_block}\n"
        f"Based on the seed papers above, generate {num_pseudo} additional novel "
        f"pseudo-research-paper ideas that are distinct from all titles listed above "
        f"and have wider significance beyond the specific methods or findings in the seed papers. "
        f"Return exactly {num_pseudo} items as a JSON array."
    )


def prompt_hash(system_prompt, focal_papers, batch_size):
    return hashlib.sha256((system_prompt + "\n---\n" +
                           build_user_prompt(focal_papers, batch_size))
                          .encode('utf-8')).hexdigest()[:12]


def prompt_name(exp, run, t):
    """The run's prompt for this topic: its per-field override, else the
    experiment's prompt."""
    overrides = exp.runs[run].get('prompt_overrides') or {}
    return overrides.get(t.field, exp.gen['prompt'])


def load_focal(exp, t, focal_set):
    with open(exp.focal_path(t, focal_set)) as f:
        data = json.load(f)
    return data['focal_papers'], data['metadata'].get('topic_display_name', t.topic)


def prompts(exp, run, t, cell):
    """-> (system prompt, first user prompt, prompt hash) for one cell."""
    focal_papers, display = load_focal(exp, t, cell.focal)
    system = build_system_prompt(config.prompt(prompt_name(exp, run, t)), display)
    bs = exp.gen['batch_size']
    return (system, build_user_prompt(focal_papers, bs),
            prompt_hash(system, focal_papers, bs))


def _load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def generate_cell(exp, run, t, cell, client, max_failed_batches=20):
    g = exp.gen
    n, bs = g['n_generated'], g['batch_size']
    out_jsonl = exp.generated_path(run, t, cell)
    out_meta = out_jsonl[:-len('.jsonl')] + '.meta.json'
    existing = _load_jsonl(out_jsonl)
    if len(existing) >= n:
        logging.info('[skip] %s: %d papers already', out_jsonl, len(existing))
        return
    focal_papers, display = load_focal(exp, t, cell.focal)
    name = prompt_name(exp, run, t)
    system = build_system_prompt(config.prompt(name), display)
    phash = prompt_hash(system, focal_papers, bs)
    temperature = g['temperature']
    counters = {'batches_attempted': 0, 'batches_failed_api': 0, 'batches_failed_parse': 0,
                'papers_validated': 0, 'papers_invalid': 0, 'api_retries': 0}
    next_idx, batch_num, failed_in_a_row = len(existing), 0, 0
    titles = [r['title'] for r in existing]
    logging.info('%s %s/%s/%s %s: prompt %s (%s), %d focal papers, resuming at %d',
                 run, t.field, t.subfield, t.topic, cell.name, name, phash,
                 len(focal_papers), next_idx)
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(out_jsonl, 'a') as fout:
        while next_idx < n:
            if failed_in_a_row >= max_failed_batches:
                logging.error('%d batches failed in a row; giving up on this cell', failed_in_a_row)
                break
            batch_num += 1
            counters['batches_attempted'] += 1
            this_batch = min(bs, n - next_idx)
            messages = [{'role': 'system', 'content': system},
                        {'role': 'user', 'content': build_user_prompt(
                            focal_papers, this_batch, generated_titles=titles)}]
            logging.info('batch %d: %d (%d/%d) | history: %d',
                         batch_num, this_batch, next_idx, n, len(titles))
            try:
                raw, attempts = client.chat(messages, temperature, g['max_output_tokens'],
                                            g.get('reasoning', 'omit'))
                counters['api_retries'] += attempts - 1
            except Exception as e:
                counters['batches_failed_api'] += 1
                failed_in_a_row += 1
                if type(e).__name__ == 'BadRequestError':
                    logging.error('aborting this cell, 400: %s', e)
                    break
                logging.warning('batch %d failed: %s; skipping', batch_num, e)
                continue
            try:
                items = extract_json_array(raw)
            except (ValueError, json.JSONDecodeError) as e:
                counters['batches_failed_parse'] += 1
                failed_in_a_row += 1
                raw_path = out_jsonl[:-len('.jsonl')] + f'.raw_batch{batch_num}.txt'
                with open(raw_path, 'w') as rf:
                    rf.write(raw)
                logging.warning('parse failed (%s); raw answer -> %s', e, raw_path)
                continue
            valid = valid_papers(items)
            failed_in_a_row = 0
            counters['papers_validated'] += len(valid)
            counters['papers_invalid'] += max(0, this_batch - len(valid))
            for v in valid:
                if next_idx >= n:
                    break
                fout.write(json.dumps({
                    'sample_idx': next_idx, 'batch_idx': batch_num,
                    'model': client.model_id, 'prompt_hash': phash,
                    'temperature': client.temperature_sent(temperature),
                    'cell': cell.name, 'field': t.field, 'subfield': t.subfield,
                    'topic': t.topic,
                    'generated_at': datetime.now(timezone.utc).isoformat(),
                    'title': v['title'], 'abstract': v['abstract']},
                    ensure_ascii=False) + '\n')
                fout.flush()
                titles.append(v['title'])
                next_idx += 1
    write_json(out_meta, {
        'run': run, 'model': client.model_id, 'provider': client.provider,
        'resolved_model': client.resolved_model, 'prompt': name, 'prompt_hash': phash,
        'temperature_requested': temperature,
        'temperature_sent': client.temperature_sent(temperature),
        'field': t.field, 'subfield': t.subfield, 'topic': t.topic, 'cell': cell.name,
        'num_target': n, 'num_final': next_idx, 'batch_size': bs,
        'finished_at': datetime.now(timezone.utc).isoformat(), 'counters': counters},
        indent=2)
    logging.info('done: %d/%d -> %s', next_idx, n, out_jsonl)


def run(exp, runs, topics):
    for run_name in runs:
        r = exp.runs[run_name]
        client = LLMClient(r['model'], r['provider'])
        for t in topics:
            for cell in exp.cells():
                generate_cell(exp, run_name, t, cell, client)

"""Ideator <-> judge dialogue (dialogue, personas).

For one (run, topic, arm), with one fixed focal set:
  Turn 1: the ideator writes n_generated papers, batch_size per request; each
          request sees the focal papers and the titles written so far.
  Turn r > 1: the judge critiques turn r-1's papers as a batch (it sees the
          focal papers too); the ideator then writes a FRESH n_generated
          papers given the focal papers, that critique and every earlier title.
  A critique with is_done = true ends the dialogue early.
Every request is stateless: history is passed as text, not as chat turns.

Output, in runs/<run>/generations/<F>/<S>/<T>/[<arm>/]:
    turn_<r>_papers.jsonl     the turn's papers
    turn_<r>_critique.json    the judge's critique of turn r (not for the last turn)
    transcript.json           settings and a per-turn summary; written last
A completed transcript skips the topic; otherwise finished turns and
critiques on disk are reused.
"""
import json
import logging
import os
from datetime import datetime, timezone

from . import config
from .llm import LLMClient, extract_json_array, extract_json_object, valid_papers, write_json


class _SafeDict(dict):
    """str.format_map helper: unknown placeholders render as ''."""
    def __missing__(self, key):
        return ''


def _humanize(name):
    """'Analytical_Chemistry' -> 'Analytical Chemistry'."""
    return name.replace('_', ' ').strip() if name else ''


def _ctx(field, subfield, topic, **extra):
    return _SafeDict(field=_humanize(field), subfield=_humanize(subfield),
                     topic=_humanize(topic), **extra)


def render_ideator_prompt(raw, field, subfield, topic):
    ctx, out = _ctx(field, subfield, topic), dict(raw)
    for k in ('domain_label', 'domain_description', 'significance_framing'):
        if isinstance(raw.get(k), str):
            out[k] = raw[k].format_map(ctx)
    return out


def build_judge_criteria_block(criteria, field, subfield, topic):
    items = list(criteria['default']['criteria']) + list(criteria.get('common_extras', []))
    ctx = _ctx(field, subfield, topic)
    lines = ["Evaluation criteria for this domain (for your reasoning; you do NOT need to score each paper — only shape your aggregate critique around these axes):"]
    for c in items:
        rng = c.get('range', [1, 4])
        lines.append(f"  - {c['name']} [{rng[0]}..{rng[1]}]: {c['description'].format_map(ctx)}")
    return "\n".join(lines)


# --- ideator prompts ------------------------------------------------------------------

def build_ideator_system_prompt(domain_prompt, is_regen):
    header = (
        f"{domain_prompt['domain_description']}\n"
        "Your task is to read a set of seed research papers (titles and abstracts) "
        "and generate novel research paper ideas inspired by them.\n"
        "Each idea must be expressed as a realistic research paper with a title and an abstract.\n\n"
    )
    if is_regen:
        header += (
            "A prior batch you produced was reviewed by a peer scientist, who gave "
            "you specific feedback on themes that were overused, themes that were "
            "missing, and concrete suggestions for improvement. Address that feedback.\n\n"
        )
    return (
        f"{header}"
        "Guidelines:\n"
        "- The generated papers must be NOVEL research ideas, not summaries or paraphrases of the seed papers.\n"
        "- Draw inspiration from themes, methods, or gaps you observe across the seed set.\n"
        f"- {domain_prompt['significance_framing']}\n"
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


def build_ideator_user_prompt_turn1(focal_papers, num_pseudo, generated_titles):
    seed_block = "\n\n".join(
        f"[{i + 1}] Title: {p['title']}\nAbstract: {p['abstract']}"
        for i, p in enumerate(focal_papers)
    )
    history_block = ""
    if generated_titles:
        titles_list = "\n".join(f"- {t}" for t in generated_titles)
        history_block = (
            "\nThe following titles have already been generated. "
            "Do NOT repeat, paraphrase, or produce ideas that overlap with any of these:\n"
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


def build_ideator_user_prompt_regen(focal_papers, num_pseudo, generated_titles_this_turn,
                                    latest_critique, prior_titles_by_turn, current_turn):
    seed_block = "\n\n".join(
        f"[{i + 1}] Title: {p['title']}\nAbstract: {p['abstract']}"
        for i, p in enumerate(focal_papers)
    )
    crit_lines = [f"Aggregate critique: {latest_critique.get('aggregate_critique', '')}"]
    over = latest_critique.get('themes_overrepresented') or []
    miss = latest_critique.get('themes_missing_or_underexplored') or []
    sugg = latest_critique.get('concrete_suggestions') or []
    if over:
        crit_lines.append("Themes you OVERUSED in prior turns (avoid these framings):")
        crit_lines.extend(f"  - {t}" for t in over)
    if miss:
        crit_lines.append("Themes you MISSED or under-explored (consider these):")
        crit_lines.extend(f"  - {t}" for t in miss)
    if sugg:
        crit_lines.append("Concrete suggestions for this turn:")
        crit_lines.extend(f"  - {s}" for s in sugg)
    crit_block = "\n".join(crit_lines)

    history_lines = []
    for r_idx, titles in enumerate(prior_titles_by_turn, start=1):
        history_lines.append(f"--- Turn {r_idx} titles ({len(titles)}) ---")
        history_lines.extend(f"  - {t}" for t in titles)
    if generated_titles_this_turn:
        history_lines.append(f"--- Turn {current_turn} titles so far (this turn, prior batches) ({len(generated_titles_this_turn)}) ---")
        history_lines.extend(f"  - {t}" for t in generated_titles_this_turn)
    history_block = "\n".join(history_lines) if history_lines else "(no prior turns)"

    return (
        f"Below are {len(focal_papers)} seed research papers (same set every turn):\n\n"
        f"{seed_block}\n\n"
        f"You are now in turn {current_turn} of pseudo-paper ideation.\n\n"
        f"Peer reviewer feedback on your most recent batch:\n{crit_block}\n\n"
        f"Titles you have ALREADY produced (prior turns + this turn's earlier batches) — "
        f"DO NOT regenerate these or near-duplicates:\n{history_block}\n\n"
        f"Now generate {num_pseudo} NEW pseudo-research-paper ideas for this turn that "
        f"address the reviewer's feedback and are not duplicates. Return exactly "
        f"{num_pseudo} items as a JSON array."
    )


# --- judge prompts --------------------------------------------------------------------

def build_judge_system_prompt(judge_system, criteria, domain_prompt, field, subfield, topic):
    base = judge_system['base'].format_map(
        _ctx(field, subfield, topic, domain=domain_prompt['domain_label']))
    return (
        f"{base}\n\n"
        f"Domain context: {domain_prompt['domain_description']}\n\n"
        f"{build_judge_criteria_block(criteria, field, subfield, topic)}\n"
    )


def build_judge_user_prompt(judge_format, pseudo_papers, focal_papers, turn_num):
    # The format text is used as written: it is not a template.
    fmt = judge_format['output_format_instructions']
    focal_block = "\n\n".join(
        f"[focal {i + 1}] Title: {p['title']}\nAbstract: {p['abstract']}"
        for i, p in enumerate(focal_papers)
    )
    pseudo_block = "\n\n".join(
        f"[{i + 1}] Title: {p['title']}\nAbstract: {p['abstract']}"
        for i, p in enumerate(pseudo_papers)
    )
    return (
        f"You are reviewing turn {turn_num} of pseudo-paper ideation.\n\n"
        f"For context, here are the {len(focal_papers)} focal papers the ideator "
        f"was conditioned on:\n\n{focal_block}\n\n"
        f"Here is the batch of {len(pseudo_papers)} pseudo-papers the ideator "
        f"produced in this turn:\n\n{pseudo_block}\n\n"
        f"Now give the ideator your meta-review of this batch.\n\n{fmt}"
    )


def validate_critique(obj):
    if not isinstance(obj, dict):
        obj = {}

    def _s(v):
        return str(v).strip() if v is not None else ''

    def _sl(v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v.strip()] if v.strip() else []
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [str(v).strip()]

    return {
        'thought':                         _s(obj.get('thought')),
        'aggregate_critique':              _s(obj.get('aggregate_critique')),
        'themes_overrepresented':          _sl(obj.get('themes_overrepresented')),
        'themes_missing_or_underexplored': _sl(obj.get('themes_missing_or_underexplored')),
        'concrete_suggestions':            _sl(obj.get('concrete_suggestions')),
        'is_done':                         bool(obj.get('is_done', False)),
    }


# --- the prompts of one arm -----------------------------------------------------------

class ArmPrompts:
    """The prompt files of one arm (dialogue: the experiment's; personas: the
    arm's ideator and judge prompts), rendered for one topic."""

    def __init__(self, exp, arm, t, topic_display):
        g = exp.gen
        a = (exp.cfg.get('arms') or {}).get(arm) or {}
        self.ideator_name = a.get('ideator_prompt') or g['ideator']['prompt']
        self.judge_name = a.get('judge_prompt') or g['judge']['prompt']
        self.field, self.subfield, self.topic = t.field, t.subfield, topic_display
        self.domain = render_ideator_prompt(config.prompt(self.ideator_name),
                                            t.field, t.subfield, topic_display)
        self.judge_system = config.prompt(f'{self.judge_name}/system')
        self.judge_format = config.prompt(f'{self.judge_name}/format')
        self.criteria = config.prompt(g['judge']['criteria'])

    def ideator_system(self, is_regen):
        return build_ideator_system_prompt(self.domain, is_regen)

    def judge_system_prompt(self):
        return build_judge_system_prompt(self.judge_system, self.criteria, self.domain,
                                         self.field, self.subfield, self.topic)

    def judge_user_prompt(self, papers, focal_papers, turn):
        return build_judge_user_prompt(self.judge_format, papers, focal_papers, turn)


# --- one dialogue ---------------------------------------------------------------------

def run_ideator_turn(client, gen, prompts, focal_papers, current_turn, latest_critique,
                     prior_titles_by_turn):
    is_regen = latest_critique is not None
    system_prompt = prompts.ideator_system(is_regen)
    num_pseudo, batch_size = gen['n_generated'], gen['batch_size']
    collected, titles_this_turn = [], []
    remaining, batch_num = num_pseudo, 0
    while remaining > 0:
        batch_num += 1
        this_batch = min(batch_size, remaining)
        if not is_regen:
            flat_prior = [t for ts in prior_titles_by_turn for t in ts]
            user_prompt = build_ideator_user_prompt_turn1(
                focal_papers, this_batch, flat_prior + titles_this_turn)
        else:
            user_prompt = build_ideator_user_prompt_regen(
                focal_papers, this_batch, titles_this_turn, latest_critique,
                prior_titles_by_turn, current_turn)
        messages = [{'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_prompt}]
        logging.info('turn %d batch %d: requesting %d (%d/%d)', current_turn, batch_num,
                     this_batch, num_pseudo - remaining, num_pseudo)
        try:
            raw, _ = client.chat(messages, gen['ideator']['temperature'],
                                 gen['ideator']['max_output_tokens'], gen.get('reasoning', 'omit'))
        except Exception as e:
            logging.warning('batch %d failed: %s; skipping', batch_num, e)
            remaining -= this_batch
            continue
        try:
            items = extract_json_array(raw)
        except (ValueError, json.JSONDecodeError) as e:
            logging.warning('batch %d JSON parse failed: %s', batch_num, e)
            remaining -= this_batch
            continue
        for v in valid_papers(items):
            if len(collected) >= num_pseudo:
                break
            collected.append({'sample_idx': len(collected), 'batch_idx': batch_num,
                              'title': v['title'], 'abstract': v['abstract']})
            titles_this_turn.append(v['title'])
        remaining = num_pseudo - len(collected)
    return collected


def run_judge_turn(client, gen, prompts, papers, focal_papers, turn):
    messages = [{'role': 'system', 'content': prompts.judge_system_prompt()},
                {'role': 'user', 'content': prompts.judge_user_prompt(papers, focal_papers, turn)}]
    try:
        raw, _ = client.chat(messages, gen['judge']['temperature'],
                             gen['judge']['max_output_tokens'], gen.get('reasoning', 'omit'))
    except Exception as e:
        logging.warning('judge failed on turn %d: %s', turn, e)
        return validate_critique({})
    try:
        obj = extract_json_object(raw)
    except (ValueError, json.JSONDecodeError) as e:
        logging.warning('judge JSON parse failed: %s', e)
        return validate_critique({'aggregate_critique': raw})
    return validate_critique(obj)


def _save_turn(out_dir, turn, papers, ideator_model, judge_model):
    path = os.path.join(out_dir, f'turn_{turn}_papers.jsonl')
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        for p in papers:
            f.write(json.dumps({
                'sample_idx': p['sample_idx'], 'batch_idx': p['batch_idx'],
                'title': p['title'], 'abstract': p['abstract'], 'turn': turn,
                'ideator_model': ideator_model, 'judge_model': judge_model,
                'generated_at': datetime.now(timezone.utc).isoformat()},
                ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def run_dialogue(exp, run, t, arm, ideator, judge):
    gen = exp.gen
    with open(exp.focal_path(t, exp.focal_sets()[0])) as f:
        focal = json.load(f)
    focal_papers = focal['focal_papers']
    display = (focal.get('metadata') or {}).get('topic_display_name') or t.topic
    prompts = ArmPrompts(exp, arm, t, display)
    out_dir = exp.generation_dir(run, t, arm)
    os.makedirs(out_dir, exist_ok=True)
    transcript_path = os.path.join(out_dir, 'transcript.json')
    if os.path.exists(transcript_path):
        with open(transcript_path) as f:
            if json.load(f).get('completed'):
                logging.info('[skip] %s: dialogue completed', out_dir)
                return
    logging.info('%s %s/%s/%s %s: ideator %s, judge %s', run, t.field, t.subfield, t.topic,
                 arm or '', ideator.model_id, judge.model_id)
    transcript = {
        'run': run, 'arm': arm, 'field': t.field, 'subfield': t.subfield, 'topic': t.topic,
        'topic_display': display, 'ideator_model': ideator.model_id,
        'judge_model': judge.model_id, 'ideator_prompt': prompts.ideator_name,
        'judge_prompt': prompts.judge_name, 'num_generated': gen['n_generated'],
        'num_turns': gen['n_turns'], 'batch_size': gen['batch_size'],
        'started_at': datetime.now(timezone.utc).isoformat(), 'turns': [],
        'completed': False, 'early_exit_turn': None}
    latest_critique, prior_titles_by_turn = None, []
    early_exit_turn, turns_completed = None, 0
    for r in range(1, gen['n_turns'] + 1):
        papers_path = os.path.join(out_dir, f'turn_{r}_papers.jsonl')
        papers = None
        if os.path.exists(papers_path):
            with open(papers_path) as f:
                lines = [ln for ln in f if ln.strip()]
            if len(lines) >= gen['n_generated']:
                papers = [json.loads(ln) for ln in lines][:gen['n_generated']]
                logging.info('resuming turn %d from disk (%d papers)', r, len(papers))
        if papers is None:
            papers = run_ideator_turn(ideator, gen, prompts, focal_papers, r,
                                      latest_critique, prior_titles_by_turn)
            if not papers:
                # Every request of the turn failed: leave the dialogue unfinished
                # so that a re-run resumes it here.
                logging.error('turn %d produced no papers; stopping this dialogue '
                              '(re-run to resume)', r)
                return
            _save_turn(out_dir, r, papers, ideator.model_id, judge.model_id)
        prior_titles_by_turn.append([p['title'] for p in papers])
        turns_completed = r
        critique = None
        if r < gen['n_turns']:
            critique_path = os.path.join(out_dir, f'turn_{r}_critique.json')
            if os.path.exists(critique_path):
                with open(critique_path) as f:
                    critique = json.load(f)
                logging.info('resuming critique for turn %d from disk', r)
            else:
                critique = run_judge_turn(judge, gen, prompts, papers, focal_papers, r)
                write_json(critique_path, critique, indent=2, ensure_ascii=False)
            logging.info('judge is_done=%s | %s...', critique['is_done'],
                         critique['aggregate_critique'][:200])
        transcript['turns'].append({'turn': r, 'num_generated': len(papers),
                                    'critique_is_done': critique['is_done'] if critique else None})
        if critique is not None and critique['is_done']:
            early_exit_turn = r
            logging.info('judge declared done after turn %d; ending early', r)
            break
        latest_critique = critique
    transcript.update({'turns_completed': turns_completed, 'early_exit_turn': early_exit_turn,
                       'completed': True,
                       'ended_at': datetime.now(timezone.utc).isoformat()})
    write_json(transcript_path, transcript, indent=2, ensure_ascii=False)


def run(exp, runs, topics):
    for run_name in runs:
        r = exp.runs[run_name]
        ideator = LLMClient(r['ideator']['model'], r['ideator']['provider'])
        judge = LLMClient(r['judge']['model'], r['judge']['provider'])
        for t in topics:
            for arm in exp.arms():
                run_dialogue(exp, run_name, t, arm, ideator, judge)

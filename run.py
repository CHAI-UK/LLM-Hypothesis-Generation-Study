#!/usr/bin/env python3
"""Command-line entry point.

    python run.py info <experiment>          what an experiment config resolves to
    python run.py corpus build <corpus>      fetch corpus papers from an OpenAlex snapshot
    python run.py corpus embed <corpus>      SPECTER2 embeddings of the corpus papers
    python run.py focal <experiment>         draw the focal sets
    python run.py generate <experiment>      generate papers with the LLMs
    python run.py embed <experiment>         SPECTER2 embeddings of the generated papers
    python run.py ons  <experiment>          untruncated ONS + distances per topic
    python run.py aggregate <experiment>     CLES / ratio / z tables
    python run.py figures <fig2..fig6|all>   draw the figures from results/

<experiment> is a name under configs/experiments/ (e.g. focal_count) or a path
to a YAML file. --data-root (or DATA_ROOT) overrides configs/paths.yaml.
See README.md for the full pipeline.
"""
import argparse
import logging
import os
import sys


def cmd_info(args):
    from src.experiment import Experiment
    exp = Experiment(args.experiment)
    topics = exp.corpus.topics(args.fields)
    print(f'experiment   {exp.name}   ({exp.mode} generation)')
    print(f'corpus       {exp.corpus.name}   {len(topics)} topics'
          + ('' if exp.corpus.cfg.get('topics') else
             f'   (found under {exp.corpus.root}/papers)'))
    print(f'focal sets   {", ".join(exp.focal_sets())}')
    cells = exp.cells()
    print(f'cells        {len(cells)}: {", ".join(c.name for c in cells)}')
    print('runs')
    for name, run in exp.runs.items():
        if exp.mode == 'dialogue':
            print(f'  {name:24s} ideator {run["ideator"]["model"]} ({run["ideator"]["provider"]}), '
                  f'judge {run["judge"]["model"]} ({run["judge"]["provider"]})')
        else:
            extra = (f', prompt overrides {run["prompt_overrides"]}'
                     if run.get('prompt_overrides') else '')
            print(f'  {name:24s} {exp.model_id(run["model"])} ({run["provider"]}){extra}')
    print(f'ons          {exp.ons}')
    print(f'output       {exp.root}')


def cmd_ons(args):
    from src import ons
    from src.experiment import Experiment
    exp = Experiment(args.experiment)
    ons.run(exp, runs=args.runs, pca_ns=args.pca_n, fields=args.fields,
            subfields=args.subfields, limit_topics=args.limit_topics,
            force=args.force)


def cmd_corpus_build(args):
    from src import config, corpus_build
    from src.corpus import Corpus
    snapshot = args.snapshot or config.paths()['openalex_snapshot']
    corpus_build.build(Corpus(args.corpus), snapshot, args.fields, args.force)


def cmd_focal(args):
    from src import focal
    from src.experiment import Experiment
    exp = Experiment(args.experiment)
    focal.run(exp, _topics(exp, args), args.force)


def cmd_generate(args):
    from src.experiment import Experiment
    exp = Experiment(args.experiment)
    runs = args.runs or list(exp.runs)
    topics = _topics(exp, args)
    if args.dry_run:
        return _dry_run(exp, runs[0], topics[0])
    if exp.mode == 'dialogue':
        from src import generate_dialogue as gen
    else:
        from src import generate_batch as gen
    gen.run(exp, runs, topics)


def _dry_run(exp, run, t):
    """Print the first prompts of one run and topic; no API call."""
    if exp.mode == 'dialogue':
        import json
        from src.generate_dialogue import ArmPrompts, build_ideator_user_prompt_turn1
        arm = exp.arms()[0]
        with open(exp.focal_path(t, exp.focal_sets()[0])) as f:
            focal = json.load(f)
        p = ArmPrompts(exp, arm, t, focal['metadata'].get('topic_display_name', t.topic))
        parts = [('ideator system prompt, turn 1', p.ideator_system(False)),
                 ('ideator user prompt, turn 1, first request',
                  build_ideator_user_prompt_turn1(focal['focal_papers'],
                                                  exp.gen['batch_size'], [])),
                 ('judge system prompt', p.judge_system_prompt())]
        head = f'{exp.name} / {run} / {t.field}/{t.subfield}/{t.topic} / arm {arm}'
    else:
        from src.generate_batch import prompts
        cell = exp.cells()[0]
        system, user, phash = prompts(exp, run, t, cell)
        parts = [('system prompt', system), ('user prompt, first request', user)]
        head = f'{exp.name} / {run} / {t.field}/{t.subfield}/{t.topic} / {cell.name} / prompt_hash {phash}'
    print(head)
    for title, text in parts:
        print(f'\n===== {title} =====\n{text}')


def _topics(exp, args):
    topics = exp.corpus.topics(args.fields, args.subfields)
    if getattr(args, 'limit_topics', None):
        by_sub = {}
        for t in topics:
            by_sub.setdefault((t.field, t.subfield), []).append(t)
        topics = [t for ts in by_sub.values() for t in ts[:args.limit_topics]]
    return topics


def cmd_corpus_embed(args):
    from src import embed
    from src.corpus import Corpus
    corpus = Corpus(args.corpus)
    embed.embed_corpus(corpus, corpus.topics(args.fields, args.subfields), args.force,
                       batch_size=args.batch_size)


def cmd_embed(args):
    from src import embed
    from src.experiment import Experiment
    exp = Experiment(args.experiment)
    topics = exp.corpus.topics(args.fields, args.subfields)
    embed.embed_generated(exp, args.runs or list(exp.runs), topics, args.force,
                          batch_size=args.batch_size)


def cmd_aggregate(args):
    import shutil
    from src import aggregate, config
    from src.experiment import Experiment
    from src.figures import RESULTS
    exp = Experiment(args.experiment)
    for pca_n in args.pca_n or [exp.ons['pca_n']]:
        aggregate.aggregate(exp, pca_n)
        if args.to_results:
            dst = os.path.join(config.paths()['results'], exp.name, f'pca{pca_n}')
            os.makedirs(dst, exist_ok=True)
            for name in RESULTS.get(exp.name, ['aggregate.csv']):
                shutil.copyfile(os.path.join(exp.ons_dir(pca_n), name),
                                os.path.join(dst, name))
                print(f'  -> {os.path.join(dst, name)}')


def cmd_figures(args):
    import importlib
    from src.figures import FIGURES
    names = list(FIGURES) if args.figure == 'all' else [args.figure]
    for name in names:
        print(f'\n######## {name}')
        importlib.import_module(f'src.figures.{FIGURES[name]}').main(args.args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-root', default=None,
                    help='where corpora and outputs live (default: configs/paths.yaml)')
    sub = ap.add_subparsers(dest='command', required=True)

    def topic_args(p):
        p.add_argument('experiment')
        p.add_argument('--fields', nargs='+', default=None)
        p.add_argument('--subfields', nargs='+', default=None)
        p.add_argument('--limit-topics', type=int, default=None,
                       help='only the first N topics of each subfield (a pilot)')

    p = sub.add_parser('info', help='show what an experiment config resolves to')
    p.add_argument('experiment')
    p.add_argument('--fields', nargs='+', default=None)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser('corpus', help='corpus commands')
    csub = p.add_subparsers(dest='action', required=True)
    c = csub.add_parser('build', help='fetch the corpus papers from an OpenAlex snapshot')
    c.add_argument('corpus', help='a name under configs/corpora/ or a path')
    c.add_argument('--snapshot', default=None,
                   help='the topic-split snapshot (default: openalex_snapshot in paths.yaml)')
    c.add_argument('--fields', nargs='+', default=None)
    c.add_argument('--force', action='store_true', help='re-fetch existing topics')
    c.set_defaults(func=cmd_corpus_build)
    c = csub.add_parser('embed', help='SPECTER2 embeddings of every corpus paper')
    c.add_argument('corpus', help='a name under configs/corpora/ or a path')
    c.add_argument('--fields', nargs='+', default=None)
    c.add_argument('--subfields', nargs='+', default=None)
    c.add_argument('--force', action='store_true', help='re-embed existing topics')
    c.add_argument('--batch-size', type=int, default=None,
                   help='default: configs/embedding.yaml; use e.g. 64 on a CPU')
    c.set_defaults(func=cmd_corpus_embed)

    p = sub.add_parser('focal', help='draw the focal sets')
    topic_args(p)
    p.add_argument('--force', action='store_true', help='redraw existing focal sets')
    p.set_defaults(func=cmd_focal)

    p = sub.add_parser('generate', help='generate papers with the LLMs (API calls)')
    topic_args(p)
    p.add_argument('--runs', nargs='+', default=None, help='default: every run')
    p.add_argument('--dry-run', action='store_true',
                   help='print the first prompts of the first run and topic; no API call')
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser('embed', help='SPECTER2 embeddings of the generated papers')
    p.add_argument('experiment')
    p.add_argument('--fields', nargs='+', default=None)
    p.add_argument('--subfields', nargs='+', default=None)
    p.add_argument('--runs', nargs='+', default=None, help='default: every run')
    p.add_argument('--force', action='store_true', help='re-embed existing files')
    p.add_argument('--batch-size', type=int, default=None,
                   help='default: configs/embedding.yaml')
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser('ons', help='untruncated ONS + distances against held-out papers')
    topic_args(p)
    p.add_argument('--runs', nargs='+', default=None, help='default: every run')
    p.add_argument('--pca-n', type=int, nargs='+', default=None,
                   help='PCA size(s); default: the config\'s ons.pca_n')
    p.add_argument('--force', action='store_true', help='recompute finished topics')
    p.set_defaults(func=cmd_ons)

    p = sub.add_parser('aggregate', help='CLES / ratio / z tables from the ONS outputs')
    p.add_argument('experiment')
    p.add_argument('--pca-n', type=int, nargs='+', default=None,
                   help='PCA size(s); default: the config\'s ons.pca_n')
    p.add_argument('--to-results', action='store_true',
                   help='also copy the tables the figures read into results/')
    p.set_defaults(func=cmd_aggregate)

    p = sub.add_parser('figures', help='draw figures 2-6 from results/')
    p.add_argument('figure', choices=['all', 'fig2', 'fig3', 'fig4', 'fig5', 'fig6'])
    p.add_argument('args', nargs=argparse.REMAINDER,
                   help='options passed to the figure, e.g. --pool unweighted')
    p.set_defaults(func=cmd_figures)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S')
    for noisy in ('fontTools', 'matplotlib', 'httpx'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.data_root:
        os.environ['DATA_ROOT'] = args.data_root
    from src import config
    config.setup_env()
    args.func(args)


if __name__ == '__main__':
    sys.exit(main())

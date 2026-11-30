"""Load the YAML configs and resolve where data lives.

configs/paths.yaml        data_root, hf_home, openalex_snapshot, results, figures
configs/embedding.yaml    the SPECTER2 model, revisions and text recipe
configs/models.yaml       providers and generators
configs/corpora/*.yaml    one per corpus
configs/experiments/*.yaml one per experiment
"""
import os

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, 'configs')
PROMPTS_DIR = os.path.join(REPO, 'prompts')

# paths.yaml key -> environment variable that overrides it
PATH_ENV = {'data_root': 'DATA_ROOT', 'hf_home': 'HF_HOME',
            'openalex_snapshot': 'OPENALEX_SNAPSHOT',
            'results': 'RESULTS_DIR', 'figures': 'FIGURES_DIR'}


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve(p):
    p = os.path.expanduser(p)
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def paths():
    """paths.yaml, or paths.local.yaml if present, with environment overrides,
    as absolute paths."""
    local = os.path.join(CONFIG_DIR, 'paths.local.yaml')
    cfg = load_yaml(local if os.path.exists(local)
                    else os.path.join(CONFIG_DIR, 'paths.yaml'))
    return {k: _resolve(os.environ.get(PATH_ENV.get(k, ''), v) or v)
            for k, v in cfg.items()}


def setup_env():
    """Load .env (API keys) and point the Hugging Face cache at hf_home.
    Variables already set in the environment win over .env."""
    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, '.env'), override=False)
    os.environ.setdefault('HF_HOME', paths()['hf_home'])


def embedding():
    return load_yaml(os.path.join(CONFIG_DIR, 'embedding.yaml'))


def models():
    return load_yaml(os.path.join(CONFIG_DIR, 'models.yaml'))


def corpus(name_or_path):
    """A corpus config by name ('openalex_10k') or path."""
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(CONFIG_DIR, 'corpora', f'{name_or_path}.yaml')
    return load_yaml(path)


def experiment(name_or_path):
    """An experiment config by name ('focal_count') or path."""
    path = name_or_path
    if not os.path.exists(path):
        path = os.path.join(CONFIG_DIR, 'experiments', f'{name_or_path}.yaml')
    return load_yaml(path)


def prompt(name):
    """A prompt file by its name under prompts/, without .json."""
    import json
    with open(os.path.join(PROMPTS_DIR, f'{name}.json')) as f:
        return json.load(f)

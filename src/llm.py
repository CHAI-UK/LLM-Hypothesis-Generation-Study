"""Chat-completion client for the providers in configs/models.yaml, and the
tolerant JSON parsing of model answers.

Retries: up to max_retries attempts per request, sleeping
retry_backoff_sec * attempt after each failed one. An answer is accepted only
with finish_reason == 'stop'; a 400 (BadRequestError) is raised at once.
"""
import json
import logging
import os
import re
import time

from . import config


class LLMClient:
    def __init__(self, model_key, provider, max_retries=4, retry_backoff_sec=8):
        from openai import OpenAI
        cfgs = config.models()
        self.model_id = cfgs['models'][model_key]['id']
        self.provider = provider
        self.cfg = cfgs['providers'][provider]
        # Tolerate a key written as KEY="value" or with stray spaces.
        api_key = (os.environ.get(self.cfg['api_key_env']) or '').strip().strip('"\'').strip()
        if not api_key:
            raise RuntimeError(f"{self.cfg['api_key_env']} is not set (provider {provider}); "
                               f"see .env.example")
        kwargs = {'api_key': api_key}
        if self.cfg['base_url']:
            kwargs['base_url'] = self.cfg['base_url']
        self.client = OpenAI(**kwargs)
        prefix = self.cfg['strip_id_prefix']
        self.resolved_model = (self.model_id[len(prefix):]
                               if prefix and self.model_id.startswith(prefix)
                               else self.model_id)
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec

    def temperature_sent(self, temperature):
        return temperature if self.cfg['supports_temperature'] else None

    def chat(self, messages, temperature, max_output_tokens, reasoning_mode='omit'):
        """-> (content, attempts used)."""
        from openai import BadRequestError
        extra_body = {}
        if self.cfg['supports_reasoning'] and reasoning_mode in ('off', 'on'):
            extra_body['reasoning'] = {'enabled': reasoning_mode == 'on'}
        request = {'model': self.resolved_model, 'messages': messages,
                   self.cfg['max_tokens_param']: max_output_tokens,
                   'stream': False, 'extra_body': extra_body}
        if self.cfg['supports_temperature']:
            request['temperature'] = temperature
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(**request)
                choice = resp.choices[0]
                content = choice.message.content
                finish_reason = getattr(choice, 'finish_reason', None)
                if not content:
                    raise RuntimeError(f'empty content (finish_reason={finish_reason})')
                if finish_reason == 'stop':
                    return content, attempt
                logging.warning('finish_reason=%s on attempt %d/%d, retrying',
                                finish_reason, attempt, self.max_retries)
                last_err = RuntimeError(f'finish_reason={finish_reason}')
            except BadRequestError as e:
                logging.error('BadRequest on attempt %d: %s. Not retrying.', attempt, e)
                raise
            except Exception as e:
                if type(e).__name__ in ('AuthenticationError', 'PermissionDeniedError'):
                    # Every further request would fail the same way: stop the run.
                    raise SystemExit(f'{self.provider} rejected the request: {e}\n'
                                     f'Check {self.cfg["api_key_env"]} (see .env.example).')
                last_err = e
                logging.warning('attempt %d/%d failed: %s: %s', attempt, self.max_retries,
                                type(e).__name__, e)
            time.sleep(self.retry_backoff_sec * attempt)
        raise RuntimeError(f'all {self.max_retries} attempts failed; last: {last_err}')


# --- parsing model answers ----------------------------------------------------------

def _strip_fence(text):
    m = re.match(r'\s*```(?:json)?\s*\n?', text)
    if m:
        text = text[m.end():]
    close = text.find('```')
    if close != -1:
        text = text[:close]
    return text


def _iter_top_level_objects(text):
    spans, i, n = [], 0, len(text)
    while i < n:
        while i < n and text[i] != '{':
            i += 1
        if i >= n:
            break
        start, depth, in_str, esc, complete = i, 0, False, False, False
        while i < n:
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        spans.append(text[start:i + 1])
                        i += 1
                        complete = True
                        break
            i += 1
        if not complete:
            break
    return spans


def extract_json_array(text):
    """A JSON array of objects from a model answer. Tolerates a markdown fence
    and a truncated tail: if the array does not parse, every complete
    top-level object is salvaged."""
    body = _strip_fence(text)
    arr_start = body.find('[')
    if arr_start != -1:
        body = body[arr_start + 1:]
    last = body.rfind(']')
    if last != -1:
        try:
            return json.loads('[' + body[:last] + ']')
        except json.JSONDecodeError:
            pass
    out = []
    for obj_text in _iter_top_level_objects(body):
        try:
            out.append(json.loads(obj_text))
        except json.JSONDecodeError:
            continue
    if not out:
        raise ValueError('no parseable JSON objects found in the answer')
    return out


def extract_json_object(text):
    fenced = re.search(r'```(?:json)?\s*(\{.*\})\s*```', text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find('{'), text.rfind('}')
        if start == -1 or end == -1:
            raise ValueError('no JSON object found')
        text = text[start:end + 1]
    return json.loads(text)


def valid_papers(items):
    """Keep items with a non-empty title and abstract, as {'title', 'abstract'}."""
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        title = str(it.get('title', '')).strip()
        abstract = str(it.get('abstract', '')).strip()
        if title and abstract:
            out.append({'title': title, 'abstract': abstract})
    return out


def write_json(path, obj, **kwargs):
    """Write to a temporary file and rename it into place (never writes
    through an existing file or link at `path`)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp, path)

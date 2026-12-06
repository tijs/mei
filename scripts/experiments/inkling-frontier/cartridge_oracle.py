"""C1: prepare cold raw tool reads and grade full-weight probe records before comparing mounts."""
import argparse
import hashlib
import json
from pathlib import Path

from control import verify

FILES = {'north.cfg': 'release = amber', 'south.cfg': 'release = coral'}


def cases():
    # The value is not present in the question; near twins differ only in the file payload.
    # The edited pair differs in the selection instruction, not in either file transcript.
    for name, target, reads in (
        ('whole', 'south.cfg', [('south.cfg', 'all')]),
        ('slice', 'north.cfg', [('north.cfg', '2:2')]),
        ('near-twin', 'north.cfg', [('north.cfg', 'all'), ('south.cfg', 'all')]),
        ('edited-prefix', 'south.cfg', [('north.cfg', 'all'), ('south.cfg', 'all')]),
    ):
        messages = [{'role': 'user', 'content': f'Read the records. Reply with only the release value from {target}.'}]
        for path, lines in reads:
            args = {'path': path, 'lines': lines}
            messages.append({'role': 'assistant', 'tool_calls': [{'type': 'function', 'function': {'name': 'read_file', 'arguments': args}}]})
            value = FILES[path]
            payload = 'owner = dispatch\n' + value + '\nformat = text' if lines == 'all' else value
            messages.append({'role': 'tool', 'name': 'read_file', 'content': f'{path} [{lines}]\n{payload}'})
        yield name, messages, FILES[target].split(' = ')[1]


def tokenizer(directory):
    from transformers import PreTrainedTokenizerFast
    plan = json.loads(Path(__file__).with_name('control.json').read_text())
    verify(directory, {k: plan['checkpoint'][k] for k in ('tokenizer.json', 'config.json', 'chat_template.jinja')})
    return PreTrainedTokenizerFast(tokenizer_file=str(directory/'tokenizer.json'),
                                   chat_template=(directory/'chat_template.jinja').read_text())


def prepare(tok, dest):
    dest.mkdir(parents=True, exist_ok=False)
    fixtures = {}
    for name, messages, answer in cases():
        rendered = tok.apply_chat_template(messages, tokenize=False, reasoning_effort='none')
        ids = tok.encode(rendered, add_special_tokens=False)
        folder = dest/name; folder.mkdir()
        (folder/'ids.json').write_text(json.dumps(ids)+'\n')
        (folder/'prompt.txt').write_text(rendered)
        fixtures[name] = {'prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
                          'tokens': len(ids), 'expected': answer}
    if fixtures != json.loads(Path(__file__).with_name("cartridge-prompts.json").read_text()):
        raise ValueError("frozen cartridge prompts changed")
    return fixtures


def visible_answer(text):
    # Match the actual Inkling transcript, not substrings in its reasoning.
    model = '<|message_model|>'
    end = '<|end_message|>'
    thought = model + '<|content_thinking|>'
    while text.startswith(thought):
        _, separator, text = text[len(thought):].partition(end)
        if not separator:
            return None
    if not text.startswith(model + '<|content_text|>'):
        return None
    body, separator, after = text[len(model + '<|content_text|>'):].partition(end)
    if separator and after.startswith('<|content_model_end_sampling|>') and '<|' not in body:
        return body.strip()
    return None


def grade(tok, dest):
    verdict = {}
    for name, messages, answer in cases():
        folder = dest/name
        rendered = tok.apply_chat_template(messages, tokenize=False, reasoning_effort='none')
        ids = tok.encode(rendered, add_special_tokens=False)
        if json.loads((folder/'ids.json').read_bytes()) != ids:
            raise ValueError(f'{name}: prompt drift')
        output = folder/'raw'; r = json.loads((output/'record.json').read_bytes())
        if r['status'] != 'completed' or r['prefill_offsets'] != [len(ids)]*48 or not (8 <= len(r['greedy_ids']) <= r.get('greedy_limit', 8) <= 256):
            raise ValueError(f'{name}: incomplete cold trace')
        files = [output/f'logits-{i:02}.safetensors' for i in range(8)]
        hashes = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        text = tok.decode(r['greedy_ids'], skip_special_tokens=False)
        # Do not accept substrings, hidden reasoning, or answers that mention both candidates.
        body = visible_answer(text)
        verdict[name] = {'visible': body, 'text': text, 'greedy_ids': r['greedy_ids'], 'passed': body == answer,
                         'logits_sha256': hashes}
    return verdict


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['prepare', 'grade']); ap.add_argument('checkpoint', type=Path); ap.add_argument('output', type=Path)
    a = ap.parse_args(); tok = tokenizer(a.checkpoint)
    report = (prepare if a.stage == 'prepare' else grade)(tok, a.output)
    print(json.dumps(report, indent=2))
    if a.stage == 'grade' and not all(v['passed'] for v in report.values()):
        raise SystemExit('Cold attribution failed. Do not mount or compare latencies.')

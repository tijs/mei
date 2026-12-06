"""Regrade C2-C4 and bind the compact verdict to the model, test and original logs."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

from cartridge_decision import grade
from cartridge_oracle import tokenizer, visible_answer

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def cold_payload_digest(file, expected):
    blob = file.read_bytes()
    check(hashlib.sha256(blob).hexdigest() == expected, 'Changed cold logit file')
    size, = struct.unpack('<Q',blob[:8]); start = 8+size
    spec = json.loads(blob[8:start])['logits']
    check(spec == {'dtype':'F32','shape':[1,200058],'data_offsets':[0,800232]} and len(blob)-start == 800232, 'Unexpected cold tensor geometry')
    return hashlib.sha256(blob[start:]).hexdigest()


def collect(root, model, cold):
    rows = read(root/'verdict.json'); graded = grade(rows)
    fixtures = read(HERE/'cartridge-prompts.json'); units = read(HERE/'cartridge-unit-result.json')
    pinned_cold = read(HERE/'cold-result.json')
    check(sha(cold/'verdict.json') == pinned_cold['verdict_sha256'], 'C1 reference drift')
    check(sha(model/'checksums.json') == pinned_cold['checkpoint_identity']['checkpoint_manifest_sha256'], 'Model manifest drift')
    c1 = read(cold/'verdict.json'); tok = tokenizer(model)
    answer = lambda ids: visible_answer(tok.decode(ids, skip_special_tokens=False))
    files = {}; protocols = {}
    for name, f in fixtures.items():
        path = root/name; row = rows[name]; raw = read(path/'run/cartridge-result.json')
        check(raw['status'] == 'completed' and raw['greedy_ids'][-1] == 200006 and len(raw['logit_sha256']) == 8, name+': incomplete trace')
        check(f['expected'] == answer(raw['greedy_ids']) == row['raw_visible'] and row['expected'] == f['expected'], name+': attribution')
        check(sha(path/'prompt.txt') == f['prompt_sha256'] and read(path/'ids.json') == read(cold/name/'ids.json'), name+': prompt drift')
        check(row['raw_equals_c1_ids'] is (raw['greedy_ids'] == c1[name]['greedy_ids']), name+': cross-control grade')
        for k in ('mounts','prefix_tokens','tail','raw_prefix_s','encode_s','write_s','cartridge_bytes','payload_sha256','warm_to_first_id_s'):
            check(raw[k] == row[k], name+': summary mismatch: '+k)
        check(row['tail'] == 4 and row['prefix_tokens'] == f['tokens']-4, name+': boundary')
        outcome = read(path/'guard/outcome.json'); manifest = read(path/'guard/manifest.json')
        check(outcome['returncode'] == 0 and outcome['guard_stop'] is None, name+': guard stop')
        exe = Path(manifest['command'][-1]); check(sha(exe/'Contents/MacOS'/exe.stem) == units['test_bundle_sha256'], name+': test identity drift')
        check("testPinnedFullWeightLogitDump]' passed" in (path/'guard/stdout.log').read_text(), name+': native test skipped')
        if name == 'edited-prefix':
            native = raw['changed_prefix_splice']; seams = row['splice']; check(len(native)==len(seams), 'splice count mismatch')
            for x,s in zip(native,seams):
                check(all(s[k] == x[k] for k in ('tail','seam','initial_logits_bit_exact','max_abs_logit_delta','first_greedy_mismatch')) and answer(x['greedy_ids']) == s['visible'] and answer(x['raw_ids']) == s['raw_visible'], 'splice summary drift')
        files[name] = {n:sha(path/n) for n in ('ids.json','run/cartridge-result.json','guard/outcome.json','guard/manifest.json','guard/stdout.log')}
        protocols[name] = {'visible':row['raw_visible'],'prefix_tokens':row['prefix_tokens'],'payload_bytes':row['cartridge_bytes'],'greedy_ids':len(raw['greedy_ids']), 'matched_raw_logit_vectors_equal_to_single_chunk_c1':sum(x == cold_payload_digest(cold/name/'raw'/f'logits-{i:02d}.safetensors', y) for i,(x,y) in enumerate(zip(raw['logit_sha256'],pinned_cold['q4_cases'][name]['logits_sha256'])))}
    return dict(graded, protocols=protocols, test_bundle_sha256=units['test_bundle_sha256'],receipt_root=str(root.resolve()),verdict_sha256=sha(root/'verdict.json'),raw_receipt_sha256=files)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','model','cold'): p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(collect(a.root,a.model,a.cold),indent=2,allow_nan=False))

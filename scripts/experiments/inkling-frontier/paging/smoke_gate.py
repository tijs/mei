"""Decide whether P6 may consume held-out dossiers; this is not promotion."""
import argparse
import hashlib
import json
from pathlib import Path

VISITS = {5, 11, 17, 23, 29, 35, 41, 47}

def check(receipt, expected, binary, metal):
    errors = []
    if receipt['mode'] != 'int8' or receipt['binary_sha256'] != binary or receipt['metallib_sha256'] != metal:
        errors.append('candidate identity')
    pairs = receipt['pairs']; activation = receipt['activation']
    if set(pairs) != {f'{c}-{suffix}' for c in expected for suffix in ('warmup','0')}: errors.append('unpaired workload')
    if {r[0] for r in activation} != VISITS: errors.append('missing visit')
    reduction=[]
    for visit,pages,compact,size in activation:
        if pages <= 0 or pages != compact or size < 2052*pages:
            errors.append(f'invalid compact accounting visit {visit}'); continue
        reduction.append(1-size/(pages*8192))
    if not reduction or min(reduction)<0.10: errors.append('insufficient index bytes saved')
    for case,r in pairs.items():
        if not (r['passed'] and r['prompt_matched']): errors.append(f'wrong prompt or retrieval: {case}')
        if r['baseline_read_per_token']<=0 or r['int8_read_per_token']<=0: errors.append(f'no spilled reads: {case}')
    return dict(admit_holdout=not errors, errors=errors, minimum_index_reduction=min(reduction,default=None),
                different_choices=[c for c,r in pairs.items() if not r['same_choice']], scope='smoke only')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run', type=Path);a=p.parse_args();d=Path(__file__).parent
    build=json.loads((d/'build-observed.json').read_text())['artifact_sha256'];expected=json.loads((d.parent/'control.json').read_text())['cases']
    summary=a.run/'summary.json';receipt=json.loads(summary.read_text());r=check(receipt,expected,build['paging-private/build/release/mei'],build['paging-private/build/release/mlx.metallib'])
    if hashlib.sha256((a.run/'run/requests.jsonl').read_bytes()).hexdigest()!=receipt['requests_sha256']: raise ValueError('request receipts changed')
    r['summary_sha256']=hashlib.sha256(summary.read_bytes()).hexdigest();print(json.dumps(r,indent=2));return 0 if r['admit_holdout'] else 1
if __name__=='__main__': raise SystemExit(main())

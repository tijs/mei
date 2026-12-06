"""Grade complete C2/C3/C4 receipts; do not promote a warm file read as cold SSD."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

CASES = {'whole','slice','near-twin','edited-prefix'}
TAILS = (64, 32, 16, 8, 4)


def grade(rows):
    if set(rows) != CASES:
        raise ValueError(f'incomplete cartridge suite: {sorted(rows)}')
    result = {}
    for name,r in rows.items():
        mounts = r['mounts']
        if ([m['source'] for m in mounts] != ['ram','disk','disk'] or
                not all(m['ids_equal'] and m['first_8_logits_bit_exact'] for m in mounts) or
                r['raw_visible'] != r['expected']):
            raise ValueError(f'{name}: same-prefix oracle failed')
        samples = r['warm_to_first_id_s']
        if any(len(samples[m]) != 10 or not all(math.isfinite(x) and x>0 for x in samples[m]) for m in ('raw','ram','file')):
            raise ValueError(f'{name}: invalid warm trial')
        costs = [r[k] for k in ('raw_prefix_s','encode_s','write_s')]
        if not all(math.isfinite(x) and x >= 0 for x in costs):
            raise ValueError(f'{name}: invalid build cost')
        modes = {}
        for mode, build in [('ram',sum(costs[:2])), ('file',sum(costs))]:
            delta = [a-b for a,b in zip(samples['raw'],samples[mode])]
            saving = median(delta)
            modes[mode] = {'median_paired_saving_s':saving, 'faster_pairs':sum(x>0 for x in delta),
                           'standalone_build_s':build,'warm_build_break_even_uses':math.ceil(build/saving) if saving>0 else None}
        result[name] = {'mount_bit_exact_vs_matched_raw':True,'matched_raw_equals_c1_continuation':r['raw_equals_c1_ids'],'warm':modes}
    splices=rows['edited-prefix']['splice']
    if sorted(s['tail'] for s in splices) != sorted(TAILS):
        raise ValueError('incomplete changed-prefix tail sweep')
    for s in splices:
        if not math.isfinite(s['max_abs_logit_delta']) or s['max_abs_logit_delta'] < 0:
            raise ValueError('invalid changed-prefix logit delta')
        if s['raw_visible']!=rows['edited-prefix']['expected']:
            raise ValueError(f"tail {s['tail']}: raw attribution failed")
    return {'cases':result,'tested_changed_prefix':[{k:s[k] for k in ('tail','max_abs_logit_delta','first_greedy_mismatch','visible','raw_visible','initial_logits_bit_exact')} for s in splices],
            'note':'Same-prefix exactness compares equal chunking. Warm file is not cold physical SSD. Build costs assume one standalone build; economics exclude external invalidation and request scheduling.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('verdict',type=Path);args=parser.parse_args()
    print(json.dumps(grade(json.loads(args.verdict.read_text())),indent=2,allow_nan=False))

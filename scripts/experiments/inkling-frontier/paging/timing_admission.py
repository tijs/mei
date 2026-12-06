"""Check fixed-output timing eligibility before consuming four balanced process arms.

This grades choices, never times the capture process. A failure says nothing
about approximate retrieval quality; the paired holdout is a separate gate.
"""
import argparse
import json
from pathlib import Path
from index_timing import PLAN, compare, digest, reduction, require


def assess(control, observed_float, compact):
    require(control.keys() == observed_float.keys() == compact.keys(), 'Unpaired screen')
    compare(control, observed_float)  # observe-only capture must not change the workload
    changed=[]
    for key, a in observed_float.items():
        b=compact[key]
        # Failure here invalidates the comparison rather than blaming compact choices.
        for field in ('decode_bytes_per_output_token','prompt_sha256','reply_budget','seed','expected'):
            require(a[field] == b[field], f'{key}: changed {field}')
        require(all(r['passed'] for r in (a,b)), 'Wrong smoke retrieval')
        choice_diff=a['choice'] != b['choice']
        count_diff=a['usage']['completion_tokens'] != b['usage']['completion_tokens']
        cache_diff=a['usage']['prompt_tokens_details'] != b['usage']['prompt_tokens_details']
        if choice_diff or count_diff or cache_diff:
            changed.append(dict(case=key,choice_changed=choice_diff,token_count_changed=count_diff,prefix_reuse_changed=cache_diff))
    return dict(admit_balanced_fixed_output=not changed, changed=changed,
                scope='Eligibility only: 36K warm choice; no latency or held-out accuracy result.')


def report(root):
    path=root/'paging-private'; out={}; groups=[]
    # The capture's cold request reads one additional 4 MiB page per visit.
    # Its warm request performs no diagnostic read: compare all byte fields unchanged.
    keys={'36864-page_boundary-0'}
    for name,d in [('release',root/'b0-live/pages-24'),('float',path/'capture/run'),('int8',path/'int8/run')]:
        f=d/'requests.jsonl';log=d/'server.log'; rows=[r for r in map(json.loads,f.read_text().splitlines()) if r['case'] in keys];g={r['case']:r for r in rows}
        require(len(rows)==len(keys) and g.keys()==keys,'Incomplete 36K '+name)
        require(not (d/'guard-stop.txt').exists() and 0<json.loads((d/'host-end.json').read_text())['peak_footprint']<=24*2**30,'Unhealthy '+name)
        reduction(log.read_text(),'int8' if name=='int8' else 'float')
        out[name]=dict(requests_sha256=digest(f),run_sha256=digest(d/'run.json'),server_log_sha256=digest(log));groups.append(g)
    return dict(**assess(*groups),receipts=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('campaign',type=Path);args=p.parse_args()
    result=report(args.campaign);print(json.dumps(result,indent=2));raise SystemExit(0 if result['admit_balanced_fixed_output'] else 2)

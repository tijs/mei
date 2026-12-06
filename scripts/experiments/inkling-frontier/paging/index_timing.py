"""Balanced P6 resource/latency gate. Run after the smoke and paired quality gates."""
import argparse
import json
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from selector_trial import PLAN, compare, digest, require, run, summarize, verify
from smoke_gate import VISITS


def launcher(binary,mode):
    if mode not in ('float','int8'): raise ValueError(mode)
    # Same executable, buffering and request driver in both arms. Never inherit a capture mode.
    switch='1' if mode=='int8' else '0'
    return '#!/bin/sh\nunset MEI_PAGING_CAPTURE_DIR\nexport MEI_PAGING_INT8_SUMMARIES='+switch+'\nexec /usr/bin/stdbuf -oL '+shlex.quote(str(binary))+' "$@"\n'


def reduction(log,mode):
    rows=[tuple(map(int,m)) for m in re.findall(r'paging-int8 visit=(\d+) pages=(\d+) compact=(\d+) indexBytes=(\d+)',log)]
    if mode=='float':
        require(not rows,'Float arm unexpectedly compact');return None
    require({v for v,_,_,_ in rows}==VISITS,'Missing live compact visit')
    require(all(p>0 and p==c and b>=2052*p for v,p,c,b in rows),'Invalid live byte accounting')
    return min(1-b/(8192*p) for v,p,c,b in rows)


def decision(ratios,saved):
    require(set(ratios)==set(PLAN['cases']) and all(len(r)==2 for r in ratios.values()) and len(saved)==2,'Incomplete balanced pairs')
    return min(saved)>=.10 and all(0<r<=1.05 for pair in ratios.values() for r in pair)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('campaign',type=Path);p.add_argument('output',type=Path);a=p.parse_args();root=a.campaign.resolve();private=root/'paging-private';here=Path(__file__).resolve().parent
    a.harness=Path('/Volumes/Expansion/mei-inkling-ssd-default-evidence');a.checkpoint=Path('/Volumes/Expansion/mei-inkling-custom/pulled-q4');a.binary=(private/'build/release/mei').resolve();a.output=a.output.resolve()
    verify(a.harness,PLAN['driver']);verify(a.checkpoint,PLAN['checkpoint']); build=json.loads((here/'build-observed.json').read_text())['artifact_sha256']
    for name in ('mei','mlx.metallib'): require(digest(a.binary.parent/name)==build['paging-private/build/release/'+name],'Different build: '+name)
    subprocess.run([sys.executable,here/'smoke_gate.py',private/'int8'],check=True)
    quality=json.loads((private/'holdout/paired-workflows.json').read_text());require(not quality['critical_losses'] and quality['baseline_passing_retrieval_units']>=60 and quality['unit_lower_bound']>-.05,'Paired holdout not accepted')
    # Do not silently relax compare() after approximate retrieval has changed a completion.
    from timing_admission import report
    admission = report(root)
    if not admission['admit_balanced_fixed_output']:
        a.output.mkdir(); (a.output/'not-admitted.json').write_text(json.dumps(admission,indent=2)+'\n')
        return 2
    a.output.mkdir(); samples=[];savings=[];order=['float','int8','int8','float'];ratios={c:[] for c in PLAN['cases']}
    for i,mode in enumerate(order):
        name=f'{i}-{mode}';r=run(a,mode,name,5,launcher=launcher);samples.append(r)
        saved=reduction((a.output/name/'server.log').read_text(),mode)
        if saved is not None:savings.append(saved)
        (a.output/(name+'.json')).write_text(json.dumps(summarize(r,5),indent=2)+'\n')
    for ctrl,cand in [(0,1),(3,2)]:
        compare(samples[ctrl],samples[cand]) # fixed answers, budgets and selected byte count for timing
        for case in ratios:
            wall=lambda arm:median(samples[arm][f'{case}-{j}']['wall_s'] for j in range(5));ratios[case].append(wall(cand)/wall(ctrl))
    result=dict(quality_sha256=digest(private/'holdout/paired-workflows.json'),order=order,index_savings=savings,warm_time_ratios=ratios,meets_resource_and_latency_gate=decision(ratios,savings),release_qualified=False)
    (a.output/'decision.json').write_text(json.dumps(result,indent=2)+'\n');return 0 if result['meets_resource_and_latency_gate'] else 1

if __name__=='__main__':raise SystemExit(main())

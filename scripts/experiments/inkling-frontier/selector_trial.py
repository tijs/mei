"""Run the frozen M1 selector trials. Never changes the named profile or publishes a package."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
from statistics import median
import subprocess
import sys
import tempfile

from control import require, verify

PLAN = json.loads(Path(__file__).with_name('control.json').read_text())


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_rows(directory, repetitions):
    raw = list(map(json.loads, (directory/'requests.jsonl').read_text().splitlines()))
    rows = {r['case']: r for r in raw}
    require(len(raw) == len(rows) == len(PLAN['cases']) * (1+repetitions), 'Incomplete or duplicated trial')
    pages = json.loads((directory/'run.json').read_text())['pages']
    require(pages in (0, 24), 'Unexpected page budget')
    probes = json.loads((directory/'probes.json').read_text())
    require(probes['over_cap']['http'] == 400 and probes['over_cap']['error']['error']['code'] == 'context_length_exceeded', 'Missing context guard')
    require(len(probes['resident_trials']) == 2, 'Missing resident trials')
    for result in [probes['resident'], *(t['result'] for t in probes['resident_trials'])]:
        require(result['choices'] == [{'finish_reason': 'length', 'index': 0, 'text': '86731\n\nThe field test passcode is'}], 'Changed resident completion')
    for case, frozen in PLAN['cases'].items():
        for trial in ['warmup', *range(repetitions)]:
            r = rows[f'{case}-{trial}']
            require(all(r[k] == v for k,v in frozen.items()) and r['passed'], 'Prompt or retrieval changed')
            spill = r['spill']
            require(spill['coldPageBudget'] == pages and spill['decodeMode'] == ('selectedColdPages' if pages else 'fullHistory'), 'Wrong active policy')
            require(r['usage']['prompt_tokens_details']['cached_tokens'] == r['expected_cached_tokens'], 'Changed prefix reuse')
            require(r['decode_bytes_per_output_token'] > 0 and spill['reservedDiskBytes'] == 0, 'Invalid spill accounting')
    require(0 < json.loads((directory/'host-end.json').read_text())['peak_footprint'] <= 24 * 2**30, 'Footprint budget')
    return rows


def describe(samples):
    """Nearest-rank p95 is descriptive; preserve individual process samples."""
    return {'samples': samples, 'n': len(samples), 'median': median(samples),
            'p95_nearest_rank': sorted(samples)[math.ceil(.95 * len(samples)) - 1]}


def summarize(rows, repetitions):
    metrics = {'wall_s': lambda r: r['wall_s'], 'prefill_ms': lambda r: r['usage']['prefill_ms'],
               'generate_ms': lambda r: r['usage']['generate_ms'], 'decode_bytes_per_token': lambda r: r['decode_bytes_per_output_token']}
    return {case: {phase: {metric: describe([extract(rows[f'{case}-{n}']) for n in trials])
                          for metric, extract in metrics.items()}
                   for phase, trials in [('entry', ['warmup']), ('warm', range(repetitions))]} for case in PLAN['cases']}


def compare(control, candidate):
    require(control.keys() == candidate.keys(), 'Unpaired fixtures')
    for name in control:
        a, b = control[name], candidate[name]
        for key in ('choice','decode_bytes_per_output_token','prompt_sha256','reply_budget'):
            require(a[key] == b[key], f'{name}: changed {key}')
        for key in ('completion_tokens','prompt_tokens_details'):
            require(a['usage'][key] == b['usage'][key], f'{name}: changed {key}')


def launch_script(binary, mode):
    require(mode in ('shadow','cpu','metal','gather'), 'Unexpected selector mode')
    # RuntimeDiagnostics writes privately to unified logging by default. Mirror
    # it in all trial arms so the file-based activation oracle can see it.
    switch = f'export VMLX_INKLING_SPILL_SELECTOR={mode}\n' if mode in ('shadow','metal') else ''
    if mode == 'gather': switch = 'export VMLX_INKLING_SPILL_GATHER=1\n'
    return '#!/bin/sh\nexport VMLX_DIAGNOSTICS_STDERR=1\n' + switch + 'exec ' + shlex.quote(str(binary)) + ' "$@"\n'


def run(args, mode, name, repetitions, *, launcher=launch_script):
    require(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip()==b'1','Memory pressure')
    require(shutil.disk_usage('/private/tmp').free > 55 * 2**30, 'Startup SSD space')
    commands = subprocess.check_output(['ps','-Ao','comm='], text=True).splitlines()
    require(not any(Path(c.strip()).name in {'mei','CoCore','inkling','swift-frontend'} for c in commands), 'Qualification host busy')
    bindir = args.output/(name+'-bin'); bindir.mkdir()
    # The historical harness intentionally strips inherited VMLX_* variables. Insert
    # the trial switches *after* that boundary. The shim is not the measured binary.
    shim = bindir/'mei'; shim.write_text(launcher(args.binary, mode)); shim.chmod(0o755)
    (bindir/'mlx.metallib').symlink_to(args.binary.parent/'mlx.metallib')
    out=args.output/name
    with tempfile.TemporaryDirectory(dir='/private/tmp',prefix='mei-frontier-candidate-') as spill:
        cmd=[sys.executable,args.harness/'qualify_nested.py','--binary',shim,'--checkpoint',args.checkpoint,'--out',out,'--named','--seed',str(PLAN['seed']),'--pages','24','--spill-base',spill,'--resident-repetitions','2','--repetitions',str(repetitions)]
        for case in PLAN['cases']: cmd.extend(['--case',case])
        subprocess.run(cmd, check=True)
    rows=read_rows(out,repetitions); logs=(out/'server.log').read_text()
    if mode=='shadow':
        import re
        lines=[l for l in logs.splitlines() if 'spill-shadow' in l]
        require(lines and all(re.search(r'spill-shadow n=\d+ mismatches=0 ',l) for l in lines),'Shadow did not activate or disagreed')
    if mode=='metal':
        require('spill-metal active:' in logs and 'spill-metal CPU fallback' not in logs,'Metal did not activate cleanly')
    if mode == 'gather':
        require('[Inkling] spill-far-slab active: slots=' in logs and 'spill-metal active:' not in logs,
                'Gather did not activate or selector changed')
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('binary','checkpoint','harness','output','baseline'): ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--stage',choices=('shadow','balanced','gather-smoke','gather-balanced'),required=True); ap.add_argument('--shadow',type=Path)
    a=ap.parse_args(); a.binary=a.binary.resolve(); a.output=a.output.absolute()
    identity={p.name:digest(p) for p in (a.binary,a.binary.parent/'mlx.metallib')}
    verify(a.harness,PLAN['driver']); verify(a.checkpoint,PLAN['checkpoint'])
    for pages in (24,0):
        directory=a.baseline/f'pages-{pages}'; read_rows(directory,1)
        receipt=json.loads((directory/'run.json').read_text());require(receipt['pages']==pages and receipt['binary_sha256']==PLAN['package']['mei'] and receipt['metal_sha256']==PLAN['package']['mlx.metallib'],'Incorrect release baseline')
    if a.stage=='balanced':
        require(a.shadow and json.loads((a.shadow/'shadow-pass.json').read_text())==identity,'Need passing shadow of this exact binary and library')
    if a.stage == 'gather-balanced':
        require(a.shadow and json.loads((a.shadow/'gather-pass.json').read_text()) == identity, 'Need gather parity on same binary')
    a.output.mkdir(parents=True,exist_ok=False); (a.output/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    if a.stage=='gather-smoke':
        compare(read_rows(a.baseline/'pages-24',1),run(a,'gather','gather',1)); (a.output/'gather-pass.json').write_text(json.dumps(identity)+'\n');return
    if a.stage=='shadow':
        compare(read_rows(a.baseline/'pages-24',1),run(a,'shadow','shadow',1)); (a.output/'shadow-pass.json').write_text(json.dumps(identity)+'\n');return
    # Five measured repeats in each of two fresh processes per mode and length.
    candidate = 'gather' if a.stage=='gather-balanced' else 'metal'
    order = ('cpu',candidate,candidate,'cpu')
    results=[run(a,mode,f'{i}-{mode}',5) for i,mode in enumerate(order)]
    (a.output/'samples.json').write_text(json.dumps({f'{i}-{mode}':summarize(results[i],5) for i,mode in enumerate(order)}, indent=2)+'\n')
    gains={k:[] for k in PLAN['cases']}
    for c,m in ((0,1),(3,2)):
        compare(results[c],results[m]);
        for case in gains:
            med=lambda i: median(results[i][f'{case}-{n}']['wall_s'] for n in range(5))
            gains[case].append(1-med(m)/med(c))
    (a.output/'decision.json').write_text(json.dumps({'metric':'warm end-to-end wall seconds, fixed completions','wall_reduction_by_pair':gains,'clears_speed_screen':all(g>=0.05 for pair in gains.values() for g in pair),'release_qualified':False},indent=2)+'\n')

if __name__=='__main__': main()

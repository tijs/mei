"""Replay the frozen release controls on the qualification Mac. No candidate switches."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def verify(directory, entries):
    for name, digest in entries.items():
        with (directory / name).open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == digest,
                    f'Wrong control artifact: {directory / name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'checkpoint', 'harness', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    args = ap.parse_args()
    plan = json.loads(Path(__file__).with_name('control.json').read_text())
    require(args.binary.name == 'mei', 'Expected packaged Mei')
    verify(args.binary.parent, plan['package'])
    verify(args.checkpoint, plan['checkpoint'])
    verify(args.harness, plan['driver'])
    # These are the imports resolved by the historical qualification harness.
    for name, directory in [('measure.py', Path.home()/'.local/share/mei-native-spill-qualification'),
                            ('measure_live_spill.py', Path('/Volumes/Expansion/mei-live-spill-evidence')),
                            ('model_download_guard.py', Path('/Volumes/Expansion/mei-speed-20261128'))]:
        verify(directory, {name: plan['helpers'][name]})
    args.output.mkdir(parents=True, exist_ok=False)
    for pages in (24, 0):
        require(shutil.disk_usage('/private/tmp').free > 55 * 2**30, 'Internal SSD space gate')
        require(subprocess.check_output(['sysctl','-n','kern.memorystatus_vm_pressure_level']).strip() == b'1', 'Memory pressure gate')
        commands = subprocess.check_output(['ps','-Ao','comm='], text=True).splitlines()
        require(not any(Path(c.strip()).name in {'mei','CoCore','inkling','swift-frontend'} for c in commands), 'Qualification host busy')
        out = args.output / f'pages-{pages}'
        with tempfile.TemporaryDirectory(dir='/private/tmp', prefix='mei-frontier-spill-') as spill:
            cmd = [sys.executable, args.harness/'qualify_nested.py', '--binary',args.binary, '--checkpoint',args.checkpoint,
                   '--out',out, '--named','--seed',str(plan['seed']), '--pages',str(pages),'--spill-base',spill,
                   '--resident-repetitions','2','--repetitions','1']
            for case in plan['cases']:
                cmd.extend(['--case',case])
            subprocess.run(cmd, check=True)
        rows = [json.loads(line) for line in (out/'requests.jsonl').read_text().splitlines()]
        for case, fixture in plan['cases'].items():
            matches = [r for r in rows if r['case'] in (case+'-warmup',case+'-0')]
            require(len(matches)==2 and len({r['case'] for r in matches})==2, f'Missing {case}')
            for r in matches:
                require(all(r[k] == v for k,v in fixture.items()), f'Fixture drift: {case}')
                require(r['passed'] and r['decode_bytes_per_output_token'] > 0, f'Spill oracle failed: {case}')
        report = json.loads((out/'host-end.json').read_text())
        require(0 < report['peak_footprint'] <= 24 * 2**30, 'Footprint budget')
    print('Both release control arms passed. Not a candidate performance result.')


if __name__ == '__main__':
    main()

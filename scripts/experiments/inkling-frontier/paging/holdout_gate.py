"""Reject wrong binaries, missing compact-index activation and guard failures before grading."""
import argparse
import hashlib
import json
from pathlib import Path
from index_timing import PLAN, launcher, reduction, require, verify


POLICY = "e7221323bc92ce5aede8fe09997fc53939621764d6a3d048b16b548ffe7e23c9"
MANIFEST = "5adb7240d295e061f706cd0cf698bd701918de39f9f5e571534123f664318525"


def verify_inputs(root, released, harness, checkpoint):
    hashes = json.loads(Path(__file__).with_name('build-observed.json').read_text())['artifact_sha256']
    verify(root, {k: v for k, v in hashes.items() if k.startswith('paging-private/build/release/')})
    verify(released.parent, PLAN['package'])
    manifest = 'heldout-fixture-manifest-v2.sha256'
    verify(harness, {**PLAN['driver'], manifest: MANIFEST, 'frozen-policy-24.json': POLICY})
    entries = {}
    for line in (harness / manifest).read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        entries[name] = checksum
    verify(harness, entries)
    workflows = {str(f.relative_to(harness)) for f in (harness / 'workflow-fixtures-v3').glob('*.json')}
    require(workflows == {name for name in entries if name.startswith('workflow-fixtures-v3/')},
            'Unexpected workflow in wildcard expansion')
    verify(checkpoint, PLAN['checkpoint'])


def check(directory, arm):
    run = json.loads((directory / 'run.json').read_text())
    require(run['pages'] == 24 and run['policy_receipt_sha256'] == POLICY, 'Missing frozen 24-page policy')
    require(run['metal_sha256'] == PLAN['package']['mlx.metallib'], 'Unexpected metallib')
    require(run['config_sha256'] == PLAN['checkpoint']['config.json'] and
            run['tokenizer_sha256'] == PLAN['checkpoint']['tokenizer.json'], 'Checkpoint mismatch')
    require(run['chat_template_sha256'] == PLAN['checkpoint']['chat_template.jinja'] and
            run['checkpoint_manifest_sha256'] == PLAN['checkpoint']['checksums.json'], 'Checkpoint manifest or template mismatch')
    if arm == 'control':
        require(run['binary_sha256'] == PLAN['package']['mei'], 'Wrong control binary')
    else:
        # Driver hashes the launcher, not the underlying candidate. Verify both.
        binary = Path(__file__).resolve().parents[5] / 'paging-private/build/release/mei'
        expected = launcher(binary, 'int8')
        require(run['binary_sha256'] == hashlib.sha256(expected.encode()).hexdigest(), 'Wrong int8 launcher')
    host = json.loads((directory / 'host-end.json').read_text())
    require(not (directory / 'guard-stop.txt').exists() and 0 < host['peak_footprint'] <= 24 * 2**30,
            'Guard failure or peak footprint over budget')
    reduced = reduction((directory / 'server.log').read_text(), 'int8' if arm == 'candidate' else 'float')
    require(reduced is None or reduced >= .10, 'Index reduction below gate')
    return dict(arm=arm, peak_footprint=host['peak_footprint'], minimum_index_reduction=reduced)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    admission = modes.add_parser('verify')
    for key in ('root','released','harness','checkpoint'):
        admission.add_argument(key, type=Path)
    grade = modes.add_parser('check'); grade.add_argument('directory',type=Path); grade.add_argument('arm', choices=['control','candidate'])
    args = parser.parse_args()
    if args.mode == 'verify': verify_inputs(args.root,args.released,args.harness,args.checkpoint)
    else: print(json.dumps(check(args.directory,args.arm), indent=2))

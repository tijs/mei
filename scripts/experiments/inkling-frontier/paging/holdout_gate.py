"""Reject wrong binaries, missing compact-index activation and guard failures before grading."""
import argparse
import json
from pathlib import Path
from index_timing import PLAN, reduction, require, verify


def verify_inputs(root, released, harness, checkpoint):
    hashes = json.loads(Path(__file__).with_name('build-observed.json').read_text())['artifact_sha256']
    verify(root, {k: v for k, v in hashes.items() if k.startswith('paging-private/build/release/')})
    verify(released.parent, PLAN['package'])
    verify(harness, PLAN['driver'])
    verify(checkpoint, PLAN['checkpoint'])


def check(directory, arm):
    run = json.loads((directory / 'run.json').read_text())
    require(run['pages'] == 24 and run['policy_receipt_sha256'], 'Missing frozen 24-page policy')
    require(run['metal_sha256'] == PLAN['package']['mlx.metallib'], 'Unexpected metallib')
    require(run['config_sha256'] == PLAN['checkpoint']['config.json'] and
            run['tokenizer_sha256'] == PLAN['checkpoint']['tokenizer.json'], 'Checkpoint mismatch')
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

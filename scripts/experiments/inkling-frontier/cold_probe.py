"""Run each C1 raw-prefill control in a fresh supervised XCTest process (no cache restore)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from cartridge_oracle import cases, grade, prepare, tokenizer
from control import require, verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'bundle', 'guard', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    args = p.parse_args()
    model, bundle, guard, out = (x.resolve() for x in (args.checkpoint, args.bundle, args.guard, args.output))
    require(bundle.is_dir() and bundle.suffix == '.xctest', 'Need built Inkling2FocusedTests.xctest')
    require(not out.exists(), 'Choose a new receipt directory')
    plan = json.loads(Path(__file__).with_name('control.json').read_text())
    verify(model, plan['checkpoint'])
    verify(guard.parent, {guard.name: '7388f00df9880e464aa4efbed8db218ec88b6755251adb2507578ec15ce8ac2b'})
    files = json.loads((model/'checksums.json').read_text())
    verify(model, {name: item['sha256'] for name, item in files.items()})
    tok = tokenizer(model)
    prepare(tok, out)
    env = {k: os.environ[k] for k in ('HOME','PATH','TMPDIR','LANG','DEVELOPER_DIR') if k in os.environ}
    env['DEVELOPER_DIR'] = env.get('DEVELOPER_DIR','/Applications/Xcode.app/Contents/Developer')
    xctest = subprocess.check_output(['xcrun','-f','xctest'], env=env, text=True).strip()
    exe = bundle/'Contents/MacOS'/bundle.stem
    with exe.open('rb') as f: identity = hashlib.file_digest(f, 'sha256').hexdigest()
    (out/'identity.json').write_text(json.dumps({'xctest_path':str(bundle),'xctest_sha256':identity,
        'checkpoint_manifest_sha256':plan['checkpoint']['checksums.json']}, indent=2)+'\n')
    stop_id = tok.convert_tokens_to_ids('<|content_model_end_sampling|>')
    require(stop_id == 200006, 'Unexpected end-sampling token')
    for name, _, _ in cases():
        path = out/name
        probe_env = dict(env, VMLX_INKLING_FULL_PROBE='1', VMLX_INKLING_PROBE_MAX_GREEDY='256',
                         VMLX_INKLING_PROBE_STOP_ID=str(stop_id), VMLX_INKLING_PROBE_MODEL=str(model),
                         VMLX_INKLING_PROBE_TOKENS=str(path/'ids.json'), VMLX_INKLING_PROBE_OUTPUT=str(path/'raw'),
                         BENCH_ADMITTED_CONFIG_SHA256=plan['checkpoint']['config.json'])
        subprocess.run([sys.executable, guard, '--out', path/'guard', '--deadline','600','--', xctest,'-XCTest',
                        'Inkling2FocusedTests.InklingFullWeightProbeTests/testPinnedFullWeightLogitDump', bundle], env=probe_env, check=True)
        log = (path/'guard/stdout.log').read_text()
        require('testPinnedFullWeightLogitDump]'+"' passed" in log and 'Executed 1 test, with 0 failures' in log, 'Native probe missing or skipped')
    verdict = grade(tok,out)
    (out/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n')
    require(all(v['passed'] for v in verdict.values()), 'Cold raw attribution failed: stop before any mount')


if __name__ == '__main__':
    main()

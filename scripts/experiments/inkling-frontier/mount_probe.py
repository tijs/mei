"""Qualify private cartridge mounts against cold C1 visible answers; no serving changes."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
from cold_probe import tokenizer, prepare, cases, require, verify
from cartridge_oracle import visible_answer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','bundle','guard','output','cold'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args(); model,bundle,guard,out,cold=(x.resolve() for x in (a.checkpoint,a.bundle,a.guard,a.output,a.cold))
    plan=json.loads(Path(__file__).with_name('control.json').read_text());verify(model,plan['checkpoint']);verify(model,{n:v['sha256'] for n,v in json.loads((model/'checksums.json').read_text()).items()}); verify(guard.parent,{guard.name:'7388f00df9880e464aa4efbed8db218ec88b6755251adb2507578ec15ce8ac2b'})
    oracle=json.loads((cold/'verdict.json').read_text());require(hashlib.sha256((cold/'verdict.json').read_bytes()).hexdigest()==json.loads(Path(__file__).with_name('cold-result.json').read_text())['verdict_sha256'],'Unverified C1 reference')
    tok=tokenizer(model);prepare(tok,out); xctest=subprocess.check_output(['xcrun','-f','xctest'],text=True).strip(); summary={}
    for name,_,expected in cases():
        path=out/name;env={k:os.environ[k] for k in ('HOME','LANG','TMPDIR','DEVELOPER_DIR','PATH') if k in os.environ};env.update(VMLX_INKLING_FULL_PROBE='1',VMLX_INKLING_CARTRIDGE_PROBE='1',VMLX_INKLING_PROBE_MODEL=str(model),VMLX_INKLING_PROBE_TOKENS=str(path/'ids.json'),VMLX_INKLING_PROBE_OUTPUT=str(path/'run'),BENCH_ADMITTED_CONFIG_SHA256=plan['checkpoint']['config.json'])
        if name=='edited-prefix':
            donor=out/'near-twin/ids.json';tokens=json.loads((path/'ids.json').read_text());old=json.loads(donor.read_text());prefix=tok.encode('<|message_model|>',add_special_tokens=False);seam=tokens.index(prefix[0]);require(tokens[seam:]==old[seam:],'Nonmatching file span');env.update(VMLX_INKLING_SPLICE_SOURCE=str(donor),VMLX_INKLING_SPLICE_SEAM=str(seam))
        subprocess.run([sys.executable,guard,'--out',path/'guard','--deadline','900','--',xctest,'-XCTest','Inkling2FocusedTests.InklingFullWeightProbeTests/testPinnedFullWeightLogitDump',bundle],env=env,check=True)
        require('Executed 1 test, with 0 failures' in (path/'guard/stdout.log').read_text(),'Test not executed')
        r=json.loads((path/'run/cartridge-result.json').read_text());answer=lambda ids:visible_answer(tok.decode(ids,skip_special_tokens=False));require(r['status']=='completed' and all(m['ids_equal'] and m['first_8_logits_bit_exact'] for m in r['mounts']), 'Same-prefix restore differed')
        summary[name]={'raw_visible':answer(r['greedy_ids']), 'expected':expected, 'raw_equals_c1_ids':r['greedy_ids']==oracle[name]['greedy_ids'], 'mounts':r['mounts'],**{k:r[k] for k in ('prefix_tokens','tail','raw_prefix_s','encode_s','write_s','cartridge_bytes','payload_sha256','warm_to_first_id_s')}}
        for row in r.get('changed_prefix_splice',[]):
            summary[name].setdefault('splice',[]).append({**{k:row[k] for k in ('tail','seam','initial_logits_bit_exact','max_abs_logit_delta','first_greedy_mismatch')},'visible':answer(row['greedy_ids']),'raw_visible':answer(row['raw_ids'])})
        (out/'verdict.json').write_text(json.dumps(summary,indent=2)+'\n'); require(summary[name]['raw_visible']==expected,'Raw split attribution failed')
if __name__=='__main__':main()

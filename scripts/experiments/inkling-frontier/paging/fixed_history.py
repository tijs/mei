"""Prepare paired B0 histories and report teacher-forced full-vocabulary KL (float || int8)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def prepare(root, model, out):
    from tokenizers import Tokenizer
    here = Path(__file__).resolve().parents[1]
    plan = json.loads((here/'control.json').read_text())
    tok = model/'tokenizer.json'
    if hashlib.sha256(tok.read_bytes()).hexdigest() != plan['checkpoint']['tokenizer.json']:
        raise ValueError('wrong tokenizer')
    dataset = json.loads((root/'b0-live/pages-24/dataset.json').read_text())
    tokenizer = Tokenizer.from_file(str(tok)); out.mkdir()
    for name, frozen in plan['cases'].items():
        case, = [c for c in dataset['cases'] if c['case'] == name+'-0']
        text = dataset['prefix'][:case['prefix_character_end']] + case['suffix']
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) != frozen['prompt_tokens'] or hashlib.sha256(text.encode()).hexdigest() != frozen['prompt_sha256']:
            raise ValueError('different B0 history')
        # Common teacher suffix, never either candidate's sampled next token.
        suffix = ', '.join(frozen['expected']) + '\nThe ledger entry has been verified against the source.'
        forced = tokenizer.encode(suffix, add_special_tokens=False).ids
        if not 8 <= len(forced) <= 48: raise ValueError('bad teacher length')
        (out/(name+'.json')).write_text(json.dumps(dict(prompt=ids, forced=forced)))


def grade(a,b):
    if a.shape != b.shape or a.ndim != 2 or not a.size: raise ValueError('different or empty histories')
    if not (np.isfinite(a).all() and np.isfinite(b).all()): raise ValueError('nonfinite logits')
    def logp(x):
        x = x.astype('float64'); x -= x.max(1,keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))
    p,q = logp(a),logp(b); kl = (np.exp(p)*(p-q)).sum(1)
    if min(kl)<-1e-12: raise ValueError('invalid KL')
    kl = np.maximum(0,kl)
    return dict(n=len(kl), kl_per_position=kl.tolist(), mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                worst_position=int(kl.argmax()), top1_changes=np.flatnonzero(a.argmax(1)!=b.argmax(1)).tolist())


def report(out):
    # Use the same hash-checked activation parser used by the timing gate.
    from index_timing import reduction
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'draft'))
    from compare_proposal import load
    fixtures=sorted((out/'inputs').glob('*.json'))
    if len(fixtures)!=2: raise ValueError('missing lengths')
    result={}
    for fixture in fixtures:
        name=fixture.stem; f=json.loads(fixture.read_text()); rows={}; evidence={}
        for mode in ('float','int8'):
            run=out/(mode+'-'+name); path=run/'logits.safetensors'; guard=json.loads((run/'guard/outcome.json').read_text())
            if guard['guard_stop'] or guard['returncode']!=0: raise ValueError('host guard failed')
            reduction((run/'guard/stdout.log').read_text(),mode)
            tensors=load(path)
            if tensors['forced'].tolist()!=f['forced'] or tensors['logits'].shape!=(len(f['forced'])+1,200058): raise ValueError('different teacher input or vocabulary')
            rows[mode]=tensors['logits']; evidence[mode]=hashlib.sha256(path.read_bytes()).hexdigest()
        result[name]=dict(**grade(rows['float'],rows['int8']), sha256=evidence, fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    prep=s.add_parser('prepare');prep.add_argument('root',type=Path);prep.add_argument('model',type=Path);prep.add_argument('out',type=Path)
    g=s.add_parser('report');g.add_argument('out',type=Path);a=p.parse_args()
    if a.mode=='prepare':prepare(a.root,a.model,a.out)
    else:print(json.dumps(report(a.out),indent=2))

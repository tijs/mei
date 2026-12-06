"""Independent Python MLX replay: real Q4 target and trained BF16 draft, no Swift vectors as input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

HERE=Path(__file__).resolve().parent

def digest(file):
    with file.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def check(ok,msg):
    if not ok: raise ValueError(msg)

def reference(model_dir,sidecar,base,out):
    import mlx.core as mx
    import mlx.nn as nn
    out.mkdir(exist_ok=False)
    plan=json.loads((HERE.parent/'control.json').read_text()); files=json.loads((model_dir/'checksums.json').read_text()); source=json.loads((HERE/'reference-source.json').read_text())
    for key,sha in plan['checkpoint'].items(): check(digest(model_dir/key)==sha,'checkpoint drift: '+key)
    for k in sorted(model_dir.glob('model-*.safetensors')): check(digest(k)==files[k.name]['sha256'],'shard drift: '+k.name)
    for k,h in source.items(): check(digest(base/k)==h,'reference source drift: '+k)
    ident=json.loads((HERE.parent/'draft-weight-identity.json').read_text()); check(digest(sidecar/'model.safetensors')==ident['weight_sha256'],'draft weight drift')
    mx.set_default_device(mx.gpu);mx.set_cache_limit(536870912);mx.set_memory_limit(24051816857);mx.set_wired_limit(22333829963)
    for name in ('mlx_vlm','mlx_vlm.models','mlx_vlm.models.inkling','mlx_vlm.models.inkling2','mlx_vlm.quantization','mlx_vlm.speculative','mlx_vlm.speculative.drafters','mlx_vlm.speculative.drafters.qwen3_dflash','mlx_vlm.speculative.drafters.dflash2'):
        pkg=types.ModuleType(name);pkg.__path__=[str(base.joinpath(*name.split('.')[1:]))];sys.modules[name]=pkg
    from mlx_vlm.models.inkling2.language import LanguageModel
    from mlx_vlm.models.inkling2.config import TextConfig
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear
    from mlx_vlm.speculative.drafters.dflash2.dflash2 import DFlash2DraftModel
    from mlx_vlm.speculative.drafters.dflash2.config import DFlash2Config
    c=json.loads((model_dir/'config.json').read_text()); model=LanguageModel(TextConfig.from_dict(c['text_config'])); w={}
    for p in sorted(model_dir.glob('model-*.safetensors')):
        for k,v in mx.load(str(p)).items():
            if k.startswith('language_model.'):
                k=k.removeprefix('language_model.');check(k not in w,'duplicate key');w[k]=v
    check(len(w)==853,'unexpected Q4 tensor inventory')
    for i in range(24):
        for name in ('gate_proj','up_proj','down_proj'):
            path=f'model.layers.{i}.mlp.switch_mlp.{name}';q=c['quantization']['language_model.'+path];layer=QuantizedSwitchLinear.__new__(QuantizedSwitchLinear);nn.Module.__init__(layer)
            layer.weight=w[path+'.weight'];layer.scales=w[path+'.scales'];layer.biases=None;layer.group_size,layer.bits,layer.mode=q['group_size'],q['bits'],q['mode']
            if layer.mode=='nvfp4': layer=ScaledQuantizedSwitchLinear(layer,w[path+'.weight_scale_2'],'weight_scale_2')
            model.model.layers[i].mlp.switch_mlp[name]=layer
    for name,cls,owner in [('model.embed_tokens',nn.QuantizedEmbedding,model.model),('lm_head',nn.QuantizedLinear,model)]:
        q=c['quantization']['language_model.'+name];check(q==dict(mode='affine',bits=4,group_size=64),'unexpected vocabulary precision')
        layer=cls.__new__(cls);nn.Module.__init__(layer);layer.bits=4;layer.group_size=64;layer.mode='affine'
        for attr in ('weight','biases','scales'): setattr(layer,attr,w[name+'.'+attr])
        if cls is nn.QuantizedEmbedding: layer.num_embeddings,layer.dims=201024,2304
        setattr(owner,name.split('.')[-1],layer)
    model.load_weights(list(w.items()),strict=True);del w;model.eval();mx.eval(model.parameters())
    cfg=json.loads((sidecar/'config.json').read_text()); d=cfg['dflash_config'];check(d['target_layer_ids']==[5,23,41,48] and d['selector_softcap_mode']=='after_correction' and cfg['num_target_layers']==48,'sidecar contract drift')
    # The archived Python validator counts capture sites, excluding its upper bound.
    # Model still runs exactly 48 visits. Site 48 is final norm; not a 49th transformer layer.
    draft=DFlash2DraftModel(DFlash2Config.from_dict({**cfg,'num_target_layers':49})); weights=draft.sanitize(mx.load(str(sidecar/'model.safetensors')));draft.load_weights(list(weights.items()),strict=True);del weights;draft.eval();mx.eval(draft.parameters())
    ids=mx.array([[1,2,3]],mx.int32)
    # Python captures ENTERING visit i; at these three non-reset boundaries the previous
    # visit's outgoing residual is the same tensor. Save both conventions to expose errors.
    final,taps=model.model(ids,cache=model.make_cache(),capture_layer_ids=[5,6,23,24,41,42,48]);features=mx.concatenate([taps[1],taps[3],taps[5],taps[6]],axis=-1)
    anchor=mx.argmax(model._logits_from_norm(final)[0,-1]).item();block=mx.array([[anchor]+[200056]*7],mx.int32)
    arrays={'features':features,'incoming':mx.concatenate([taps[0],taps[2],taps[4],taps[6]],axis=-1),'block':block};summary={}
    # Exercise both explicit embed contracts, never choose one by whichever happens to match.
    for tag,embed in [('normalized_target_input',model.model.embed),('raw_embedding_table',model.model.embed_tokens)]:
        draft.embed_tokens=embed;hidden=draft._hidden(block,features,draft.make_cache())[:,1:];logits=model.lm_head(hidden.astype(mx.float32))[...,:200058];sel=draft.candidate_selector
        candidates=mx.argpartition(logits,-16,axis=-1)[...,-16:];unaries=mx.take_along_axis(logits,candidates,axis=-1);projected=sel.hidden_projection(hidden);prev=block[:,0];tokens=[]
        for i in range(7):
            edge=mx.sum(sel.predecessor_codebook(prev)[:,None]*projected[:,i,None]*sel.successor_codebook(candidates[:,i]),axis=-1)
            corrected=(unaries[:,i]+edge).astype(mx.float32);j=mx.argmax(mx.tanh(corrected/30)*30,axis=-1);prev=mx.take_along_axis(candidates[:,i],j[:,None],axis=-1)[:,0];tokens.append(prev)
        proposal=mx.stack(tokens,axis=1);check(mx.all(mx.isfinite(logits)).item() and logits.shape==(1,7,200058),'invalid logits');summary[tag]=proposal.tolist();arrays.update({tag+'_'+key:value for key,value in [('hidden',hidden),('unary',logits),('proposal',proposal)]})
    mx.save_safetensors(str(out/'reference.safetensors'),arrays);(out/'result.json').write_text(json.dumps(dict(prompt=[1,2,3],anchor=anchor,proposals=summary,peak_bytes=mx.get_peak_memory(),mlx=mx.__version__,sha256=digest(out/'reference.safetensors')),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('model_dir','sidecar','base','out'): p.add_argument(k,type=Path)
    a=p.parse_args();reference(a.model_dir,a.sidecar,a.base,a.out)

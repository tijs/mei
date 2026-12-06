"""Inventory the publisher safetensors without materializing tensors; never infer lost bits."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct


def audit(source, config):
    with source.open('rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        if not 0 < length < 64 << 20:
            raise ValueError('invalid safetensors header length')
        header = f.read(length)
    capacity = source.stat().st_size - 8 - length
    tensors = json.loads(header)
    loop = config['text_config']['loop_config']
    n = config['text_config']['num_hidden_layers']
    start,end,passes = (loop[k] for k in ('core_start','core_end','num_passes'))
    if (start,end,n,passes) != (6,18,24,3):
        raise ValueError('not the supported Inkling loop')
    roles, packing, experts, ranges, inventory = Counter(), Counter(), {}, [], {}
    for key, tensor in tensors.items():
        if key == '__metadata__':
            continue
        lo,hi = tensor['data_offsets']; dtype=tensor['dtype']
        if not 0 <= lo < hi <= capacity:
            raise ValueError(f'bad payload range: {key}')
        ranges.append((lo,hi))
        match = re.match(r'^model\.llm\.layers\.(\d+)\.',key)
        role = 'non-layer'
        if match:
            layer=int(match[1]); role = 'prelude' if layer < start else 'core' if layer < end else 'coda'
            if not 0 <= layer < n:
                raise ValueError(f'unknown physical layer: {layer}')
            if role == 'core' and key.endswith(('.mlp.experts.w13_weight','.mlp.experts.w2_weight')):
                experts[key] = dtype
        roles[role] += hi-lo; packing[dtype] += 1
        inventory[key] = {'role':role,'dtype':dtype,'shape':tensor['shape'],'bytes':hi-lo}
    cursor = 0
    for lo,hi in sorted(ranges):
        if lo != cursor:
            raise ValueError('unexpected overlap or gap in safetensors payload')
        cursor=hi
    if cursor != capacity or len(experts) != 2*(end-start):
        raise ValueError('incomplete Inkling inventory')
    return {'header_sha256':hashlib.sha256(header).hexdigest(),'role_bytes':roles,
            'dtype_counts':packing,'core_expert_dtypes':Counter(experts.values()),
            'all_core_experts_bf16':all(d=='BF16' for d in experts.values()),'inventory':inventory}


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path); ap.add_argument('config',type=Path)
    ap.add_argument('--inventory',type=Path)
    args=ap.parse_args(); result=audit(args.source,json.loads(args.config.read_text()))
    inventory=result.pop('inventory')
    if args.inventory:
        with args.inventory.open('x') as out: json.dump(inventory,out,indent=2,sort_keys=True)
    print(json.dumps(result,indent=2,sort_keys=True))

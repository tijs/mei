"""Offline D1 metadata check. Does not execute repository code or load any model tensors."""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import struct

DONOR = 'incoai/Inkling-2-Mini-DFlash2@4f9088ea66c21f2b99ed657d1941c306b03e84d2'


WEIGHT_SHA256 = '217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee'


def require(value, message):
    if not value:
        raise ValueError(message)


def inspect(target, config, header):
    text = target['text_config']
    loop = text['loop_config']
    require((text['model_type'], text['num_hidden_layers'], loop['core_start'], loop['core_end'], loop['num_passes']) ==
            ('inkling2_loop_text', 24, 6, 18, 3), 'wrong target visit schedule')
    require(config['hidden_size'] == text['hidden_size'] == 2304 and
            config['vocab_size'] == text['vocab_size'] == 201024 and text['unpadded_vocab_size'] == 200058,
            'wrong target dimensions')
    dc = config['dflash_config']
    require(dc['target_layer_ids'] == [5, 23, 41, 48] and config['num_target_layers'] == 48, 'wrong target features')
    require(config['layer_types'] == ['sliding_attention'] * 5 and config['sliding_window'] == 2048,
            'wrong draft window')
    require(dc['mask_token_id'] == 200056 and dc['selector_top_k'] == 16 and dc['selector_rank'] == 256
            and dc['block_size'] == 8 and dc['selector_softcap_mode'] == 'after_correction'
            and dc['final_logit_softcapping'] == text['final_logit_softcapping'] == 30, 'wrong selector contract')
    shapes = {'fc.weight': [2304, 9216], 'hidden_norm.weight': [2304], 'norm.weight': [2304],
              'candidate_selector.hidden_projection.weight': [256, 2304],
              'candidate_selector.predecessor_codebook': [201024, 256], 'candidate_selector.successor_codebook': [201024, 256]}
    for i in range(5):
        layer = {'input_layernorm.weight': [2304], 'post_attention_layernorm.weight': [2304],
                 'self_attn.q_norm.weight': [128], 'self_attn.k_norm.weight': [128],
                 'self_attn.q_proj.weight': [4096, 2304], 'self_attn.o_proj.weight': [2304, 4096],
                 'self_attn.k_proj.weight': [1024, 2304], 'self_attn.v_proj.weight': [1024, 2304],
                 'mlp.down_proj.weight': [2304, 6912], 'mlp.up_proj.weight': [6912, 2304], 'mlp.gate_proj.weight': [6912, 2304]}
        for kind in ('attention_conv', 'mlp_conv'):
            layer[kind + '.base_kernel'] = [2, 2, 2304]
            layer[kind + '.kernel_projection.weight'] = [576, 2304]
        shapes.update({f'layers.{i}.{k}': v for k, v in layer.items()})
    entries = {k: v for k, v in header.items() if k != '__metadata__'}
    require(entries.keys() == shapes.keys(), 'draft tensor names differ')
    end = 0
    for k, v in sorted(entries.items(), key=lambda e: e[1]['data_offsets'][0]):
        require(v['dtype'] == 'BF16' and v['shape'] == shapes[k], f'wrong tensor: {k}')
        require(v['data_offsets'] == [end, end + 2 * prod(shapes[k])], f'wrong byte range: {k}')
        end = v['data_offsets'][1]
    return {'donor': DONOR, 'declared_weight_bytes': end, 'bf16_tensors': len(entries),
            'valid_token_id_limit_exclusive': text['unpadded_vocab_size'], 'capture': ['visit:5', 'visit:23', 'visit:41', 'final_norm'],
            'metadata_only': True, 'serving_qualified': False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('target', type=Path, help='released Q4 model directory')
    ap.add_argument('config', type=Path, help='pinned sidecar config.json')
    ap.add_argument('weights', type=Path, help='safetensors file (or header JSON from that file)')
    a = ap.parse_args()
    plan = json.loads(Path(__file__).with_name('control.json').read_text())
    for name in ('config.json', 'tokenizer.json'):
        require(hashlib.sha256((a.target / name).read_bytes()).hexdigest() == plan['checkpoint'][name], 'target identity: ' + name)
    require(hashlib.sha256(a.config.read_bytes()).hexdigest() == 'd094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa', 'draft config identity')
    digest = None
    if a.weights.suffix == '.json':
        h = json.loads(a.weights.read_bytes())
    else:
        with a.weights.open('rb') as f:
            length, = struct.unpack('<Q', f.read(8))
            require(2 <= length <= 2**20, 'unsafe header length')
            h = json.loads(f.read(length))
            require(a.weights.stat().st_size == 8 + length + 989966848, 'truncated or oversized file')
            f.seek(0)
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
            require(digest == WEIGHT_SHA256, 'draft weight identity')
    report = inspect(json.loads((a.target / 'config.json').read_bytes()), json.loads(a.config.read_bytes()), h)
    if digest:
        report.update(metadata_only=False, weight_sha256=digest, numeric_parity_tested=False)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

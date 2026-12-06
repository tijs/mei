"""CPU-only D1 parity check. Freeze the binding and tolerances before either run."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

# Source binder selects inner.embed_tokens, not inner.embed. Normalized-table and
# entering-visit outputs are diagnostics only; never choose the closest control.
TAG = 'raw_embedding_table_'
GEOMETRY = dict(block=(1, 8), features=(1, 3, 9216), hidden=(1, 7, 2304),
                unary=(1, 7, 200058), proposal=(1, 7))
ATOL, RTOL = 1e-4, 1e-3

def load(path):
    with path.open('rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        if length > 1024**2: raise ValueError('oversize header')
        header = json.loads(f.read(length)); data = f.read()
    result = {}
    types = dict(I32='<i4', I64='<i8', U32='<u4', BF16='<u2', F16='<f2', F32='<f4')
    for key, desc in header.items():
        if key == '__metadata__': continue
        start, end = desc['data_offsets']; dtype = types[desc['dtype']]
        if not 0 <= start <= end <= len(data): raise ValueError(key + ': invalid range')
        v = np.frombuffer(data[start:end], dtype=dtype).reshape(desc['shape'])
        if desc['dtype'] == 'BF16': v = (v.astype('<u4') << 16).view('<f4')
        result[key] = v
    return result

def grade(native, ref, geometry=GEOMETRY):
    checks = {}; passed = True
    for k, shape in geometry.items():
        a, b = native[k], ref[k if k in ('block','features') else TAG+k]
        if a.shape != shape or b.shape != shape: raise ValueError(k + ': wrong shape')
        if k in ('block','proposal'):
            if a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu': raise ValueError(k + ': not IDs')
            good = (a == b) & (a >= 0) & (a < 200058); detail = dict(native=a.tolist(), reference=b.tolist())
        else:
            if a.dtype.kind != 'f' or b.dtype.kind != 'f': raise ValueError(k + ': not activations')
            if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)): raise ValueError(k + ': nonfinite')
            a, b = a.astype('f8'), b.astype('f8'); diff = abs(a-b)
            good = diff <= ATOL + RTOL * abs(b); detail = dict(max_abs=float(diff.max()), rms=float(np.sqrt((diff**2).mean())))
        miss = np.argwhere(~good); passed &= not len(miss)
        checks[k] = dict(mismatches=len(miss), first=None if not len(miss) else miss[0].tolist(), **detail)
    return dict(passed=bool(passed), atol=ATOL, rtol=RTOL, embedding='raw_embedding_table', checks=checks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('native','reference','output'): p.add_argument(k,type=Path)
    a=p.parse_args(); r=grade(load(a.native),load(a.reference))
    r['sha256'] = {k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest() for k in ('native','reference')}
    with a.output.open('x') as out: json.dump(r,out,indent=2); print(file=out)
    return 0 if r['passed'] else 1

if __name__ == '__main__': raise SystemExit(main())

"""Measure actual research page bytes and decode error, not server throughput or device IO."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from page_packet import encode,read_page


def measure(source,root):
    hashes=json.loads((source/'numeric-sha256.json').read_text()); files=sorted((source/'numeric').glob('*.json'))
    rows=[]; seen=set(); scalar=None
    for info in files:
        f32=info.with_suffix('.f32')
        for path in (info,f32):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=hashes[str(path.relative_to(source))]: raise ValueError('capture changed')
        meta=json.loads(info.read_text()); n,visit,count=meta['heads'],meta['visit'],meta['count']
        if n!=8 or (visit,count) in seen: raise ValueError('incompatible capture')
        seen.add((visit,count)); owner=hashlib.sha256(info.read_bytes()+bytes.fromhex(hashes[str(f32.relative_to(source))])).digest()
        keys,values=np.fromfile(f32,'<f4').reshape(2,8,1024,128)
        # Captures export Float32 views; refuse if exact native bytes cannot be reconstructed.
        scalar='bf16' if all(not np.any(x.view('<u4')&0xffff) for x in (keys,values)) else 'f16'
        binding=scalar,n,1024,visit,1,owner; measurements={}
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for fmt in ('native','q4','u3'):
                t=time.perf_counter(); packet=encode(keys,values,fmt,*binding);write=Path(tmp)/fmt
                with write.open('xb') as f: f.write(packet)
                write_ms=(time.perf_counter()-t)*1e3; size=write.stat().st_size
                t=time.perf_counter()
                with write.open('rb') as f: restored,expanded=read_page(f,fmt,*binding); nread=f.tell()
                read_ms=(time.perf_counter()-t)*1e3
                if size!=nread or restored.tobytes()!=keys.tobytes(): raise ValueError('read ledger/key parity')
                delta=expanded.astype('f8')-values
                if fmt=='native' and np.any(delta): raise ValueError('native value mismatch')
                measurements[fmt]=dict(file_bytes=size,read_bytes=nread,expanded_array_bytes=expanded.nbytes,
                    build_write_ms=write_ms,warm_read_expand_ms=read_ms,rmse=float(np.sqrt((delta**2).mean())),max_abs=float(abs(delta).max()))
        rows.append(dict(visit=visit,count=count,page=1,type=scalar,measurements=measurements))
    visits={5,11,17,23,29,35,41,47}
    if not seen or any({v for v,c in seen if c==count}!=visits for _,count in seen): raise ValueError('incomplete visit capture')
    return dict(capture_receipt_sha256=hashlib.sha256((source/'numeric-sha256.json').read_bytes()).hexdigest(),pages=rows,
                scope='One real far page per visit, warm local research files. Not physical SSD throughput, live attention, or answer quality.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    r=measure(args.capture,args.output.parent)
    with args.output.open('x') as out: json.dump(r,out,indent=2); print(file=out)

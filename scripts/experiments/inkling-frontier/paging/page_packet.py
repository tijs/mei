"""Research-only P9 file record. Not readable by Mei's native spill cache.

Exactly one complete far page, fixed keys and either native, Q4_0, or U3
values. Callers supply the expected identity, format and geometry on read.
No format autodetection or substitution. Offsets are head/token/channel order.
"""
import hashlib
import hmac
import struct

import numpy as np

# Magic, version, value format, key/value scalar type, reserved, heads, tokens,
# visit, logical page, request/model binding (caller-supplied SHA-256).
HEADER = struct.Struct('<4sBBBBHHII32s')
CHECK = 32
CODES = {'native': (0, 256), 'q4': (1, 72), 'u3': (2, 50)}
TYPES = {'bf16': 1, 'f16': 2}


def descriptor(fmt, scalar, heads, tokens, visit, page, owner):
    if fmt not in CODES or scalar not in TYPES or not 1 <= heads <= 8 or not 1 <= tokens <= 1024:
        raise ValueError('unsupported page format or geometry')
    if not 0 <= visit < 48 or not 0 <= page < 2**32 or not isinstance(owner, bytes) or len(owner) != 32:
        raise ValueError('invalid binding')
    return HEADER.pack(b'MFP9', 1, CODES[fmt][0], TYPES[scalar], 0, heads, tokens, visit, page, owner)


def native_bytes(rows, scalar):
    a = np.asarray(rows, dtype='<f4')
    if scalar == 'bf16':
        u = a.view('<u4')
        if np.any(u & 0xffff): raise ValueError('not losslessly representable in BF16')
        return (u >> 16).astype('<u2').tobytes()
    b = a.astype('<f2')
    if not np.array_equal(a,b.astype('<f4')): raise ValueError('not losslessly representable in FP16')
    return b.tobytes()


def q4_rows(v):
    # Use binary64 like the independent scalar implementation, including ties.
    x = v.astype('f8').reshape(-1,4,32)
    d = np.take_along_axis(x,abs(x).argmax(-1)[...,None],axis=-1) / -8.
    q = np.clip(np.floor(np.divide(x,d,out=np.zeros_like(x),where=d!=0)+8.5),0,15).astype('u1')
    scale = d.astype('<f2'); n = len(x)
    if not np.all(np.isfinite(scale)): raise ValueError('unrepresentable Q4 scale')
    packet = np.concatenate((scale.view('u1'), q[:,:,:16] | (q[:,:,16:]<<4)),axis=-1)
    decoded = (scale.astype('f8')*(q.astype('i2')-8)).reshape(n,128)
    return packet.reshape(n,72), decoded


def encode(keys, values, fmt, scalar, heads, tokens, visit, page, owner):
    header = descriptor(fmt, scalar, heads, tokens, visit, page, owner)
    shape = (heads,tokens,128)
    if any(a.shape != shape or a.dtype != np.dtype('<f4') or not np.isfinite(a).all() for a in (keys,values)):
        raise ValueError('expected finite Float32 view of native page')
    k = native_bytes(keys,scalar); native = native_bytes(values,scalar)
    if fmt == 'native': v = native
    else:
        q4, x = q4_rows(values)
        if fmt == 'q4': v = q4.tobytes()
        else:
            d = (0.88 * abs(x).max(axis=-1,keepdims=True) / 3.5).astype('<f2'); s = d.astype('f8')
            if not np.isfinite(d).all() or np.any((s/2).astype('<f2').astype('f8')*2 != s):
                raise ValueError('unrepresentable U3 scale')
            q = np.clip(np.floor(np.divide(x,s,out=np.zeros_like(x),where=s!=0)+4),0,7).astype('u1')
            bits = ((q[...,None] >> np.arange(3,dtype='u1')) & 1).reshape(len(x),384)
            v = np.concatenate((d.view('u1'),np.packbits(bits,axis=-1,bitorder='little')),axis=1).tobytes()
    body = header+k+v
    return body+hashlib.sha256(body).digest()


def read_page(stream,fmt,scalar,heads,tokens,visit,page,owner):
    header = descriptor(fmt,scalar,heads,tokens,visit,page,owner); n = heads*tokens
    if stream.read(HEADER.size) != header: raise ValueError('unexpected version, format, geometry or binding')
    size = n*(256+CODES[fmt][1]); body = stream.read(size); checksum = stream.read(CHECK)
    if len(body)!=size or stream.read(1) or not hmac.compare_digest(checksum,hashlib.sha256(header+body).digest()):
        raise ValueError('truncated, extended or damaged page')
    def floats(data):
        if scalar == 'bf16': return (np.frombuffer(data,'<u2').astype('<u4') << 16).view('<f4')
        return np.frombuffer(data,'<f2').astype('<f4')
    key = floats(body[:n*256]); payload = body[n*256:]
    if fmt == 'native': value = floats(payload)
    elif fmt == 'q4':
        rows = np.frombuffer(payload,'u1').reshape(n,4,18); d = rows[:,:,:2].copy().view('<f2').astype('f4')
        q = rows[:,:,2:]; value = d*(np.concatenate((q&15,q>>4),axis=-1).astype('i2')-8)
    else:
        rows = np.frombuffer(payload,'u1').reshape(n,50); d = rows[:,:2].copy().view('<f2').astype('f4')
        if np.any(d<0) or np.any((d/2).astype('<f2').astype('f4')*2!=d): raise ValueError('invalid U3 scale')
        bits = np.unpackbits(rows[:,2:],axis=-1,bitorder='little').reshape(n,128,3)
        q = bits[:,:,0] | bits[:,:,1]<<1 | bits[:,:,2]<<2; value = d*(q.astype('f4')-3.5)
    if not np.isfinite(key).all() or not np.isfinite(value).all(): raise ValueError('nonfinite page')
    shape=(heads,tokens,128)
    return key.reshape(shape),value.reshape(shape)

import hashlib
import io
import sys
import unittest
from pathlib import Path
import numpy as np
from page_packet import encode,read_page,HEADER
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from far_codec import q4,unpack_q4,pack_u3,expand_u3

class PacketTests(unittest.TestCase):
    def setUp(self):
        self.k = np.arange(2*3*128,dtype='<f4').reshape(2,3,128) % 17 - 8
        self.v = (self.k * -1.25).copy(); self.v[0,0]=0
        self.binding=('bf16',2,3,17,5,hashlib.sha256(b'isolated request and bundle').digest())

    def test_formats_agree_with_scalar_and_leave_keys_unchanged(self):
        for t in ('bf16','f16'):
            for fmt in ('native','q4','u3'):
                b=(t,*self.binding[1:]); raw=encode(self.k,self.v,fmt,*b); k,v=read_page(io.BytesIO(raw),fmt,*b)
                self.assertEqual(k.tobytes(),self.k.tobytes())
                for i,row in enumerate(self.v.reshape(-1,128)):
                    p=q4(row.tolist()); pkt=pack_u3(p) if fmt=='u3' else p
                    if fmt!='native':
                        start=HEADER.size+self.k.size*2+i*len(pkt);self.assertEqual(raw[start:start+len(pkt)],pkt)
                    out=unpack_q4(expand_u3(pkt) if fmt=='u3' else p) if fmt!='native' else row
                    np.testing.assert_array_equal(v.reshape(-1,128)[i],out)

    def test_fail_closed(self):
        b=self.binding; raw=encode(self.k,self.v,'u3',*b)
        for offset in (0,4,5,8,HEADER.size, len(raw)-1):
            changed=bytearray(raw);changed[offset]^=1
            with self.assertRaises(ValueError): read_page(io.BytesIO(changed),'u3',*b)
        for other in (raw[:-1],raw+b'0',b''):
            with self.assertRaises(ValueError): read_page(io.BytesIO(other),'u3',*b)
        for binding in [('q4',*b),('u3','f16',*b[1:]),('u3',*b[:-2],4,b[-1]),('u3',*b[:-1],b'0'*32)]:
            with self.assertRaises(ValueError): read_page(io.BytesIO(raw),*binding)

    def test_no_silent_requantization_or_padding(self):
        self.v[0,0,0]=1.00013
        with self.assertRaises(ValueError): encode(self.k,self.v,'u3',*self.binding)
        with self.assertRaises(ValueError): encode(self.k[:1],self.v,'q4',*self.binding)

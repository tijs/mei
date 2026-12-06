import hashlib,json,struct,tempfile,unittest
from pathlib import Path
from cartridge_receipt import cold_payload_digest

class DigestTests(unittest.TestCase):
    def test_hashes_only_tensor_after_authenticating_container(self):
        payload=bytes(800232); head=json.dumps({'logits':{'dtype':'F32','shape':[1,200058],'data_offsets':[0,len(payload)]}}).encode()
        blob=struct.pack('<Q',len(head))+head+payload; digest=lambda b:hashlib.sha256(b).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cold';p.write_bytes(blob)
            self.assertEqual(cold_payload_digest(p,digest(blob)),digest(payload))
            with self.assertRaises(ValueError):cold_payload_digest(p,digest(payload))
            p.write_bytes(blob[:-1]);self.assertRaises(ValueError,cold_payload_digest,p,digest(blob[:-1]))

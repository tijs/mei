"""Small regressions independent of a model download."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import majorana_bundle as bundle
import pack_majorana as packer


class PackTests(unittest.TestCase):
    def test_exact_native_header(self):
        manifest = json.loads(packer.MANIFEST.read_bytes())
        self.assertEqual(len(manifest["weights"]), 30)
        tensors = packer.layout(manifest)
        self.assertEqual(len(tensors), 1674)
        header, ranges = bundle.header(tensors)
        self.assertEqual(
            hashlib.sha256(header).hexdigest(),
            "b9b213aebda3a281dbbd60bd59ff6f5d6d3a7352971ba8216204f1a48fa26d78",
        )
        end = max(ranges[key]["data_offsets"][1] for key in tensors)
        self.assertEqual(len(header) + end, bundle.FILES["model.safetensors"][0])

    def test_duplicate_layer(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            packer.layout({"fixed": {}, "layers": [["weight", "F32", [1], [0, 0]]]})

    def test_reject_damaged_or_linked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "weights"
            expected = {"weights": (3, hashlib.sha256(b"abc").hexdigest())}
            path.write_bytes(b"abc")
            packer.authenticate(root, expected)
            for data in (b"ab", b"abd"):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "weights"):
                    packer.authenticate(root, expected)
            path.unlink()
            (root / "original").write_bytes(b"abc")
            path.symlink_to("original")
            with self.assertRaisesRegex(ValueError, "type"):
                packer.authenticate(root, expected)

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS")
    def test_abort_before_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(
                bundle, "FILES", {"file": (3, hashlib.sha256(b"abc").hexdigest())}
            ):
                with (
                    self.assertRaisesRegex(ValueError, "mismatch"),
                    bundle.staging(root / "out") as stage,
                ):
                    (stage / "file").write_bytes(b"bad")
                with (
                    self.assertRaises(SystemExit),
                    bundle.staging(root / "out") as stage,
                ):
                    (stage / "file").write_bytes(b"abc")
                    bundle.terminate(15, None)
                self.assertEqual(list(root.iterdir()), [])

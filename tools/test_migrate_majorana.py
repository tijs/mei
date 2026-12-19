"""Small offline regression tests for the pinned Majorana importer."""

import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import majorana_bundle as bundle
import migrate_majorana as importer


class MigrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_header_authenticated_before_parsing(self):
        with patch.object(importer, "_read_meta") as reader:
            with self.assertRaisesRegex(ValueError, "header"):
                importer.read_layout(b"GGUF" + b"\xff" * 100)
            reader.assert_not_called()

    def test_short_tensor_read(self):
        with self.assertRaisesRegex(ValueError, "truncated"):
            importer.weights(self.root, io.BytesIO(b"a"), {"x": ("U8", [2], 2, 0)})

    def test_corrupted_output(self):
        file = self.root / "sample"
        with patch.object(
            bundle, "FILES", {"sample": (3, hashlib.sha256(b"abc").hexdigest())}
        ):
            file.write_bytes(b"abc")
            bundle.verify(self.root)
            for data in [b"ab", b"abd", b"abcd"]:
                file.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "sample"):
                    bundle.verify(self.root)

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS")
    def test_concurrent_destination(self):
        stage = self.root / "stage"
        target = self.root / "out"
        stage.mkdir()
        (stage / "file").write_bytes(b"new")
        target.mkdir()
        inode = target.stat().st_ino
        with self.assertRaises(FileExistsError):
            bundle.publish(stage, target)
        self.assertEqual(target.stat().st_ino, inode)
        self.assertEqual(list(target.iterdir()), [])
        link = self.root / "link"
        link.symlink_to(target)
        with self.assertRaises(FileExistsError):
            bundle.publish(stage, link)
        self.assertTrue(link.is_symlink())
        bundle.publish(stage, self.root / "new")
        self.assertEqual((self.root / "new/file").read_bytes(), b"new")

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS")
    def test_preexisting_or_invalid_input(self):
        source = self.root / "model"
        source.write_bytes(b"GGUF")
        with self.assertRaises(FileExistsError):
            importer.migrate(source, source)
        with self.assertRaisesRegex(ValueError, "length"):
            importer.migrate(source, self.root / "new")
        self.assertEqual(list(self.root.iterdir()), [source])
        self.assertEqual(source.read_bytes(), b"GGUF")

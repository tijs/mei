from io import BytesIO
from typing import ClassVar
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import check_model_downloads as audit


class DownloadAuditTests(TestCase):
    model: ClassVar = {"id": "test", "hf_repository": "org/model", "hf_revision": "abc"}
    plan = "mei: $ hf download org/model weights --revision abc --local-dir '/test dir'"

    @patch.object(audit.subprocess, "check_output", return_value=plan)
    def test_removed_revision(self, _cli):
        with (
            patch.object(
                audit.urllib.request,
                "urlopen",
                side_effect=HTTPError(
                    "https://example.invalid", 404, "Not Found", {}, None
                ),
            ),
            self.assertRaisesRegex(HTTPError, "404"),
        ):
            audit.check_model("mei", self.model)

    @patch.object(audit.subprocess, "check_output", return_value=plan)
    def test_missing_selected_file(self, _cli):
        metadata = BytesIO(b'{"sha":"abc","siblings":[{"rfilename":"other","size":1}]}')
        with (
            patch.object(audit.urllib.request, "urlopen", return_value=metadata),
            self.assertRaisesRegex(ValueError, "missing pinned files: weights"),
        ):
            audit.check_model("mei", self.model)

    def test_pin_mismatch_precedes_network(self):
        with (
            patch.object(
                audit.subprocess,
                "check_output",
                return_value=self.plan.replace("abc", "def"),
            ),
            patch.object(audit.urllib.request, "urlopen") as network,
            self.assertRaisesRegex(ValueError, "revision differs"),
        ):
            audit.check_model("mei", self.model)
        network.assert_not_called()

    def probe(self, status, headers, body):
        response = BytesIO(body)
        response.status = status
        response.headers = headers
        with patch.object(audit.urllib.request, "urlopen", return_value=response):
            audit.check_file("org/model", "abc", "weights", 42)

    def test_wrong_range_or_truncated_response(self):
        for status, headers, body in [
            (206, {"Content-Range": "bytes 0-0/43"}, b"x"),
            (206, {"Content-Range": "bytes 0-0/42"}, b""),
            (200, {}, b"short"),
            (200, {"Content-Length": "3"}, b"bad"),
        ]:
            with (
                self.subTest(status=status, headers=headers),
                self.assertRaises(ValueError),
            ):
                self.probe(status, headers, body)

    def test_valid_range_and_small_git_blob(self):
        self.probe(206, {"Content-Range": "bytes 0-0/42"}, b"x")
        self.probe(200, {}, b"x" * 42)

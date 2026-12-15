"""Write the binary distribution's NOTICE from the release's exact SwiftPM Git objects."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

LEGAL_NAME = re.compile(
    r"(?:^|[-_.])(?:licen[cs]es?|notices?|copying|copyright|acknowledg[e]?ments)(?:$|[-_.])",
    re.IGNORECASE,
)
MLX_EMBEDDED_NOTICES = {
    "mlx/backend/metal/kernels/expm1f.h": (b"// Original license", b"/* Compute"),
    "mlx/small_vector.h": (b"// Copyright", b"#pragma once"),
    "mlx/3rdparty/pocketfft.h": (b"This file is part", b"*/"),
}
BORINGSSL_REVISIONS = {
    "f4fa657fc07c4a3741fc0bfd03905d7c84d147af",
    "0226f30467f540a3f62ef48d453f93927da199b6",
    "8eb25be6fa18d475291122887a7bccd3762ff236",
}


def git(repo, *args):
    env = dict(os.environ)
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    return subprocess.check_output(["git", "-C", repo, *args], env=env)


def notices(repo, revision, component, supplemental):
    tree = git(repo, "ls-tree", "-r", "-z", revision)
    found_license = False
    for entry in tree.rstrip(b"\0").split(b"\0"):
        metadata, path = entry.decode().split("\t", 1)
        mode, kind, oid = metadata.split()
        if kind == "commit":
            yield from notices(repo / path, oid, component + "/" + path, supplemental)
        elif mode.startswith("100") and LEGAL_NAME.search(Path(path).name) and not Path(path).name.startswith("."):
            if Path(path).suffix.lower() not in ("", ".txt", ".md", ".rst", ".mit"):
                continue
            content = git(repo, "cat-file", "blob", oid)
            yield f"{component} @ {revision} / {path}", content
            if "/" not in path and path.lower().startswith(("license", "licence", "copying")):
                found_license = True
        elif component == "vmlx-swift/Source/Cmlx/mlx" and path in MLX_EMBEDDED_NOTICES:
            content = git(repo, "cat-file", "blob", oid)
            start, end = MLX_EMBEDDED_NOTICES[path]
            notice = content[content.index(start):content.index(end)]
            if b"DISCLAIM" not in notice:
                raise ValueError(f"Review embedded notice in {path} at {revision}")
            yield f"{component} @ {revision} / {path}", notice
        elif path.endswith("BoringSSL/hash.txt"):
            origin = git(repo, "cat-file", "blob", oid).decode().split()
            upstream = origin[-1]
            if upstream not in BORINGSSL_REVISIONS:
                raise ValueError(f"Review BoringSSL LICENSE for {component} at {upstream}")
            yield f"{component} / google/boringssl @ {upstream} / LICENSE", supplemental.read_bytes()
    if not found_license:
        raise ValueError(f"No top-level license found in {component} at {revision}")


def main(repo, checkouts, output):
    pins = json.loads((repo / "Package.resolved").read_bytes())["pins"]
    supplemental = repo / "docs/third-party/BoringSSL-LICENSE.txt"
    with output.open("wb") as stream:
        stream.write((repo / "NOTICE.md").read_bytes())
        stream.write(b"\n\n")
        stream.write((repo / "THIRD-PARTY-NOTICES.md").read_bytes())
        stream.write(b"\n\n# Dependency licenses and notices\n")
        for pin in sorted(pins, key=lambda p: p["identity"]):
            name = pin["identity"]
            checkout = checkouts / name
            if name == "vmlx-swift" and os.environ.get("MEI_VMLX_CHECKOUT"):
                checkout = Path(os.environ["MEI_VMLX_CHECKOUT"])
            for title, content in notices(checkout, pin["state"]["revision"], name, supplemental):
                stream.write(f"\n\n## {title}\n\n".encode())
                stream.write(content)


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))

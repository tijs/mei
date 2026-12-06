"""Grade each generated function in the pinned read-only fixture sandbox."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

CHECKS = """
import sys
sys.path.insert(0, ".")

from candidate import subtract

assert subtract([], []) == []
assert subtract([(1, 1)], [(0, 3)]) == []
assert subtract([(6, 9), (3, 6), (0, 4)], [(2, 4), (3, 7)]) == [(0, 2), (7, 9)]
assert subtract([(0, 6), (10, 15)], [(4, 12)]) == [(0, 4), (12, 15)]
assert subtract(iter([(2, 3), (0, 2)]), iter([(2, 2)])) == [(0, 3)]
assert subtract([(2, 4), (6, 8)], [(0, 10)]) == []
assert subtract([(2, 8)], [(4, 5), (3, 4), (6, 7)]) == [(2, 3), (5, 6), (7, 8)]
assert subtract([(-10**12, 10**12)], [(0, 1)]) == [(-10**12, 0), (1, 10**12)]
print("CHECKS_PASSED")
"""


def main():
    receipt = Path(sys.argv[1])
    helper = Path("/Volumes/Expansion/mei-eris-20261123/bench/runner/automation_sandbox.py")
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == "a7ca881b664e9b777dc0e7d45f1556130e3d2bd7e57e0325115c98c49842ed7a"
    sys.path.insert(0, str(helper.parent))
    from automation_sandbox import run_python

    choice = json.loads(receipt.read_text())["response"]["choices"][0]
    content = choice["message"].get("content") or ""
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", content, re.S)
    source = fenced[1] if fenced else content
    with tempfile.TemporaryDirectory(prefix="mei-frontier-steering-") as tmp:
        folder = Path(tmp)
        (folder / "candidate.py").write_text(source)
        (folder / "checks.py").write_text(CHECKS)
        result = run_python(folder, "checks.py")
    passed = (
        choice["finish_reason"] != "length"
        and result["returncode"] == 0
        and result["stdout"].strip() == "CHECKS_PASSED"
    )
    print(json.dumps({"passed": passed, "test": result}, indent=2))


if __name__ == "__main__":
    main()

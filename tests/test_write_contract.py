"""Write contract: the result of a file write is always looked at.

save_yaml and copy_yaml return whether the file was written, and save_corners whether the
corner file was (all log why not). A caller that drops the result reports "saved" for what
is not on disk, or goes on as if a record existed (the delete records, the corner files, the
exported labels). This guard fails on any call of them made as a bare statement, in src/ and scripts/.
"""
import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKED = ("save_yaml", "copy_yaml", "save_corners")


def _bare_calls() -> Counter:
    found: Counter = Counter()
    for folder in ("src", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
                    continue
                func = node.value.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name in CHECKED:
                    found[path.relative_to(ROOT).as_posix()] += 1
    return found


def test_every_write_result_is_checked():
    unexpected = _bare_calls()
    assert not unexpected, (
        f"{'/'.join(CHECKED)} called as a bare statement (check the result, say it when it "
        f"was not written): {dict(unexpected)}")


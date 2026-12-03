"""Static guard: ViewerState is the single writer of the marks, the overrides and the
calibration entries.

Only backend/services/viewer_state.py (the in-session writer) and backend/utils/cache.py (the
YAML boundary) may assign, delete, pop, clear or update cache_data["marks"],
cache_data["overrides"] or cache_data["calibration"] (also anything nested in them, such as
an entry's outlier flags), or replace a whole cache_data. The scan covers every module of src/
and follows plain-name aliases (``cd = state.cache_data``, ``marks = cd.get("marks")``,
``entry = calib.get(base)``, ``for entry in calib.values()``).
"""
import ast
from pathlib import Path
from typing import List, Set

SRC = Path(__file__).resolve().parents[1] / "src"
ALLOWED = {
    SRC / "backend" / "services" / "viewer_state.py",
    SRC / "backend" / "utils" / "cache.py",
}
GUARDED_KEYS = {"marks", "overrides", "calibration"}
MUTATING_METHODS = {
    "pop", "popitem", "clear", "update", "setdefault", "add", "discard", "remove",
    "intersection_update", "difference_update", "symmetric_difference_update",
    "__setitem__", "__delitem__",
}


def _key(node: ast.AST) -> object:
    return node.value if isinstance(node, ast.Constant) else None


class _WriteFinder(ast.NodeVisitor):
    """Collects the writes to the guarded dicts in one module (two passes for the aliases)."""

    def __init__(self) -> None:
        self.cache_data_names: Set[str] = {"cache_data"}
        self.guarded_names: Set[str] = set()
        self.writes: List[int] = []

    # -- what an expression refers to ---------------------------------------------------
    def is_cache_data(self, node: ast.AST) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr == "cache_data") or (
            isinstance(node, ast.Name) and node.id in self.cache_data_names
        )

    def is_guarded(self, node: ast.AST) -> bool:
        """True for a guarded dict or anything reached inside it (``cd["calibration"][b]["outlier"]``)."""
        if isinstance(node, ast.Subscript):
            if self.is_cache_data(node.value):
                return _key(node.slice) in GUARDED_KEYS
            return self.is_guarded(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            if node.func.attr not in {"get", "setdefault"}:
                return False
            if self.is_cache_data(node.func.value):
                return _key(node.args[0]) in GUARDED_KEYS
            return self.is_guarded(node.func.value)
        return isinstance(node, ast.Name) and node.id in self.guarded_names

    def is_guarded_iteration(self, node: ast.AST) -> bool:
        """``guarded.values()`` / ``guarded.items()``: the loop variables reach inside it."""
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"values", "items"} and self.is_guarded(node.func.value))

    def is_write_target(self, target: ast.AST) -> bool:
        if isinstance(target, ast.Attribute) and target.attr == "cache_data":
            return True  # replaces the whole state, marks included
        if isinstance(target, ast.Subscript):
            return self.is_guarded(target) or self.is_guarded(target.value)
        return False

    # -- aliases ------------------------------------------------------------------------
    def collect_aliases(self, tree: ast.AST) -> None:
        for _ in range(2):  # a guarded alias may be taken from a cache_data alias
            for node in ast.walk(tree):
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names = [t.id for t in targets if isinstance(t, ast.Name)]
                    if self.is_cache_data(node.value):
                        self.cache_data_names.update(names)
                    elif self.is_guarded(node.value):
                        self.guarded_names.update(names)
                elif isinstance(node, (ast.For, ast.comprehension)) and self.is_guarded_iteration(node.iter):
                    self.guarded_names.update(
                        n.id for n in ast.walk(node.target) if isinstance(n, ast.Name))

    # -- writes -------------------------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        if any(self.is_write_target(t) for t in node.targets):
            self.writes.append(node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self.is_write_target(node.target) or self.is_guarded(node.target):
            self.writes.append(node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None and self.is_write_target(node.target):
            self.writes.append(node.lineno)
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        if any(self.is_write_target(t) for t in node.targets):
            self.writes.append(node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in MUTATING_METHODS and self.is_guarded(func.value):
            self.writes.append(node.lineno)
        self.generic_visit(node)


def _writes(source: str) -> List[int]:
    tree = ast.parse(source)
    finder = _WriteFinder()
    finder.collect_aliases(tree)
    finder.visit(tree)
    return sorted(finder.writes)


def test_only_viewer_state_and_the_yaml_boundary_write_marks_overrides_and_calibration():
    offenders = []
    for path in sorted(SRC.rglob("*.py")):
        if path in ALLOWED:
            continue
        for line in _writes(path.read_text(encoding="utf-8")):
            offenders.append(f"{path.relative_to(SRC)}:{line}")
    assert not offenders, ("writes to cache_data['marks'/'overrides'/'calibration'] outside ViewerState:\n"
                           + "\n".join(offenders))


def test_the_guard_catches_each_kind_of_write():
    writes = [
        'state.cache_data["marks"] = {}',
        'state.cache_data["marks"][base] = mark',
        'state.cache_data["marks"].pop(base)',
        'del state.cache_data["marks"][base]',
        'state.cache_data["overrides"].add(base)',
        'state.cache_data["overrides"] |= extra',
        'state.cache_data.get("marks", {}).clear()',
        'marks = state.cache_data.get("marks", {})\nmarks.pop(base, None)',
        'cd = state.cache_data\ncd["marks"].update(other)',
        'cd = self.state.cache_data\nmarks = cd["marks"]\nmarks[base] = mark',
        'state.cache_data = data',
        'state.cache_data["calibration"][base] = entry',
        'state.cache_data["calibration"][base]["outlier"]["lwir"] = True',
        'state.cache_data.setdefault("calibration", {})[base] = {}',
        'calib = state.cache_data.get("calibration", {})\nfor entry in calib.values():\n    entry["outlier"]["stereo"] = False',
        'for base, entry in self.state.cache_data["calibration"].items():\n    entry.pop("corners", None)',
        'entry = state.cache_data["calibration"].get(base, {})\nentry["outlier"] = {}',
    ]
    for source in writes:
        assert _writes(source), source


def test_the_guard_allows_reads_and_other_keys():
    reads = [
        'n = len(state.cache_data["marks"])',
        'entry = state.cache_data["marks"].get(base)',
        'marks = state.cache_data["marks"]\nfor base, entry in marks.items():\n    pass',
        'state.cache_data["sweep_flags"]["duplicates"] = True',
        'child_cache["marks"] = existing_marks',
        'cd = state.cache_data\nx = cd["overrides"]',
        'results = state.cache_data["calibration"].get(base, {}).get("results", {})',
        'for base, entry in state.cache_data["calibration"].items():\n    flags = dict(entry["outlier"])\n    flags["lwir"] = True',
        'state.cache_data["_corners"][base] = corners',
    ]
    for source in reads:
        assert not _writes(source), source

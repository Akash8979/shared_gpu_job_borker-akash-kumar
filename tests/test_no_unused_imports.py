"""No unused imports anywhere. Static only — nothing is imported or executed.

WHY THIS EXISTS
===============
Moving modules between packages leaves names behind in files that no longer
reference them, and a search that includes comments and docstrings makes them
look used when the only thing using them is prose.

There is no linter in this project's dependencies, so the check lives here
instead of in a ruff/flake8 config. Move it out the moment a real linter is
available — this is a stand-in, not a preference.

WHAT COUNTS AS "USED"
=====================
Only a real code reference: a `Name` load, or the root of an attribute chain.
Deliberately NOT counted:

  - a mention in a comment or docstring (the bug above)
  - a bare string that happens to match

Deliberately counted, because missing them would produce false alarms:

  - string annotations, e.g. `x: "NodeType"` under `from __future__ import
    annotations` or a TYPE_CHECKING import
  - names listed in `__all__`
  - anything on a line marked `# noqa: F401`, which is how this codebase spells
    an intentional re-export
"""

from __future__ import annotations

import ast
import pathlib

import pytest

ROOTS = ("app", "scripts", "tests")
REPO = pathlib.Path(__file__).resolve().parent.parent


def _python_files() -> list[pathlib.Path]:
    out: list[pathlib.Path] = []
    for root in ROOTS:
        out.extend(
            f for f in sorted((REPO / root).rglob("*.py"))
            if "__pycache__" not in f.parts
        )
    return out


def _unused(path: pathlib.Path) -> list[str]:
    src = path.read_text()
    lines = src.splitlines()
    tree = ast.parse(src)

    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            continue
        start, end = node.lineno, node.end_lineno or node.lineno
        # `noqa` is matched PER LINE, not per statement. A multi-line import
        # block often has one deliberate re-export beside several ordinary
        # names, and skipping the whole block would mask the others.
        header = lines[start - 1]
        for alias in node.names:
            if alias.name == "*":        # cannot tell; never flag
                continue
            bound = alias.asname or alias.name.split(".")[0]
            own = next(
                (
                    lines[i]
                    for i in range(start - 1, end)
                    # Strip the trailing comment BEFORE comparing — the comment
                    # is usually the `# noqa` we are looking for, and leaving it
                    # in means the line never matches its own name.
                    if lines[i].split("#")[0].strip().rstrip(",").split(" as ")[-1].strip()
                    in (bound, alias.name)
                ),
                header,
            )
            if "noqa" in own or "noqa" in header:
                continue
            imported[bound] = start

    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name):
                used.add(root.id)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    for element in getattr(node.value, "elts", []):
                        if isinstance(element, ast.Constant) and isinstance(
                            element.value, str
                        ):
                            used.add(element.value)

    # String annotations are real uses that the AST stores as plain strings.
    # They nest: `Mapping[str, "NodeType"]` and `Iterable["JobOut"]` put the
    # string inside a Subscript, so checking only the top level misses them —
    # which it did, on the first run of this very check.
    for node in ast.walk(tree):
        for field in ("annotation", "returns"):
            annotation = getattr(node, field, None)
            if annotation is None:
                continue
            for part in ast.walk(annotation):
                if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                    continue
                try:
                    inner = ast.parse(part.value, mode="eval")
                except SyntaxError:
                    continue
                for sub in ast.walk(inner):
                    if isinstance(sub, ast.Name):
                        used.add(sub.id)

    try:
        shown = path.relative_to(REPO)
    except ValueError:      # a tmp_path file from the self-tests below
        shown = path
    return [
        f"{shown}:{line}: '{name}' imported but unused"
        for name, line in sorted(imported.items(), key=lambda kv: kv[1])
        if name not in used
    ]


@pytest.mark.parametrize(
    "path", _python_files(), ids=lambda p: str(p.relative_to(REPO))
)
def test_module_has_no_unused_imports(path: pathlib.Path) -> None:
    offenders = _unused(path)
    assert not offenders, "\n".join(offenders)


class TestTheCheckItself:
    """A guard that cannot fail is decoration."""

    def test_it_flags_a_dead_import(self, tmp_path: pathlib.Path) -> None:
        f = tmp_path / "m.py"
        f.write_text("import uuid\n\nx = 1\n")
        assert _unused(f), "a plainly dead import was not flagged"

    def test_a_comment_mention_does_not_count_as_use(
        self, tmp_path: pathlib.Path
    ) -> None:
        """The exact bug this file exists for: prose kept 17 imports alive."""
        f = tmp_path / "m.py"
        f.write_text('"""Docstring mentioning uuid."""\nimport uuid\n\n# uuid again\nx = 1\n')
        assert _unused(f), "a name used only in prose was treated as used"

    def test_a_string_annotation_does_count_as_use(
        self, tmp_path: pathlib.Path
    ) -> None:
        f = tmp_path / "m.py"
        f.write_text('from uuid import UUID\n\ndef f(x: "UUID") -> None: ...\n')
        assert not _unused(f), "a string annotation was wrongly flagged"

    def test_noqa_is_honoured(self, tmp_path: pathlib.Path) -> None:
        f = tmp_path / "m.py"
        f.write_text("import uuid  # noqa: F401\n\nx = 1\n")
        assert not _unused(f), "an intentional re-export was flagged"

    def test_a_nested_string_annotation_counts_as_use(
        self, tmp_path: pathlib.Path
    ) -> None:
        """`Iterable["JobOut"]` puts the string inside a Subscript.

        Checking only the top level of an annotation misses it.
        """
        f = tmp_path / "m.py"
        f.write_text(
            "from typing import Iterable, Mapping\n"
            "from uuid import UUID\n\n"
            'def f(a: Iterable["UUID"], b: Mapping[str, "UUID"]) -> None: ...\n'
        )
        assert not _unused(f), "a nested string annotation was wrongly flagged"

    def test_noqa_applies_per_line_not_per_block(
        self, tmp_path: pathlib.Path
    ) -> None:
        """One deliberate re-export must not silence its neighbours.

        A multi-line import often mixes one `# noqa` name with ordinary ones;
        treating the whole statement as exempt would hide the rest.
        """
        f = tmp_path / "m.py"
        f.write_text(
            "from uuid import (\n"
            "    UUID,  # noqa: F401\n"
            "    uuid4,\n"
            ")\n\n"
            "x = 1\n"
        )
        offenders = _unused(f)
        assert len(offenders) == 1, offenders
        assert "uuid4" in offenders[0]
        assert "UUID'" not in offenders[0]

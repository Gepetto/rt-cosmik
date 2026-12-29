"""The repository checks itself for the slips no other test catches.

1. pyflakes (through flake8's F codes) finds no unused import, undefined name
   or similar in the Python sources.
2. Every relative link and anchor in the READMEs and the book resolves, and a
   page the book links to is in docs/SUMMARY.md (mdBook would serve a 404).
3. Every fully qualified Sphinx-style reference in the package's docstrings
   (``:func:`rtcosmik.x.y```) names something that exists: the API pages turn
   them into links.
4. Every module of the package is in the API reference (docs/gen_api.py).
5. No source, test or page refers to the local planning tickets, which are not
   published.

Each scanner is also shown to report a planted violation. Static: nothing of
the package is imported.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
DOCS = REPO_ROOT / "docs"

PYTHON_PATHS = ["src", "scripts", "tests", "ros2", "docs/gen_api.py", "settings.py", "setup.py"]
TEXT_SUFFIXES = {".py", ".md", ".sh", ".yaml", ".yml", ".toml", ".xml", ".txt", ".cfg"}


# ---------------------------------------------------------------- 1. pyflakes

def pyflakes_errors(paths, cwd=REPO_ROOT):
    """flake8's F-code report on ``paths`` ("" when clean)."""
    pytest.importorskip("flake8")
    run = subprocess.run(
        [sys.executable, "-m", "flake8", "--select=F", "--exclude=third_party,__pycache__", *paths],
        cwd=cwd, capture_output=True, text=True)
    return run.stdout + (run.stderr if run.returncode not in (0, 1) else "")


def test_pyflakes_finds_nothing():
    assert pyflakes_errors(PYTHON_PATHS) == ""


def test_pyflakes_reports_an_unused_import(tmp_path):
    (tmp_path / "bad.py").write_text("import os\n")
    assert "F401" in pyflakes_errors(["bad.py"], cwd=tmp_path)


# ------------------------------------------------------------------- 2. links

LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)|!\[[^\]]*\]\(([^)\s]+)\)|(?:href|src)=\"([^\"]+)\"")


def _outside_code(text):
    """(line number, line) of ``text`` outside fenced code blocks."""
    code = False
    for number, line in enumerate(text.splitlines(), 1):
        if line.startswith("```"):
            code = not code
        elif not code:
            yield number, line


def _slug(heading):
    """mdBook's anchor for a heading."""
    heading = re.sub(r"[`*]", "", heading.strip().lower())
    return re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")


def _anchors(page):
    return {_slug(m.group(1)) for _, line in _outside_code(page.read_text(encoding="utf-8"))
            if (m := re.match(r"#{1,6}\s+(.*)", line))}


def broken_links(pages, docs=DOCS):
    """``"<page>:<line>: <target> (<problem>)"`` for every relative link that fails."""
    in_book = set(re.findall(r"\]\(([^)]+\.md)\)", (docs / "SUMMARY.md").read_text(encoding="utf-8")))
    hits = []
    for page in pages:
        for number, line in _outside_code(page.read_text(encoding="utf-8")):
            for match in LINK.finditer(line):
                target = next(g for g in match.groups() if g)
                if re.match(r"[a-z]+:", target):
                    continue
                path, _, anchor = target.partition("#")
                resolved = (page.parent / path).resolve() if path else page
                if resolved.is_relative_to(docs / "api"):
                    continue  # generated when the book is built
                problem = None
                if not resolved.exists():
                    problem = "no such file"
                elif anchor and resolved.suffix == ".md" and anchor not in _anchors(resolved):
                    problem = f"no heading #{anchor}"
                elif path and page.is_relative_to(docs):
                    in_docs = resolved.is_relative_to(docs)
                    if not in_docs:
                        problem = "outside the book"
                    elif resolved.suffix == ".md" and str(resolved.relative_to(docs)) not in in_book:
                        problem = "not in SUMMARY.md"
                if problem:
                    hits.append(f"{page.relative_to(docs.parent)}:{number}: {target} ({problem})")
    return hits


def _book_and_readmes():
    return [REPO_ROOT / "README.md", REPO_ROOT / "ros2" / "rtcosmik_ros" / "README.md",
            *sorted(DOCS.glob("*.md")), *sorted((DOCS / "howto").glob("*.md")),
            *sorted((DOCS / "adr").glob("*.md"))]


def test_every_relative_link_resolves():
    assert broken_links(_book_and_readmes()) == []


def test_a_broken_link_is_reported(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "SUMMARY.md").write_text("- [A](a.md)\n")
    (docs / "a.md").write_text("# A title\n[ok](#a-title) [gone](b.md) [bad](a.md#nothing)\n"
                               "```\n[in code](c.md)\n```\n")
    hits = broken_links([docs / "a.md"], docs=docs)
    assert [h.split(": ", 1)[1] for h in hits] == ["b.md (no such file)", "a.md#nothing (no heading #nothing)"]


# -------------------------------------------------------------- 3. references

ROLE = re.compile(r":(?:class|func|meth|mod|attr|data|obj|exc):`~?(rtcosmik\.[\w.]+)`")


def _module_file(src, dotted):
    path = src / Path(*dotted.split("."))
    for candidate in (path / "__init__.py", path.with_suffix(".py")):
        if candidate.exists():
            return candidate
    return None


def _assigned(node):
    """The names and ``self.`` attributes assigned anywhere in ``node``."""
    for n in ast.walk(node):
        for target in n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []:
            if isinstance(target, ast.Name):
                yield target.id
            elif isinstance(target, ast.Attribute):
                yield target.attr


def _names(module_file):
    """Top-level names of a module, each with its class members (None if not a class)."""
    names = {}
    for node in ast.parse(module_file.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef):
            names[node.name] = {n.name for n in ast.walk(node) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            names[node.name] |= set(_assigned(node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names[node.name] = None
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names.update({n.id: None for n in ast.walk(target) if isinstance(n, ast.Name)})
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update({(a.asname or a.name).split(".")[0]: None for a in node.names})
    return names


def _exists(src, reference):
    parts = reference.split(".")
    for i in range(len(parts), 0, -1):
        module_file = _module_file(src, ".".join(parts[:i]))
        if module_file is None:
            continue
        rest = parts[i:]
        if not rest:
            return True
        names = _names(module_file)
        if rest[0] not in names:
            return False
        return len(rest) == 1 or names[rest[0]] is None or rest[1] in names[rest[0]]
    return False


def broken_references(src=SRC):
    """``"<file>:<line>: <reference>"`` for every rtcosmik reference that names nothing."""
    return [f"{path.relative_to(src)}:{number}: {match.group(1)}"
            for path in sorted(src.rglob("*.py")) if "third_party" not in path.parts
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            for match in ROLE.finditer(line) if not _exists(src, match.group(1))]


def test_every_qualified_reference_names_something():
    assert broken_references() == []


def test_a_broken_reference_is_reported(tmp_path):
    package = tmp_path / "rtcosmik"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "a.py").write_text('"""See :func:`~rtcosmik.a.real` and :class:`rtcosmik.a.Gone`."""\n'
                                  "def real():\n    pass\n")
    assert broken_references(tmp_path) == ["rtcosmik/a.py:1: rtcosmik.a.Gone"]


# ------------------------------------------------------------ 4. API reference

def test_every_module_is_in_the_api_reference():
    tree = ast.parse((DOCS / "gen_api.py").read_text(encoding="utf-8"))
    pages = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and node.targets[0].id == "PAGES")
    listed = [module for _, _, _, modules in pages for module in modules]
    package = SRC / "rtcosmik"
    modules = {".".join(path.relative_to(package).with_suffix("").parts)
               for path in package.rglob("*.py")
               if path.name != "__init__.py" and "third_party" not in path.parts}
    assert sorted(listed) == sorted(modules)


# ------------------------------------------------------ 5. planning references

PLANNING = re.compile(r"\b(?:ticket|slice)s? ?#?\d+|\.scratch\b|release-next", re.IGNORECASE)


def planning_references(paths):
    """``"<file>:<line>: <match>"`` for every mention of the local planning tickets."""
    hits = []
    for path in paths:
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            hits += [f"{path}:{number}: {m.group(0)}" for m in PLANNING.finditer(line)]
    return hits


def _published_text_files():
    roots = [REPO_ROOT / d for d in ("src", "scripts", "tests", "ros2", "docs", "docker")]
    files = [REPO_ROOT / f for f in ("README.md", "settings.py", "setup.py")]
    for root in roots:
        files += [p for p in root.rglob("*") if p.is_file() and (p.suffix in TEXT_SUFFIXES or p.name == "Dockerfile")
                  and "__pycache__" not in p.parts and not p.is_relative_to(DOCS / "agents")]
    return [p for p in files if p != Path(__file__).resolve()]


def test_nothing_refers_to_the_planning_tickets():
    assert planning_references(_published_text_files()) == []


def test_a_planning_reference_is_reported(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("Done in tick" + "et 12.\nA slice of bread.\n")
    assert [h.split(": ", 1)[1] for h in planning_references([page])] == ["tick" + "et 12"]

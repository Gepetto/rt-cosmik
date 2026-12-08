"""The toolbox/paper boundary of docs/adr/0003, checked rather than assumed.

1. No module of the core package imports paper, fold or script code (static
   scan, nothing executed). The scanner is itself shown to report a violation.
2. Importing the package and building the default settings works without Git
   and without reading any dataset or model file, and yields the full model of
   docs/adr/0002: 43 markers, 7 free-flyer + 36 joint coordinates, nothing
   locked. A settings.py that fails to load must not silently fall back to the
   loader's built-in defaults.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE = REPO_ROOT / "src" / "rtcosmik"

#: Import prefixes no core module may use. Kept to what exists; see ADR-0003.
FORBIDDEN = ("rtcosmik.paper", "rtcosmik.folds", "scripts")


def forbidden_imports(root):
    """``"<file>:<line>: <import>"`` for every forbidden import under ``root``."""
    hits = []
    for path in sorted(Path(root).rglob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                # "from rtcosmik import paper" names rtcosmik.paper too.
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            else:
                continue
            bad = next((n for n in names
                        if any(n == f or n.startswith(f + ".") for f in FORBIDDEN)), None)
            if bad is not None:
                hits.append(f"{path.relative_to(root)}:{node.lineno}: {bad}")
    return hits


def test_core_imports_no_paper_code():
    hits = forbidden_imports(CORE)
    assert not hits, "core modules import paper, fold or script code:\n" + "\n".join(hits)


def test_scanner_reports_a_forbidden_import(tmp_path):
    (tmp_path / "ok.py").write_text("import numpy\nfrom rtcosmik.filtering import iir\n")
    (tmp_path / "bad.py").write_text("import os\nfrom rtcosmik.folds import fold_of\n")
    (tmp_path / "also_bad.py").write_text("from rtcosmik import paper\n")
    assert forbidden_imports(tmp_path) == [
        "also_bad.py:1: rtcosmik.paper",
        "bad.py:2: rtcosmik.folds",
    ]


# Runs in a separate interpreter. An audit hook records every file opened and
# every directory listed under the watched trees while the package is imported
# and the settings built. (Existence checks via os.stat raise no audit event;
# reading is what would make a dataset or model a requirement.)
_CHILD = r"""
import json, logging, os, sys

src, watched = sys.argv[1], json.loads(sys.argv[2])
touched = []

def _watched(path):
    path = os.path.abspath(path)
    return (any(path == w or path.startswith(w + os.sep) for w in watched)
            or "COMFI" in path.split(os.sep))

def _hook(event, args):
    if event in ("open", "os.listdir", "os.scandir") and args:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)) and _watched(os.fsdecode(path)):
            touched.append(f"{event} {os.fsdecode(path)}")

sys.addaudithook(_hook)
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
sys.path.insert(0, src)

import rtcosmik
from rtcosmik.config_loader import settings

print(json.dumps({
    "markers": len(settings.marker_names),
    "coordinates": len(settings.joint_angles_names),
    "locked": list(getattr(settings, "locked_joints", None) or []),
    "touched": touched,
}))
"""


def test_default_settings_without_comfi_or_git(tmp_path):
    # PATH holds only the interpreter, so no git can be found.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python3").symlink_to(sys.executable)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("RTCOSMIK_", "COMFI"))}
    env.update(PATH=str(bin_dir), HOME=str(tmp_path))
    watched = [str(REPO_ROOT / "data"), str(REPO_ROOT / "weights")]

    child = subprocess.run(
        [sys.executable, "-c", _CHILD, str(REPO_ROOT / "src"), json.dumps(watched)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)

    assert child.returncode == 0, child.stderr
    assert "Failed loading module" not in child.stderr, (
        "settings.py did not load; the loader fell back to its built-in defaults:\n"
        + child.stderr)
    result = json.loads(child.stdout.strip().splitlines()[-1])
    assert result["touched"] == [], "dataset or model files read on import:\n" + "\n".join(
        result["touched"])
    assert result["markers"] == 43
    assert result["coordinates"] == 7 + 36
    assert result["locked"] == []

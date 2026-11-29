"""Build hooks: clone the FI planner at a pinned commit, compile it and bundle it.

Mirrors up-symk's build: ``build_py`` first fetches and compiles
https://github.com/IBM/forbiditerative and copies the binaries, the Fast Downward
driver and FI's Python driver into ``up_fi/fi``, which is shipped as package data.

Environment variables:

* ``UP_FI_REPO`` / ``UP_FI_CHANGESET``: build another repository / commit.
* ``UP_FI_SOURCE``: build from a local FI checkout instead of cloning.
* ``UP_FI_REBUILD=1``: rebuild even if ``up_fi/fi`` already holds a build.

The planner can also be built in place (e.g. for ``pip install -e .``) with
``python up_fi/_custom_build.py``.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # setuptools < 70.1
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

FI_REPO = os.environ.get("UP_FI_REPO", "https://github.com/IBM/forbiditerative.git")
FI_CHANGESET = os.environ.get("UP_FI_CHANGESET", "e76acbe3420e12932543a2d7dcd237fb4ed81903")

PKG_DIR = Path(__file__).resolve().parent
FI_DIR = PKG_DIR / "fi"
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "builds")


def _run(cmd, cwd=None):
    print("+ " + " ".join(str(c) for c in cmd) + (" (in %s)" % cwd if cwd else ""), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def _fetch(dest: Path):
    dest.mkdir(parents=True)
    _run(["git", "init", "-q"], cwd=dest)
    _run(["git", "remote", "add", "origin", FI_REPO], cwd=dest)
    try:
        # Shallow fetch of exactly the pinned commit (supported by GitHub).
        _run(["git", "fetch", "-q", "--depth", "1", "origin", FI_CHANGESET], cwd=dest)
        _run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=dest)
    except subprocess.CalledProcessError:
        # Abbreviated hash, branch or tag: fetch everything and check it out.
        _run(["git", "fetch", "-q", "--tags", "origin"], cwd=dest)
        _run(["git", "checkout", "-q", FI_CHANGESET], cwd=dest)


def _bundle(src: Path):
    bin_dir = src / "builds" / "release" / "bin"
    if not (bin_dir / "downward").is_file():
        raise RuntimeError("FI build failed: %s/downward not found" % bin_dir)
    if FI_DIR.exists():
        shutil.rmtree(FI_DIR)
    FI_DIR.mkdir()
    shutil.copytree(bin_dir, FI_DIR / "builds" / "release" / "bin",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(src / "driver", FI_DIR / "driver", ignore=_IGNORE)
    shutil.copytree(src / "forbiditerative", FI_DIR / "forbiditerative", ignore=_IGNORE)
    for name in ("LICENSE.md", "README.md"):
        if (src / name).is_file():
            shutil.copy2(src / name, FI_DIR / name)
    (FI_DIR / "CHANGESET").write_text("%s %s\n" % (FI_REPO, FI_CHANGESET))


def clone_and_compile_fi(force: bool = False):
    if not force and os.environ.get("UP_FI_REBUILD") != "1" and \
            (FI_DIR / "builds" / "release" / "bin" / "downward").is_file():
        print("FI planner already built in %s, skipping." % FI_DIR)
        return
    local = os.environ.get("UP_FI_SOURCE")
    with tempfile.TemporaryDirectory(prefix="up_fi_build_") as tmp:
        src = Path(tmp) / "forbiditerative"
        if local:
            print("Copying FI sources from %s ..." % local)
            shutil.copytree(local, src, ignore=shutil.ignore_patterns("builds", ".git", "__pycache__"))
        else:
            print("Cloning FI (%s @ %s) ..." % (FI_REPO, FI_CHANGESET))
            _fetch(src)
        print("Building FI (this can take some time) ...", flush=True)
        _run([sys.executable, "build.py", "release"], cwd=src)
        _bundle(src)


class install_fi(_build_py):
    """build_py that first fetches and compiles the FI planner."""

    def run(self, *args, **kwargs):
        clone_and_compile_fi()
        super().run(*args, **kwargs)


class bdist_wheel(_bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        # Not a pure Python package: it ships native binaries.
        self.root_is_pure = False

    def get_tag(self):
        python, abi, plat = super().get_tag()
        # The binaries do not link against Python; any Python 3 works.
        return "py3", "none", plat


if __name__ == "__main__":
    clone_and_compile_fi(force="--force" in sys.argv)

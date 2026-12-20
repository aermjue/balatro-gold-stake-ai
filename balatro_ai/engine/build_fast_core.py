"""Build helper to compile `balatro_ai/engine/_fast_core.pyx` in-place via MSVC 2022 + Cython."""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

_ENGINE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _ENGINE_DIR.parents[1]
_PYX_PATH = _ENGINE_DIR / "_fast_core.pyx"


def build_fast_core(force: bool = False) -> Path:
    """Compile `_fast_core.pyx` in-place and return the compiled extension path."""
    if not _PYX_PATH.is_file():
        raise FileNotFoundError(f"Missing Cython source: {_PYX_PATH}")

    from Cython.Build import cythonize
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext

    compile_args = ["/O2", "/fp:precise"] if os.name == "nt" else ["-O3"]
    ext = Extension(
        name="balatro_ai.engine._fast_core",
        sources=[str(_PYX_PATH)],
        extra_compile_args=compile_args,
    )
    ext_modules = cythonize(
        [ext],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
            "nonecheck": False,
        },
        force=force,
    )

    build_tmp = _ENGINE_DIR / "_build_tmp"
    dist = Distribution({"name": "balatro_fast_core", "ext_modules": ext_modules})
    cmd = build_ext(dist)
    cmd.inplace = True
    cmd.build_lib = str(_REPO_ROOT)
    cmd.build_temp = str(build_tmp)
    cmd.ensure_finalized()

    prev_cwd = os.getcwd()
    try:
        os.chdir(str(_REPO_ROOT))
        cmd.run()
    finally:
        os.chdir(prev_cwd)
        if build_tmp.exists():
            shutil.rmtree(build_tmp, ignore_errors=True)

    # Locate built extension
    matches = sorted(_ENGINE_DIR.glob("_fast_core*.pyd" if os.name == "nt" else "_fast_core*.so"))
    if not matches:
        raise RuntimeError(f"Build completed without producing _fast_core extension in {_ENGINE_DIR}")
    return matches[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build balatro_ai.engine._fast_core Cython extension")
    parser.add_argument("--force", action="store_true", help="Force full re-cythonize and recompile")
    parser.add_argument("--check", action="store_true", help="Verify whether _fast_core is already importable")
    args = parser.parse_args()

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    if args.check:
        try:
            mod = importlib.import_module("balatro_ai.engine._fast_core")
            print(f"[OK] balatro_ai.engine._fast_core available (FAST_CORE_VERSION={mod.FAST_CORE_VERSION})")
            return 0
        except ImportError as exc:
            print(f"[UNAVAILABLE] balatro_ai.engine._fast_core not built: {exc}")
            return 1

    ext_path = build_fast_core(force=args.force)
    mod = importlib.import_module("balatro_ai.engine._fast_core")
    print(f"[OK] Built {ext_path.name} (FAST_CORE_VERSION={mod.FAST_CORE_VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
